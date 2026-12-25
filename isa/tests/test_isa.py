#!/usr/bin/env python3
"""Comprehensive unittest suite for the NAM / CUNEI Assembler, Disassembler, and EnkiVM."""

from __future__ import annotations

import unittest

from isa.assembler import (
    AssemblyError,
    FLAG_ASYNC,
    FLAG_HADAMARD,
    FLAG_HALF_SCALE,
    FLAG_IMM,
    FLAG_SPARSE,
    FLAG_TRANS_B,
    FLAG_ZERO_ACC,
    OPCODES,
    assemble,
    bf16_to_float,
    decode_instruction,
    decode_reg,
    disassemble,
    encode_instruction,
    encode_reg,
    float_to_bf16,
    lint_program,
)
from isa.run_kernels import run_flash_attention_demo, run_matmul_fp4_demo, run_swiglu_ffn_demo
from isa.vm import (
    EnkiVM,
    dequantize_mxfp4_tile,
    fp4_e2m1_decode,
    fp4_e2m1_encode,
    quantize_mxfp4_tile,
    silu_pwl,
)


class TestCUNEIEncodingAndAssembler(unittest.TestCase):
    def test_opcode_values_match_rtl_contract(self) -> None:
        expected = {
            "NOP": 0x00,
            "TMA.LOAD": 0x01,
            "TMA.STORE": 0x02,
            "MMA.MXFP4": 0x03,
            "MMA.BF16": 0x04,
            "TE.QUANT": 0x05,
            "VADD.F32": 0x06,
            "VMUL.F32": 0x07,
            "SOFTMAX.ROW": 0x08,
            "D2D.SEND": 0x09,
            "BAR.SYNC": 0x0A,
            "LOOP.DEC": 0x0B,
            "BNEZ": 0x0C,
            "VSUB.F32": 0x0D,
            "ACT.SILU": 0x0E,
            "HALT": 0xFF,
        }
        self.assertEqual(OPCODES, expected)
        self.assertEqual(len(OPCODES), 16)

    def test_register_namespace_roundtrip(self) -> None:
        cases = [
            ("R0", 0x00), ("R63", 0x3F),
            ("S0", 0x40), ("S31", 0x5F),
            ("T0", 0x60), ("T31", 0x7F),
            ("Q0", 0x80), ("Q31", 0x9F),
            ("G0", 0xA0), ("G31", 0xBF),
        ]
        for name, expected_id in cases:
            self.assertEqual(encode_reg(name), expected_id)
            self.assertEqual(decode_reg(expected_id), name)

        with self.assertRaises(AssemblyError):
            encode_reg("R64")
        with self.assertRaises(AssemblyError):
            encode_reg("X0")

    def test_bf16_immediate_roundtrip(self) -> None:
        for val in (0.0, 0.25, -0.5, 1.0, 2.5, 16.0):
            bf = float_to_bf16(val)
            self.assertAlmostEqual(bf16_to_float(bf), val, places=6)

    def test_64bit_pack_unpack_all_fields(self) -> None:
        word = encode_instruction(
            opcode=OPCODES["MMA.BF16"],
            dst=encode_reg("T2"),
            src1=encode_reg("S0"),
            src2=encode_reg("S1"),
            flags=FLAG_TRANS_B | FLAG_ZERO_ACC,
            imm24=0x123456,
        )
        d = decode_instruction(word)
        self.assertTrue(d.is_valid)
        self.assertEqual(d.opcode, 0x04)
        self.assertEqual(d.mnemonic, "MMA.BF16")
        self.assertEqual(d.dst, 0x62)
        self.assertEqual(d.src1, 0x40)
        self.assertEqual(d.src2, 0x41)
        self.assertEqual(d.flags, FLAG_TRANS_B | FLAG_ZERO_ACC)
        self.assertEqual(d.imm24, 0x123456)

    def test_assembler_disassembler_roundtrip(self) -> None:
        src = """
        ; Full CUNEI ISA round-trip test
        NOP
        TMA.LOAD.ASYNC S0, G0, [1, 2]
        TMA.STORE G2, T0, [0, 3]
        TE.QUANT Q0, S0, 32
        MMA.MXFP4.ZERO.SPARSE T0, Q0, Q1
        MMA.BF16.NT.ZERO T1, S0, S1
        VADD.F32 R0, R1, R2
        VMUL.F32 T0, T0, #0.25
        SOFTMAX.ROW T1, T0
        SOFTMAX.ROW.CAUSAL T2, T0
        D2D.SEND.ASYNC S1, T0, 1, 8
        BAR.SYNC 3
        HALT
        """
        words1 = assemble(src)
        self.assertEqual(len(words1), 13)
        dis = disassemble(words1)
        words2 = assemble(dis)
        self.assertEqual(words1, words2)

        self.assertEqual(decode_instruction(words1[1]).flags, FLAG_ASYNC)
        self.assertEqual(decode_instruction(words1[4]).flags, FLAG_ZERO_ACC | FLAG_SPARSE)
        self.assertEqual(decode_instruction(words1[7]).flags, FLAG_IMM)
        self.assertEqual(decode_instruction(words1[9]).imm24, 1)

    def test_invalid_mnemonic_raises(self) -> None:
        with self.assertRaises(AssemblyError):
            assemble("FOOBAR R0, R1, R2")

    def test_v2_symbolic_labels_and_roundtrip(self) -> None:
        src = """
        LOOP.DEC.INIT R15, #3
        start:
            VSUB.F32 R0, R1, R2
            ACT.SILU R3, R0
            LOOP.DEC R15, start
            BNEZ R15, done
            JMP done
        done:
            HALT
        """
        words = assemble(src)
        self.assertEqual(len(words), 7)
        self.assertEqual(decode_instruction(words[0]).opcode, OPCODES["LOOP.DEC"])
        self.assertEqual(decode_instruction(words[0]).flags, FLAG_IMM)
        self.assertEqual(decode_instruction(words[0]).imm24, 3)
        self.assertEqual(decode_instruction(words[1]).opcode, OPCODES["VSUB.F32"])
        self.assertEqual(decode_instruction(words[2]).opcode, OPCODES["ACT.SILU"])
        self.assertEqual(decode_instruction(words[3]).imm24, 1)  # start -> PC=1
        self.assertEqual(decode_instruction(words[4]).imm24, 6)  # done -> PC=6
        self.assertEqual(decode_instruction(words[5]).flags, FLAG_IMM)  # JMP
        self.assertEqual(assemble(disassemble(words)), words)
        self.assertEqual(lint_program(src), [])

    def test_static_linter_catches_errors(self) -> None:
        bad_src = """
        dup:
        dup:
            TMA.LOAD G0, S0, [0, 0]
            BNEZ R0, missing_label
        """
        diags = lint_program(bad_src)
        codes = {d.code for d in diags}
        self.assertIn("DUPLICATE_LABEL", codes)
        self.assertIn("REG_NAMESPACE", codes)
        self.assertIn("UNDEFINED_LABEL", codes)
        self.assertIn("MISSING_HALT", codes)


class TestMXFP4Quantization(unittest.TestCase):
    def test_e2m1_exact_table_matches_rtl(self) -> None:
        expected = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        for idx, val in enumerate(expected):
            self.assertEqual(fp4_e2m1_decode(idx), val)
            self.assertEqual(fp4_e2m1_decode(idx | 0x8), -val)
            self.assertEqual(fp4_e2m1_encode(val), idx)
            if val > 0:
                self.assertEqual(fp4_e2m1_encode(-val), idx | 0x8)

    def test_block_quantize_dequantize_exact_powers(self) -> None:
        row = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0] * 4
        qtile = quantize_mxfp4_tile([row], block_size=32)
        self.assertEqual(qtile.scales_e8m0, [[128]])
        deq = dequantize_mxfp4_tile(qtile)[0]
        self.assertEqual(deq, row)

    def test_te_quant_had_and_hs_roundtrip_and_outlier_mse_gain(self) -> None:
        src = """
        TE.QUANT Q0, S0, 32
        TE.QUANT.HAD Q1, S0, 32
        TE.QUANT.HAD.HS Q2, S0, 32
        HALT
        """
        words = assemble(src)
        self.assertEqual(decode_instruction(words[0]).opcode, OPCODES["TE.QUANT"])
        self.assertEqual(decode_instruction(words[0]).flags, 0)
        self.assertEqual(decode_instruction(words[1]).opcode, OPCODES["TE.QUANT"])
        self.assertEqual(decode_instruction(words[1]).flags, FLAG_HADAMARD)
        self.assertEqual(decode_instruction(words[2]).opcode, OPCODES["TE.QUANT"])
        self.assertEqual(decode_instruction(words[2]).flags, FLAG_HADAMARD | FLAG_HALF_SCALE)
        self.assertEqual(assemble(disassemble(words)), words)

        # Verify >3x MSE reduction on outlier vector [40.0, 1.0, ..., 1.0] in EnkiVM
        outlier = [[40.0] + [1.0] * 31]
        prog = """
        TMA.LOAD S0, G0, [0, 0]
        TE.QUANT Q0, S0, 32
        TE.QUANT.HAD Q1, S0, 32
        TE.QUANT.HAD.HS Q2, S0, 32
        HALT
        """
        vm = EnkiVM()
        vm.bind_global("G0", outlier, 1, 32)
        vm.run(assemble(prog))

        rec_plain = dequantize_mxfp4_tile(vm.qtiles[encode_reg("Q0")])[0]
        rec_had = dequantize_mxfp4_tile(vm.qtiles[encode_reg("Q1")], inverse_hadamard=True)[0]
        rec_hhs = dequantize_mxfp4_tile(vm.qtiles[encode_reg("Q2")], inverse_hadamard=True)[0]

        mse_plain = sum((a - b) ** 2 for a, b in zip(outlier[0], rec_plain)) / 32.0
        mse_had = sum((a - b) ** 2 for a, b in zip(outlier[0], rec_had)) / 32.0
        mse_hhs = sum((a - b) ** 2 for a, b in zip(outlier[0], rec_hhs)) / 32.0
        self.assertGreater(mse_plain / mse_had, 3.0)
        self.assertLessEqual(mse_hhs, mse_had)


class TestEnkiVMInstructions(unittest.TestCase):
    def test_simt_vadd_vmul_and_d2d_send(self) -> None:
        src = """
        TMA.LOAD S0, G0, [0, 0]
        TMA.LOAD S1, G1, [0, 0]
        VADD.F32 R0, S0, S1
        VMUL.F32 R1, R0, #0.5
        D2D.SEND.ASYNC S5, R1, die=1
        BAR.SYNC 0
        TMA.STORE G2, R1, [0, 0]
        HALT
        """
        a = [[1.0, 2.0], [3.0, 4.0]]
        b = [[5.0, 6.0], [7.0, 8.0]]
        out = [[0.0, 0.0], [0.0, 0.0]]

        vm = EnkiVM()
        vm.bind_global("G0", a, 2, 2)
        vm.bind_global("G1", b, 2, 2)
        vm.bind_global("G2", out, 2, 2)
        stats = vm.run(assemble(src))

        expected = [[3.0, 4.0], [5.0, 6.0]]
        self.assertEqual(vm.read_global("G2"), expected)
        self.assertEqual(vm.remote_die_mem[1][encode_reg("S5")], expected)
        self.assertGreater(stats.d2d_bytes, 0)
        self.assertEqual(stats.barriers_hit, 1)

    def test_softmax_row_and_causal_mask(self) -> None:
        src = """
        TMA.LOAD S0, G0, [0, 0]
        SOFTMAX.ROW T0, S0
        SOFTMAX.ROW.CAUSAL T1, S0
        TMA.STORE G1, T0, [0, 0]
        TMA.STORE G2, T1, [0, 0]
        HALT
        """
        inp = [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 1.0]]
        vm = EnkiVM()
        vm.bind_global("G0", inp, 3, 3)
        vm.bind_global("G1", [[0.0] * 3 for _ in range(3)], 3, 3)
        vm.bind_global("G2", [[0.0] * 3 for _ in range(3)], 3, 3)
        vm.run(assemble(src))

        sm = vm.read_global("G1")
        for row in sm:
            self.assertAlmostEqual(sum(row), 1.0, places=6)

        sm_causal = vm.read_global("G2")
        self.assertAlmostEqual(sm_causal[0][0], 1.0, places=6)
        self.assertAlmostEqual(sm_causal[0][1], 0.0, places=6)
        self.assertAlmostEqual(sm_causal[0][2], 0.0, places=6)
        self.assertAlmostEqual(sm_causal[1][0], 0.5, places=6)
        self.assertAlmostEqual(sm_causal[1][1], 0.5, places=6)
        self.assertAlmostEqual(sm_causal[1][2], 0.0, places=6)

    def test_v2_loop_bnez_vsub_and_silu_in_vm(self) -> None:
        src = """
        TMA.LOAD S0, G0, [0, 0]
        TMA.LOAD S1, G1, [0, 0]
        LOOP.DEC.INIT R10, #4
        acc_loop:
            VADD.F32 S0, S0, S1
            LOOP.DEC R10, acc_loop
        VSUB.F32 R0, S0, #2.0
        ACT.SILU R1, R0
        TMA.STORE G2, R1, [0, 0]
        HALT
        """
        vm = EnkiVM()
        vm.bind_global("G0", [[0.0]], 1, 1)
        vm.bind_global("G1", [[0.75]], 1, 1)
        vm.bind_global("G2", [[0.0]], 1, 1)
        stats = vm.run(assemble(src))
        # 4 * 0.75 = 3.0 -> 3.0 - 2.0 = 1.0 -> silu_pwl(1.0) = 0.75
        self.assertAlmostEqual(vm.read_global("G2")[0][0], silu_pwl(1.0), places=5)
        self.assertEqual(stats.branches_taken, 3)


class TestEndToEndKernels(unittest.TestCase):
    def test_matmul_fp4_kernel_accuracy(self) -> None:
        res = run_matmul_fp4_demo(verbose=False)
        self.assertEqual(res["flops"], 2 * 16 * 16 * 64)
        self.assertGreater(res["cycles"], 0)
        self.assertGreater(res["cosine_sim"], 0.98)
        self.assertLess(res["rmse"], 1.5)

    def test_flash_attention_kernel_accuracy(self) -> None:
        res = run_flash_attention_demo(verbose=False)
        self.assertGreater(res["cycles"], 0)
        self.assertGreater(res["cosine_sim"], 0.9999)
        self.assertLess(res["max_err"], 0.01)

    def test_swiglu_ffn_kernel_accuracy(self) -> None:
        res = run_swiglu_ffn_demo(verbose=False)
        self.assertGreater(res["cycles"], 0)
        self.assertEqual(res["branches_taken"], 1.0)
        self.assertGreater(res["cosine_sim"], 0.95)


if __name__ == "__main__":
    unittest.main()
