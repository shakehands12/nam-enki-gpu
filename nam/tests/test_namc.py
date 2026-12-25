#!/usr/bin/env python3
"""Unit tests for the NAM high-level compiler (`namc`) and dual-backend Runtime (VM + Verilator RTL)."""

from __future__ import annotations

import math
import random
import tempfile
import unittest
from pathlib import Path

import nam
from isa.assembler import OPCODES, decode_instruction
from isa.run_kernels import error_metrics, ref_flash_attention, ref_matmul_acc


@nam.kernel
def vec_add_kernel(a, b):
    return a + b


@nam.kernel
def saxpy_kernel(a, b):
    t = a * 2.0
    return t + b


@nam.kernel
def fma_kernel(a, b, c):
    return nam.fma(a, b, c)


@nam.kernel
def matmul_fp4_kernel(a, b, c):
    return nam.matmul_fp4(a, b, c, k_tiles=2)


@nam.kernel
def flash_attn_kernel(q, k, v):
    return nam.flash_attention(q, k, v, head_dim=16)


@nam.kernel
def te_quant_had_kernel(x):
    return nam.quant_mxfp4(x, hadamard=True, half_scale=True)


@nam.kernel
def matmul_fp4_had_kernel(a, b):
    return nam.matmul_fp4_had(a, b)


@nam.kernel
def loop_accum_kernel(init, step):
    acc = init
    for _ in range(4):
        acc = acc + step
    return acc


@nam.kernel
def swiglu_kernel(gate, bias, up):
    shifted = gate - bias
    act = nam.silu(shifted)
    return act * up


@nam.kernel
def opt_fold_dce_kernel(x):
    unused = x + 99.0
    y = (x * 2.0) * 3.0
    return y + 1.0


class TestNamCompiler(unittest.TestCase):
    def test_vec_add_compiles_to_cunei_and_hex(self) -> None:
        self.assertEqual(vec_add_kernel.name, "vec_add_kernel")
        self.assertEqual(vec_add_kernel.params, ["a", "b"])
        self.assertGreaterEqual(len(vec_add_kernel.machine_code), 5)
        self.assertEqual(len(vec_add_kernel.hex_lines), len(vec_add_kernel.machine_code))
        opcodes = [decode_instruction(w).opcode for w in vec_add_kernel.machine_code]
        self.assertIn(OPCODES["VADD.F32"], opcodes)
        self.assertEqual(opcodes[-1], OPCODES["HALT"])

        with tempfile.TemporaryDirectory() as tmp:
            hex_file = vec_add_kernel.write_hex(Path(tmp) / "vec_add.cunei.hex")
            lines = hex_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), len(vec_add_kernel.machine_code))
            for line in lines:
                self.assertEqual(len(line), 16)
                int(line, 16)

    def test_vm_backend_vec_add_and_saxpy(self) -> None:
        rt = nam.Runtime(backend="vm")
        a = [1.0, 2.5, -3.0, 4.0]
        b = [0.5, 1.5, 3.0, -1.0]

        r_add = rt.run(vec_add_kernel, {"a": a, "b": b})
        self.assertEqual(r_add.output, [1.5, 4.0, 0.0, 3.0])
        self.assertGreater(r_add.cycles, 0)

        r_saxpy = rt.run(saxpy_kernel, {"a": a, "b": b})
        self.assertEqual(r_saxpy.output, [2.5, 6.5, -3.0, 7.0])
        self.assertGreater(r_saxpy.instructions_retired, 5)

    def test_vm_backend_matmul_fp4_kernel(self) -> None:
        rng = random.Random(7)
        a = [[rng.uniform(-1.5, 1.5) for _ in range(64)] for _ in range(16)]
        b = [[rng.uniform(-1.5, 1.5) for _ in range(16)] for _ in range(64)]
        c0 = [[rng.uniform(-0.5, 0.5) for _ in range(16)] for _ in range(16)]
        ref = ref_matmul_acc(a, b, c0)

        rt = nam.Runtime(backend="vm")
        res = rt.run(matmul_fp4_kernel, {"a": a, "b": b, "c": c0})
        _, rmse, cos_sim = error_metrics(res.output, ref)
        self.assertGreater(cos_sim, 0.98)
        self.assertLess(rmse, 1.5)

    def test_vm_backend_flash_attention_kernel(self) -> None:
        rng = random.Random(99)
        q = [[rng.uniform(-1.0, 1.0) for _ in range(16)] for _ in range(16)]
        k = [[rng.uniform(-1.0, 1.0) for _ in range(16)] for _ in range(16)]
        v = [[rng.uniform(-1.0, 1.0) for _ in range(16)] for _ in range(16)]
        ref = ref_flash_attention(q, k, v)

        rt = nam.Runtime(backend="vm")
        res = rt.run(flash_attn_kernel, {"q": q, "k": k, "v": v})
        max_err, _, cos_sim = error_metrics(res.output, ref)
        self.assertGreater(cos_sim, 0.9999)
        self.assertLess(max_err, 0.01)

    def test_v2_loop_swiglu_and_ir_optimizer_vm(self) -> None:
        rt = nam.Runtime(backend="vm")
        # 1. Counted loop lowering (LOOP.DEC.INIT + LOOP.DEC)
        opcodes = [decode_instruction(w).opcode for w in loop_accum_kernel.machine_code]
        self.assertIn(OPCODES["LOOP.DEC"], opcodes)
        res_loop = rt.run(loop_accum_kernel, {"init": 1.0, "step": 1.5})
        self.assertAlmostEqual(res_loop.output, 7.0, places=5)

        # 2. VSUB.F32 + ACT.SILU + VMUL.F32 (SwiGLU)
        sw_ops = [decode_instruction(w).opcode for w in swiglu_kernel.machine_code]
        self.assertIn(OPCODES["VSUB.F32"], sw_ops)
        self.assertIn(OPCODES["ACT.SILU"], sw_ops)
        # gate=2.0, bias=1.0 -> shifted=1.0 -> silu(1.0)=0.75 -> * up(4.0) = 3.0
        res_sw = rt.run(swiglu_kernel, {"gate": 2.0, "bias": 1.0, "up": 4.0})
        self.assertAlmostEqual(res_sw.output, 3.0, places=5)

        # 3. IR optimizer: constant folding (x*2*3 -> x*6) + DCE (removes `unused`)
        self.assertGreaterEqual(opt_fold_dce_kernel.opt_stats["folded_ops"], 1)
        self.assertGreaterEqual(opt_fold_dce_kernel.opt_stats["dce_removed"], 1)
        res_opt = rt.run(opt_fold_dce_kernel, {"x": 2.0})
        self.assertAlmostEqual(res_opt.output, 13.0, places=5)


class TestVerilatorRTLBackend(unittest.TestCase):
    def test_rtl_backend_vec_add_matches_vm(self) -> None:
        rt_vm = nam.Runtime(backend="vm")
        rt_rtl = nam.Runtime(backend="rtl")

        with tempfile.TemporaryDirectory() as tmp:
            vcd = Path(tmp) / "vec_add.vcd"
            res_vm = rt_vm.run(vec_add_kernel, {"a": 1.5, "b": 2.75})
            res_rtl = rt_rtl.run(vec_add_kernel, {"a": 1.5, "b": 2.75}, vcd_path=vcd)

            self.assertAlmostEqual(res_rtl.output, 4.25, places=5)
            self.assertAlmostEqual(res_rtl.output, res_vm.output, places=5)
            self.assertEqual(res_rtl.idcode, "0xE4C10001")
            self.assertGreater(res_rtl.cycles, 0)
            self.assertGreater(res_rtl.instructions_retired, 0)
            self.assertTrue(vcd.exists() and vcd.stat().st_size > 0)

    def test_rtl_backend_saxpy_and_fma(self) -> None:
        rt_rtl = nam.Runtime(backend="rtl")
        with tempfile.TemporaryDirectory() as tmp:
            vcd1 = Path(tmp) / "saxpy.vcd"
            res_saxpy = rt_rtl.run(saxpy_kernel, {"a": 3.5, "b": -1.25}, vcd_path=vcd1)
            self.assertAlmostEqual(res_saxpy.output, 5.75, places=5)
            self.assertTrue(vcd1.exists() and vcd1.stat().st_size > 0)

            vcd2 = Path(tmp) / "fma.vcd"
            res_fma = rt_rtl.run(fma_kernel, {"a": 2.5, "b": 3.0, "c": 1.5}, vcd_path=vcd2)
            self.assertAlmostEqual(res_fma.output, 9.0, places=5)
            self.assertTrue(vcd2.exists() and vcd2.stat().st_size > 0)

    def test_rtl_backend_te_quant_had_hs(self) -> None:
        rt_rtl = nam.Runtime(backend="rtl")
        with tempfile.TemporaryDirectory() as tmp:
            vcd = Path(tmp) / "te_quant_had.vcd"
            res = rt_rtl.run(te_quant_had_kernel, {"x": 40.0}, vcd_path=vcd)
            self.assertEqual(res.idcode, "0xE4C10001")
            self.assertGreater(res.cycles, 0)
            self.assertGreater(res.instructions_retired, 0)
            self.assertTrue(res.raw_rtl_json and res.raw_rtl_json.get("halted"))
            self.assertFalse(res.raw_rtl_json.get("illegal_instr"))
            self.assertTrue(vcd.exists() and vcd.stat().st_size > 0)

    def test_rtl_backend_matmul_fp4_had_cross_check(self) -> None:
        rt_vm = nam.Runtime(backend="vm")
        rt_rtl = nam.Runtime(backend="rtl")

        a_val, b_val = 1.5, 2.0
        vm_res = rt_vm.run(matmul_fp4_had_kernel, {"a": [[a_val] * 32], "b": [[b_val] * 32]})
        # H32([1.5]*32) = [8.485, 0..0] -> MXFP4 quantizes 8.485 -> 8.0, H32([2.0]*32) = [11.314, 0..0] -> 12.0 -> 8*12=96.0
        self.assertAlmostEqual(vm_res.output[0][0], 32.0 * a_val * b_val, places=3)

        with tempfile.TemporaryDirectory() as tmp:
            vcd = Path(tmp) / "matmul_fp4_had.vcd"
            rtl_res = rt_rtl.run(matmul_fp4_had_kernel, {"a": a_val, "b": b_val}, vcd_path=vcd)
            self.assertEqual(rtl_res.idcode, "0xE4C10001")
            self.assertGreater(rtl_res.pmu.get("tc_active_cycles", 0), 0)
            self.assertAlmostEqual(rtl_res.output / 1024.0, 32.0 * a_val * b_val, places=3)
            self.assertTrue(rtl_res.raw_rtl_json and rtl_res.raw_rtl_json.get("halted"))
            self.assertFalse(rtl_res.raw_rtl_json.get("illegal_instr"))
            self.assertTrue(vcd.exists() and vcd.stat().st_size > 0)

    def test_rtl_backend_v2_loop_accum_and_swiglu(self) -> None:
        rt_rtl = nam.Runtime(backend="rtl")
        with tempfile.TemporaryDirectory() as tmp:
            vcd_loop = Path(tmp) / "loop_accum.vcd"
            res_loop = rt_rtl.run(loop_accum_kernel, {"init": 1.0, "step": 1.5}, vcd_path=vcd_loop)
            self.assertAlmostEqual(res_loop.output, 7.0, places=5)
            self.assertEqual(res_loop.idcode, "0xE4C10001")
            self.assertGreater(res_loop.instructions_retired, 10)
            self.assertTrue(vcd_loop.exists() and vcd_loop.stat().st_size > 0)

            vcd_sw = Path(tmp) / "swiglu.vcd"
            res_sw = rt_rtl.run(swiglu_kernel, {"gate": 2.0, "bias": 1.0, "up": 4.0}, vcd_path=vcd_sw)
            self.assertAlmostEqual(res_sw.output, 3.0, places=5)
            self.assertEqual(res_sw.idcode, "0xE4C10001")
            self.assertTrue(vcd_sw.exists() and vcd_sw.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
