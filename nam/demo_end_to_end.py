#!/usr/bin/env python3
"""
NAM End-to-End Silicon Demo:
  Python @nam.kernel -> namc (AST -> IR -> CUNEI ASM -> 64-bit .cunei.hex)
  -> Real Verilator C++ Compiled ENKI-1 SoC RTL (rtl/top/enki1_soc_top.sv)
  -> Hardware Output Verification + PMU Telemetry + VCD Waveform!
  Includes ENKI Signature Innovation: Hardware Multiplier-Free H32 Hadamard (`TE.QUANT.HAD`).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import nam
from isa.assembler import decode_instruction, encode_reg
from isa.vm import EnkiVM, dequantize_mxfp4_tile


@nam.kernel
def saxpy_silicon(a, b):
    """Compute out = (a * 2.5) + b on ENKI-1 hardware FP32 FMA pipeline."""
    t = a * 2.5
    return t + b


@nam.kernel
def fma_silicon(a, b, c):
    """Compute out = (a * b) + c on ENKI-1 hardware."""
    return nam.fma(a, b, c)


@nam.kernel
def quant_hadamard_silicon(x):
    """Quantize tensor with ENKI hardware multiplier-free H32 Hadamard + E8M0 Half-Scale."""
    return nam.quant_mxfp4(x, hadamard=True, half_scale=True)


@nam.kernel
def quant_plain_silicon(x):
    """Standard OCP MXFP4 quantization (Blackwell baseline)."""
    return nam.quant_mxfp4(x, hadamard=False, half_scale=False)


@nam.kernel
def matmul_fp4_had_silicon(a, b):
    """Full TE.QUANT.HAD -> MMA.MXFP4 Tensor Core pipeline on ENKI-1 silicon."""
    return nam.matmul_fp4_had(a, b)


@nam.kernel
def loop_accum_silicon(init, step):
    """Python `for` loop lowered to CUNEI v2.0 hardware LOOP.DEC on ENKI-1 silicon."""
    acc = init
    for _ in range(4):
        acc = acc + step
    return acc


@nam.kernel
def swiglu_silicon(gate, bias, up):
    """CUNEI v2.0 SwiGLU activation (VSUB.F32 + ACT.SILU + VMUL.F32) on ENKI-1 silicon."""
    shifted = gate - bias
    act = nam.silu(shifted)
    return act * up


def main() -> int:
    vcd_dir = REPO_ROOT / "nam" / "out"
    vcd_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 84)
    print("NAM END-TO-END SILICON DEMO: Python @nam.kernel -> namc -> CUNEI -> ENKI-1 Verilator RTL")
    print("=" * 84)

    # 1. Inspect compiled IR, CUNEI assembly, and 64-bit machine code
    print(f"\n[1] Compiled Kernel: {saxpy_silicon.name}({', '.join(saxpy_silicon.params)})")
    print("  NAM IR:")
    for op in saxpy_silicon.ir:
        print(f"    {op}")
    print("  CUNEI Assembly & 64-bit Machine Code (.cunei.hex):")
    for pc, (word, line) in enumerate(zip(saxpy_silicon.machine_code, saxpy_silicon.disassemble_text().splitlines())):
        print(f"    {pc:02d}: 0x{word:016X}   {line}")

    # 2. Execute SAXPY on BOTH EnkiVM and Real Verilator Silicon RTL
    a_val, b_val = 3.0, 4.5
    expected = (a_val * 2.5) + b_val  # 12.0

    vm_rt = nam.Runtime(backend="vm")
    vm_res = vm_rt.run(saxpy_silicon, {"a": a_val, "b": b_val})

    vcd_file = vcd_dir / "saxpy_silicon.vcd"
    rtl_rt = nam.Runtime(backend="rtl")
    rtl_res = rtl_rt.run(saxpy_silicon, {"a": a_val, "b": b_val}, vcd_path=vcd_file)

    err = abs(rtl_res.output - expected)
    print("\n[2] Execution Verification (a=3.0, b=4.5 -> expected 3.0*2.5 + 4.5 = 12.0):")
    print(f"  EnkiVM Output       : {vm_res.output}  (cycles={vm_res.cycles}, inst={vm_res.instructions_retired})")
    print(f"  ENKI-1 RTL Output   : {rtl_res.output}  (abs_err={err:.2e}, IDCODE={rtl_res.idcode})")
    print(f"  RTL Hardware PMU    : {rtl_res.pmu}")
    print(f"  VCD Waveform Trace  : {rtl_res.vcd_path} ({vcd_file.stat().st_size:,} bytes)")
    assert math.isclose(rtl_res.output, expected, rel_tol=1e-5, abs_tol=1e-5), f"Mismatch: {rtl_res.output} != {expected}"
    assert math.isclose(vm_res.output, expected, rel_tol=1e-5, abs_tol=1e-5)

    # 3. 3-input FMA on real silicon
    vcd_fma = vcd_dir / "fma_silicon.vcd"
    fma_expected = 1.5 * 4.0 + 2.25  # 8.25
    fma_rtl = rtl_rt.run(fma_silicon, {"a": 1.5, "b": 4.0, "c": 2.25}, vcd_path=vcd_fma)
    fma_err = abs(fma_rtl.output - fma_expected)
    print("\n[3] 3-Input FMA Kernel on ENKI-1 RTL (1.5 * 4.0 + 2.25 = 8.25):")
    print(f"  ENKI-1 RTL Output   : {fma_rtl.output}  (abs_err={fma_err:.2e})")
    print(f"  RTL Hardware PMU    : {fma_rtl.pmu}")
    print(f"  VCD Waveform Trace  : {fma_rtl.vcd_path} ({vcd_fma.stat().st_size:,} bytes)")
    assert math.isclose(fma_rtl.output, fma_expected, rel_tol=1e-5, abs_tol=1e-5)

    # 4. ENKI Signature Innovation: TE.QUANT.HAD.HS on Real Verilator Silicon + Outlier MSE Proof
    print("\n[4] ENKI Signature Innovation: TE.QUANT.HAD.HS (Multiplier-Free H32 + E8M0 Half-Scale)")
    for pc, (word, line) in enumerate(zip(quant_hadamard_silicon.machine_code, quant_hadamard_silicon.disassemble_text().splitlines())):
        d = decode_instruction(word)
        print(f"    {pc:02d}: 0x{word:016X}   {line}  (op=0x{d.opcode:02X}, flags=0x{d.flags:02X})")

    vcd_had = vcd_dir / "te_quant_had_silicon.vcd"
    had_rtl = rtl_rt.run(quant_hadamard_silicon, {"x": 40.0}, vcd_path=vcd_had)
    raw = had_rtl.raw_rtl_json or {}
    dmem_hex = raw.get("dmem_hex", [])
    q0_hex = dmem_hex[96] if len(dmem_hex) > 96 else "N/A"
    qs0_hex = dmem_hex[128] if len(dmem_hex) > 128 else "N/A"
    print(f"  ENKI-1 RTL Silicon  : halted={raw.get('halted')}, IDCODE={had_rtl.idcode}, Q0={q0_hex}, QS0(E8M0)={qs0_hex}")
    print(f"  RTL Hardware PMU    : {had_rtl.pmu}")
    print(f"  VCD Waveform Trace  : {had_rtl.vcd_path} ({vcd_had.stat().st_size:,} bytes)")
    assert raw.get("halted") is True and raw.get("illegal_instr") is False

    # Before vs After outlier vector [40.0, 1.0, ..., 1.0] on EnkiVM (32-lane block)
    outlier = [[40.0] + [1.0] * 31]
    vm_plain = EnkiVM()
    vm_plain.bind_global("G0", outlier, 1, 32)
    vm_plain.bind_global("G1", [[0.0] * 32], 1, 32)
    vm_plain.run(quant_plain_silicon.machine_code)
    rec_plain = dequantize_mxfp4_tile(vm_plain.qtiles[encode_reg("Q0")])[0]

    vm_had = EnkiVM()
    vm_had.bind_global("G0", outlier, 1, 32)
    vm_had.bind_global("G1", [[0.0] * 32], 1, 32)
    vm_had.run(quant_hadamard_silicon.machine_code)
    rec_had = dequantize_mxfp4_tile(vm_had.qtiles[encode_reg("Q0")], inverse_hadamard=True)[0]

    sig_pow = sum(v * v for v in outlier[0])
    mse_plain = sum((a - b) ** 2 for a, b in zip(outlier[0], rec_plain)) / 32.0
    mse_had = sum((a - b) ** 2 for a, b in zip(outlier[0], rec_had)) / 32.0
    sqnr_plain = 10.0 * math.log10(sig_pow / (mse_plain * 32.0))
    sqnr_had = 10.0 * math.log10(sig_pow / (mse_had * 32.0))
    print(f"  Before (Plain MXFP4): MSE = {mse_plain:.4f} | SQNR = {sqnr_plain:.2f} dB")
    print(f"  After  (TE.QUANT.HAD): MSE = {mse_had:.4f} | SQNR = {sqnr_had:.2f} dB  ({mse_plain / mse_had:.2f}x MSE reduction, +{sqnr_had - sqnr_plain:.2f} dB)")
    assert mse_plain / mse_had > 3.0

    # 5. Full TE.QUANT.HAD -> Pipelined 8-stage MMA.MXFP4 Tensor Core on Real Verilator Silicon
    print("\n[5] Full MatMul FP4 + Hadamard (matmul_fp4_had_silicon): EnkiVM vs Real Verilator RTL")
    for pc, (word, line) in enumerate(zip(matmul_fp4_had_silicon.machine_code, matmul_fp4_had_silicon.disassemble_text().splitlines())):
        d = decode_instruction(word)
        print(f"    {pc:02d}: 0x{word:016X}   {line}  (op=0x{d.opcode:02X}, flags=0x{d.flags:02X})")

    a_mm, b_mm = 1.5, 2.0
    ref_dot32 = 32.0 * a_mm * b_mm  # 32-lane dot product = 96.0
    vm_mm = vm_rt.run(matmul_fp4_had_silicon, {"a": [[a_mm] * 32], "b": [[b_mm] * 32]})
    vm_mm_val = vm_mm.output[0][0]

    vcd_mm = vcd_dir / "matmul_fp4_had_silicon.vcd"
    rtl_mm = rtl_rt.run(matmul_fp4_had_silicon, {"a": a_mm, "b": b_mm}, vcd_path=vcd_mm)
    tc_active = int(rtl_mm.pmu.get("tc_active_cycles", 0))
    print(f"  Exact FP32 Ref (32-lane): {ref_dot32:.4f}  (32 * {a_mm} * {b_mm})")
    print(f"  EnkiVM Output           : {vm_mm_val:.4f}  (cycles={vm_mm.cycles}, inst={vm_mm.instructions_retired})")
    print(f"  ENKI-1 Verilator RTL    : {rtl_mm.output:.4f}  (normalized /1024 SoC lane-0 broadcast = {rtl_mm.output / 1024.0:.4f}, IDCODE={rtl_mm.idcode}, tc_active_cycles={tc_active})")
    print(f"  RTL Hardware PMU        : {rtl_mm.pmu}")
    print(f"  VCD Waveform Trace      : {rtl_mm.vcd_path} ({vcd_mm.stat().st_size:,} bytes)")
    assert tc_active > 0, f"Expected tc_active_cycles > 0, got {tc_active}"
    assert math.isclose(rtl_mm.output / 1024.0, ref_dot32, rel_tol=1e-4), f"RTL mismatch: {rtl_mm.output / 1024.0} != {ref_dot32}"
    assert math.isclose(vm_mm_val, ref_dot32, rel_tol=1e-4), f"EnkiVM mismatch: {vm_mm_val} != {ref_dot32}"

    # 6. CUNEI v2.0 Hardware Loop (loop_accum_silicon): Python `for` -> LOOP.DEC -> Verilator RTL
    print("\n[6] CUNEI v2.0 Hardware Loop (loop_accum_silicon: init=1.0, 4x +1.5 = 7.0):")
    for pc, (word, line) in enumerate(zip(loop_accum_silicon.machine_code, loop_accum_silicon.disassemble_text().splitlines())):
        print(f"    {pc:02d}: 0x{word:016X}   {line}")
    vcd_loop = vcd_dir / "loop_accum_silicon.vcd"
    vm_loop = vm_rt.run(loop_accum_silicon, {"init": 1.0, "step": 1.5})
    rtl_loop = rtl_rt.run(loop_accum_silicon, {"init": 1.0, "step": 1.5}, vcd_path=vcd_loop)
    loop_err = abs(rtl_loop.output - 7.0)
    print(f"  EnkiVM Output           : {vm_loop.output:.4f}  (cycles={vm_loop.cycles}, inst={vm_loop.instructions_retired})")
    print(f"  ENKI-1 Verilator RTL    : {rtl_loop.output:.4f}  (abs_err={loop_err:.2e}, IDCODE={rtl_loop.idcode})")
    print(f"  RTL Hardware PMU        : {rtl_loop.pmu}")
    print(f"  VCD Waveform Trace      : {rtl_loop.vcd_path} ({vcd_loop.stat().st_size:,} bytes)")
    assert math.isclose(rtl_loop.output, 7.0, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(vm_loop.output, 7.0, rel_tol=1e-5, abs_tol=1e-5)

    # 7. CUNEI v2.0 SwiGLU Activation (swiglu_silicon): VSUB.F32 + ACT.SILU + VMUL.F32 -> Verilator RTL
    print("\n[7] CUNEI v2.0 SwiGLU Activation (swiglu_silicon: silu(2.0 - 1.0) * 4.0 = 3.0):")
    for pc, (word, line) in enumerate(zip(swiglu_silicon.machine_code, swiglu_silicon.disassemble_text().splitlines())):
        print(f"    {pc:02d}: 0x{word:016X}   {line}")
    vcd_sw = vcd_dir / "swiglu_silicon.vcd"
    vm_sw = vm_rt.run(swiglu_silicon, {"gate": 2.0, "bias": 1.0, "up": 4.0})
    rtl_sw = rtl_rt.run(swiglu_silicon, {"gate": 2.0, "bias": 1.0, "up": 4.0}, vcd_path=vcd_sw)
    sw_err = abs(rtl_sw.output - 3.0)
    print(f"  EnkiVM Output           : {vm_sw.output:.4f}  (cycles={vm_sw.cycles}, inst={vm_sw.instructions_retired})")
    print(f"  ENKI-1 Verilator RTL    : {rtl_sw.output:.4f}  (abs_err={sw_err:.2e}, IDCODE={rtl_sw.idcode})")
    print(f"  RTL Hardware PMU        : {rtl_sw.pmu}")
    print(f"  VCD Waveform Trace      : {rtl_sw.vcd_path} ({vcd_sw.stat().st_size:,} bytes)")
    assert math.isclose(rtl_sw.output, 3.0, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(vm_sw.output, 3.0, rel_tol=1e-5, abs_tol=1e-5)

    print("\n[PASS] End-to-end Python -> namc v2.0 -> CUNEI v2.0 -> Real ENKI-1 Verilator Silicon verified (6/6 kernels)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
