#!/usr/bin/env python3
"""
Assemble and execute NAM / ENKI-1 CUNEI kernels (MXFP4 MatMul & Mini FlashAttention),
compare results against exact Python FP32 references, and print telemetry & traces.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isa.assembler import assemble_file
from isa.vm import EnkiVM, Matrix, silu_pwl

KERNELS_DIR = Path(__file__).resolve().parent / "kernels"


def ref_matmul_acc(a: Matrix, b: Matrix, c_init: Matrix) -> Matrix:
    m, k_dim, n = len(a), len(a[0]), len(b[0])
    out = [[c_init[r][c] for c in range(n)] for r in range(m)]
    for r in range(m):
        for k in range(k_dim):
            aik = a[r][k]
            for c in range(n):
                out[r][c] += aik * b[k][c]
    return out


def ref_flash_attention(q: Matrix, k: Matrix, v: Matrix) -> Matrix:
    seq, d_k = len(q), len(q[0])
    scale = 1.0 / math.sqrt(d_k)
    scores = [
        [sum(q[i][d] * k[j][d] for d in range(d_k)) * scale for j in range(seq)]
        for i in range(seq)
    ]
    probs: Matrix = []
    for row in scores:
        rmax = max(row)
        exps = [math.exp(x - rmax) for x in row]
        denom = sum(exps)
        probs.append([e / denom for e in exps])
    d_v = len(v[0])
    return [
        [sum(probs[i][j] * v[j][d] for j in range(seq)) for d in range(d_v)]
        for i in range(seq)
    ]


def error_metrics(actual: Matrix, expected: Matrix) -> Tuple[float, float, float]:
    """Return (max_abs_err, rmse, cosine_similarity)."""
    diffs: List[float] = []
    dot = norm_a = norm_e = 0.0
    for ra, re in zip(actual, expected):
        for a, e in zip(ra, re):
            diffs.append(abs(a - e))
            dot += a * e
            norm_a += a * a
            norm_e += e * e
    max_err = max(diffs) if diffs else 0.0
    rmse = math.sqrt(sum(d * d for d in diffs) / max(1, len(diffs)))
    cos_sim = dot / (math.sqrt(norm_a) * math.sqrt(norm_e)) if (norm_a > 0 and norm_e > 0) else 1.0
    return max_err, rmse, cos_sim


def run_matmul_fp4_demo(verbose: bool = True) -> Dict[str, float]:
    rng = random.Random(42)
    m, k_dim, n = 16, 64, 16
    mat_a = [[rng.uniform(-1.5, 1.5) for _ in range(k_dim)] for _ in range(m)]
    mat_b = [[rng.uniform(-1.5, 1.5) for _ in range(n)] for _ in range(k_dim)]
    mat_c0 = [[rng.uniform(-0.5, 0.5) for _ in range(n)] for _ in range(m)]

    ref_c = ref_matmul_acc(mat_a, mat_b, mat_c0)

    program = assemble_file(KERNELS_DIR / "matmul_fp4.cunei")
    vm = EnkiVM()
    vm.bind_global("G0", mat_a, tile_rows=16, tile_cols=32, name="A", dtype_bytes=2)
    vm.bind_global("G1", mat_b, tile_rows=32, tile_cols=16, name="B", dtype_bytes=2)
    vm.bind_global("G2", mat_c0, tile_rows=16, tile_cols=16, name="C", dtype_bytes=4)

    stats = vm.run(program)
    got_c = vm.read_global("G2")
    max_err, rmse, cos_sim = error_metrics(got_c, ref_c)

    peak_ops = stats.total_cycles * stats.sm_peak_fp4_ops_per_cycle
    util_pct = (stats.total_flops / peak_ops) * 100.0 if peak_ops > 0 else 0.0

    if verbose:
        print("=" * 92)
        print("KERNEL 1: NAM/ENKI-1 Tiled OCP MXFP4 MatMul (matmul_fp4.cunei)")
        print(f"  Shape: C[{m}x{n}] = A[{m}x{k_dim}] * B[{k_dim}x{n}] + C[{m}x{n}]  (K_tile=32, MX block=32)")
        print("=" * 92)
        print(vm.format_trace())
        print("-" * 92)
        print(f"  Cycles            : {stats.total_cycles} cycles ({stats.elapsed_ns:.2f} ns @ {stats.clock_ghz:.2f} GHz)")
        print(f"  Stall Cycles      : {stats.stall_cycles} cycles across {stats.barriers_hit} BAR.SYNC")
        print(f"  Total FLOPs       : {stats.total_flops:,} (Tensor: {stats.tensor_flops:,}, SIMT: {stats.simt_flops:,})")
        print(f"  HBM Traffic       : {stats.total_hbm_bytes:,} B (R: {stats.hbm_bytes_read:,} B, W: {stats.hbm_bytes_written:,} B)")
        print(f"  Achieved SM Perf  : {stats.achieved_sm_gflops:.1f} GFLOP/s  (AI = {stats.arithmetic_intensity:.2f} FLOP/B)")
        print(f"  SM FP4 Peak Util  : {util_pct:.2f}% (single-tile launch; latency-dominated)")
        print(f"  Accuracy vs FP32  : max_abs_err={max_err:.4f}, RMSE={rmse:.4f}, cosine_sim={cos_sim:.6f}")
        print()

    return {
        "cycles": float(stats.total_cycles),
        "flops": float(stats.total_flops),
        "max_err": max_err,
        "rmse": rmse,
        "cosine_sim": cos_sim,
        "util_pct": util_pct,
    }


def run_flash_attention_demo(verbose: bool = True) -> Dict[str, float]:
    rng = random.Random(1337)
    seq, d_k = 16, 16
    mat_q = [[rng.uniform(-1.0, 1.0) for _ in range(d_k)] for _ in range(seq)]
    mat_k = [[rng.uniform(-1.0, 1.0) for _ in range(d_k)] for _ in range(seq)]
    mat_v = [[rng.uniform(-1.0, 1.0) for _ in range(d_k)] for _ in range(seq)]
    mat_o = [[0.0 for _ in range(d_k)] for _ in range(seq)]

    ref_o = ref_flash_attention(mat_q, mat_k, mat_v)

    program = assemble_file(KERNELS_DIR / "flash_attention_mini.cunei")
    vm = EnkiVM()
    vm.bind_global("G0", mat_q, tile_rows=16, tile_cols=16, name="Q", dtype_bytes=2)
    vm.bind_global("G1", mat_k, tile_rows=16, tile_cols=16, name="K", dtype_bytes=2)
    vm.bind_global("G2", mat_v, tile_rows=16, tile_cols=16, name="V", dtype_bytes=2)
    vm.bind_global("G3", mat_o, tile_rows=16, tile_cols=16, name="O", dtype_bytes=2)

    stats = vm.run(program)
    got_o = vm.read_global("G3")
    max_err, rmse, cos_sim = error_metrics(got_o, ref_o)

    peak_ops = stats.total_cycles * stats.sm_peak_bf16_ops_per_cycle
    util_pct = (stats.total_flops / peak_ops) * 100.0 if peak_ops > 0 else 0.0

    if verbose:
        print("=" * 92)
        print("KERNEL 2: NAM/ENKI-1 Mini FlashAttention (flash_attention_mini.cunei)")
        print(f"  Shape: Q,K,V,O [{seq}x{d_k}], scale = 1/sqrt({d_k}) = 0.25 (on-chip TMEM fusion)")
        print("=" * 92)
        print(vm.format_trace())
        print("-" * 92)
        print(f"  Cycles            : {stats.total_cycles} cycles ({stats.elapsed_ns:.2f} ns @ {stats.clock_ghz:.2f} GHz)")
        print(f"  Stall Cycles      : {stats.stall_cycles} cycles across {stats.barriers_hit} BAR.SYNC")
        print(f"  Total FLOPs       : {stats.total_flops:,} (Tensor: {stats.tensor_flops:,}, SIMT/SFU: {stats.simt_flops:,})")
        print(f"  HBM Traffic       : {stats.total_hbm_bytes:,} B (R: {stats.hbm_bytes_read:,} B, W: {stats.hbm_bytes_written:,} B)")
        print(f"  Achieved SM Perf  : {stats.achieved_sm_gflops:.1f} GFLOP/s  (AI = {stats.arithmetic_intensity:.2f} FLOP/B)")
        print(f"  SM BF16 Peak Util : {util_pct:.2f}% (single-tile fused attention)")
        print(f"  Accuracy vs FP32  : max_abs_err={max_err:.6f}, RMSE={rmse:.6f}, cosine_sim={cos_sim:.8f}")
        print()

    return {
        "cycles": float(stats.total_cycles),
        "flops": float(stats.total_flops),
        "max_err": max_err,
        "rmse": rmse,
        "cosine_sim": cos_sim,
        "util_pct": util_pct,
    }


def ref_swiglu_ffn(x: Matrix, w_gate: Matrix, w_up: Matrix, iters: int = 2) -> Matrix:
    """Exact FP32 reference for 2-iteration residual SwiGLU FFN."""
    cur = [[v for v in row] for row in x]
    m, k = len(cur), len(cur[0])
    n = len(w_gate)
    for _ in range(iters):
        gate = [[sum(cur[r][d] * w_gate[c][d] for d in range(k)) for c in range(n)] for r in range(m)]
        up = [[sum(cur[r][d] * w_up[c][d] for d in range(k)) for c in range(n)] for r in range(m)]
        for r in range(m):
            for c in range(n):
                cur[r][c] = cur[r][c] + silu_pwl(gate[r][c]) * up[r][c]
    return cur


def run_swiglu_ffn_demo(verbose: bool = True) -> Dict[str, float]:
    rng = random.Random(2026)
    m, k_dim = 16, 32
    mat_x = [[rng.uniform(-0.35, 0.35) for _ in range(k_dim)] for _ in range(m)]
    mat_wg = [[rng.uniform(-0.2, 0.2) for _ in range(k_dim)] for _ in range(k_dim)]
    mat_wu = [[rng.uniform(-0.2, 0.2) for _ in range(k_dim)] for _ in range(k_dim)]
    mat_out = [[0.0 for _ in range(k_dim)] for _ in range(m)]

    ref_out = ref_swiglu_ffn(mat_x, mat_wg, mat_wu, iters=2)

    program = assemble_file(KERNELS_DIR / "swiglu_ffn.cunei")
    vm = EnkiVM()
    vm.bind_global("G0", mat_x, tile_rows=16, tile_cols=32, name="X", dtype_bytes=2)
    vm.bind_global("G1", mat_wg, tile_rows=32, tile_cols=32, name="W_gate", dtype_bytes=2)
    vm.bind_global("G2", mat_wu, tile_rows=32, tile_cols=32, name="W_up", dtype_bytes=2)
    vm.bind_global("G3", mat_out, tile_rows=16, tile_cols=32, name="Out", dtype_bytes=2)

    stats = vm.run(program)
    got_out = vm.read_global("G3")
    max_err, rmse, cos_sim = error_metrics(got_out, ref_out)

    if verbose:
        print("=" * 92)
        print("KERNEL 3: NAM/ENKI-1 CUNEI v2.0 SwiGLU Residual FFN (swiglu_ffn.cunei)")
        print(f"  Shape: X[{m}x{k_dim}], W_gate/W_up[{k_dim}x{k_dim}], 2x LOOP.DEC + TE.QUANT.HAD + ACT.SILU")
        print("=" * 92)
        print(vm.format_trace())
        print("-" * 92)
        print(f"  Cycles            : {stats.total_cycles} cycles ({stats.elapsed_ns:.2f} ns @ {stats.clock_ghz:.2f} GHz)")
        print(f"  Branches Taken    : {stats.branches_taken} (LOOP.DEC hardware loop)")
        print(f"  Total FLOPs       : {stats.total_flops:,} (Tensor: {stats.tensor_flops:,}, SIMT/SFU: {stats.simt_flops:,})")
        print(f"  HBM Traffic       : {stats.total_hbm_bytes:,} B (R: {stats.hbm_bytes_read:,} B, W: {stats.hbm_bytes_written:,} B)")
        print(f"  Accuracy vs FP32  : max_abs_err={max_err:.4f}, RMSE={rmse:.4f}, cosine_sim={cos_sim:.6f}")
        print()

    return {
        "cycles": float(stats.total_cycles),
        "flops": float(stats.total_flops),
        "branches_taken": float(stats.branches_taken),
        "max_err": max_err,
        "rmse": rmse,
        "cosine_sim": cos_sim,
    }


def main() -> int:
    run_matmul_fp4_demo(verbose=True)
    run_flash_attention_demo(verbose=True)
    run_swiglu_ffn_demo(verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
