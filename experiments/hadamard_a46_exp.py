#!/usr/bin/env python3
"""
ENKI-1 Experiment #1: Multiplier-Free H32 Hadamard + OCP E8M0 Half-Scale (`TE.QUANT.HAD.HS`)
============================================================================================
Reproducible quantization benchmark demonstrating why standard OCP MXFP4 suffers high MSE
on LLM activation outlier channels, and how ENKI's multiplier-free 5-stage H32 Walsh-Hadamard
transform + clip-aware OCP E8M0 Half-Scale (`scale` vs `scale/2`) dramatically improves
quantization fidelity.

Run:
    python3 experiments/hadamard_a46_exp.py
"""

from __future__ import annotations

import math
import random

OUTLIER_MAGNITUDE = 40.0
SEED = 42

E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def quantize_e2m1(val: float) -> float:
    """Round a scaled scalar to the nearest OCP FP4 E2M1 value."""
    sign = -1.0 if val < 0 else 1.0
    a = abs(val)
    best = min(E2M1_POS, key=lambda q: abs(a - q))
    return sign * best


def e8m0_scale_exp(raw_scale: float) -> int:
    """OCP E8M0 shared exponent: ceil(log2(raw_scale)), clamped to [-127, 127]."""
    if raw_scale <= 0.0:
        return -127
    exp = math.ceil(math.log2(raw_scale))
    return max(-127, min(127, exp))


def mxfp4_quant_dequant_with_exp(vec: list[float], exp: int) -> list[float]:
    scale = math.ldexp(1.0, exp)
    inv_scale = math.ldexp(1.0, -exp)
    return [quantize_e2m1(x * inv_scale) * scale for x in vec]


def mxfp4_quant_dequant(vec: list[float], half_scale: bool = False) -> tuple[list[float], bool]:
    """
    Quantize and dequantize a 32-element block in OCP MXFP4 (E2M1 + E8M0).
    When half_scale=True, evaluates `scale = 2^exp` and `scale/2 = 2^(exp-1)` in parallel
    and selects whichever produces lower block MSE (clip-aware E8M0 half-scale).
    """
    amax = max(abs(x) for x in vec)
    if amax == 0.0:
        return [0.0] * len(vec), False

    exp = e8m0_scale_exp(amax / 6.0)
    dq_full = mxfp4_quant_dequant_with_exp(vec, exp)
    if not half_scale or exp <= -127:
        return dq_full, False

    dq_half = mxfp4_quant_dequant_with_exp(vec, exp - 1)
    mse_full = sum((a - b) ** 2 for a, b in zip(vec, dq_full))
    mse_half = sum((a - b) ** 2 for a, b in zip(vec, dq_half))
    if mse_half < mse_full:
        return dq_half, True
    return dq_full, False


def fwht_h32(vec: list[float]) -> list[float]:
    """32-lane multiplier-free Fast Walsh-Hadamard Transform (5 butterfly stages)."""
    assert len(vec) == 32
    x = list(vec)
    step = 1
    while step < 32:
        for i in range(0, 32, step * 2):
            for j in range(step):
                a = x[i + j]
                b = x[i + j + step]
                x[i + j] = a + b
                x[i + j + step] = a - b
        step *= 2
    inv_sqrt32 = 1.0 / math.sqrt(32.0)
    return [v * inv_sqrt32 for v in x]


def enki_te_quant(vec: list[float], hadamard: bool, half_scale: bool) -> tuple[list[float], bool]:
    """Reference model for ENKI TE.QUANT[.HAD][.HS]."""
    work = fwht_h32(vec) if hadamard else list(vec)
    dq, hs_won = mxfp4_quant_dequant(work, half_scale=half_scale)
    rec = fwht_h32(dq) if hadamard else dq
    return rec, hs_won


def metrics(orig: list[float], rec: list[float]) -> tuple[float, float]:
    """Return (MSE, SQNR in dB)."""
    sig_pow = sum(x * x for x in orig)
    err_pow = sum((a - b) ** 2 for a, b in zip(orig, rec))
    mse = err_pow / len(orig)
    sqnr_db = 10.0 * math.log10(sig_pow / err_pow) if err_pow > 0 else 99.0
    return mse, sqnr_db


def run_vector_test(title: str, vec: list[float]) -> dict[str, float]:
    print(f"\n=== {title} ===")
    print(f"  Input summary: max={max(abs(x) for x in vec):.2f}, mean(|x|)={sum(abs(x) for x in vec)/32:.2f}")

    base_rec, _ = enki_te_quant(vec, hadamard=False, half_scale=False)
    hs_rec, hs_only_won = enki_te_quant(vec, hadamard=False, half_scale=True)
    had_rec, _ = enki_te_quant(vec, hadamard=True, half_scale=False)
    had_hs_rec, had_hs_won = enki_te_quant(vec, hadamard=True, half_scale=True)

    mse_b, sqnr_b = metrics(vec, base_rec)
    mse_hs, sqnr_hs = metrics(vec, hs_rec)
    mse_h, sqnr_h = metrics(vec, had_rec)
    mse_hhs, sqnr_hhs = metrics(vec, had_hs_rec)

    print(f"  1) Standard Blackwell MXFP4   : MSE = {mse_b:8.4f} | SQNR = {sqnr_b:5.2f} dB")
    print(f"  2) E8M0 Half-Scale (only)     : MSE = {mse_hs:8.4f} | SQNR = {sqnr_hs:5.2f} dB  (HS={hs_only_won})")
    print(f"  3) ENKI TE.QUANT.HAD (H32)    : MSE = {mse_h:8.4f} | SQNR = {sqnr_h:5.2f} dB  ({mse_b/max(mse_h,1e-9):.2f}x lower MSE)")
    print(f"  4) ENKI TE.QUANT.HAD.HS       : MSE = {mse_hhs:8.4f} | SQNR = {sqnr_hhs:5.2f} dB  ({mse_b/max(mse_hhs,1e-9):.2f}x lower MSE, HS={had_hs_won})")
    return {
        "mse_base": mse_b, "sqnr_base": sqnr_b,
        "mse_had": mse_h, "sqnr_had": sqnr_h,
        "mse_had_hs": mse_hhs, "sqnr_had_hs": sqnr_hhs,
    }


def run_benchmark_suite(trials: int = 200) -> dict[str, float]:
    """Benchmark H32 + E8M0 Half-Scale across 200 random LLM outlier vectors and dot products."""
    rng = random.Random(SEED)
    mse_b_list, mse_h_list, mse_hhs_list = [], [], []
    sqnr_b_list, sqnr_h_list, sqnr_hhs_list = [], [], []
    dot_err_b, dot_err_h, dot_err_hhs = [], [], []
    hs_wins_vec = 0
    hs_wins_dot = 0

    for _ in range(trials):
        a = [rng.gauss(0.0, 1.0) for _ in range(32)]
        b = [rng.gauss(0.0, 1.0) for _ in range(32)]
        a[rng.randrange(32)] = rng.choice([-1.0, 1.0]) * OUTLIER_MAGNITUDE

        # Vector reconstruction
        rb, _ = enki_te_quant(a, hadamard=False, half_scale=False)
        rh, _ = enki_te_quant(a, hadamard=True, half_scale=False)
        rhhs, won = enki_te_quant(a, hadamard=True, half_scale=True)
        if won:
            hs_wins_vec += 1

        mb, sb = metrics(a, rb)
        mh, sh = metrics(a, rh)
        mhhs, shhs = metrics(a, rhhs)
        mse_b_list.append(mb); sqnr_b_list.append(sb)
        mse_h_list.append(mh); sqnr_h_list.append(sh)
        mse_hhs_list.append(mhhs); sqnr_hhs_list.append(shhs)

        # Orthogonal dot-product (no inverse Hadamard needed: dot(H32(a), H32(b)) == dot(a, b))
        exact_dot = sum(x * y for x, y in zip(a, b))
        qa_b, _ = mxfp4_quant_dequant(a, half_scale=False)
        qb_b, _ = mxfp4_quant_dequant(b, half_scale=False)
        dot_err_b.append(abs(exact_dot - sum(x * y for x, y in zip(qa_b, qb_b))))

        ha, hb = fwht_h32(a), fwht_h32(b)
        qa_h, _ = mxfp4_quant_dequant(ha, half_scale=False)
        qb_h, _ = mxfp4_quant_dequant(hb, half_scale=False)
        dot_err_h.append(abs(exact_dot - sum(x * y for x, y in zip(qa_h, qb_h))))

        qa_hhs, w_a = mxfp4_quant_dequant(ha, half_scale=True)
        qb_hhs, w_b = mxfp4_quant_dequant(hb, half_scale=True)
        if w_a or w_b:
            hs_wins_dot += 1
        dot_err_hhs.append(abs(exact_dot - sum(x * y for x, y in zip(qa_hhs, qb_hhs))))

    avg_mse_b = sum(mse_b_list) / trials
    avg_mse_h = sum(mse_h_list) / trials
    avg_mse_hhs = sum(mse_hhs_list) / trials
    avg_sqnr_b = sum(sqnr_b_list) / trials
    avg_sqnr_h = sum(sqnr_h_list) / trials
    avg_sqnr_hhs = sum(sqnr_hhs_list) / trials
    mae_b = sum(dot_err_b) / trials
    mae_h = sum(dot_err_h) / trials
    mae_hhs = sum(dot_err_hhs) / trials

    print(f"\n=== {trials} Random LLM Outlier Vectors & Dot-Products (Outlier = {OUTLIER_MAGNITUDE}) ===")
    print(f"  Standard Blackwell MXFP4 : Mean MSE = {avg_mse_b:.4f} | Mean SQNR = {avg_sqnr_b:.2f} dB | Dot MAE = {mae_b:.4f}")
    print(f"  ENKI TE.QUANT.HAD (H32)  : Mean MSE = {avg_mse_h:.4f} | Mean SQNR = {avg_sqnr_h:.2f} dB | Dot MAE = {mae_h:.4f}  ({avg_mse_b/avg_mse_h:.2f}x MSE gain)")
    print(f"  ENKI TE.QUANT.HAD.HS     : Mean MSE = {avg_mse_hhs:.4f} | Mean SQNR = {avg_sqnr_hhs:.2f} dB | Dot MAE = {mae_hhs:.4f}  ({avg_mse_b/avg_mse_hhs:.2f}x MSE gain)")
    print(f"  E8M0 Half-Scale win rate : {hs_wins_vec}/{trials} vectors ({100*hs_wins_vec/trials:.1f}%), {hs_wins_dot}/{trials} dot-pairs ({100*hs_wins_dot/trials:.1f}%)")

    return {
        "avg_mse_base": avg_mse_b,
        "avg_mse_had": avg_mse_h,
        "avg_mse_had_hs": avg_mse_hhs,
        "avg_sqnr_base": avg_sqnr_b,
        "avg_sqnr_had": avg_sqnr_h,
        "avg_sqnr_had_hs": avg_sqnr_hhs,
        "dot_mae_base": mae_b,
        "dot_mae_had": mae_h,
        "dot_mae_had_hs": mae_hhs,
        "hs_win_rate_pct": 100.0 * hs_wins_vec / trials,
    }


if __name__ == "__main__":
    v_simple = [OUTLIER_MAGNITUDE] + [1.0] * 31
    run_vector_test(f"Test 1: Single Outlier Vector [{OUTLIER_MAGNITUDE}, 1, 1, ..., 1]", v_simple)

    rng = random.Random(SEED)
    v_llm = [rng.gauss(0.0, 1.0) for _ in range(32)]
    v_llm[7] = OUTLIER_MAGNITUDE
    run_vector_test(f"Test 2: Realistic LLM Activation (Channel #7 = {OUTLIER_MAGNITUDE})", v_llm)

    # Test 3: Clip-boundary vector where E8M0 Half-Scale wins dramatically
    v_hs = [rng.gauss(0.0, 1.0) for _ in range(32)]
    v_hs[0] = 6.3  # amax=6.3 -> scale/2=1.0 beats scale=2.0
    run_vector_test("Test 3: E8M0 Half-Scale Boundary Vector (amax=6.3 -> scale/2 wins)", v_hs)

    run_benchmark_suite(200)
