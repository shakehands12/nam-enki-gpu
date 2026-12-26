#!/usr/bin/env python3
"""
ENKI-1 End-to-End Mini-Transformer Forward Pass on Real Verilator RTL Silicon
==============================================================================
Executes a complete 1-layer Transformer block (seq_len=4, d_model=32, d_ff=32)
100% on real Verilator 5.032 compiled ENKI-1 SoC silicon (`verilator/build/enki1_rtl_sim`)
using assembled 64-bit CUNEI v2.0 programs (`isa/assembler.py`):
  1. Q, K, V projections  : 32-lane VTILE -> TE.QUANT[.HAD.HS] -> MMA.MXFP4 (u_tc)
  2. Attention + Softmax  : 32-lane Q*K^T -> 1/sqrt(32) -> Hardware SOFTMAX.ROW (softmax_row_unit)
  3. Context + Residual 1 : Attn * V + X -> Hardware VMUL.F32 / VADD.F32 (fp32_fma_pipe)
  4. SwiGLU FFN + Res 2   : Gate/Up MMA.MXFP4 -> Hardware ACT.SILU * Up -> Down MMA.MXFP4 -> + H

Runs an A/B benchmark comparing:
  - Mode A: Standard OCP MXFP4 (`TE.QUANT` — Blackwell baseline)
  - Mode B: ENKI Signature Innovation (`TE.QUANT.HAD.HS` — Multiplier-Free H32 + E8M0 Half-Scale)

Compares both modes against TWO transparent FP32 golden references:
  1. True FP32 Golden (exact math.exp softmax + exact x / (1 + exp(-x)) SiLU)
  2. FP32 + Hardware Hard-SiLU Golden (exact math.exp softmax + ENKI ACT.SILU PWL)

Writes `reports/mini_transformer_silicon_report.json` and `.md` plus `.vcd` waveforms in `nam/out/`.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isa.assembler import assemble
from isa.vm import silu_pwl
from nam.runtime import Runtime

Matrix = List[List[float]]

SEQ_LEN = 4
D_MODEL = 32
D_FF = 32
SEED = 2026
INV_SQRT_32 = 1.0 / math.sqrt(D_MODEL)  # 0.176776695... -> BF16 #0.1767578


# ---------------------------------------------------------------------------
# Deterministic Seeded Weights & Outlier-Bearing Input Tensor
# ---------------------------------------------------------------------------
def build_transformer_inputs(seed: int = SEED) -> Tuple[Matrix, Dict[str, Matrix]]:
    """
    Build deterministic input X [4x32] with realistic LLM activation outliers
    (N(0, 0.6) + 2 strong outlier channels ~ +/-10.0 per token) and Xavier-scaled
    weights W_Q, W_K, W_V, W_gate, W_up, W_down [32x32].
    """
    rng = random.Random(seed)
    std_attn = 1.0 / math.sqrt(D_MODEL)       # ~0.1768 (Xavier)
    std_ffn = 0.5 / math.sqrt(D_MODEL)        # ~0.0884 (residual-scaled SwiGLU init)

    def rand_mat(rows: int, cols: int, std: float) -> Matrix:
        return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]

    x = rand_mat(SEQ_LEN, D_MODEL, 0.6)
    # Inject 2 realistic LLM outlier channels per token
    outlier_channels = [(3, 10.5, 19, -9.5), (3, -10.0, 19, 10.0), (3, 9.8, 19, -10.2), (3, -10.4, 19, 9.6)]
    for t, (c1, v1, c2, v2) in enumerate(outlier_channels):
        x[t][c1] = v1
        x[t][c2] = v2

    weights = {
        "W_Q": rand_mat(D_MODEL, D_MODEL, std_attn),
        "W_K": rand_mat(D_MODEL, D_MODEL, std_attn),
        "W_V": rand_mat(D_MODEL, D_MODEL, std_attn),
        "W_gate": rand_mat(D_MODEL, D_FF, std_ffn),
        "W_up": rand_mat(D_MODEL, D_FF, std_ffn),
        "W_down": rand_mat(D_FF, D_MODEL, std_ffn),
    }
    return x, weights


# ---------------------------------------------------------------------------
# Exact FP32 Golden References (True SiLU & Hardware PWL Hard-SiLU)
# ---------------------------------------------------------------------------
def _matmul_ref(a: Matrix, b: Matrix) -> Matrix:
    m, k, n = len(a), len(a[0]), len(b[0])
    return [[sum(a[r][d] * b[d][c] for d in range(k)) for c in range(n)] for r in range(m)]


def _softmax_ref(scores: Matrix) -> Matrix:
    out: Matrix = []
    for row in scores:
        rmax = max(row)
        exps = [math.exp(v - rmax) for v in row]
        denom = sum(exps)
        out.append([e / denom for e in exps])
    return out


def _silu_exact(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def run_fp32_golden(x: Matrix, weights: Dict[str, Matrix], *, use_hw_silu: bool = False) -> Dict[str, Matrix]:
    q = _matmul_ref(x, weights["W_Q"])
    k = _matmul_ref(x, weights["W_K"])
    v = _matmul_ref(x, weights["W_V"])

    # Scaled dot-product attention
    scores = [
        [sum(q[i][d] * k[j][d] for d in range(D_MODEL)) * INV_SQRT_32 for j in range(SEQ_LEN)]
        for i in range(SEQ_LEN)
    ]
    attn = _softmax_ref(scores)
    ctx = _matmul_ref(attn, v)
    h = [[x[i][d] + ctx[i][d] for d in range(D_MODEL)] for i in range(SEQ_LEN)]

    # SwiGLU FFN + Residual 2
    gate = _matmul_ref(h, weights["W_gate"])
    up = _matmul_ref(h, weights["W_up"])
    act_fn = silu_pwl if use_hw_silu else _silu_exact
    m = [[act_fn(gate[i][d]) * up[i][d] for d in range(D_FF)] for i in range(SEQ_LEN)]
    down = _matmul_ref(m, weights["W_down"])
    y = [[h[i][d] + down[i][d] for d in range(D_MODEL)] for i in range(SEQ_LEN)]

    return {"Q": q, "K": k, "V": v, "Attn": attn, "H": h, "Gate": gate, "Up": up, "M": m, "Down": down, "Y": y}


def compute_metrics(actual: Matrix, expected: Matrix) -> Dict[str, float]:
    diffs: List[float] = []
    sig_pow = err_pow = dot = na = ne = 0.0
    for ra, re in zip(actual, expected):
        for a, e in zip(ra, re):
            d = a - e
            diffs.append(abs(d))
            err_pow += d * d
            sig_pow += e * e
            dot += a * e
            na += a * a
            ne += e * e
    n = max(1, len(diffs))
    mse = err_pow / n
    rmse = math.sqrt(mse)
    max_err = max(diffs) if diffs else 0.0
    sqnr_db = 10.0 * math.log10(sig_pow / err_pow) if err_pow > 0.0 else 99.0
    cos_sim = dot / (math.sqrt(na) * math.sqrt(ne)) if (na > 0.0 and ne > 0.0) else 1.0
    return {
        "mse": round(mse, 6),
        "rmse": round(rmse, 6),
        "sqnr_db": round(sqnr_db, 4),
        "cosine_sim": round(cos_sim, 6),
        "max_abs_err": round(max_err, 6),
    }


# ---------------------------------------------------------------------------
# Silicon PMU Aggregator & Verilator RTL Layer Primitives
# ---------------------------------------------------------------------------
@dataclass
class SiliconPMU:
    cycles: int = 0
    inst_retired: int = 0
    tc_active_cycles: int = 0
    hbm_ops: int = 0
    rtl_dispatches: int = 0

    def add(self, rtl_json: Dict[str, Any]) -> None:
        pmu = rtl_json.get("pmu", {})
        self.cycles += int(pmu.get("cycles", 0))
        self.inst_retired += int(pmu.get("inst_retired", 0))
        self.tc_active_cycles += int(pmu.get("tc_active_cycles", 0))
        self.hbm_ops += int(pmu.get("hbm_ops", 0))
        self.rtl_dispatches += 1

    def to_dict(self) -> Dict[str, int]:
        return {
            "cycles": self.cycles,
            "inst_retired": self.inst_retired,
            "tc_active_cycles": self.tc_active_cycles,
            "hbm_ops": self.hbm_ops,
            "rtl_dispatches": self.rtl_dispatches,
        }


class EnkiSiliconTransformer:
    """Executes every layer of a 1-layer Mini-Transformer on real Verilator ENKI-1 RTL."""

    def __init__(self, rt: Runtime, mode: str, vcd_dir: Path) -> None:
        assert mode in ("mxfp4", "had_hs")
        self.rt = rt
        self.mode = mode
        self.vcd_dir = vcd_dir
        self.pmu = SiliconPMU()
        self.vcds: Dict[str, str] = {}
        self._prog_cache: Dict[str, List[int]] = {}

    def _assemble_cached(self, key: str, src: str) -> List[int]:
        if key not in self._prog_cache:
            self._prog_cache[key] = assemble(src)
        return self._prog_cache[key]

    def _quant_mnemonic(self) -> str:
        return "TE.QUANT.HAD.HS" if self.mode == "had_hs" else "TE.QUANT"

    def _matmul_32_rtl(
        self,
        a_mat: Matrix,
        w_mat: Matrix,
        *,
        vcd_tag: Optional[str] = None,
    ) -> Matrix:
        """
        Compute Y = A[M x 32] @ W[32 x N] on real ENKI-1 RTL using 32-lane VTILE +
        TE.QUANT[.HAD.HS] + 8-stage MMA.MXFP4 (batched 7 weight columns per RTL call).
        """
        m_rows = len(a_mat)
        n_cols = len(w_mat[0])
        w_cols = [[w_mat[k][j] for k in range(32)] for j in range(n_cols)]
        q_op = self._quant_mnemonic()
        out: Matrix = [[0.0] * n_cols for _ in range(m_rows)]

        for t in range(m_rows):
            for j0 in range(0, n_cols, 7):
                batch_k = min(7, n_cols - j0)
                prog_key = f"mm_{self.mode}_{batch_k}"
                lines = [f"{q_op} Q0, S0, 32"]
                for b in range(batch_k):
                    lines.append(f"{q_op} Q{b + 1}, S{b + 1}, 32")
                    lines.append(f"MMA.MXFP4.ZERO T{b}, Q0, Q{b + 1}")
                    if self.mode == "had_hs":
                        # Hardware H32 is unnormalized (dot(H32(a),H32(b)) == 32 * dot(a,b));
                        # scale by exact 1/32 = 0.03125 (2^-5) directly on hardware FP32 FMA.
                        lines.append(f"VMUL.F32 T{b}, T{b}, #0.03125")
                lines.append("HALT")
                words = self._assemble_cached(prog_key, "\n".join(lines))

                vtiles: Dict[str, List[float]] = {"0": a_mat[t]}
                for b in range(batch_k):
                    vtiles[str(b + 1)] = w_cols[j0 + b]

                vcd_p: Optional[Path] = None
                if vcd_tag and t == 0 and j0 == 0:
                    vcd_p = self.vcd_dir / f"{vcd_tag}.vcd"
                    self.vcds[vcd_tag] = str(vcd_p)

                res = self.rt.run_cunei_rtl(words, vtile_f32=vtiles, vcd_path=vcd_p)
                self.pmu.add(res)
                dmem = res["dmem_f32"]
                for b in range(batch_k):
                    out[t][j0 + b] = float(dmem[64 + b])  # T0..T6 = DMEM 64..70
        return out

    def _attention_softmax_rtl(
        self,
        q_mat: Matrix,
        k_mat: Matrix,
        *,
        vcd_tag: Optional[str] = None,
    ) -> Matrix:
        """
        Compute Attn = SOFTMAX.ROW((Q @ K^T) / sqrt(32)) on real ENKI-1 RTL:
        - 32-lane Q[i], K[0..3] via VTILE[0..4] -> TE.QUANT[.HAD.HS] -> MMA.MXFP4
        - 1/32 (if had_hs) + 1/sqrt(32) (#0.1767578) via hardware VMUL.F32
        - Real hardware SOFTMAX.ROW (rtl/arith/softmax_row_unit.sv) on R0..R3 -> S0..S3
        """
        q_op = self._quant_mnemonic()
        lines = [f"{q_op} Q0, S0, 32"]
        for j in range(SEQ_LEN):
            lines.append(f"{q_op} Q{j + 1}, S{j + 1}, 32")
            lines.append(f"MMA.MXFP4.ZERO T{j}, Q0, Q{j + 1}")
            if self.mode == "had_hs":
                lines.append(f"VMUL.F32 T{j}, T{j}, #0.03125")
            lines.append(f"VMUL.F32 R{j}, T{j}, #0.1767578")
        lines.append("SOFTMAX.ROW S0, R0")
        lines.append("HALT")
        words = self._assemble_cached(f"attn_{self.mode}", "\n".join(lines))

        attn: Matrix = []
        for i in range(SEQ_LEN):
            vtiles = {"0": q_mat[i]}
            for j in range(SEQ_LEN):
                vtiles[str(j + 1)] = k_mat[j]

            vcd_p: Optional[Path] = None
            if vcd_tag and i == 0:
                vcd_p = self.vcd_dir / f"{vcd_tag}.vcd"
                self.vcds[vcd_tag] = str(vcd_p)

            res = self.rt.run_cunei_rtl(words, vtile_f32=vtiles, vcd_path=vcd_p)
            self.pmu.add(res)
            dmem = res["dmem_f32"]
            attn.append([float(dmem[32 + j]) for j in range(SEQ_LEN)])  # S0..S3 = DMEM 32..35
        return attn

    def _attn_v_residual_rtl(self, attn: Matrix, v_mat: Matrix, x_mat: Matrix) -> Matrix:
        """
        Compute H = X + Attn @ V on real ENKI-1 hardware FP32 FMA pipeline (`u_fma`),
        batched 8 feature dimensions per RTL dispatch (65 CUNEI instructions/call).
        """
        lines: List[str] = []
        for k in range(8):
            for j in range(SEQ_LEN):
                lines.append(f"VMUL.F32 T0, G{j}, S{j * 8 + k}")
                lines.append(f"VADD.F32 R{k}, R{k}, T0")
        lines.append("HALT")
        words = self._assemble_cached("attn_v_res_8", "\n".join(lines))

        h_out: Matrix = [[0.0] * D_MODEL for _ in range(SEQ_LEN)]
        for i in range(SEQ_LEN):
            for d0 in range(0, D_MODEL, 8):
                dmem_in: Dict[str, float] = {}
                for j in range(SEQ_LEN):
                    dmem_in[str(160 + j)] = attn[i][j]  # G0..G3
                for k in range(8):
                    dmem_in[str(k)] = x_mat[i][d0 + k]  # R0..R7
                    for j in range(SEQ_LEN):
                        dmem_in[str(32 + j * 8 + k)] = v_mat[j][d0 + k]  # S0..S31
                res = self.rt.run_cunei_rtl(words, dmem_f32=dmem_in)
                self.pmu.add(res)
                dmem = res["dmem_f32"]
                for k in range(8):
                    h_out[i][d0 + k] = float(dmem[k])
        return h_out

    def _swiglu_act_rtl(self, gate: Matrix, up: Matrix, *, vcd_tag: Optional[str] = None) -> Matrix:
        """Compute M = ACT.SILU(Gate) * Up on real ENKI-1 hardware (16 elements/dispatch)."""
        lines: List[str] = []
        for k in range(16):
            lines.append(f"ACT.SILU R{k}, S{k}")
            lines.append(f"VMUL.F32 R{k}, R{k}, S{16 + k}")
        lines.append("HALT")
        words = self._assemble_cached("swiglu_16", "\n".join(lines))

        m_out: Matrix = [[0.0] * D_FF for _ in range(SEQ_LEN)]
        for i in range(SEQ_LEN):
            for d0 in range(0, D_FF, 16):
                dmem_in: Dict[str, float] = {}
                for k in range(16):
                    dmem_in[str(32 + k)] = gate[i][d0 + k]      # S0..S15
                    dmem_in[str(48 + k)] = up[i][d0 + k]        # S16..S31

                vcd_p: Optional[Path] = None
                if vcd_tag and i == 0 and d0 == 0:
                    vcd_p = self.vcd_dir / f"{vcd_tag}.vcd"
                    self.vcds[vcd_tag] = str(vcd_p)

                res = self.rt.run_cunei_rtl(words, dmem_f32=dmem_in, vcd_path=vcd_p)
                self.pmu.add(res)
                dmem = res["dmem_f32"]
                for k in range(16):
                    m_out[i][d0 + k] = float(dmem[k])
        return m_out

    def _residual_add_rtl(self, a_mat: Matrix, b_mat: Matrix) -> Matrix:
        """Compute Y = A + B on real ENKI-1 hardware VADD.F32 (16 elements/dispatch)."""
        lines = [f"VADD.F32 R{k}, S{k}, S{16 + k}" for k in range(16)] + ["HALT"]
        words = self._assemble_cached("vadd_16", "\n".join(lines))

        y_out: Matrix = [[0.0] * D_MODEL for _ in range(SEQ_LEN)]
        for i in range(SEQ_LEN):
            for d0 in range(0, D_MODEL, 16):
                dmem_in: Dict[str, float] = {}
                for k in range(16):
                    dmem_in[str(32 + k)] = a_mat[i][d0 + k]
                    dmem_in[str(48 + k)] = b_mat[i][d0 + k]
                res = self.rt.run_cunei_rtl(words, dmem_f32=dmem_in)
                self.pmu.add(res)
                dmem = res["dmem_f32"]
                for k in range(16):
                    y_out[i][d0 + k] = float(dmem[k])
        return y_out

    def forward(self, x: Matrix, weights: Dict[str, Matrix]) -> Dict[str, Matrix]:
        vcd_q = "transformer_qproj_had_hs" if self.mode == "had_hs" else None
        vcd_a = "transformer_attn_had_hs" if self.mode == "had_hs" else None
        vcd_s = "transformer_swiglu" if self.mode == "had_hs" else None

        q = self._matmul_32_rtl(x, weights["W_Q"], vcd_tag=vcd_q)
        k = self._matmul_32_rtl(x, weights["W_K"])
        v = self._matmul_32_rtl(x, weights["W_V"])

        attn = self._attention_softmax_rtl(q, k, vcd_tag=vcd_a)
        h = self._attn_v_residual_rtl(attn, v, x)

        gate = self._matmul_32_rtl(h, weights["W_gate"])
        up = self._matmul_32_rtl(h, weights["W_up"])
        m = self._swiglu_act_rtl(gate, up, vcd_tag=vcd_s)
        down = self._matmul_32_rtl(m, weights["W_down"])
        y = self._residual_add_rtl(h, down)

        return {"Q": q, "K": k, "V": v, "Attn": attn, "H": h, "Gate": gate, "Up": up, "M": m, "Down": down, "Y": y}


# ---------------------------------------------------------------------------
# End-to-End A/B Runner & Report Generator
# ---------------------------------------------------------------------------
def run_ab_benchmark(write_reports: bool = True, verbose: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    x, weights = build_transformer_inputs(SEED)

    golden_true = run_fp32_golden(x, weights, use_hw_silu=False)
    golden_hw_silu = run_fp32_golden(x, weights, use_hw_silu=True)

    rt = Runtime(backend="rtl")
    vcd_dir = REPO_ROOT / "nam" / "out"
    vcd_dir.mkdir(parents=True, exist_ok=True)

    runner_a = EnkiSiliconTransformer(rt, mode="mxfp4", vcd_dir=vcd_dir)
    out_a = runner_a.forward(x, weights)

    runner_b = EnkiSiliconTransformer(rt, mode="had_hs", vcd_dir=vcd_dir)
    out_b = runner_b.forward(x, weights)

    elapsed_s = round(time.perf_counter() - t0, 3)

    # Compute per-stage diagnostics against both golden references
    stages = ("Q", "K", "V", "Attn", "H", "Gate", "Up", "M", "Down", "Y")
    metrics_a_true = {s: compute_metrics(out_a[s], golden_true[s]) for s in stages}
    metrics_b_true = {s: compute_metrics(out_b[s], golden_true[s]) for s in stages}
    metrics_a_hwsilu = {s: compute_metrics(out_a[s], golden_hw_silu[s]) for s in stages}
    metrics_b_hwsilu = {s: compute_metrics(out_b[s], golden_hw_silu[s]) for s in stages}

    mse_gain_true = round(metrics_a_true["Y"]["mse"] / max(metrics_b_true["Y"]["mse"], 1e-12), 2)
    sqnr_gain_true = round(metrics_b_true["Y"]["sqnr_db"] - metrics_a_true["Y"]["sqnr_db"], 2)
    mse_gain_hwsilu = round(metrics_a_hwsilu["Y"]["mse"] / max(metrics_b_hwsilu["Y"]["mse"], 1e-12), 2)
    sqnr_gain_hwsilu = round(metrics_b_hwsilu["Y"]["sqnr_db"] - metrics_a_hwsilu["Y"]["sqnr_db"], 2)

    vcd_info = {
        tag: {
            "path": str(Path(p).relative_to(REPO_ROOT)),
            "bytes": Path(p).stat().st_size if Path(p).exists() else 0,
        }
        for tag, p in runner_b.vcds.items()
    }

    report: Dict[str, Any] = {
        "benchmark": "ENKI-1 End-to-End Mini-Transformer Silicon Forward Pass (Verilator 5.032)",
        "config": {
            "seq_len": SEQ_LEN,
            "d_model": D_MODEL,
            "d_ff": D_FF,
            "seed": SEED,
            "outlier_channels": [3, 19],
            "outlier_magnitude": 10.0,
            "simulator": "verilator/build/enki1_rtl_sim",
        },
        "elapsed_wall_seconds": elapsed_s,
        "mode_a_mxfp4": {
            "label": "Standard OCP MXFP4 (TE.QUANT)",
            "pmu": runner_a.pmu.to_dict(),
            "vs_true_fp32_golden": metrics_a_true,
            "vs_fp32_hw_silu_golden": metrics_a_hwsilu,
        },
        "mode_b_had_hs": {
            "label": "ENKI TE.QUANT.HAD.HS (H32 + E8M0 Half-Scale)",
            "pmu": runner_b.pmu.to_dict(),
            "vs_true_fp32_golden": metrics_b_true,
            "vs_fp32_hw_silu_golden": metrics_b_hwsilu,
        },
        "ab_improvement": {
            "vs_true_fp32_golden": {
                "y_mse_reduction_x": mse_gain_true,
                "y_sqnr_gain_db": sqnr_gain_true,
                "q_mse_reduction_x": round(metrics_a_true["Q"]["mse"] / max(metrics_b_true["Q"]["mse"], 1e-12), 2),
                "attn_mse_reduction_x": round(metrics_a_true["Attn"]["mse"] / max(metrics_b_true["Attn"]["mse"], 1e-12), 2),
            },
            "vs_fp32_hw_silu_golden": {
                "y_mse_reduction_x": mse_gain_hwsilu,
                "y_sqnr_gain_db": sqnr_gain_hwsilu,
            },
        },
        "vcd_waveforms": vcd_info,
    }

    if write_reports:
        reports_dir = REPO_ROOT / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        json_path = reports_dir / "mini_transformer_silicon_report.json"
        md_path = reports_dir / "mini_transformer_silicon_report.md"
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        md_path.write_text(_render_markdown_report(report), encoding="utf-8")

    if verbose:
        print("=" * 96)
        print("ENKI-1 MINI-TRANSFORMER SILICON A/B BENCHMARK (100% REAL VERILATOR RTL)")
        print(f"  Config: seq_len={SEQ_LEN}, d_model={D_MODEL}, d_ff={D_FF}, seed={SEED}, 2 outlier ch (~+/-10.0)")
        print("=" * 96)
        print("\n[1] Output Y Accuracy vs True FP32 Golden (exact math.exp Softmax + exact SiLU):")
        ya_t, yb_t = metrics_a_true["Y"], metrics_b_true["Y"]
        print(f"  Mode A (Plain MXFP4)   : MSE={ya_t['mse']:.6f} | SQNR={ya_t['sqnr_db']:6.2f} dB | Cos={ya_t['cosine_sim']:.6f} | MaxErr={ya_t['max_abs_err']:.4f}")
        print(f"  Mode B (TE.QUANT.HAD.HS): MSE={yb_t['mse']:.6f} | SQNR={yb_t['sqnr_db']:6.2f} dB | Cos={yb_t['cosine_sim']:.6f} | MaxErr={yb_t['max_abs_err']:.4f}")
        print(f"  --> Gain (Mode B vs A) : {mse_gain_true:.2f}x lower MSE | {sqnr_gain_true:+.2f} dB SQNR")

        print("\n[2] Output Y Accuracy vs FP32 + Hardware Hard-SiLU Golden (isolates quantization error):")
        ya_h, yb_h = metrics_a_hwsilu["Y"], metrics_b_hwsilu["Y"]
        print(f"  Mode A (Plain MXFP4)   : MSE={ya_h['mse']:.6f} | SQNR={ya_h['sqnr_db']:6.2f} dB | Cos={ya_h['cosine_sim']:.6f} | MaxErr={ya_h['max_abs_err']:.4f}")
        print(f"  Mode B (TE.QUANT.HAD.HS): MSE={yb_h['mse']:.6f} | SQNR={yb_h['sqnr_db']:6.2f} dB | Cos={yb_h['cosine_sim']:.6f} | MaxErr={yb_h['max_abs_err']:.4f}")
        print(f"  --> Gain (Mode B vs A) : {mse_gain_hwsilu:.2f}x lower MSE | {sqnr_gain_hwsilu:+.2f} dB SQNR")

        print("\n[3] Real ENKI-1 Hardware PMU Totals (aggregated across all Verilator RTL dispatches):")
        print(f"  Mode A (Plain MXFP4)   : {runner_a.pmu.to_dict()}")
        print(f"  Mode B (TE.QUANT.HAD.HS): {runner_b.pmu.to_dict()}")
        print(f"  Wall-clock runtime     : {elapsed_s:.2f} s")
        print("\n[4] Generated VCD Waveforms:")
        for tag, info in vcd_info.items():
            print(f"  - {tag}: {info['path']} ({info['bytes']:,} bytes)")
        print()

    return report


def _render_markdown_report(r: Dict[str, Any]) -> str:
    ma_t = r["mode_a_mxfp4"]["vs_true_fp32_golden"]
    mb_t = r["mode_b_had_hs"]["vs_true_fp32_golden"]
    ma_h = r["mode_a_mxfp4"]["vs_fp32_hw_silu_golden"]
    mb_h = r["mode_b_had_hs"]["vs_fp32_hw_silu_golden"]
    pa = r["mode_a_mxfp4"]["pmu"]
    pb = r["mode_b_had_hs"]["pmu"]
    imp_t = r["ab_improvement"]["vs_true_fp32_golden"]
    imp_h = r["ab_improvement"]["vs_fp32_hw_silu_golden"]

    lines = [
        "# ENKI-1 End-to-End Mini-Transformer Silicon Benchmark Report",
        "",
        "> **100% Real Verilator 5.032 Compiled ENKI-1 SoC RTL Execution** (`verilator/build/enki1_rtl_sim`)",
        f"> Config: `seq_len={SEQ_LEN}`, `d_model={D_MODEL}`, `d_ff={D_FF}`, `seed={SEED}`, 2 LLM outlier channels/token (`~±10.0`).",
        "",
        "## 1. End-to-End Output (`Y`) A/B Comparison",
        "",
        "### Reference 1: True FP32 Golden (Exact `math.exp` Softmax + Exact `x / (1 + exp(-x))` SiLU)",
        "",
        "| Mode | MSE | RMSE | SQNR (dB) | Cosine Sim | Max Abs Err | Total RTL Cycles |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Mode A: Standard MXFP4 (`TE.QUANT`)** | `{ma_t['Y']['mse']:.6f}` | `{ma_t['Y']['rmse']:.6f}` | `{ma_t['Y']['sqnr_db']:.2f}` | `{ma_t['Y']['cosine_sim']:.6f}` | `{ma_t['Y']['max_abs_err']:.4f}` | `{pa['cycles']:,}` |",
        f"| **Mode B: ENKI `TE.QUANT.HAD.HS`** | **`{mb_t['Y']['mse']:.6f}`** | **`{mb_t['Y']['rmse']:.6f}`** | **`{mb_t['Y']['sqnr_db']:.2f}`** | **`{mb_t['Y']['cosine_sim']:.6f}`** | **`{mb_t['Y']['max_abs_err']:.4f}`** | `{pb['cycles']:,}` |",
        f"| **Gain (Mode B vs Mode A)** | **`{imp_t['y_mse_reduction_x']:.2f}× lower`** | — | **`{imp_t['y_sqnr_gain_db']:+.2f} dB`** | — | — | — |",
        "",
        "### Reference 2: FP32 + Hardware Hard-SiLU Golden (Isolates Quantization Fidelity)",
        "",
        "| Mode | MSE | RMSE | SQNR (dB) | Cosine Sim | Max Abs Err |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **Mode A: Standard MXFP4 (`TE.QUANT`)** | `{ma_h['Y']['mse']:.6f}` | `{ma_h['Y']['rmse']:.6f}` | `{ma_h['Y']['sqnr_db']:.2f}` | `{ma_h['Y']['cosine_sim']:.6f}` | `{ma_h['Y']['max_abs_err']:.4f}` |",
        f"| **Mode B: ENKI `TE.QUANT.HAD.HS`** | **`{mb_h['Y']['mse']:.6f}`** | **`{mb_h['Y']['rmse']:.6f}`** | **`{mb_h['Y']['sqnr_db']:.2f}`** | **`{mb_h['Y']['cosine_sim']:.6f}`** | **`{mb_h['Y']['max_abs_err']:.4f}`** |",
        f"| **Gain (Mode B vs Mode A)** | **`{imp_h['y_mse_reduction_x']:.2f}× lower`** | — | **`{imp_h['y_sqnr_gain_db']:+.2f} dB`** | — | — |",
        "",
        "## 2. Per-Layer Diagnostics (vs True FP32 Golden)",
        "",
        "| Layer | Mode A MSE | Mode B MSE | Mode A SQNR (dB) | Mode B SQNR (dB) | Mode A Cos | Mode B Cos |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in ("Q", "K", "V", "Attn", "H", "Gate", "Up", "M", "Down", "Y"):
        lines.append(
            f"| `{s}` | `{ma_t[s]['mse']:.6f}` | `{mb_t[s]['mse']:.6f}` | "
            f"`{ma_t[s]['sqnr_db']:.2f}` | `{mb_t[s]['sqnr_db']:.2f}` | "
            f"`{ma_t[s]['cosine_sim']:.6f}` | `{mb_t[s]['cosine_sim']:.6f}` |"
        )
    lines.extend([
        "",
        "## 3. Real Hardware PMU Counters (Aggregated Across Verilator Dispatches)",
        "",
        "| Metric | Mode A (`TE.QUANT`) | Mode B (`TE.QUANT.HAD.HS`) |",
        "| :--- | ---: | ---: |",
        f"| Total RTL Cycles | `{pa['cycles']:,}` | `{pb['cycles']:,}` |",
        f"| Instructions Retired | `{pa['inst_retired']:,}` | `{pb['inst_retired']:,}` |",
        f"| Tensor Core Active Cycles | `{pa['tc_active_cycles']:,}` | `{pb['tc_active_cycles']:,}` |",
        f"| HBM Ops | `{pa['hbm_ops']:,}` | `{pb['hbm_ops']:,}` |",
        f"| RTL Dispatches | `{pa['rtl_dispatches']:,}` | `{pb['rtl_dispatches']:,}` |",
        "",
        "## 4. Captured VCD Waveforms",
        "",
    ])
    for tag, info in r["vcd_waveforms"].items():
        lines.append(f"- `{tag}`: `{info['path']}` ({info['bytes']:,} bytes)")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    run_ab_benchmark(write_reports=True, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
