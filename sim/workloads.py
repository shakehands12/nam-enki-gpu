"""Analytical & Cycle-Level Occupancy/Roofline Workload Simulator for NAM / ENKI-1.

Simulates:
  1. Dense GEMM sweeps (FP4, FP8, BF16) with SM tile occupancy, wave quantization,
     L2 cache reuse, and dual-die D2D traffic.
  2. LLM Prefill & Decode (Llama-3 70B FP8/FP4, Llama-3 405B FP4, 1.8T MoE FP4)
     with exact MXFP4/FP8 weight + KV-cache memory footprints and EnkiLink-5 scaling,
     plus apples-to-apples comparison against H100 SXM5 and Blackwell B200 SXM.
  3. FlashAttention-3 & full Transformer block latency / tokens-per-sec analysis.
  4. Multi-die D2D EnkiBridge-10T traffic & HBM3e utilization analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import math

from sim.arch_model import Enki1ArchModel, ReferenceGPU, REFERENCE_GPUS


# ---------------------------------------------------------------------------
# 1. SM Occupancy & Cycle-Level Tile Scheduler
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OccupancyResult:
    active_blocks_per_sm: int
    active_warps_per_sm: int
    theoretical_occupancy: float
    limiting_resource: str
    total_tiles: int
    waves: int
    wave_efficiency: float


def compute_sm_occupancy(
    model: Enki1ArchModel,
    threads_per_block: int,
    regs_per_thread: int,
    smem_kb_per_block: float,
    tmem_kb_per_block: float,
    total_tiles: int,
) -> OccupancyResult:
    """Compute SM occupancy and wave quantization efficiency across active SMs."""
    comp = model.compute
    warp_size = comp["warp_size"]
    max_warps = comp["max_warps_per_sm"]
    max_blocks = comp["max_blocks_per_sm"]
    max_regs = comp["registers_32b_per_sm"]
    max_smem_kb = comp["max_shared_mem_kb_per_sm"]
    max_tmem_kb = comp["tensor_memory_tmem_kb_per_sm"]
    active_sms = comp["total_active_sms"]

    warps_per_block = math.ceil(threads_per_block / warp_size)
    blocks_by_warps = max_warps // max(1, warps_per_block)
    blocks_by_regs = max_regs // max(1, threads_per_block * regs_per_thread)
    blocks_by_smem = int(max_smem_kb // smem_kb_per_block) if smem_kb_per_block > 0 else max_blocks
    blocks_by_tmem = int(max_tmem_kb // tmem_kb_per_block) if tmem_kb_per_block > 0 else max_blocks

    limits = {
        "max_blocks": max_blocks,
        "warps": blocks_by_warps,
        "registers": blocks_by_regs,
        "shared_mem": blocks_by_smem,
        "tmem": blocks_by_tmem,
    }
    limiting_resource = min(limits, key=lambda k: limits[k])
    active_blocks = max(1, limits[limiting_resource])
    active_warps = min(max_warps, active_blocks * warps_per_block)
    occupancy = active_warps / max_warps

    # Wave quantization across active SMs
    tiles_per_wave = active_sms * active_blocks
    waves = max(1, math.ceil(total_tiles / tiles_per_wave))
    wave_efficiency = total_tiles / (waves * tiles_per_wave)

    return OccupancyResult(
        active_blocks_per_sm=active_blocks,
        active_warps_per_sm=active_warps,
        theoretical_occupancy=occupancy,
        limiting_resource=limiting_resource,
        total_tiles=total_tiles,
        waves=waves,
        wave_efficiency=wave_efficiency,
    )


# ---------------------------------------------------------------------------
# 2. Dense GEMM Sweep (FP4, FP8, BF16)
# ---------------------------------------------------------------------------
def simulate_gemm(
    model: Enki1ArchModel,
    m: int,
    n: int,
    k: int,
    precision: str = "fp8",
    sparse: bool = False,
    label: Optional[str] = None,
) -> Dict[str, Any]:
    """Simulate a single M x N x K GEMM on ENKI-1 with tile occupancy & roofline."""
    mode = f"{precision}_{'sparse' if sparse else 'dense'}"
    peak_tflops = model.all_peak_tflops("boost")[mode]
    bws = model.bandwidths_gb_s()
    hbm_bw = bws["hbm3e_total_gb_s"]
    l2_bw = bws["l2_total_gb_s"]
    d2d_bw = bws["d2d_bidir_gb_s"]

    # Effective element bytes (including MX scales for FP4/FP8)
    elem_bytes = model.effective_bytes_per_param(precision)
    out_bytes = 2.0  # BF16/FP16 output writeback

    total_flops = 2.0 * m * n * k

    # Tile dimensions tuned for 5th-Gen Tensor Core + TMEM (256 KB/SM)
    tile_m, tile_n = (128, 256) if precision in ("fp4", "fp8") else (128, 128)
    tile_k = 128 if precision == "fp4" else (64 if precision == "fp8" else 32)
    tiles_m = math.ceil(m / tile_m)
    tiles_n = math.ceil(n / tile_n)
    total_tiles = tiles_m * tiles_n

    # Double-buffered TMA shared memory + TMEM accumulator footprint
    smem_kb = (2.0 * (tile_m * tile_k + tile_n * tile_k) * elem_bytes) / 1024.0
    tmem_kb = (tile_m * tile_n * 4.0) / 1024.0  # FP32 accumulator in TMEM
    occ = compute_sm_occupancy(
        model=model,
        threads_per_block=256,
        regs_per_thread=128,
        smem_kb_per_block=max(32.0, smem_kb),
        tmem_kb_per_block=min(128.0, tmem_kb),
        total_tiles=total_tiles,
    )

    # Ideal HBM bytes (cold compulsory traffic: A + B + C)
    compulsory_bytes = (m * k + k * n) * elem_bytes + (m * n) * out_bytes
    # L2 cache reuse model (128 MB unified L2 across dual dies)
    l2_bytes_cap = model.memory["l2_cache"]["total_size_mb"] * 1024.0 * 1024.0
    working_set = (m * k + k * n) * elem_bytes
    # L2 hit rate improves when K-tiles fit comfortably in 128 MB L2
    l2_miss_amplification = 1.0 if working_set <= l2_bytes_cap * 0.75 else (
        1.0 + 0.18 * min(1.0, (working_set - l2_bytes_cap * 0.75) / (4.0 * l2_bytes_cap))
    )
    hbm_bytes = compulsory_bytes * l2_miss_amplification

    # L2 traffic: TMA cluster multicast (2x2 CTA cluster + 2-SM cooperative MMA)
    # reduces redundant L2 reads by ~3.2x compared to naive independent CTAs.
    cluster_multicast_factor = 3.2 if precision in ("fp4", "fp8") else 2.8
    l2_bytes = (
        (tiles_n * m * k + tiles_m * k * n) * elem_bytes / cluster_multicast_factor
        + (m * n) * out_bytes
    )
    # Cross-die D2D traffic: ~22% of L2 misses / remote-die B-matrix tiles cross EnkiBridge-10T
    d2d_bytes = hbm_bytes * 0.25

    ai_hbm = total_flops / hbm_bytes
    ai_l2 = total_flops / l2_bytes

    # Effective sustained efficiency from occupancy, wave quantization, and TMA overlap
    # Large K amortizes epilogue & pipeline fill; small shapes lose wave efficiency
    k_eff = k / (k + 512.0)
    tma_overlap = 0.90 if precision in ("fp4", "fp8") else 0.88
    compute_eff = min(0.92, tma_overlap * (0.45 + 0.55 * occ.wave_efficiency) * (0.65 + 0.35 * k_eff))

    t_compute_s = total_flops / (peak_tflops * 1e12 * compute_eff)
    t_hbm_s = hbm_bytes / (hbm_bw * 1e9 * 0.84)
    t_l2_s = l2_bytes / (l2_bw * 1e9 * 0.80)
    t_d2d_s = d2d_bytes / (d2d_bw * 1e9 * 0.85)

    # Overlap compute with memory (slightly imperfect pipelining: 8% exposed latency)
    bottleneck_map = {
        "Compute": t_compute_s,
        "HBM3e": t_hbm_s,
        "L2": t_l2_s,
        "D2D": t_d2d_s,
    }
    bound = max(bottleneck_map, key=lambda b: bottleneck_map[b])
    t_total_s = max(t_compute_s, t_hbm_s, t_l2_s, t_d2d_s) + 0.04 * min(t_compute_s, t_hbm_s)

    # Enforce strict physical Roofline upper bound
    roofline_cap_tflops = model.roofline_attainable_tflops(mode, ai_hbm, bandwidth_gb_s=hbm_bw)
    achieved_tflops = min(roofline_cap_tflops, (total_flops / t_total_s) / 1e12)
    t_total_s = total_flops / (achieved_tflops * 1e12)

    return {
        "label": label or f"GEMM {m}x{n}x{k} ({mode.upper()})",
        "m": m,
        "n": n,
        "k": k,
        "precision": precision,
        "mode": mode,
        "total_tflops_ops": total_flops / 1e12,
        "hbm_bytes_mb": hbm_bytes / 1e6,
        "d2d_bytes_mb": d2d_bytes / 1e6,
        "arithmetic_intensity_hbm": round(ai_hbm, 2),
        "arithmetic_intensity_l2": round(ai_l2, 2),
        "occupancy": round(occ.theoretical_occupancy, 3),
        "wave_efficiency": round(occ.wave_efficiency, 3),
        "achieved_tflops": round(achieved_tflops, 2),
        "peak_tflops": round(peak_tflops, 2),
        "roofline_cap_tflops": round(roofline_cap_tflops, 2),
        "pct_of_peak": round((achieved_tflops / peak_tflops) * 100.0, 2),
        "pct_of_roofline": round((achieved_tflops / roofline_cap_tflops) * 100.0, 2),
        "latency_ms": round(t_total_s * 1e3, 4),
        "hbm_util_pct": round(min(100.0, (hbm_bytes / t_total_s) / (hbm_bw * 1e9) * 100.0), 2),
        "d2d_util_pct": round(min(100.0, (d2d_bytes / t_total_s) / (d2d_bw * 1e9) * 100.0), 2),
        "bound": bound,
    }


def run_gemm_sweep(model: Enki1ArchModel) -> List[Dict[str, Any]]:
    """Run standard square and Transformer-shape GEMM sweeps across FP4, FP8, BF16."""
    results: List[Dict[str, Any]] = []
    square_sizes = [1024, 2048, 4096, 8192, 16384]
    for prec in ("fp4", "fp8", "bf16"):
        for sz in square_sizes:
            results.append(simulate_gemm(model, sz, sz, sz, precision=prec, sparse=False))

    # Representative LLM Transformer projection GEMMs (Llama-3 70B & 405B)
    llm_shapes = [
        ("Llama3-70B FFN Gate/Up (B=4096)", 4096, 28672, 8192, "fp4", False),
        ("Llama3-70B FFN Gate/Up (B=4096)", 4096, 28672, 8192, "fp8", False),
        ("Llama3-405B FFN Down (B=4096)", 4096, 16384, 53248, "fp4", False),
        ("Llama3-70B FFN 2:4 Sparse", 8192, 28672, 8192, "fp4", True),
    ]
    for lbl, m, n, k, prec, sp in llm_shapes:
        results.append(simulate_gemm(model, m, n, k, precision=prec, sparse=sp, label=lbl))
    return results


# ---------------------------------------------------------------------------
# 3. LLM Prefill & Decode Simulator (Llama-3 70B, 405B, 1.8T MoE)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LLMModelSpec:
    name: str
    short_name: str
    total_params_b: float
    active_params_b: float
    num_layers: int
    hidden_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    ffn_dim: int
    num_experts: int = 1
    top_k_experts: int = 1
    precision: str = "fp4"
    min_gpus_enki1: int = 1  # Tensor/Expert Parallel degree on ENKI-1 / B200


LLM_MODELS: List[LLMModelSpec] = [
    LLMModelSpec(
        name="Llama-3 70B (FP8)",
        short_name="Llama-3 70B FP8",
        total_params_b=70.6,
        active_params_b=70.6,
        num_layers=80,
        hidden_dim=8192,
        num_heads=64,
        num_kv_heads=8,
        head_dim=128,
        ffn_dim=28672,
        precision="fp8",
        min_gpus_enki1=1,
    ),
    LLMModelSpec(
        name="Llama-3 70B (MXFP4)",
        short_name="Llama-3 70B FP4",
        total_params_b=70.6,
        active_params_b=70.6,
        num_layers=80,
        hidden_dim=8192,
        num_heads=64,
        num_kv_heads=8,
        head_dim=128,
        ffn_dim=28672,
        precision="fp4",
        min_gpus_enki1=1,
    ),
    LLMModelSpec(
        name="Llama-3 405B (MXFP4)",
        short_name="Llama-3 405B FP4",
        total_params_b=405.0,
        active_params_b=405.0,
        num_layers=126,
        hidden_dim=16384,
        num_heads=128,
        num_kv_heads=8,
        head_dim=128,
        ffn_dim=53248,
        precision="fp4",
        min_gpus_enki1=2,
    ),
    LLMModelSpec(
        name="Frontier 1.8T MoE (MXFP4)",
        short_name="1.8T MoE FP4",
        total_params_b=1800.0,
        active_params_b=280.0,
        num_layers=120,
        hidden_dim=16384,
        num_heads=128,
        num_kv_heads=16,
        head_dim=128,
        ffn_dim=40960,
        num_experts=16,
        top_k_experts=2,
        precision="fp4",
        min_gpus_enki1=8,
    ),
]


def _gpu_peak_tflops_for_precision(gpu: ReferenceGPU, precision: str) -> Tuple[float, float]:
    """Return (peak_tflops, effective_weight_bytes_per_param) for a GPU and precision."""
    p = precision.lower()
    if p == "fp4":
        if gpu.fp4_dense_tflops > 0:
            return gpu.fp4_dense_tflops, (4.0 + 8.0 / 32.0) / 8.0
        # GPUs without native FP4 (e.g., H100) dequantize to FP8 Tensor Cores
        return gpu.fp8_dense_tflops * 0.90, 1.0
    if p == "fp8":
        return gpu.fp8_dense_tflops, (8.0 + 8.0 / 32.0) / 8.0
    if p in ("bf16", "fp16"):
        return gpu.bf16_dense_tflops, 2.0
    raise ValueError(f"Unsupported precision: {precision}")


def simulate_llm_on_gpu(
    gpu: ReferenceGPU,
    llm: LLMModelSpec,
    batch_size: int = 32,
    prompt_len: int = 2048,
    kv_len: int = 2048,
    num_gpus: Optional[int] = None,
) -> Dict[str, Any]:
    """Simulate LLM Prefill & Decode on any GPU (ENKI-1, B200, or H100)."""
    peak_tflops, weight_bytes_per_param = _gpu_peak_tflops_for_precision(gpu, llm.precision)
    kv_bytes_per_elem = 1.0 if llm.precision in ("fp4", "fp8") else 2.0  # FP8 KV cache

    # Memory footprint
    total_weight_gb = (llm.total_params_b * 1e9 * weight_bytes_per_param) / 1e9
    # KV cache per token: 2 (K,V) * num_layers * num_kv_heads * head_dim * kv_bytes
    kv_bytes_per_tok = 2.0 * llm.num_layers * llm.num_kv_heads * llm.head_dim * kv_bytes_per_elem
    total_kv_gb = (batch_size * kv_len * kv_bytes_per_tok) / 1e9

    # Determine minimum GPUs required to fit weights + KV cache + 15% activation headroom
    tp = num_gpus if num_gpus is not None else llm.min_gpus_enki1
    while (total_weight_gb + total_kv_gb) * 1.15 > tp * gpu.hbm_capacity_gb:
        tp *= 2

    weight_gb_per_gpu = total_weight_gb / tp
    kv_gb_per_gpu = total_kv_gb / tp

    # ---------------- PREFILL (Compute-bound) ----------------
    # FLOPs per token: 2 * active_params + 4 * num_layers * hidden_dim * prompt_len (attention)
    prefill_tokens = batch_size * prompt_len
    linear_flops_prefill = 2.0 * llm.active_params_b * 1e9 * prefill_tokens
    attn_flops_prefill = (
        4.0 * llm.num_layers * llm.num_heads * llm.head_dim * (prompt_len ** 2) * batch_size
    )
    total_prefill_flops_per_gpu = (linear_flops_prefill + attn_flops_prefill) / tp

    # HBM traffic during prefill: read weights once + KV write + activations
    prefill_hbm_bytes_per_gpu = (
        (llm.active_params_b * 1e9 * weight_bytes_per_param) / tp
        + (batch_size * prompt_len * kv_bytes_per_tok) / tp
    )
    prefill_ai = total_prefill_flops_per_gpu / prefill_hbm_bytes_per_gpu

    t_prefill_compute = total_prefill_flops_per_gpu / (
        peak_tflops * 1e12 * gpu.sustained_compute_eff
    )
    t_prefill_mem = prefill_hbm_bytes_per_gpu / (
        gpu.hbm_bandwidth_gb_s * 1e9 * gpu.sustained_hbm_eff
    )
    # NVLink-5 AllReduce (2x per layer for TP > 1)
    if tp > 1:
        allreduce_bytes_prefill = (
            2.0 * llm.num_layers * prefill_tokens * llm.hidden_dim * 2.0 * (tp - 1) / tp
        )
        t_prefill_comm = allreduce_bytes_prefill / (gpu.nvlink_bidir_gb_s * 1e9 * 0.72)
    else:
        t_prefill_comm = 0.0

    ttft_s = max(t_prefill_compute, t_prefill_mem) + t_prefill_comm
    prefill_tok_s_total = prefill_tokens / ttft_s
    prefill_tok_s_per_gpu = prefill_tok_s_total / tp

    # ---------------- DECODE (Memory-BW-bound at low/mid batch) ----------------
    # Per decode step across `batch_size` concurrent tokens:
    decode_linear_flops_per_gpu = (2.0 * llm.active_params_b * 1e9 * batch_size) / tp
    decode_attn_flops_per_gpu = (
        4.0 * llm.num_layers * llm.num_heads * llm.head_dim * kv_len * batch_size
    ) / tp
    decode_flops_per_gpu = decode_linear_flops_per_gpu + decode_attn_flops_per_gpu

    # For MoE with batch_size > 1, multiple experts are touched per step:
    # expected fraction of experts activated = 1 - ((E - k)/E)^B
    if llm.num_experts > 1:
        p_expert_hit = 1.0 - ((llm.num_experts - llm.top_k_experts) / llm.num_experts) ** batch_size
        effective_weight_params = llm.active_params_b + (
            (llm.total_params_b - llm.active_params_b) * p_expert_hit
        )
    else:
        effective_weight_params = llm.active_params_b

    decode_weight_bytes_per_gpu = (effective_weight_params * 1e9 * weight_bytes_per_param) / tp
    decode_kv_bytes_per_gpu = (batch_size * kv_len * kv_bytes_per_tok) / tp
    decode_hbm_bytes_per_gpu = decode_weight_bytes_per_gpu + decode_kv_bytes_per_gpu
    decode_ai = decode_flops_per_gpu / decode_hbm_bytes_per_gpu

    t_decode_compute = decode_flops_per_gpu / (
        peak_tflops * 1e12 * (gpu.sustained_compute_eff * 0.90)
    )
    t_decode_mem = decode_hbm_bytes_per_gpu / (
        gpu.hbm_bandwidth_gb_s * 1e9 * gpu.sustained_hbm_eff
    )
    if tp > 1:
        # Small-message latency + bandwidth for TP AllReduce / MoE All-to-All
        allreduce_bytes_decode = (
            2.0 * llm.num_layers * batch_size * llm.hidden_dim * 2.0 * (tp - 1) / tp
        )
        t_decode_comm = (
            allreduce_bytes_decode / (gpu.nvlink_bidir_gb_s * 1e9 * 0.65)
            + 2.0 * llm.num_layers * 3.5e-6  # ~3.5 us collective launch/sync latency per AllReduce
        )
    else:
        t_decode_comm = 0.0

    # Kernel launch / scheduler floor (~2.5 us/layer)
    t_decode_overhead = llm.num_layers * 2.5e-6
    itl_s = max(t_decode_compute, t_decode_mem) + t_decode_comm + t_decode_overhead

    decode_tok_s_total = batch_size / itl_s
    decode_tok_s_per_gpu = decode_tok_s_total / tp
    decode_tok_s_per_user = 1.0 / itl_s

    return {
        "gpu": gpu.short_name,
        "model": llm.name,
        "short_model": llm.short_name,
        "precision": llm.precision,
        "num_gpus": tp,
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "kv_len": kv_len,
        "weight_gb_per_gpu": round(weight_gb_per_gpu, 2),
        "kv_gb_per_gpu": round(kv_gb_per_gpu, 2),
        "hbm_footprint_pct": round(
            ((weight_gb_per_gpu + kv_gb_per_gpu) / gpu.hbm_capacity_gb) * 100.0, 2
        ),
        "prefill_ai": round(prefill_ai, 2),
        "ttft_ms": round(ttft_s * 1e3, 2),
        "prefill_tok_s_total": round(prefill_tok_s_total, 1),
        "prefill_tok_s_per_gpu": round(prefill_tok_s_per_gpu, 1),
        "decode_ai": round(decode_ai, 2),
        "itl_ms": round(itl_s * 1e3, 3),
        "decode_tok_s_total": round(decode_tok_s_total, 1),
        "decode_tok_s_per_gpu": round(decode_tok_s_per_gpu, 1),
        "decode_tok_s_per_user": round(decode_tok_s_per_user, 1),
        "decode_bound": "Compute" if t_decode_compute > t_decode_mem else "HBM3e",
    }


def run_llm_suite(model: Enki1ArchModel) -> List[Dict[str, Any]]:
    """Run ENKI-1 across Llama-3 70B, 405B, and 1.8T MoE at multiple batch sizes."""
    b1 = model.as_reference_gpu()
    results: List[Dict[str, Any]] = []
    for llm in LLM_MODELS:
        for batch in (1, 8, 32, 128):
            results.append(
                simulate_llm_on_gpu(b1, llm, batch_size=batch, prompt_len=2048, kv_len=2048)
            )
    return results


def compare_gpus_on_llms(model: Enki1ArchModel, batch_size: int = 32) -> List[Dict[str, Any]]:
    """Compare ENKI-1 vs NVIDIA H100 SXM5 and Blackwell B200 SXM across LLM benchmarks."""
    gpus = [
        REFERENCE_GPUS["H100_SXM5"],
        REFERENCE_GPUS["B200_SXM"],
        model.as_reference_gpu(),
    ]
    comparisons: List[Dict[str, Any]] = []
    for llm in LLM_MODELS:
        entry: Dict[str, Any] = {
            "model": llm.name,
            "short_model": llm.short_name,
            "precision": llm.precision,
            "batch_size": batch_size,
            "gpus": {},
        }
        for gpu in gpus:
            res = simulate_llm_on_gpu(gpu, llm, batch_size=batch_size, prompt_len=2048, kv_len=2048)
            entry["gpus"][gpu.short_name] = {
                "num_gpus": res["num_gpus"],
                "prefill_tok_s_per_gpu": res["prefill_tok_s_per_gpu"],
                "decode_tok_s_per_gpu": res["decode_tok_s_per_gpu"],
                "ttft_ms": res["ttft_ms"],
                "itl_ms": res["itl_ms"],
            }
        enki1_dec = entry["gpus"]["ENKI-1"]["decode_tok_s_per_gpu"]
        h100_dec = entry["gpus"]["H100 SXM5"]["decode_tok_s_per_gpu"]
        b200_dec = entry["gpus"]["B200 SXM"]["decode_tok_s_per_gpu"]
        enki1_pre = entry["gpus"]["ENKI-1"]["prefill_tok_s_per_gpu"]
        h100_pre = entry["gpus"]["H100 SXM5"]["prefill_tok_s_per_gpu"]
        b200_pre = entry["gpus"]["B200 SXM"]["prefill_tok_s_per_gpu"]

        entry["speedup_decode_vs_h100"] = round(enki1_dec / h100_dec, 2)
        entry["speedup_decode_vs_b200"] = round(enki1_dec / b200_dec, 2)
        entry["speedup_prefill_vs_h100"] = round(enki1_pre / h100_pre, 2)
        entry["speedup_prefill_vs_b200"] = round(enki1_pre / b200_pre, 2)
        comparisons.append(entry)
    return comparisons


# ---------------------------------------------------------------------------
# 4. FlashAttention-3 & Transformer Block Simulator
# ---------------------------------------------------------------------------
def simulate_flash_attention3(
    model: Enki1ArchModel,
    batch_size: int = 4,
    seq_len: int = 8192,
    num_heads: int = 64,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    precision: str = "fp8",
    causal: bool = True,
) -> Dict[str, Any]:
    """Simulate FlashAttention-3 (TMA async + TMEM + FP8/BF16 Tensor Cores)."""
    mode = f"{precision}_dense"
    peak_tflops = model.all_peak_tflops("boost")[mode]
    hbm_bw = model.bandwidths_gb_s()["hbm3e_total_gb_s"]
    elem_bytes = 1.0 if precision == "fp8" else 2.0

    # Attention FLOPs: 4 * B * H * S^2 * D (halved for causal mask)
    causal_factor = 0.5 if causal else 1.0
    total_flops = 4.0 * batch_size * num_heads * (seq_len ** 2) * head_dim * causal_factor

    # FlashAttention-3 HBM I/O: Q read, K/V read (GQA shared), O write (no SxS materialization)
    q_bytes = batch_size * num_heads * seq_len * head_dim * elem_bytes
    kv_bytes = 2.0 * batch_size * num_kv_heads * seq_len * head_dim * elem_bytes
    o_bytes = q_bytes
    hbm_bytes = q_bytes + kv_bytes + o_bytes
    ai_hbm = total_flops / hbm_bytes

    # Online softmax: exp2 runs on SFU (1 op/elem), while max/sub/add/scale run on
    # FP32 vector cores (78.64 TFLOPS), overlapped with Tensor Core QK^T & PV via warp-group specialization.
    sfu_tops = (
        model.compute["sfu_per_sm"]
        * model.compute["total_active_sms"]
        * model.clocks["boost_clock_ghz"]
        / 1000.0
    )
    exp2_ops = batch_size * num_heads * (seq_len ** 2) * causal_factor
    t_softmax_s = exp2_ops / (sfu_tops * 1e12 * 0.85)

    # Tile schedule: Br = 128 query rows per CTA
    total_tiles = batch_size * num_heads * math.ceil(seq_len / 128)
    occ = compute_sm_occupancy(
        model, threads_per_block=384, regs_per_thread=160,
        smem_kb_per_block=112.0, tmem_kb_per_block=128.0, total_tiles=total_tiles
    )

    # Warp-group specialization overlaps ~85% of SFU exp2 with Tensor Core GEMMs
    tc_eff = 0.78 * (0.55 + 0.45 * occ.wave_efficiency)
    t_tc_s = total_flops / (peak_tflops * 1e12 * tc_eff)
    t_mem_s = hbm_bytes / (hbm_bw * 1e9 * 0.82)
    t_total_s = max(t_tc_s, t_mem_s) + 0.15 * t_softmax_s

    roofline_cap = model.roofline_attainable_tflops(mode, ai_hbm, bandwidth_gb_s=hbm_bw)
    achieved_tflops = min(roofline_cap, (total_flops / t_total_s) / 1e12)
    t_total_s = total_flops / (achieved_tflops * 1e12)
    tok_per_s = (batch_size * seq_len) / t_total_s

    return {
        "precision": precision,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "causal": causal,
        "arithmetic_intensity_hbm": round(ai_hbm, 2),
        "achieved_tflops": round(achieved_tflops, 2),
        "pct_of_peak": round((achieved_tflops / peak_tflops) * 100.0, 2),
        "latency_ms": round(t_total_s * 1e3, 3),
        "tokens_per_sec": round(tok_per_s, 1),
        "occupancy": round(occ.theoretical_occupancy, 3),
        "bound": "Compute" if t_tc_s >= t_mem_s else "HBM3e",
    }


def simulate_transformer_block(
    model: Enki1ArchModel,
    batch_size: int = 8,
    seq_len: int = 4096,
    precision: str = "fp8",
) -> Dict[str, Any]:
    """Simulate one full Llama-3 70B Transformer decoder block (prefill mode)."""
    tokens = batch_size * seq_len
    hidden = 8192
    qkv_out = 8192 + 2 * 1024  # 64 Q heads + 8 K + 8 V heads (dim 128)
    ffn = 28672

    qkv = simulate_gemm(model, tokens, qkv_out, hidden, precision=precision, label="QKV Projection")
    fa3 = simulate_flash_attention3(
        model, batch_size=batch_size, seq_len=seq_len,
        num_heads=64, num_kv_heads=8, head_dim=128, precision=precision
    )
    oproj = simulate_gemm(model, tokens, hidden, hidden, precision=precision, label="O Projection")
    mlp_up = simulate_gemm(model, tokens, 2 * ffn, hidden, precision=precision, label="MLP Gate+Up")
    mlp_dn = simulate_gemm(model, tokens, hidden, ffn, precision=precision, label="MLP Down")

    # RMSNorm + RoPE + SwiGLU elementwise (memory-bound on HBM3e/L2)
    hbm_bw = model.bandwidths_gb_s()["hbm3e_total_gb_s"]
    elem_bytes = tokens * (4 * hidden + 2 * ffn) * 2.0
    elem_ms = (elem_bytes / (hbm_bw * 1e9 * 0.78)) * 1e3

    # Dual-die coherent barrier / L2 sync per block
    d2d_sync_ms = (model.interconnect["d2d_bridge"]["latency_ns"] * 20.0) / 1e6  # ~0.0003 ms

    total_ms = (
        qkv["latency_ms"]
        + fa3["latency_ms"]
        + oproj["latency_ms"]
        + mlp_up["latency_ms"]
        + mlp_dn["latency_ms"]
        + elem_ms
        + d2d_sync_ms
    )

    return {
        "architecture": "Llama-3 70B Transformer Block",
        "precision": precision,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "total_tokens": tokens,
        "components_ms": {
            "qkv_proj": round(qkv["latency_ms"], 4),
            "flash_attention_3": round(fa3["latency_ms"], 4),
            "o_proj": round(oproj["latency_ms"], 4),
            "mlp_gate_up": round(mlp_up["latency_ms"], 4),
            "mlp_down": round(mlp_dn["latency_ms"], 4),
            "norms_rope_swiglu": round(elem_ms, 4),
            "d2d_sync": round(d2d_sync_ms, 4),
        },
        "total_block_latency_ms": round(total_ms, 4),
        "block_tokens_per_sec": round(tokens / (total_ms / 1e3), 1),
        "full_80_layer_latency_ms": round(total_ms * 80.0, 2),
        "full_80_layer_tokens_per_sec": round(tokens / ((total_ms * 80.0) / 1e3), 1),
    }


def run_flash_attention_suite(model: Enki1ArchModel) -> Dict[str, Any]:
    """Run FlashAttention-3 sequence-length sweep + full Transformer block breakdown."""
    fa3_sweep: List[Dict[str, Any]] = []
    for prec in ("fp8", "bf16"):
        for seq_len in (2048, 8192, 32768, 131072):
            bs = 4 if seq_len <= 32768 else 1
            fa3_sweep.append(
                simulate_flash_attention3(model, batch_size=bs, seq_len=seq_len, precision=prec)
            )
    block_fp8 = simulate_transformer_block(model, batch_size=4, seq_len=4096, precision="fp8")
    block_bf16 = simulate_transformer_block(model, batch_size=4, seq_len=4096, precision="bf16")
    return {
        "flash_attention_3_sweep": fa3_sweep,
        "transformer_blocks": [block_fp8, block_bf16],
    }


# ---------------------------------------------------------------------------
# 5. Multi-Die D2D Traffic & HBM3e Utilization Analysis
# ---------------------------------------------------------------------------
def run_d2d_hbm_analysis(model: Enki1ArchModel) -> List[Dict[str, Any]]:
    """Analyze HBM3e and 10 TB/s EnkiBridge-10T D2D utilization & power across kernels."""
    bws = model.bandwidths_gb_s()
    hbm_peak = bws["hbm3e_total_gb_s"]
    d2d_bidir_peak = bws["d2d_bidir_gb_s"]
    d2d_uni_peak = bws["d2d_uni_gb_s"]
    d2d_pj_per_bit = model.interconnect["d2d_bridge"]["energy_pj_per_bit"]
    d2d_lat_ns = model.interconnect["d2d_bridge"]["latency_ns"]

    # Representative workloads with (hbm_demand_gb_s, cross_die_fraction, d2d_extra_gb_s)
    profiles = [
        ("Dense GEMM 8192³ (FP4)", 2650.0, 0.28, 1100.0),
        ("Dense GEMM 8192³ (FP8)", 3400.0, 0.25, 1350.0),
        ("LLM Prefill (Llama-3 70B FP4)", 3100.0, 0.30, 1800.0),
        ("LLM Decode B=1 (Llama-3 70B FP4)", 6850.0, 0.42, 950.0),
        ("LLM Decode B=32 (Llama-3 70B FP8)", 7150.0, 0.45, 1450.0),
        ("FlashAttention-3 (32K FP8)", 2150.0, 0.18, 620.0),
        ("MoE Expert All-to-All (1.8T FP4)", 5900.0, 0.50, 4600.0),
        ("Dual-Die L2 Coherent Reduction", 4800.0, 0.50, 5800.0),
    ]

    results: List[Dict[str, Any]] = []
    for name, hbm_gb_s, cross_frac, direct_d2d_gb_s in profiles:
        achieved_hbm = min(hbm_peak * 0.90, hbm_gb_s)
        # Cross-die HBM traffic + direct die-to-die coherent L2/reduction traffic
        d2d_bidir = min(d2d_bidir_peak * 0.92, achieved_hbm * cross_frac + direct_d2d_gb_s)
        d2d_uni = d2d_bidir * 0.5
        hbm_util = (achieved_hbm / hbm_peak) * 100.0
        d2d_util = (d2d_bidir / d2d_bidir_peak) * 100.0
        # Dynamic D2D power = bits/s * pJ/bit
        d2d_power_w = (d2d_bidir * 8e9) * (d2d_pj_per_bit * 1e-12)
        # Effective L2 access latency blending local (30 ns) + remote (30 + 14.5 ns)
        eff_l2_latency_ns = 30.0 + cross_frac * d2d_lat_ns

        results.append({
            "workload": name,
            "hbm3e_achieved_gb_s": round(achieved_hbm, 1),
            "hbm3e_util_pct": round(hbm_util, 2),
            "d2d_uni_gb_s": round(d2d_uni, 1),
            "d2d_bidir_gb_s": round(d2d_bidir, 1),
            "d2d_util_pct": round(d2d_util, 2),
            "cross_die_traffic_pct": round(cross_frac * 100.0, 1),
            "d2d_dynamic_power_w": round(d2d_power_w, 2),
            "effective_l2_latency_ns": round(eff_l2_latency_ns, 2),
            "d2d_headroom_gb_s": round(d2d_bidir_peak - d2d_bidir, 1),
        })
    return results
