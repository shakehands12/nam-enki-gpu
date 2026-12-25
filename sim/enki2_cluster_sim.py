"""NAM Platform — ENKI-2 (Rubin-Class) GPU & ENKI-Pod72 72-GPU Cluster Simulator.

Dynamically loads both:
  - ``specs/enki1_config.yaml`` (ENKI-1)
  - ``specs/enki2_config.yaml`` (ENKI-2 + ENKI-Pod72 Rack)

Computes:
  1. First-principles ENKI-2 PPA, bandwidth, and Roofline metrics + validation.
  2. 4-way single-GPU comparison: H100 SXM5 vs B200 SXM vs ENKI-1 vs ENKI-2.
  3. 72-GPU rack cluster simulation (ENKI-Pod72 vs NVIDIA GB200 NVL72) with
     TP/PP/EP parallelism, All-Reduce (SHARP/Ring), and MoE All-to-All fabric modeling
     for Llama-3 405B, 1.8T MoE, and 10T-class Frontier MoE.
  4. Generates:
     - ``reports/enki2_cluster_results.json``
     - ``reports/enki2_vs_b200_vs_h100.svg``
     - ``reports/enki_pod72_topology.svg``
     - ``reports/dashboard.html`` (interactive Turkish + technical explorer)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import math
import sys
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.arch_model import Enki1ArchModel, ReferenceGPU, REFERENCE_GPUS
from sim.dashboard_gen import generate_dashboard_html, _load_synthesis_report
from sim.showcase_svgs import generate_fullstack_pipeline_svg, generate_hero_banner_svg
from sim.enki2_svgs import (
    generate_enki2_comparison_svg,
    generate_enki_pod72_topology_svg,
    generate_hadamard_error_reduction_svg,
)


DEFAULT_ENKI2_CONFIG_PATH = REPO_ROOT / "specs" / "enki2_config.yaml"
REPORTS_DIR = REPO_ROOT / "reports"


def _xml_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


# ---------------------------------------------------------------------------
# 1. ENKI-2 Architectural Model
# ---------------------------------------------------------------------------
class Enki2Model:
    """First-principles PPA, Roofline, and ENKI-Pod72 model for ENKI-2."""

    def __init__(self, config_path: Optional[Path | str] = None) -> None:
        self.config_path = Path(config_path) if config_path else DEFAULT_ENKI2_CONFIG_PATH
        with self.config_path.open("r", encoding="utf-8") as fh:
            self.cfg: Dict[str, Any] = yaml.safe_load(fh)

        self.gpu = self.cfg["gpu"]
        self.clocks = self.cfg["clocks"]
        self.compute = self.cfg["compute"]
        self.tensor_core = self.cfg["tensor_core"]
        self.memory = self.cfg["memory"]
        self.interconnect = self.cfg["interconnect"]
        self.system_engines = self.cfg["system_engines"]
        self.physical = self.cfg["physical"]
        self.enki_pod = self.cfg["enki_pod72"]

    def compute_tflops(self, mode: str, clock_ghz: Optional[float] = None) -> float:
        ops_map = self.tensor_core["ops_per_cycle_per_sm"]
        if mode not in ops_map:
            raise KeyError(f"Unknown precision mode '{mode}'")
        freq = self.clocks["boost_clock_ghz"] if clock_ghz is None else clock_ghz
        return (self.compute["total_active_sms"] * ops_map[mode] * freq) / 1000.0

    def all_peak_tflops(self, clock_mode: str = "boost") -> Dict[str, float]:
        freq = (
            self.clocks["boost_clock_ghz"]
            if clock_mode == "boost"
            else self.clocks["base_clock_ghz"]
        )
        return {
            mode: self.compute_tflops(mode, clock_ghz=freq)
            for mode in self.tensor_core["ops_per_cycle_per_sm"]
        }

    def bandwidths_gb_s(self) -> Dict[str, float]:
        hbm = self.memory["hbm4"]
        l2 = self.memory["l2_cache"]
        l1 = self.memory["l1_shared_mem"]
        d2d = self.interconnect["d2d_bridge"]
        cpo = self.interconnect["cpo_fabric"]
        pcie = self.interconnect["pcie"]

        hbm_per_stack = (hbm["bus_width_bits_per_stack"] * hbm["data_rate_gbps"]) / 8.0
        hbm_total = hbm["num_stacks"] * hbm_per_stack
        l2_total = (
            l2["total_slices"]
            * l2["bandwidth_bytes_per_cycle_per_slice"]
            * self.clocks["l2_clock_ghz"]
        )
        l1_total = (
            self.compute["total_active_sms"]
            * l1["unidirectional_bw_bytes_per_cycle_per_sm"]
            * self.clocks["boost_clock_ghz"]
        )
        d2d_uni = (d2d["total_wires_per_dir"] * d2d["data_rate_gbps_per_wire"]) / 8.0
        d2d_bidir = d2d_uni * 2.0
        cpo_uni = cpo["num_links"] * cpo["per_link_unidirectional_gb_s"]
        cpo_bidir = cpo["num_links"] * cpo["per_link_bidirectional_gb_s"]
        pcie_uni = (pcie["lanes"] * pcie["data_rate_gt_s_per_lane"]) / 8.0
        pcie_bidir = pcie_uni * 2.0

        return {
            "hbm4_per_stack_gb_s": hbm_per_stack,
            "hbm4_total_gb_s": hbm_total,
            "l2_total_gb_s": l2_total,
            "l1_smem_uni_gb_s": l1_total,
            "d2d_uni_gb_s": d2d_uni,
            "d2d_bidir_gb_s": d2d_bidir,
            "cpo_uni_gb_s": cpo_uni,
            "cpo_bidir_gb_s": cpo_bidir,
            "pcie6_raw_uni_gb_s": pcie_uni,
            "pcie6_raw_bidir_gb_s": pcie_bidir,
        }

    def ridge_points(self, clock_mode: str = "boost") -> Dict[str, Dict[str, float]]:
        peaks = self.all_peak_tflops(clock_mode=clock_mode)
        bws = self.bandwidths_gb_s()
        roofs = {
            "hbm4": bws["hbm4_total_gb_s"],
            "d2d_bidir": bws["d2d_bidir_gb_s"],
            "l2": bws["l2_total_gb_s"],
            "l1_smem": bws["l1_smem_uni_gb_s"],
        }
        return {
            mode: {rname: (tflops * 1000.0) / bw for rname, bw in roofs.items()}
            for mode, tflops in peaks.items()
        }

    def rack_summary(self) -> Dict[str, Any]:
        ep = self.enki_pod
        n = ep["num_gpus"]
        peaks = self.all_peak_tflops("boost")
        bws = self.bandwidths_gb_s()
        hbm_cap_tb = (n * self.memory["hbm4"]["total_capacity_gb"]) / 1000.0
        hbm_bw_tb_s = (n * bws["hbm4_total_gb_s"]) / 1000.0
        fabric_agg_tb_s = (n * bws["cpo_bidir_gb_s"]) / 1000.0
        bisection_tb_s = fabric_agg_tb_s / 2.0
        pwr_sum_kw = sum(ep["power_breakdown_kw"].values())
        return {
            "name": ep["name"],
            "num_gpus": n,
            "compute_trays": ep["compute_trays"],
            "gpus_per_tray": ep["gpus_per_tray"],
            "total_host_cpus": ep["total_host_cpus"],
            "optical_switch_trays": ep["optical_switch_trays"],
            "rack_peak_fp4_dense_pflops": (n * peaks["fp4_dense"]) / 1000.0,
            "rack_peak_fp4_sparse_pflops": (n * peaks["fp4_sparse"]) / 1000.0,
            "rack_peak_fp8_dense_pflops": (n * peaks["fp8_dense"]) / 1000.0,
            "rack_peak_bf16_dense_pflops": (n * peaks["bf16_dense"]) / 1000.0,
            "rack_hbm4_capacity_tb": hbm_cap_tb,
            "rack_hbm4_bandwidth_tb_s": hbm_bw_tb_s,
            "aggregate_fabric_bidir_tb_s": fabric_agg_tb_s,
            "bisection_bw_tb_s": bisection_tb_s,
            "rack_power_kw": float(ep["rack_power_kw"]),
            "power_breakdown_sum_kw": pwr_sum_kw,
            "power_breakdown_kw": ep["power_breakdown_kw"],
            "cooling": ep["cooling"],
        }

    def validate_config(self, rel_tol: float = 1e-4) -> List[str]:
        """Validate all single-GPU and ENKI-Pod72 rack invariants against YAML."""
        errors: List[str] = []
        peaks = self.all_peak_tflops("boost")
        for mode, spec_val in self.tensor_core["peak_tflops_boost"].items():
            if not math.isclose(peaks[mode], spec_val, rel_tol=rel_tol):
                errors.append(f"peak[{mode}]: {peaks[mode]} != {spec_val}")

        bws = self.bandwidths_gb_s()
        for key, spec_val in [
            ("hbm4_total_gb_s", self.memory["hbm4"]["total_bandwidth_gb_s"]),
            ("l2_total_gb_s", self.memory["l2_cache"]["total_bandwidth_gb_s"]),
            ("l1_smem_uni_gb_s", self.memory["l1_shared_mem"]["total_unidirectional_bw_gb_s"]),
            ("d2d_uni_gb_s", self.interconnect["d2d_bridge"]["unidirectional_bw_gb_s"]),
            ("d2d_bidir_gb_s", self.interconnect["d2d_bridge"]["bidirectional_bw_gb_s"]),
            ("cpo_uni_gb_s", self.interconnect["cpo_fabric"]["total_unidirectional_gb_s"]),
            ("cpo_bidir_gb_s", self.interconnect["cpo_fabric"]["total_bidirectional_gb_s"]),
        ]:
            if not math.isclose(bws[key], spec_val, rel_tol=rel_tol):
                errors.append(f"bw[{key}]: {bws[key]} != {spec_val}")

        area_die = sum(self.physical["area_per_die_mm2"].values())
        if not math.isclose(area_die, self.gpu["die_area_per_die_mm2"], rel_tol=rel_tol):
            errors.append(f"area_per_die: {area_die} != {self.gpu['die_area_per_die_mm2']}")
        tr_die = sum(self.physical["transistors_per_die_billions"].values())
        if not math.isclose(tr_die, self.gpu["transistors_per_die_billions"], rel_tol=rel_tol):
            errors.append(f"tr_per_die: {tr_die} != {self.gpu['transistors_per_die_billions']}")
        density = (tr_die * 1000.0) / area_die
        if not math.isclose(density, self.gpu["transistor_density_mtr_per_mm2"], rel_tol=5e-4):
            errors.append(f"density: {density:.2f} != {self.gpu['transistor_density_mtr_per_mm2']}")
        pwr_sum = sum(self.physical["power"]["breakdown_watts"].values())
        if not math.isclose(pwr_sum, self.physical["power"]["tdp_watts"], rel_tol=rel_tol):
            errors.append(f"power: {pwr_sum} != {self.physical['power']['tdp_watts']}")

        rack = self.rack_summary()
        ep = self.enki_pod
        for key in (
            "rack_peak_fp4_dense_pflops",
            "rack_peak_fp4_sparse_pflops",
            "rack_peak_fp8_dense_pflops",
            "rack_peak_bf16_dense_pflops",
            "rack_hbm4_capacity_tb",
            "rack_hbm4_bandwidth_tb_s",
            "aggregate_fabric_bidir_tb_s",
            "bisection_bw_tb_s",
        ):
            if not math.isclose(rack[key], ep[key], rel_tol=rel_tol):
                errors.append(f"rack[{key}]: {rack[key]} != {ep[key]}")
        if not math.isclose(rack["power_breakdown_sum_kw"], rack["rack_power_kw"], rel_tol=rel_tol):
            errors.append(
                f"rack_power: {rack['power_breakdown_sum_kw']} != {rack['rack_power_kw']}"
            )
        return errors

    def as_reference_gpu(self) -> ReferenceGPU:
        peaks = self.all_peak_tflops("boost")
        bws = self.bandwidths_gb_s()
        return ReferenceGPU(
            name=f"{self.gpu['name']} ({self.gpu['codename']})",
            short_name=self.gpu["name"],
            tdp_watts=float(self.physical["power"]["tdp_watts"]),
            hbm_capacity_gb=float(self.memory["hbm4"]["total_capacity_gb"]),
            hbm_bandwidth_gb_s=bws["hbm4_total_gb_s"],
            nvlink_bidir_gb_s=bws["cpo_bidir_gb_s"],
            fp4_dense_tflops=peaks["fp4_dense"],
            fp4_sparse_tflops=peaks["fp4_sparse"],
            fp8_dense_tflops=peaks["fp8_dense"],
            fp8_sparse_tflops=peaks["fp8_sparse"],
            bf16_dense_tflops=peaks["bf16_dense"],
            bf16_sparse_tflops=peaks["bf16_sparse"],
            fp32_simt_tflops=peaks["fp32_simt"],
            fp64_tflops=peaks["fp64_tensor_dense"],
            sustained_compute_eff=0.78,
            sustained_hbm_eff=0.84,
        )


# ---------------------------------------------------------------------------
# 2. Single-GPU 4-Way Comparison
# ---------------------------------------------------------------------------
def build_single_gpu_comparison(
    enki1_model: Enki1ArchModel, enki2_model: Enki2Model
) -> List[Dict[str, Any]]:
    """Compare H100 SXM5, Blackwell B200, ENKI-1, and ENKI-2."""
    gpus = [
        ("H100 SXM5", REFERENCE_GPUS["H100_SXM5"], "HBM3", 0.0),
        ("B200 SXM", REFERENCE_GPUS["B200_SXM"], "HBM3e", 10000.0),
        ("ENKI-1", enki1_model.as_reference_gpu(), "HBM3e", enki1_model.bandwidths_gb_s()["d2d_bidir_gb_s"]),
        ("ENKI-2", enki2_model.as_reference_gpu(), "HBM4", enki2_model.bandwidths_gb_s()["d2d_bidir_gb_s"]),
    ]
    rows: List[Dict[str, Any]] = []
    for label, g, hbm_gen, d2d_bw in gpus:
        fp4_eff = g.fp4_dense_tflops if g.fp4_dense_tflops > 0 else g.fp8_dense_tflops
        rows.append({
            "gpu": label,
            "full_name": g.name,
            "hbm_gen": hbm_gen,
            "hbm_capacity_gb": g.hbm_capacity_gb,
            "hbm_bandwidth_gb_s": round(g.hbm_bandwidth_gb_s, 1),
            "fabric_bidir_gb_s": round(g.nvlink_bidir_gb_s, 1),
            "d2d_bidir_gb_s": round(d2d_bw, 1),
            "tdp_watts": g.tdp_watts,
            "fp4_dense_tflops": round(g.fp4_dense_tflops, 2),
            "fp4_sparse_tflops": round(g.fp4_sparse_tflops, 2),
            "fp8_dense_tflops": round(g.fp8_dense_tflops, 2),
            "bf16_dense_tflops": round(g.bf16_dense_tflops, 2),
            "fp4_tflops_per_watt": round(g.fp4_dense_tflops / g.tdp_watts, 3),
            "fp8_tflops_per_watt": round(g.fp8_dense_tflops / g.tdp_watts, 3),
            "ridge_fp4_hbm": round((fp4_eff * 1000.0) / g.hbm_bandwidth_gb_s, 1),
            "ridge_fp8_hbm": round((g.fp8_dense_tflops * 1000.0) / g.hbm_bandwidth_gb_s, 1),
            "ridge_bf16_hbm": round((g.bf16_dense_tflops * 1000.0) / g.hbm_bandwidth_gb_s, 1),
        })
    return rows


# ---------------------------------------------------------------------------
# 3. 72-GPU Rack Cluster Simulator (ENKI-Pod72 vs GB200 NVL72)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RackClusterSpec:
    name: str
    gpu: ReferenceGPU
    num_gpus: int
    rack_power_kw: float
    fabric_bidir_per_gpu_gb_s: float
    switch_hop_latency_us: float
    sharp_in_network: bool = True


@dataclass(frozen=True)
class FrontierModelSpec:
    name: str
    short_name: str
    total_params_b: float
    active_params_b: float
    num_layers: int
    hidden_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    num_experts: int
    top_k_experts: int
    precision: str
    tp: int
    pp: int
    ep: int
    batch_per_replica: int
    prompt_len: int = 2048
    kv_len: int = 2048


FRONTIER_MODELS: List[FrontierModelSpec] = [
    FrontierModelSpec(
        name="Llama-3 405B (MXFP4)",
        short_name="Llama-3 405B",
        total_params_b=405.0,
        active_params_b=405.0,
        num_layers=126,
        hidden_dim=16384,
        num_heads=128,
        num_kv_heads=8,
        head_dim=128,
        num_experts=1,
        top_k_experts=1,
        precision="fp4",
        tp=8,
        pp=1,
        ep=1,
        batch_per_replica=64,
    ),
    FrontierModelSpec(
        name="Frontier 1.8T MoE (MXFP4)",
        short_name="1.8T MoE",
        total_params_b=1800.0,
        active_params_b=280.0,
        num_layers=120,
        hidden_dim=16384,
        num_heads=128,
        num_kv_heads=16,
        head_dim=128,
        num_experts=16,
        top_k_experts=2,
        precision="fp4",
        tp=4,
        pp=1,
        ep=6,
        batch_per_replica=128,
    ),
    FrontierModelSpec(
        name="Frontier 10T MoE (MXFP4)",
        short_name="10T MoE",
        total_params_b=10000.0,
        active_params_b=640.0,
        num_layers=160,
        hidden_dim=20480,
        num_heads=160,
        num_kv_heads=16,
        head_dim=128,
        num_experts=64,
        top_k_experts=4,
        precision="fp4",
        tp=4,
        pp=2,
        ep=9,
        batch_per_replica=256,
    ),
]


def simulate_rack_cluster(
    cluster: RackClusterSpec,
    fm: FrontierModelSpec,
) -> Dict[str, Any]:
    """Simulate TP + PP + EP inference on a 72-GPU liquid-cooled rack."""
    gpus_per_replica = fm.tp * fm.pp * fm.ep
    if cluster.num_gpus % gpus_per_replica != 0:
        raise ValueError(
            f"Cluster size {cluster.num_gpus} not divisible by TP*PP*EP={gpus_per_replica}"
        )
    dp_replicas = cluster.num_gpus // gpus_per_replica
    gpu = cluster.gpu

    weight_bytes_per_param = (4.0 + 8.0 / 32.0) / 8.0 if fm.precision == "fp4" else 1.03125
    kv_bytes_per_elem = 1.0
    peak_tflops = gpu.fp4_dense_tflops if fm.precision == "fp4" else gpu.fp8_dense_tflops

    if fm.num_experts > 1:
        dense_share_b = fm.active_params_b * 0.25
        expert_share_b = fm.total_params_b - dense_share_b
        weight_gb_per_gpu = (
            (dense_share_b / (fm.tp * fm.pp)) + (expert_share_b / (fm.tp * fm.pp * fm.ep))
        ) * weight_bytes_per_param
    else:
        weight_gb_per_gpu = (fm.total_params_b / (fm.tp * fm.pp)) * weight_bytes_per_param

    kv_bytes_per_tok = 2.0 * fm.num_layers * fm.num_kv_heads * fm.head_dim * kv_bytes_per_elem
    kv_gb_per_gpu = (fm.batch_per_replica * fm.kv_len * kv_bytes_per_tok) / (
        1e9 * fm.tp * fm.pp
    )
    hbm_util_cap_pct = ((weight_gb_per_gpu + kv_gb_per_gpu) / gpu.hbm_capacity_gb) * 100.0

    microbatches = 8
    pp_eff = 1.0 if fm.pp == 1 else microbatches / (microbatches + fm.pp - 1)

    fabric_uni_bw = (cluster.fabric_bidir_per_gpu_gb_s * 0.5) * 1e9 * 0.78
    sharp_factor = 1.0 if cluster.sharp_in_network else 1.85

    # ---------------- PREFILL ----------------
    prefill_tokens = fm.batch_per_replica * fm.prompt_len
    prefill_flops_per_gpu = (
        2.0 * fm.active_params_b * 1e9 * prefill_tokens
        + 4.0 * fm.num_layers * fm.num_heads * fm.head_dim * (fm.prompt_len ** 2) * fm.batch_per_replica
    ) / gpus_per_replica

    t_pre_compute = prefill_flops_per_gpu / (
        peak_tflops * 1e12 * gpu.sustained_compute_eff * pp_eff
    )
    tp_bytes_pre = (
        2.0 * (fm.num_layers / fm.pp) * prefill_tokens * fm.hidden_dim * 2.0
        * ((fm.tp - 1) / fm.tp) * sharp_factor
        if fm.tp > 1 else 0.0
    )
    ep_bytes_pre = (
        2.0 * (fm.num_layers / fm.pp) * (prefill_tokens / fm.ep) * fm.top_k_experts
        * fm.hidden_dim * 1.0 * ((fm.ep - 1) / fm.ep)
        if fm.ep > 1 else 0.0
    )
    pp_bytes_pre = (
        prefill_tokens * fm.hidden_dim * 2.0 if fm.pp > 1 else 0.0
    )
    t_pre_comm = (tp_bytes_pre + ep_bytes_pre + pp_bytes_pre) / fabric_uni_bw
    ttft_s = t_pre_compute + t_pre_comm
    rack_prefill_tok_s = (prefill_tokens / ttft_s) * dp_replicas

    # ---------------- DECODE ----------------
    if fm.num_experts > 1:
        p_hit = 1.0 - ((fm.num_experts - fm.top_k_experts) / fm.num_experts) ** fm.batch_per_replica
        dense_read_gb = (fm.active_params_b * 0.25 / (fm.tp * fm.pp)) * weight_bytes_per_param
        expert_read_gb = (
            ((fm.total_params_b - fm.active_params_b * 0.25) / (fm.tp * fm.pp * fm.ep))
            * p_hit
            * weight_bytes_per_param
        )
        decode_weight_bytes_gpu = (dense_read_gb + expert_read_gb) * 1e9
    else:
        decode_weight_bytes_gpu = weight_gb_per_gpu * 1e9

    decode_kv_bytes_gpu = kv_gb_per_gpu * 1e9
    decode_hbm_bytes_gpu = decode_weight_bytes_gpu + decode_kv_bytes_gpu

    decode_flops_gpu = (
        2.0 * fm.active_params_b * 1e9 * fm.batch_per_replica
        + 4.0 * fm.num_layers * fm.num_heads * fm.head_dim * fm.kv_len * fm.batch_per_replica
    ) / gpus_per_replica

    t_dec_compute = decode_flops_gpu / (
        peak_tflops * 1e12 * (gpu.sustained_compute_eff * 0.90) * pp_eff
    )
    t_dec_mem = decode_hbm_bytes_gpu / (gpu.hbm_bandwidth_gb_s * 1e9 * gpu.sustained_hbm_eff)

    tp_bytes_dec = (
        2.0 * (fm.num_layers / fm.pp) * fm.batch_per_replica * fm.hidden_dim * 2.0
        * ((fm.tp - 1) / fm.tp) * sharp_factor
        if fm.tp > 1 else 0.0
    )
    ep_bytes_dec = (
        2.0 * (fm.num_layers / fm.pp) * (fm.batch_per_replica / fm.ep) * fm.top_k_experts
        * fm.hidden_dim * 1.0 * ((fm.ep - 1) / fm.ep)
        if fm.ep > 1 else 0.0
    )
    n_collectives = (2 if fm.tp > 1 else 0) + (2 if fm.ep > 1 else 0)
    t_dec_comm_lat = (fm.num_layers / fm.pp) * n_collectives * (cluster.switch_hop_latency_us * 1e-6)
    t_dec_comm = (tp_bytes_dec + ep_bytes_dec) / fabric_uni_bw + t_dec_comm_lat

    t_dec_overhead = (fm.num_layers / fm.pp) * 1.8e-6
    itl_s = max(t_dec_compute, t_dec_mem) + t_dec_comm + t_dec_overhead

    rack_decode_tok_s = (fm.batch_per_replica / itl_s) * dp_replicas
    per_user_tok_s = 1.0 / itl_s
    comm_overhead_pct = (t_dec_comm / itl_s) * 100.0
    decode_tok_s_per_kw = rack_decode_tok_s / cluster.rack_power_kw
    prefill_tok_s_per_kw = rack_prefill_tok_s / cluster.rack_power_kw

    return {
        "cluster": cluster.name,
        "model": fm.name,
        "short_model": fm.short_name,
        "parallelism": f"TP={fm.tp}, PP={fm.pp}, EP={fm.ep}, DP={dp_replicas}",
        "dp_replicas": dp_replicas,
        "rack_batch_size": fm.batch_per_replica * dp_replicas,
        "weight_gb_per_gpu": round(weight_gb_per_gpu, 2),
        "kv_gb_per_gpu": round(kv_gb_per_gpu, 2),
        "hbm_footprint_pct": round(hbm_util_cap_pct, 2),
        "ttft_ms": round(ttft_s * 1e3, 2),
        "rack_prefill_tok_s": round(rack_prefill_tok_s, 1),
        "itl_ms": round(itl_s * 1e3, 3),
        "per_user_tok_s": round(per_user_tok_s, 1),
        "rack_decode_tok_s": round(rack_decode_tok_s, 1),
        "comm_overhead_pct": round(comm_overhead_pct, 2),
        "decode_tok_s_per_kw": round(decode_tok_s_per_kw, 1),
        "prefill_tok_s_per_kw": round(prefill_tok_s_per_kw, 1),
        "rack_power_kw": cluster.rack_power_kw,
    }


def run_rack_comparison(enki2_model: Enki2Model) -> List[Dict[str, Any]]:
    """Compare ENKI-Pod72 (72x ENKI-2) vs NVIDIA GB200 NVL72 (72x B200)."""
    ep = enki2_model.enki_pod
    enki_pod72 = RackClusterSpec(
        name="ENKI-Pod72 (72× ENKI-2)",
        gpu=enki2_model.as_reference_gpu(),
        num_gpus=ep["num_gpus"],
        rack_power_kw=float(ep["rack_power_kw"]),
        fabric_bidir_per_gpu_gb_s=float(ep["per_gpu_fabric_bidir_gb_s"]),
        switch_hop_latency_us=1.8,
        sharp_in_network=True,
    )
    gb200_nvl72 = RackClusterSpec(
        name="NVIDIA GB200 NVL72 (72× B200)",
        gpu=REFERENCE_GPUS["B200_SXM"],
        num_gpus=72,
        rack_power_kw=120.0,
        fabric_bidir_per_gpu_gb_s=1800.0,
        switch_hop_latency_us=2.6,
        sharp_in_network=True,
    )

    comparisons: List[Dict[str, Any]] = []
    for fm in FRONTIER_MODELS:
        res_nvl = simulate_rack_cluster(gb200_nvl72, fm)
        res_ep = simulate_rack_cluster(enki_pod72, fm)
        comparisons.append({
            "model": fm.name,
            "short_model": fm.short_name,
            "parallelism": res_ep["parallelism"],
            "gb200_nvl72": res_nvl,
            "enki_pod72": res_ep,
            "speedup_decode": round(
                res_ep["rack_decode_tok_s"] / res_nvl["rack_decode_tok_s"], 2
            ),
            "speedup_prefill": round(
                res_ep["rack_prefill_tok_s"] / res_nvl["rack_prefill_tok_s"], 2
            ),
            "efficiency_gain_tok_per_kw": round(
                res_ep["decode_tok_s_per_kw"] / res_nvl["decode_tok_s_per_kw"], 2
            ),
        })
    return comparisons


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def generate_enki2_cluster_reports(reports_dir: Path = REPORTS_DIR) -> Dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    enki1_model = Enki1ArchModel()
    enki2_model = Enki2Model()

    e1_errors = enki1_model.validate_config()
    e2_errors = enki2_model.validate_config()
    if e1_errors or e2_errors:
        raise RuntimeError(f"Config validation errors: ENKI-1={e1_errors}, ENKI-2={e2_errors}")

    single_gpu = build_single_gpu_comparison(enki1_model, enki2_model)
    rack_comp = run_rack_comparison(enki2_model)

    results: Dict[str, Any] = {
        "enki1": enki1_model.summary_dict(),
        "enki2": {
            "gpu": enki2_model.gpu,
            "clocks": enki2_model.clocks,
            "compute": enki2_model.compute,
            "peak_tflops_boost": enki2_model.all_peak_tflops("boost"),
            "peak_tflops_base": enki2_model.all_peak_tflops("base"),
            "bandwidths_gb_s": enki2_model.bandwidths_gb_s(),
            "ridge_points_boost": enki2_model.ridge_points("boost"),
            "rack_summary": enki2_model.rack_summary(),
            "config_validation_errors": e2_errors,
        },
        "single_gpu_comparison": single_gpu,
        "rack_cluster_comparison": rack_comp,
    }

    (reports_dir / "enki2_cluster_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    generate_enki2_comparison_svg(single_gpu, rack_comp, reports_dir / "enki2_vs_b200_vs_h100.svg")
    generate_enki_pod72_topology_svg(enki2_model, reports_dir / "enki_pod72_topology.svg")
    generate_hadamard_error_reduction_svg(reports_dir / "hadamard_error_reduction.svg")
    generate_hero_banner_svg(reports_dir / "nam_enki_hero_banner.svg")
    generate_fullstack_pipeline_svg(reports_dir / "fullstack_pipeline.svg")
    generate_dashboard_html(results, reports_dir / "dashboard.html")

    return results


if __name__ == "__main__":
    res = generate_enki2_cluster_reports()
    e2 = res["enki2"]
    print(f"[OK] NAM ENKI-2 & ENKI-Pod72 reports generated in {REPORTS_DIR}")
    print(
        f"     ENKI-2: {e2['peak_tflops_boost']['fp4_dense']:,.2f} TFLOPS FP4 Dense | "
        f"HBM4: {e2['bandwidths_gb_s']['hbm4_total_gb_s']:,.1f} GB/s | "
        f"EnkiOptic-6: {e2['bandwidths_gb_s']['cpo_bidir_gb_s']:,.0f} GB/s"
    )
    for rc in res["rack_cluster_comparison"]:
        ep = rc["enki_pod72"]
        print(
            f"     {rc['short_model']:14s}: {ep['rack_decode_tok_s']:10,.1f} dec tok/s "
            f"({rc['speedup_decode']:.2f}x vs NVL72, {ep['decode_tok_s_per_kw']:,.1f} tok/s/kW)"
        )
