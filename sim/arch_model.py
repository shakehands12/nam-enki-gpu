"""Architectural Performance, Power, Area & Roofline Model for NAM / ENKI-1.

Dynamically loads all hardware parameters from ``specs/enki1_config.yaml`` and
derives peak/sustained compute throughput, memory/interconnect bandwidths,
arithmetic intensity ridge points, die area/transistor budgets, and power/
thermal envelopes from first principles.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import math
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "specs" / "enki1_config.yaml"


@dataclass(frozen=True)
class ReferenceGPU:
    """Published architectural targets for baseline comparison (H100 SXM5, B200 SXM)."""

    name: str
    short_name: str
    tdp_watts: float
    hbm_capacity_gb: float
    hbm_bandwidth_gb_s: float
    nvlink_bidir_gb_s: float
    fp4_dense_tflops: float  # 0.0 if native FP4 is unsupported
    fp4_sparse_tflops: float
    fp8_dense_tflops: float
    fp8_sparse_tflops: float
    bf16_dense_tflops: float
    bf16_sparse_tflops: float
    fp32_simt_tflops: float
    fp64_tflops: float
    sustained_compute_eff: float = 0.72
    sustained_hbm_eff: float = 0.80


# Industry reference baselines (FP4/FP8/BF16 dense & 2:4 sparse specs)
REFERENCE_GPUS: Dict[str, ReferenceGPU] = {
    "H100_SXM5": ReferenceGPU(
        name="NVIDIA H100 SXM5 (Hopper)",
        short_name="H100 SXM5",
        tdp_watts=700.0,
        hbm_capacity_gb=80.0,
        hbm_bandwidth_gb_s=3350.0,
        nvlink_bidir_gb_s=900.0,
        fp4_dense_tflops=0.0,      # No native FP4 Tensor Core; falls back to FP8
        fp4_sparse_tflops=0.0,
        fp8_dense_tflops=1979.0,
        fp8_sparse_tflops=3958.0,
        bf16_dense_tflops=989.5,
        bf16_sparse_tflops=1979.0,
        fp32_simt_tflops=67.0,
        fp64_tflops=67.0,
        sustained_compute_eff=0.70,
        sustained_hbm_eff=0.78,
    ),
    "B200_SXM": ReferenceGPU(
        name="NVIDIA B200 SXM (Blackwell)",
        short_name="B200 SXM",
        tdp_watts=1000.0,
        hbm_capacity_gb=192.0,
        hbm_bandwidth_gb_s=8000.0,
        nvlink_bidir_gb_s=1800.0,
        fp4_dense_tflops=9000.0,
        fp4_sparse_tflops=18000.0,
        fp8_dense_tflops=4500.0,
        fp8_sparse_tflops=9000.0,
        bf16_dense_tflops=2250.0,
        bf16_sparse_tflops=4500.0,
        fp32_simt_tflops=75.0,
        fp64_tflops=37.0,
        sustained_compute_eff=0.72,
        sustained_hbm_eff=0.80,
    ),
}


class Enki1ArchModel:
    """First-principles architectural PPA & roofline model loaded from enki1_config.yaml."""

    def __init__(self, config_path: Optional[Path | str] = None) -> None:
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        with self.config_path.open("r", encoding="utf-8") as fh:
            self.cfg: Dict[str, Any] = yaml.safe_load(fh)

        # Convenient section references
        self.gpu = self.cfg["gpu"]
        self.clocks = self.cfg["clocks"]
        self.compute = self.cfg["compute"]
        self.tensor_core = self.cfg["tensor_core"]
        self.precision_formats = self.cfg["precision_formats"]
        self.memory = self.cfg["memory"]
        self.interconnect = self.cfg["interconnect"]
        self.system_engines = self.cfg["system_engines"]
        self.physical = self.cfg["physical"]

    # ------------------------------------------------------------------
    # Compute Throughput
    # ------------------------------------------------------------------
    def compute_tflops(self, mode: str, clock_ghz: Optional[float] = None) -> float:
        """Compute theoretical peak TFLOPS for a precision mode at a given clock.

        Formula: active_sms * ops_per_cycle_per_sm * clock_ghz / 1e3
        """
        ops_map = self.tensor_core["ops_per_cycle_per_sm"]
        if mode not in ops_map:
            raise KeyError(f"Unknown precision mode '{mode}'. Valid: {sorted(ops_map)}")
        freq = self.clocks["boost_clock_ghz"] if clock_ghz is None else clock_ghz
        active_sms = self.compute["total_active_sms"]
        ops_per_cycle = ops_map[mode]
        return (active_sms * ops_per_cycle * freq) / 1000.0

    def all_peak_tflops(self, clock_mode: str = "boost") -> Dict[str, float]:
        """Return peak TFLOPS for all precision modes at 'boost' or 'base' clock."""
        if clock_mode == "boost":
            freq = self.clocks["boost_clock_ghz"]
        elif clock_mode == "base":
            freq = self.clocks["base_clock_ghz"]
        else:
            raise ValueError(f"clock_mode must be 'boost' or 'base', got '{clock_mode}'")
        return {
            mode: self.compute_tflops(mode, clock_ghz=freq)
            for mode in self.tensor_core["ops_per_cycle_per_sm"]
        }

    def sustained_tflops(
        self,
        mode: str,
        tdp_watts: Optional[float] = None,
        utilization_eff: float = 0.78,
    ) -> float:
        """Estimate realistic sustained TFLOPS under power/thermal throttling.

        Under heavy dense Tensor Core load at nominal TDP, sustained clock sits
        between base and boost (typically ~93% of boost at 1000W TDP, scaling
        with cube-root DVFS power-frequency relationship).
        """
        nom_tdp = self.physical["power"]["tdp_watts"]
        eff_tdp = nom_tdp if tdp_watts is None else tdp_watts
        # Sustained clock at nominal TDP: ~1.79 GHz (between 1.65 base and 1.92 boost)
        base_f = self.clocks["base_clock_ghz"]
        boost_f = self.clocks["boost_clock_ghz"]
        nominal_sustained_f = base_f + 0.52 * (boost_f - base_f)
        # DVFS scaling P ~ f^3 -> f ~ (P / P_nom)^(1/3), clamped to [base, boost]
        scaled_f = nominal_sustained_f * ((eff_tdp / nom_tdp) ** (1.0 / 3.0))
        sustained_f = max(base_f * 0.85, min(boost_f, scaled_f))
        return self.compute_tflops(mode, clock_ghz=sustained_f) * utilization_eff

    def all_sustained_tflops(
        self, tdp_watts: Optional[float] = None, utilization_eff: float = 0.78
    ) -> Dict[str, float]:
        return {
            mode: self.sustained_tflops(mode, tdp_watts=tdp_watts, utilization_eff=utilization_eff)
            for mode in self.tensor_core["ops_per_cycle_per_sm"]
        }

    # ------------------------------------------------------------------
    # Memory & Interconnect Bandwidths (Derived from First Principles)
    # ------------------------------------------------------------------
    def bandwidths_gb_s(self) -> Dict[str, float]:
        """Compute all memory and interconnect bandwidths (GB/s) from wire/bus specs."""
        hbm = self.memory["hbm3e"]
        l2 = self.memory["l2_cache"]
        l1 = self.memory["l1_shared_mem"]
        d2d = self.interconnect["d2d_bridge"]
        nvl = self.interconnect["nvlink5"]
        pcie = self.interconnect["pcie"]

        # HBM3e: num_stacks * bus_width_bits * data_rate_gbps / 8
        hbm_per_stack = (hbm["bus_width_bits_per_stack"] * hbm["data_rate_gbps"]) / 8.0
        hbm_total = hbm["num_stacks"] * hbm_per_stack

        # L2: total_slices * bytes_per_cycle_per_slice * l2_clock_ghz
        l2_total = (
            l2["total_slices"]
            * l2["bandwidth_bytes_per_cycle_per_slice"]
            * self.clocks["l2_clock_ghz"]
        )

        # L1/SMEM: active_sms * unidirectional_bytes_per_cycle_per_sm * boost_clock_ghz
        l1_total = (
            self.compute["total_active_sms"]
            * l1["unidirectional_bw_bytes_per_cycle_per_sm"]
            * self.clocks["boost_clock_ghz"]
        )

        # D2D EnkiBridge-10T: wires_per_dir * data_rate_gbps / 8
        d2d_uni = (d2d["total_wires_per_dir"] * d2d["data_rate_gbps_per_wire"]) / 8.0
        d2d_bidir = d2d_uni * 2.0

        # NVLink-5
        nvl_uni = nvl["num_links"] * nvl["per_link_unidirectional_gb_s"]
        nvl_bidir = nvl["num_links"] * nvl["per_link_bidirectional_gb_s"]

        # PCIe Gen6 x16 (raw FLIT mode: 64 GT/s * 16 / 8 = 128 GB/s uni)
        pcie_uni = (pcie["lanes"] * pcie["data_rate_gt_s_per_lane"]) / 8.0
        pcie_bidir = pcie_uni * 2.0

        return {
            "hbm3e_per_stack_gb_s": hbm_per_stack,
            "hbm3e_total_gb_s": hbm_total,
            "l2_total_gb_s": l2_total,
            "l1_smem_uni_gb_s": l1_total,
            "d2d_uni_gb_s": d2d_uni,
            "d2d_bidir_gb_s": d2d_bidir,
            "nvlink5_uni_gb_s": nvl_uni,
            "nvlink5_bidir_gb_s": nvl_bidir,
            "pcie6_raw_uni_gb_s": pcie_uni,
            "pcie6_raw_bidir_gb_s": pcie_bidir,
            "decompression_gb_s": float(self.system_engines["decompression_engine"]["throughput_gb_s"]),
        }

    # ------------------------------------------------------------------
    # Roofline Arithmetic Intensity Ridge Points (FLOPs / Byte)
    # ------------------------------------------------------------------
    def ridge_points(self, clock_mode: str = "boost") -> Dict[str, Dict[str, float]]:
        """Compute arithmetic intensity ridge points (FLOPs/Byte) for each precision.

        Ridge point AI* = Peak_FLOP/s / Bandwidth_Bytes/s = (TFLOPS * 1e3) / GB_s.
        """
        peaks = self.all_peak_tflops(clock_mode=clock_mode)
        bws = self.bandwidths_gb_s()
        roofs = {
            "hbm3e": bws["hbm3e_total_gb_s"],
            "d2d_uni": bws["d2d_uni_gb_s"],
            "d2d_bidir": bws["d2d_bidir_gb_s"],
            "l2": bws["l2_total_gb_s"],
            "l1_smem": bws["l1_smem_uni_gb_s"],
        }
        result: Dict[str, Dict[str, float]] = {}
        for mode, tflops in peaks.items():
            flops_g = tflops * 1000.0  # GFLOP/s
            result[mode] = {
                roof_name: flops_g / bw_gb_s for roof_name, bw_gb_s in roofs.items()
            }
        return result

    def roofline_attainable_tflops(
        self,
        mode: str,
        arithmetic_intensity: float,
        bandwidth_gb_s: Optional[float] = None,
        clock_mode: str = "boost",
    ) -> float:
        """Compute ideal Roofline attainable TFLOPS at given AI (FLOPs/Byte)."""
        peak = self.all_peak_tflops(clock_mode=clock_mode)[mode]
        bw = self.bandwidths_gb_s()["hbm3e_total_gb_s"] if bandwidth_gb_s is None else bandwidth_gb_s
        mem_bound_tflops = (arithmetic_intensity * bw) / 1000.0
        return min(peak, mem_bound_tflops)

    # ------------------------------------------------------------------
    # Area, Transistors & Power/Thermal Analysis
    # ------------------------------------------------------------------
    def area_breakdown(self) -> Dict[str, Any]:
        """Return per-die and dual-die area breakdown with percentages."""
        num_dies = self.gpu["num_dies"]
        per_die_map = self.physical["area_per_die_mm2"]
        per_die_sum = sum(per_die_map.values())
        total_sum = per_die_sum * num_dies

        components = {}
        for comp, mm2 in per_die_map.items():
            components[comp] = {
                "per_die_mm2": float(mm2),
                "total_mm2": float(mm2 * num_dies),
                "share_pct": (mm2 / per_die_sum) * 100.0,
            }

        return {
            "num_dies": num_dies,
            "per_die_mm2": per_die_sum,
            "total_mm2": total_sum,
            "spec_per_die_mm2": float(self.gpu["die_area_per_die_mm2"]),
            "spec_total_mm2": float(self.gpu["total_die_area_mm2"]),
            "components": components,
        }

    def transistor_breakdown(self) -> Dict[str, Any]:
        """Return per-die and dual-die transistor count and density metrics."""
        num_dies = self.gpu["num_dies"]
        per_die_map = self.physical["transistors_per_die_billions"]
        per_die_sum = sum(per_die_map.values())
        total_sum = per_die_sum * num_dies
        area_per_die = self.gpu["die_area_per_die_mm2"]
        density = (per_die_sum * 1000.0) / area_per_die  # MTr / mm^2

        components = {}
        for comp, tr_b in per_die_map.items():
            components[comp] = {
                "per_die_billions": float(tr_b),
                "total_billions": float(tr_b * num_dies),
                "share_pct": (tr_b / per_die_sum) * 100.0,
            }

        return {
            "per_die_billions": per_die_sum,
            "total_billions": total_sum,
            "density_mtr_per_mm2": density,
            "components": components,
        }

    def power_thermal_budget(self) -> Dict[str, Any]:
        """Return package power breakdown, energy efficiency, and thermal metrics."""
        pwr = self.physical["power"]
        bd = pwr["breakdown_watts"]
        total_w = sum(bd.values())
        tdp_w = float(pwr["tdp_watts"])
        peaks = self.all_peak_tflops("boost")
        sustained = self.all_sustained_tflops()

        components = {
            comp: {"watts": float(w), "share_pct": (w / total_w) * 100.0}
            for comp, w in bd.items()
        }

        # Power density (W / cm^2) across active silicon area
        total_area_cm2 = self.gpu["total_die_area_mm2"] / 100.0
        power_density_w_per_cm2 = tdp_w / total_area_cm2

        # Peak and sustained TFLOPS/W
        efficiency_peak = {mode: val / tdp_w for mode, val in peaks.items()}
        efficiency_sustained = {mode: val / tdp_w for mode, val in sustained.items()}

        # D2D full-utilization power check from pJ/bit
        d2d = self.interconnect["d2d_bridge"]
        d2d_max_bits_per_s = self.bandwidths_gb_s()["d2d_bidir_gb_s"] * 8e9
        d2d_peak_dynamic_w = d2d_max_bits_per_s * (d2d["energy_pj_per_bit"] * 1e-12)

        return {
            "tdp_watts": tdp_w,
            "breakdown_sum_watts": total_w,
            "min_configurable_tdp_watts": float(pwr["min_configurable_tdp_watts"]),
            "max_configurable_tdp_watts": float(pwr["max_configurable_tdp_watts"]),
            "nominal_voltage_v": float(pwr["nominal_voltage_v"]),
            "tj_max_celsius": float(pwr["tj_max_celsius"]),
            "cooling_primary": pwr["cooling_primary"],
            "silicon_power_density_w_per_cm2": power_density_w_per_cm2,
            "d2d_peak_dynamic_watts": d2d_peak_dynamic_w,
            "components": components,
            "peak_tflops_per_watt": efficiency_peak,
            "sustained_tflops_per_watt": efficiency_sustained,
        }

    def effective_bytes_per_param(self, precision: str) -> float:
        """Return effective storage bytes per parameter including MX microscaling overhead."""
        p = precision.lower()
        mx_block = self.tensor_core["mx_block_size"]  # 32
        if p in ("fp4", "mxfp4"):
            # 4 bits/element + 8-bit E8M0 scale shared per 32 elements = 4.25 bits = 0.53125 B
            return (4.0 + 8.0 / mx_block) / 8.0
        if p in ("fp6", "mxfp6"):
            return (6.0 + 8.0 / mx_block) / 8.0
        if p in ("fp8", "mxfp8", "int8"):
            return (8.0 + 8.0 / mx_block) / 8.0
        if p in ("bf16", "fp16"):
            return 2.0
        if p in ("fp32", "tf32"):
            return 4.0
        if p == "fp64":
            return 8.0
        raise ValueError(f"Unsupported precision: {precision}")

    # ------------------------------------------------------------------
    # Config Self-Consistency Validation
    # ------------------------------------------------------------------
    def validate_config(self, rel_tol: float = 1e-6) -> List[str]:
        """Verify all derived values against stated values in specs/enki1_config.yaml.

        Returns a list of error strings (empty if 100% consistent).
        """
        errors: List[str] = []

        # 1. Peak TFLOPS
        derived_peaks = self.all_peak_tflops("boost")
        for mode, spec_val in self.tensor_core["peak_tflops_boost"].items():
            calc_val = derived_peaks[mode]
            if not math.isclose(calc_val, spec_val, rel_tol=rel_tol):
                errors.append(
                    f"peak_tflops_boost[{mode}]: derived={calc_val:.6f} != spec={spec_val:.6f}"
                )

        # 2. Bandwidths
        bws = self.bandwidths_gb_s()
        bw_checks = [
            ("hbm3e_total_gb_s", self.memory["hbm3e"]["total_bandwidth_gb_s"]),
            ("l2_total_gb_s", self.memory["l2_cache"]["total_bandwidth_gb_s"]),
            ("l1_smem_uni_gb_s", self.memory["l1_shared_mem"]["total_unidirectional_bw_gb_s"]),
            ("d2d_uni_gb_s", self.interconnect["d2d_bridge"]["unidirectional_bw_gb_s"]),
            ("d2d_bidir_gb_s", self.interconnect["d2d_bridge"]["bidirectional_bw_gb_s"]),
            ("nvlink5_uni_gb_s", self.interconnect["nvlink5"]["total_unidirectional_gb_s"]),
            ("nvlink5_bidir_gb_s", self.interconnect["nvlink5"]["total_bidirectional_gb_s"]),
            ("pcie6_raw_uni_gb_s", self.interconnect["pcie"]["raw_unidirectional_gb_s"]),
            ("pcie6_raw_bidir_gb_s", self.interconnect["pcie"]["raw_bidirectional_gb_s"]),
        ]
        for key, spec_val in bw_checks:
            if not math.isclose(bws[key], spec_val, rel_tol=rel_tol):
                errors.append(f"bandwidth[{key}]: derived={bws[key]:.4f} != spec={spec_val:.4f}")

        # 3. Area conservation
        area = self.area_breakdown()
        if not math.isclose(area["per_die_mm2"], area["spec_per_die_mm2"], rel_tol=rel_tol):
            errors.append(
                f"area_per_die: sum={area['per_die_mm2']} != spec={area['spec_per_die_mm2']}"
            )
        if not math.isclose(area["total_mm2"], area["spec_total_mm2"], rel_tol=rel_tol):
            errors.append(
                f"total_area: sum={area['total_mm2']} != spec={area['spec_total_mm2']}"
            )

        # 4. Transistor conservation
        tr = self.transistor_breakdown()
        if not math.isclose(
            tr["per_die_billions"], self.gpu["transistors_per_die_billions"], rel_tol=rel_tol
        ):
            errors.append(
                f"transistors_per_die: sum={tr['per_die_billions']} != spec={self.gpu['transistors_per_die_billions']}"
            )
        if not math.isclose(
            tr["density_mtr_per_mm2"], self.gpu["transistor_density_mtr_per_mm2"], rel_tol=rel_tol
        ):
            errors.append(
                f"transistor_density: derived={tr['density_mtr_per_mm2']} != spec={self.gpu['transistor_density_mtr_per_mm2']}"
            )

        # 5. Power conservation
        pwr = self.power_thermal_budget()
        if not math.isclose(pwr["breakdown_sum_watts"], pwr["tdp_watts"], rel_tol=rel_tol):
            errors.append(
                f"power_breakdown: sum={pwr['breakdown_sum_watts']} != tdp={pwr['tdp_watts']}"
            )

        return errors

    def as_reference_gpu(self) -> ReferenceGPU:
        """Convert ENKI-1 into a ReferenceGPU struct for apples-to-apples comparisons."""
        peaks = self.all_peak_tflops("boost")
        bws = self.bandwidths_gb_s()
        return ReferenceGPU(
            name=f"{self.gpu['name']} ({self.gpu['codename']})",
            short_name=self.gpu["name"],
            tdp_watts=float(self.physical["power"]["tdp_watts"]),
            hbm_capacity_gb=float(self.memory["hbm3e"]["total_capacity_gb"]),
            hbm_bandwidth_gb_s=bws["hbm3e_total_gb_s"],
            nvlink_bidir_gb_s=bws["nvlink5_bidir_gb_s"],
            fp4_dense_tflops=peaks["fp4_dense"],
            fp4_sparse_tflops=peaks["fp4_sparse"],
            fp8_dense_tflops=peaks["fp8_dense"],
            fp8_sparse_tflops=peaks["fp8_sparse"],
            bf16_dense_tflops=peaks["bf16_dense"],
            bf16_sparse_tflops=peaks["bf16_sparse"],
            fp32_simt_tflops=peaks["fp32_simt"],
            fp64_tflops=peaks["fp64_tensor_dense"],
            sustained_compute_eff=0.76,
            sustained_hbm_eff=0.82,
        )

    def summary_dict(self) -> Dict[str, Any]:
        """Export complete structured architectural summary."""
        return {
            "gpu": self.gpu,
            "clocks": self.clocks,
            "compute": {
                "total_gpcs": self.compute["total_gpcs"],
                "total_active_tpcs": self.compute["total_active_tpcs"],
                "total_active_sms": self.compute["total_active_sms"],
                "total_physical_sms": self.compute["total_physical_sms"],
                "total_tensor_cores": self.compute["total_tensor_cores"],
                "total_fp32_cores": self.compute["total_fp32_cores"],
                "total_fp64_cores": self.compute["total_fp64_cores"],
            },
            "peak_tflops_boost": self.all_peak_tflops("boost"),
            "peak_tflops_base": self.all_peak_tflops("base"),
            "sustained_tflops_1000w": self.all_sustained_tflops(),
            "bandwidths_gb_s": self.bandwidths_gb_s(),
            "ridge_points_boost": self.ridge_points("boost"),
            "area": self.area_breakdown(),
            "transistors": self.transistor_breakdown(),
            "power_thermal": self.power_thermal_budget(),
            "config_validation_errors": self.validate_config(),
        }
