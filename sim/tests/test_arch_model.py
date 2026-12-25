"""Unit tests validating mathematical invariants of the NAM / ENKI-1 simulator.

Covers:
  - Dynamic loading & consistency with specs/enki1_config.yaml
  - Compute throughput formulas (all precisions, base/boost, dense/2:4 sparse)
  - Memory & interconnect bandwidth formulas
  - Roofline arithmetic intensity ridge points
  - Area, transistor, and power conservation laws
  - Workload sanity checks (GEMM, LLM Prefill/Decode, FlashAttention-3, D2D/HBM)
  - End-to-end report & SVG XML validity
"""

from __future__ import annotations

from pathlib import Path
import json
import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.arch_model import Enki1ArchModel
from sim.generate_reports import generate_all_reports
from sim.workloads import (
    compare_gpus_on_llms,
    compute_sm_occupancy,
    run_d2d_hbm_analysis,
    run_flash_attention_suite,
    run_gemm_sweep,
    run_llm_suite,
    simulate_gemm,
)


class TestEnki1ArchModel(unittest.TestCase):
    """Validate architectural formulas and conservation laws against specs/enki1_config.yaml."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model = Enki1ArchModel()

    def test_config_self_consistency(self) -> None:
        errors = self.model.validate_config()
        self.assertEqual(errors, [], f"Config validation failed: {errors}")

    def test_peak_throughput_formulas(self) -> None:
        peaks_boost = self.model.all_peak_tflops("boost")
        peaks_base = self.model.all_peak_tflops("base")
        sms = self.model.compute["total_active_sms"]
        f_boost = self.model.clocks["boost_clock_ghz"]
        f_base = self.model.clocks["base_clock_ghz"]

        self.assertEqual(sms, 160)
        self.assertAlmostEqual(peaks_boost["fp4_dense"], 10066.3296, places=4)
        self.assertAlmostEqual(peaks_boost["fp4_sparse"], 20132.6592, places=4)
        self.assertAlmostEqual(peaks_boost["fp8_dense"], 5033.1648, places=4)
        self.assertAlmostEqual(peaks_boost["bf16_dense"], 2516.5824, places=4)
        self.assertAlmostEqual(peaks_boost["tf32_dense"], 1258.2912, places=4)
        self.assertAlmostEqual(peaks_boost["fp32_simt"], 78.6432, places=4)
        self.assertAlmostEqual(peaks_boost["fp64_tensor_dense"], 39.3216, places=4)

        # Sparsity = 2x dense and base/boost clock scaling
        for base_prec in ("fp4", "fp6", "fp8", "int8", "bf16", "fp16", "tf32"):
            self.assertAlmostEqual(
                peaks_boost[f"{base_prec}_sparse"],
                2.0 * peaks_boost[f"{base_prec}_dense"],
                places=6,
            )
        for mode, val in peaks_boost.items():
            self.assertAlmostEqual(peaks_base[mode] / val, f_base / f_boost, places=6)

    def test_sustained_throughput_bounds(self) -> None:
        peaks = self.model.all_peak_tflops("boost")
        sust = self.model.all_sustained_tflops()
        for mode in peaks:
            self.assertGreater(sust[mode], 0.0)
            self.assertLess(sust[mode], peaks[mode])

    def test_bandwidth_math(self) -> None:
        bws = self.model.bandwidths_gb_s()
        self.assertAlmostEqual(bws["hbm3e_per_stack_gb_s"], 1024.0, places=4)
        self.assertAlmostEqual(bws["hbm3e_total_gb_s"], 8192.0, places=4)
        self.assertAlmostEqual(bws["l2_total_gb_s"], 15728.64, places=4)
        self.assertAlmostEqual(bws["l1_smem_uni_gb_s"], 39321.6, places=4)
        self.assertAlmostEqual(bws["d2d_uni_gb_s"], 5000.0, places=4)
        self.assertAlmostEqual(bws["d2d_bidir_gb_s"], 10000.0, places=4)
        self.assertAlmostEqual(bws["nvlink5_uni_gb_s"], 900.0, places=4)
        self.assertAlmostEqual(bws["nvlink5_bidir_gb_s"], 1800.0, places=4)
        self.assertAlmostEqual(bws["pcie6_raw_uni_gb_s"], 128.0, places=4)
        self.assertAlmostEqual(bws["pcie6_raw_bidir_gb_s"], 256.0, places=4)

    def test_ridge_point_identities(self) -> None:
        peaks = self.model.all_peak_tflops("boost")
        bws = self.model.bandwidths_gb_s()
        ridge = self.model.ridge_points("boost")
        for mode, tflops in peaks.items():
            expected_hbm = (tflops * 1000.0) / bws["hbm3e_total_gb_s"]
            expected_l2 = (tflops * 1000.0) / bws["l2_total_gb_s"]
            self.assertAlmostEqual(ridge[mode]["hbm3e"], expected_hbm, places=6)
            self.assertAlmostEqual(ridge[mode]["l2"], expected_l2, places=6)
            # Faster cache roof -> lower ridge point
            self.assertLess(ridge[mode]["l1_smem"], ridge[mode]["l2"])
            self.assertLess(ridge[mode]["l2"], ridge[mode]["d2d_bidir"])
            self.assertLess(ridge[mode]["d2d_bidir"], ridge[mode]["hbm3e"])

    def test_area_transistor_power_conservation(self) -> None:
        area = self.model.area_breakdown()
        self.assertAlmostEqual(area["per_die_mm2"], 800.0, places=4)
        self.assertAlmostEqual(area["total_mm2"], 1600.0, places=4)
        self.assertAlmostEqual(
            sum(c["share_pct"] for c in area["components"].values()), 100.0, places=6
        )

        tr = self.model.transistor_breakdown()
        self.assertAlmostEqual(tr["per_die_billions"], 104.0, places=4)
        self.assertAlmostEqual(tr["total_billions"], 208.0, places=4)
        self.assertAlmostEqual(tr["density_mtr_per_mm2"], 130.0, places=4)
        self.assertAlmostEqual(
            sum(c["share_pct"] for c in tr["components"].values()), 100.0, places=6
        )

        pwr = self.model.power_thermal_budget()
        self.assertAlmostEqual(pwr["breakdown_sum_watts"], 1000.0, places=4)
        self.assertAlmostEqual(pwr["tdp_watts"], 1000.0, places=4)
        self.assertAlmostEqual(
            sum(c["share_pct"] for c in pwr["components"].values()), 100.0, places=6
        )
        # D2D peak dynamic power at 10 TB/s * 8 bits * 0.35 pJ/bit = 28.0 W
        self.assertAlmostEqual(pwr["d2d_peak_dynamic_watts"], 28.0, places=4)

    def test_mx_effective_bytes(self) -> None:
        # MXFP4: (4 + 8/32) / 8 = 0.53125 bytes/param
        self.assertAlmostEqual(self.model.effective_bytes_per_param("fp4"), 0.53125, places=6)
        self.assertAlmostEqual(self.model.effective_bytes_per_param("fp8"), 1.03125, places=6)
        self.assertAlmostEqual(self.model.effective_bytes_per_param("bf16"), 2.0, places=6)


class TestWorkloadsAndReports(unittest.TestCase):
    """Validate workload physics, roofline bounds, and report/SVG generation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model = Enki1ArchModel()

    def test_sm_occupancy_bounds(self) -> None:
        occ = compute_sm_occupancy(
            self.model,
            threads_per_block=256,
            regs_per_thread=128,
            smem_kb_per_block=96.0,
            tmem_kb_per_block=128.0,
            total_tiles=1024,
        )
        self.assertGreaterEqual(occ.active_blocks_per_sm, 1)
        self.assertGreater(occ.theoretical_occupancy, 0.0)
        self.assertLessEqual(occ.theoretical_occupancy, 1.0)
        self.assertGreater(occ.wave_efficiency, 0.0)
        self.assertLessEqual(occ.wave_efficiency, 1.0)

    def test_gemm_roofline_and_scaling(self) -> None:
        gemms = run_gemm_sweep(self.model)
        self.assertGreaterEqual(len(gemms), 15)
        for g in gemms:
            self.assertGreater(g["achieved_tflops"], 0.0)
            self.assertLessEqual(g["achieved_tflops"], g["roofline_cap_tflops"] + 1e-2)
            self.assertLessEqual(g["achieved_tflops"], g["peak_tflops"] + 1e-2)
            self.assertGreaterEqual(g["hbm_util_pct"], 0.0)
            self.assertLessEqual(g["hbm_util_pct"], 100.0)

        g_fp4_lg = simulate_gemm(self.model, 16384, 16384, 16384, precision="fp4")
        g_fp8_lg = simulate_gemm(self.model, 16384, 16384, 16384, precision="fp8")
        g_bf16_lg = simulate_gemm(self.model, 16384, 16384, 16384, precision="bf16")
        self.assertGreater(g_fp4_lg["achieved_tflops"], g_fp8_lg["achieved_tflops"])
        self.assertGreater(g_fp8_lg["achieved_tflops"], g_bf16_lg["achieved_tflops"])

    def test_llm_suite_and_gpu_comparison(self) -> None:
        llm_runs = run_llm_suite(self.model)
        self.assertEqual(len(llm_runs), 16)  # 4 models x 4 batch sizes
        for r in llm_runs:
            self.assertLessEqual(r["hbm_footprint_pct"], 100.0)
            self.assertGreater(r["prefill_tok_s_per_gpu"], 0.0)
            self.assertGreater(r["decode_tok_s_per_gpu"], 0.0)

        comp = compare_gpus_on_llms(self.model, batch_size=32)
        self.assertEqual(len(comp), 4)
        for c in comp:
            self.assertGreater(c["speedup_decode_vs_h100"], 1.5)
            self.assertGreater(c["speedup_decode_vs_b200"], 1.0)
            self.assertGreater(c["speedup_prefill_vs_h100"], 2.0)
            self.assertGreater(c["speedup_prefill_vs_b200"], 1.0)

    def test_flash_attention_and_transformer_block(self) -> None:
        fa_suite = run_flash_attention_suite(self.model)
        fp8_runs = [
            x for x in fa_suite["flash_attention_3_sweep"]
            if x["precision"] == "fp8" and x["batch_size"] == 4
        ]
        # Latency must increase monotonically with sequence length for fixed batch size
        for a, b in zip(fp8_runs, fp8_runs[1:]):
            self.assertLess(a["latency_ms"], b["latency_ms"])

        for blk in fa_suite["transformer_blocks"]:
            comp_sum = sum(blk["components_ms"].values())
            self.assertAlmostEqual(comp_sum, blk["total_block_latency_ms"], places=2)
            self.assertGreater(blk["full_80_layer_tokens_per_sec"], 0.0)

    def test_d2d_hbm_analysis(self) -> None:
        rows = run_d2d_hbm_analysis(self.model)
        self.assertGreaterEqual(len(rows), 6)
        for r in rows:
            self.assertGreater(r["hbm3e_util_pct"], 0.0)
            self.assertLessEqual(r["hbm3e_util_pct"], 100.0)
            self.assertGreater(r["d2d_util_pct"], 0.0)
            self.assertLessEqual(r["d2d_util_pct"], 100.0)
            self.assertGreater(r["d2d_dynamic_power_w"], 0.0)
            self.assertGreater(r["effective_l2_latency_ns"], 30.0)

    def test_report_generation_and_svg_validity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            generate_all_reports(reports_dir=tmp_dir)
            expected = [
                "benchmark_results.json",
                "summary_report.md",
                "roofline_plot.svg",
                "die_floorplan.svg",
                "llm_perf_comparison.svg",
            ]
            for fname in expected:
                fpath = tmp_dir / fname
                self.assertTrue(fpath.exists(), f"Missing {fname}")
                self.assertGreater(fpath.stat().st_size, 500, f"Empty/tiny {fname}")

            # Verify JSON parses cleanly
            data = json.loads((tmp_dir / "benchmark_results.json").read_text(encoding="utf-8"))
            self.assertEqual(data["architecture"]["config_validation_errors"], [])

            # Verify all SVGs are valid well-formed XML with <svg> root
            for svg_name in ("roofline_plot.svg", "die_floorplan.svg", "llm_perf_comparison.svg"):
                root = ET.fromstring((tmp_dir / svg_name).read_text(encoding="utf-8"))
                self.assertTrue(root.tag.endswith("svg"), f"{svg_name} root is not <svg>")


if __name__ == "__main__":
    unittest.main(verbosity=2)
