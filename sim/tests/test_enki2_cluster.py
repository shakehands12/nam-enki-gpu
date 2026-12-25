"""Unit tests for NAM ENKI-2 (Rubin-class), ENKI-Pod72 cluster simulator, and dashboard."""

from __future__ import annotations

from pathlib import Path
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.arch_model import Enki1ArchModel
from sim.enki2_cluster_sim import (
    Enki2Model,
    build_single_gpu_comparison,
    generate_enki2_cluster_reports,
    run_rack_comparison,
)


class TestEnki2AndEnkiPod72(unittest.TestCase):
    """Validate ENKI-2 PPA, ENKI-Pod72 rack invariants, cluster sim, and dashboard."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.enki1 = Enki1ArchModel()
        cls.enki2 = Enki2Model()

    def test_enki2_config_self_consistency(self) -> None:
        self.assertEqual(self.enki2.validate_config(), [])

    def test_enki2_peak_compute_and_bandwidths(self) -> None:
        peaks = self.enki2.all_peak_tflops("boost")
        self.assertAlmostEqual(peaks["fp4_dense"], 18874.368, places=3)
        self.assertAlmostEqual(peaks["fp4_sparse"], 37748.736, places=3)
        self.assertAlmostEqual(peaks["fp8_dense"], 9437.184, places=3)
        self.assertAlmostEqual(peaks["bf16_dense"], 4718.592, places=3)
        self.assertAlmostEqual(peaks["fp32_simt"], 98.304, places=3)
        self.assertAlmostEqual(peaks["fp64_tensor_dense"], 49.152, places=3)

        bws = self.enki2.bandwidths_gb_s()
        self.assertAlmostEqual(bws["hbm4_per_stack_gb_s"], 1638.4, places=3)
        self.assertAlmostEqual(bws["hbm4_total_gb_s"], 13107.2, places=3)
        self.assertAlmostEqual(bws["l2_total_gb_s"], 24576.0, places=3)
        self.assertAlmostEqual(bws["l1_smem_uni_gb_s"], 49152.0, places=3)
        self.assertAlmostEqual(bws["d2d_bidir_gb_s"], 16000.0, places=3)
        self.assertAlmostEqual(bws["cpo_bidir_gb_s"], 3600.0, places=3)

    def test_enki_pod72_rack_aggregates(self) -> None:
        rack = self.enki2.rack_summary()
        self.assertEqual(rack["num_gpus"], 72)
        self.assertAlmostEqual(rack["rack_peak_fp4_dense_pflops"], 1358.954496, places=4)
        self.assertAlmostEqual(rack["rack_peak_fp4_sparse_pflops"], 2717.908992, places=4)
        self.assertAlmostEqual(rack["rack_hbm4_capacity_tb"], 20.736, places=4)
        self.assertAlmostEqual(rack["rack_hbm4_bandwidth_tb_s"], 943.7184, places=4)
        self.assertAlmostEqual(rack["aggregate_fabric_bidir_tb_s"], 259.2, places=4)
        self.assertAlmostEqual(rack["bisection_bw_tb_s"], 129.6, places=4)
        self.assertAlmostEqual(rack["power_breakdown_sum_kw"], 120.0, places=4)
        self.assertAlmostEqual(rack["rack_power_kw"], 120.0, places=4)

    def test_single_gpu_4way_ordering(self) -> None:
        rows = {r["gpu"]: r for r in build_single_gpu_comparison(self.enki1, self.enki2)}
        self.assertEqual(set(rows.keys()), {"H100 SXM5", "B200 SXM", "ENKI-1", "ENKI-2"})
        self.assertGreater(rows["ENKI-2"]["fp4_dense_tflops"], rows["ENKI-1"]["fp4_dense_tflops"])
        self.assertGreater(rows["ENKI-1"]["fp4_dense_tflops"], rows["B200 SXM"]["fp4_dense_tflops"])
        self.assertGreater(rows["ENKI-2"]["hbm_bandwidth_gb_s"], rows["ENKI-1"]["hbm_bandwidth_gb_s"])
        self.assertGreater(rows["ENKI-1"]["hbm_bandwidth_gb_s"], rows["B200 SXM"]["hbm_bandwidth_gb_s"])
        self.assertGreater(rows["B200 SXM"]["hbm_bandwidth_gb_s"], rows["H100 SXM5"]["hbm_bandwidth_gb_s"])

    def test_rack_cluster_simulation(self) -> None:
        comps = run_rack_comparison(self.enki2)
        self.assertEqual(len(comps), 3)
        for c in comps:
            ep = c["enki_pod72"]
            nvl = c["gb200_nvl72"]
            self.assertLessEqual(ep["hbm_footprint_pct"], 100.0)
            self.assertLessEqual(nvl["hbm_footprint_pct"], 100.0)
            self.assertGreater(c["speedup_decode"], 1.3)
            self.assertGreater(c["speedup_prefill"], 1.5)
            self.assertGreater(c["efficiency_gain_tok_per_kw"], 1.3)
            self.assertGreater(ep["comm_overhead_pct"], 0.0)
            self.assertLess(ep["comm_overhead_pct"], 80.0)

    def test_end_to_end_reports_svgs_and_dashboard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            generate_enki2_cluster_reports(reports_dir=tmp_dir)
            for fname in (
                "enki2_cluster_results.json",
                "enki2_vs_b200_vs_h100.svg",
                "enki_pod72_topology.svg",
                "hadamard_error_reduction.svg",
                "nam_enki_hero_banner.svg",
                "fullstack_pipeline.svg",
                "dashboard.html",
            ):
                p = tmp_dir / fname
                self.assertTrue(p.exists(), f"Missing {fname}")
                self.assertGreater(p.stat().st_size, 1000, f"Too small: {fname}")

            data = json.loads((tmp_dir / "enki2_cluster_results.json").read_text(encoding="utf-8"))
            self.assertEqual(data["enki2"]["config_validation_errors"], [])

            for svg_name in (
                "enki2_vs_b200_vs_h100.svg",
                "enki_pod72_topology.svg",
                "hadamard_error_reduction.svg",
                "nam_enki_hero_banner.svg",
                "fullstack_pipeline.svg",
            ):
                root = ET.fromstring((tmp_dir / svg_name).read_text(encoding="utf-8"))
                self.assertTrue(root.tag.endswith("svg"))

            html = (tmp_dir / "dashboard.html").read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE html>", html)
            self.assertIn("ENKI-2", html)
            self.assertIn("ENKI-Pod72", html)
            self.assertIn("CUNEI", html)
            self.assertIn("Silicon Synthesis", html)
            self.assertIn("enki1_soc_top", html)
            self.assertIn("fwht_h32_unit", html)
            self.assertIn("TE.QUANT.HAD", html)
            self.assertIn("Timing Closure", html)
            self.assertNotIn("https://cdn", html.lower())
            self.assertNotIn("http://cdn", html.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
