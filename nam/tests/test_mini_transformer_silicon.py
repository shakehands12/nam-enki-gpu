#!/usr/bin/env python3
"""Unit tests for Phase 8 Real 32-Lane VTILE, Hardware SOFTMAX.ROW, and Mini-Transformer Silicon A/B."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from isa.assembler import assemble
from nam.mini_transformer_silicon import run_ab_benchmark
from nam.runtime import Runtime

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class TestPhase8SiliconUnitsAndTransformer(unittest.TestCase):
    def test_vtile32_hadamard_dot_product_on_verilator_rtl(self) -> None:
        rt = Runtime(backend="rtl")
        src = """
        TE.QUANT.HAD.HS Q0, S0, 32
        TE.QUANT.HAD.HS Q1, S1, 32
        MMA.MXFP4.ZERO T0, Q0, Q1
        VMUL.F32 T0, T0, #0.03125
        HALT
        """
        words = assemble(src)
        x = [1.5] * 32
        w = [2.0] * 32
        res = rt.run_cunei_rtl(words, vtile_f32={"0": x, "1": w})
        self.assertTrue(res["halted"])
        self.assertGreater(res["pmu"]["tc_active_cycles"], 0)
        self.assertAlmostEqual(res["dmem_f32"][64], 96.0, places=3)
        self.assertEqual(len(res["qtile_hex"]), 8)

    def test_hardware_softmax_row_accuracy_on_verilator_rtl(self) -> None:
        rt = Runtime(backend="rtl")
        words = assemble("SOFTMAX.ROW S0, R0\nHALT")
        logits = [1.0, 2.0, 3.0, 4.0]
        res = rt.run_cunei_rtl(words, dmem_f32={str(i): v for i, v in enumerate(logits)})
        self.assertTrue(res["halted"])
        got = [res["dmem_f32"][32 + i] for i in range(4)]

        rmax = max(logits)
        exps = [math.exp(v - rmax) for v in logits]
        denom = sum(exps)
        ref = [e / denom for e in exps]

        max_err = max(abs(a - b) for a, b in zip(got, ref))
        self.assertLess(max_err, 5e-4)
        self.assertAlmostEqual(sum(got), 1.0, delta=1e-4)

    def test_hardware_softmax_row_large_delta_saturation_on_verilator_rtl(self) -> None:
        rt = Runtime(backend="rtl")
        words = assemble("SOFTMAX.ROW S0, R0\nHALT")

        for logits in (
            [0.0, -256.0, -512.0, -1024.0],
            [0.0, -256.0, -10.0, -20.0],
        ):
            res = rt.run_cunei_rtl(words, dmem_f32={str(i): v for i, v in enumerate(logits)})
            self.assertTrue(res["halted"])
            got = [res["dmem_f32"][32 + i] for i in range(4)]
            self.assertAlmostEqual(got[0], 1.0, delta=1e-4)
            self.assertLess(got[1], 1e-6)
            if logits[2] <= -512.0:
                self.assertLess(got[2], 1e-6)
                self.assertLess(got[3], 1e-6)

    def test_vtile_qtile_slot_non_aliasing_on_verilator_rtl(self) -> None:
        rt = Runtime(backend="rtl")
        words = assemble("TE.QUANT Q8, S8, 32\nHALT")
        sentinel = ["0x11111111", "0x22222222", "0x33333333", "0x44444444"]
        res = rt.run_cunei_rtl(
            words,
            dmem_f32={"40": 1.0},          # S8 = DMEM 32 + 8 = 40
            vtile_f32={"0": [6.0] * 32},   # VTILE[0] = 6.0 (must NOT alias S8!)
            qtile_u32={"0": sentinel},     # QTILE[0] sentinel (must NOT be overwritten by Q8!)
        )
        self.assertTrue(res["halted"])
        # QTILE[0] must remain untouched
        self.assertEqual([w.upper() for w in res["qtile_hex"][0]], [s.upper() for s in sentinel])
        # Q8 (DMEM 104) + QS8 (DMEM 136) must decode to 1.0 (not 6.0 from VTILE[0])
        q8_code = int(res["dmem_hex"][104], 16) & 0xF
        qs8_e8m0 = int(res["dmem_hex"][136], 16) & 0xFF
        e2m1_lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        decoded = e2m1_lut[q8_code & 0x7] * math.ldexp(1.0, qs8_e8m0 - 127)
        self.assertAlmostEqual(decoded, 1.0, places=4)

    def test_end_to_end_mini_transformer_ab_silicon(self) -> None:
        report = run_ab_benchmark(write_reports=True, verbose=False)

        ya_t = report["mode_a_mxfp4"]["vs_true_fp32_golden"]["Y"]
        yb_t = report["mode_b_had_hs"]["vs_true_fp32_golden"]["Y"]
        ya_h = report["mode_a_mxfp4"]["vs_fp32_hw_silu_golden"]["Y"]
        yb_h = report["mode_b_had_hs"]["vs_fp32_hw_silu_golden"]["Y"]

        # ENKI TE.QUANT.HAD.HS must significantly beat plain MXFP4 on outlier-bearing Transformer
        self.assertLess(yb_t["mse"], ya_t["mse"])
        self.assertGreater(yb_t["sqnr_db"], ya_t["sqnr_db"])
        self.assertGreater(yb_t["cosine_sim"], ya_t["cosine_sim"])
        self.assertLess(yb_h["mse"], ya_h["mse"])
        self.assertGreater(yb_h["sqnr_db"], ya_h["sqnr_db"])

        # Real hardware PMU counters > 0
        for key in ("mode_a_mxfp4", "mode_b_had_hs"):
            pmu = report[key]["pmu"]
            self.assertGreater(pmu["cycles"], 1000)
            self.assertGreater(pmu["inst_retired"], 100)
            self.assertGreater(pmu["tc_active_cycles"], 100)
            self.assertGreater(pmu["rtl_dispatches"], 50)

        # VCD waveforms & report files exist and are non-empty
        for info in report["vcd_waveforms"].values():
            p = REPO_ROOT / info["path"]
            self.assertTrue(p.exists() and p.stat().st_size > 0)
        self.assertTrue((REPO_ROOT / "reports" / "mini_transformer_silicon_report.json").exists())
        self.assertTrue((REPO_ROOT / "reports" / "mini_transformer_silicon_report.md").exists())


if __name__ == "__main__":
    unittest.main()
