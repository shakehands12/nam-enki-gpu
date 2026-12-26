<p align="center">
  <img src="reports/nam_enki_hero_banner.svg" alt="NAM / ENKI GPU Architecture, CUNEI v2.0 ISA, and Multiplier-Free Hadamard MXFP4 Silicon" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/shakehands12/nam-enki-gpu/actions/workflows/ci.yml"><img src="https://github.com/shakehands12/nam-enki-gpu/actions/workflows/ci.yml/badge.svg" alt="NAM / ENKI GPU CI"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License"/></a>
  <img src="https://img.shields.io/badge/Checks-146%2F146%20PASS%20%2B%20SAT%20Proof-2ea44f?style=flat-square" alt="146/146 Verified + SAT Formal Proof"/>
  <img src="https://img.shields.io/badge/Yosys-0.52%20Full--SoC%20LTP%2087-8A2BE2?style=flat-square" alt="Yosys 0.52 Full-SoC LTP 87"/>
  <img src="https://img.shields.io/badge/Verilator-5.032%20C%2B%2B%20RTL-00B4D8?style=flat-square" alt="Verilator 5.032"/>
  <img src="https://img.shields.io/badge/Icarus%20Verilog-12.0%20RTL-F59E0B?style=flat-square" alt="Icarus Verilog 12.0"/>
</p>

<p align="center">
  <strong>Hands-On Learning Guides:</strong>
  <a href="docs/learning_guide.md">English Guide</a> ·
  <a href="docs/learning_guide_tr.md">Türkçe Rehber</a> ·
  <a href="docs/learning_guide_zh.md">简体中文指南</a>
</p>

---

## Why This Project Exists & What Makes It Different

Most open-source GPU repositories stop at FP32 graphics shaders or cycle-approximate Python simulators. Very few touch the actual challenges defining modern datacenter AI silicon in 2025–2026: **OCP Microscaling FP4 (`MXFP4`) Tensor Cores**, **heavy-tailed LLM activation outliers**, **full-SoC combinational timing closure**, **formal equivalence proofs**, and **end-to-end compiler-to-RTL silicon execution**.

**NAM / ENKI** was built to bridge that gap—from YAML architectural specs and a 16-opcode 64-bit GPU ISA (`CUNEI v2.0`) all the way down to **synthesizable SystemVerilog**, **real Yosys 0.52 ASIC gate-level synthesis + SAT formal proof**, and **native Verilator 5.032 C++ RTL simulation**:

1. **Literature-Driven Hardware Research (Not Guesswork):** We surveyed 2024–2026 low-precision quantization and GPU architecture literature (`research/`) and ran controlled experiments (`experiments/hadamard_a46_exp.py`). Notably, we discovered that adaptive *Four Over Six (4/6)* scaling—effective on NVIDIA NVFP4's `E4M3` fractional scales—wins **0/200 blocks** on standard OCP `E8M0` power-of-two scales because `E8M0` cannot represent a `4/6` ratio.
2. **Original Multiplier-Free Silicon Innovation (`TE.QUANT.HAD`):** Instead, we fused a **5-stage multiplier-free 32-point Walsh–Hadamard butterfly (`fwht_h32_unit.sv`)** and an **`E8M0` Half-Scale Clip selector** directly into our hardware Transformer Engine v2 quantizer (`ocp_mx_quantizer.sv`) using **0 new opcodes** (`TE.QUANT` `0x05`, `flags[4]` / `flags[5]`). The result: **7.64× lower outlier MSE** (`2.8274 → 0.3700`, **+8.89 dB SQNR**), **4.14× clip-boundary MSE reduction**, at just **15,337 gates** (**1.84%** of `enki1_soc_top`, `LTP = 38`, **0 multipliers**, **6/6 post-synthesis GL-Sim PASS**).
3. **Full-SoC Timing Closure + Formal Proof Under Yosys 0.52:** Starting from an initial combinational critical path of `LTP = 784`, we pipelined `mx_tensor_core` (8-stage Block-FP), `ocp_mx_quantizer`, `hbm_controller`, `fp32_fma_pipe`, and our Phase 8 hardware `softmax_row_unit` (`LTP = 39`)—bringing **every single one of our 12 synthesized modules AND the full `enki1_soc_top` strictly under `LTP < 100`** (`784 → 308 → 87`, **9.01× faster**). We then mathematically proved `cunei_decoder` RTL === synthesized gates across all $2^{65}$ inputs using **Yosys SAT Formal Equivalence (`81/81 $equiv` cells proven)**.

---

## Software-to-Silicon Pipeline (`namc v2.0` → `CUNEI v2.0` → Verilator RTL & Yosys ASIC)

<p align="center">
  <img src="reports/fullstack_pipeline.svg" alt="NAM / ENKI Software-to-Silicon Full-Stack Pipeline" width="100%"/>
</p>

**`CUNEI v2.0`** expands the fixed 64-bit ISA to **16 opcodes**—adding hardware counted loops (`LOOP.DEC` / `LOOP.DEC.INIT`), conditional/unconditional branches (`BNEZ` / `JMP`), FP32 subtract (`VSUB.F32`), and hardware piecewise-linear SwiGLU activation (`ACT.SILU`: `x * clamp(0.5 + 0.25*x, 0, 1)`), plus two-pass symbolic label resolution, a `--check` static linter, and a residual SwiGLU FFN kernel (`isa/kernels/swiglu_ffn.cunei`).

**`namc v2.0`** lowers Python `@nam.kernel` functions (including `for _ in range(N):` counted loops, `nam.silu(x)`, `-`, and an IR constant-folding/DCE optimizer) into `.cunei` + `.cunei.hex` and runs them on **both** `EnkiVM` (`backend="vm"`) and the compiled **Verilator 5.032 C++ RTL binary** (`verilator/build/enki1_rtl_sim`, `backend="rtl"`), dumping `.vcd` waveforms and reading hardware PMU counters over AXI4-Lite + JTAG (`IDCODE = 0xE4C10001`):

| Kernel (`python3 nam/demo_end_to_end.py`) | Hardware Pipeline Path | EnkiVM Result | Verilator ENKI-1 RTL Result | Hardware PMU Counters |
| :--- | :--- | :---: | :---: | :--- |
| **`saxpy_silicon`** | `TMA.LOAD → VMUL.F32 → VADD.F32 → TMA.STORE` | `12.0000` | `12.0000` (`abs_err=0.00`) | `cycles=41`, `inst=7`, `hbm=3` |
| **`fma_silicon`** | `fp32_fma_pipe` (6-stage IEEE-754 FMA) | `8.2500` | `8.2500` (`abs_err=0.00`) | `cycles=47`, `inst=8`, `hbm=4` |
| **`quant_hadamard_silicon`** | `TE.QUANT.HAD.HS` (`fwht_h32_unit` + `ocp_mx_quantizer`) | `Q0=0x6, QS0=0x87` | Bit-exact match | `cycles=36`, `inst=5`, `hbm=2` |
| **`matmul_fp4_had_silicon`** | `TMA.LOAD → TE.QUANT.HAD → MMA.MXFP4 → TMA.STORE` | `96.0000` | `96.0000` normalized (exact!) | `cycles=76`, `inst=8`, **`tc_active=9`**, `hbm=3` |
| **`loop_accum_silicon`** *(v2.0)* | Python `for _ in range(4):` → `LOOP.DEC` + `VADD.F32` | `7.0000` | **`7.0000` (`abs_err=0.00`)** | **`cycles=78`, `inst=15`, `hbm=3`**, `.vcd` |
| **`swiglu_silicon`** *(v2.0)* | `VSUB.F32 → ACT.SILU → VMUL.F32 → TMA.STORE` | `3.0000` | **`3.0000` (`abs_err=0.00`)** | **`cycles=63`, `inst=9`, `hbm=4`**, `.vcd` |

### Phase 8: End-to-End Mini-Transformer on ENKI-1 Silicon (`nam/mini_transformer_silicon.py`)

In Phase 8, we wired **32-lane synchronous `VTILE`/`QTILE` tile banks** (`0x050..0x05C`) and a **real IEEE-754 hardware `SOFTMAX.ROW` (`0x08`) engine** (`rtl/arith/softmax_row_unit.sv`, `max_err = 1.9e-5`, `12,137` gates, `LTP = 39`) directly into `enki1_soc_top.sv`, enabling a full **1-layer Mini-Transformer (`d_model=32, seq_len=4, d_ff=32`)**—Self-Attention ($Q,K,V \to QK^T \to \text{HW SOFTMAX.ROW} \to AV$) + Residual + SwiGLU FFN (`ACT.SILU`)—to execute **100% on `verilator/build/enki1_rtl_sim`** (`156` RTL dispatches/mode, real `.vcd` traces + hardware PMU). Full report: [`reports/mini_transformer_silicon_report.md`](reports/mini_transformer_silicon_report.md).

| Execution Mode on Real Verilator ENKI-1 RTL | Output `Y` MSE (vs True FP32) | Output `Y` SQNR | Output `Y` CosSim | Attention MSE / CosSim | RTL Cycles (`156` dispatches) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mode A: Plain `MXFP4` (`TE.QUANT`)** | `0.648330` | `13.78 dB` | `0.979773` | `0.076898` / `0.789610` | `72,672` cyc |
| **Mode B: ENKI `TE.QUANT.HAD.HS`** | **`0.269777` (2.40×↓)** | **`17.58 dB` (+3.81 dB)** | **`0.991248`** | **`0.002144` (35.87×↓)** / **`0.994611`** | `79,776` cyc |

*Note on Golden Reference:* Comparing against an **FP32 + Hardware Hard-SiLU golden** (which isolates quantization error from ENKI's piecewise-linear `ACT.SILU` hardware unit) confirms a clean **2.29× MSE reduction (+3.59 dB SQNR)** from `TE.QUANT.HAD.HS`. Run it yourself: `python3 nam/mini_transformer_silicon.py` (or `make transformer`).

---

## Hardware Innovation, Full-SoC Timing Closure & Formal Equivalence

<p align="center">
  <img src="reports/hadamard_error_reduction.svg" alt="TE.QUANT.HAD Error Reduction and Yosys 0.52 Full-SoC Timing Closure" width="100%"/>
</p>

| Module (`synth/out/synthesis_report.md`) | Phase 5 LTP | Phase 6 LTP | **Phase 8 LTP (All 12 `< 100`)** | Total Speedup | Phase 8 Cells | DFFs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`enki1_soc_top`** (Full Integrated SoC) | 784 | 308 | **87** | **9.01×** | **831,504** | 63,296 |
| **`mx_tensor_core`** (8-stage Block-FP TC) | 784 | 69 | **69** | **11.36×** | **56,326** | 3,167 |
| **`ocp_mx_quantizer`** (TE v2 + Hadamard) | 308 | 308 | **81** | **3.80×** | **111,089** | 12,392 |
| **`hbm_controller`** (16-bank + SECDED ECC) | 275 | 275 | **45** | **6.11×** | **34,932** | 10,578 |
| **`fp32_fma_pipe`** (6-stage IEEE-754 FMA) | 139 | 139 | **63** | **2.21×** | **10,057** | 574 |
| **`softmax_row_unit`** (IEEE-754 HW Softmax) | — | — | **39** | — | **12,137** | 1,115 |
| **`fwht_h32_unit`** (Hadamard H32, 0 muls) | 38 | 38 | **38** | — | **15,337** (1.84% SoC) | 1,026 |
| **Post-Synthesis GL-Sim** (`cunei_decoder` 18/18 + `fwht_h32` 6/6) | 14/14 | 14/14 | **24/24 PASS** | — | — | — |
| **Yosys SAT Formal Equivalence** (`cunei_decoder` RTL === Gates) | — | — | **81/81 `$equiv` SAT-PROVEN** | — | 0 unproven | — |

<details>
<summary><strong>Engineering Evolution (Phases 1 → 8): Problems Found, Changes Made & Measured Impact</strong></summary>
<br/>

| Phase | Starting Problem / Bottleneck | Key Engineering Changes | Verified Outcome & Metric Delta |
| :--- | :--- | :--- | :--- |
| **Phase 1 — Blackwell-Class Baseline** | No unified hardware spec, RTL, or analytical model; needed a mathematically consistent dual-die GPU foundation. | Authored YAML single source of truth, microarchitecture/memory/floorplan docs, initial 5th-Gen MXFP4 Tensor Core + SM + L2 + D2D RTL, and analytical roofline/LLM simulator. | `20/20` RTL checks + `13/13` sim tests PASS; `10.07/20.13` PFLOPS FP4, `8,192` GB/s HBM3e, `10` TB/s D2D invariants locked. |
| **Phase 2 — Next-Gen Scale & Custom ISA** | Single-GPU model only; no rack-scale fabric, no custom assembly/VM, and no ECC HBM controller or hardware quantizer. | Added Rubin-class `ENKI-2` (3nm, HBM4, CPO) + 72-GPU `ENKI-Pod72` rack simulator, 12-opcode 64-bit ISA + VM (`matmul_fp4`, `flash_attention_mini`), 16-bank SECDED ECC HBM controller, hardware OCP MXFP4 quantizer, and interactive HTML dashboard. | `68/68` checks PASS (`37` RTL + `12` ISA + `19` Sim); `ENKI-Pod72` models `1.67×–1.72×` decode speedup vs GB200 NVL72. |
| **Phase 3 — Brand Identity & Native HDL** | Prototype naming needed cohesive identity; native `iverilog 12.0` uncovered combinational sensitivity hangs and testbench clock races. | Rebranded entire stack to **NAM / ENKI-1 / ENKI-2 / ENKI-Pod72 / CUNEI (`.cunei`)**; replaced unpacked-array `always_comb` reduction trees with packed `generate` assigns and fixed negedge testbench driving. | **0** stale brand strings across repo; **7/7** suites (`37/37` checks) PASS under real native `iverilog 12.0 + vvp`. |
| **Phase 4 — Tape-Out Front-End & Real Silicon Exec** | Behavioral-only RTL with no ASIC gate synthesis, no JTAG/DFT/AXI4 host control, and `.cunei` kernels only ran on Python VM. | Added 3-stage IEEE-754 `fp32_fma_pipe`, IEEE 1149.1 `jtag_dft_pmu` (`IDCODE=0xE4C10001`), `axi4_lite_ctrl`, executable `enki1_soc_top`, Yosys 0.52 gate-level synthesis + GL-Sim, Verilator 5.032 C++ harness, and `namc` `@nam.kernel` compiler. | **104/104** checks PASS; real Yosys netlists (`844,289` SoC cells, `14/14` GL-Sim); Python `@nam.kernel` executed on real Verilator RTL (`abs_err=0.00` + `.vcd`). |
| **Phase 5 — Signature Innovation (`TE.QUANT.HAD`)** | Repo was still a Blackwell clone; 2024–2026 literature survey + `hadamard_a46_exp.py` showed *Four Over Six* won `0/200` on OCP `E8M0` scales due to power-of-two rounding. | Designed multiplier-free 5-stage `H32` Walsh–Hadamard butterfly (`fwht_h32_unit.sv`) + `E8M0` Half-Scale Clip selector in `ocp_mx_quantizer.sv` wired via `TE.QUANT` `flags[5:4]` (0 new opcodes). | Outlier MSE cut **7.64×** (`2.8274 → 0.3700`, **+8.89 dB SQNR**); clip-boundary MSE cut **4.14×**; hardware cost just **15,337 gates** (`LTP=38`, 0 multipliers); **109/109** checks PASS. |
| **Phase 6 — Tensor Core Timing Closure & GitHub Prep** | `mx_tensor_core` combinational FP32 chain hit `LTP = 784` (unrealistic for GHz clocks); Verilator demo lacked FP4 MatMul; root lacked CI/README/visual QA. | Re-architected `mx_tensor_core` into 8-stage pipelined Block-FP (Kulisch-style); verified `matmul_fp4_had_silicon` on Verilator vs `EnkiVM`; added `README.md`, `Makefile`, `LICENSE`, `.gitignore`, GitHub Actions CI, trilingual guides, and Chrome-verified flat GitHub/IEEE SVGs. | `mx_tensor_core` LTP **`784 → 69` (11.36× faster)** & cells **`332,227 → 56,326` (5.90× smaller)**; `enki1_soc_top` LTP `784 → 308`; **110/110** checks PASS, **0** overlapping SVG text, **0** local path leaks. |
| **Phase 7 — Full-SoC Timing Closure, CUNEI v2.0 & SAT Proof** | Remaining 3 blocks (`ocp_mx_quantizer` `308`, `hbm_controller` `275`, `fp32_fma_pipe` `139`) kept SoC at `LTP 308`; `CUNEI` lacked hardware loops/branches/SwiGLU; no formal equivalence proof. | Pipelined `ocp_mx_quantizer`, `hbm_controller`, and `fp32_fma_pipe` (6-stage); expanded `CUNEI v2.0` to **16 opcodes** (`LOOP.DEC`, `BNEZ`/`JMP`, `VSUB.F32`, `ACT.SILU`, labels, `--check` linter, `swiglu_ffn.cunei`) + `namc v2.0` loop lowering & IR optimizer; added Yosys SAT Formal Equivalence + `fwht_h32_unit` GL-Sim. | **Full-SoC LTP `784 → 308 → 86` (9.12×, all 11 modules `< 100`)**; `81/81 $equiv` **SAT-PROVEN**; `24/24` GL-Sim; `6/6` Verilator kernels (`loop_accum`, `swiglu`); **133/133 checks PASS**. |
| **Phase 8 — End-to-End Mini-Transformer on Silicon** | Verilator silicon demos only ran single scalar/32-lane micro-kernels; `SOFTMAX.ROW` had no dedicated IEEE-754 RTL unit and SoC lacked 32-lane synchronous tile banks. | Added pipelined IEEE-754 `rtl/arith/softmax_row_unit.sv` (`LTP=39`, `12,137` cells, Q8.12 saturation) + 32-lane `VTILE`/`QTILE` tile banks (`0x050..0x05C`, non-aliasing `slot[4:3]==2'b00`) in `enki1_soc_top.sv`; ran full 1-layer Mini-Transformer A/B (`nam/mini_transformer_silicon.py`) 100% on Verilator RTL. | Output `Y` MSE cut **2.40×** (`+3.81 dB` vs True FP32; **2.29×** vs Hard-SiLU golden), Attention MSE cut **35.87×** (`Cos 0.7896 → 0.9946`); **all 12 Yosys modules `< 100` LTP** (`enki1_soc_top` `LTP=87`, `831,504` cells); **146/146 checks + SAT Proof PASS**. |

</details>

---

## Architecture Overview: ENKI-1, ENKI-2 & ENKI-Pod72

| Subsystem | **ENKI-1** (`ENKI-100`, Blackwell-Class) | **ENKI-2** (`ENKI-200`, Rubin-Class) | **ENKI-Pod72** (72-GPU Optical Rack) |
| :--- | :---: | :---: | :---: |
| **Process & Package** | 4nm-class, CoWoS-L (2× 800 mm², 208B Tr) | 3nm-class GAA, CoWoS-L+ (2× 820 mm², 288B Tr) | 18 compute trays × 4 ENKI-2 + 9 optical switches |
| **Compute Hierarchy** | 160 active SMs (176 phys) @ 1.92 GHz | 192 active SMs (208 phys) @ 2.00 GHz | 13,824 active SMs, 55,296 6th-Gen TCs |
| **FP4 Tensor (Dense / 2:4 Sparse)** | **10.07 / 20.13 PFLOPS** | **18.87 / 37.75 PFLOPS** | **1.359 / 2.718 EFLOPS** |
| **FP8 Tensor (Dense / 2:4 Sparse)** | **5.03 / 10.07 PFLOPS** | **9.44 / 18.87 PFLOPS** | **679.48 / 1,358.95 PFLOPS** |
| **HBM Memory & Bandwidth** | 192 GB HBM3e @ **8,192 GB/s** | 288 GB HBM4 @ **13,107.2 GB/s** | **20.736 TB HBM4 @ 943.72 TB/s** |
| **Coherent L2 / D2D Bridge** | 128 MB L2 / **10 TB/s** (`EnkiBridge-10T`) | 192 MB L2 / **16 TB/s** (`EnkiBridge-16T`) | Unified NUMA-free dual-die per GPU |
| **Scale-Up Fabric** | 18× `EnkiLink-5` (**1.8 TB/s** bidir) | 18× `EnkiOptic-6` CPO (**3.6 TB/s** bidir) | **259.2 TB/s** aggregate (**129.6 TB/s** bisection) |
| **Power & Cooling** | 1,000 W TDP | 1,400 W Direct-to-Chip Liquid | **120.0 kW** 100% Liquid-Cooled |

<p align="center">
  <img src="reports/die_floorplan.svg" alt="ENKI-1 Dual-Die CoWoS-L Floorplan" width="49%"/>
  <img src="reports/roofline_plot.svg" alt="ENKI-1 Roofline Model" width="49%"/>
</p>

<details>
<summary><strong>Explore Next-Gen ENKI-2 (Rubin-Class) & 72-GPU ENKI-Pod72 Rack Visuals</strong></summary>
<br/>
<p align="center">
  <img src="reports/enki2_vs_b200_vs_h100.svg" alt="ENKI-2 vs ENKI-1 vs B200 vs H100 Performance Comparison" width="49%"/>
  <img src="reports/enki_pod72_topology.svg" alt="ENKI-Pod72 72-GPU Optical Rack Topology" width="49%"/>
</p>
</details>

---

## Quickstart (5 Lines)

```bash
make test                       # Run all RTL (Icarus Verilog), ISA, NAM, and Simulator tests (146/146 + SAT Proof)
make demo                       # Compile 6 @nam.kernel demos -> .cunei -> run on EnkiVM & Verilator RTL
make transformer                # Run 1-layer Mini-Transformer A/B (Plain MXFP4 vs TE.QUANT.HAD.HS) on Verilator RTL
make synth                      # Run Yosys 0.52 Full-SoC synthesis (12 modules, LTP 87) + 24/24 GL-Sim + SAT Proof
xdg-open reports/dashboard.html # Open interactive 5-tab English architecture & roofline explorer
```

Other targets: `make rtl`, `make verilator`, `make reports`, `make clean`. *(If `make` is not installed, run the underlying commands listed in [`Makefile`](Makefile).)*

---

## AI-Assisted Engineering & Transparency

This project was developed using **AI-assisted engineering workflows under human architectural direction**:
- **Human Direction & Decisions:** Brand/architecture vision (`NAM`, `ENKI-1`, `ENKI-2`, `ENKI-Pod72`, `CUNEI`), research scoping, selection of the `TE.QUANT.HAD` multiplier-free Hadamard innovation, full-SoC timing-closure targets (`LTP < 100`), repository standards, and engineering honesty guardrails.
- **AI-Assisted Implementation:** SystemVerilog RTL authoring, C++ Verilator harness, Python compiler/simulator tooling, Yosys synthesis & formal equivalence scripts, SVG generators, and trilingual documentation.
- **Deterministic Verification:** Zero claims rest on unverified prose—every single number in this README is produced and checked by deterministic local EDA and test tools (`iverilog 12.0`, `verilator 5.032`, `yosys 0.52` + SAT equivalence, and `unittest`, totaling **146/146 reproducible checks + 81/81 SAT-proven `$equiv` cells**) that anyone can re-run locally or via GitHub Actions.

---

## Scope & Limitations (Why TSMC Wouldn't Tape This Out Yet)

We value engineering honesty over hype. Here is what this repository **genuinely builds and verifies** versus what remains outside its scope:

- **What is real:** Synthesizable SystemVerilog RTL (`rtl/`) passing 12/12 Icarus Verilog 12.0 testbench suites (`71/71` checks), real Yosys 0.52 gate-level netlists with Full-SoC Timing Closure (`enki1_soc_top` `LTP = 87`, all 12 modules `< 100`, including `softmax_row_unit` `LTP = 39`), `24/24` post-synthesis gate-level simulation (`cunei_decoder` 18/18 + `fwht_h32_unit` 6/6), Yosys SAT Formal Equivalence (`81/81 $equiv` proven), native Verilator 5.032 C++ RTL execution with `.vcd` waveforms (`6/6` silicon kernels + full 1-layer Mini-Transformer A/B), a working Python-to-CUNEI v2.0 compiler (`namc`), reproducible `TE.QUANT.HAD` quantization experiments (`experiments/hadamard_a46_exp.py`), and YAML-driven performance/cluster simulators (`19/19` tests).
- **What is simplified / not tapeout-ready:**
  1. **Single-SM / Mini-SoC RTL Scale:** `enki1_soc_top.sv` integrates one complete SM execution slice (16-opcode `cunei_decoder`, 6-stage `fp32_fma_pipe`, 32-lane 8-stage Block-FP MXFP4 Tensor Core, `fwht_h32_unit`, `ocp_mx_quantizer`, `softmax_row_unit`, 16-bank HBM controller, AXI4-Lite, JTAG/PMU) rather than all 160 physical SMs, 128 MB L2 SRAM macros, or 8 full HBM3e PHYs.
  2. **No Physical Backend (PnR / STA / Signoff):** Yosys `ltp -noff` measures generic standard-cell topological depth (`NAND/NOR/XOR/MUX`), not post-route Static Timing Analysis (STA) against a commercial 4nm/3nm PDK, wire RC parasitics, clock tree synthesis (CTS), IR drop, or DRC/LVS signoff.
  3. **No Analog / Mixed-Signal PHYs:** HBM3e/HBM4 PHYs, 200G PAM4 SerDes (`EnkiLink-5`), Co-Packaged Optics (`EnkiOptic-6`), PLLs, and CoWoS-L LSI bridges are modeled architecturally and at the protocol/flit level (`d2d_bridge.sv`), not as transistor-level analog circuits.
  4. **Simplified Memory & Compiler Frontend:** `namc` lowers structured Python tensor/vector/loop kernels to `CUNEI v2.0`, not arbitrary CUDA C++/LLVM IR with dynamic thread divergence, virtual memory page tables, or an OS kernel driver.

---

## Repository Structure

| Directory | Contents |
| :--- | :--- |
| [`specs/`](specs/) | Single source of truth YAML configs: [`enki1_config.yaml`](specs/enki1_config.yaml), [`enki2_config.yaml`](specs/enki2_config.yaml) |
| [`docs/`](docs/) | English engineering docs ([architecture](docs/architecture.md), [memory/interconnect](docs/memory_interconnect.md), [floorplan/power](docs/floorplan_power.md), [ENKI-2](docs/enki2_rubin.md), [ENKI-Pod72](docs/enki_pod72_rack.md)) & Trilingual Learning Guides ([EN](docs/learning_guide.md) / [TR](docs/learning_guide_tr.md) / [ZH](docs/learning_guide_zh.md)) |
| [`rtl/`](rtl/) & [`tb/`](tb/) | Synthesizable SystemVerilog RTL (`enki_pkg`, `mx_tensor_core`, `fwht_h32_unit`, `ocp_mx_quantizer`, `softmax_row_unit`, `cunei_decoder`, `fp32_fma_pipe`, `hbm_controller`, `d2d_bridge`, `enki1_soc_top`) & 12 Icarus Verilog 12.0 testbenches |
| [`synth/`](synth/) | Yosys 0.52 ASIC synthesis script, SAT formal equivalence (`run_formal_equiv.sh`), `cunei_decoder` & `fwht_h32_unit` GL-Sim, and [`synthesis_report.md`](synth/out/synthesis_report.md) |
| [`verilator/`](verilator/) | C++ Verilator 5.032 RTL simulator harness (`enki1_sim_main.cpp`, `build_verilator.sh`) |
| [`isa/`](isa/) | 64-bit [`CUNEI v2.0` ISA spec](isa/cunei_isa.md) (16 opcodes), 2-pass assembler + `--check` linter, cycle-accurate `EnkiVM`, `.cunei` kernels (`matmul_fp4`, `flash_attention_mini`, `swiglu_ffn`) & tests |
| [`nam/`](nam/) | Python-to-CUNEI v2.0 `@nam.kernel` compiler (`compiler.py` with loop lowering + IR optimizer), `vm`/`rtl` runtime (`runtime.py`), 6-kernel Verilator demo, Phase 8 [`mini_transformer_silicon.py`](nam/mini_transformer_silicon.py) & tests |
| [`experiments/`](experiments/) | Reproducible Hadamard MXFP4 quantization benchmark (`hadamard_a46_exp.py`) |
| [`research/`](research/) | 2024–2026 GPU architecture literature & open-source GitHub landscape surveys |
| [`sim/`](sim/) & [`reports/`](reports/) | Analytical/roofline/72-GPU cluster simulators, 8 flat GitHub/IEEE SVG diagrams, JSON/MD reports & [`dashboard.html`](reports/dashboard.html) |

## License

MIT License — see [`LICENSE`](LICENSE).
