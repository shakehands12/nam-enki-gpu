# ENKI-1 ASIC Gate-Level Synthesis Report (Yosys)

- **Tool**: `Yosys 0.52 (git sha1 fee39a3284c90249e1d9684cf6944ffbbcbb8f90)`
- **Gate Library**: `NAND, NOR, XOR, MUX, NOT + DFF` (`abc -g NAND,NOR,XOR,MUX`)
- **Generated (UTC)**: `2026-12-26T18:05:17Z`
- **Post-Synthesis Gate-Level Sim (`cunei_decoder_gates.v`)**: `PASS`
- **Post-Synthesis Gate-Level Sim (`fwht_h32_unit_gates.v`)**: `PASS`
- **Yosys SAT Formal Equivalence (`cunei_decoder` RTL === Gates)**: `PROVEN`

## Summary

- **Modules Synthesized**: 12
- **Total Standard Cells (submodules)**: 260,466
- **Total Flip-Flops (DFFs)**: 31,474
- **Total Combinational Gates**: 228,992
- **Max Longest Topological Path (LTP)**: 87 logic levels (`all_ltp_under_100=True`)

## Full-SoC Timing Closure Progression (Phase 5 -> Phase 6 -> Phase 7)

| Module | Phase 5 LTP | Phase 6 LTP | Phase 7 LTP | Total Speedup | Phase 5 Cells | Phase 7 Cells | Phase 7 DFFs |
|--------|------------:|------------:|------------:|--------------:|--------------:|--------------:|-------------:|
| `mx_tensor_core` | 784 | 69 | **69** | **11.36×** | 332,227 | 56,326 | 3,167 |
| `ocp_mx_quantizer` | 308 | 308 | **81** | **3.80×** | 106,367 | 111,089 | 12,392 |
| `hbm_controller` | 275 | 275 | **45** | **6.11×** | 55,193 | 34,932 | 10,578 |
| `fp32_fma_pipe` | 139 | 139 | **63** | **2.21×** | 8,042 | 10,057 | 574 |
| `enki1_soc_top` | 784 | 308 | **87** | **9.01×** | 943,648 | 831,504 | 63,296 |

## Per-Module Breakdown

| Module | Total Cells | DFFs | NAND | NOR | XOR | MUX | NOT | LTP (levels) | Netlist Size |
|--------|------------:|-----:|-----:|----:|----:|----:|----:|-------------:|-------------:|
| `cunei_decoder` | 112 | 0 | 45 | 44 | 0 | 1 | 22 | 11 | 7,135 B |
| `fp32_fma_pipe` | 10,057 | 574 | 1,182 | 3,902 | 1,552 | 655 | 2,192 | 63 | 588,649 B |
| `softmax_row_unit` | 12,137 | 1,115 | 2,633 | 4,587 | 749 | 1,413 | 1,640 | 39 | 774,113 B |
| `fwht_h32_unit` | 15,337 | 1,026 | 3,175 | 4,802 | 4,649 | 0 | 1,685 | 38 | 960,827 B |
| `ocp_mx_quantizer` | 111,089 | 12,392 | 19,142 | 39,327 | 12,445 | 7,389 | 20,393 | 81 | 7,826,190 B |
| `mx_tensor_core` | 56,326 | 3,167 | 8,594 | 18,886 | 7,988 | 5,862 | 11,829 | 69 | 3,711,985 B |
| `warp_scheduler` | 15,295 | 1,268 | 6,474 | 5,119 | 266 | 920 | 1,248 | 65 | 1,013,431 B |
| `hbm_controller` | 34,932 | 10,578 | 17,614 | 5,144 | 585 | 97 | 914 | 45 | 2,993,404 B |
| `d2d_bridge` | 2,539 | 842 | 696 | 138 | 689 | 10 | 164 | 32 | 293,839 B |
| `jtag_dft_pmu` | 1,207 | 178 | 429 | 396 | 5 | 60 | 139 | 32 | 83,214 B |
| `axi4_lite_ctrl` | 1,435 | 334 | 759 | 158 | 24 | 42 | 118 | 11 | 109,144 B |
| `enki1_soc_top` | 831,504 | 63,296 | 224,120 | 212,569 | 23,479 | 240,235 | 67,795 | 87 | 60,463,403 B |
