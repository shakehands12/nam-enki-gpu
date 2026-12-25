# NAM / ENKI-1 Performance, Power, Area & Workload Simulation Report

All architectural parameters are dynamically loaded from `specs/enki1_config.yaml` and verified against first-principles hardware formulas (0 validation errors).

## 1. Executive Architecture & PPA Summary

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **GPU / Codename** | ENKI-1 (`ENKI-100`) | Blackwell-class (B200-tier) |
| **Process & Packaging** | 4nm-class (4NP Custom EUV FinFET) | CoWoS-L (Dual-Reticle Chiplet with 5x LSI Bridges) |
| **Silicon Area / Transistors** | 1,600 mm² (2× 800 mm²) | 208B Tr (130 MTr/mm²) |
| **Compute Hierarchy** | 16 GPCs · 80 TPCs · 160 Active SMs | 640 5th-Gen Tensor Cores (1.65 / 1.92 GHz) |
| **HBM3e Memory** | 192 GB (8× 24 GB) @ 8,192 GB/s | 8,192-bit bus @ 8.0 Gbps |
| **Unified L2 / L1+SMEM** | 128 MB L2 (15,728.64 GB/s) / 40 MB L1 (39,321.6 GB/s) | Directory MESI across dual dies |
| **D2D Interconnect** | EnkiBridge-10T: 10,000 GB/s Bidir | 5× LSI bridges, 14.5 ns, 0.35 pJ/bit |
| **Scale-Out / Host I/O** | 18× EnkiLink-5 (1,800 GB/s) · PCIe Gen6 x16 (256 GB/s) | + 800 GB/s Decompression Engine |
| **Power & Thermal** | 1,000 W TDP (700–1200 W) | 62.5 W/cm² · Tj Max 85°C |

## 2. Compute Throughput & Roofline Ridge Points

| Precision Mode | Boost Peak (TFLOPS) | Sustained @ 1000W (TFLOPS) | Peak TFLOPS/W | HBM3e Ridge (FLOPs/B) | L2 Ridge (FLOPs/B) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FP4 2:4 Sparse (MXFP4) | 20,132.66 | 14,643.49 | 20.133 | 2,457.6 | 1,280.0 |
| FP4 Dense (MXFP4) | 10,066.33 | 7,321.74 | 10.066 | 1,228.8 | 640.0 |
| FP6 Dense (MXFP6) | 5,033.16 | 3,660.87 | 5.033 | 614.4 | 320.0 |
| FP8 Dense (MXFP8) | 5,033.16 | 3,660.87 | 5.033 | 614.4 | 320.0 |
| FP8 2:4 Sparse (MXFP8) | 10,066.33 | 7,321.74 | 10.066 | 1,228.8 | 640.0 |
| BF16 Dense | 2,516.58 | 1,830.44 | 2.517 | 307.2 | 160.0 |
| FP16 Dense | 2,516.58 | 1,830.44 | 2.517 | 307.2 | 160.0 |
| TF32 Dense | 1,258.29 | 915.22 | 1.258 | 153.6 | 80.0 |
| FP32 SIMT | 78.64 | 57.20 | 0.079 | 9.6 | 5.0 |
| FP64 Tensor / SIMT | 39.32 | 28.60 | 0.039 | 4.8 | 2.5 |

![Roofline Model](roofline_plot.svg)

## 3. Dual-Die CoWoS-L Floorplan, Area & Power Breakdown

![Dual-Die CoWoS-L Floorplan](die_floorplan.svg)

| Subsystem | Area / Die (mm²) | Total Area (mm²) | Area Share | Power (W) | Power Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Compute (SMs & GPCs) | 432.0 | 864.0 | 54.0% | 580.0 | 58.0% |
| Unified L2 Cache & Coherent NoC | 128.0 | 256.0 | 16.0% | 95.0 | 9.5% |
| HBM3e PHY, MC & Stacks | 84.0 | 168.0 | 10.5% | 145.0 | 14.5% |
| D2D EnkiBridge-10T | 52.0 | 104.0 | 6.5% | 25.0 | 2.5% |
| EnkiLink-5 & PCIe Gen6 I/O | 48.0 | 96.0 | 6.0% | 75.0 | 7.5% |
| Decompression, RAS & Security | 24.0 | 48.0 | 3.0% | 20.0 | 2.0% |
| Power Grid, Clock & Leakage | 32.0 | 64.0 | 4.0% | 60.0 | 6.0% |

## 4. Dense GEMM Sweep (Representative Shapes)

| Workload | Precision | AI (F/B) | Achieved (TFLOPS) | % of Peak | Latency (ms) | HBM3e Util | Bound |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| GEMM 2048x2048x2048 (FP4_DENSE) | fp4_dense | 1,337.5 | 5,509.9 | 54.7% | 0.003 | 50.3% | Compute |
| GEMM 8192x8192x8192 (FP4_DENSE) | fp4_dense | 5,349.9 | 8,377.9 | 83.2% | 0.131 | 19.1% | Compute |
| GEMM 16384x16384x16384 (FP4_DENSE) | fp4_dense | 10,076.3 | 8,842.4 | 87.8% | 0.995 | 10.7% | Compute |
| GEMM 2048x2048x2048 (FP8_DENSE) | fp8_dense | 1,008.2 | 2,777.3 | 55.2% | 0.006 | 33.6% | Compute |
| GEMM 8192x8192x8192 (FP8_DENSE) | fp8_dense | 3,982.6 | 4,201.5 | 83.5% | 0.262 | 12.9% | Compute |
| GEMM 16384x16384x16384 (FP8_DENSE) | fp8_dense | 7,002.5 | 4,427.6 | 88.0% | 1.987 | 7.7% | Compute |
| GEMM 2048x2048x2048 (BF16_DENSE) | bf16_dense | 682.7 | 1,804.8 | 71.7% | 0.009 | 32.3% | Compute |
| GEMM 8192x8192x8192 (BF16_DENSE) | bf16_dense | 2,585.2 | 2,140.3 | 85.0% | 0.514 | 10.1% | Compute |
| GEMM 16384x16384x16384 (BF16_DENSE) | bf16_dense | 4,628.2 | 2,166.7 | 86.1% | 4.060 | 5.7% | Compute |
| Llama3-70B FFN Gate/Up (B=4096) | fp4_dense | 5,026.6 | 8,464.2 | 84.1% | 0.227 | 20.6% | Compute |
| Llama3-70B FFN Gate/Up (B=4096) | fp8_dense | 3,550.6 | 4,244.2 | 84.3% | 0.453 | 14.6% | Compute |
| Llama3-405B FFN Down (B=4096) | fp4_dense | 8,630.7 | 8,554.2 | 85.0% | 0.836 | 12.1% | Compute |
| Llama3-70B FFN 2:4 Sparse | fp4_sparse | 5,986.6 | 11,366.3 | 56.5% | 0.339 | 23.2% | L2 |

## 5. LLM Prefill & Decode Comparison (ENKI-1 vs H100 & B200)

![LLM Performance Comparison](llm_perf_comparison.svg)

| Model (Batch=32, Ctx=2048) | GPUs (ENKI-1) | H100 Decode (tok/s/GPU) | B200 Decode (tok/s/GPU) | ENKI-1 Decode (tok/s/GPU) | vs H100 | vs B200 | ENKI-1 Prefill (tok/s/GPU) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3 70B (FP8) | 1× | 951.4 | 2,414.4 | **2,532.3** | **2.66×** | **1.05×** | 26,098.4 |
| Llama-3 70B (MXFP4) | 1× | 975.9 | 4,135.4 | **4,335.0** | **4.44×** | **1.05×** | 52,196.8 |
| Llama-3 405B (MXFP4) | 2× | 183.7 | 823.0 | **861.0** | **4.69×** | **1.05×** | 8,736.8 |
| Frontier 1.8T MoE (MXFP4) | 8× | 43.1 | 195.9 | **205.0** | **4.76×** | **1.05×** | 8,490.3 |

## 6. FlashAttention-3 & Transformer Block Analysis

| Precision | Batch × SeqLen | AI (F/B) | Achieved (TFLOPS) | % Peak | Latency (ms) | Throughput (tok/s) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| FP8 | 4 × 2,048 | 1,820.4 | 3,061.7 | 60.8% | 0.090 | 91,244,757 |
| FP8 | 4 × 8,192 | 7,281.8 | 3,072.1 | 61.0% | 1.432 | 22,888,714 |
| FP8 | 4 × 32,768 | 29,127.1 | 3,077.3 | 61.1% | 22.867 | 5,731,997 |
| FP8 | 1 × 131,072 | 116,508.4 | 3,077.3 | 61.1% | 91.467 | 1,432,999 |
| BF16 | 4 × 2,048 | 910.2 | 1,714.9 | 68.1% | 0.160 | 51,108,736 |
| BF16 | 4 × 8,192 | 3,640.9 | 1,721.5 | 68.4% | 2.555 | 12,825,850 |
| BF16 | 4 × 32,768 | 14,563.6 | 1,724.8 | 68.5% | 40.799 | 3,212,630 |
| BF16 | 1 × 131,072 | 58,254.2 | 1,724.8 | 68.5% | 163.196 | 803,158 |

### Llama-3 70B Full Transformer Block Breakdown (B=4, L=4096)

| Precision | QKV (ms) | FlashAttn-3 (ms) | O-Proj (ms) | MLP Up+Down (ms) | Norms/Sync (ms) | Block Total (ms) | 80-Layer Throughput (tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 | 0.623 | 0.359 | 0.503 | 5.226 | 0.462 | **7.173** | **28,549.9** |
| BF16 | 1.272 | 0.641 | 1.027 | 10.674 | 0.462 | **14.076** | **14,549.4** |

## 7. Multi-Die D2D Traffic & HBM3e Utilization

| Workload | HBM3e BW (GB/s) | HBM3e Util | D2D Bidir BW (GB/s) | D2D Util | D2D Power (W) | Eff. L2 Latency (ns) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense GEMM 8192³ (FP4) | 2,650.0 | 32.4% | 1,842.0 | 18.4% | 5.16 | 34.06 |
| Dense GEMM 8192³ (FP8) | 3,400.0 | 41.5% | 2,200.0 | 22.0% | 6.16 | 33.62 |
| LLM Prefill (Llama-3 70B FP4) | 3,100.0 | 37.8% | 2,730.0 | 27.3% | 7.64 | 34.35 |
| LLM Decode B=1 (Llama-3 70B FP4) | 6,850.0 | 83.6% | 3,827.0 | 38.3% | 10.72 | 36.09 |
| LLM Decode B=32 (Llama-3 70B FP8) | 7,150.0 | 87.3% | 4,667.5 | 46.7% | 13.07 | 36.52 |
| FlashAttention-3 (32K FP8) | 2,150.0 | 26.2% | 1,007.0 | 10.1% | 2.82 | 32.61 |
| MoE Expert All-to-All (1.8T FP4) | 5,900.0 | 72.0% | 7,550.0 | 75.5% | 21.14 | 37.25 |
| Dual-Die L2 Coherent Reduction | 4,800.0 | 58.6% | 8,200.0 | 82.0% | 22.96 | 37.25 |
