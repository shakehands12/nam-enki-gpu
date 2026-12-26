# ENKI-1 End-to-End Mini-Transformer Silicon Benchmark Report

> **100% Real Verilator 5.032 Compiled ENKI-1 SoC RTL Execution** (`verilator/build/enki1_rtl_sim`)
> Config: `seq_len=4`, `d_model=32`, `d_ff=32`, `seed=2026`, 2 LLM outlier channels/token (`~±10.0`).

## 1. End-to-End Output (`Y`) A/B Comparison

### Reference 1: True FP32 Golden (Exact `math.exp` Softmax + Exact `x / (1 + exp(-x))` SiLU)

| Mode | MSE | RMSE | SQNR (dB) | Cosine Sim | Max Abs Err | Total RTL Cycles |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mode A: Standard MXFP4 (`TE.QUANT`)** | `0.648330` | `0.805189` | `13.78` | `0.979773` | `2.4327` | `72,672` |
| **Mode B: ENKI `TE.QUANT.HAD.HS`** | **`0.269777`** | **`0.519400`** | **`17.58`** | **`0.991248`** | **`1.3186`** | `79,776` |
| **Gain (Mode B vs Mode A)** | **`2.40× lower`** | — | **`+3.81 dB`** | — | — | — |

### Reference 2: FP32 + Hardware Hard-SiLU Golden (Isolates Quantization Fidelity)

| Mode | MSE | RMSE | SQNR (dB) | Cosine Sim | Max Abs Err |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Mode A: Standard MXFP4 (`TE.QUANT`)** | `0.667084` | `0.816752` | `13.64` | `0.979017` | `2.4335` |
| **Mode B: ENKI `TE.QUANT.HAD.HS`** | **`0.291534`** | **`0.539939`** | **`17.24`** | **`0.990509`** | **`1.3801`** |
| **Gain (Mode B vs Mode A)** | **`2.29× lower`** | — | **`+3.59 dB`** | — | — |

## 2. Per-Layer Diagnostics (vs True FP32 Golden)

| Layer | Mode A MSE | Mode B MSE | Mode A SQNR (dB) | Mode B SQNR (dB) | Mode A Cos | Mode B Cos |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q` | `0.307160` | `0.196806` | `11.80` | `13.73` | `0.966393` | `0.979052` |
| `K` | `0.362544` | `0.200870` | `12.95` | `15.52` | `0.975045` | `0.986481` |
| `V` | `0.402171` | `0.137393` | `13.20` | `17.86` | `0.976482` | `0.991794` |
| `Attn` | `0.076898` | `0.002144` | `4.13` | `19.67` | `0.789610` | `0.994611` |
| `H` | `0.489204` | `0.113043` | `15.13` | `21.50` | `0.985860` | `0.996535` |
| `Gate` | `0.252754` | `0.214898` | `12.32` | `13.03` | `0.973312` | `0.976529` |
| `Up` | `0.237700` | `0.161216` | `11.76` | `13.45` | `0.969244` | `0.979985` |
| `M` | `0.722972` | `0.695300` | `8.56` | `8.73` | `0.946173` | `0.933237` |
| `Down` | `0.223381` | `0.188459` | `7.62` | `8.36` | `0.926096` | `0.925279` |
| `Y` | `0.648330` | `0.269777` | `13.78` | `17.58` | `0.979773` | `0.991248` |

## 3. Real Hardware PMU Counters (Aggregated Across Verilator Dispatches)

| Metric | Mode A (`TE.QUANT`) | Mode B (`TE.QUANT.HAD.HS`) |
| :--- | ---: | ---: |
| Total RTL Cycles | `72,672` | `79,776` |
| Instructions Retired | `3,276` | `4,060` |
| Tensor Core Active Cycles | `7,056` | `7,056` |
| HBM Ops | `0` | `0` |
| RTL Dispatches | `156` | `156` |

## 4. Captured VCD Waveforms

- `transformer_qproj_had_hs`: `nam/out/transformer_qproj_had_hs.vcd` (6,387,468 bytes)
- `transformer_attn_had_hs`: `nam/out/transformer_attn_had_hs.vcd` (4,101,128 bytes)
- `transformer_swiglu`: `nam/out/transformer_swiglu.vcd` (344,083 bytes)
