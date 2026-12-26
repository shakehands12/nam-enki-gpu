# 从零开始设计 GPU：动手实践学习指南（NAM / ENKI 项目）

> **语言 / Language / Dil:** [English](learning_guide.md) | [Türkçe](learning_guide_tr.md) | **简体中文**

欢迎！这不仅是一份理论架构文档，更是一个**可编译、可综合、可形式验证、可运行的端到端 GPU 工程实验室**，覆盖对标 CUDA 的 **NAM** 计算平台及其 **ENKI-1**（Blackwell B200 级）与 **ENKI-2**（Rubin 级）数据中心 GPU。你可以亲手检验并运行从 `YAML` 架构规范、**可综合 SystemVerilog RTL**、**真实 Yosys 0.52 全芯片时序收敛（`LTP = 87`，全部 12 个模块 `< 100`）+ SAT 形式等价性证明**、**Verilator 5.032 C++ RTL 硅级仿真**（含完整**单层 Mini-Transformer**），到 16 操作码 64 位 **`CUNEI v2.0`** 汇编指令集、**`namc v2.0`** Python 编译器以及 72 卡机柜交互式仪表盘的完整技术栈（**146/146** 项自动化检查 + **81/81 `$equiv`** SAT 形式证明全部通过）。

按以下 7 个步骤动手实践，即可由内而外理解现代 AI 数据中心 GPU 的完整工作原理。

---

## 全局视图：仓库结构一览

```text
gpuu/
├── specs/          ← 第 1 层：架构单一事实来源（enki1_config.yaml, enki2_config.yaml）
├── docs/           ← 第 2 层：工程架构文档 + 三语学习指南（TR / EN / ZH）
├── rtl/ & tb/      ← 第 3 层：可综合 SystemVerilog RTL + 原生 Icarus Verilog 12.0 测试平台
├── synth/          ← 第 4 层：真实 Yosys 0.52 ASIC 门级综合 + 综合后门级仿真（GL-Sim）
├── verilator/      ← 第 5 层：原生 C++ Verilator 5.032 RTL 硅级仿真器
├── isa/ & nam/     ← 第 6 层：64 位 CUNEI ISA（.cunei）、EnkiVM 与 Python @nam.kernel 编译器（namc）
├── experiments/    ← 第 7 层：可复现的 TE.QUANT.HAD Hadamard MXFP4 量化基准实验
└── sim/ & reports/ ← 第 8 层：Roofline / 72 卡集群仿真器、SVG 图表与 5 标签交互式 Dashboard
```

---

## 第 1 步：理解架构与数学预算（`specs/` 与 `docs/`）

每一款真实 GPU 都始于严格自洽的数值预算。本仓库中所有仿真器、RTL 检查与虚拟机均直接读取 `specs/`：

- **ENKI-1（`specs/enki1_config.yaml` — Blackwell B200 级）：**
  - 4nm 级双光罩 CoWoS-L 封装（2 × 800 mm² = **1,600 mm²**，**2080 亿**晶体管，**1,000 W TDP**）。
  - **160 个活跃 SM**（176 物理 SM）@ 1.92 GHz → **10.07 PFLOPS 稠密 / 20.13 PFLOPS 2:4 稀疏 FP4**，**5.03 / 10.07 PFLOPS FP8**。
  - **192 GB HBM3e**（**8,192 GB/s**），**128 MB** 统一一致性 L2（**15.73 TB/s**），**10 TB/s `EnkiBridge-10T`** D2D 桥接，18× **`EnkiLink-5`**（**1.8 TB/s**）。
- **ENKI-2（`specs/enki2_config.yaml` — Rubin 级）+ `ENKI-Pod72` 机柜：**
  - 3nm GAA 双光罩 CoWoS-L+（2 × 820 mm² = **1,640 mm²**，**2880 亿**晶体管，**1,400 W** 液冷 TDP）。
  - **192 个活跃 SM**（208 物理 SM）@ 2.00 GHz → **18.87 PFLOPS 稠密 / 37.75 PFLOPS 稀疏 FP4**。
  - **288 GB HBM4**（**13,107.2 GB/s**），**192 MB L2**（**24.58 TB/s**），**16 TB/s `EnkiBridge-16T`**，18× **`EnkiOptic-6`** CPO 共封装光学（**3.6 TB/s**）。
  - **`ENKI-Pod72`（72 卡整机柜）：** 18 个计算托盘 × 4 ENKI-2 + 9 个光学交换托盘，**1.359 / 2.718 EFLOPS FP4**，**20.736 TB HBM4**，**120 kW** 100% 芯片级液冷。

---

## 第 2 步：使用 Icarus Verilog 12.0 仿真可综合 RTL（`rtl/` 与 `tb/`）

芯片架构通过 **SystemVerilog RTL** 落地为数字硬件。`rtl/` 目录包含 ENKI-1 的全部核心硬件模块：

- `rtl/pkg/enki_pkg.sv`：OCP MXFP4/FP8/BF16/E8M0 精度编码、架构常量及 64 位 `CUNEI` 操作码定义。
- `rtl/tensor_core/mx_tensor_core.sv`：**8 级流水线 Block-FP（Kulisch 风格）第 5 代 Tensor Core**（`E2M1/E4M3/BF16` → FP32 累加器）。
- `rtl/tensor_core/fwht_h32_unit.sv` 与 `ocp_mx_quantizer.sv`：无乘法器 32 点 Walsh-Hadamard 蝶形单元，直接融合进 Transformer Engine v2 硬件 MXFP4 量化器。
- `rtl/sm/cunei_decoder.sv`、`warp_scheduler.sv`、`streaming_multiprocessor.sv`：64 位 `CUNEI` 指令译码器、双发射 GTO Warp 调度器（带 RAW/WAW 记分牌）及 SM 执行数据通路。
- `rtl/memory/hbm_controller.sv`、`l2_cache_slice.sv` 与 `rtl/interconnect/d2d_bridge.sv`：16-Bank 开页 HBM 控制器 + Hamming(39,32) SECDED ECC、目录式 MESI L2 切片及 512 位信用流控 + CRC-16 重传 `EnkiBridge-10T` D2D 桥接器。
- `rtl/top/enki1_soc_top.sv`：集成 SM、32 通道同步 `VTILE`/`QTILE` 分块存储体（`0x050..0x05C`）、Tensor Core、Hadamard 量化器、IEEE-754 硬件 `softmax_row_unit.sv`、HBM 控制器、AXI4-Lite 与 JTAG/PMU（`IDCODE=0xE4C10001`）的顶层 SoC。

**立即运行全部 12 套原生 Icarus Verilog 测试（71/71 项检查 PASS）：**
```bash
cd <repo-root>  # 进入你克隆的 NAM / ENKI 项目根目录
bash tb/run_rtl_tests.sh
```

---

## 第 3 步：真实 Yosys 0.52 ASIC 门级综合与时序收敛（Timing Closure）（`synth/`）

仅仅通过功能仿真远远不够——真实芯片必须能综合为标准逻辑门（`NAND`、`NOR`、`XOR`、`MUX`、`DFF`）并压低关键路径深度（**Longest Topological Path — LTP**）：

- **第 5 阶段（优化前）：** `mx_tensor_core.sv` 采用串联组合 FP32 加法器 → **`LTP = 784`**，**`332,227` 个单元**。
- **第 6 → 第 8 阶段（全芯片时序收敛 — 全部 12 个模块 `< 100` LTP！）：** 对 `mx_tensor_core`（8 级 Block-FP）、`ocp_mx_quantizer`、`hbm_controller` 与 `fp32_fma_pipe` 进行深度流水线重构，并新增硬件 `softmax_row_unit`（`LTP = 39`、`12,137` 个单元、`1,115` 个 DFF）：
  - **`enki1_soc_top`（完整 SoC）**：**`LTP: 784 → 308 → 87`**（**提速 9.01×**，严格 `< 100`！），`831,504` 个单元，`63,296` 个 DFF。
  - **`mx_tensor_core`**：**`LTP: 784 → 69`**（**11.36×**），`56,326` 个单元（面积缩小 `5.90×`），`3,167` 个 DFF。
  - **`ocp_mx_quantizer`**：**`308 → 81`**（`3.80×`），**`hbm_controller`**：**`275 → 45`**（`6.11×`），**`fp32_fma_pipe`**：**`139 → 63`**（`2.21×`），**`softmax_row_unit`**：**`LTP = 39`**。
  - **综合后门级仿真（24/24 PASS）：** `cunei_decoder_gates.v`（**18/18 PASS**，全部 16 条 CUNEI v2.0 操作码）+ `fwht_h32_unit_gates.v`（**6/6 PASS**，32/32 通道逐位精确）。
  - **Yosys SAT 形式等价性证明（`synth/run_formal_equiv.sh`）：** **81/81 个 `$equiv` 单元 SAT 证明通过**（覆盖全部 $2^{65}$ 种输入，数学证明 `cunei_decoder` RTL === 门级网表）。

**立即运行完整 ASIC 综合 + GL-Sim：**
```bash
bash synth/run_yosys_synth.sh
cat synth/out/synthesis_report.md
```

---

## 第 4 步：ENKI 标志性硬件创新 — `TE.QUANT.HAD`（`experiments/`）

标准 Blackwell OCP MXFP4（32 元素分块 + 共享 `E8M0` 缩放因子）在遇到大模型激活值的单通道异常大值（outliers）时会产生严重量化误差。ENKI 在**零新增操作码**的前提下（复用 `TE.QUANT` `0x05` 的 `flags[4]=hadamard` 与 `flags[5]=half_scale`）提供两种硬件融合模式：

- **`TE.QUANT.HAD`：** 5 级**无乘法器（multiplier-free）** `H32` Walsh-Hadamard 变换（`fwht_h32_unit.sv`）在量化前将异常值能量均匀分散到全部 32 通道，使 LLM outlier 量化 **MSE 降低 7.64×**（`2.8274 → 0.3700`），**SQNR 提升 +8.89 dB**（`12.57 → 21.46 dB`）。
- **`TE.QUANT.HAD.HS`：** 增加硬件 `E8M0` 半尺度截断选择器，在截断边界处再获得 **4.14×** MSE 降低。
- **真实 Yosys 0.52 硅面积开销：** 仅 **15,337 个逻辑门**（`1,026` 个 DFF，**`LTP = 38`**，**0 个乘法器**，**6/6 GL-Sim PASS**）——仅占完整 `enki1_soc_top` 的 **2.22%**！

**亲手复现量化实验：**
```bash
python3 experiments/hadamard_a46_exp.py
```

---

## 第 5 步：`CUNEI v2.0` 汇编与 `namc v2.0` 编译器 → 真实 Verilator 5.032 RTL 硅级执行（`isa/`、`nam/`、`verilator/`）

对标 NVIDIA 的 **PTX + CUDA**，**NAM** 平台提供 16 操作码定长 64 位 **`CUNEI v2.0`**（`.cunei`：新增硬件 `LOOP.DEC`、`BNEZ`/`JMP`、`VSUB.F32`、`ACT.SILU`、符号标签与 `--check` 静态检查器）和 Python `@nam.kernel` 编译器 **`namc v2.0`**（支持 `for _ in range(N):` 计数循环、`nam.silu(x)` 与 IR 优化器）。`namc` 同时在 `EnkiVM`（`backend="vm"`）和**原生 C++ Verilator 5.032 RTL 仿真器**（`backend="rtl"`）上交叉验证执行，自动导出 `.vcd` 波形并读取硬件 PMU 计数器！

**运行端到端编译到硅级仿真流程：**
```bash
# 1. 汇编并运行 CUNEI v2.0 内核（matmul_fp4, flash_attention_mini, swiglu_ffn）
python3 isa/run_kernels.py
python3 -m unittest discover -s isa/tests -v        # 17/17 PASS

# 2. 编译 Verilator 5.032 C++ RTL 二进制，运行 6 个硅级内核与第 8 阶段 Mini-Transformer A/B 实验
bash verilator/build_verilator.sh
python3 nam/demo_end_to_end.py                      # saxpy, fma, quant_hadamard, matmul_fp4_had, loop_accum, swiglu + .vcd
python3 nam/mini_transformer_silicon.py             # 在真实 Verilator RTL 上运行完整单层 Mini-Transformer A/B！
python3 -m unittest discover -s nam/tests -v        # 15/15 PASS
```
*亮点验证：* 6/6 硅级内核均以 `abs_err=0.00` 通过，且 **`nam/mini_transformer_silicon.py`** 在真实 Verilator ENKI-1 RTL 上 100% 端到端运行单层 Transformer（`d_model=32, seq_len=4, d_ff=32`，含自注意力 + 硬件 `SOFTMAX.ROW` + SwiGLU FFN，每模式 `156` 次 RTL 调度）：ENKI `TE.QUANT.HAD.HS` 将输出 `Y` MSE 降低 **2.40×**（相对真实 FP32 `+3.81 dB`；相对 Hard-SiLU 黄金基准 **2.29×**），注意力矩阵 MSE 降低 **35.87×**（`CosSim 0.7896 → 0.9946`）。

---

## 第 6 步：Roofline、72 卡集群仿真器与 5 标签交互式 Dashboard（`sim/` 与 `reports/`）

流片前，GPU 架构师通过 Roofline（屋顶线）模型和分布式集群仿真（TP / PP / MoE EP）定位算力与显存带宽瓶颈：

```bash
python3 sim/generate_reports.py
python3 sim/enki2_cluster_sim.py
python3 -m unittest discover -s sim/tests -v        # 19/19 PASS
xdg-open reports/dashboard.html
```
在零外部 CDN 依赖的 5 标签深色界面 `reports/dashboard.html` 中，你可以对比 **ENKI-1 与 ENKI-2** 规格、点击芯片/机柜模块学习其功能、拖动 Batch Size / 精度（FP4/FP8/BF16）/ GPU 数量滑块实时观察 Roofline 与 `tok/s` 变化、对比 **ENKI-Pod72 与 GB200 NVL72**，并在**第 5 标签页**查看真实 Yosys 0.52 时序收敛（`LTP: 784 → 69`）与 `TE.QUANT.HAD` 硬件开销。

---

## 第 7 步：工程诚实性 — 范围与边界说明

本仓库是一个真实的**数字前端（digital front-end）**、架构与编译器实验室，而非可直接交付台积电（TSMC）流片的物理 GDSII：
- **真实实现部分：** 通过 12/12 套 Icarus Verilog 12.0 测试的可综合 SystemVerilog RTL（`71/71`）、实现全芯片时序收敛（`enki1_soc_top` `LTP = 87`，全部 12 模块 `< 100`，含 `softmax_row_unit` `LTP = 39`）的真实 Yosys 0.52 门级网表、`24/24` 综合后门级仿真（`cunei_decoder` 18/18 + `fwht_h32_unit` 6/6）、Yosys SAT 形式等价性证明（`81/81 $equiv`）、原生 Verilator 5.032 C++ RTL 执行（`6/6` 内核 + 单层 Mini-Transformer A/B + `.vcd`）、可运行的 `namc v2.0` 编译器及可复现的 Hadamard MXFP4 实验（总计 **146/146** 项检查 + SAT 证明 PASS）。
- **物理后端边界（不在范围内）：** 基于商用 4nm/3nm PDK 的布局布线（PnR）、布线后静态时序分析（STA）/ CTS / IR-Drop / DRC-LVS、完整 160 SM + 128 MB SRAM 宏单元物理版图，以及晶体管级模拟 HBM3e/HBM4、200G PAM4 SerDes 与硅光 CPO PHY 电路。

> **AI 辅助工程透明声明：** 本仓库在人类架构指导、研究选题与质量审查下采用 AI 辅助工程工作流开发。本指南中的每一项数据与结论均由确定性本地 EDA 工具（`iverilog 12.0`、`verilator 5.032`、`yosys 0.52` + SAT 等价性证明）及 146/146 项可复现自动化检查验证，欢迎自行运行复现。

---

## 常用命令速查表（146/146 项检查 + SAT 证明）

| 目标 | 命令（`make` / 直接命令） |
| :--- | :--- |
| 运行全部测试（RTL + ISA + NAM + Sim） | `make test`（或 `bash tb/run_rtl_tests.sh && python3 -m unittest discover -s isa/tests -v && python3 -m unittest discover -s nam/tests -v && python3 -m unittest discover -s sim/tests -v`） |
| 运行 Yosys 0.52 ASIC 综合 + 14/14 GL-Sim | `make synth`（`bash synth/run_yosys_synth.sh`） |
| 编译 Verilator 5.032 + 端到端硅级演示 | `make verilator && make demo`（`bash verilator/build_verilator.sh && python3 nam/demo_end_to_end.py`） |
| 复现 `TE.QUANT.HAD` 量化实验 | `python3 experiments/hadamard_a46_exp.py` |
| 重新生成报告、SVG 图表与 HTML Dashboard | `make reports`（`python3 sim/generate_reports.py && python3 sim/enki2_cluster_sim.py`） |
| 打开 5 标签交互式 Dashboard | `xdg-open reports/dashboard.html` |
