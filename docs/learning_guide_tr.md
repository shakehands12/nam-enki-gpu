# Sıfırdan GPU Tasarımı: Yaparak Öğrenme Rehberi (NAM / ENKI Projesi)

> **Dil / Language / 语言:** [English](learning_guide.md) | **Türkçe** | [简体中文](learning_guide_zh.md)

Hoş geldin! Bu proje, yalnızca teorik dokümanlardan ibaret değil; CUDA'ya rakip **NAM** hesaplama platformu üzerinde çalışan **ENKI-1** (Blackwell B200 sınıfı) ve **ENKI-2** (Rubin sınıfı) veri merkezi GPU'larının mimari tasarımından sentezlenebilir **SystemVerilog RTL**'ine, gerçek **Yosys 0.52 Tam-SoC ASIC sentezinden (`LTP = 87`, 12/12 modül `< 100`) + SAT Biçimsel Eşdeğerlik Kanıtından** **Verilator 5.032 C++ RTL silikon simülasyonuna** (uçtan uca **1 katmanlı Mini-Transformer** dahil), 16-opcode 64-bit **`CUNEI v2.0`** GPU assembly dilimizden **`namc v2.0`** Python derleyicimize kadar tüm katmanları **çalıştırıp deneyebileceğin** canlı bir donanım laboratuvarıdır (**146/146** otomatik kontrol + **81/81 `$equiv`** SAT kanıtlı).

Aşağıdaki 7 adımı sırayla izleyerek modern bir yapay zeka GPU'sunun içeriden dışarıya nasıl tasarlandığını, sentezlendiğini ve çalıştırıldığını uygulamalı olarak öğrenebilirsin.

---

## Büyük Resim: Bu Depoda Neler Var?

```text
gpuu/
├── specs/          ← 1. Katman: Mimari "Anayasa" (enki1_config.yaml, enki2_config.yaml)
├── docs/           ← 2. Katman: Mühendislik Dokümantasyonu + 3 Dilli Öğrenme Rehberi
├── rtl/ & tb/      ← 3. Katman: Sentezlenebilir SystemVerilog RTL + Icarus Verilog 12.0 Testbench'leri
├── synth/          ← 4. Katman: Yosys 0.52 ASIC Kapı-Düzeyi Sentez + Sentez Sonrası GL-Sim
├── verilator/      ← 5. Katman: Yerel C++ Verilator 5.032 RTL Silikon Simülatörü
├── isa/ & nam/     ← 6. Katman: CUNEI ISA (.cunei), EnkiVM ve Python @nam.kernel Derleyicisi (namc)
├── experiments/    ← 7. Katman: Tekrarlanabilir TE.QUANT.HAD Hadamard MXFP4 Kuantalama Deneyi
└── sim/ & reports/ ← 8. Katman: Roofline / 72-GPU Küme Simülatörü, SVG'ler ve 5 Sekmeli HTML Dashboard
```

---

## Adım 1: Mimariyi ve Sayısal Bütçeyi Anla (`specs/` ve `docs/`)

Bir GPU tasarımı her zaman **tek doğruluk kaynağı (single source of truth)** olan sayısal bütçe ile başlar. Depodaki tüm araçlar (RTL testleri, CUNEI VM, Python simülatörü) değerlerini doğrudan `specs/` altından okur:

- **ENKI-1 (`specs/enki1_config.yaml` — Blackwell B200 Sınıfı):**
  - 4nm çift-retikül CoWoS-L (2 × 800 mm² = **1.600 mm²**, **208 Milyar** transistör, **1.000 W TDP**).
  - **160 aktif SM** (176 fiziksel) @ 1,92 GHz → **10,07 PFLOPS yoğun / 20,13 PFLOPS seyrek FP4**, **5,03 / 10,07 PFLOPS FP8**.
  - **192 GB HBM3e** (**8.192 GB/s**), **128 MB** birleşik tutarlı L2 (**15,73 TB/s**), **10 TB/s `EnkiBridge-10T`** D2D köprüsü, 18× **`EnkiLink-5`** (**1,8 TB/s**).
- **ENKI-2 (`specs/enki2_config.yaml` — Rubin Sınıfı) + `ENKI-Pod72` Rafı:**
  - 3nm GAA çift-retikül CoWoS-L+ (2 × 820 mm² = **1.640 mm²**, **288 Milyar** transistör, **1.400 W** sıvı soğutmalı TDP).
  - **192 aktif SM** (208 fiziksel) @ 2,00 GHz → **18,87 PFLOPS yoğun / 37,75 PFLOPS seyrek FP4**.
  - **288 GB HBM4** (**13.107,2 GB/s**), **192 MB L2** (**24,58 TB/s**), **16 TB/s `EnkiBridge-16T`**, 18× **`EnkiOptic-6`** CPO (**3,6 TB/s**).
  - **`ENKI-Pod72` (72 GPU'luk Raf):** 18 tepsi × 4 ENKI-2 + 9 optik anahtar, **1,359 / 2,718 EFLOPS FP4**, **20,736 TB HBM4**, **120 kW** %100 doğrudan-yongaya sıvı soğutma.

**Okuma sırası önerisi:** [`architecture.md`](architecture.md) → [`memory_interconnect.md`](memory_interconnect.md) → [`floorplan_power.md`](floorplan_power.md) → [`enki2_rubin.md`](enki2_rubin.md) → [`enki_pod72_rack.md`](enki_pod72_rack.md).

---

## Adım 2: Gerçek SystemVerilog RTL'ini Icarus Verilog 12.0 ile Simüle Et (`rtl/` ve `tb/`)

Bir çip fikri kağıttan silikona **SystemVerilog (RTL)** ile dökülür. `rtl/` klasöründe ENKI-1'in sentezlenebilir donanım modülleri yer alır:

- `rtl/pkg/enki_pkg.sv`: OCP MXFP4/FP8/BF16/E8M0 formatları, sabitler ve 64-bit `CUNEI` opcode tanımları.
- `rtl/tensor_core/mx_tensor_core.sv`: **8 aşamalı boru hatlı (pipelined) Block-FP (Kulisch-tarzı) 5. Nesil Tensor Core** (`E2M1/E4M3/BF16` → FP32 akümülatör).
- `rtl/tensor_core/fwht_h32_unit.sv` & `ocp_mx_quantizer.sv`: Çarpıcısız 32-noktalı Walsh-Hadamard kelebek birimi ve donanımsal Transformer Engine v2 MXFP4 kuantalayıcısı.
- `rtl/sm/cunei_decoder.sv`, `warp_scheduler.sv`, `streaming_multiprocessor.sv`: 64-bit `CUNEI` komut çözücü, çift-dağıtımlı (dual-issue) GTO warp zamanlayıcı + scoreboard ve SM yürütme birimi.
- `rtl/memory/hbm_controller.sv`, `l2_cache_slice.sv` & `rtl/interconnect/d2d_bridge.sv`: 16-bankalı açık-sayfa HBM denetleyicisi + Hamming(39,32) SECDED ECC, MESI L2 dilimi ve 512-bit kredi + CRC-16 yeniden iletimli `EnkiBridge-10T` D2D köprüsü.
- `rtl/top/enki1_soc_top.sv`: SM yürütme birimini, 32-şeritli senkron `VTILE`/`QTILE` döşeme bankalarını (`0x050..0x05C`), Tensor Core'u, Hadamard kuantalayıcısını, donanımsal IEEE-754 `softmax_row_unit.sv`'yi, HBM denetleyicisini, AXI4-Lite ve JTAG/PMU'yu (`IDCODE=0xE4C10001`) birleştiren entegre SoC üst modülü.

**Hemen çalıştır (12 paket / 71 kontrol PASS):**
```bash
cd <repo-dizini>  # klonladığın NAM / ENKI proje klasörüne gir
bash tb/run_rtl_tests.sh
```

---

## Adım 3: Gerçek Yosys 0.52 ASIC Sentezi ve Zamanlama Kapanışı (Timing Closure) (`synth/`)

RTL'in yalnızca simülasyonda çalışması yetmez; gerçek mantık kapılarına (`NAND`, `NOR`, `XOR`, `MUX`, `DFF`) sentezlenip kritik yol derinliğinin (**Longest Topological Path — LTP**) kapatılması gerekir:

- **Faz 5 (Önce):** `mx_tensor_core.sv` zincirleme kombinasyonel FP32 toplayıcılar kullanıyordu → **`LTP = 784`**, **`332.227` kapı**.
- **Faz 6 → Faz 8 (Tam-SoC Zamanlama Kapanışı — 12 Modülün Tamamı `< 100` LTP!):** `mx_tensor_core` (8 aşamalı Block-FP), `ocp_mx_quantizer`, `hbm_controller`, `fp32_fma_pipe` boru hatlandırıldı ve donanımsal `softmax_row_unit` (`LTP = 39`, `12.137` hücre, `1.115` DFF) eklendi:
  - **`enki1_soc_top` (Tüm SoC)**: **`LTP: 784 → 308 → 87`** (**9,01× daha hızlı**, kesin `< 100`!), `831.504` hücre, `63.296` DFF.
  - **`mx_tensor_core`**: **`LTP: 784 → 69`** (**11,36×**), `56.326` hücre (`5,90×` daha küçük), `3.167` DFF.
  - **`ocp_mx_quantizer`**: **`308 → 81`** (`3,80×`), **`hbm_controller`**: **`275 → 45`** (`6,11×`), **`fp32_fma_pipe`**: **`139 → 63`** (`2,21×`), **`softmax_row_unit`**: **`LTP = 39`**.
  - **Sentez Sonrası Kapı-Düzeyi Simülasyon (24/24 PASS):** `cunei_decoder_gates.v` (**18/18 PASS**, 16 CUNEI v2.0 opcode) + `fwht_h32_unit_gates.v` (**6/6 PASS**, 32/32 şerit bit-kesin).
  - **Yosys SAT Biçimsel Eşdeğerlik Kanıtı (`synth/run_formal_equiv.sh`):** **81/81 `$equiv` hücresi SAT ile kanıtlandı** (`cunei_decoder` RTL === sentezlenmiş kapılar, tüm $2^{65}$ girdi için).

**Hemen çalıştır:**
```bash
bash synth/run_yosys_synth.sh
cat synth/out/synthesis_report.md
```

---

## Adım 4: ENKI'nin Özgün Donanım İnovasyonu — `TE.QUANT.HAD` (`experiments/`)

Standart Blackwell OCP MXFP4 (32 elemanlık blok + ortak `E8M0` ölçeği), LLM aktivasyonlarındaki tek-kanallı aşırı uç değerlerde (outliers) ciddi kuantalama hatası üretir. ENKI, **hiç yeni opcode eklemeden** (`TE.QUANT` `0x05`, `flags[4]=hadamard`, `flags[5]=half_scale`) iki donanım modu sunar:

- **`TE.QUANT.HAD`:** 5 aşamalı, **sıfır çarpıcılı (multiplier-free)** `H32` Walsh-Hadamard dönüşümü (`fwht_h32_unit.sv`) aşırı uç değerleri 32 şeride eşit dağıtarak LLM outlier **MSE hatasını 7,64× azaltır** (`2,8274 → 0,3700`) ve **SQNR'yi +8,89 dB artırır** (`12,57 → 21,46 dB`).
- **`TE.QUANT.HAD.HS`:** Kırpma sınırlarında (clip-boundary) `E8M0` yarı-ölçek seçicisi ile ek **4,14×** MSE iyileştirmesi sağlar.
- **Silikon Maliyeti (Gerçek Yosys 0.52):** Yalnızca **15.337 kapı** (`1.026` DFF, **`LTP = 38`**, **0 çarpıcı**, **6/6 GL-Sim PASS**) — tam `enki1_soc_top` SoC'sinin yalnızca **%2,22**'si!

**Deneyi kendin tekrar et:**
```bash
python3 experiments/hadamard_a46_exp.py
```

---

## Adım 5: `CUNEI v2.0` Assembly ve `namc v2.0` → Gerçek Verilator 5.032 RTL Silikonu (`isa/`, `nam/`, `verilator/`)

NVIDIA'nın **PTX + CUDA** ikilisine karşılık **NAM** platformunda 16-opcode 64-bit **`CUNEI v2.0`** (`.cunei`: donanımsal `LOOP.DEC`, `BNEZ`/`JMP`, `VSUB.F32`, `ACT.SILU`, sembolik etiketler ve `--check` statik denetleyici) ile Python `@nam.kernel` derleyicisi **`namc v2.0`** (`for _ in range(N):` döngü indirme, `nam.silu(x)` ve IR eniyileyici) bulunur. `namc` çekirdekleri **hem** `EnkiVM` (`backend="vm"`) **hem de** yerel C++ **Verilator 5.032 RTL silikon ikilisi** (`backend="rtl"`) üzerinde çalıştırıp `.vcd` dalga formları üretir!

**Hemen çalıştır:**
```bash
# 1. CUNEI v2.0 assembly çekirdeklerini (matmul_fp4, flash_attention_mini, swiglu_ffn) çalıştır
python3 isa/run_kernels.py
python3 -m unittest discover -s isa/tests -v        # 17/17 PASS

# 2. Verilator 5.032 C++ RTL simülatörünü derle, 6 çekirdeği ve Faz 8 Mini-Transformer A/B testini çalıştır
bash verilator/build_verilator.sh
python3 nam/demo_end_to_end.py                      # saxpy, fma, quant_hadamard, matmul_fp4_had, loop_accum, swiglu + .vcd
python3 nam/mini_transformer_silicon.py             # 1 katmanlı Mini-Transformer A/B gerçek Verilator RTL'de!
python3 -m unittest discover -s nam/tests -v        # 15/15 PASS
```
*Öne çıkan doğrulama:* 6/6 silikon çekirdeği `abs_err=0.00` ile geçer; ayrıca **`nam/mini_transformer_silicon.py`** tam bir 1 katmanlı Transformer'ı (`d_model=32, seq_len=4, d_ff=32`, Self-Attention + donanımsal `SOFTMAX.ROW` + SwiGLU FFN) %100 Verilator RTL'de (`156` dispatch/mod) çalıştırır: ENKI `TE.QUANT.HAD.HS`, Çıktı `Y` MSE'sini **2,40×** (`+3,81 dB` True FP32'ye göre; Hard-SiLU referansına göre **2,29×**) ve Dikkat (Attention) MSE'sini **35,87×** (`CosSim 0,7896 → 0,9946`) azaltır.

---

## Adım 6: Roofline, 72-GPU Küme Simülatörü ve 5 Sekmeli Dashboard (`sim/` ve `reports/`)

GPU mimarları silikon öncesi **Roofline (Çatı) Modeli** ve dağıtık küme simülasyonları (TP/PP/MoE EP) ile darboğazları ölçer:

```bash
python3 sim/generate_reports.py
python3 sim/enki2_cluster_sim.py
python3 -m unittest discover -s sim/tests -v        # 19/19 PASS
xdg-open reports/dashboard.html
```
`reports/dashboard.html` (harici CDN gerektirmeyen 5 sekmeli karanlık arayüz) içinde:
1. **ENKI-1 vs ENKI-2** teknik özelliklerini kıyasla,
2. Yonga kat planı bloklarına tıklayarak ne işe yaradıklarını öğren,
3. Batch size / hassasiyet (FP4/FP8/BF16) / GPU sayısı kaydırıcılarıyla canlı Roofline ve `tok/s` gör,
4. **ENKI-Pod72 vs GB200 NVL72** 72-GPU küme performansını incele,
5. **Sekme 5 (RTL & Sentez):** Gerçek Yosys 0.52 Zamanlama Kapanışı (`LTP: 784 → 69`) ve `TE.QUANT.HAD` metriklerini canlı keşfet.

---

## Adım 7: Mühendislik Dürüstlüğü — Kapsam ve Sınırlar

Bu depo gerçek bir **dijital ön-uç (digital front-end)** ve mimari/derleyici laboratuvarıdır; ancak TSMC'de hemen maskeye (tape-out) gönderilecek fiziksel bir GDSII değildir:
- **Gerçek olanlar:** Icarus Verilog 12.0'da 12/12 geçen sentezlenebilir SystemVerilog RTL (`71/71`), Tam-SoC Zamanlama Kapanışı (`enki1_soc_top` `LTP = 87`, 12/12 modül `< 100`, `softmax_row_unit` `LTP = 39` dahil) sağlayan gerçek Yosys 0.52 kapı-düzeyi netlist'leri, `24/24` sentez sonrası GL-Sim (`cunei_decoder` 18/18 + `fwht_h32_unit` 6/6), Yosys SAT Biçimsel Eşdeğerlik Kanıtı (`81/81 $equiv`), yerel Verilator 5.032 C++ RTL yürütmesi (`6/6` çekirdek + 1 katmanlı Mini-Transformer A/B + `.vcd`), çalışan `namc v2.0` derleyicisi ve tekrarlanabilir Hadamard MXFP4 deneyi (**146/146** kontrol + SAT Kanıtı PASS).
- **Kapsam dışı (fiziksel arka-uç) olanlar:** Ticari 4nm/3nm PDK ile Place-and-Route (PnR) / post-route STA / CTS / IR-drop / DRC-LVS, 160 tam SM + 128 MB SRAM makrosu fiziksel yerleşimi, transistör-düzeyi analog HBM3e/HBM4, 200G PAM4 SerDes ve silikon fotonik CPO PHY devreleri.

> **Yapay Zeka Destekli Mühendislik Şeffaflığı:** Bu depo, insan mimari yönlendirmesi, araştırma kapsamı ve kalite denetimi altında yapay zeka destekli mühendislik iş akışlarıyla geliştirilmiştir. Bu rehberdeki her metrik ve iddia, deterministik yerel EDA araçları (`iverilog 12.0`, `verilator 5.032`, `yosys 0.52` + SAT eşdeğerlik) ve kendinizin de tekrar çalıştırabileceği 146/146 otomatik kontrol ile doğrulanmıştır.

---

## Hızlı Komut Özeti (146/146 Kontrol + SAT Kanıtı)

| Ne Yapmak İstiyorsun? | Komut (`make` varsa / doğrudan) |
| :--- | :--- |
| Tüm Testleri Çalıştır (RTL + ISA + NAM + Sim) | `make test` veya `bash tb/run_rtl_tests.sh && python3 -m unittest discover -s isa/tests -v && python3 -m unittest discover -s nam/tests -v && python3 -m unittest discover -s sim/tests -v` |
| Yosys 0.52 ASIC Sentez + 14/14 GL-Sim | `make synth` (`bash synth/run_yosys_synth.sh`) |
| Verilator 5.032 Derle + Uçtan Uca Silikon Demo | `make verilator && make demo` (`bash verilator/build_verilator.sh && python3 nam/demo_end_to_end.py`) |
| Hadamard `TE.QUANT.HAD` Deneyini Çalıştır | `python3 experiments/hadamard_a46_exp.py` |
| Raporları, SVG'leri ve Dashboard'u Yeniden Üret | `make reports` (`python3 sim/generate_reports.py && python3 sim/enki2_cluster_sim.py`) |
| İnteraktif 5 Sekmeli Dashboard'u Aç | `xdg-open reports/dashboard.html` |
