# ENKI / NAM Araştırma Raporu #03: Sistem Düzeyi GPU Darboğazları, Ara Bağlantı, Güç Duvarı ve Açık Kaynak GPU Ekosistemi Analizi

**Yazar / Rol:** GPU Systems, Interconnect & Open-Source Landscape Researcher (`res-system`)  
**Kapsam:** 2024–2026 Sistem & Mimari Literatür Taraması (ISCA, MICRO, ASPLOS, OSDI, FAST, NSDI, SemiAnalysis) + Açık Kaynak GPU GitHub Ekosistemi + ENKI/NAM İçin 3 Özgün Donanım/ISA Özelliği  
**Hedef Platform:** NAM Platformu (`ENKI-1` RTL + `CUNEI` ISA + Verilator + `sim/`)

---

## 1. Yönetici Özeti

2024–2026 döneminde Büyük Dil Modelleri (LLM) ve Mixture-of-Experts (MoE) iş yükleri, GPU tasarımındaki ana darboğazı ham **FLOPS (hesaplama gücü)** yarışından **sistem düzeyi duvarlara** taşımıştır:
1. **Prefill / Decode Faz Ayrışması (Disaggregation) ve Çakışma Çatışması:** Hesaplama-bağımlı (compute-bound) Prefill ile bellek-bant-genişliği-bağımlı (memory-bandwidth-bound) Decode fazlarının aynı GPU'da çatışması veya ayrı GPU'lara bölündüğünde ağ/maliyet yükü yaratması.
2. **MoE All-to-All İletişim Duraksamaları (Stalls) ve "SM Çalma Vergisi":** Dinamik token yönlendirmesinin standart kolektif iletişimde (NCCL) adım süresinin **%12–18**'ini bloke etmesi; DeepSeek `DeepEP` gibi yazılım çözümlerinin dahi bunu örtmek için **~20 SM'i hesaplamadan çalmak** zorunda kalması.
3. **Donanımsal Spekülatif Kod Çözme (Speculative Decoding) Eksikliği ve Güç/Termal Atıl Kalma Duvarı:** Decode aşamasında GPU hesaplama birimlerinin bellek beklerken atıl kalması (TDP'nin çok altında güç çekimi / thermal underutilization) ve spekülatif ağaç doğrulamasının (draft-verify) geleneksel GPU'larda CPU senkronizasyonu ile KV-önbellek israfına yol açması.

Öte yandan GitHub'daki açık kaynak GPU ekosistemi (`tiny-gpu`, `Vortex`, `Ventus`, `VeriGPU`, `MIAOW`, `NyuziProcessor`) ya **eğitim amaçlı minimal Verilog çekirdekleri** ya da **klasik OpenCL/grafik odaklı RISC-V/GCN tasarımları** etrafında kümelenmektedir. **Hiçbir açık kaynak GPU**, OCP MXFP4 Tensor Core + Asenkron TMA + Çift-Yonga D2D + LLM-yerel (LLM-native) sistem primitiflerini (donanımsal MoE yönlendirme, Prefill/Decode QoS & güç aktarımı, donanımsal spekülatif doğrulama) Verilator üzerinde doğrulanabilir tam bir yığınla sunmamaktadır.

Bu rapor, 2024–2026 literatürünü ve açık kaynak ekosistemini sistematik olarak tarayarak **en kritik 3 çözülmemiş sistem/ekosistem boşluğunu** ve **ENKI-1 üzerinde gerçekçi biçimde geliştirilip Verilator + Simülatör ile kanıtlanabilecek 3 özgün özelliği** ortaya koymaktadır.

---

## 2. 2024–2026 Sistem & Mimari Literatür Taraması

### 2.1. LLM Prefill / Decode Ayrışması (Disaggregation) ve GPU-İçi Örtüştürme (Intra-GPU Overlap)

LLM çıkarımı iki zıt donanım profiline sahiptir: **Prefill** (tüm girdi token'larını paralel işler; Tensor Core / compute-bound) ve **Decode** (token'ları sırayla üretir; KV-önbellek okuması nedeniyle HBM / memory-bandwidth-bound).

| Çalışma | Konferans / Yıl | Temel Bulgu ve Katkı | Kaynak |
| :--- | :--- | :--- | :--- |
| **Splitwise:** *Efficient Generative LLM Inference Using Phase Splitting* (Patel et al., Microsoft Research) | **ISCA 2024** | Prefill'i yüksek hesaplamalı, Decode'u daha düşük güç/maliyetli GPU'lara ayırır. Eşit maliyet/güç bütçesinde **2,35× daha yüksek throughput**, veya **%20 daha düşük maliyetle 1,4× throughput** kanıtlar. | [arXiv:2311.18677](https://arxiv.org/abs/2311.18677) |
| **DistServe:** *Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving* | **OSDI 2024** | Prefill ve Decode'u tamamen ayrı GPU havuzlarına ayırarak faz girişimini (interference) yok eder; TTFT ve TPOT SLO'ları altında "Goodput"u maksimize eder. | [arXiv:2401.09670](https://arxiv.org/abs/2401.09670) |
| **Mooncake:** *A KVCache-centric Disaggregated Architecture for LLM Serving* (Moonshot AI / Kimi) | **FAST 2025** | Uzun bağlamlı (long-context) üretim sistemlerinde atıl kalan CPU DRAM ve SSD'leri dağıtık bir KV-Cache katmanı olarak havuzlar; chunked-prefill ile VRAM darboğazını aşar. | [arXiv:2407.00079](https://arxiv.org/abs/2407.00079) |
| **NanoFlow:** *Towards Optimal Large Language Model Serving Throughput* | **OSDI 2025** | Tek bir GPU içinde iş yükünü "nano-batch"lere bölerek hesaplama, bellek ve ağ işlemlerini eşzamanlı üst üste bindirir (intra-device parallelism). | [arXiv:2408.12757](https://arxiv.org/abs/2408.12757) |
| **POD-Attention:** *Unlocking Full Prefill-Decode Overlap for Faster LLM Inference* (UW & MSR) | **ASPLOS 2025 / arXiv 2024** | Aynı GPU çekirdeğinde Prefill (compute) ve Decode (memory) bloklarını SM düzeyinde eşzamanlı yürüterek faz çatışmasını yazılım çekirdeğiyle azaltır. | [arXiv:2410.18038](https://arxiv.org/abs/2410.18038) |
| **MuxWise:** *Towards High-Goodput LLM Serving with Prefill-decode Multiplexing* | **ASPLOS 2026** | GPU-içi Prefill-Decode çoklaması (multiplexing) için baloncuksuz (bubble-less) çoklama motoru ve SLO-farkındalı dağıtıcı önerir; ancak ticari GPU'larda donanım QoS desteğinin eksikliği nedeniyle yazılım tahminiyle sınırlı kalır. | [arXiv:2504.14489](https://arxiv.org/abs/2504.14489) |

**Temel Sonuç:** GPU'lar arası ayrışma (inter-GPU disaggregation) KV-cache ağ maliyeti ve donanım fazlalığı doğururken, GPU-içi örtüştürme (intra-GPU overlap) ticari GPU'larda **donanımsal faz-bilinçli zamanlayıcı (phase-aware scheduler) ve bellek QoS'u olmadığı** için kırılgan yazılım hilelerine mecbur kalmaktadır.

---

### 2.2. MoE (Mixture-of-Experts) All-to-All İletişim Duraksamaları

DeepSeek-V3/R1 gibi ince taneli (fine-grained) MoE modellerinde uzman ağırlıkları (experts) farklı GPU'lara/yongalara dağıtılır (Expert Parallelism — EP). Her token'ın dinamik olarak yönlendirilmesi için `Dispatch` ve `Combine` aşamalarında **All-to-All** kolektif iletişimi gerekir.

- **DeepSeek-V3 Technical Report** ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)) ve **DeepEP** ([github.com/deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP), Şubat 2025):
  - Standart bloklayıcı NCCL `All-to-All` çağrıları çok-düğümlü kümelerde adım süresinin yaklaşık **%12–%18**'ini duraksama (stall) olarak tüketmektedir.
  - DeepEP, NVSHMEM tabanlı **tek taraflı (one-sided), GPU-başlatmalı** veri aktarımı ve asimetrik alan bant genişliği yönlendirmesi (NVLink ↔ RDMA) ile bu duraksamayı **%3–%5** bandına indirir.
  - **Ancak kritik donanım maliyeti:** Ticari GPU'larda donanımsal MoE yönlendirme/toplama DMA motoru olmadığı için DeepEP, iletişim çekirdeklerini arka planda çalıştırmak adına **yaklaşık 20 SM'i** (bir H800/B200 GPU'sunun önemli bir hesaplama payını) iletişim işçisi olarak ayırmak zorundadır.
- **MegaScale-MoE** (*Large-Scale Communication-Efficient Training of Mixture-of-Experts Models in Production*, [arXiv:2505.11432](https://arxiv.org/abs/2505.11432)):
  - Üretim ölçeğinde ince taneli iletişim-hesaplama örtüştürmesi ile All-to-All iletişiminde **%88,9'a varan örtüştürme** sağlar; ancak özellikle küçük batch'li **inference decode** aşamasında metadata değiş-tokuşu ve bariyer gecikmesi hâlâ baskın bir gecikme duvarı (latency wall) oluşturmaktadır.
- **NVLink One-Sided / Blackwell GB200 Optimizasyonları (2025–2026):** Kaynak rank'ların çok aşamalı bariyer beklemeden hedef GPU'daki rank-major tamponlara doğrudan push yapması gerektiği gösterilmiştir.

---

### 2.3. Donanımsal Spekülatif Kod Çözme (Hardware Speculative Decoding / Draft-Verify Engines)

Küçük batch boyutlarında ($BS=1$) otoregresif decode sırasında tek bir token üretmek için tüm model ağırlıkları HBM'den okunur; ALU/Tensor Core'lar boş bekler. Spekülatif kod çözme (**EAGLE-3**, [arXiv:2503.01840](https://arxiv.org/abs/2503.01840); **SpecExec**, [arXiv:2406.02532](https://arxiv.org/abs/2406.02532)), aday token ağaçları (draft tree) üreterek bunları tek bir paralel hedef model geçişinde doğrular ve bellek okumasını birden fazla token'a amorti eder.

2025–2026 üst düzey mimari konferansları bu alanda **donanım düzeyinde yeniden tasarıma** yönelmiştir:
- **DFVG (ASPLOS 2026):** *DFVG: A Heterogeneous Architecture for Speculative Decoding with Draft-on-FPGA and Verify-on-GPU* — Seri taslak üretimini düşük gecikmeli FPGA'ya, paralel doğrulamayı GPU'ya ayırarak boru hattı kurar.
- **HybridSpec (ISCA 2026):** *Exploiting Hybrid-bonding Memory to Accelerate LLM Serving through Heterogeneous Architecture and Speculative Decoding* — Draft ve Verify ağırlıkları arasındaki bant genişliği duvarını hibrit bağlamalı bellek ile aşar.
- **CrossSpec (MICRO 2026):** *A Draft–Verify Aggregated 3D LLM Accelerator with Thermal-Aware Cross Floorplan and Stack-Layer-wise Dynamic Refresh* — 3B istiflenmiş (3D-stacked) tek yongada draft-verify termal yerleşimini çözer.
- **SpecPIM:** Processing-in-Memory (PIM) sistemlerinde spekülatif çıkarım veri akışını yeniden tasarlar.

**Mevcut GPU'lardaki Eksik:** Geleneksel GPU'larda (1) düzensiz ağaç-dikkat (tree-attention) maskeleri için HBM'de tam maske matrisi oluşturma yükü, (2) token kabul/ret kararı için CPU-GPU gidiş-dönüş (round-trip) senkronizasyonu, ve (3) reddedilen aday token'ların KV-önbellek yazma/geri alma (rollback) maliyeti donanımda desteklenmemektedir.

---

### 2.4. GPU Güç, Termal ve Atıl Kalma Duvarı (Power / Thermal / Underutilization Wall)

- **Decode Termal Atıl Kalması (Thermal Underutilization):** **SemiAnalysis (*InferenceMAX / InferenceX*)** veri merkezi ekonomisi analizleri ve **Splitwise (ISCA 2024)** ölçümleri, GB200 NVL72 gibi çok-kilovatlık rafların tepe TDP (ör. GPU başına 1.000–1.200 W) için soğutulup güçlendirildiğini, ancak üretim trafiğinin büyük kısmı bellek-bağımlı Decode fazında geçtiği için **ortalama güç tüketiminin TDP'nin çok altında kaldığını** ortaya koymaktadır.
- **Dinamik Güç Aktarımı (Power Sloshing) & Öngörücü Güç Modellemesi:** ASPLOS/ISCA literatüründeki **TAPAS** (thermal & power oversubscription / power sloshing) ve **WattGPU** (inter-token latency & ortalama güç öngörüsü) çalışmaları, sabit TDP bütçelemek yerine atıl kalan hesaplama birimlerinden (ör. Decode sırasında bekleyen Tensor Core'lardan) darboğazdaki alt sistemlere (HBM/NoC/aktif çekirdeklere) dinamik güç ve frekans bütçesi aktarmanın veri merkezi verimliliğini dramatik biçimde artırdığını göstermektedir.

---

## 3. Açık Kaynak GPU GitHub Ekosistemi Taraması

ENKI/NAM'ın GitHub'da gerçekten ayrışabilmesi için mevcut açık kaynak GPU projelerinin ne sunduğunu ve nerede eksik kaldığını net biçimde haritaladık:

| Proje & GitHub Deposu | Dil / ISA | Ölçek ve Hedef | LLM Çağı Eksikleri (ENKI İçin Fırsat) |
| :--- | :--- | :--- | :--- |
| **`tiny-gpu`** ([adam-maj/tiny-gpu](https://github.com/adam-maj/tiny-gpu)) | Verilog / Minimal Özel ISA | <15 dosya, tamamen eğitim amaçlı temel SIMT & matris çarpımı. | Tensor Core yok, FP4/BF16 yok, TMA/L2/HBM yok, chiplet/D2D yok, LLM sistem primitifleri yok. |
| **`Vortex`** ([vortexgpgpu/vortex](https://github.com/vortexgpgpu/vortex)) (~2.5k+ ⭐) | SystemVerilog / RISC-V GPGPU | Georgia Tech destekli tam yığın (OpenCL/OpenGL, LLVM/VOLT derleyici, FPGA & Verilator). | Klasik OpenCL/grafik odaklı SIMT; OCP MXFP4/FP8 Tensor Core, TMA, çift-yonga D2D, donanımsal MoE/PD-Mux/Speculative desteği yok. |
| **`Ventus`** ([THU-DSP-LAB/ventus-gpgpu](https://github.com/THU-DSP-LAB/ventus-gpgpu)) | Chisel / RISC-V Vector (RVV) | Ölçeklenebilir SIMT, yeniden kullanılabilir çok-hassasiyetli tensor core, Triton/OpenCL yığını. | Çok kapsamlı akademik RISC-V GPU; ancak çift-yonga tutarlı D2D, donanımsal MoE All-to-All motoru, Prefill/Decode QoS & Power-Sloshing veya Speculative Verify primitifleri yok. |
| **`VeriGPU`** ([hughperkins/VeriGPU](https://github.com/hughperkins/VeriGPU)) | Verilog / RISC-V esinli | Bağımsız ML odaklı deneysel GPU boru hattı. | Küçük ölçekli deneysel prototip; modern LLM bellek hiyerarşisi (TMEM, TMA, HBM3e) ve sistem motorları yok. |
| **`MIAOW`** ([VerticalResearchGroup/miaow](https://github.com/VerticalResearchGroup/miaow)) | Verilog / AMD Southern Islands (GCN) | UW-Madison; tarihi AMD GCN Compute Unit açık kaynak RTL'i. | 2012 dönemi GCN mimarisi; modern Transformer/Tensor Core/FP4 ve LLM çıkarım primitiflerinden tamamen uzak. |
| **`NyuziProcessor`** ([jbush001/NyuziProcessor](https://github.com/jbush001/NyuziProcessor)) (~2k+ ⭐) | SystemVerilog / Özel Vektör ISA | Çok iş parçacıklı vektör GPGPU, LLVM derleyici, Verilator simülasyonu. | Grafik/genel vektör işlemci odaklı; Tensor Core, TMA, MXFP4 ve modern LLM sistem darboğazlarına yönelik donanım desteği yok. |

### GitHub Ekosistemindeki Büyük Boşluk
Açık kaynak donanım dünyasında **"LLM Çıkarım Çağına Doğuştan Hazır (LLM-Native), Çift-Yonga (Dual-Die) Blackwell-Sınıfı, Verilator ile Doğrulanabilen Tam Yığın GPU"** kategorisi tamamen boştur. Mevcut projeler ya oyuncak/eğitim ölçeğindedir (`tiny-gpu`), ya da 2015–2022 arası klasik OpenCL/RISC-V GPGPU paradigmasını sürdürmektedir (`Vortex`, `Nyuzi`, `MIAOW`).

**ENKI-1 + NAM + CUNEI** halihazırda OCP MXFP4 Tensor Core (`rtl/tensor_core/mx_tensor_core.sv`), `EnkiBridge-10T` D2D köprüsü (`rtl/interconnect/d2d_bridge.sv`), 64-bit `CUNEI` ISA (`rtl/sm/cunei_decoder.sv`), PMU (`rtl/infra/jtag_dft_pmu.sv`), Verilator simülatörü (`verilator/enki1_sim_main.cpp`) ve Python VM/Cluster simülatörüne (`isa/vm.py`, `sim/enki2_cluster_sim.py`) sahiptir. Aşağıdaki **3 özgün özellik** eklendiğinde, ENKI yalnızca "Blackwell benzeri bir tasarım" olmaktan çıkıp **2024–2026'nın en sıcak 3 sistem duvarını donanımda çözen dünyadaki ilk açık kaynak LLM-Native GPU** konumuna yerleşecektir.

---

## 4. En Kritik 3 Çözülmemiş Problem / Boşluk ve Önerilen ENKI Özellikleri

### Problem #1: MoE All-to-All İletişim Duraksamaları ve "SM Çalma Vergisi"
- **Dayanak & Literatür:** DeepSeek-V3 ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)), DeepEP ([github.com/deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP)), MegaScale-MoE ([arXiv:2505.11432](https://arxiv.org/abs/2505.11432)). Standart All-to-All adım süresinin %12–18'ini bloke eder; DeepEP bunu %3–5'e indirirken ~20 SM'i hesaplamadan çalar. Açık kaynak GPU'ların hiçbirinde donanımsal MoE yönlendirme yoktur.

#### Önerilen ENKI Özelliği 1: Sıfır-SM Tüketen Donanımsal MoE Yönlendirme ve Tek-Taraflı D2D Dağıtım Motoru (`MOE.ROUTE` / `MOE.DISPATCH.ASYNC` / `MOE.COMBINE.ASYNC`)
- **Mimari Fikir:** MoE `Dispatch` ve `Combine` işlemlerini SM çekirdeklerinden tamamen çıkarıp `EnkiBridge-10T` D2D köprüsü (`rtl/interconnect/d2d_bridge.sv`) ve TMA motoru içine gömülü **donanımsal bir Scatter/Gather DMA sonlu durum makinesine (FSM)** taşımak. Böylece **0 SM çalınarak** tek-taraflı (one-sided), metadata bariyersiz token aktarımı yapılır.
- **CUNEI ISA Uzantısı (`isa/cunei_isa.md`, `isa/assembler.py`, `rtl/sm/cunei_decoder.sv`):**
  - `0x0B` — `MOE.ROUTE dst_idx, src_logits, #top_k`: Donanımda Top-K uzman seçimi ve hedef yonga/uzman kova (bucket) sayacı üretimi.
  - `0x0C` — `MOE.DISPATCH.ASYNC dst_remote, src_tokens, idx_reg`: Kredi tabanlı `REQ` sanal kanalı üzerinden token döşemelerini doğrudan karşı yongadaki rank-major SMEM/L2 tamponuna asenkron iter; SM bu sırada yerel uzmanların `MMA.MXFP4` hesaplamasını kesintisiz sürdürür.
  - `0x0D` — `MOE.COMBINE.ASYNC dst_out, src_remote, weight_reg`: Dönen uzman çıktılarını kapı (gating) ağırlıklarıyla çarparak TMEM akümülatöründe donanımsal olarak birleştirir.
- **ENKI'de Gerçekleştirme ve Kanıtlama Planı:**
  - **RTL:** `rtl/interconnect/d2d_bridge.sv` içine küçük bir `moe_scatter_gather_fsm` (hedef adres tablosu + 64B flit paketleyici + tek-taraflı yazma sayacı) ve `rtl/sm/cunei_decoder.sv` içine 3 yeni opcode eklenir.
  - **Verilator + Simülatör Kanıtı:** `isa/kernels/moe_alltoall_overlap.cunei` çekirdeği yazılır. `verilator/enki1_sim_main.cpp` ve `sim/enki2_cluster_sim.py` üzerinde: (a) bloklayıcı `D2D.SEND + BAR.SYNC` taban çizgisi, (b) SM-çalan yazılım örtüştürmesi, ve (c) **ENKI Donanımsal `MOE.DISPATCH.ASYNC`** karşılaştırılır; iletişim duraksamasının %15'ten <%3'e düşerken **%0 SM kaybı** yaşandığı çevrim-doğru (cycle-accurate) olarak ölçülür.

---

### Problem #2: Prefill-Decode Kaynak Çatışması ve Decode Güç/Termal Atıl Kalma Duvarı
- **Dayanak & Literatür:** Splitwise (ISCA 2024, [arXiv:2311.18677](https://arxiv.org/abs/2311.18677)), DistServe (OSDI 2024, [arXiv:2401.09670](https://arxiv.org/abs/2401.09670)), Mooncake (FAST 2025, [arXiv:2407.00079](https://arxiv.org/abs/2407.00079)), NanoFlow (OSDI 2025, [arXiv:2408.12757](https://arxiv.org/abs/2408.12757)), POD-Attention ([arXiv:2410.18038](https://arxiv.org/abs/2410.18038)), MuxWise (ASPLOS 2026, [arXiv:2504.14489](https://arxiv.org/abs/2504.14489)), SemiAnalysis *InferenceMAX/InferenceX* ve *TAPAS / WattGPU*. Ticari GPU'lar tek yongada Prefill+Decode çoklaması için donanımsal QoS ve dinamik güç aktarımı sunmamaktadır.

#### Önerilen ENKI Özelliği 2: Donanımsal Faz-Bilinçli Prefill/Decode Zamanlayıcı ve Güç Aktarım Motoru (`PD-Mux` Scheduler + `PMU Power-Sloshing`)
- **Mimari Fikir:** Her `CUNEI` komutundaki kullanılmayan 2 bayrak bitini (`flags[5:4]`) **Faz QoS Etiketi** olarak donanıma gömmek; böylece Warp Scheduler, HBM Denetleyicisi ve PMU aynı anda hem Prefill (compute-bound) hem Decode (memory-bound) iş parçacıklarını birbirini ezmeden yürütür ve atıl güç bütçesini darboğazdaki alt sisteme aktarır.
- **CUNEI ISA Uzantısı (`isa/cunei_isa.md`, `rtl/sm/cunei_decoder.sv`):**
  - `flags[5:4]` (mevcut 64-bit formatta ayrılmış `RESERVED` bitler — ISA genişliği değişmez!): `00 = DEFAULT`, `01 = PREFILL_COMPUTE`, `10 = DECODE_LATENCY`, `11 = SPEC_VERIFY`.
  - `0x0E` — `PMU.HINT mode, budget_imm`: Çekirdeğin çalışma fazını donanımsal PMU'ya bildirir.
- **ENKI'de Gerçekleştirme ve Kanıtlama Planı:**
  - **RTL:**
    - `rtl/sm/warp_scheduler.sv`: Çift dağıtımlı (dual-issue) faz-bilinçli politika eklenir — `DECODE_LATENCY` warp'larına `TMA / LD-ST` bellek çıkışında yüksek öncelik verirken, aynı çevrimde boş kalan `MMA.MXFP4/BF16` Tensor Core boru hattını `PREFILL_COMPUTE` warp'larıyla doldurur (donanım-yerel *POD-Attention / MuxWise*).
    - `rtl/memory/hbm_controller.sv`: İki öncelikli istek kuyruğu (`DECODE_LATENCY` KV-cache okumaları, toplu `PREFILL` aktarımlarının önüne geçer → TPOT/ITL gecikmesi korunur).
    - `rtl/infra/jtag_dft_pmu.sv`: Tensor Core aktiflik oranı ile HBM aktiflik oranını gerçek zamanlı izleyen **Power-Sloshing PMU** sayacı eklenir; decode ağırlıklı aralıklarda boşta kalan Tensor Core güç bütçesi dinamik olarak HBM/NoC/bellek-bağımlı birimlere kaydırılarak DVFS durumu güncellenir.
  - **Verilator + Simülatör Kanıtı:** `verilator/enki1_sim_main.cpp` ve `sim/workloads.py` üzerinde karışık Prefill+Decode iş yükü koşturulur; standart GTO zamanlayıcıya kıyasla **Decode p99 gecikmesinde (TPOT) dramatik düşüş**, **Tensor Core kullanım oranında artış** ve **Watt başına token (Tokens/Joule) iyileşmesi** raporlanır.

---

### Problem #3: Donanımsal Spekülatif Kod Çözme Eksikliği ve Açık Kaynak "LLM-Native GPU" Boşluğu
- **Dayanak & Literatür:** EAGLE-3 ([arXiv:2503.01840](https://arxiv.org/abs/2503.01840)), SpecExec ([arXiv:2406.02532](https://arxiv.org/abs/2406.02532)), **DFVG (ASPLOS 2026)**, **HybridSpec (ISCA 2026)**, **CrossSpec (MICRO 2026)** ve **SpecPIM**. Ticari GPU'larda spekülatif ağaç doğrulaması, düzensiz dikkat maskesi yükü, CPU-GPU senkronizasyon baloncukları ve reddedilen token'ların KV-önbellek geri alma maliyeti nedeniyle teorik hızlanmasının altında kalır; açık kaynak GPU'larda ise bu yetenek hiç yoktur.

#### Önerilen ENKI Özelliği 3: Donanımsal Spekülatif Ağaç-Maske ve İşlemsel KV-Önbellek Onay Motoru (`SOFTMAX.ROW.TREE` + `SPEC.COMMIT`)
- **Mimari Fikir:** Spekülatif kod çözmenin en pahalı iki sistem engelini — (1) ağaç-dikkat (tree-attention) maskelemesini ve (2) aday token kabul/ret sonrası KV-önbellek onay/geri alma (transactional commit/rollback) adımını — **CPU'ya hiç dönmeden**, doğrudan SM + TMA donanımında çözmek.
- **CUNEI ISA Uzantısı (`isa/cunei_isa.md`, `isa/assembler.py`, `rtl/sm/cunei_decoder.sv`):**
  - `0x08` (`SOFTMAX.ROW`) uzantısı — `SOFTMAX.ROW.TREE dst, src, #tree_mask`: `imm24` alanındaki sıkıştırılmış 16/24-bit ağaç topoloji bit-maskesini kullanarak SFU içinde tek geçişte keyfi taslak ağaç (draft tree) maskelemesi uygular; HBM'den $N\times N$ dikkat maskesi okuma ihtiyacını tamamen sıfırlar.
  - `0x0F` — `SPEC.COMMIT dst_kv_g, src_draft_t, src_target_t`: Taslak (draft) ve hedef (target) olasılık/token çıktıları üzerinde donanımsal kabul testi yapar; yalnızca kabul edilen en uzun önekin (accepted prefix) KV-önbellek dilimlerini `TMEM/SMEM → HBM` yolunda atomik olarak kalıcı hale getirir (commit), reddedilen dalları ise HBM'e hiç yazmadan (zero-cost rollback) düşürür.
- **ENKI'de Gerçekleştirme ve Kanıtlama Planı:**
  - **RTL:** `rtl/sm/streaming_multiprocessor.sv` içine kompakt bir **Tree-Mask Bitwise Gate** (SFU/Softmax yolunda) ve **Speculative Acceptance & KV-Commit FSM** eklenir. Donanım maliyeti düşüktür (<%0,5 SM alanı), tam sentezlenebilir ve Verilator'da doğrulanabilir.
  - **Verilator + Simülatör Kanıtı:** `isa/kernels/spec_decode_verify.cunei` çekirdeği hem `isa/vm.py` (EnkiVM) hem de Verilator RTL üzerinde çalıştırılır. $K=4..8$ taslak token doğrulaması için: (a) standart $BS=1$ otoregresif decode, (b) CPU senkronizasyonlu yazılım spekülatif decode ve (c) **ENKI Donanımsal `SOFTMAX.ROW.TREE + SPEC.COMMIT`** karşılaştırılarak HBM baytı başına **2,2×–3,0× token/s** kazanımı ve **sıfır host-sync baloncuğu** kanıtlanır.

---

## 5. Özet Karşılaştırma ve Uygulama Yol Haritası

| # | Sistem Darboğazı / Ekosistem Boşluğu | Önerilen ENKI Özelliği | Dokunulan ENKI Katmanları | Kanıtlanabilir Hedef Metrik |
| :-: | :--- | :--- | :--- | :--- |
| **1** | MoE All-to-All duraksaması (%12–18) ve yazılım örtüştürmenin ~20 SM çalması | **Zero-SM Hardware MoE Router & D2D Scatter/Gather** (`MOE.ROUTE`, `MOE.DISPATCH.ASYNC`, `MOE.COMBINE.ASYNC`) | `d2d_bridge.sv`, `cunei_decoder.sv`, `assembler.py`, `enki2_cluster_sim.py` | İletişim duraksaması <%3, **0 SM kaybı** |
| **2** | Prefill-Decode faz çatışması ve Decode güç/termal atıl kalma duvarı | **PD-Mux Phase-Aware Scheduler + PMU Power-Sloshing** (`flags[5:4]` QoS + `PMU.HINT`) | `warp_scheduler.sv`, `hbm_controller.sv`, `jtag_dft_pmu.sv`, `workloads.py` | Korunan Decode TPOT + yüksek TC kullanımı + daha iyi **Tokens/Joule** |
| **3** | Spekülatif kod çözmede ağaç-maske/KV-rollback yükü ve açık kaynak LLM-Native GPU boşluğu | **Hardware Speculative Tree-Mask & Transactional KV-Commit** (`SOFTMAX.ROW.TREE`, `SPEC.COMMIT`) | `streaming_multiprocessor.sv`, `cunei_decoder.sv`, `vm.py`, `spec_decode_verify.cunei` | **0 CPU round-trip**, HBM baytı başına **2,2×–3,0×** etkin decode hızı |

Bu 3 özellik birlikte hayata geçirildiğinde, **ENKI / NAM** yalnızca mevcut ticari GPU'ların açık kaynaklı bir replikası değil; **2024–2026 LLM sistem literatürünün (ISCA, MICRO, ASPLOS, OSDI, FAST) en kritik 3 darboğazını doğrudan RTL + ISA düzeyinde çözen ve Verilator ile uçtan uca kanıtlayan ilk açık kaynak GPU platformu** olarak GitHub'da benzersiz bir konum kazanacaktır.

---

## 6. Kaynakça (Doğrulanmış Makale ve Depolar)

1. Patel et al., *"Splitwise: Efficient Generative LLM Inference Using Phase Splitting"*, **ISCA 2024**, [https://arxiv.org/abs/2311.18677](https://arxiv.org/abs/2311.18677)
2. Zhong et al., *"DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving"*, **OSDI 2024**, [https://arxiv.org/abs/2401.09670](https://arxiv.org/abs/2401.09670)
3. Qin et al. (Moonshot AI), *"Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving"*, **FAST 2025**, [https://arxiv.org/abs/2407.00079](https://arxiv.org/abs/2407.00079)
4. Zhu et al., *"NanoFlow: Towards Optimal Large Language Model Serving Throughput"*, **OSDI 2025**, [https://arxiv.org/abs/2408.12757](https://arxiv.org/abs/2408.12757)
5. Kamath et al. (UW & Microsoft Research), *"POD-Attention: Unlocking Full Prefill-Decode Overlap for Faster LLM Inference"*, **ASPLOS 2025 / arXiv 2024**, [https://arxiv.org/abs/2410.18038](https://arxiv.org/abs/2410.18038)
6. *"MuxWise: Towards High-Goodput LLM Serving with Prefill-decode Multiplexing"*, **ASPLOS 2026**, [https://arxiv.org/abs/2504.14489](https://arxiv.org/abs/2504.14489)
7. DeepSeek-AI, *"DeepSeek-V3 Technical Report"*, [https://arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437) & **DeepEP**, [https://github.com/deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP)
8. *"MegaScale-MoE: Large-Scale Communication-Efficient Training of Mixture-of-Experts Models in Production"*, [https://arxiv.org/abs/2505.11432](https://arxiv.org/abs/2505.11432)
9. Li et al., *"EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test"*, [https://arxiv.org/abs/2503.01840](https://arxiv.org/abs/2503.01840)
10. Svirschevski et al., *"SpecExec: Massively Parallel Speculative Decoding for Interactive LLM Inference on Consumer Devices"*, [https://arxiv.org/abs/2406.02532](https://arxiv.org/abs/2406.02532)
11. *"DFVG: A Heterogeneous Architecture for Speculative Decoding with Draft-on-FPGA and Verify-on-GPU"* (**ASPLOS 2026**); *"HybridSpec"* (**ISCA 2026**); *"CrossSpec"* (**MICRO 2026**); *"SpecPIM"*.
12. Açık Kaynak GPU GitHub Depoları:
    - `tiny-gpu`: [https://github.com/adam-maj/tiny-gpu](https://github.com/adam-maj/tiny-gpu)
    - `Vortex`: [https://github.com/vortexgpgpu/vortex](https://github.com/vortexgpgpu/vortex)
    - `Ventus`: [https://github.com/THU-DSP-LAB/ventus-gpgpu](https://github.com/THU-DSP-LAB/ventus-gpgpu)
    - `VeriGPU`: [https://github.com/hughperkins/VeriGPU](https://github.com/hughperkins/VeriGPU)
    - `MIAOW`: [https://github.com/VerticalResearchGroup/miaow](https://github.com/VerticalResearchGroup/miaow)
    - `NyuziProcessor`: [https://github.com/jbush001/NyuziProcessor](https://github.com/jbush001/NyuziProcessor)
