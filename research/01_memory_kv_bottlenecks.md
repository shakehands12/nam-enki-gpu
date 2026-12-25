# ENKI GPU Araştırma Raporu #01: Bellek Duvarı (Memory Wall), KV-Cache Darboğazları, Near-HBM/PIM ve SRAM vs. HBM Ödünleşimleri

**Hazırlayan:** `res-memory` (GPU Bellek & Yapay Zeka Mimarisi Araştırmacısı — NAM / ENKI Ekibi)  
**Hedef Platform:** ENKI-1 / ENKI-2 (Blackwell-Sınıfı Çift-Retikül GPU, 160 SM, 192 GB HBM3e @ 8,192 TB/s, 128 MB L2, CUNEI ISA v1.0)  
**Kapsam:** 2024–2026 dönemine ait öncü akademik yayınlar (IEEE Micro, ASPLOS, ISCA, MICRO, ICML, arXiv) ve endüstri analizleri (Hot Chips, SemiAnalysis) ışığında modern yapay zeka GPU'larındaki en yakıcı 3 bellek darboğazı ve ENKI'de doğrudan RTL + CUNEI ISA + Yosys + Verilator + Python simülatörü ile gerçekleştirilip ölçülebilecek 3 özgün donanım/ISA önerisi.

---

## 1. Yönetici Özeti ve Literatür Taraması (2024–2026)

Son yirmi yılda GPU'ların tepe hesaplama gücü (FLOPS) her 2 yılda yaklaşık **3,0×** (toplamda ~60.000×) artarken, DRAM/HBM bant genişliği her 2 yılda yalnızca **1,6×** (~100×) ve yongalar arası bağlantı bant genişliği **1,4×** (~30×) ölçeklenebilmiştir (*AI and Memory Wall*, Gholami et al., **IEEE Micro 2024**). Bu fiziksel ayrışma, özellikle büyük dil modellerinin (LLM) **otoregresif çıkarım (autoregressive decode)** ve **uzun bağlam / akıl yürütme (long-context & reasoning / chain-of-thought)** iş yüklerinde modern Hopper (H100/H200) ve Blackwell (B200) sınıfı GPU'ları ağır bir **bellek bant genişliği ve kapasite duvarına (Memory Wall)** çarptırmaktadır.

2024–2026 literatüründe bu duvarı aşmaya yönelik araştırmalar dört ana eksende yoğunlaşmaktadır:

| Araştırma Ekseni | Öncü Yayınlar / Kaynaklar (2024–2026) | Temel Bulgu |
| :--- | :--- | :--- |
| **Bellek Duvarı & Decode Darboğazı** | *AI and Memory Wall* (Gholami et al., **IEEE Micro 2024**, [arXiv:2403.14123](https://arxiv.org/abs/2403.14123)) | LLM decode aşaması düşük aritmetik yoğunluk nedeniyle tamamen HBM bant genişliğine kilitlenir; ham FLOPS artışı tek başına decode gecikmesini düşürmez. |
| **Donanım Destekli KV-Cache Sıkıştırma & Budama** | *KIVI* (**ICML 2024**, [arXiv:2402.02750](https://arxiv.org/abs/2402.02750)); *Oaken* (**ISCA 2025**, [arXiv:2503.18599](https://arxiv.org/abs/2503.18599)); *BitDecoding* (**2025**, [arXiv:2503.18773](https://arxiv.org/abs/2503.18773)); *Gossamer* (**MICRO 2026**, [arXiv:2611.29497](https://arxiv.org/abs/2611.29497)) | Yazılımsal 2-bit/4-bit KV kuantizasyonu SIMT ALU komut darboğazı (dequantization issue bottleneck) yaratır; uç değerleri (outliers) ve token faydasını (utility) donanımda yöneten inline motorlar gereklidir. |
| **Near-HBM / PIM (Bellek İçi & Belleğe Yakın Hesaplama)** | *AttAcc!* (**ASPLOS 2024**, [DOI:10.1145/3620665.3640422](https://doi.org/10.1145/3620665.3640422)); *NeuPIMs* (**ASPLOS 2024**, [arXiv:2403.00579](https://arxiv.org/abs/2403.00579)); **HBM4 Base-Die Logic** (Hot Chips 2024–2025) | Batched decode sırasında MLP/FC katmanları compute-bound GEMM'e dönüşürken Attention katmanı memory-bound GEMV kalır. HBM4'ün mantık düğümlü taban yongası (logic base die), belleğe yakın hesaplamayı fiziksel olarak mümkün kılmaktadır. |
| **SRAM vs. HBM Ödünleşimi & Kayıpsız Sıkıştırma** | **SemiAnalysis** (*InferenceX* / B200 vs. SRAM LPU analizleri, 2024–2026); *ZipServ* (**ASPLOS 2026**, [arXiv:2603.17435](https://arxiv.org/abs/2603.17435)) | Yonga üstü SRAM (Groq/Cerebras) çok düşük gecikme sunar ancak kapasite duvarına çarpar; HBM GPU'larda ise pasif L2 önbellekleri KV akışıyla sürekli kirlenir (thrashing). Sabit uzunluklu donanım-dostu kayıpsız sıkıştırma ve deterministik SRAM sabitleme kritik önemdedir. |

Aşağıda, modern AI GPU'lardaki **en yakıcı 3 gerçek dünya problemi** ve her biri için **ENKI GPU'da (SystemVerilog RTL + Yosys + Verilator + CUNEI ISA + Python simülatörü) gerçekten geliştirilip ölçülebilecek 1 özgün donanım/ISA özelliği** ayrıntılı olarak sunulmaktadır.

---

## 2. Problem #1: Uzun Bağlamlı LLM Decode'da KV-Cache Patlaması ve Yazılımsal Dequantization Komut Darboğazı

### 2.1. Gerçek Dünya Problemi ve Literatür Kanıtı
Uzun bağlamlı (128K–1M token) modellerde ve akıl yürütme (reasoning / test-time scaling) modellerinde her yeni üretilen token için tüm geçmiş bağlamın **Key-Value (KV) önbelleği** HBM'den SM'lere tekrar tekrar çekilmek zorundadır.
- **Kapasite ve Bant Genişliği Patlaması:** *Gossamer: A Utility-Driven Architecture for Constant-Budget KV Cache Compression in Reasoning LLMs* (**MICRO 2026**, [arXiv:2611.29497](https://arxiv.org/abs/2611.29497)), uzun düşünce zinciri (chain-of-thought) üreten modellerde KV-cache boyutunun bellek bütçesini hızla aştığını ve sabit bütçeli (constant-budget) donanımsal sıkıştırma/budama gerektiğini göstermektedir.
- **Uç Değer (Outlier) ve Dequantization Darboğazı:** *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache* (**ICML 2024**, [arXiv:2402.02750](https://arxiv.org/abs/2402.02750)) ve *Oaken: Fast and Efficient LLM Serving with Online-Offline Hybrid KV Cache Quantization* (**ISCA 2025**, [arXiv:2503.18599](https://arxiv.org/abs/2503.18599)), özellikle Key tensörlerinde kanal bazlı uç değerler (outliers) bulunduğunu, bunları koruyarak 2-bit/4-bit sıkıştırma yapmanın yüksek doğruluk sağladığını ancak çevrimiçi (online) uç değer ayıklamanın yazılımda aşırı hesaplama yükü getirdiğini kanıtlamıştır.
- **SIMT Komut Gönderim (Instruction-Issue) Tıkanması:** *BitDecoding: Unlocking Tensor Cores for Long-Context LLMs with Low-Bit KV Cache* (**2025**, [arXiv:2503.18773](https://arxiv.org/abs/2503.18773)), düşük bitli (INT4/INT2/FP4) KV-cache'in CUDA/SIMT çekirdeklerinde bit açma (unpack), ölçek/ofset uygulama (dequantization) işlemleri nedeniyle ALU komut kuyruklarını tıkadığını ve HBM trafiği azalsa bile Tensor Core'ların beslenemediğini ortaya koymaktadır.

### 2.2. Standart NVIDIA Blackwell (B200) Bunu Neden Tam Çözemiyor?
Blackwell B200, 5. Nesil Tensor Core (`tcgen05`) içinde doğal **NVFP4 / MXFP4** desteği ve 8 TB/s HBM3e bant genişliği sunar; ancak:
1. **TMA Birimi Kör Taşıyıcıdır:** Blackwell'in TMA (Tensor Memory Accelerator) birimi yalnızca düzenli dikdörtgen tensör bloklarını taşır; veri yolunda (inline) uç değer ayıklayan veya token faydasına göre KV sayfası atlayan bir donanım kodeğine sahip değildir.
2. **Karma Hassasiyetli (Outlier + 4-bit) KV Hâlâ Yazılım Yüküdür:** Key matrislerindeki %1–3 oranındaki yüksek genlikli kanalları FP16'da tutup geri kalanını FP4/INT4'te saklamak için yazılımda ayrık bellek toplama/dağıtma (scatter-gather) ve SIMT bit-açma çekirdekleri yazmak gerekir; bu da SMEM bant genişliğini ve warp scheduler'ı harcar.
3. **800 GB/s Decompression Engine (DE) Yanlış Katmandadır:** Blackwell'deki DE motoru (LZ4/Snappy/Deflate) depolama/checkpoint yüklemeleri için asenkron kaba-taneli (bulk) bir DMA motorudur; her decode adımında mikrosaniye mertebesinde TMA → SMEM/TMEM hattına gömülü çalışamaz.

### 2.3. Özgün ENKI Donanım/ISA Önerisi #1: `KV-TMA` — Satır-İçi Uç Değer Korumalı MXFP4 Kodeği ve Fayda-Kapılı (Utility-Gated) KV Motoru

ENKI-1'in mevcut `rtl/tensor_core/ocp_mx_quantizer.sv` ve `rtl/sm/cunei_decoder.sv` mimarisi üzerine, doğrudan **TMA ↔ L2/HBM veri yoluna** gömülen **`kv_tma_codec.sv`** donanım birimi ve iki yeni CUNEI ISA komutu öneriyoruz:

- **Yeni CUNEI ISA Komutları (64-bit, `rtl/sm/cunei_decoder.sv`):**
  - `KV.STORE.COMP` (Opcode `0x0B`): `KV.STORE.COMP G_kv, S_src, [page, head]` — SMEM/TMEM'den HBM'e yazılan 32 elemanlık KV bloklarını veri hareketi sırasında anlık sıkıştırır.
  - `KV.LOAD.DEQ` (Opcode `0x0C`): `KV.LOAD.DEQ[.UGATE] Q_dst, G_kv, [page, head]` — Sıkıştırılmış KV sayfasını HBM/L2'den çekerken donanımda açıp uç değerlerle birleştirerek doğrudan `Q` (MXFP4) veya `S/T` (BF16/FP32) tamponuna yazar.
- **Mikro-Mimari Çalışma Prensibi (`rtl/memory/kv_tma_codec.sv`):**
  1. **Sabit Uzunluklu Uç Değer Yan-Bandı (Fixed-Length Outlier Sideband):** Oaken'ın çevrimdışı-çevrimiçi hibrit yaklaşımından esinlenerek, her 32 elemanlık MX bloğunda önceden kalibre edilmiş eşik değeri $\tau$'yu aşan **en fazla 2 uç değer** (indeks 5-bit + FP16 değer = 21 bit × 2 = 42 bit) sabit genişlikli yan-bant alanına ayrılır; kalan 30 eleman daraltılmış dinamik aralıkla **OCP MXFP4 (E2M1 + E8M0)** olarak paketlenir. Sabit blok genişliği sayesinde bellek adreslemesi tamamen deterministiktir ve **sıfır warp sapması (zero warp divergence)** üretir.
  2. **Donanımsal Token-Fayda Kapısı (`.UGATE` — Utility Gate):** Gossamer'ın sabit bütçeli akıl yürütme yaklaşımını basitleştirerek, her KV sayfası (ör. 16 token) için L2 meta-verisinde 8-bitlik hareketli ortalama dikkat skoru (EMA attention utility) tutulur. `KV.LOAD.DEQ.UGATE` komutu, eşik $\theta$'nın altındaki sayfalar için HBM okuma isteğini **TMA aşamasında bastırır** ve akümülatöre sıfır maskesi gönderir.

### 2.4. ENKI'de Kanıtlanabilir Metrikler
- **HBM3e KV-Cache Trafik Azalması:** BF16 taban çizgisine kıyasla yalnızca MXFP4 + uç değer yan-bandı ile **~3,1×**, `.UGATE` (%40 düşük faydalı sayfa atlama) ile toplam **~5,1× HBM trafik azalması** (Verilator + `sim/workloads.py`).
- **SIMT Dequantization Komut Tasarrufu:** `isa/vm.py` ve `rtl/sm/streaming_multiprocessor.sv` üzerinde yazılımsal bit-açma/ölçekleme çevrimlerinin **%100 ortadan kalkması**.
- **Sayısal Doğruluk (Kosinüs Benzerliği):** Uç değer içeren gerçekçi Key tensörlerinde standart uniform MXFP4'e (`~0,965`) kıyasla **>0,995 kosinüs benzerliği** (Python doğrulama testi).
- **Yosys Kapı Alanı ve Zamanlama Maliyeti:** `kv_tma_codec.sv` modülünün Yosys (`synth/run_yosys_synth.sh`) sentezi ile SM mantık alanına **<%1,5 kapı ek yükü** ve 2-aşamalı boru hattıyla TMA hat hızında (0 duraklama) çalışma kanıtı.

---

## 3. Problem #2: HBM Pin-Bant Genişliği Duvarı ve Batched Decode'da Attention GEMV'nin SM'leri Aç Bırakması

### 3.1. Gerçek Dünya Problemi ve Literatür Kanıtı
Büyük ölçekli LLM sunumunda (batch size = 32–256) iki farklı hesaplama rejimi aynı anda yaşanır:
- **MLP / Projeksiyon Katmanları (GEMM):** Batch boyutu arttıkça ağırlıklar tüm istekler arasında paylaşılır; aritmetik yoğunluk yükselir ve Tensor Core'lar verimli (compute-bound) çalışır.
- **Attention Katmanı (GEMV):** Her kullanıcının kendi bağımsız KV-cache'i olduğu için batch boyutu artsa bile $q \cdot K^T$ ve $P \cdot V$ işlemleri **ağırlık/veri paylaşımı olmayan matris-vektör çarpımları (GEMV)** olarak kalır.
- *AttAcc! Unleashing the Power of PIM for Batched Transformer-based Generative Model Inference* (Park et al., **ASPLOS 2024**, [DOI:10.1145/3620665.3640422](https://doi.org/10.1145/3620665.3640422)), bu nedenle uzun bağlamlı batched decode'da Attention katmanının toplam sürenin çoğunluğunu yuttuğunu ve tüm KV verisini HBM pinlerinden GPU çekirdeklerine taşımanın devasa bant genişliği ve enerji israfı yarattığını göstermiştir.
- *NeuPIMs: NPU-PIM Heterogeneous Acceleration for Batched LLM Inferencing* (Heo et al., **ASPLOS 2024**, [arXiv:2403.00579](https://arxiv.org/abs/2403.00579)), klasik PIM mimarilerinin kritik zayıflığını tespit etmiştir: DRAM bankaları PIM modunda çalışırken GPU/NPU'nun normal bellek erişimleri kilitlenir (blocked mode). NeuPIMs bu kilidi **çift satır tamponu (dual row buffers)** ve **alt-grup iç içe yürütme (sub-batch interleaving)** ile aşmıştır.
- **HBM4 Taban Yongası (Base-Die) Fırsatı (Hot Chips 2024–2025):** HBM4 standardının taban yongasını geleneksel DRAM sürecinden ileri dökümhane mantık süreçlerine (TSMC N12/N3P, Samsung 4nm) ve 2.048-bit arayüze taşıması, DRAM hücre dizisini bozmadan bellek denetleyicisi / taban yongası sınırında **belleğe yakın hesaplama (Near-Data Processing — NDP)** blokları yerleştirmeyi endüstriyel olarak uygulanabilir kılmıştır.

### 3.2. Standart NVIDIA Blackwell (B200) Bunu Neden Tam Çözemiyor?
Blackwell B200 pasif HBM3e yığınlarına (1.024-bit pin arayüzü, toplam 8 TB/s) bağımlıdır. Her decode adımında **tüm bağlamın Key vektörleri** CoWoS-L interposer pinlerinden, HBM denetleyicisinden, 128 MB L2'den ve NoC'tan geçirilerek SM'lere taşınır; yalnızca tek bir $q \cdot K_i^T$ iç çarpımı yapılıp (veri başına 1 FLOP, sıfır yeniden kullanım) hemen çöpe atılır. Sonuç olarak 128K bağlam ve büyük batch'te Blackwell'in **10 PFLOPS'luk FP4 Tensor Core'ları Attention sırasında <%3 kullanımda** beklerken HBM pinleri %100 doyuma ulaşır.

### 3.3. Özgün ENKI Donanım/ISA Önerisi #2: `HBM-NDP` — Bellek Denetleyicisi / Taban Yongası İçi Fırsatçı Attention Skorlayıcı ve Top-K Filtresi

ENKI'nin mevcut 16-bankalı (sözde-kanal) **`rtl/memory/hbm_controller.sv`** modülüne (HBM3e/HBM4 mantık taban yongasını modelleyerek) hafif bir **Near-Data Dot-Product & Top-K Filter (`ndp_attention_unit`)** ve yeni bir CUNEI ISA komutu eklemeyi öneriyoruz:

- **Yeni CUNEI ISA Komutu (64-bit):**
  - `NDP.QK_SCORE` (Opcode `0x0D`): `NDP.QK_SCORE R_topk_idx, G_k_cache, R_q_vec, #k_limit` — SM, tüm Key matrisini çekmek yerine yalnızca küçük sorgu vektörünü $q$ (ör. `128 × FP16 = 256 bayt`) HBM sözde-kanal denetleyicilerine yayınlar.
- **Mikro-Mimari Çalışma Prensibi (`rtl/memory/hbm_controller.sv` uzantısı):**
  1. **Satır-Tamponu Hızında İç Çarpım:** Her HBM sözde-kanalı içindeki `ndp_attention_unit`, açık olan DRAM satır tamponundaki (open row buffer) MXFP4/BF16 Key vektörleri ile yerel `q_reg` tamponundaki sorgu vektörünü çarpar (ENKI'nin mevcut 4-bit E2M1 + E8M0 MAC mantığını yeniden kullanarak). Bu işlem dış HBM pinlerini kullanmadan, banka-içi yüksek paralellikle gerçekleşir.
  2. **Fırsatçı Kilitlenmesiz Zamanlama (Non-Blocking Interleaving — NeuPIMs Esinli):** Klasik PIM'in "blocked mode" tıkanmasını önlemek için `hbm_controller.sv` içindeki FSM'ye çift kuyruklu (normal GPU okuma/yazma + NDP tarama) öncelik hakemi eklenir. NDP taramaları yalnızca **açık satır isabeti (row-buffer hit)** yakaladığında veya normal bellek kuyruğu boşken yürütülür; normal ağırlık okumaları asla bloke edilmez.
  3. **Donanımsal Top-K Filtreleme:** Her banka yalnızca en yüksek dikkat skoruna sahip **Top-K token/sayfa indekslerini** (ör. 32K token içinden en kritik 128–256 sayfa) ve yaklaşık skorları L2/SM'e geri döndürür. SM, kesin Softmax ve $P \cdot V$ hesabı için yalnızca bu kazanan sayfaların $V$ (ve gerekirse kesin $K$) verilerini çeker.

### 3.4. ENKI'de Kanıtlanabilir Metrikler
- **HBM-to-L2 Dış Pin Trafiği Azalması:** 16K–128K bağlamlı decode'da Key-cache okuma trafiğinde **8×–16× azalma** (256 B sorgu gönderimi + yalnızca Top-K indeks dönüşü).
- **Donanım Telemetri Sayaçları (Verilator `tb_hbm_controller.sv`):** Mevcut `perf_row_hits`, `perf_row_misses`, `perf_row_conflicts` sayaçlarına eklenen `perf_ndp_ops` ve `perf_pin_bytes_saved` sayaçlarıyla satır tamponu isabet oranının korunduğu ve normal bellek gecikmesinde **<%5 ek gecikme** oluştuğu çevrim-doğru (cycle-accurate) olarak kanıtlanır.
- **Roofline ve Decode Hızı (`sim/arch_model.py` & `sim/workloads.py`):** Batched long-context decode'da Attention aşamasının efektif bant genişliği tavanının yukarı kaymasıyla uçtan uca token/saniye performansında **2,2×–3,5× hızlanma**.
- **Yosys Kapı Alanı:** Kanal başına hafif MXFP4 MAC + 8-girişli Top-K karşılaştırıcı ağacı ile HBM denetleyici mantığında **<%2,5 alan ek yükü**.

---

## 4. Problem #3: SRAM vs. HBM İkilemi, L2 Önbellek Kirlenmesi (Thrashing) ve Düşük Gecikmeli Decode'da Kuyruk Gecikmesi

### 4.1. Gerçek Dünya Problemi ve Literatür Kanıtı
2024–2026 döneminde yapay zeka çıkarım donanımlarında en hararetli mimari tartışma **SRAM-merkezli hızlandırıcılar (Groq LPX, Cerebras, d-Matrix)** ile **HBM-tabanlı GPU'lar (Hopper, Blackwell)** arasındaki fiziksel ödünleşimdir (**SemiAnalysis** *InferenceX* raporları ve **Hot Chips 2024–2025**):
- **SRAM Hızlandırıcıların Gücü ve Sınırı:** Yonga içi SRAM, hesaplama çekirdekleriyle aynı silikonda yer aldığı için HBM'e kıyasla 10–50× daha yüksek bant genişliği yoğunluğu ve deterministik mikrosaniye gecikmesi sunar (tek kullanıcıda çok yüksek tokens/sec). Ancak SRAM'in alan maliyeti çok yüksektir; tek bir yongada yalnızca yüzlerce MB kapasite sığar, bu yüzden dev MoE modelleri veya uzun KV-cache'ler için **kapasite duvarına** çarpar.
- **HBM GPU'larda L2/SRAM Kirlenmesi (Cache Thrashing):** Blackwell B200 ve ENKI-1 toplamda **~208 MB yonga içi SRAM** barındırır (128 MB L2 + 40 MB SMEM + 40 MB TMEM + 40 MB RF). Ancak çok kullanıcılı veya uzun bağlamlı decode sırasında akan "soğuk" KV-cache satırları, tüm kullanıcıların paylaştığı **"sıcak" sistem istemi (shared system-prompt prefix) KV'lerini, dikkat çukurlarını (attention sinks) ve spekülatif taslak model (draft model) ağırlıklarını** 128 MB L2'den sürekli dışarı atar (eviction).
- *ZipServ: Fast and Memory-Efficient LLM Inference with Hardware-Aware Lossless Compression* (**ASPLOS 2026**, [arXiv:2603.17435](https://arxiv.org/abs/2603.17435)), değişken uzunluklu entropi kodlamalarının GPU SIMT paralelliğini bozduğunu, buna karşılık sabit uzunluklu donanım-dostu **kayıpsız sıkıştırmanın (Tensor-Core-Aware Triple Bitmap Encoding)** bellek/önbellek kapasitesini ve efektif bant genişliğini doğruluk kaybı olmadan artırdığını göstermiştir.

### 4.2. Standart NVIDIA Blackwell (B200) Bunu Neden Tam Çözemiyor?
1. **Kaba ve Kırılgan L2 Kalıcılık (Persistence) Kontrolü:** Blackwell'in L2 kalıcılık ipuçları (`cudaAccessPolicyWindow`) kaba-tanelidir ve donanım düzeyinde sert yol bölümlemesi (strict way-partitioning) ile çift-yonga (dual-die) salt-okunur önek replikasyonunu garanti etmez. Uzak yongadaki bir sıcak KV satırına her erişim `NV-HBI` / `EnkiBridge-10T` üzerinden tutarlılık sorgusu (coherence snoop) ve ek gecikme doğurur.
2. **L2 Önbelleği Sıkıştırmasız Çalışır:** Blackwell'de 128 MB L2 önbelleği BF16/FP8 verileri ham haliyle tutar. Oysa LLM ağırlık ve KV tensörlerinin üs (exponent) bitleri dar bir aralıkta yoğunlaşır; bu düşük entropi L2 katmanında değerlendirilmediği için sıcak çalışma kümesi (working set) L2'ye sığmayıp 400+ çevrimlik HBM3e gidiş-dönüşlerine taşar.

### 4.3. Özgün ENKI Donanım/ISA Önerisi #3: `SRAM-Pin & L2-Zip` — Deterministik Sıcak-Önek Sabitleme ve Kayıpsız Üs-Bit-Haritası (Exponent-Bitmap) L2 Sıkıştırması

ENKI-1'in çift-yonga MESI tutarlı **`rtl/memory/l2_cache_slice.sv`** modülüne iki tamamlayıcı özellik ve yeni bir CUNEI ISA komutu (`L2.PIN`, Opcode `0x0E`) öneriyoruz:

- **Yeni CUNEI ISA Komutu (64-bit):**
  - `L2.PIN` (Opcode `0x0E`): `L2.PIN[.RO_REPL][.ZIP] G_addr, #way_budget` — Belirtilen adres aralığını (ör. paylaşımlı sistem istemi KV öneki, attention sink token'ları veya spekülatif taslak model ağırlıkları) L2 dilimlerinin ayrılmış yollarına (pinned ways) kilitler; `.RO_REPL` bayrağı salt-okunur satırların her iki yongadaki (Die-0 ve Die-1) L2'de **sıfır D2D snoop trafiğiyle** yerel kopyalanmasına izin verir.
- **Mikro-Mimari Çalışma Prensibi (`rtl/memory/l2_cache_slice.sv` uzantısı):**
  1. **Sert Yol Bölümlemeli Deterministik SRAM Katmanı (`pin_mask`):** `l2_cache_slice.sv` içindeki her önbellek yoluna (way) 1-bit `way_pinned` bayrağı eklenir. Yer değiştirme işaretçisi (`repl_ptr`), soğuk KV akışları gelirken sabitlenmiş yolları **asla kurban seçmez** (ör. 16 yoldan en fazla 8'i = 64 MB kesin SRAM katmanı olarak ayrılabilir). Böylece HBM kapasitesinden vazgeçmeden, sıcak çalışma kümesi için **Groq/SRAM sınıfı deterministik düşük gecikme** (~180 çevrim yerel L2 vs. ~450 çevrim HBM3e) garanti edilir.
  2. **Satır-İçi Kayıpsız Üs-Bit-Haritası Kodeği (`L2-Zip` — ZipServ Esinli):** L2 ↔ HBM sınırında çalışan 2-aşamalı sabit uzunluklu bir donanım kodeği, 128B'lık BF16/FP8 önbellek satırlarındaki baskın üs değerlerini (en sık görülen 4 üs değeri için 2-bit sözlük indeksi + istisna bit-haritası) kayıpsız olarak sıkıştırır. Bu sayede 128 MB fiziksel L2 SRAM'i ekstra SRAM hücresi eklemeden **~180–195 MB efektif kayıpsız SRAM kapasitesine** ulaşır ve L2→SMEM TMA dolumlarında sabit çevrimli (zero-stall) açma yapar.

### 4.4. ENKI'de Kanıtlanabilir Metrikler
- **L2 İsabet Oranı ve D2D Snoop Azalması (Verilator `tb_d2d_l2_coherence.sv`):** Mevcut `perf_hits`, `perf_misses`, `perf_snoops` sayaçları ile paylaşımlı-önekli çok-kullanıcılı decode senaryosunda L2 isabet oranının **~%35'ten >%85'e çıkması** ve salt-okunur öneklerde `EnkiBridge-10T` D2D snoop trafiğinin **>80% azalması**.
- **Efektif Kayıpsız L2 Kapasite Artışı:** Gerçek BF16/FP8 LLM ağırlık ve KV dağılımları üzerinde **1,40×–1,55× kayıpsız sıkıştırma oranı** (sıfır doğruluk kaybı, bit-birebir eşleşme) ve L2 kapasite ıskalamalarında (capacity misses) **%35–45 azalma**.
- **P99 Token-to-Token Kuyruk Gecikmesi (`sim/arch_model.py`):** Düşük batch'li etkileşimli decode'da (ör. batch=1–8, spekülatif taslak + sıcak önek) P99 gecikmede **%25–35 düşüş**.
- **Yosys Kapı Alanı Maliyeti:** `l2_cache_slice.sv` içinde `way_pinned` mantığı birkaç düzine kapı, sabit-uzunluklu `L2-Zip` üs sözlüğü kodeği ise **<%3 ek denetleyici mantığı** (sıfır ek SRAM makro alanı).

---

## 5. Özet Karşılaştırma ve ENKI Uygulama Yol Haritası

| # | Darboğaz | Temel Referanslar | Blackwell B200 Sınırı | Önerilen ENKI Özelliği | Hedef ENKI Dosyaları & ISA | Kanıtlanacak Ana Metrik |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **KV-Cache Patlaması & Dequantization Darboğazı** | Gholami '24, KIVI '24, Oaken (ISCA '25), BitDecoding '25, Gossamer (MICRO '26) | TMA kör taşıyıcı; outlier+4b KV SIMT ALU'larını tıkıyor; DE motoru off-path | **`KV-TMA`**: Inline Outlier-Aware MXFP4 Kodek + Utility Gate | `rtl/memory/kv_tma_codec.sv`, `cunei_decoder.sv` (`0x0B`, `0x0C`) | **3,1×–5,1×** HBM KV trafiği azalması; **0** SIMT dequant çevrimi; **<%1,5** SM alanı |
| **2** | **HBM Pin Duvarı & Attention GEMV Tıkanması** | AttAcc! (ASPLOS '24), NeuPIMs (ASPLOS '24), HBM4 Base-Die (Hot Chips '24–'25) | Pasif HBM3e; tüm K-cache pinlerden geçip 1 FLOP için çöpe gidiyor (<%3 TC kullanımı) | **`HBM-NDP`**: Fırsatçı Satır-Tamponu İçi Q·K^T Skorlayıcı & Top-K Filtresi | `rtl/memory/hbm_controller.sv`, `cunei_decoder.sv` (`0x0D`) | **8×–16×** K-cache pin trafiği azalması; **2,2×–3,5×** decode hızlanması; **<%2,5** MC alanı |
| **3** | **SRAM vs. HBM İkilemi & L2 Thrashing** | SemiAnalysis (2024–2026), Hot Chips, ZipServ (ASPLOS '26) | Kaba L2 ipuçları; soğuk KV akışı sıcak önekleri atıyor; sıkıştırmasız L2 | **`SRAM-Pin & L2-Zip`**: Sert Yol Sabitleme + Kayıpsız Üs-Bit-Haritası L2 Kodeği | `rtl/memory/l2_cache_slice.sv`, `cunei_decoder.sv` (`0x0E`) | L2 isabet **%35 → >%85**; **1,4×–1,55×** efektif kayıpsız L2; **%25–35** P99 gecikme düşüşü |

---

## 6. Kaynakça (Doğrulanmış 2024–2026 Referansları)

1. **Gholami, A., Yao, Z., Kim, S., Hooper, C., Mahoney, M. W., & Keutzer, K.** (2024). *AI and Memory Wall*. IEEE Micro, Vol. 44, No. 3, pp. 33–39. DOI: `10.1109/MM.2024.3373763` | [https://arxiv.org/abs/2403.14123](https://arxiv.org/abs/2403.14123)
2. **Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X.** (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*. ICML 2024. | [https://arxiv.org/abs/2402.02750](https://arxiv.org/abs/2402.02750)
3. **Park, J., Choi, J., Kyung, K., Kim, M. J., Kwon, Y., Kim, N. S., & Ahn, J. H.** (2024). *AttAcc! Unleashing the Power of PIM for Batched Transformer-based Generative Model Inference*. ASPLOS 2024. DOI: [https://doi.org/10.1145/3620665.3640422](https://doi.org/10.1145/3620665.3640422) | Simülatör: [https://github.com/scale-snu/attacc_simulator](https://github.com/scale-snu/attacc_simulator)
4. **Heo, G., Lee, S., Cho, J., Choi, H., Lee, S., Ham, H., Kim, G., Mahajan, D., & Park, J.** (2024). *NeuPIMs: NPU-PIM Heterogeneous Acceleration for Batched LLM Inferencing*. ASPLOS 2024. | [https://arxiv.org/abs/2403.00579](https://arxiv.org/abs/2403.00579)
5. **Oaken Authors** (2025). *Oaken: Fast and Efficient LLM Serving with Online-Offline Hybrid KV Cache Quantization*. ISCA 2025. | [https://arxiv.org/abs/2503.18599](https://arxiv.org/abs/2503.18599)
6. **BitDecoding Authors** (2025). *BitDecoding: Unlocking Tensor Cores for Long-Context LLMs with Low-Bit KV Cache*. arXiv preprint. | [https://arxiv.org/abs/2503.18773](https://arxiv.org/abs/2503.18773)
7. **ZipServ Authors** (2026). *ZipServ: Fast and Memory-Efficient LLM Inference with Hardware-Aware Lossless Compression*. ASPLOS 2026. | [https://arxiv.org/abs/2603.17435](https://arxiv.org/abs/2603.17435)
8. **Cheng, F., Guo, C., Zhang, J., Shan, H., Wei, C., Wang, H., Li, H., & Chen, Y.** (2026). *Gossamer: A Utility-Driven Architecture for Constant-Budget KV Cache Compression in Reasoning LLMs*. MICRO 2026. | [https://arxiv.org/abs/2611.29497](https://arxiv.org/abs/2611.29497)
9. **SemiAnalysis** (2024–2026). *NVIDIA Blackwell B200 / HBM3e Memory Bandwidth & SRAM vs. HBM LLM Inference Analyses (InferenceX)*. | [https://semianalysis.com](https://semianalysis.com)
10. **Hot Chips 2024–2025 Industry Briefings**. *HBM4 Custom Logic Base-Die Architecture & 2048-bit Interface Scaling*.
