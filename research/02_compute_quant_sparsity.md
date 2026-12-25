# ENKI GPU Araştırma Raporu #02: Hesaplama, Kuantizasyon, LUT Tensor Core, Dinamik Seyreklik ve MoE Darboğazları (2024–2026)

**Araştırmacı Rolü:** GPU Compute, Quantization & Sparsity Researcher (NAM / ENKI Ekibi)  
**Hedef Platform:** ENKI-1 / ENKI-2 (SystemVerilog RTL + Yosys ASIC Gate-Level Synthesis + Verilator + CUNEI 64-bit ISA)  
**Referans Temel (Baseline) Ölçümler:** `synth/out/synthesis_report.md` (`ocp_mx_quantizer`: 14.479 hücre, LTP 111; `mx_tensor_core`: 332.227 hücre, LTP 784; `cunei_decoder`: 99 hücre, LTP 9)

---

## 1. Yönetici Özeti ve Literatür Taraması (2024–2026)

NVIDIA Blackwell (B200/GB200) sınıfı veri merkezi GPU'ları, 5. nesil Tensor Core birimleri (`tcgen05`), 256 KB Tensor Memory (`TMEM`) ve donanımsal mikro-ölçekli 4-bit kayan nokta (**MXFP4 / NVFP4**) desteği ile kağıt üzerinde 10–20 PFLOPS tepe hesaplama gücüne ulaşmıştır. Ancak 2024–2026 yıllarında **ISCA, MICRO, HPCA, ICLR, EuroSys ve arXiv** platformlarında yayımlanan öncü mimari ve sistem çalışmaları, bu ham FLOPS kapasitesinin gerçek dünya Büyük Dil Modeli (LLM) ve Mixture-of-Experts (MoE) iş yüklerinde üç temel yapısal duvara çarptığını göstermektedir:

1. **FP4/MXFP4/NVFP4 Aykırı Değer (Outlier) Patlaması ve Çevrimiçi Rotasyon Vergisi:** Tek bir aykırı aktivasyon değeri, 16 veya 32 elemanlık mikro-ölçek bloğunun ortak üssünü şişirerek geri kalan değerleri sıfıra ezmektir. Çözüm olarak kullanılan çevrimiçi Hadamard rotasyonu (QuaRot, SpinQuant, MR-GPTQ) ve adaptif ölçekleme (*Four Over Six*), standart Blackwell donanımında ayrı yazılım çekirdekleri (kernel) gerektirir.
2. **1.58-Bit Ternary (BitNet) ve Ultra-Düşük Bit Ağırlıklarda Çarpıcı İsrafı ve Dequantization Darboğazı:** Bellek bant genişliğini 4×–10× azaltan $W_{1.58}A_8$ veya $W_2A_{16}$ modelleri, yalnızca homojen hassasiyetli (FP4×FP4, FP8×FP8) çarpıcı dizilerine sahip Blackwell Tensor Core'larında yazılım tabanlı açma (dequantization) zorunluluğu doğurur. **LUT Tensor Core**, **FIGLUT (HPCA'25)**, **BitMoD (HPCA'25)** ve **T-MAC (EuroSys'25)** çarpıcıları tamamen Lookup Table (LUT) ile değiştirerek büyük verimlilik artışı kanıtlamıştır.
3. **MoE ve Dinamik Aktivasyon Seyrekliğinde Tensor Core Atıl Kalması:** İnce taneli MoE yönlendirmesi (DeepSeek-V3, Qwen-MoE) ve dinamik aktivasyon seyrekliği (**TEAL**, **Trapezoid ISCA'24**, **HYTE ISCA'25**), sabit dikdörtgen blok bekleyen Grouped GEMM çekirdeklerinde %30–%65 oranında sıfır-dolgu (padding) israfına yol açmaktadır (**SonicMoE**, **TMA-Adaptive FP8 Grouped GEMM**).

### İncelenen Temel 2024–2026 Yayınları Özeti

| Alan | Yayın Başlığı | Platform / Yıl | Bağlantı (URL) |
| :--- | :--- | :--- | :--- |
| **FP4 & Hadamard** | *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* | NeurIPS 2024 / arXiv | https://arxiv.org/abs/2404.00456 |
| **FP4 & Rotasyon** | *SpinQuant: LLM Quantization with Learned Rotations* | ICLR 2025 / arXiv | https://arxiv.org/abs/2405.16406 |
| **MXFP4 / NVFP4** | *Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization* (MR-GPTQ) | arXiv 2025 | https://arxiv.org/abs/2509.23202 |
| **NVFP4 Eğitim** | *Pretraining Large Language Models with NVFP4* (NVIDIA) | arXiv 2025 | https://arxiv.org/abs/2509.25149 |
| **NVFP4 Ölçekleme** | *Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling* (MIT & NVIDIA) | arXiv 2025 | https://arxiv.org/abs/2512.02010 |
| **LUT Tensor Core** | *LUT Tensor Core: A Software-Hardware Co-Design for LUT-Based Low-Bit LLM Inference* | arXiv 2024 | https://arxiv.org/abs/2408.06003 |
| **LUT Hızlandırıcı** | *FIGLUT: An Energy-Efficient Accelerator Design for FP-INT GEMM Using Look-Up Tables* | HPCA 2025 / arXiv | https://arxiv.org/abs/2503.06862 |
| **Bit-Seri Düşük Bit** | *BitMoD: Bit-serial Mixture-of-Datatype LLM Acceleration* | HPCA 2025 / arXiv | https://arxiv.org/abs/2411.11745 |
| **LUT Yazılım/Edge** | *T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge* | EuroSys 2025 / arXiv | https://arxiv.org/abs/2407.00088 |
| **Dinamik Seyreklik** | *Training-Free Activation Sparsity in Large Language Models* (TEAL) | arXiv 2024 | https://arxiv.org/abs/2408.14690 |
| **MoE Padding** | *SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations* | arXiv 2025 | https://arxiv.org/abs/2512.14080 |
| **MoE Grouped GEMM** | *TMA-Adaptive FP8 Grouped GEMM: Eliminating Padding Requirements in Low-Precision Training and Inference on Hopper* | arXiv 2025 | https://arxiv.org/abs/2508.16584 |

---

## 2. Sorun #1: FP4/MXFP4/NVFP4 Kuantizasyonda Aykırı Değerler (Outliers) ve Çevrimiçi Hadamard Rotasyon Darboğazı

### 2.1. Gerçek Dünya Problemi ve Literatür Bulguları
ENKI-1'in `rtl/tensor_core/ocp_mx_quantizer.sv` modülünde de uygulanan **OCP MXFP4** (32 elemanlık blok + `E8M0` üs ölçeği) ve NVIDIA Blackwell'in **NVFP4** (16 elemanlık blok + `E4M3` ölçek) formatları, her eleman için yalnızca 4-bit **E2M1** (`{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`) sunar. Ancak modern LLM aktivasyonlarında komşu kanallardan **10× ile 100× daha büyük aykırı değerler (outliers)** bulunur.

- **Aykırı Değer Patlama Yarıçapı (Outlier Blast Radius):** 32 elemanlık bir MXFP4 bloğunda tek bir aykırı değer, ortak `E8M0` ölçeğini (2'nin kuvveti) yukarı çekmeye zorlar. Bunun sonucunda bloktaki diğer 31 normal değer E2M1 aralığının en altına sıkışıp sıfıra yuvarlanır ve model doğruluğu (perplexity) çöker.
- **Düzensiz E2M1 Izgarası:** MIT ve NVIDIA'nın *Four Over Six (4/6)* (arXiv:2512.02010) çalışması, E2M1'deki en büyük iki değer olan `4.0` ile `6.0` arasındaki geniş boşluğun blok tepe değerlerinde ciddi kuantizasyon hatası yarattığını, bazı blokların tepe değerini `6.0` yerine `4.0`'a ölçeklemenin (adaptif `4/6` seçimi) kaybı belirgin biçimde düşürdüğünü göstermiştir.
- **Hadamard Rotasyonu Zorunluluğu:** *QuaRot* (arXiv:2404.00456), *SpinQuant* (ICLR 2025, arXiv:2405.16406), *MR-GPTQ* (arXiv:2509.23202) ve NVIDIA'nın *Pretraining Large Language Models with NVFP4* (arXiv:2509.25149) makaleleri, aykırı değerleri tüm bloğa eşit olarak yaymak (smearing) için aktivasyonlara **çevrimiçi blok-tabanlı Hızlı Hadamard Dönüşümü (Fast Hadamard Transform, FHT)** uygulanmasının kaçınılmaz olduğunu kanıtlamıştır.

### 2.2. Standart Blackwell Neden Çözemiyor?
Blackwell'in 5. nesil Tensor Core'u (`tcgen05`) ve kuantizasyon komutları (`cvt.rn.satfinite.e2m1x2`) FP4 çarpımını ve yuvarlamasını donanımda yapar, ancak **kuantizasyon veya TMA veri yolunun içinde tümleşik bir donanımsal Hadamard kelebek (butterfly) aşaması ve adaptif `4/6` ölçek seçicisi yoktur**. Bu nedenle:
- Çevrimiçi Hadamard dönüşümü, ayrı bir SIMT warp-shuffle çekirdeği veya küçük bir Tensor Core matris çarpımı olarak koşmak zorundadır.
- Bu durum ek Yazmaç Dosyası (RF) / Paylaşılan Bellek (SMEM) trafiği yaratır ve özellikle küçük-batch çıkarımda (decode) uçtan uca gecikmeye **%10–%25 ek yük** bindirir.

### 2.3. Önerilen ENKI Donanım & CUNEI ISA Özelliği: `TE.QUANT.HAD` (Tümleşik 32-Noktalı Hadamard + Adaptif `4/6` Transformer Engine)

ENKI-1'in mevcut 3 aşamalı `rtl/tensor_core/ocp_mx_quantizer.sv` boru hattının önüne **hiç çarpıcı kullanmayan** donanımsal bir rotasyon ve adaptif ölçekleme aşaması ekliyoruz:

- **SystemVerilog RTL Tasarımı (`rtl/tensor_core/ocp_mx_quantizer_had.sv`):**
  1. **5 Aşamalı Radix-2 Walsh-Hadamard Kelebek Ağacı ($\mathbf{H}_{32}$):** 32 elemanlık blok boyutu ($2^5$) doğrudan `MX_BLOCK_SIZE = 32` ile birebir örtüşür. Her aşama yalnızca paralel toplama/çıkarma (`a+b`, `a-b`) içerir (**0 çarpıcı**). Normalizasyon katsayısı olan $1/\sqrt{32} = 2^{-2.5}$, sabit bir $\sqrt{2}$ yaklaşımıyla veya ortak `E8M0` üs kaydırmasına (`-2` / `-3`) gömülerek donanım maliyeti minimize edilir.
  2. **Paralel Adaptif `4/6` Ölçek Seçicisi:** Aşama-2'de `amax` bulunduktan sonra, her blok için hem `max_grid = 6.0` (standart `amax_exp - 2`) hem de `max_grid = 4.0` (`amax_exp - 2` vs `amax_exp - 1` kırpma eşiği) adayları için 32 şeritli kaba MSE (ortalama karesel hata) karşılaştırıcısı koşulur ve daha düşük hata veren ölçek seçilir.
- **CUNEI ISA Uzantısı (Sıfır Yeni Opcode — Geriye Dönük %100 Uyumlu):**
  - `isa/cunei_isa.md` içinde ayrılmış (reserved) olan `flags[7:4]` bitlerinden iki bayrak tanımlanır:
    - `flags[4]` (`0x10`): `FLAG_HADAMARD` (`.HAD`) — 32-noktalı donanımsal Hadamard rotasyonunu açar.
    - `flags[5]` (`0x20`): `FLAG_ADAPT46` (`.A46`) — Adaptif `4/6` ölçek seçimini açar.
  - Örnek CUNEI komutu: `TE.QUANT.HAD.A46 Q0, S0, 32` (`opcode = 0x05`, `flags = 0x30`). `cunei_decoder.sv` üzerinde yalnızca 2 yeni çıkış sinyali (`te_hadamard_en`, `te_adapt46_en`) eklenir.

```text
SMEM (32×FP32) ─► [5-Stage H32 Butterfly (+ / -)] ─► [32-Lane AMAX Tree] ─► [Dual 4/6 Scale MSE] ─► [32-Lane RNE E2M1] ─► Q-Tile (128b + 8b E8M0)
                    (Bypass if FLAG_HADAMARD=0)                               (Bypass if FLAG_A46=0)
```

### 2.4. ENKI Üzerinde Kanıtlanabilir Gerçek Deney Planı
1. **Doğruluk / SQNR Deneyi (Verilator + EnkiVM):** Llama-3 / Qwen aktivasyon dağılımlarını modelleyen ağır kuyruklu (heavy-tailed) sentetik vektörler (32 elemanda 1–2 adet 50×–100× aykırı değer) üretilir. Mevcut `ocp_mx_quantizer.sv` ile `ocp_mx_quantizer_had.sv` karşılaştırılarak **SQNR (dB)**, **Kosinüs Benzerliği** ve `matmul_fp4.cunei` çıkışındaki **göreli L2 matris hatası** ölçülür.
2. **Yosys ASIC Kapı ve LTP Ölçümü (`synth/run_yosys_synth.sh`):** Mevcut `ocp_mx_quantizer` tabanına (14.479 hücre, 2.288 DFF, LTP 111) eklenen tam kapı sayısı (`NAND/NOR/XOR/MUX`) ve kritik yol uzunluğu (`ltp -noff`) ölçülür; kritik yolun `mx_tensor_core` sınırının (LTP 784) çok altında kaldığı doğrulanır.
3. **Çevrim-Bazlı Hızlanma (EnkiVM / Verilator):** CUNEI'de yazılım tabanlı SIMT Hadamard (`VADD.F32` / `VMUL.F32` kelebek dizisi + `TE.QUANT`) ile tek komutluk tümleşik `TE.QUANT.HAD` çevrim sayısı karşılaştırılır.

---

## 3. Sorun #2: 1.58-Bit Ternary (BitNet) ve Ultra-Düşük Bit Modellerde Çarpıcı İsrafı ve Dequantization Darboğazı

### 3.1. Gerçek Dünya Problemi ve Literatür Bulguları
Büyük Dil Modellerinde otoregresif çıkarım (decode) aşaması tamamen **HBM bellek bant genişliğine bağımlıdır (memory-bandwidth bound)**. Bu duvarı aşmak için ağırlıkları **1.58-bit ternary** ($\{-1, 0, +1\}$, *BitNet b1.58*) veya **2-bit / 3-bit / 4-bit** tamsayıya sıkıştırırken aktivasyonları 8-bit veya 16-bit tutan karma-hassasiyetli matris çarpımı (**mpGEMM**, ör. $W_{1.58}A_8$, $W_2A_{16}$, $W_4A_{16}$) hızla yaygınlaşmaktadır.

- **Dequantization Vergisi:** Geleneksel GPU'larda düşük bitli ağırlıklar önce yazmaçlarda bit kaydırma ve maskeleme komutlarıyla FP16/BF16/FP8'e açılır (dequantize), ardından yoğun çarpıcı dizilerine beslenir. *LUT Tensor Core* (arXiv:2408.06003) ve *T-MAC* (EuroSys 2025, arXiv:2407.00088), bu yazılım açma işleminin çıkarım süresinin %30–%60'ını tükettiğini ve çarpma işleminin 1.58-bit ağırlıklar için gereksiz olduğunu göstermiştir.
- **LUT (Lookup Table) Paradigması:**
  - *FIGLUT* (HPCA 2025, arXiv:2503.06862), aktivasyon gruplarının önceden hesaplanmış kısmi toplamlarını **yarı-boyutlu (half-size) simetrik LUT** tablolarında tutarak çarpıcıları tamamen ortadan kaldıran Read-Accumulate (RAC) birimini önermiş ve watt başına işlemde (TOPS/W) büyük sıçrama sağlamıştır.
  - *BitMoD* (HPCA 2025, arXiv:2411.11745), bit-seri işlem elemanlarıyla 3-bit ve 4-bit karma veri tiplerini tek bir birleşik donanımda işleyebilmektedir.

### 3.2. Standart Blackwell Neden Çözemiyor?
Blackwell'in 5. nesil Tensor Core'u (`tcgen05.mma`) yalnızca homojen (veya simetrik blok-ölçekli) `FP4×FP4`, `FP6×FP6`, `FP8×FP8`, `BF16×BF16` çarpımlarını destekler:
- **Doğal 1.58-bit Ternary veya $W_2A_{16}$ Modu Yoktur:** Ağırlık $\{-1, 0, +1\}$ olsa bile Blackwell bunu en az 4-bit FP4'e (veya aktivasyon BF16 ise 16-bit BF16'ya) genişletmek ve tüm FP4/BF16 çarpıcı mantığını anahtarlamak (toggle) zorundadır.
- **Donanımsal Aktivasyon LUT SRAM'i Yoktur:** Aktivasyonların önceden hesaplanmış kısmi toplamlarını (ör. 4 aktivasyon için 8 simetrik toplam) depolayıp ağırlık bit-düzlemleriyle (bit-plane) doğrudan indeksleyen bir RAC (Read-Accumulate) veri yolu mevcut değildir.

### 3.3. Önerilen ENKI Donanım & CUNEI ISA Özelliği: `MMA.LUT` (Yarı-Boyutlu LUT Read-Accumulate Tensor Core Eklentisi)

ENKI-1'in `rtl/tensor_core/mx_tensor_core.sv` modülü halihazırda **332.227 kapının büyük kısmını 32 şeritli FP32 çarpıcılarına** harcamakta, ardından 32→1 toplayıcı ağacı ve FP32 TMEM akümülatörünü kullanmaktadır. Bu mimari üzerine **mevcut toplayıcı ağacını ve TMEM akümülatörünü paylaşan**, çarpıcısız bir LUT RAC veri yolu ekliyoruz:

- **SystemVerilog RTL Tasarımı (`rtl/tensor_core/lut_rac_unit.sv`):**
  1. **4-Şeritli Simetrik Yarı-Boyutlu LUT Üreteci (Half-Size LUT, FIGLUT / LUT-TC ilhamlı):** 32 elemanlık aktivasyon vektörü 8 adet 4'lü gruba ($a_0, a_1, a_2, a_3$) bölünür. İşaret simetrisi ($-(a_0+a_1+a_2+a_3)$ gibi) kullanılarak her 4'lü grup için 16 yerine yalnızca **8 kısmi toplam** (3-bit indeks + 1-bit işaret çevirici) küçük bir 8-girdili yazmaç tablosunda önceden hesaplanır (8 grup × 8 girdi = toplam 64 değer).
  2. **Bit-Seri / Ternary İndeksleme (Çarpıcı Baypası):**
     - **1.58-bit Ternary Modu (`T158`):** Her ağırlık iki 1-bit düzleme ayrılır ($W^+$ pozitif maskesi ve $W^-$ negatif maskesi; 4 ağırlık = 4-bit LUT adresi). Pozitif düzlem LUT'tan çekilip toplanır, negatif düzlem çıkarılır — **sıfır çarpma!**
     - **2-bit / 4-bit Bit-Seri Modu (`W2A8`, `W4A8`):** Her bit-düzlemi (LSB→MSB) aynı LUT'u indeksler, sonuç $2^b$ üs kaydırmasıyla akümülatöre eklenir.
  3. **Paylaşımlı Toplayıcı Ağacı:** 8 gruptan gelen kısmi toplamlar doğrudan `mx_tensor_core.sv` içindeki Aşama-2/3 toplayıcı ağacına ve FP32 TMEM akümülatörüne beslenir; 32 adet FP32 çarpıcı saat kapılaması (clock/operand gating) ile tamamen uyutulur.
- **CUNEI ISA Uzantısı:**
  - Yeni opcode **`0x0B`: `MMA.LUT`** (`cunei_decoder.sv` içinde `0x0B..0xFE` aralığı boştur).
  - Sözdizimi: `MMA.LUT[.T158|.W2|.W4][.ZERO] T_dst, S_act, S_wpacked`
  - `flags[1:0]`: hassasiyet modu (`00`: `T158`, `01`: `W2`, `10`: `W3`, `11`: `W4`), `flags[2]`: `FLAG_ZERO_ACC`.

### 3.4. ENKI Üzerinde Kanıtlanabilir Gerçek Deney Planı
1. **Yosys Kapı Sayısı ve Kritik Yol (LTP) Karşılaştırması:** Bağımsız `lut_rac_unit.sv` modülü Yosys (`abc -g NAND,NOR,XOR,MUX`) ile sentezlenerek, `mx_tensor_core.sv` içindeki 32-şeritli çarpıcı bloğuyla kapı sayısı ve LTP açısından doğrudan kıyaslanır. `mx_tensor_core`'a entegre edildiğinde toplam hücre artışının **<%8** olduğu ve LTP'nin (784) artmadığı kanıtlanır.
2. **Verilator Çevrim ve Anahtarlama (Toggle) Güç Analizi:** BitNet b1.58 ($W_{1.58}A_8$) ve $W_2A_{16}$ matris çarpımları Verilator'da iki yöntemle koşturulur:
   - *Taban (Blackwell-benzeri):* Yazılım dequantization + `MMA.BF16` / `MMA.MXFP4`.
   - *Önerilen ENKI:* Doğrudan sıkıştırılmış ağırlıklarla `MMA.LUT.T158`.
   - **Ölçülen Metrikler:** Toplam çevrim sayısı, HBM'den okunan bayt miktarı (BF16'ya göre ~8×–10× azalma) ve VCD sinyal anahtarlama sayısı (baypas edilen çarpıcılarda sıfır dinamik anahtarlama).

---

## 4. Sorun #3: MoE ve Dinamik Aktivasyon Seyrekliğinde Tensor Core Atıl Kalması (Padding İsrafı ve Sabit 2:4 Kısıtı)

### 4.1. Gerçek Dünya Problemi ve Literatür Bulguları
DeepSeek-V3/R1, Qwen-MoE ve OLMoE gibi modern ince taneli Mixture-of-Experts (MoE) mimarileri (64–256 uzman, token başına top-8 aktif) ile dinamik aktivasyon seyrekliği birleştiğinde, Blackwell-sınıfı GPU'larda ağır bir **Tensor Core atıl kalma (underutilization)** krizi yaşanmaktadır:

- **MoE Grouped GEMM Dolgu (Padding) İsrafı:** Çıkarım (decode) aşamasında veya dengesiz yönlendirmede her uzmana düşen token sayısı ($M_e$) düzensiz ve küçüktür (ör. 1 ile 45 arasında). Ancak Tensor Core'lar ve TMA motoru verinin sabit blok katlarına (64 veya 128 satır) hizalanmasını şart koşar. *SonicMoE* (arXiv:2512.14080) ve *TMA-Adaptive FP8 Grouped GEMM* (arXiv:2508.16584), her uzmanı blok katına tamamlamak için eklenen sıfır-satırların (padding) **%30–%65 oranında boşa FLOP ve bellek trafiği** ürettiğini belgelemektedir.
- **Dinamik Aktivasyon Seyrekliğinin Değerlendirilememesi:** *TEAL* (arXiv:2408.14690), modern LLM'lerde ek eğitim gerektirmeden (training-free) gizli aktivasyonların **%40–%50'sinin** eşik altı değerlere sahip olduğunu ve sıfırlanabildiğini göstermiştir. Ancak bu sıfırlar token'dan token'a dinamik olarak değiştiği için donanımda yakalanması zordur (*Trapezoid*, ISCA 2024; *HYTE*, ISCA 2025).

### 4.2. Standart Blackwell Neden Çözemiyor?
- **2:4 Seyreklik Yalnızca Statik ve Ağırlık Odaklıdır:** Blackwell'in 2:4 donanımsal seyrekliği, eğitim/budama sırasında sabitlenmiş ağırlıklar içindir; çalışma zamanında (runtime) token bazlı değişen dinamik aktivasyon sıfırlarını atlayamaz.
- **Sabit Dikdörtgen TMA / MMA Blokları:** `tcgen05` ve TMA motorları, geçersiz MoE dolgu satırlarını veya tamamen sıfıra inen 32 elemanlık aktivasyon bloklarını donanım seviyesinde otomatik atlayıp sıkıştıran (coalescing) bir mekanizmaya sahip değildir; yazılım tarafında `scatter/gather` yapmak ise gecikmeyi daha da büyütür.

### 4.3. Önerilen ENKI Donanım & CUNEI ISA Özelliği: `MMA.DYN` + `TMA.MOE.LOAD` (Dinamik Blok-Seyreklik Maskeleyici ve Sıfır-Dolgusuz MoE Satır Sıkıştırıcısı)

ENKI-1'in `rtl/tensor_core/mx_tensor_core.sv` modülünde halihazırda 32-bitlik `sparse_mask` girişi ve `ocp_mx_quantizer.sv` içinde her 32 elemanlık blok için `amax_comb` hesaplayıcısı mevcuttur. Bu iki hazır yapıyı birbirine bağlayan son derece hafif bir donanım eklentisi öneriyoruz:

- **SystemVerilog RTL Tasarımı (`rtl/tensor_core/dyn_sparse_coalescer.sv`):**
  1. **Anlık Aktivasyon Sıfır-Blok Algılayıcısı (`ocp_mx_quantizer.sv` Aşama-1 kancası):** `TE.QUANT` zaten her 32 elemanlık aktivasyon bloğunun mutlak maksimumunu (`amax_comb`) hesaplamaktadır. Tek bir 31-bit karşılaştırıcı ile `amax_comb < dyn_thresh_reg` (TEAL büyüklük eşiği) kontrolü yapılır. Eşik altındaki bloklar için `block_active = 0` bit-haritası (bitmap) üretilir ve gereksiz kuantizasyon/yazma atlanır.
  2. **Sıfır-Atlamalı K-Blok ve MoE Satır Sıkıştırıcısı (`dyn_sparse_coalescer.sv`):** `mx_tensor_core` girişindeki küçük bir 32-bit öncelik kodlayıcı (priority encoder) + ön-ek toplam (prefix-sum) sıkıştırıcısı:
     - `block_active == 0` olan K-boyutu bloklarını **0 çevrimde atlar** (Tensor Core boru hattına hiç göndermez).
     - MoE uzmanları için donanımsal `m_valid` (geçerli token sayısı, ör. `1..32`) sayacını okuyarak yalnızca `row < m_valid` satırlarını TMA'dan çeker ve kalan dolgu satırlarını bellekten okumadan/çarpmadan maskeler.
- **CUNEI ISA Uzantısı:**
  - `flags[6]` (`0x40`): `FLAG_DYN_SPARSE` (`.DYN`) — `MMA.MXFP4.DYN` veya `MMA.BF16.DYN` komutlarında `TE.QUANT` tarafından üretilen `block_active` bit-haritasını tüketir ve sıfır blokları atlar.
  - Yeni opcode **`0x0C`: `TMA.MOE.LOAD dst, G_base, R_idx, #m_valid`** — `imm24[7:0]` içindeki `m_valid` değerine göre değişken boyutlu MoE token satırlarını HBM'den sıfır-dolgusuz olarak SMEM'e çeker ve geçerli satır maskesini (`row_valid_mask`) donanım yazmacına yazar.

### 4.4. ENKI Üzerinde Kanıtlanabilir Gerçek Deney Planı
1. **Verilator Çevrim-Doğru MoE + TEAL Kıyaslaması:** 8 uzmanlı dengesiz bir MoE decode yığını (ör. uzman başına token sayıları `[3, 7, 11, 2, 19, 5, 1, 14]`, toplam 62 token) ve %45 TEAL dinamik aktivasyon seyrekliği modellenir.
   - *Taban (Standart Blackwell Grouped GEMM):* Her uzman 16 veya 32 satırlık sabit bloğa sıfırla doldurulur (padded) ve tüm K-blokları yoğun koşturulur.
   - *Önerilen ENKI (`TMA.MOE.LOAD` + `MMA.MXFP4.DYN`):* Dolgu satırları ve eşik altı aktivasyon blokları donanımda atlanır.
   - **Ölçülen Metrikler:** Etkin Tensor Core kullanım oranı (%), toplam yürütme çevrimi, HBM/SMEM bayt tasarrufu ve atlanan sıfır-MAC oranı.
2. **Yosys Alan ve LTP Maliyeti:** `dyn_sparse_coalescer.sv` + `ocp_mx_quantizer.sv` eşik karşılaştırıcısı Yosys ile sentezlenir. Beklenen ek alan **<2.500 hücre** (`mx_tensor_core`'un %0,8'inden az) ve **0 LTP artışı** olarak doğrulanır.

---

## 5. Karşılaştırmalı Özet: Önerilen 3 ENKI Özelliği

| # | Blackwell Darboğazı | ENKI Donanım / CUNEI ISA Özelliği | Hedef RTL Modülü | Tahmini Yosys Alan Ek Yükü | Kanıtlayıcı Deney Metriği |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | FP4/MXFP4 aykırı değer çökmesi & çevrimiçi Hadamard gecikmesi | **`TE.QUANT.HAD.A46`** (`flags[5:4]`): 5-aşamalı $\mathbf{H}_{32}$ kelebek + adaptif `4/6` ölçek seçici | `ocp_mx_quantizer_had.sv` + `cunei_decoder.sv` | Orta (~10–15K hücre; çarpıcı yok, LTP < 200) | Verilator SQNR (dB) artışı, L2 hatası düşüşü, yazılım Hadamard'a karşı çevrim kazancı |
| **2** | 1.58-bit BitNet / W2A16 çarpıcı israfı & dequantization darboğazı | **`MMA.LUT`** (`opcode 0x0B`): 4-şeritli yarı-boyutlu simetrik LUT RAC birimi (çarpıcı baypası) | `lut_rac_unit.sv` + `mx_tensor_core.sv` | Düşük (<%8 `mx_tensor_core` hücresi, LTP sabit) | Verilator çevrim hızlanması, HBM okuma azalması, VCD çarpıcı anahtarlama = 0 |
| **3** | MoE Grouped GEMM padding israfı & dinamik aktivasyon seyrekliği | **`MMA.DYN`** (`flags[6]`) + **`TMA.MOE.LOAD`** (`opcode 0x0C`): Dinamik sıfır-blok & değişken-M sıkıştırıcı | `dyn_sparse_coalescer.sv` + `ocp_mx_quantizer.sv` | Çok Düşük (<2.500 hücre, <%0,8 `mx_tensor_core`) | Dengesiz 8-uzman MoE + %45 TEAL seyrekliğinde etkin Tensor Core verimi & çevrim kazancı |

---

## 6. Önerilen Uygulama Öncelik Sırası (ENKI Yol Haritası)

1. **Aşama 1 (En Hızlı Kanıt — 1. Öncelik): `TE.QUANT.HAD.A46`** — Mevcut `ocp_mx_quantizer.sv` arayüzü ve `matmul_fp4.cunei` çekirdeği hazır olduğundan, en hızlı şekilde Verilator SQNR kazancı + Yosys sentez raporu üretilebilir.
2. **Aşama 2 (En Yüksek Mimari Farklılaşma — 2. Öncelik): `MMA.LUT` (1.58-bit Ternary / W2 LUT Tensor Core)** — Blackwell'de hiç bulunmayan donanımsal 1.58-bit BitNet desteğini ENKI'ye kazandırarak akademik ve endüstriyel açıdan en güçlü farkı yaratır.
3. **Aşama 3 (En Yüksek MoE Sistem Verimi — 3. Öncelik): `MMA.DYN` + `TMA.MOE.LOAD`** — ENKI-1'in zaten var olan `sparse_mask` ve `amax_comb` altyapısını <%1 alan maliyetiyle MoE ve dinamik seyrekliğe açar.
