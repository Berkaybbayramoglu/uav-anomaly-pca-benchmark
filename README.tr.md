<div align="center">

**[English](README.md) | [Türkçe](README.tr.md)**

# UAV Anomaly PCA Benchmark

### İHA Uçuş Verisinde Anomali Tespiti, Kök Neden Analizi ve Erken Uyarı için PCA Türevleri vs. Derin Zaman Serisi Dedektörleri

**47 gerçek otonom uçuşta (CMU ALFA veri seti) 24 denetimsiz dedektörün (5 resmî SOTA GitHub deposu) + denetimli XGBoost & TreeSHAP VEYA-füzyonunun point-adjust şişirmesi olmadan sistematik karşılaştırması.**

[![Lisans: MIT](https://img.shields.io/badge/Lisans-MIT-3fb950.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](requirements.txt)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](requirements.txt)
[![Veri Seti: ALFA](https://img.shields.io/badge/Veri%20Seti-ALFA%2047%20U%C3%A7u%C5%9F%20%28CC0%29-58a6ff.svg)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963)
[![Hibrit AUROC](https://img.shields.io/badge/Hibrit%20AUROC-0.91%20%7C%2025%2F26%20Hata%20%C3%96ncesi-39c5cf.svg)](#nihai-model-mimarisi)
[![Etkileşimli Rapor](https://img.shields.io/badge/Etkile%C5%9Fimli%20Rapor-report.html-d29922.svg)](report.html)

<br />

<img src="docs/assets/architecture.svg" alt="İHA Anomali Tespiti Hibrit Mimari Şeması" width="100%" />

</div>

---

## Neden Bu Karşılaştırma?

Çok değişkenli zaman serisi anomali tespiti literatüründeki pek çok çalışma **point-adjustment** ile şişirilmiş F1 skorları raporlar ve gerçek sensör kusurlarını gözden kaçırır. Gerçek sabit kanatlı İHA telemetrisinde (**CMU AirLab ALFA**, 47 otonom uçuş, 392 ham kanal) dört kritik gerçek ortaya çıkıyor:

- **Veri kürasyonu, derin mimari değişiminden çok daha büyük kazanç sağlar.** Bağlam sinyallerini (`ICC ≈ 1`), hedef sızdıran pilot kumandasını (`rc-in`) ve **47 uçuşun 34'ünde `0`'da donmuş hava hızı sensörünü** temizlemek, basit `PCA-SPE` AUROC'unu **0.69 → 0.75**'e, motor arızası tespitini **0/23 → 14/23**'e çıkarıyor.
- **Basit nonlineer alt uzay yöntemleri, ağır SOTA transformer ve GNN'lerle başa baş / daha iyi.** Sıkı 5 katlı uçuş bazlı çapraz doğrulamada (**point-adjust yok**) **S-NLPCA (0.80 AUROC)** ve **NLPCA-AE (0.79)**, yazarların resmî depolarıyla çalıştırılan **TranAD (0.78)**, **MTAD-GAT (0.75)**, **GDN (0.71)**, **USAD (0.67)** ve **VQRAE (0.67)** modellerini geride bırakıyor.
- **Denetimli modeller çok hızlı ama görülmemiş arızalarda kör.** `XGBoost`, bilinen motor arızalarını **23/23 (0.9s)** hızla yakalarken (AUROC **0.94**), eğitimde hiç görmediği arıza tiplerinde **14/36** seviyesine düşüyor.
- **Hibrit VEYA füzyonu (`XGBoost VEYA S-NLPCA`) iki dünyanın en iyisini birleştirir:** **0.91 AUROC**, **23/23 (1.2s)** motor tespiti, **25/26 hata öncesi erken uyarı** (≥10 m irtifa kaybından medyan **4.0 s** önce) ve görülmemiş arızalarda **25/36** yakalama — ayrıca Sparse PCA ile **%89 kök neden ayrıştırma doğruluğu**.

---

## Görsel Sonuç Özeti

<table>
  <tr>
    <td width="50%">
      <a href="docs/assets/benchmark_auroc.svg">
        <img src="docs/assets/benchmark_auroc.svg" alt="Temsili Denetimsiz ve Hibrit Modellerin AUROC Karşılaştırması" width="100%" />
      </a>
      <br />
      <sub><strong>Model Ailelerine Göre AUROC</strong> — PCA alt uzay ailesi, resmî derin zaman serisi modelleri ve nihai hibrit modelin point-adjust olmadan nokta bazlı AUROC karşılaştırması.</sub>
    </td>
    <td width="50%">
      <a href="docs/assets/flight_trace.svg">
        <img src="docs/assets/flight_trace.svg" alt="Motor Arızası Erken Uyarı Örnek Uçuş Grafiği" width="100%" />
      </a>
      <br />
      <sub><strong>Hata Öncesi Erken Uyarı Örneği</strong> — <code>2018-07-30-16-39-00_1_engine_failure</code> motor arızasında S-NLPCA +9.5 s'de (hata sonrası), Hibrit VEYA füzyonu ise <strong>+0.8 s'de (≥10 m irtifa kaybından 8.4 s önce)</strong> alarm verir.</sub>
    </td>
  </tr>
</table>

> Etkileşimli grafikler ve tam skor eğrileri için depoyu klonlayıp/indirip [`report.html`](report.html) dosyasını yerel tarayıcınızda açabilirsiniz — tüm önceden hesaplanmış sonuçlar `results/` klasöründe hazırdır.

---

## 30 Saniyede Hızlı Başlangıç

Çapraz platform (**Linux, macOS, Windows**), **CUDA GPU / CPU** otomatik algılama, makineye özel sıfır dosya yolu.

### Seçenek 1 — Mevcut Sonuçları Hemen İnceleyin (Veri İndirmeden)

```bash
git clone https://github.com/Berkaybbayramoglu/uav-anomaly-pca-benchmark.git
cd uav-anomaly-pca-benchmark
python -m venv .venv
source .venv/bin/activate                     # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python evaluate.py --features phys            # results/phys/summary.csv ve füzyonları üretir
python build_report.py                        # Etkileşimli report.html üretir
python build_readme.py                        # SVG'ler, README.md ve README.tr.md üretir
```

### Seçenek 2 — Tüm Deneyleri Sıfırdan Yeniden Çalıştırın

```bash
# 1. ALFA işlenmiş CSV veri setini indir (~272 MB zip -> ~850 MB) ve 10 Hz önbellek oluştur
bash scripts/download_data.sh
python alfa_loader.py

# 2. 5 resmî SOTA deposunu sabit commit'lerde indir ve PyTorch>=2 / PyG>=2 yamalarını uygula
bash scripts/setup_repos.sh

# 3. Veri keşfi ve ICC bağlam analizi
python eda.py
python icc_context.py

# 4. Denetimsiz karşılaştırma (tümü veya seçili yöntemler)
python bench.py --features phys --methods PCA-SPE SparsePCA S-NLPCA TranAD

# 5. Denetimli XGBoost + TreeSHAP ve görülmemiş arıza (holdout) testi
python supervised.py --features phys
python supervised.py --features phys --holdout_kind engine

# 6. Nokta bazlı, sabit FA olay, kök neden ve füzyon metriklerini hesapla
python evaluate.py --features phys
```

Tüm v2/v3 paketini sırayla çalıştırmak için (8 GB VRAM GPU'da ~2 saat; GPU yoksa otomatik CPU; Windows'ta `.sh` betikleri için **WSL veya Git Bash** gerekir):

```bash
FORCE=--force bash run_v3.sh                  # --force mevcut results/*/*.pkl dosyalarını yeniden üretir
```

> **Not:** `requirements.txt` içindeki `torch-geometric` yalnızca **GDN** için, `matplotlib` ve `seaborn` ise resmî dış depolar (`GDN`, `USAD`) için gereklidir.

---

## Nereden Nereye: Naif Başlangıç → Nihai Hibrit Sistem

Tüm adımlar aynı 5 katlı uçuş bazlı bölme ve aynı yanlış alarm bütçesinde (**47 uçuşta en fazla 2 yanlış alarmlı uçuş**) değerlendirildi:

| Adım | AUROC | Motor Tespiti | Hata Öncesi Uyarı | ≤5 s Tespit |
| --- | :---: | :---: | :---: | :---: |
| 1. Naif başlangıç: tüm 124 sütun + `PCA-SPE` | 0.69 | 0/23 | 1/26 | %11 |
| 2. Veri kürasyonu: bağlam, sızıntı, donmuş sensör temizlendi (`PCA-SPE`) | 0.75 | 14/23 (11.9s) | 6/26 | %17 |
| 3. En iyi denetimsiz dedektör: `S-NLPCA` | 0.80 | 15/23 (10.7s) | 7/26 | %17 |
| 4. En iyi derin zaman serisi modeli: `TranAD` (resmî kod) | 0.78 | 3/23 (14.7s) | 1/26 | %8 |
| 5. Denetimli erken uyarı katmanı: `SUP-XGB` | 0.94 | 23/23 (0.9s) | 24/26 | %78 |
| **6. Nihai Hibrit: `XGBoost VEYA S-NLPCA`** | **0.91** | **23/23 (1.2s)** | **25/26** | **%69** |

---

## Nihai Model Mimarisi

**Katman 0** ile kürasyon uygulanan **40 fiziksel sinyal** üzerinde iki bağımsız model paralel çalışır ve normalize edilmiş **VEYA Füzyonu** `max(s₁/τ₁, s₂/τ₂) > 1` ile birleşir:

| Katman | Rol | Teknik Yapı | Kök Neden Atfı |
| --- | --- | --- | --- |
| **Katman 0 · Kürasyon** | Sızıntısız veri temizleme | Her katta yalnız eğitim uçuşlarıyla öğrenilir; 261 sabit, 7 kopya, >%50 donmuş sensör, uçuş bağlamı (`ICC ≈ 1`) ve `rc-in` pilot kumandası atılır; roll/pitch takip hatası eklenir; 5 s / 3 s mod geçişi kırpılır; z-skor (`[-10, 10]`). | — |
| **Katman 1 · S-NLPCA** | Denetimsiz yenilik dedektörü | Kramer (1991) darboğazlı otokodlayıcı (`40 → 128 → 15–16 → 128 → 40`, `tanh`, gizil `1e-3` + ağırlık `1e-4` L1), yalnız normal uçuşlarla eğitilir. Doğrulama medyan/IQR normalize kare hata + 1 s nedensel hareketli ortalama. | Sinyal başına yeniden yapılandırma hatası (`%83` LOO ayrıştırma) |
| **Katman 2 · XGBoost** | Denetimli erken uyarı | 400 ağaç, derinlik 5, `lr=0.05`, sınıf dengesi ağırlıklı. 296 öznitelik (`6×40 + 2×28`): ham sinyaller, 1 s ortalama, 2 s std, 1 s fark, PCA-SPE artık kareleri ve 1 s ortalaması, IO-ARX (`komut → tepki`) artıkları ve 1 s kare ortalaması. 0.5 s nedensel hareketli ortalama. | 40 temel sinyale toplanmış TreeSHAP (`%83` ayrıştırma) |
| **VEYA Füzyon Kapısı** | Birleşik alarm ve döngü | `max(s₁/τ₁, s₂/τ₂) > 1`. Her τ eşiği ≤2 FA uçuş bütçesiyle belirlenir. **Yalnız Katman 1'in tetiklediği** alarmlar yeni tip anomali olarak etiketlenip Katman 2 yeniden eğitilir. | Füzyon `.pkl`'de birincil katman; tam atıflar `S-NLPCA.pkl` ve `SUP-XGB.pkl`'de |

### Denetimli ve Hibrit Füzyon Performansı

| Yöntem | Tür | AUROC | AUPRC | ≤5 s Tespit | Medyan Gecikme | Hata Öncesi | Motor | Aileron | Rudder | Elevatör | Kök Neden | Kod |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SUP-XGB | Denetimli XGBoost | 0.94 | 0.88 | %78 | 1.0 s | 24/26 | 23/23 (0.9s) | 4/7 (4.7s) | 3/4 (1.5s) | 1/2 (4.0s) | %83 | bu çalışma |
| SUP-XGB-SPCA | Denetimli XGBoost (Sparse PCA artıklı) | 0.94 | 0.87 | %78 | 0.9 s | 24/26 | 23/23 (0.9s) | 2/7 (2.7s) | 3/4 (2.4s) | 1/2 (4.2s) | %81 | bu çalışma |
| **ENS_SUP-XGB\|S-NLPCA** | Füzyon (VEYA) | 0.91 | 0.80 | %69 | 1.3 s | 25/26 | 23/23 (1.2s) | 3/7 (11.0s) | 3/4 (0.4s) | 2/2 (6.7s) | %83 | bu çalışma |
| ENS_SUP-XGB\|SparsePCA | Füzyon (VEYA) | 0.91 | 0.80 | %69 | 1.4 s | 24/26 | 23/23 (1.2s) | 3/7 (12.5s) | 4/4 (0.4s) | 2/2 (7.7s) | %83 | bu çalışma |
| ENS_SUP-XGB\|PCA-SPE | Füzyon (VEYA) | 0.91 | 0.80 | %69 | 1.4 s | 24/26 | 23/23 (1.2s) | 3/7 (12.5s) | 4/4 (0.4s) | 2/2 (7.3s) | %83 | bu çalışma |

### Görülmemiş Arıza Tipine Genelleme (Leave-One-Fault-Kind-Out Holdout)

Her satırda o arıza tipi XGBoost eğitiminden tamamen çıkarılıp normal uçuşlar + görülmemiş arıza tipi üzerinde ≤2 FA bütçesiyle test edilmiştir (`S-NLPCA Tek Başına` sütunu 47 uçuşluk ana deneyden alınmıştır):

| Test Edilen Arıza | XGBoost (Görmüş) | XGBoost (Hiç Görmemiş) | S-NLPCA Tek Başına | Hibrit VEYA (XGB Görmemiş) |
| --- | :---: | :---: | :---: | :---: |
| Motor | 23/23 (0.9s) | 8/23 (10.7s) | 15/23 (10.7s) | 16/23 (11.1s) |
| Aileron | 4/7 (4.7s) | 3/7 (2.5s) | 2/7 (8.5s) | 3/7 (2.7s) |
| Rudder | 3/4 (1.5s) | 2/4 (1.7s) | 3/4 (0.4s) | 4/4 (0.5s) |
| Elevatör | 1/2 (4.0s) | 1/2 (3.9s) | 2/2 (6.7s) | 2/2 (6.8s) |
| **Toplam (Görülmemiş)** | – | 14/36 | 22/36 | **25/36** |

> **Temel sonuç:** Tek başına XGBoost görmediği motor arızalarında `8/23 (10.7s)` düzeyine düşerken, denetimsiz S-NLPCA ile VEYA füzyonu toplam tespiti **`25/36`** seviyesine çıkarır; bilinen motor arızalarında **`23/23 (1.2s)`** ve hata öncesi uyarıda **`25/26`** performansını korur.

---

## Tam Denetimsiz Karşılaştırma (24 Model)

Fiziksel öznitelik kümesi (`phys`, 40 sinyal), nokta bazlı AUROC'a göre sıralı (point-adjust yok). Olay sütunları 47 uçuşta ≤2 yanlış alarmlı uçuş bütçesinde (`yakalanan/toplam (medyan gecikme)`):

| Yöntem | Tür | AUROC | AUPRC | ≤5 s Tespit | Medyan Gecikme | Hata Öncesi | Motor | Aileron | Rudder | Elevatör | Kök Neden | Kod |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **S-NLPCA** | Seyrek nonlineer PCA | 0.80 | 0.53 | %17 | 10.0 s | 7/26 | 15/23 (10.7s) | 2/7 (8.5s) | 3/4 (0.4s) | 2/2 (6.7s) | %83 | bu çalışma |
| **NLPCA-AE** | Nonlineer PCA (Kramer AE) | 0.79 | 0.53 | %14 | 10.5 s | 7/26 | 15/23 (11.3s) | 2/7 (8.4s) | 3/4 (0.4s) | 2/2 (6.7s) | %83 | bu çalışma |
| TranAD | Transformer | 0.78 | 0.46 | %8 | 12.6 s | 1/26 | 3/23 (14.7s) | 1/7 (22.2s) | 3/4 (0.7s) | 2/2 (11.3s) | %86 | imperial-qore/TranAD |
| MTAD-GAT | Graf dikkat + GRU | 0.75 | 0.44 | %17 | 10.7 s | 5/26 | 14/23 (11.5s) | 1/7 (13.2s) | 3/4 (0.5s) | 2/2 (7.4s) | %86 | ML4ITS/mtad-gat-pytorch |
| LSTM-AE | Yeniden yapılandırma | 0.75 | 0.42 | %8 | 12.8 s | 1/26 | 6/23 (13.0s) | 1/7 (23.4s) | 3/4 (0.9s) | 0/2 | %86 | bu çalışma |
| TranAD+PCA | Transformer · PCA girdisi | 0.75 | 0.46 | %11 | 11.2 s | 5/26 | 13/23 (12.5s) | 1/7 (13.0s) | 3/4 (0.5s) | 2/2 (7.7s) | %69 | imperial-qore/TranAD |
| PCA-SPE | Doğrusal alt uzay | 0.75 | 0.46 | %17 | 11.1 s | 6/26 | 14/23 (11.9s) | 1/7 (12.8s) | 4/4 (0.4s) | 2/2 (7.3s) | %89 | scikit-learn |
| TranAD+SPCA | Transformer · Sparse PCA girdisi | 0.74 | 0.44 | %8 | 11.5 s | 1/26 | 8/23 (12.3s) | 1/7 (22.1s) | 3/4 (0.5s) | 1/2 (10.3s) | %69 | imperial-qore/TranAD |
| KernelPCA | Çekirdek alt uzay | 0.74 | 0.39 | %8 | 6.9 s | 1/26 | 1/23 (12.5s) | 1/7 (22.3s) | 3/4 (1.5s) | 2/2 (9.8s) | %89 | scikit-learn |
| GRU-Forecast | Tahmin (LSTM-NDT tarzı) | 0.74 | 0.43 | %11 | 11.7 s | 3/26 | 10/23 (12.2s) | 1/7 (13.9s) | 3/4 (0.7s) | 2/2 (7.9s) | %89 | bu çalışma |
| GRU-Forecast+PCA | Tahmin (LSTM-NDT tarzı) · PCA girdisi | 0.74 | 0.43 | %11 | 11.2 s | 5/26 | 14/23 (12.3s) | 1/7 (22.2s) | 3/4 (0.7s) | 2/2 (8.1s) | %78 | bu çalışma |
| SparsePCA | Seyrek alt uzay | 0.73 | 0.44 | %17 | 11.1 s | 6/26 | 13/23 (11.9s) | 1/7 (12.9s) | 4/4 (0.4s) | 2/2 (7.7s) | %89 | scikit-learn |
| GRU-Forecast+SPCA | Tahmin (LSTM-NDT tarzı) · Sparse PCA girdisi | 0.73 | 0.42 | %8 | 11.2 s | 2/26 | 12/23 (11.9s) | 1/7 (22.4s) | 3/4 (0.7s) | 1/2 (12.3s) | %75 | bu çalışma |
| PCA-AAE | PCA + adversarial AE | 0.73 | 0.42 | %8 | 11.5 s | 3/26 | 7/23 (12.9s) | 1/7 (13.6s) | 3/4 (0.8s) | 1/2 (6.6s) | %72 | bu çalışma |
| MTAD-GAT+PCA | Graf dikkat + GRU · PCA girdisi | 0.72 | 0.42 | %11 | 11.4 s | 2/26 | 10/23 (12.1s) | 1/7 (22.4s) | 3/4 (0.7s) | 2/2 (7.3s) | %81 | ML4ITS/mtad-gat-pytorch |
| GDN | Öğrenilen sensör grafiği | 0.71 | 0.39 | %8 | 11.8 s | 2/26 | 6/23 (12.8s) | 1/7 (21.9s) | 3/4 (0.6s) | 1/2 (6.7s) | %81 | d-ailin/GDN |
| LSTM-AE+PCA | Yeniden yapılandırma · PCA girdisi | 0.70 | 0.37 | %8 | 11.4 s | 1/26 | 8/23 (12.8s) | 0/7 | 3/4 (0.8s) | 1/2 (10.3s) | %81 | bu çalışma |
| GDN+PCA | Öğrenilen sensör grafiği · PCA girdisi | 0.70 | 0.40 | %8 | 10.3 s | 0/26 | 3/23 (12.9s) | 1/7 (22.6s) | 3/4 (1.4s) | 1/2 (10.5s) | %81 | d-ailin/GDN |
| VQRAE+PCA | Robust varyasyonel QRNN · PCA girdisi | 0.68 | 0.31 | %8 | 2.1 s | 1/26 | 0/23 | 0/7 | 3/4 (1.7s) | 1/2 (6.7s) | %81 | tungk/Bi-VQRAE |
| USAD+PCA | Adversarial AE · PCA girdisi | 0.68 | 0.27 | %0 | – | 0/26 | 0/23 | 0/7 | 0/4 | 0/2 | %83 | manigalati/usad |
| USAD | Adversarial AE | 0.67 | 0.25 | %0 | – | 0/26 | 0/23 | 0/7 | 0/4 | 0/2 | %89 | manigalati/usad |
| VQRAE | Robust varyasyonel QRNN | 0.67 | 0.24 | %0 | – | 0/26 | 0/23 | 0/7 | 0/4 | 0/2 | %86 | tungk/Bi-VQRAE |
| IO-GRU | Girdi-çıktı, GRU | 0.62 | 0.29 | %8 | 9.2 s | 1/26 | 2/23 (13.8s) | 1/7 (25.0s) | 3/4 (0.7s) | 2/2 (9.2s) | %78 | bu çalışma |
| IO-ARX | Girdi-çıktı, doğrusal | 0.57 | 0.21 | %8 | 7.2 s | 0/26 | 3/23 (13.6s) | 0/7 | 3/4 (0.6s) | 0/2 | %64 | bu çalışma |

> Nonlineer PCA (**S-NLPCA**, **NLPCA-AE**) tüm denetimsiz yöntemler arasında birinci oldu; onu resmî **TranAD (0.78)** izliyor. Tüm denetimsiz yöntemler dar bir aralıkta kalıyor ve hiçbiri motor arızasını ~10 s'den önce yakalayamıyor — bu sonuç güncel zaman serisi AD eleştirileriyle uyumludur (Sarfraz ve ark., ICML 2024; Liu & Paparrizos, NeurIPS 2024 TSB-AD).

### PCA Ön İşlemesi Derin Zamansal Modellere Yardımcı Oluyor mu?

| Derin Zamansal Model | Ham 40 Sinyal | +PCA (15–16 bileşen) | +Sparse PCA | Fark (PCA − Ham) |
| --- | :---: | :---: | :---: | :---: |
| GRU-Forecast | 0.741 | 0.739 | 0.732 | `-0.002` |
| LSTM-AE | 0.749 | 0.704 | – | `-0.045` |
| USAD | 0.671 | 0.683 | – | `+0.012` |
| TranAD | 0.778 | 0.747 | 0.744 | `-0.031` |
| MTAD-GAT | 0.750 | 0.725 | – | `-0.025` |
| GDN | 0.706 | 0.704 | – | `-0.002` |
| VQRAE | 0.665 | 0.685 | – | `+0.020` |

40 sinyallik bu ölçekte derin zamansal modellere 15–16 PCA (veya Sparse PCA) bileşeni vermek yalnızca USAD ve VQRAE'yi hafif iyileştirirken TranAD, LSTM-AE ve MTAD-GAT'ı kötüleştiriyor. 200+ kanallı telemetrilerde ise bellek/hız için gerekli olabilir (ör. MTAD-GAT 124 ham sütunla 8 GB GPU'da bellek yetersizliğine düştü).

---

## Kök Neden Analizi (RCA)

Her arıza tipinde en sık ilk-5 atfa giren ilk 3 fiziksel sinyal (parantez içinde uçuş sayısı):

| Arıza Tipi | S-NLPCA (Yeniden Yapılandırma) | Sparse PCA (%89 Doğruluk) | XGBoost (TreeSHAP) |
| --- | --- | --- | --- |
| Motor | `vfr_hud/throttle` (23)<br>`rc-out/channels2` (22)<br>`nav_info-errors/alt_error` (7) | `vfr_hud/throttle` (23)<br>`rc-out/channels2` (22)<br>`der/roll_err` (7) | `vfr_hud/throttle` (23)<br>`rc-out/channels2` (23)<br>`rc-out/channels4` (22) |
| Aileron | `rc-out/channels4` (5)<br>`rc-out/channels3` (3)<br>`nav_info-errors/alt_error` (3) | `rc-out/channels4` (4)<br>`rc-out/channels3` (4)<br>`der/roll_err` (4) | `rc-out/channels4` (7)<br>`nav_info-errors/alt_error` (6)<br>`imu-data_raw/angular_velocity.x` (6) |
| Elevatör | `der/pitch_err` (2)<br>`nav_info-pitch/commanded` (1)<br>`rc-out/channels1` (1) | `der/pitch_err` (2)<br>`nav_info-errors/alt_error` (1)<br>`rc-out/channels1` (1) | `nav_info-errors/alt_error` (2)<br>`rc-out/channels4` (2)<br>`vfr_hud/throttle` (2) |
| Rudder | `rc-out/channels4` (4)<br>`rc-out/channels3` (3)<br>`imu-data/linear_acceleration.y` (3) | `der/roll_err` (4)<br>`rc-out/channels3` (3)<br>`rc-out/channels4` (3) | `rc-out/channels4` (4)<br>`rc-out/channels3` (4)<br>`nav_info-errors/alt_error` (3) |

Üç yöntem de gerçek fiziksel arıza zincirini yakalıyor — motor arızasında otopilot gazı (`vfr_hud/throttle`, `rc-out/channels2`) artırırken tırmanma ve yer hızı çöküyor. **Sparse PCA (%89)** en yüksek arıza tipi ayrıştırma doğruluğunu sunarak açıklanabilirlik gerektiğinde Katman 1 için güçlü bir tamamlayıcı oluyor.

---

## Veri Kalitesi Keşfi: Sürüm 1 → Sürüm 2

ICC bağlam denetimi sırasında ALFA veri setinde kritik bir sorun keşfedildi: **hava hızı sensörü 47 uçuşun 34'ünde sürekli `0` veriyor** (yalnızca Temmuz 2018 oturumlarında çalışıyor). İki kanal daha donmuş bulundu (dikey hız hedefi 44/47, bir servo kanalı 45/47 uçuşta). Sürüm 2, eğitim uçuşlarının >%50'sinde donmuş (`std < 1e-6`) her sinyali otomatik eliyor (`FROZEN_FRAC = 0.5`), fizik türetilmiş hız sinyallerinde GPS yer hızına geçiyor ve tüm deneyleri baştan çalıştırıyor (v1 sonuçları `results_v1/` altında arşivli):

| Yöntem | AUROC (v1) | AUROC (v2) | Motor (v1) | Motor (v2) |
| --- | :---: | :---: | :---: | :---: |
| PCA-SPE | 0.80 | 0.75 | 15/23 (9.2s) | 14/23 (11.9s) |
| SparsePCA | 0.80 | 0.73 | 15/23 (8.9s) | 13/23 (11.9s) |
| S-NLPCA | 0.78 | 0.80 | 11/23 (10.5s) | 15/23 (10.7s) |
| NLPCA-AE | 0.77 | 0.79 | 11/23 (9.3s) | 15/23 (11.3s) |
| TranAD | 0.70 | 0.78 | 4/23 (14.1s) | 3/23 (14.7s) |
| TranAD+PCA | 0.77 | 0.75 | 13/23 (12.6s) | 13/23 (12.5s) |
| MTAD-GAT | 0.74 | 0.75 | 11/23 (12.2s) | 14/23 (11.5s) |
| SUP-XGB | 0.94 | 0.94 | 23/23 (0.7s) | 23/23 (0.9s) |

### Öznitelik İndirgeme Hunisi ve Kürasyon Ablasyonu

| Ham Sayısal | Sabit Olmayan | Kopyasız | `\|r\| > 0.99` Birleşince | Fiziksel Küme (`phys`) | PCA (%95 Varyans) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **392** | **131** (261 sabit) | **124** | **77** | **40** (bağlam, sızıntı, donmuş ✕) | **15–16** |

| Öznitelik Kümesi | PCA-SPE AUROC | PCA-SPE Motor | XGBoost AUROC | XGBoost ≤5 s |
| --- | :---: | :---: | :---: | :---: |
| Tüm 124 sütun (naif) | 0.69 | 0/23 | – | – |
| **Fiziksel küme (`phys`, seçilen)** | 0.75 | 14/23 (11.9s) | 0.94 | %78 |
| Fiziksel + korelasyon budama (`\|r\|>0.99`) | 0.70 | 13/23 (12.5s) | 0.88 | %75 |
| Fiziksel + fizik türetilmiş (`phys_plus`) | 0.75 | 14/23 (11.7s) | 0.93 | %81 |

- **ALFA uçuş dağılımı (`alfa_loader.py`):** Toplam 47 otonom uçuş — **11 normal/etiketsiz** (10 `no_failure` + 1 `no_ground_truth`) ve **36 etiketli arızalı** (23 motor, 7 aileron [1 çift aileron dâhil], 4 rudder [1 karma `rudder_zero__left_aileron` dâhil], 2 elevatör). 26 uçuş ≥10 m irtifa kaybı hata durumuna giriyor (motor arızasından sonra medyan ~7 s).
- **Öncül testi:** Arızadan önceki 10 s penceresi tüm modellerde normal uçuştan ayırt edilemiyor (`AUROC 0.40–0.53`); ALFA'daki ani arıza enjeksiyonu nedeniyle hedef **hata öncesi erken uyarı** olmalıdır.

<details>
<summary><strong>Ayrıntılı Öznitelik Kümesi Ablasyon Tablosu (phys / phys_pruned / phys_plus × dedektörler)</strong></summary>

<br />

| Küme | Yöntem | AUROC | ≤5 s | Hata Öncesi | Motor | Aileron | Rudder |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `phys` | PCA-SPE | 0.75 | %17 | 6/26 | 14/23 (11.9s) | 1/7 (12.8s) | 4/4 (0.4s) |
| `phys` | SparsePCA | 0.73 | %17 | 6/26 | 13/23 (11.9s) | 1/7 (12.9s) | 4/4 (0.4s) |
| `phys` | TranAD+PCA | 0.75 | %11 | 5/26 | 13/23 (12.5s) | 1/7 (13.0s) | 3/4 (0.5s) |
| `phys` | SUP-XGB | 0.94 | %78 | 24/26 | 23/23 (0.9s) | 4/7 (4.7s) | 3/4 (1.5s) |
| `phys` | ENS_SUP-XGB\|SparsePCA | 0.91 | %69 | 24/26 | 23/23 (1.2s) | 3/7 (12.5s) | 4/4 (0.4s) |
| `phys` | ENS_PCA-SPE+TranAD+PCA | 0.76 | %14 | 6/26 | 14/23 (12.0s) | 1/7 (12.8s) | 4/4 (0.4s) |
| `phys_pruned` | PCA-SPE | 0.70 | %11 | 5/26 | 13/23 (12.5s) | 1/7 (13.3s) | 4/4 (0.4s) |
| `phys_pruned` | SparsePCA | 0.69 | %11 | 5/26 | 13/23 (12.5s) | 1/7 (13.4s) | 4/4 (0.4s) |
| `phys_pruned` | TranAD+PCA | 0.71 | %11 | 5/26 | 13/23 (12.0s) | 1/7 (14.4s) | 3/4 (0.5s) |
| `phys_pruned` | SUP-XGB | 0.88 | %75 | 24/26 | 23/23 (1.0s) | 2/7 (10.1s) | 2/4 (1.5s) |
| `phys_pruned` | ENS_SUP-XGB\|SparsePCA | 0.82 | %47 | 20/26 | 22/23 (3.3s) | 1/7 (13.4s) | 4/4 (0.4s) |
| `phys_pruned` | ENS_PCA-SPE+TranAD+PCA | 0.71 | %11 | 5/26 | 13/23 (12.2s) | 1/7 (13.4s) | 4/4 (0.4s) |
| `phys_plus` | PCA-SPE | 0.75 | %17 | 6/26 | 14/23 (11.7s) | 1/7 (12.7s) | 4/4 (0.4s) |
| `phys_plus` | SparsePCA | 0.75 | %14 | 5/26 | 13/23 (11.9s) | 1/7 (6.3s) | 4/4 (0.4s) |
| `phys_plus` | TranAD+PCA | 0.74 | %11 | 5/26 | 13/23 (12.5s) | 1/7 (13.0s) | 4/4 (0.5s) |
| `phys_plus` | SUP-XGB | 0.93 | %81 | 24/26 | 23/23 (0.9s) | 4/7 (4.6s) | 3/4 (1.2s) |
| `phys_plus` | ENS_SUP-XGB\|SparsePCA | 0.91 | %72 | 23/26 | 23/23 (1.1s) | 3/7 (9.1s) | 4/4 (0.4s) |
| `phys_plus` | ENS_PCA-SPE+TranAD+PCA | 0.75 | %11 | 5/26 | 13/23 (12.5s) | 1/7 (12.9s) | 4/4 (0.4s) |

</details>

---

## Deney Protokolü ve Literatür Dayanakları

- **Uçuş Bazlı 5 Katlı Çapraz Doğrulama [29]:** Arıza tipleri katlara dengeli dağıtıldı; aynı uçuş asla hem eğitim hem testte yer almaz.
- **Doğrulama Bölmesi:** Eğitim uçuşlarının %20'si erken durdurma, kanal bazlı medyan/IQR ölçekleme ve eşik kalibrasyonu için ayrıldı.
- **Ortak Artık Arayüzü:** Her yöntem orijinal z-skorlu uzayda işaretli artık üretir; AUROC, gecikme ve kök neden aynı kodla ölçülür.
- **Sıkı Metrikler:** Nokta bazlı AUROC/AUPRC (**point-adjust yok** [31][32]), ≤2 FA sabit bütçeli olay metrikleri ve birini-dışarıda-bırak (LOO) kosinüs merkezli kök neden sınıflaması.

<details>
<summary><strong>Tüm 17 Mühendislik Kararı ve Literatür Dayanağı Tablosu ([1]–[46])</strong></summary>

<br />

| Karar | Dayanak | Tür |
| --- | --- | --- |
| Sabit ve birebir kopya sütunları atmak | Değişken seçiminde bilgi taşımayan değişkenlerin elenmesi [1]; korelasyon tabanlı fazlalık analizi [2]. | Literatür |
| Korelasyonlu sensörleri PCA'dan önce budamamak | PCA tabanlı izleme ve sensör doğrulama, korelasyonlu sensörler arasındaki analitik yedekliliği kullanır: arızalı sensör diğerlerinden yeniden yapılandırılarak bulunur [3][4]. Guyon & Elisseeff de korelasyonlu değişkenlerin gereksiz olmayabileceğini belirtir [1]. Deney: budama PCA-SPE'nin AUROC'unu 0.75'ten 0.70'e düşürdü. | Literatür + veri |
| Q (SPE) istatistiği ile skor | Kalıntı tabanlı kontrol limiti [5]; SPE/T² ile süreç izleme [4]. | Literatür |
| Bileşen sayısı: %95 kümülatif varyans | Kümülatif varyans kuralı [6]. Valle ve ark. bu kuralı öznel bulup yeniden yapılandırma hatası varyansı (VRE) ölçütünü önerir [7]; bu bir sınırlama olarak not edildi. | Literatür |
| Bağlam sinyallerini (konum, irtifa seviyesi, basınç, sıcaklık, manyetometre) ayırmak | Uçuş verisi anomali tespitinde uçuşlar faz veya bağlama göre hizalanıp karşılaştırılır [8][9][10][11]. Uçuşa özgü sinyalleri bulmak için sınıf içi korelasyon (ICC) kullanıldı [12][13]: konum, basınç, sıcaklık ve hedef koordinatlarında ICC ≈ 1. ICC'nin bu amaçla kullanımı literatürde bulunamadı. Deney: bu adım PCA-SPE'nin AUROC'unu 0.69'dan 0.75'e çıkardı. | Literatür + veri |
| Yöne bağlı sinyalleri (dünya çerçevesi hızlar, yön açısı, quaternion) çıkarmak | Dinamiğin gövde çerçevesinde ifade edilmesi uçuş mekaniğinin standardıdır [14][15]. Yön açısı ±180°'de sarmalanıp sahte sıçrama üretiyor. Bu sinyaller uçuş içinde sürekli değiştiği için ICC düşük; seçim ICC ile değil, çerçeve değişmezliği gerekçesiyle yapıldı. | Tasarım kararı |
| Donmuş sensörleri atmak (hava hızı 34/47 uçuşta 0) | PCA tabanlı sensör doğrulama literatürü donmuş ve kopuk sensörleri ayrı bir arıza sınıfı olarak ele alır [3]. Kural: eğitim uçuşlarının yarısından fazlasında donmuş sinyal atılır, ondan türeyen sinyaller de çıkarılır. %50 eşiği tasarım kararı. | Literatür + veri |
| Pilot kumandası (`rc-in`) ve mod kanallarını çıkarmak | Hedefi veya olay sonrası bilgiyi kodlayan özniteliklerden kaynaklanan sızıntı [16]. Güvenlik pilotu arızadan sonra müdahale ettiği için bu kanallar etiketi dolaylı olarak taşır. | Literatür |
| Takip hatası öznitelikleri (komut − ölçüm) ve IO-ARX artıkları | Analitik yedeklilik ve artık üretimi [17][18][19]. ALFA'da girdi-çıktı RLS modeliyle artık tabanlı tespit [20]. | Literatür |
| Enerji değişim hızı, koordineli dönüş hatası (`phys_plus`) | Toplam enerji ilkesi (TECS) [21]; enerji metrikleriyle uçuş verisinde anomali tespiti [22]; koordineli dönüş ilişkisi r = g·tanφ/V [14][15]. Deney: PCA-SPE'de ihmal edilebilir değişim (AUROC 0.746 → 0.753), XGBoost'ta küçük kayıp (0.940 → 0.934). Nihai modele alınmadı. | Literatür + veri |
| Mod geçişlerini kırpmak (ilk 5 s, son 3 s) | Çok modlu süreç izlemede modlar ve geçişler ayrı modellenir [23][24]; uçuş fazı tanıma [25]; mod değiştiren VAR modelleri [26]. Sabit bir kırpma süresi öneren kaynak bulunamadı. Süreler, normal uçuşlardaki en yüksek skorların ilk 2–3 s'de ve son anda çıkmasından seçildi. | Tasarım kararı |
| "Hata durumu" = ≥10 m irtifa kaybı | Kontrol kaybı (LOC) literatürü güvensiz durumu nicel zarflarla tanımlar [27][28]; bu zarflar irtifa değil, tutum ve aerodinamik temelli. Yayınlanmış bir İHA irtifa kaybı eşiği bulunamadı. | Tasarım kararı |
| Uçuş bazlı gruplu çapraz doğrulama | Yapısal bağımlılığı olan verilerde bloklu/gruplu doğrulama [29][30]. | Literatür |
| Point-adjust kullanmamak, olay bazlı ölçüm | Point-adjust skorları şişirir [31]; benchmark eleştirisi [32]; VUS [33]; olay bazlı değerlendirme [34]. "Sabit yanlış alarm bütçesinde gecikme" çerçevesi klasik değişim tespitindeki ortalama koşu uzunluğu fikrine yakın, ama bu tanım bu çalışmaya ait. | Literatür |
| Öncül testi (arızadan önceki 10 s) | Olumsuz olaylardan önceki öncüllerin aranması [35]; havacılıkta VAR tabanlı anomali tespiti [36]. | Literatür |
| Denetimli + yenilik dedektörü hibriti, VEYA füzyonu | Yenilik tespiti [37]; bilinen anomali etiketleriyle denetimsiz tespitin birleştirilmesi [38]; açık küme tanıma [39]; havacılıkta yarı denetimli açıklanabilir model [40]. İHA/havacılıkta VEYA füzyonu öneren bir kaynak bulunamadı; kural basitlik için seçildi. | Tasarım kararı |
| XGBoost, TreeSHAP, Sparse PCA | [41][42][43]; İHA uçuş verisinde seyrek alt uzayla anomali kaynağı bulma [44]. | Literatür |

</details>

---

## Depo Yapısı

```text
uav-anomaly-pca-benchmark/
├── docs/assets/                # Otomatik üretilen mimari, AUROC ve uçuş izi SVG grafikleri
├── patches/                    # İki satırlık uyumluluk yamaları: GDN (PyG>=2) & TranAD (PyTorch>=2)
├── scripts/
│   ├── download_data.sh        # CMU ALFA işlenmiş CSV veri setini indirir (CC0)
│   └── setup_repos.sh          # 5 resmî SOTA deposunu sabit commit'lerde indirir ve yamalar
├── alfa_loader.py              # 36 ROS topic'ini 10 Hz ortak ızgaraya hizalar, arıza anını çıkarır
├── eda.py & icc_context.py     # İndirgeme hunisi, PCA varyansı ve ICC bağlam doğrulaması
├── bench.py                    # Öznitelik kümeleri, kürasyon ve 29 denetimsiz varyant (24'ü ana tabloda)
├── supervised.py               # XGBoost erken uyarı katmanı, TreeSHAP kök neden & --holdout_kind
├── evaluate.py                 # Nokta bazlı, sabit FA olay, kök neden ve VEYA/toplam füzyonlar
├── build_report.py             # Tek dosya etkileşimli report.html üreticisi
├── build_readme.py             # docs/assets/*.svg, README.md (EN) ve README.tr.md (TR) üreticisi
├── run_all.sh / run_v2.sh / run_v3.sh  # Taşınabilir toplu deney koşu betikleri
├── results/                    # Güncel (v2) uçuş bazlı skorlar (*.pkl), summary.csv & report_data.json
├── results_v1/                 # Donmuş hava hızı düzeltmesi öncesi (v1) arşiv sonuçları
├── report.html                 # Etkileşimli SVG grafikli tarayıcı raporu
├── requirements.txt            # Çapraz platform Python bağımlılıkları
├── CITATION.cff & LICENSE      # GitHub atıf metadatası ve MIT Lisansı
```

---

## Kendi Verinize Uyarlama ve Sınırlamalar

**Kendi İHA / endüstriyel telemetriniz için:**
1. `eda.py` ile indirgeme hunisini ve uçuş başına standart sapma taramasını çalıştırıp donmuş sensörleri yakalayın.
2. Dinamik, komut, bağlam (`icc_context.py`) ve hedef sızdıran kanalları ayırın.
3. 10 s öncül AUROC testiyle önceden tahmin mi yoksa hata öncesi uyarı mı mümkün olduğunu doğrulayın.
4. `alfa_loader.py` yerine kendi yükleyicinizi koyun; `bench.py` / `supervised.py` / `evaluate.py`'yi aynen çalıştırın ve mutlaka `--holdout_kind` ile görülmemiş arıza testi yapın.

**Sınırlamalar:**
- **Küçük örneklem:** 36 etiketli arızalı uçuş (bazı tiplerde 2–7 uçuş), tek tohum (`SEED=0`); ±0.03 AUROC farkları gürültü aralığındadır.
- **Resmî varsayılanlar:** Derin modeller resmî depo varsayılanlarıyla koşuldu; GDN (PyG ≥2) ve TranAD (PyTorch ≥2) için iki satırlık yamalar uygulandı (`patches/`); VQRAE saf PyTorch yolunu kullanır.
- **Bütçe işletim noktası:** ≤2 FA olay metrikleri adil kıyaslama için sabit FA işletim noktasını yansıtır (doğrulama eşiği metrikleri `results/phys/summary.csv` dosyasındadır).
- **Eksik hava hızı:** 34/47 uçuşta donmuş olduğu için çıkarıldı; sağlıklı hava hızı sensörlü araçlarda motor arızası daha da erken yakalanabilir.

---

## Kaynakça, Atıf ve Lisans

<details>
<summary><strong>Tam Doğrulanmış Kaynakça (46 Literatür Kaynağı + 8 Karşılaştırılan Yöntem Makalesi)</strong></summary>

<br />

*Kaynak 1–45 künyeleri Crossref DOI kayıtlarından veya yayıncı sayfalarından kontrol edilmiştir; 46 numaralı kaynak DOI ile kontrol edilmemiştir.*

1. Guyon, I., Elisseeff, A. (2003). An Introduction to Variable and Feature Selection. *JMLR* 3:1157–1182. jmlr.org/papers/v3/guyon03a.html
2. Hall, M. A. (1999). Correlation-based Feature Selection for Machine Learning. Doktora tezi, Univ. of Waikato.
3. Dunia, R., Qin, S. J., Edgar, T. F., McAvoy, T. J. (1996). Identification of faulty sensors using principal component analysis. *AIChE J.* 42(10):2797–2812. doi:10.1002/aic.690421011
4. Qin, S. J. (2003). Statistical process monitoring: basics and beyond. *J. Chemometrics* 17(8–9):480–502. doi:10.1002/cem.800
5. Jackson, J. E., Mudholkar, G. S. (1979). Control Procedures for Residuals Associated With Principal Component Analysis. *Technometrics* 21(3):341–349. doi:10.1080/00401706.1979.10489779
6. Jolliffe, I. T. (2002). *Principal Component Analysis*, 2. baskı. Springer. doi:10.1007/b98835
7. Valle, S., Li, W., Qin, S. J. (1999). Selection of the Number of Principal Components. *Ind. Eng. Chem. Res.* 38(11):4389–4401. doi:10.1021/ie990110i
8. Li, L., Das, S., Hansman, R. J., Palacios, R., Srivastava, A. N. (2015). Analysis of Flight Data Using Clustering Techniques for Detecting Abnormal Operations. *J. Aerosp. Inf. Syst.* 12(9):587–598. doi:10.2514/1.I010329
9. Das, S., Matthews, B. L., Srivastava, A. N., Oza, N. C. (2010). Multiple kernel learning for heterogeneous anomaly detection. *KDD '10*, 47–56. doi:10.1145/1835804.1835813
10. Basora, L., Olive, X., Dubot, T. (2019). Recent Advances in Anomaly Detection Methods Applied to Aviation. *Aerospace* 6(11):117. doi:10.3390/aerospace6110117
11. Matthews, B. ve ark. (2013). Discovering Anomalous Aviation Safety Events Using Scalable Data Mining Algorithms. *J. Aerosp. Inf. Syst.* 10(10):467–475. doi:10.2514/1.I010080
12. Shrout, P. E., Fleiss, J. L. (1979). Intraclass correlations: uses in assessing rater reliability. *Psychol. Bull.* 86(2):420–428. doi:10.1037/0033-2909.86.2.420
13. Koo, T. K., Li, M. Y. (2016). A Guideline of Selecting and Reporting Intraclass Correlation Coefficients. *J. Chiropr. Med.* 15(2):155–163. doi:10.1016/j.jcm.2016.02.012
14. Beard, R. W., McLain, T. W. (2012). *Small Unmanned Aircraft: Theory and Practice*. Princeton Univ. Press. doi:10.1515/9781400840601
15. Stevens, B. L., Lewis, F. L., Johnson, E. N. (2015). *Aircraft Control and Simulation*, 3. baskı. Wiley. doi:10.1002/9781119174882
16. Kaufman, S., Rosset, S., Perlich, C., Stitelman, O. (2012). Leakage in data mining: formulation, detection, and avoidance. *ACM TKDD* 6(4):15. doi:10.1145/2382577.2382579
17. Chow, E. Y., Willsky, A. S. (1984). Analytical redundancy and the design of robust failure detection systems. *IEEE TAC* 29(7):603–614. doi:10.1109/TAC.1984.1103593
18. Frank, P. M. (1990). Fault diagnosis in dynamic systems using analytical and knowledge-based redundancy. *Automatica* 26(3):459–474. doi:10.1016/0005-1098(90)90018-D
19. Isermann, R. (2006). *Fault-Diagnosis Systems*. Springer. doi:10.1007/3-540-30368-5
20. Keipour, A., Mousaei, M., Scherer, S. (2019). Automatic Real-time Anomaly Detection for Autonomous Aerial Vehicles. *ICRA 2019*, 5679–5685. doi:10.1109/ICRA.2019.8794286
21. Lambregts, A. A. (1983). Vertical flight path and speed control autopilot design using total energy principles. AIAA 83-2239. doi:10.2514/6.1983-2239
22. Puranik, T. G., Mavris, D. N. (2018). Anomaly Detection in General-Aviation Operations Using Energy Metrics and Flight-Data Records. *J. Aerosp. Inf. Syst.* 15(1):22–36. doi:10.2514/1.I010582
23. Zhao, S. J., Zhang, J., Xu, Y. M. (2004). Monitoring of Processes with Multiple Operating Modes through Multiple PCA Models. *Ind. Eng. Chem. Res.* 43(22):7025–7035. doi:10.1021/ie0497893
24. Ge, Z., Song, Z. (2009). Multimode process monitoring based on Bayesian method. *J. Chemometrics* 23(12):636–650. doi:10.1002/cem.1262
25. Sun, J., Ellerbroek, J., Hoekstra, J. (2017). Flight Extraction and Phase Identification for Large ADS-B Datasets. *J. Aerosp. Inf. Syst.* 14(10):566–572. doi:10.2514/1.I010520
26. Melnyk, I. ve ark. (2016). Semi-Markov switching vector autoregressive model-based anomaly detection in aviation systems. *KDD '16*. doi:10.1145/2939672.2939789
27. Wilborn, J. E., Foster, J. V. (2004). Defining Commercial Transport Loss-of-Control: A Quantitative Approach. AIAA 2004-4811. doi:10.2514/6.2004-4811
28. Belcastro, C. M., Foster, J. V. (2010). Aircraft Loss-of-Control Accident Analysis. AIAA 2010-8004. doi:10.2514/6.2010-8004
29. Roberts, D. R. ve ark. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40(8):913–929. doi:10.1111/ecog.02881
30. Bergmeir, C., Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Inf. Sci.* 191:192–213. doi:10.1016/j.ins.2011.12.028
31. Kim, S., Choi, K., Choi, H.-S., Lee, B., Yoon, S. (2022). Towards a Rigorous Evaluation of Time-Series Anomaly Detection. *AAAI* 36(7):7194–7201. doi:10.1609/aaai.v36i7.20680
32. Wu, R., Keogh, E. J. (2021). Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress. *IEEE TKDE*. doi:10.1109/TKDE.2021.3112126
33. Paparrizos, J. ve ark. (2022). Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection. *PVLDB* 15(11):2774–2787. doi:10.14778/3551793.3551830
34. Hundman, K. ve ark. (2018). Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding. *KDD '18*, 387–395. doi:10.1145/3219819.3219845
35. Janakiraman, V. M. (2018). Explaining Aviation Safety Incidents Using Deep Temporal Multiple Instance Learning. *KDD '18*, 406–415. doi:10.1145/3219819.3219871
36. Melnyk, I., Matthews, B., Valizadegan, H., Banerjee, A., Oza, N. (2016). Vector Autoregressive Model-Based Anomaly Detection in Aviation Systems. *J. Aerosp. Inf. Syst.* 13(4):161–173. doi:10.2514/1.I010394
37. Pimentel, M. A. F., Clifton, D. A., Clifton, L., Tarassenko, L. (2014). A review of novelty detection. *Signal Processing* 99:215–249. doi:10.1016/j.sigpro.2013.12.026
38. Görnitz, N., Kloft, M., Rieck, K., Brefeld, U. (2013). Toward Supervised Anomaly Detection. *JAIR* 46:235–262. doi:10.1613/jair.3623
39. Scheirer, W. J., Rocha, A., Sapkota, A., Boult, T. E. (2013). Toward Open Set Recognition. *IEEE TPAMI* 35(7):1757–1772. doi:10.1109/TPAMI.2012.256
40. Memarzadeh, M., Akbari Asanjan, A., Matthews, B. (2022). Robust and Explainable Semi-Supervised Deep Learning Model for Anomaly Detection in Aviation. *Aerospace* 9(8):437. doi:10.3390/aerospace9080437
41. Chen, T., Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*, 785–794. doi:10.1145/2939672.2939785
42. Lundberg, S. M. ve ark. (2020). From local explanations to global understanding with explainable AI for trees. *Nat. Mach. Intell.* 2(1):56–67. doi:10.1038/s42256-019-0138-9
43. Zou, H., Hastie, T., Tibshirani, R. (2006). Sparse Principal Component Analysis. *JCGS* 15(2):265–286. doi:10.1198/106186006X113430
44. He, Y., Peng, Y., Wang, S., Liu, D., Leong, P. H. W. (2018). A Structured Sparse Subspace Learning Algorithm for Anomaly Detection in UAV Flight Data. *IEEE TIM* 67(1):90–100. doi:10.1109/TIM.2017.2754698
45. Keipour, A., Mousaei, M., Scherer, S. (2021). ALFA: A dataset for UAV fault and anomaly detection. *IJRR* 40(2–3):515–520. doi:10.1177/0278364920966642
46. Kramer, M. A. (1991). Nonlinear principal component analysis using autoassociative neural networks. *AIChE J.* 37(2):233–243.

**Karşılaştırılan yöntemler:** TranAD (Tuli ve ark., VLDB 2022), USAD (Audibert ve ark., KDD 2020), MTAD-GAT (Zhao ve ark., ICDM 2020), GDN (Deng & Hooi, AAAI 2021), VQRAE (Kieu ve ark., ICDE 2022), LSTM-NDT (Hundman ve ark., KDD 2018 [34]), Kernel PCA (Hoffmann, Pattern Recognition 2007), PCA-AAE (Ali & Almisbahi, Electronics 2025).

</details>

### Atıf (Citation)

Bu karşılaştırmayı veya veri kürasyon hattını çalışmanızda kullanırsanız şu şekilde atıf verebilirsiniz (veya GitHub sağ panelindeki **"Cite this repository"** düğmesini kullanabilirsiniz):

```bibtex
@software{bayramoglu2026uav_anomaly_pca_benchmark,
  author  = {Bayramoğlu, Berkay},
  title   = {UAV Anomaly PCA Benchmark: PCA-Family Subspace Methods vs. Deep Time-Series Detectors on ALFA},
  year    = {2026},
  url     = {https://github.com/Berkaybbayramoglu/uav-anomaly-pca-benchmark},
  license = {MIT}
}
```

### Lisans ve Atıflar

- **Kod ve Karşılaştırma Hattı:** [MIT Lisansı](LICENSE) altında sunulmaktadır.
- **ALFA Veri Seti:** CMU AirLab, [CC0 (Kamu Malı)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963) [45].
- **Üçüncü Taraf Resmî Modeller:** `TranAD`, `GDN`, `mtad-gat-pytorch`, `Bi-VQRAE` ve `usad` kendi depolarının lisanslarına tabidir ve `scripts/setup_repos.sh` ile isteğe bağlı indirilir.

---

<div align="center">
<sub><strong>Anahtar Kelimeler:</strong> İHA anomali tespiti · UAV anomaly detection · ALFA veri seti · PCA · Sparse PCA · NLPCA · TranAD · GDN · MTAD-GAT · USAD · VQRAE · XGBoost · TreeSHAP · kök neden analizi · erken uyarı · çok değişkenli zaman serisi</sub>
</div>
