# İHA uçuş verisinde anomali tespiti: PCA türevleri ve derin dedektörlerin karşılaştırması

ALFA (CMU AirLab, sabit kanatlı İHA, 47 uçuş) veri seti üzerinde boyut indirgeme (PCA ailesi), anomali tespiti, kök neden analizi ve erken uyarı yöntemlerinin aynı veri, aynı bölme ve aynı metriklerle karşılaştırması. Literatürdeki yöntemlerin bir araya toplanıp tek bir test düzeneğinde çalıştırıldığı bir öğrenme projesidir.

*Benchmark of PCA-family dimensionality reduction and deep multivariate time-series anomaly detectors (TranAD, GDN, MTAD-GAT, VQRAE, USAD, LSTM/GRU) for fault detection, root cause analysis and early warning on the ALFA UAV dataset.*

Ayrıntılı rapor (grafikler, karar tablosu, kaynakça): [`report.html`](report.html), tarayıcıda açın.

## Karşılaştırılan yöntemler

| Grup | Yöntem | Kaynak |
|---|---|---|
| PCA ailesi | PCA-SPE (Q istatistiği), Sparse PCA, Kernel PCA | scikit-learn |
| Nonlineer PCA | NLPCA-AE (Kramer 1991), S-NLPCA (L1 seyrek NLPCA) | bu çalışma |
| PCA + adversarial | PCA-AAE | bu çalışma (makalenin kodu yok) |
| Fizik yapılı | IO-ARX, IO-GRU (komut → tepki artığı) | bu çalışma |
| Derin zaman serisi | TranAD, GDN, MTAD-GAT, Bi-VQRAE, USAD | yazarların resmî GitHub kodları |
| Derin taban çizgisi | LSTM-AE, GRU-Forecast (LSTM-NDT tarzı) | bu çalışma |
| Ön işleme olarak PCA | `<model>+PCA`, `<model>+SPCA` | bütün zamansal modeller için |
| Denetimli | XGBoost + TreeSHAP kök neden | bu çalışma |
| Füzyon | XGBoost VEYA S-NLPCA (nihai model) | bu çalışma |

## Protokol

- 5 katlı, **uçuş bazlı** çapraz doğrulama; arıza tipleri katlara dengeli dağıtılır.
- Eğitim yalnızca normal veriyle: normal uçuşlar ve arızalı uçuşların arıza öncesi kısmı.
- Her yöntem orijinal sinyal uzayında işaretli artık üretir. Sinyal başına hata doğrulama medyanı ve IQR ile normalize edilir, ortalanır, 1 s nedensel ortalamadan geçirilir. Kök neden atfı da bu sinyal başına hatadan okunur.
- Metrikler: point-adjust **olmadan** AUROC/AUPRC; 47 uçuşta en fazla 2 yanlış alarmlı uçuş bütçesinde ilk 5 s'de tespit, medyan gecikme, "hata durumundan" (≥10 m irtifa kaybı) önce uyarı; görülmemiş arıza tipi testi.

## Veri hazırlığı (en büyük kazanç burada)

392 ham sütun → 131 sabit olmayan → 124 kopyasız → **40 fiziksel sinyal**. Atılanlar:
- **Bağlam sinyalleri:** konum, irtifa seviyesi, basınç, sıcaklık, manyetometre, yön açısı, dünya çerçevesi hızlar.
- **Sızıntı:** pilot kumandası `rc-in`.
- **Donmuş sensörler:** hava hızı sensörü 34/47 uçuşta 0'da donmuş.

Eklenenler: komut − ölçüm takip hataları. Bu adımlar PCA-SPE'nin AUROC'unu 0.69'dan 0.75'e çıkardı. Korelasyonlu sinyalleri PCA'dan önce budamak ise performansı düşürüyor.

## Sonuçlar (fiziksel öznitelik kümesi)

| Yöntem | AUROC | AUPRC | ≤5 s tespit | Hata durumundan önce uyarı | Motor arızası | Kök neden doğruluğu |
|---|---|---|---|---|---|---|
| SUP-XGB (denetimli) | 0.94 | 0.88 | %78 | 24/26 | 23/23 (0.9s) | %83 |
| **XGBoost VEYA S-NLPCA (nihai)** | 0.91 | 0.80 | %69 | **25/26** | 23/23 (1.2s) | %83 |
| S-NLPCA | 0.80 | 0.53 | %17 | 7/26 | 15/23 (10.7s) | %83 |
| NLPCA-AE | 0.79 | 0.53 | %14 | 7/26 | 15/23 (11.3s) | %83 |
| TranAD | 0.78 | 0.46 | %8 | 1/26 | 3/23 (14.7s) | %86 |
| MTAD-GAT | 0.75 | 0.44 | %17 | 5/26 | 14/23 (11.5s) | %86 |
| LSTM-AE | 0.75 | 0.42 | %8 | 1/26 | 6/23 (13.0s) | %86 |
| TranAD+PCA | 0.75 | 0.46 | %11 | 5/26 | 13/23 (12.5s) | %69 |
| PCA-SPE | 0.75 | 0.46 | %17 | 6/26 | 14/23 (11.9s) | %89 |
| KernelPCA | 0.74 | 0.39 | %8 | 1/26 | 1/23 (12.5s) | %89 |
| GRU-Forecast | 0.74 | 0.43 | %11 | 3/26 | 10/23 (12.2s) | %89 |
| SparsePCA | 0.73 | 0.44 | %17 | 6/26 | 13/23 (11.9s) | %89 |
| PCA-AAE | 0.73 | 0.42 | %8 | 3/26 | 7/23 (12.9s) | %72 |
| GDN | 0.71 | 0.39 | %8 | 2/26 | 6/23 (12.8s) | %81 |
| USAD | 0.67 | 0.25 | %0 | 0/26 | 0/23 | %89 |
| VQRAE | 0.67 | 0.24 | %0 | 0/26 | 0/23 | %86 |
| IO-GRU | 0.62 | 0.29 | %8 | 1/26 | 2/23 (13.8s) | %78 |
| IO-ARX | 0.57 | 0.21 | %8 | 0/26 | 3/23 (13.6s) | %64 |

Tam tablo: [`results/phys/summary.csv`](results/phys/summary.csv). Diğer öznitelik kümeleri `results/all`, `results/phys_pruned` ve `results/phys_plus` altında.

**Görülmemiş arıza testi:** her arıza tipi eğitimden tamamen çıkarılarak test edildi. XGBoost tek başına 14/36 arıza yakaladı, XGBoost VEYA S-NLPCA füzyonu 25/36.

**Öncül:** arızadan önceki 10 s'de öncül sinyal yok (AUROC 0.40–0.53). ALFA'da arızalar ani olarak enjekte edildiği için "erken uyarı", arızayı hemen yakalayıp hata durumundan önce uyarmak olarak tanımlandı.

## Kurulum ve çalıştırma

```bash
pip install numpy pandas scikit-learn torch torch-geometric xgboost matplotlib
bash scripts/download_data.sh      # ALFA verisi -> data/processed (~850 MB)
bash scripts/setup_repos.sh        # resmî yöntem repoları -> repos/ (sabit commit + uyumluluk yamaları)

python alfa_loader.py                                  # 10 Hz birleşik önbellek: data/alfa_10hz.pkl
python eda.py                                          # indirgeme hunisi, PCA varyansı
python icc_context.py                                  # ICC ile bağlam sinyali analizi
python bench.py --features phys                        # denetimsiz yöntemler (tümü)
python bench.py --features phys --methods PCA-SPE S-NLPCA   # yalnız seçilenler
python supervised.py --features phys                   # XGBoost + TreeSHAP
python supervised.py --features phys --holdout_kind engine  # görülmemiş arıza testi
FS=phys python evaluate.py                             # metrikler + füzyonlar -> results/phys/summary.csv
python build_report.py                                 # report.html
```

`run_v3.sh` bütün deneyleri sırayla çalıştırır (RTX 4070 8 GB ile ~2 saat).

## Dosyalar

| Dosya | İçerik |
|---|---|
| `alfa_loader.py` | 36 ROS topic'ini 10 Hz tek tabloya hizalar, arıza anı etiketlerini çıkarır |
| `bench.py` | öznitelik kümeleri, ön işleme, bütün denetimsiz yöntemler, ortak protokol |
| `supervised.py` | XGBoost erken uyarı katmanı, TreeSHAP kök neden, `--holdout_kind`, `--sub spca` |
| `evaluate.py` | AUROC/AUPRC, bütçe bazlı olay metrikleri, kök neden değerlendirmesi, füzyonlar |
| `eda.py`, `icc_context.py` | veri keşfi |
| `build_report.py`, `report_template.html`, `report.html` | rapor |
| `results/` | her yöntemin uçuş başına skorları (`*.pkl`) ve özet tablolar |
| `results_v1/` | hava hızı sensörü düzeltmesinden **önceki** sonuçlar; karşılaştırma için tutuldu, güncel değil |
| `patches/` | GDN (PyG ≥2) ve TranAD (torch ≥2) için tek satırlık uyumluluk yamaları |

## Notlar

- Küçük veri: 37 arızalı uçuş, bazı tiplerde 2–7 örnek. Tek tohum kullanıldı; ±0.03 AUROC farklarını anlamlı saymayın.
- Hiperparametreler resmî repoların varsayılanları; yöntem başına ayar yapılmadı.
- VQRAE'nin cupy QRNN çekirdeği yerine reponun saf PyTorch yolu kullanılır (`bench.py` içinde).
- Veri seti: Keipour, Mousaei, Scherer (2021), *ALFA: A dataset for UAV fault and anomaly detection*, IJRR 40(2–3):515–520, doi:10.1177/0278364920966642. Lisans CC0.
