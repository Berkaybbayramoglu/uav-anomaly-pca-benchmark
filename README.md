# İHA Uçuş Verisinde Anomali Tespiti, Kök Neden ve Erken Uyarı

**Türkçe** | [English](README_ENG.md)

[![Veri Seti](https://img.shields.io/badge/Veri%20Seti-ALFA%20%28CC0%29-2f7a4a.svg)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963)
[![Python](https://img.shields.io/badge/Python-3.10%2B-1d5c86.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](requirements.txt)
[![Rapor](https://img.shields.io/badge/Etkile%C5%9Fimli%20Rapor-report.html-a96300.svg)](report.html)

ALFA (CMU AirLab, sabit kanatlı İHA, 47 uçuş) veri seti üzerinde PCA türevlerinin (**PCA, Sparse PCA, Kernel PCA, NLPCA, S-NLPCA, PCA-AAE**), fizik tabanlı girdi-çıktı modellerinin (**IO-ARX, IO-GRU**), derin zaman serisi dedektörlerinin (**LSTM-AE, GRU-Forecast, USAD, TranAD, MTAD-GAT, GDN, VQRAE**) ve denetimli **XGBoost + TreeSHAP** katmanının aynı veri, aynı 5 katlı uçuş bazlı bölme ve aynı metriklerle sistematik karşılaştırması. Derin modellerin beşi (`TranAD`, `GDN`, `MTAD-GAT`, `VQRAE`, `USAD`) yazarların resmî GitHub depolarıyla sabit commit'lerde çalıştırıldı. Veri hazırlığı ve deney tasarımındaki her kararın literatür dayanağı aşağıda verildi.

> Bu README, [`report.html`](report.html) etkileşimli raporundaki bütün sonuçları içerir. Grafikli ve etkileşimli sürüm için `report.html` dosyasını tarayıcıda açabilirsiniz. Önceden hesaplanmış sonuçlar (`results/`, `report.html`) repoda hazırdır; tüm tablolar `python build_readme.py` ile otomatik olarak üretilir.

## Özet Bulgular

- **Nihai model: XGBoost VEYA S-NLPCA (`ENS_SUP-XGB|S-NLPCA`).** AUROC **0.92**. Motor arızaları **23/23 (1.2s)** yakalandı. Hata durumuna (≥10 m irtifa kaybı) giren uçuşlarda önceden uyarı oranı **25/26** (medyan **4.0 s** önce).
- **Görülmemiş arızaya dayanıklılık.** Bir arıza tipi eğitimden tamamen çıkarıldığında XGBoost tek başına **14/36** arıza yakalarken, denetimsiz S-NLPCA ile VEYA füzyonu **25/36** arızaya ulaştı.
- **En büyük kazanç veri keşfinden.** Bağlam sinyallerini, sızıntı kanallarını (`rc-in`) ve donmuş sensörleri ayıklamak PCA-SPE'nin AUROC'unu **0.69**'dan **0.75**'e çıkardı; motor tespiti **0/23**'ten **14/23**'e yükseldi. Denetimsiz en iyi yöntem **S-NLPCA (0.80)** oldu.
- **Kök neden analizi.** Arıza tipi ayrıştırma doğruluğunda Sparse PCA (**%89**) en yüksek açıklanabilirliği sağladı; S-NLPCA ve TreeSHAP **%83** doğruluğa ulaştı.

## İçindekiler

1. [Nereden nereye](#nereden-nereye)
2. [Sürüm 2'de neler değişti](#sürüm-2de-neler-değişti)
3. [Nihai model](#nihai-model)
4. [Kararlar ve literatür dayanakları](#kararlar-ve-literatür-dayanakları)
5. [Veri seti](#veri-seti)
6. [Veri keşfi](#veri-keşfi)
7. [Deney protokolü](#deney-protokolü)
8. [Denetimsiz dedektörlerin karşılaştırması](#denetimsiz-dedektörlerin-karşılaştırması)
9. [Kök neden](#kök-neden)
10. [Kendi veriniz için](#kendi-veriniz-için)
11. [Kurulum ve çalıştırma](#kurulum-ve-çalıştırma)
12. [Depo yapısı](#depo-yapısı)
13. [Sınırlamalar](#sınırlamalar)
14. [Kaynakça ve lisans](#kaynakça-ve-lisans)

## Nereden nereye

Aynı veri, aynı 5 katlı uçuş bazlı bölme ve aynı yanlış alarm bütçesiyle (47 uçuşta en fazla 2 yanlış alarmlı uçuş) her adımın katkısı:

| Adım | AUROC | Motor arızası tespiti | Hata durumundan önce uyarı | İlk 5 s'de yakalama |
|---|---|---|---|---|
| 1. Başlangıç: tüm 124 sütun + PCA-SPE | 0.69 | 0/23 | 1/26 | %11 |
| 2. Veri keşfi: bağlam, sızıntı, donmuş sensör ayıklandı (PCA-SPE) | 0.75 | 14/23 (11.9s) | 6/26 | %17 |
| 3. En iyi denetimsiz model: S-NLPCA | 0.80 | 15/23 (10.7s) | 7/26 | %17 |
| 4. En iyi derin zaman serisi modeli: TranAD (resmî kod) | 0.78 | 3/23 (14.7s) | 1/26 | %8 |
| 5. Denetimli XGBoost katmanı | 0.94 | 23/23 (0.9s) | 24/26 | %78 |
| **6. Nihai: XGBoost VEYA S-NLPCA** | 0.92 | 23/23 (1.2s) | 25/26 | %69 |

- **Denetimsiz taraf:** 0.69'dan 0.80'e çıktı. Kazancın çoğu veri keşfinden geldi, model değişikliğinin payı küçük.
- **Denetimli katman:** motor arızası tespitini 0/23'ten 23/23 (0.9s)'e çıkardı ve medyan gecikmeyi 1 s'nin altına indirdi.
- **Füzyon:** bilinen arızalarda biraz hız kaybı var (ilk 5 s'de yakalama %78 → %69). Karşılığında görülmemiş arıza tiplerinde yakalanan arıza 14/36'dan 25/36'ya çıktı ve hata durumundan önce uyarı 25/26'ya yükseldi.
- **En iyi sonuç verenler:** etiketli veri varsa XGBoost, yoksa S-NLPCA ve NLPCA-AE. Kök neden açıklaması öncelikliyse Sparse PCA (arıza tipi doğruluğu %89).

## Sürüm 2'de neler değişti

Bağlam sinyallerini ICC (sınıf içi korelasyon) ile kontrol ederken kritik bir veri kalitesi sorunu ortaya çıktı: **hava hızı sensörü 47 uçuşun 34'ünde sürekli 0 değeri veriyor** ve yalnızca Temmuz 2018 oturumlarında çalışıyor. Donmuş sensör taramasında iki sinyal daha bulundu: dikey hız hedefi 44/47, bir servo kanalı 45/47 uçuşta donmuş. Sürüm 1 bu sinyalleri içeriyordu ve "fizik türetilmiş" sinyaller de hava hızını kullandığı için hatalı hesaplanmıştı.

Düzeltmeler:

- Eğitim uçuşlarının yarısından fazlasında donmuş (`std < 1e-6`) olan her sinyal otomatik olarak atılıyor (`FROZEN_FRAC = 0.5`).
- Bozuk sensörden türeyen sinyaller (hava hızı hatası, dikey hız hedefi) ve uçuşa özgü görev parametresi olan komut hava hızı çıkarıldı.
- Fizik türetilmiş sinyallerde (`phys_plus`) hız olarak GPS yer hızı (`vfr_hud/groundspeed`) kullanılıyor.
- Tüm deneyler baştan çalıştırıldı. Sürüm 1 sonuçları karşılaştırma amacıyla `results_v1/` klasöründe arşivlendi.

| Yöntem | AUROC · sürüm 1 | AUROC · sürüm 2 | Motor · sürüm 1 | Motor · sürüm 2 |
|---|---|---|---|---|
| PCA-SPE | 0.80 | 0.75 | 15/23 (9.2s) | 14/23 (11.9s) |
| SparsePCA | 0.80 | 0.73 | 15/23 (8.9s) | 13/23 (11.9s) |
| S-NLPCA | 0.78 | 0.80 | 11/23 (10.5s) | 15/23 (10.7s) |
| NLPCA-AE | 0.77 | 0.79 | 11/23 (9.3s) | 15/23 (11.3s) |
| TranAD | 0.70 | 0.78 | 4/23 (14.1s) | 3/23 (14.7s) |
| TranAD+PCA | 0.77 | 0.75 | 13/23 (12.6s) | 13/23 (12.5s) |
| MTAD-GAT | 0.74 | 0.75 | 11/23 (12.2s) | 14/23 (11.5s) |
| SUP-XGB | 0.94 | 0.94 | 23/23 (0.7s) | 23/23 (0.9s) |

Değişen sonuçlar:

- **PCA-SPE ve Sparse PCA düştü.** Sürüm 1'deki skorun bir kısmı Temmuz oturumu ile diğer oturumlar arasındaki farktan geliyordu.
- **Denetimsiz en iyi yöntem artık S-NLPCA.** Nihai modelin denetimsiz katmanı Sparse PCA'dan S-NLPCA'ya değişti.
- **PCA'yı derin modellere girdi yapmak** sürüm 1'de karışık sonuç veriyordu; sürüm 2'de çoğunlukla zarar veriyor, yalnızca USAD ve VQRAE biraz iyileşiyor.
- **Fizik türetilmiş sinyallerin (`phys_plus`)** denetimli modele katkısı ortadan kalktı; nihai modele alınmadı.

Değişmeyen sonuçlar: korelasyonlu sinyalleri budamak PCA'ya zarar veriyor; arızadan önce öncül sinyal yok; denetimli katman eğitimde görmediği arıza tiplerinde tek başına zayıf kalıyor.

## Nihai model

```mermaid
flowchart LR
    T["Telemetri<br/>36 topic · 392 sütun · 10 Hz"] --> K0["Katman 0 · Kürasyon<br/>sabit/kopya/donmuş sensör ✕<br/>bağlam sinyalleri ✕<br/>rc-in ✕ (sızıntı)<br/>+ takip hataları<br/>mod geçişi kırpma · z-skor<br/>→ 40 fiziksel sinyal"]
    K0 -- "yalnızca normal uçuşlarla eğitim" --> K1["Katman 1 · S-NLPCA<br/>otokodlayıcı 40→15→40<br/>tanh · L1 seyreklik<br/>bilinmeyen anomaliler"]
    K0 -- "etiketli arızalarla eğitim" --> K2["Katman 2 · XGBoost<br/>ham + kayan pencere ist.<br/>+ PCA-SPE, IO-ARX artıkları<br/>~300 girdi · 400 ağaç<br/>bilinen arıza tipleri"]
    K1 -- "s₁ / eşik₁" --> F{"max(s₁, s₂)<br/>VEYA"}
    K2 -- "s₂ / eşik₂" --> F
    F -- "> 1" --> A["ALARM"]
    K1 -.-> R1["kök neden: sinyal başına<br/>yeniden yapılandırma hatası"]
    K2 -.-> R2["kök neden: TreeSHAP"]
    A -. "yalnız Katman 1 tetiklediyse:<br/>yeni tip anomali → etiketle → yeniden eğit" .-> K2
```

İki model paralel çalışır ve birbirini görmez. Her skor, en fazla 2 yanlış alarmlı uçuşa izin veren kendi eşiğine bölünür. Hangisi önce 1'i aşarsa alarm o anda verilir. Alarmı hangi katmanın tetiklediği de operasyonel bilgi taşır (bilinen arıza vs. yeni/bilinmeyen anomali).

### Bileşenler

- **Katman 0 · Kürasyon:** her eğitim katında yalnızca eğitim uçuşlarıyla öğrenilir. Sabit ve birebir kopya sütunlar ile eğitim uçuşlarının yarısından fazlasında donmuş sensörler atılır. Bağlam sinyalleri ve pilot kumandası (`rc-in`) çıkarılır. Roll ve pitch takip hataları (`komut − ölçüm`) eklenir. Her dizinin ilk 5 s'si ve normal dizilerin son 3 s'si kırpılır. Sonuç: 40 fiziksel sinyal, z-skorlu (`[-10, 10]` kırpılmış).
- **Katman 1 · S-NLPCA:** Kramer (1991) nonlineer PCA'sı; tek gizli katmanlı (128 nöron, `tanh`) darboğazlı otokodlayıcı. Darboğaz boyutu PCA'nın %95 varyans bileşen sayısıdır (katlara göre 15–16). Gizil koda (`1e-3`) ve ilk katman ağırlıklarına (`1e-4`) L1 cezası eklenir. Yalnızca normal veriyle eğitilir. Skor: sinyal başına kare hata, doğrulama medyanı ve IQR ile normalize edilir, sinyaller üzerinden ortalanır, 1 s nedensel hareketli ortalamadan geçer.
- **Katman 2 · XGBoost:** 400 ağaç, derinlik 5, öğrenme oranı 0.05, sınıf dengesi ağırlıklı (`scale_pos_weight`). Girdiler: ham sinyaller, 1 s ortalama, 2 s standart sapma, 1 s fark, PCA-SPE artık kareleri ve IO-ARX (`komut → tepki`) artıkları (~300 öznitelik). Hedef: her 0.1 s'de arıza olasılığı (0.5 s nedensel hareketli ortalama). Kök neden TreeSHAP ile temel sinyallere toplanır.
- **Karar (VEYA Füzyonu):** `füzyon = max(s₁/eşik₁, s₂/eşik₂)`. Eşikler kabul edilebilir yanlış alarm oranına göre seçilir; bu çalışmada 47 uçuşta en fazla 2 yanlış alarmlı uçuş bütçesi kullanıldı.

### Performans

| Yöntem | Tür | AUROC | AUPRC | ≤5 s tespit | Medyan gecikme | Hata durumundan önce uyarı | Motor | Aileron | Rudder | Elevatör | Kök neden: arıza tipi doğruluğu | Kod |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SUP-XGB | Denetimli XGBoost | 0.94 | 0.88 | %78 | 1.0 s | 24/26 | 23/23 (0.9s) | 4/7 (4.7s) | 3/4 (1.5s) | 1/2 (4.0s) | %83 | bu çalışma |
| SUP-XGB-SPCA | Denetimli XGBoost (Sparse PCA artıklı) | 0.94 | 0.87 | %78 | 0.9 s | 24/26 | 23/23 (0.9s) | 2/7 (2.7s) | 3/4 (2.4s) | 1/2 (4.2s) | %81 | bu çalışma |
| **ENS_SUP-XGB\|S-NLPCA** | Füzyon (VEYA) | 0.92 | 0.80 | %69 | 1.3 s | 25/26 | 23/23 (1.2s) | 3/7 (11.0s) | 3/4 (0.4s) | 2/2 (6.7s) | %83 | bu çalışma |
| ENS_SUP-XGB\|SparsePCA | Füzyon (VEYA) | 0.91 | 0.80 | %69 | 1.4 s | 24/26 | 23/23 (1.2s) | 3/7 (12.5s) | 4/4 (0.4s) | 2/2 (7.7s) | %83 | bu çalışma |
| ENS_SUP-XGB\|PCA-SPE | Füzyon (VEYA) | 0.91 | 0.80 | %69 | 1.4 s | 24/26 | 23/23 (1.2s) | 3/7 (12.5s) | 4/4 (0.4s) | 2/2 (7.3s) | %83 | bu çalışma |

Bilinen arızalarda füzyon XGBoost'tan biraz daha yavaş, çünkü aynı yanlış alarm bütçesi iki model arasında paylaşılıyor. Buna karşılık hata durumundan önce uyarıda füzyon daha iyi (25/26). Asıl kazanç eğitimde hiç görülmemiş arıza tiplerinde ortaya çıkıyor:

| Test edilen arıza | XGBoost, eğitimde görmüş | XGBoost, hiç görmemiş | S-NLPCA tek başına | Füzyon, XGBoost görmemiş |
|---|---|---|---|---|
| Motor | 23/23 (0.9s) | 8/23 (10.7s) | 15/23 (10.7s) | 16/23 (11.1s) |
| Aileron | 4/7 (4.7s) | 3/7 (2.5s) | 2/7 (8.5s) | 3/7 (2.7s) |
| Rudder | 3/4 (1.5s) | 2/4 (1.7s) | 3/4 (0.4s) | 4/4 (0.5s) |
| Elevatör | 1/2 (4.0s) | 1/2 (3.9s) | 2/2 (6.7s) | 2/2 (6.8s) |
| **Toplam** | – | 14/36 | 22/36 | **25/36** |

Her satırda o arıza tipi eğitimden tamamen çıkarılıp yalnızca o tip ve normal uçuşlarla test edildi. S-NLPCA sütunu 47 uçuşluk ana deneyden alınmıştır. Aileron arızaları hâlâ zayıf nokta; bu arızaların çoğunda otopilot sapmayı birkaç saniye içinde telafi ediyor.

**Örnek uçuş** (`2018-07-30-16-39-00_1_engine_failure`, motor arızası): arıza 0 s'de, hata durumu (≥10 m irtifa kaybı) 9.2 s'de gerçekleşiyor. S-NLPCA 9.5 s'de (hata durumundan sonra), XGBoost 0.6 s'de, füzyon ise 0.8 s'de alarm verdi; yani hata durumundan **8.4 s önce**.

## Kararlar ve literatür dayanakları

Tür sütunu: **Literatür** doğrudan yayına dayanıyor. **Literatür + veri** yayına dayanıyor ve bu çalışmanın deneyiyle doğrulandı. **Tasarım kararı** literatürde doğrudan karşılığı yok; ilgili literatür ve gerekçe verildi. Köşeli parantezdeki numaralar [Kaynakça](#kaynakça-ve-lisans) bölümüne karşılık gelir.

| Karar | Dayanak | Tür |
|---|---|---|
| Sabit ve birebir kopya sütunları atmak | Değişken seçiminde bilgi taşımayan değişkenlerin elenmesi [1]; korelasyon tabanlı fazlalık analizi [2]. | Literatür |
| Korelasyonlu sensörleri PCA'dan önce budamamak | PCA tabanlı izleme ve sensör doğrulama, korelasyonlu sensörler arasındaki analitik yedekliliği kullanır: arızalı sensör diğerlerinden yeniden yapılandırılarak bulunur [3][4]. Guyon & Elisseeff de korelasyonlu değişkenlerin gereksiz olmayabileceğini belirtir [1]. Deney: budama PCA-SPE'nin AUROC'unu 0.75'ten 0.70'e düşürdü. | Literatür + veri |
| Q (SPE) istatistiği ile skor | Kalıntı tabanlı kontrol limiti [5]; SPE/T² ile süreç izleme [4]. | Literatür |
| Bileşen sayısı: %95 kümülatif varyans | Kümülatif varyans kuralı [6]. Valle ve ark. bu kuralı öznel bulup yeniden yapılandırma hatası varyansı (VRE) ölçütünü önerir [7]; bu bir sınırlama olarak not edildi. | Literatür |
| Bağlam sinyallerini (konum, irtifa seviyesi, basınç, sıcaklık, manyetometre) ayırmak | Uçuş verisi anomali tespitinde uçuşlar faz veya bağlama göre hizalanıp karşılaştırılır [8][9][10][11]. Uçuşa özgü sinyalleri bulmak için sınıf içi korelasyon (ICC) kullanıldı [12][13]: konum, basınç, sıcaklık ve hedef koordinatlarında ICC ≈ 1. ICC'nin bu amaçla kullanımı literatürde bulunamadı. Deney: bu adım PCA-SPE'nin AUROC'unu 0.69'dan 0.75'e çıkardı. | Literatür + veri |
| Yöne bağlı sinyalleri (dünya çerçevesi hızlar, yön açısı, quaternion) çıkarmak | Dinamiğin gövde çerçevesinde ifade edilmesi uçuş mekaniğinin standardıdır [14][15]. Yön açısı ±180°'de sarmalanıp sahte sıçrama üretiyor. Bu sinyaller uçuş içinde sürekli değiştiği için ICC düşük; seçim ICC ile değil, çerçeve değişmezliği gerekçesiyle yapıldı. | Tasarım kararı |
| Donmuş sensörleri atmak (hava hızı 34/47 uçuşta 0) | PCA tabanlı sensör doğrulama literatürü donmuş ve kopuk sensörleri ayrı bir arıza sınıfı olarak ele alır [3]. Kural: eğitim uçuşlarının yarısından fazlasında donmuş sinyal atılır, ondan türeyen sinyaller de çıkarılır. %50 eşiği tasarım kararı. | Literatür + veri |
| Pilot kumandası (rc-in) ve mod kanallarını çıkarmak | Hedefi veya olay sonrası bilgiyi kodlayan özniteliklerden kaynaklanan sızıntı [16]. Güvenlik pilotu arızadan sonra müdahale ettiği için bu kanallar etiketi dolaylı olarak taşır. | Literatür |
| Takip hatası öznitelikleri (komut − ölçüm) ve IO-ARX artıkları | Analitik yedeklilik ve artık üretimi [17][18][19]. ALFA'da girdi-çıktı RLS modeliyle artık tabanlı tespit [20]. | Literatür |
| Enerji değişim hızı, koordineli dönüş hatası (phys_plus) | Toplam enerji ilkesi (TECS) [21]; enerji metrikleriyle uçuş verisinde anomali tespiti [22]; koordineli dönüş ilişkisi r = g·tanφ/V [14][15]. Deney: PCA-SPE'de ihmal edilebilir değişim (AUROC 0.746 → 0.753), XGBoost'ta küçük kayıp (0.940 → 0.934). Nihai modele alınmadı. | Literatür + veri |
| Mod geçişlerini kırpmak (ilk 5 s, son 3 s) | Çok modlu süreç izlemede modlar ve geçişler ayrı modellenir [23][24]; uçuş fazı tanıma [25]; mod değiştiren VAR modelleri [26]. Sabit bir kırpma süresi öneren kaynak bulunamadı. Süreler, normal uçuşlardaki en yüksek skorların ilk 2–3 s'de ve son anda çıkmasından seçildi. | Tasarım kararı |
| "Hata durumu" = ≥10 m irtifa kaybı | Kontrol kaybı (LOC) literatürü güvensiz durumu nicel zarflarla tanımlar [27][28]; bu zarflar irtifa değil, tutum ve aerodinamik temelli. Yayınlanmış bir İHA irtifa kaybı eşiği bulunamadı. | Tasarım kararı |
| Uçuş bazlı gruplu çapraz doğrulama | Yapısal bağımlılığı olan verilerde bloklu/gruplu doğrulama [29][30]. | Literatür |
| Point-adjust kullanmamak, olay bazlı ölçüm | Point-adjust skorları şişirir [31]; benchmark eleştirisi [32]; VUS [33]; olay bazlı değerlendirme [34]. "Sabit yanlış alarm bütçesinde gecikme" çerçevesi klasik değişim tespitindeki ortalama koşu uzunluğu fikrine yakın, ama bu tanım bu çalışmaya ait. | Literatür |
| Öncül testi (arızadan önceki 10 s) | Olumsuz olaylardan önceki öncüllerin aranması [35]; havacılıkta VAR tabanlı anomali tespiti [36]. | Literatür |
| Denetimli + yenilik dedektörü hibriti, VEYA füzyonu | Yenilik tespiti [37]; bilinen anomali etiketleriyle denetimsiz tespitin birleştirilmesi [38]; açık küme tanıma [39]; havacılıkta yarı denetimli açıklanabilir model [40]. UAV/havacılıkta VEYA füzyonu öneren bir kaynak bulunamadı; kural basitlik için seçildi. | Tasarım kararı |
| XGBoost, TreeSHAP, Sparse PCA | [41][42][43]; UAV uçuş verisinde seyrek alt uzayla anomali kaynağı bulma [44]. | Literatür |

## Veri seti

**ALFA** [45] (CMU AirLab, Carbon-Z sabit kanatlı İHA, CC0 lisansı): 47 otonom uçuş. Arızalar gerçek uçuşta enjekte edilmiş ve arıza anı ROS `failure_status-*` topic'i ile etiketlenmiştir. Veri 36 ROS topic'inden gelir ve 10 Hz ortak zaman ızgarasına hizalanır; sütunların çoğu birbirinden türetilmiş sensör/durum kanallarıdır.

- **Normal / etiketsiz (11 uçuş):** 10 `no_failure` uçuşu + arıza etiketi bulunmayan 1 `no_ground_truth` uçuşu (`alfa_loader.py` tarafından normal olarak işlenir).
- **Etiketli arızalı (36 uçuş):** 23 motor (`engine`), 7 aileron (1 çift aileron dâhil), 4 rudder (1 karma `rudder_zero__left_aileron` uçuşu dâhil), 2 elevatör.

## Veri keşfi

İndirgeme hunisi:

| Ham sayısal sütun | Sabit olmayan | Kopyasız | \|r\| > 0.99 grupları birleşince | Fiziksel küme (`phys`) | PCA bileşeni (%95 varyans) |
|---|---|---|---|---|---|
| 392 | 131 (261 sabit) | 124 | 77 | 40 (bağlam, sızıntı, donmuş sensör ✕) | 15–16 |

124 sütunun tamamında %95 varyans 35 bileşenle, %99 varyans 53 bileşenle açıklanıyor.

### Bulgular

- **Bağlam sinyalleri:** 124 sütunun yaklaşık yarısı uçuştan uçuşa değişen ama arızayla ilgisiz bilgi: konum, irtifa seviyesi, basınç, sıcaklık, manyetometre, yön açısı. ICC (sınıf içi korelasyon) uçuş düzeyindeki bağlamı (konum, basınç, sıcaklık, hedef koordinatlar; ICC ≈ 1) buluyor, yöne bağlı sinyalleri bulamıyor (elle seçimi ayırma AUROC'u 0.602).
- **Donmuş sensörler:** hava hızı sensörü 47 uçuşun 34'ünde 0 veriyor; dikey hız hedefi 44/47, bir servo kanalı 45/47 uçuşta donmuş. Bu sinyaller tutulursa oturum farkı arıza gibi görünür.
- **Mod geçişleri:** normal uçuşlardaki en yüksek skorların hepsi dizilerin ilk 2–3 s'sinde veya son anında çıkıyor; bunlar otonom moda giriş ve çıkış anları.
- **Hata durumu zamanlaması:** motor arızasından sonra ≥10 m irtifa kaybına 3.3–17 s içinde giriliyor (medyan ~7 s). 26 uçuş bu duruma giriyor (23 motor arızasının tamamı, 2 elevatör, 1 aileron).
- **Öncül yok:** arızadan önceki 10 s, tüm yöntemlerde normal uçuştan ayırt edilemiyor (AUROC 0.40–0.53). ALFA'da arızalar ani enjekte edildiği için bu beklenen bir sonuç.

### Veri keşfi seçenekleri ve dedektörler

| Öznitelik kümesi | PCA-SPE AUROC | PCA-SPE motor tespiti | XGBoost AUROC | XGBoost ≤5 s tespit |
|---|---|---|---|---|
| Tüm 124 sütun (naif) | 0.69 | 0/23 | – | – |
| **Fiziksel küme (seçilen)** | 0.75 | 14/23 (11.9s) | 0.94 | %78 |
| Fiziksel + korelasyon budama | 0.70 | 13/23 (12.5s) | 0.88 | %75 |
| Fiziksel + fizik türetilmiş | 0.75 | 14/23 (11.7s) | 0.93 | %81 |

Naif kümede (`all`) XGBoost çalıştırılmadı. Motor tespiti ≤2 yanlış alarmlı uçuş bütçesinde verilmiştir. MTAD-GAT 124 sütunla 8 GB GPU'da bellek yetersizliğine (CUDA OOM) düştü; özellik-dikkat katmanı sütun sayısının karesiyle büyür.

Ayrıntılı kıyas (öznitelik kümesi × dedektör × füzyon):

| Küme | Yöntem | AUROC | ≤5 s tespit | Hata durumundan önce uyarı | Motor | Aileron | Rudder |
|---|---|---|---|---|---|---|---|
| phys | PCA-SPE | 0.75 | %17 | 6/26 | 14/23 (11.9s) | 1/7 (12.8s) | 4/4 (0.4s) |
| phys | SparsePCA | 0.73 | %17 | 6/26 | 13/23 (11.9s) | 1/7 (12.9s) | 4/4 (0.4s) |
| phys | TranAD+PCA | 0.75 | %11 | 5/26 | 13/23 (12.5s) | 1/7 (13.0s) | 3/4 (0.5s) |
| phys | SUP-XGB | 0.94 | %78 | 24/26 | 23/23 (0.9s) | 4/7 (4.7s) | 3/4 (1.5s) |
| phys | ENS_SUP-XGB\|SparsePCA | 0.91 | %69 | 24/26 | 23/23 (1.2s) | 3/7 (12.5s) | 4/4 (0.4s) |
| phys | ENS_PCA-SPE+TranAD+PCA | 0.76 | %14 | 6/26 | 14/23 (12.0s) | 1/7 (12.8s) | 4/4 (0.4s) |
| phys_pruned | PCA-SPE | 0.70 | %11 | 5/26 | 13/23 (12.5s) | 1/7 (13.3s) | 4/4 (0.4s) |
| phys_pruned | SparsePCA | 0.69 | %11 | 5/26 | 13/23 (12.5s) | 1/7 (13.4s) | 4/4 (0.4s) |
| phys_pruned | TranAD+PCA | 0.71 | %11 | 5/26 | 13/23 (12.0s) | 1/7 (14.4s) | 3/4 (0.5s) |
| phys_pruned | SUP-XGB | 0.88 | %75 | 24/26 | 23/23 (1.0s) | 2/7 (10.1s) | 2/4 (1.5s) |
| phys_pruned | ENS_SUP-XGB\|SparsePCA | 0.82 | %47 | 20/26 | 22/23 (3.3s) | 1/7 (13.4s) | 4/4 (0.4s) |
| phys_pruned | ENS_PCA-SPE+TranAD+PCA | 0.71 | %11 | 5/26 | 13/23 (12.2s) | 1/7 (13.4s) | 4/4 (0.4s) |
| phys_plus | PCA-SPE | 0.75 | %17 | 6/26 | 14/23 (11.7s) | 1/7 (12.7s) | 4/4 (0.4s) |
| phys_plus | SparsePCA | 0.75 | %14 | 5/26 | 13/23 (11.9s) | 1/7 (6.3s) | 4/4 (0.4s) |
| phys_plus | TranAD+PCA | 0.74 | %11 | 5/26 | 13/23 (12.5s) | 1/7 (13.0s) | 4/4 (0.5s) |
| phys_plus | SUP-XGB | 0.93 | %81 | 24/26 | 23/23 (0.9s) | 4/7 (4.6s) | 3/4 (1.2s) |
| phys_plus | ENS_SUP-XGB\|SparsePCA | 0.91 | %72 | 23/26 | 23/23 (1.1s) | 3/7 (9.1s) | 4/4 (0.4s) |
| phys_plus | ENS_PCA-SPE+TranAD+PCA | 0.75 | %11 | 5/26 | 13/23 (12.5s) | 1/7 (12.9s) | 4/4 (0.4s) |

## Deney protokolü

- **Bölme:** uçuş bazında 5 katlı gruplu çapraz doğrulama, arıza tipleri katlara dengeli dağıtıldı [29]. Aynı uçuş asla hem eğitim hem testte yer almaz.
- **Eğitim:** normal uçuşlar ve arızalı uçuşların arıza öncesi kısmı (`t_arıza − 1 s`'ye kadar). Eğitim uçuşlarının %20'si doğrulama (erken durdurma, medyan/IQR normalizasyonu, eşik) için ayrıldı.
- **Ortak skor:** her yöntem orijinal z-skorlu sinyal uzayında işaretli artık üretir. Sinyal başına kare hata, doğrulama medyanı ve IQR ile normalize edilip ortalanır, ardından 1 s nedensel hareketli ortalamadan geçer.
- **Metrikler:** nokta bazlı AUROC/AUPRC (**point-adjust yok**). Olay bazlı metrikler 47 uçuşta en fazla 2 yanlış alarmlı uçuş bütçesinde hesaplandı: ilk 5 s'de tespit oranı, medyan gecikme, hata durumundan önce uyarı.
- **Kök neden:** arızadan sonraki ilk 5 s'deki sinyal başına atıf vektöründen birini-dışarıda-bırak (LOO) kosinüs en yakın merkez ile arıza tipi sınıflaması ve top-5 fiziksel kanal isabeti.

## Denetimsiz dedektörlerin karşılaştırması

Fiziksel öznitelik kümesi (`phys`), AUROC'a göre sıralı. Olay sütunları ≤2 yanlış alarmlı uçuş bütçesinde; arıza sütunlarında `yakalanan/toplam (medyan gecikme)` gösterilir.

| Yöntem | Tür | AUROC | AUPRC | ≤5 s tespit | Medyan gecikme | Hata durumundan önce uyarı | Motor | Aileron | Rudder | Elevatör | Kök neden: arıza tipi doğruluğu | Kod |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **S-NLPCA** | Seyrek nonlineer PCA | 0.80 | 0.53 | %17 | 10.0 s | 7/26 | 15/23 (10.7s) | 2/7 (8.5s) | 3/4 (0.4s) | 2/2 (6.7s) | %83 | bu çalışma |
| **NLPCA-AE** | Nonlineer PCA (Kramer AE) | 0.79 | 0.53 | %14 | 10.5 s | 7/26 | 15/23 (11.3s) | 2/7 (8.4s) | 3/4 (0.4s) | 2/2 (6.7s) | %83 | bu çalışma |
| TranAD | Transformer | 0.78 | 0.47 | %8 | 12.6 s | 1/26 | 3/23 (14.7s) | 1/7 (22.2s) | 3/4 (0.7s) | 2/2 (11.3s) | %86 | imperial-qore/TranAD |
| MTAD-GAT | Graf dikkat + GRU | 0.75 | 0.44 | %17 | 10.7 s | 5/26 | 14/23 (11.5s) | 1/7 (13.2s) | 3/4 (0.5s) | 2/2 (7.4s) | %86 | ML4ITS/mtad-gat-pytorch |
| LSTM-AE | Yeniden yapılandırma | 0.75 | 0.42 | %8 | 12.8 s | 1/26 | 6/23 (13.0s) | 1/7 (23.4s) | 3/4 (0.9s) | 0/2 | %86 | bu çalışma |
| TranAD+PCA | Transformer · PCA girdisi | 0.75 | 0.46 | %11 | 11.2 s | 5/26 | 13/23 (12.5s) | 1/7 (13.0s) | 3/4 (0.5s) | 2/2 (7.7s) | %69 | imperial-qore/TranAD |
| PCA-SPE | Doğrusal alt uzay | 0.75 | 0.46 | %17 | 11.1 s | 6/26 | 14/23 (11.9s) | 1/7 (12.8s) | 4/4 (0.4s) | 2/2 (7.3s) | %89 | scikit-learn |
| TranAD+SPCA | Transformer · Sparse PCA girdisi | 0.74 | 0.44 | %8 | 11.5 s | 1/26 | 8/23 (12.3s) | 1/7 (22.1s) | 3/4 (0.5s) | 1/2 (10.3s) | %69 | imperial-qore/TranAD |
| KernelPCA | Çekirdek alt uzay | 0.74 | 0.39 | %8 | 6.9 s | 1/26 | 1/23 (12.5s) | 1/7 (22.3s) | 3/4 (1.5s) | 2/2 (9.8s) | %89 | scikit-learn |
| GRU-Forecast | Tahmin (LSTM-NDT tarzı) | 0.74 | 0.42 | %11 | 11.7 s | 3/26 | 10/23 (12.2s) | 1/7 (13.9s) | 3/4 (0.7s) | 2/2 (7.9s) | %89 | bu çalışma |
| GRU-Forecast+PCA | Tahmin (LSTM-NDT tarzı) · PCA girdisi | 0.74 | 0.43 | %11 | 11.2 s | 5/26 | 14/23 (12.3s) | 1/7 (22.2s) | 3/4 (0.7s) | 2/2 (8.1s) | %78 | bu çalışma |
| SparsePCA | Seyrek alt uzay | 0.73 | 0.44 | %17 | 11.1 s | 6/26 | 13/23 (11.9s) | 1/7 (12.9s) | 4/4 (0.4s) | 2/2 (7.7s) | %89 | scikit-learn |
| GRU-Forecast+SPCA | Tahmin (LSTM-NDT tarzı) · Sparse PCA girdisi | 0.73 | 0.42 | %8 | 11.2 s | 2/26 | 12/23 (11.9s) | 1/7 (22.4s) | 3/4 (0.7s) | 1/2 (12.3s) | %75 | bu çalışma |
| PCA-AAE | PCA + adversarial AE | 0.73 | 0.42 | %8 | 11.5 s | 3/26 | 7/23 (12.9s) | 1/7 (13.6s) | 3/4 (0.8s) | 1/2 (6.6s) | %72 | bu çalışma |
| MTAD-GAT+PCA | Graf dikkat + GRU · PCA girdisi | 0.72 | 0.42 | %11 | 11.4 s | 2/26 | 10/23 (12.1s) | 1/7 (22.4s) | 3/4 (0.7s) | 2/2 (7.3s) | %81 | ML4ITS/mtad-gat-pytorch |
| GDN | Öğrenilen sensör grafiği | 0.71 | 0.40 | %8 | 11.8 s | 2/26 | 6/23 (12.8s) | 1/7 (21.9s) | 3/4 (0.6s) | 1/2 (6.7s) | %81 | d-ailin/GDN |
| LSTM-AE+PCA | Yeniden yapılandırma · PCA girdisi | 0.70 | 0.37 | %8 | 11.4 s | 1/26 | 8/23 (12.8s) | 0/7 | 3/4 (0.8s) | 1/2 (10.3s) | %81 | bu çalışma |
| GDN+PCA | Öğrenilen sensör grafiği · PCA girdisi | 0.70 | 0.40 | %8 | 10.3 s | 0/26 | 3/23 (12.9s) | 1/7 (22.6s) | 3/4 (1.4s) | 1/2 (10.5s) | %81 | d-ailin/GDN |
| VQRAE+PCA | Robust varyasyonel QRNN · PCA girdisi | 0.69 | 0.31 | %8 | 2.1 s | 1/26 | 0/23 | 0/7 | 3/4 (1.7s) | 1/2 (6.7s) | %81 | tungk/Bi-VQRAE |
| USAD+PCA | Adversarial AE · PCA girdisi | 0.68 | 0.27 | %0 | – | 0/26 | 0/23 | 0/7 | 0/4 | 0/2 | %83 | manigalati/usad |
| USAD | Adversarial AE | 0.67 | 0.25 | %0 | – | 0/26 | 0/23 | 0/7 | 0/4 | 0/2 | %89 | manigalati/usad |
| VQRAE | Robust varyasyonel QRNN | 0.67 | 0.24 | %0 | – | 0/26 | 0/23 | 0/7 | 0/4 | 0/2 | %86 | tungk/Bi-VQRAE |
| IO-GRU | Girdi-çıktı, GRU | 0.62 | 0.29 | %8 | 9.2 s | 1/26 | 2/23 (13.8s) | 1/7 (25.0s) | 3/4 (0.7s) | 2/2 (9.2s) | %78 | bu çalışma |
| IO-ARX | Girdi-çıktı, doğrusal | 0.57 | 0.21 | %8 | 7.2 s | 0/26 | 3/23 (13.6s) | 0/7 | 3/4 (0.6s) | 0/2 | %64 | bu çalışma |

Nonlineer PCA (**NLPCA-AE** ve seyrek sürümü **S-NLPCA**) en iyi sonucu verdi, onu **TranAD (0.78)** izliyor. Bütün denetimsiz yöntemler dar bir aralıkta ve hiçbiri motor arızasını ~10 s'den önce yakalayamıyor. Bu bulgu, doğru değerlendirildiğinde basit yöntemlerin yeni derin modellerle başa baş olduğunu gösteren güncel benchmark çalışmalarıyla uyumludur (Sarfraz ve ark., ICML 2024, *"Quo Vadis, Unsupervised Time Series Anomaly Detection?"*; Liu & Paparrizos, NeurIPS 2024, *TSB-AD*).

- **S-NLPCA:** "S-NLPCA" adıyla bir anomali makalesi bulunamadı; bu yüzden Kramer NLPCA'sına [46] L1 seyreklik eklenerek bu çalışmada uygulandı. Seyreklik sonucu belirgin değiştirmedi.
- **PCA-AAE:** makalenin (Ali & Almisbahi, Electronics 2025) kodu yayımlanmadığı için tarife göre uygulandı; PCA-SPE'nin altında kaldı.
- **VQRAE:** resmî koduyla çalıştı (CuPy çekirdeği yerine reponun saf PyTorch yolu), ancak bu veride zayıf kaldı.

### PCA, derin modellerin girdisi olarak

| Model | Ham 40 sinyal | PCA girdisi (15–16 bileşen) | Sparse PCA girdisi | Fark (PCA − ham) |
|---|---|---|---|---|
| GRU-Forecast | 0.741 | 0.739 | 0.732 | -0.002 |
| LSTM-AE | 0.749 | 0.704 | – | -0.045 |
| USAD | 0.671 | 0.683 | – | +0.012 |
| TranAD | 0.778 | 0.747 | 0.744 | -0.031 |
| MTAD-GAT | 0.750 | 0.725 | – | -0.025 |
| GDN | 0.706 | 0.704 | – | -0.002 |
| VQRAE | 0.665 | 0.685 | – | +0.020 |

Düzeltilmiş veride PCA girdisi yalnızca USAD ve VQRAE'yi biraz iyileştirdi; TranAD, LSTM-AE ve MTAD-GAT'ı kötüleştirdi. Sparse PCA girdisi de PCA ile aynı seviyede kaldı. 40 sinyallik bu ölçekte boyut indirgeme derin modellere girdi olarak kazanç sağlamıyor; 200+ parametrede ise bellek ve hız için gerekli olabilir.

## Kök neden

Her arıza tipinde en sık ilk-5'e giren sinyallerden ilk 3'ü (parantez içinde kaç uçuşta girdiği):

| Arıza | S-NLPCA | Sparse PCA | XGBoost (TreeSHAP) |
|---|---|---|---|
| Motor | `vfr_hud/throttle` (23)<br>`rc-out/channels2` (21)<br>`nav_info-errors/alt_error` (6) | `vfr_hud/throttle` (23)<br>`rc-out/channels2` (22)<br>`rc-out/channels3` (5) | `vfr_hud/throttle` (23)<br>`rc-out/channels2` (23)<br>`nav_info-errors/alt_error` (19) |
| Aileron | `rc-out/channels4` (5)<br>`rc-out/channels3` (3)<br>`nav_info-errors/xtrack_error` (2) | `rc-out/channels4` (4)<br>`rc-out/channels3` (4)<br>`der/roll_err` (4) | `rc-out/channels4` (7)<br>`nav_info-errors/alt_error` (6)<br>`rc-out/channels3` (5) |
| Elevatör | `der/pitch_err` (2)<br>`nav_info-pitch/commanded` (1)<br>`rc-out/channels1` (1) | `der/pitch_err` (2)<br>`nav_info-errors/alt_error` (1)<br>`rc-out/channels1` (1) | `nav_info-errors/alt_error` (2)<br>`rc-out/channels4` (2)<br>`vfr_hud/throttle` (2) |
| Rudder | `rc-out/channels4` (4)<br>`rc-out/channels3` (3)<br>`imu-data/linear_acceleration.y` (3) | `der/roll_err` (4)<br>`rc-out/channels3` (3)<br>`rc-out/channels4` (3) | `rc-out/channels4` (4)<br>`rc-out/channels3` (4)<br>`nav_info-errors/alt_error` (3) |

Motor arızasında üç yöntem de aynı fiziksel zinciri buluyor: motor duruyor, otopilot gaz komutunu (`vfr_hud/throttle`, gaz servo kanalı `rc-out/channels2`) artırıyor ama uçak hızlanmıyor ve irtifa/hız hatası büyüyor. Kontrol yüzeyi arızalarında atıf ilgili servo kanallarına ve takip hatalarına gidiyor. Kök neden ayrıştırmada Sparse PCA (**%89**) S-NLPCA'dan (**%83**) iyi; açıklanabilirlik ön plandaysa Katman 1'e Sparse PCA eklenebilir.

## Kendi veriniz için

1. İndirgeme hunisini çalıştırın (`eda.py`) ve donmuş sensör taramasını yapın: her sütun için uçuş başına standart sapmayı kontrol edin.
2. Sütunları "dinamik / komut / bağlam / türetilmiş" olarak sınıflandırın. ICC (`icc_context.py`) uçuş düzeyindeki bağlamı otomatik bulur; yöne bağlı sinyaller için alan bilgisi gerekir.
3. Öncül testini yapın. Arızadan önceki pencerede sinyal varsa gerçek erken tahmin mümkündür; yoksa hedef "hata durumundan önce uyarı" olmalıdır.
4. `alfa_loader.py` yerine kendi veri yükleyicinizi koyup `bench.py`, `supervised.py` ve `evaluate.py`'yi aynen çalıştırın. Görülmemiş arıza testi (`--holdout_kind`) mutlaka yapılmalıdır.
5. Uçuş fazı etiketiniz varsa normal davranışı faza göre modelleyin [23][25]; mod geçişi kırpmasının yerini bu almalıdır.

## Kurulum ve çalıştırma

Bu depo **Linux, macOS ve Windows** üzerinde ve hem **GPU (CUDA)** hem **CPU** ile çalışacak şekilde hazırlanmıştır (makineye özel hiçbir dosya yolu içermez).

### 1. Ortam kurulumu

```bash
git clone https://github.com/Berkaybbayramoglu/uav-anomaly-pca-benchmark.git
cd uav-anomaly-pca-benchmark
python -m venv .venv
```

Sanal ortamı etkinleştirin ve bağımlılıkları kurun:

- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  pip install -r requirements.txt
  ```
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```

> **Not:** `torch-geometric` yalnızca **GDN** modeli için gereklidir. Yalnızca diğer modelleri çalıştıracaksanız `torch-geometric` kurulumunu atlayabilirsiniz. PyTorch'un CUDA destekli sürümü için [pytorch.org](https://pytorch.org/get-started/locally/) kurulum komutunu kullanın.

### 2. Sadece mevcut sonuçları incelemek isterseniz

Önceden hesaplanmış tüm deney sonuçları (`results/`) ve etkileşimli rapor (`report.html`) repoda mevcuttur. Veri indirmeden doğrudan çalıştırabilirsiniz:

```bash
python evaluate.py --features phys   # results/phys/summary.csv üretir
python build_report.py               # report.html üretir
python build_readme.py               # README.md ve README_ENG.md üretir
```

### 3. Deneyleri sıfırdan yeniden çalıştırmak için

```bash
# 1) ALFA veri setini indir (~272 MB zip -> ~850 MB CSV) ve 10 Hz önbellek oluştur
bash scripts/download_data.sh        # data/processed/
python alfa_loader.py                # data/alfa_10hz.pkl

# 2) Resmî derin model depolarını sabit commit'lerde indir ve uyumluluk yamalarını uygula
bash scripts/setup_repos.sh          # repos/ (TranAD, GDN, MTAD-GAT, Bi-VQRAE, USAD)

# 3) Veri keşfi ve ICC bağlam analizi
python eda.py
python icc_context.py

# 4) Denetimsiz karşılaştırma (tümü veya seçili yöntemler)
python bench.py --features phys
python bench.py --features phys --methods PCA-SPE S-NLPCA

# 5) Denetimli XGBoost + TreeSHAP ve görülmemiş arıza testi
python supervised.py --features phys
python supervised.py --features phys --holdout_kind engine

# 6) Değerlendirme ve füzyonlar (Linux/macOS/Windows uyumlu)
python evaluate.py --features phys
```

Bütün v2/v3 deneylerini sırayla çalıştırmak için (Linux/macOS/Git Bash):

```bash
bash run_v3.sh
```

> **Donanım notu:** Tüm paketin (`run_v3.sh`) tek seferde çalışması 8 GB VRAM'li bir GPU'da yaklaşık 2 saat sürer. `PYTHON=/yol/python bash run_v3.sh` ile belirli bir Python yorumlayıcısı seçilebilir. GPU yoksa kod otomatik olarak CPU'ya düşer (derin zaman serisi modelleri daha yavaş çalışır).

## Depo yapısı

| Dosya / Klasör | İçerik |
|---|---|
| `alfa_loader.py` | 36 ROS topic'ini 10 Hz ortak zaman ızgarasına hizalar, arıza anı etiketlerini çıkarır |
| `bench.py` | Öznitelik kümeleri (`all`, `phys`, `phys_pruned`, `phys_plus`), ön işleme, tüm denetimsiz yöntemler ve ortak protokol |
| `supervised.py` | XGBoost erken uyarı katmanı, TreeSHAP kök neden analizi, `--holdout_kind`, `--sub spca` |
| `evaluate.py` | AUROC/AUPRC, sabit yanlış alarm bütçeli olay metrikleri, kök neden değerlendirmesi ve füzyonlar |
| `eda.py`, `icc_context.py` | İndirgeme hunisi, PCA varyans analizi ve ICC bağlam doğrulaması |
| `build_report.py`, `report_template.html`, `report.html` | Etkileşimli HTML rapor üreticisi ve çıktısı |
| `build_readme.py` | `README.md` (TR) ve `README_ENG.md` (EN) üreticisi |
| `scripts/download_data.sh` | ALFA veri setini CMU Figshare kaynağından indirir |
| `scripts/setup_repos.sh` | 5 resmî derin model deposunu sabit commit'lerde indirir ve yamaları uygular |
| `patches/` | `GDN` (PyG ≥2) ve `TranAD` (PyTorch ≥2) için tek satırlık uyumluluk yamaları |
| `run_all.sh`, `run_v2.sh`, `run_v3.sh` | Toplu deney koşu betikleri |
| `requirements.txt` | Python bağımlılıkları |
| `results/` | Güncel (sürüm 2) uçuş bazlı skor dosyaları (`*.pkl`), özet tablolar (`summary.csv`) ve rapor verisi |
| `results_v1/` | Hava hızı sensörü düzeltmesinden **önceki** (sürüm 1) arşiv sonuçları |

## Sınırlamalar

- **Küçük veri seti:** 36 etiketli arızalı uçuş (bazı tiplerde 2–7 örnek). Tek rastgele tohum (`SEED=0`) ve 5 kat kullanıldı; ±0.03 AUROC farkları istatistiksel olarak anlamlı sayılmamalıdır.
- **Hiperparametreler:** resmî depoların varsayılan ayarları kullanıldı; yöntem başına hiperparametre araması yapılmadı.
- **Uyumluluk yamaları:** GDN (PyG ≥2) ve TranAD (PyTorch ≥2) için tek satırlık uyumluluk yamaları uygulandı (`patches/`). VQRAE'de CuPy çekirdeği yerine deponun saf PyTorch yolu kullanıldı. Resmî kodu bulunmayan PCA-AAE ve S-NLPCA bu çalışmada uygulandı.
- **Bütçe bazlı olay metrikleri:** test etiketleriyle seçilen bir işletim noktasıdır (ROC eğrisindeki bir nokta gibi); dağıtım performansı değildir. Doğrulama eşiğiyle elde edilen sonuçlar `results/phys/summary.csv` dosyasında mevcuttur.
- **Hava hızı sensörü:** 34/47 uçuşta donmuş olduğu için çıkarıldı; dolayısıyla motor arızasının en doğrudan fiziksel belirtisi kullanılamadı. Sağlıklı hava hızı sensörüne sahip sistemlerde motor arızası daha erken yakalanabilir.

## Kaynakça ve lisans

- **ALFA veri seti:** CMU AirLab, [CC0 (Public Domain)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963) lisansı [45].
- **Üçüncü taraf modeller:** `TranAD`, `GDN`, `mtad-gat-pytorch`, `Bi-VQRAE` ve `usad` kendi depolarının lisanslarına tabidir ve `scripts/setup_repos.sh` ile indirilir (bu repoya kopyalanmaz).

Kaynak 1–45 künyeleri DOI kaydından (Crossref) veya yayıncı sayfasından kontrol edildi; tam metinler okunmadı. 46 numaralı kaynak DOI ile kontrol edilmedi.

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

Karşılaştırılan yöntemler: TranAD (Tuli ve ark., VLDB 2022), USAD (Audibert ve ark., KDD 2020), MTAD-GAT (Zhao ve ark., ICDM 2020), GDN (Deng & Hooi, AAAI 2021), VQRAE (Kieu ve ark., ICDE 2022), LSTM-NDT (Hundman ve ark., KDD 2018 [34]), Kernel PCA (Hoffmann, Pattern Recognition 2007), PCA-AAE (Ali & Almisbahi, Electronics 2025).
