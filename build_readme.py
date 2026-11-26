"""results/*.csv + report_template.html -> README.md (rapordaki bütün sonuçların Markdown sürümü)."""
import html
import json
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "results", "report_data.json")))
S = {fs: {r["method"]: r for r in D[f"summary_{fs}"]} for fs in ["phys", "phys_plus", "phys_pruned", "all"]}
phys = S["phys"]
V1 = {r["method"]: r for r in pd.read_csv(os.path.join(HERE, "results_v1", "phys", "summary.csv")).to_dict("records")}
TPL = open(os.path.join(HERE, "report_template.html"), encoding="utf-8").read()

UNSUP = ["PCA-SPE", "SparsePCA", "KernelPCA", "NLPCA-AE", "S-NLPCA", "PCA-AAE", "IO-ARX", "IO-GRU",
         "GRU-Forecast", "LSTM-AE", "USAD", "TranAD", "MTAD-GAT", "GDN", "VQRAE"]
TEMPORAL = ["GRU-Forecast", "LSTM-AE", "USAD", "TranAD", "MTAD-GAT", "GDN", "VQRAE"]
KIND = {"engine": "Motor", "aileron": "Aileron", "elevator": "Elevatör", "rudder": "Rudder"}
TYPE = {"PCA-SPE": "Doğrusal alt uzay", "SparsePCA": "Seyrek alt uzay", "KernelPCA": "Çekirdek alt uzay",
        "NLPCA-AE": "Nonlineer PCA (Kramer AE)", "S-NLPCA": "Seyrek nonlineer PCA", "PCA-AAE": "PCA + adversarial AE",
        "IO-ARX": "Girdi-çıktı, doğrusal", "IO-GRU": "Girdi-çıktı, GRU", "GRU-Forecast": "Tahmin (LSTM-NDT tarzı)",
        "LSTM-AE": "Yeniden yapılandırma", "USAD": "Adversarial AE", "TranAD": "Transformer",
        "MTAD-GAT": "Graf dikkat + GRU", "GDN": "Öğrenilen sensör grafiği", "VQRAE": "Robust varyasyonel QRNN",
        "SUP-XGB": "Denetimli XGBoost", "ENS_SUP-XGB|S-NLPCA": "Füzyon (VEYA)", "ENS_SUP-XGB|SparsePCA": "Füzyon (VEYA)"}
CODE = {"USAD": "manigalati/usad", "TranAD": "imperial-qore/TranAD", "MTAD-GAT": "ML4ITS/mtad-gat-pytorch",
        "GDN": "d-ailin/GDN", "VQRAE": "tungk/Bi-VQRAE", "PCA-SPE": "scikit-learn", "SparsePCA": "scikit-learn",
        "KernelPCA": "scikit-learn"}


def f2(x, nd=2, suf=""):
    return "–" if x is None or x != x else f"{x:.{nd}f}{suf}"


def pct(x):
    return "–" if x is None or x != x else f"%{round(100 * x)}"


def ks(r, k):
    v = r.get(f"K_{k}")
    return v.replace(" (nans)", "") if isinstance(v, str) else "–"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(out)


def mrow(name, r, bold=False):
    base = name.replace("+PCA", "").replace("+SPCA", "")
    extra = " · PCA girdisi" if name.endswith("+PCA") else (" · Sparse PCA girdisi" if name.endswith("+SPCA") else "")
    n = f"**{name}**" if bold else name
    return [n, TYPE.get(base, "") + extra, f2(r["AUROC"]), f2(r["AUPRC"]), pct(r["B_det5"]), f2(r["B_delay_med"], 1, " s"),
            r["B_haz_warned"], ks(r, "engine"), ks(r, "aileron"), ks(r, "rudder"), ks(r, "elevator"),
            pct(r["isolation_acc"]), CODE.get(base, "bu çalışma")]


MHEAD = ["Yöntem", "Tür", "AUROC", "AUPRC", "≤5 s tespit", "Medyan gecikme", "Hata durumundan önce uyarı",
         "Motor", "Aileron", "Rudder", "Elevatör", "Kök neden: arıza tipi doğruluğu", "Kod"]


def html2md(s):
    s = re.sub(r"<span class=\"tag (lit|dat|own)\">([^<]+)</span>", r"\2", s)
    s = re.sub(r"<span class=\"code\">([^<]+)</span>", r"`\1`", s)
    s = re.sub(r"</?em>", "*", s)
    s = re.sub(r"</?strong>", "**", s)
    s = re.sub(r"<sub>([^<]+)</sub>", r"_\1", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(re.sub(r"\s+", " ", s)).strip()
    for k, v in {"{{PCA_AUC}}": f2(phys["PCA-SPE"]["AUROC"]), "{{ALL_AUC}}": f2(S["all"]["PCA-SPE"]["AUROC"])}.items():
        s = s.replace(k, v)
    return s


# --- tablolar -------------------------------------------------------------------------------------
methods = [m for m in UNSUP if m in phys] + [m + suf for m in TEMPORAL for suf in ("+PCA", "+SPCA") if m + suf in phys]
methods.sort(key=lambda m: -phys[m]["AUROC"])
main_tbl = table(MHEAD, [mrow(m, phys[m], m in ("S-NLPCA", "NLPCA-AE")) for m in methods])
sup_tbl = table(MHEAD, [mrow(m, phys[m], m == "ENS_SUP-XGB|S-NLPCA")
                        for m in ["SUP-XGB", "SUP-XGB-SPCA", "ENS_SUP-XGB|S-NLPCA", "ENS_SUP-XGB|SparsePCA",
                                  "ENS_SUP-XGB|PCA-SPE"] if m in phys])

pg = [["1. Başlangıç: tüm 124 sütun + PCA-SPE", S["all"]["PCA-SPE"]],
      ["2. Veri keşfi: bağlam, sızıntı, donmuş sensör ayıklandı (PCA-SPE)", phys["PCA-SPE"]],
      ["3. En iyi denetimsiz model: S-NLPCA", phys["S-NLPCA"]],
      ["4. En iyi derin zaman serisi modeli: TranAD (resmî kod)", phys["TranAD"]],
      ["5. Denetimli XGBoost katmanı", phys["SUP-XGB"]],
      ["**6. Nihai: XGBoost VEYA S-NLPCA**", phys["ENS_SUP-XGB|S-NLPCA"]]]
prog_tbl = table(["Adım", "AUROC", "Motor arızası tespiti", "Hata durumundan önce uyarı", "İlk 5 s'de yakalama"],
                 [[n, f2(r["AUROC"]), ks(r, "engine"), r["B_haz_warned"], pct(r["B_det5"])] for n, r in pg])

v12 = table(["Yöntem", "AUROC · sürüm 1", "AUROC · sürüm 2", "Motor · sürüm 1", "Motor · sürüm 2"],
            [[m, f2(V1[m]["AUROC"]), f2(phys[m]["AUROC"]), ks(V1[m], "engine"), ks(phys[m], "engine")]
             for m in ["PCA-SPE", "SparsePCA", "S-NLPCA", "NLPCA-AE", "TranAD", "TranAD+PCA", "MTAD-GAT", "SUP-XGB"]
             if m in V1 and m in phys])

hold_rows, tot = [], {"sup": [0, 0], "un": [0, 0], "ens": [0, 0]}
for k in ["engine", "aileron", "rudder", "elevator"]:
    h, e = phys.get(f"SUP-XGB_holdout-{k}"), phys.get(f"ENS_SUP-XGB_holdout-{k}|S-NLPCA")
    if not (h and e):
        continue
    for key, r in [("sup", h), ("un", phys["S-NLPCA"]), ("ens", e)]:
        a, b = ks(r, k).split(" ")[0].split("/")
        tot[key][0] += int(a); tot[key][1] += int(b)
    hold_rows.append([KIND[k], ks(phys["SUP-XGB"], k), ks(h, k), ks(phys["S-NLPCA"], k), ks(e, k)])
hold_rows.append(["**Toplam**", "–", f"{tot['sup'][0]}/{tot['sup'][1]}", f"{tot['un'][0]}/{tot['un'][1]}",
                  f"**{tot['ens'][0]}/{tot['ens'][1]}**"])
hold_tbl = table(["Test edilen arıza", "XGBoost, eğitimde görmüş", "XGBoost, hiç görmemiş", "S-NLPCA tek başına",
                  "Füzyon, XGBoost görmemiş"], hold_rows)

fs_rows = []
for fs, label in [("all", "Tüm 124 sütun (naif)"), ("phys", "**Fiziksel küme (seçilen)**"),
                  ("phys_pruned", "Fiziksel + korelasyon budama"), ("phys_plus", "Fiziksel + fizik türetilmiş")]:
    p, s_ = S[fs].get("PCA-SPE"), S[fs].get("SUP-XGB")
    fs_rows.append([label, f2(p["AUROC"]), ks(p, "engine"), f2(s_["AUROC"]) if s_ else "–", pct(s_["B_det5"]) if s_ else "–"])
fs_tbl = table(["Öznitelik kümesi", "PCA-SPE AUROC", "PCA-SPE motor tespiti", "XGBoost AUROC", "XGBoost ≤5 s tespit"], fs_rows)

fs3 = []
for fs in ["phys", "phys_pruned", "phys_plus"]:
    for m in ["PCA-SPE", "SparsePCA", "TranAD+PCA", "SUP-XGB", "ENS_SUP-XGB|SparsePCA", "ENS_PCA-SPE+TranAD+PCA"]:
        r = S[fs].get(m)
        if r:
            fs3.append([fs, m, f2(r["AUROC"]), pct(r["B_det5"]), r["B_haz_warned"], ks(r, "engine"), ks(r, "aileron"), ks(r, "rudder")])
fs3_tbl = table(["Küme", "Yöntem", "AUROC", "≤5 s tespit", "Hata durumundan önce uyarı", "Motor", "Aileron", "Rudder"], fs3)

dumb_tbl = table(["Model", "Ham 40 sinyal", "PCA girdisi (15–16 bileşen)", "Sparse PCA girdisi", "Fark (PCA − ham)"],
                 [[m, f2(phys[m]["AUROC"], 3), f2(phys[m + "+PCA"]["AUROC"], 3),
                   f2(phys[m + "+SPCA"]["AUROC"], 3) if m + "+SPCA" in phys else "–",
                   f"{phys[m + '+PCA']['AUROC'] - phys[m]['AUROC']:+.3f}"] for m in TEMPORAL if m + "+PCA" in phys])

rca_tbl = table(["Arıza", "S-NLPCA", "Sparse PCA", "XGBoost (TreeSHAP)"],
                [[KIND[k]] + ["<br>".join(f"`{c}` ({n})" for c, n in D["rca"][m][k][:3]) for m in ["S-NLPCA", "SparsePCA", "SUP-XGB"]]
                 for k in ["engine", "aileron", "elevator", "rudder"]])

dec_html = re.search(r'<table class="dec">.*?<tbody>(.*?)</tbody>', TPL, re.S).group(1)
dec_rows = [[html2md(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)]
            for tr in re.findall(r"<tr>(.*?)</tr>", dec_html, re.S)]
dec_tbl = table(["Karar", "Dayanak", "Tür"], dec_rows)
refs = [html2md(li) for li in re.findall(r"<li>(.*?)</li>", re.search(r'<ol class="refs">(.*?)</ol>', TPL, re.S).group(1), re.S)]
ref_md = "\n".join(f"{i}. {r}" for i, r in enumerate(refs, 1))

fin, sup, sn = phys["ENS_SUP-XGB|S-NLPCA"], phys["SUP-XGB"], phys["S-NLPCA"]
tr = D["trace"]

README = f"""# İHA uçuş verisinde anomali tespiti, kök neden ve erken uyarı

ALFA (CMU AirLab, sabit kanatlı İHA, 47 uçuş) veri seti üzerinde PCA türevlerinin (PCA, Sparse PCA, Kernel PCA, NLPCA, S-NLPCA, PCA-AAE) ve derin zaman serisi dedektörlerinin (LSTM-AE, GRU, USAD, TranAD, MTAD-GAT, GDN, VQRAE) aynı veri, aynı bölme ve aynı metriklerle karşılaştırması. Derin modellerin beşi yazarların resmî GitHub kodlarıyla çalıştırıldı. Veri hazırlığındaki her kararın literatür dayanağı aşağıda verildi.

*Benchmark of PCA-family dimensionality reduction and deep multivariate time-series anomaly detectors for fault detection, root cause analysis and early warning on the ALFA UAV dataset.*

Bu README, [`report.html`](report.html) raporundaki bütün sonuçları içerir. Grafikli sürüm için `report.html` dosyasını tarayıcıda açın. README `python build_readme.py` ile sonuç dosyalarından üretilir.

## Özet

- **Nihai model: XGBoost VEYA S-NLPCA.** AUROC {f2(fin['AUROC'])}. Motor arızaları {ks(fin, 'engine')} yakalandı. Hata durumuna giren uçuşlarda önceden uyarı oranı {fin['B_haz_warned']} (medyan {f2(fin['B_lead_med'], 1)} s önce).
- **Görülmemiş arızaya dayanıklılık.** Bir arıza tipi eğitimden tamamen çıkarıldığında XGBoost tek başına {tot['sup'][0]}/{tot['sup'][1]} arıza yakaladı, füzyon {tot['ens'][0]}/{tot['ens'][1]}.
- **En büyük kazanç veri keşfinden.** Bağlam sinyallerini ve donmuş sensörleri ayıklamak PCA-SPE'nin AUROC'unu {f2(S['all']['PCA-SPE']['AUROC'])}'dan {f2(phys['PCA-SPE']['AUROC'])}'e çıkardı; motor tespiti 0/23'ten {ks(phys['PCA-SPE'], 'engine').split(' ')[0]}'e yükseldi. Denetimsiz en iyi yöntem S-NLPCA ({f2(sn['AUROC'])}).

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
12. [Sınırlamalar](#sınırlamalar)
13. [Kaynakça](#kaynakça)

## Nereden nereye

Aynı veri, aynı 5 katlı bölme ve aynı yanlış alarm bütçesiyle (47 uçuşta en fazla 2 yanlış alarmlı uçuş) her adımın katkısı:

{prog_tbl}

- **Denetimsiz taraf:** {f2(S['all']['PCA-SPE']['AUROC'])}'dan {f2(sn['AUROC'])}'e çıktı. Kazancın çoğu veri keşfinden geldi, model değişikliğinin payı küçük.
- **Denetimli katman:** motor arızası tespitini 0/23'ten {ks(sup, 'engine')}'e çıkardı.
- **Füzyon:** bilinen arızalarda biraz hız kaybı var (ilk 5 s'de yakalama {pct(sup['B_det5'])} → {pct(fin['B_det5'])}). Karşılığında görülmemiş arıza tiplerinde yakalanan arıza {tot['sup'][0]}/{tot['sup'][1]}'dan {tot['ens'][0]}/{tot['ens'][1]}'ya çıktı ve hata durumundan önce uyarı {fin['B_haz_warned']}'ya yükseldi.
- **En iyi sonuç verenler:** etiketli veri varsa XGBoost, yoksa S-NLPCA ve NLPCA-AE. Kök neden açıklaması önemliyse Sparse PCA (arıza tipi doğruluğu {pct(phys['SparsePCA']['isolation_acc'])}).

## Sürüm 2'de neler değişti

Bağlam sinyallerini ICC ile kontrol ederken bir veri kalitesi sorunu ortaya çıktı: **hava hızı sensörü 47 uçuşun 34'ünde sürekli 0 değeri veriyor** ve yalnızca Temmuz 2018 oturumlarında çalışıyor. Donmuş sensör taramasında iki sinyal daha bulundu: dikey hız hedefi 44/47, bir servo kanalı 45/47 uçuşta donmuş. Sürüm 1 bu sinyalleri içeriyordu ve "fizik türetilmiş" sinyaller de hava hızını kullandığı için yanlış hesaplanmıştı.

Düzeltmeler:

- Eğitim uçuşlarının yarısından fazlasında donmuş olan her sinyal otomatik olarak atılıyor.
- Bozuk sensörden türeyen sinyaller (hava hızı hatası, dikey hız hatası) ve uçuşa özgü görev parametresi olan komut hava hızı çıkarıldı.
- Fizik türetilmiş sinyallerde hız olarak GPS yer hızı kullanılıyor.
- Tüm deneyler baştan çalıştırıldı. Sürüm 1 sonuçları `results_v1/` klasöründe.

{v12}

Değişen sonuçlar:

- **PCA-SPE ve Sparse PCA düştü.** Sürüm 1'deki skorun bir kısmı Temmuz oturumu ile diğer oturumlar arasındaki farktan geliyordu.
- **Denetimsiz en iyi yöntem artık S-NLPCA.** Nihai modelin denetimsiz katmanı Sparse PCA'dan S-NLPCA'ya değişti.
- **PCA'yı derin modellere girdi yapmak** sürüm 1'de karışık sonuç veriyordu; sürüm 2'de çoğunlukla zarar veriyor, yalnızca USAD ve VQRAE biraz iyileşiyor.
- **Fizik türetilmiş sinyallerin** denetimli modele katkısı ortadan kalktı; nihai modele alınmadı.

Değişmeyen sonuçlar: korelasyonlu sinyalleri budamak PCA'ya zarar veriyor; arızadan önce öncül sinyal yok; denetimli katman görmediği arıza tipinde zayıf kalıyor.

## Nihai model

```mermaid
flowchart LR
    T["Telemetri<br/>36 topic · 392 sütun · 10 Hz"] --> K0["Katman 0 · Kürasyon<br/>sabit/kopya/donmuş sensör ✕<br/>bağlam sinyalleri ✕<br/>rc-in ✕ (sızıntı)<br/>+ takip hataları<br/>mod geçişi kırpma · z-skor<br/>→ 40 fiziksel sinyal"]
    K0 -- "yalnızca normal uçuşlarla eğitim" --> K1["Katman 1 · S-NLPCA<br/>otokodlayıcı 40→15→40<br/>tanh · L1 seyreklik<br/>bilinmeyen anomaliler"]
    K0 -- "etiketli arızalarla eğitim" --> K2["Katman 2 · XGBoost<br/>ham + kayan pencere ist.<br/>+ PCA-SPE, IO-ARX artıkları<br/>~300 girdi · 400 ağaç<br/>bilinen arıza tipleri"]
    K1 -- "s₁ / eşik₁" --> F{{"max(s₁, s₂)<br/>VEYA"}}
    K2 -- "s₂ / eşik₂" --> F
    F -- "> 1" --> A["ALARM"]
    K1 -.-> R1["kök neden: sinyal başına<br/>yeniden yapılandırma hatası"]
    K2 -.-> R2["kök neden: TreeSHAP"]
    A -. "yalnız Katman 1 tetiklediyse:<br/>yeni tip anomali → etiketle → yeniden eğit" .-> K2
```

İki model paralel çalışır ve birbirini görmez. Her skor, en fazla 2 yanlış alarmlı uçuşa izin veren kendi eşiğine bölünür. Hangisi önce 1'i aşarsa alarm o anda verilir. Alarmı hangi katmanın verdiği de bilgi taşır.

### Bileşenler

- **Katman 0 · Kürasyon:** her eğitim katında yalnızca eğitim uçuşlarıyla yapılır. Sabit ve birebir kopya sütunlar ile eğitim uçuşlarının yarısından fazlasında donmuş sensörler atılır. Bağlam sinyalleri ve pilot kumandası çıkarılır. Roll ve pitch takip hataları eklenir. Her dizinin ilk 5 s'si ve normal dizilerin son 3 s'si kırpılır. Sonuç 40 sinyal, z-skorlu.
- **Katman 1 · S-NLPCA:** Kramer (1991) nonlineer PCA'sı; tek gizli katmanlı (128, tanh) darboğazlı bir otokodlayıcı. Darboğaz boyutu PCA'nın %95 varyans bileşen sayısı (katlara göre 15–16). Gizil koda ve ilk katman ağırlıklarına L1 cezası eklenir. Yalnızca normal veriyle eğitilir. Skor: sinyal başına kare hata, doğrulama medyanı ve IQR ile normalize edilir, sinyaller üzerinden ortalanır, 1 s nedensel hareketli ortalamadan geçer.
- **Katman 2 · XGBoost:** 400 ağaç, derinlik 5, öğrenme oranı 0.05, sınıf dengesi ağırlıklı. Girdi: ham sinyaller, 1 s ortalama, 2 s standart sapma, 1 s değişim, PCA-SPE artık kareleri ve IO-ARX (komut → tepki) artıkları. Hedef: her 0.1 s'de "arıza var mı". Kök neden TreeSHAP ile sinyal bazında toplanır.
- **Karar:** füzyon = max(s₁/eşik₁, s₂/eşik₂). Eşikler kabul edilebilir yanlış alarm oranına göre seçilir; bu çalışmada 47 uçuşta en fazla 2 yanlış alarmlı uçuş.

### Performans

{sup_tbl}

Bilinen arızalarda füzyon XGBoost'tan biraz daha yavaş, çünkü aynı yanlış alarm bütçesi iki model arasında paylaşılıyor. Buna karşılık hata durumundan önce uyarıda füzyon daha iyi. Asıl kazanç görülmemiş arızalarda:

{hold_tbl}

Her satırda o arıza tipi eğitimden tamamen çıkarılıp yalnızca o tip ve normal uçuşlarla test edildi. S-NLPCA sütunu 47 uçuşluk ana deneyden. Aileron arızaları hâlâ zayıf nokta; bu arızaların çoğunda otopilot sapmayı birkaç saniye içinde telafi ediyor.

**Örnek uçuş** ({D['flight'].replace('carbonZ_', '')}, motor arızası): arıza 0 s'de, hata durumu (≥10 m irtifa kaybı) {tr['t_haz']} s'de. S-NLPCA {tr['S-NLPCA']['det']} s'de (hata durumundan sonra), XGBoost {tr['SUP-XGB']['det']} s'de, füzyon {tr['ENS_SUP-XGB|S-NLPCA']['det']} s'de alarm verdi; yani hata durumundan {tr['t_haz'] - tr['ENS_SUP-XGB|S-NLPCA']['det']:.1f} s önce.

## Kararlar ve literatür dayanakları

Tür sütunu: **Literatür** doğrudan yayına dayanıyor. **Literatür + veri** yayına dayanıyor ve bu çalışmanın deneyiyle doğrulandı. **Tasarım kararı** literatürde doğrudan karşılığı yok; ilgili literatür ve gerekçe verildi. Köşeli parantezdeki numaralar [Kaynakça](#kaynakça) bölümüne karşılık geliyor.

{dec_tbl}

## Veri seti

**ALFA** [45]: CMU, Carbon-Z sabit kanatlı İHA, 47 otonom uçuş. 10'u normal, 37'si arızalı (23 motor, 7 aileron, 4 rudder, 2 elevatör, 1 karma). Lisans CC0. Arızalar gerçek uçuşta oluşturulmuş ve arıza anı etiketli. Veri 36 ROS topic'inden geliyor ve çoğu sütun birbirinden türetilmiş.

## Veri keşfi

İndirgeme hunisi:

| Ham sayısal sütun | Sabit olmayan | Kopyasız | \\|r\\| > 0.99 grupları birleşince | Fiziksel küme | PCA bileşeni (%95 varyans) |
|---|---|---|---|---|---|
| 392 | 131 (261 sabit) | 124 | 77 | 40 (bağlam, sızıntı, donmuş sensör ✕) | 15–16 |

124 sütunun tamamında %95 varyans 35 bileşenle, %99 varyans 53 bileşenle açıklanıyor.

### Bulgular

- **Bağlam sinyalleri:** 124 sütunun yaklaşık yarısı uçuştan uçuşa değişen ama arızayla ilgisiz bilgi: konum, irtifa seviyesi, basınç, sıcaklık, manyetometre, yön açısı. ICC (sınıf içi korelasyon) uçuş düzeyindeki bağlamı (konum, basınç, sıcaklık, hedef koordinatlar; ICC ≈ 1) buluyor, yöne bağlı sinyalleri bulamıyor (elle seçimi ayırma AUROC'u {D['icc_auc']}).
- **Donmuş sensörler:** hava hızı sensörü 47 uçuşun 34'ünde 0 veriyor; dikey hız hedefi 44/47, bir servo kanalı 45/47 uçuşta donmuş. Bu sinyaller tutulursa oturum farkı arıza gibi görünür.
- **Mod geçişleri:** normal uçuşlardaki en yüksek skorların hepsi dizilerin ilk 2–3 s'sinde veya son anında çıkıyor; bunlar otonom moda giriş ve çıkış anları.
- **Hata durumu zamanlaması:** motor arızasından sonra ≥10 m irtifa kaybına 3.3–17 s içinde giriliyor (medyan ~7 s). 26 uçuş bu duruma giriyor.
- **Öncül yok:** arızadan önceki 10 s, tüm yöntemlerde normal uçuştan ayırt edilemiyor (AUROC 0.40–0.53). ALFA'da arızalar ani enjekte edildiği için bu beklenen bir sonuç.

### Veri keşfi seçenekleri ve dedektörler

{fs_tbl}

Naif kümede XGBoost çalıştırılmadı. Motor tespiti ≤2 yanlış alarmlı uçuş bütçesinde. MTAD-GAT 124 sütunla 8 GB GPU'da bellek yetersizliğine düştü; özellik-dikkat katmanı sütun sayısının karesiyle büyüyor.

Ayrıntılı kıyas (öznitelik kümesi × dedektör × füzyon):

{fs3_tbl}

## Deney protokolü

- **Bölme:** uçuş bazında 5 kat, arıza tipleri katlara dengeli dağıtıldı [29].
- **Eğitim:** normal uçuşlar ve arızalı uçuşların arıza öncesi kısmı (t_arıza − 1 s'ye kadar). Eğitim uçuşlarının %20'si doğrulama için ayrıldı.
- **Ortak skor:** her yöntem orijinal sinyal uzayında işaretli artık üretiyor. Sinyal başına hata doğrulama medyanı ve IQR ile normalize edilip ortalanıyor, 1 s nedensel hareketli ortalamadan geçiyor.
- **Metrikler:** nokta bazlı AUROC/AUPRC (point-adjust yok). Olay bazlı metrikler 47 uçuşta en fazla 2 yanlış alarmlı uçuş bütçesinde: ilk 5 s'de tespit oranı, medyan gecikme, hata durumundan önce uyarı.
- **Kök neden:** arızadan sonraki 5 s'deki sinyal başına hata vektöründen birini-dışarıda-bırak en yakın merkez ile arıza tipi sınıflaması.

## Denetimsiz dedektörlerin karşılaştırması

Fiziksel öznitelik kümesi, AUROC'a göre sıralı. Olay sütunları ≤2 yanlış alarmlı uçuş bütçesinde; arıza sütunlarında "yakalanan/toplam (medyan gecikme)".

{main_tbl}

Nonlineer PCA (NLPCA-AE ve seyrek sürümü S-NLPCA) en iyi sonucu verdi, onu TranAD ({f2(phys['TranAD']['AUROC'])}) izliyor. Bütün denetimsiz yöntemler dar bir aralıkta ve hiçbiri motor arızasını ~10 s'den önce yakalayamıyor. Bu, doğru değerlendirildiğinde basit yöntemlerin yeni derin modellerle başa baş olduğu bulgusuyla uyumlu (Sarfraz ve ark., ICML 2024, "Quo Vadis, Unsupervised Time Series Anomaly Detection?"; Liu & Paparrizos, NeurIPS 2024, TSB-AD).

- **S-NLPCA:** "S-NLPCA" adıyla bir anomali makalesi bulunamadı; bu yüzden Kramer NLPCA'sına [46] L1 seyreklik eklenerek bu çalışmada uygulandı. Seyreklik sonucu belirgin değiştirmedi.
- **PCA-AAE:** makalenin (Ali & Almisbahi, Electronics 2025) kodu yok; tarife göre uygulanan sürüm PCA-SPE'nin altında kaldı.
- **VQRAE:** resmî koduyla çalıştı (QRNN çekirdeği yerine reponun saf PyTorch yolu), ama bu veride zayıf.

### PCA, derin modellerin girdisi olarak

{dumb_tbl}

Düzeltilmiş veride PCA girdisi yalnızca USAD ve VQRAE'yi biraz iyileştirdi; TranAD, LSTM-AE ve MTAD-GAT'ı kötüleştirdi. Sparse PCA girdisi de PCA ile aynı seviyede kaldı. 40 sinyallik bu ölçekte boyut indirgeme derin modellere girdi olarak kazanç sağlamıyor; 200+ parametrede ise bellek ve hız için gerekli olabilir.

## Kök neden

Her arıza tipinde en sık ilk-4'e giren sinyaller (parantez içinde kaç uçuşta girdiği):

{rca_tbl}

Motor arızasında üç yöntem de aynı zinciri buluyor: motor duruyor, otopilot gaz komutunu (`vfr_hud/throttle`, gaz servo kanalı) artırıyor ama uçak hızlanmıyor ve irtifa hatası büyüyor. Kontrol yüzeyi arızalarında atıf servo kanallarına ve takip hatalarına gidiyor. Kök neden isabetinde Sparse PCA ({pct(phys['SparsePCA']['isolation_acc'])}) S-NLPCA'dan ({pct(sn['isolation_acc'])}) iyi; açıklama ön plandaysa Katman 1'e Sparse PCA eklenebilir.

## Kendi veriniz için

1. İndirgeme hunisini çalıştırın (`eda.py`) ve donmuş sensör taramasını yapın: her sütun için uçuş başına standart sapmaya bakın.
2. Sütunları "dinamik / komut / bağlam / türetilmiş" olarak sınıflandırın. ICC (`icc_context.py`) uçuş düzeyindeki bağlamı otomatik bulur; yöne bağlı sinyaller için alan bilgisi gerekir.
3. Öncül testini yapın. Arızadan önceki pencerede sinyal varsa gerçek "10 s önceden tahmin" mümkün; yoksa hedef "hata durumundan önce uyarı" olmalı.
4. Yükleyiciyi değiştirip `bench.py`, `supervised.py` ve `evaluate.py`'yi aynen çalıştırın. Görülmemiş arıza testini mutlaka yapın.
5. Uçuş fazı etiketiniz varsa normal davranışı faza göre modelleyin [23][25]; mod geçişi kırpmasının yerini bu almalı.

## Kurulum ve çalıştırma

```bash
pip install numpy pandas scikit-learn torch torch-geometric xgboost matplotlib
bash scripts/download_data.sh      # ALFA verisi -> data/processed (~850 MB)
bash scripts/setup_repos.sh        # resmî yöntem repoları -> repos/ (sabit commit + uyumluluk yamaları)

python alfa_loader.py                                       # 10 Hz birleşik önbellek: data/alfa_10hz.pkl
python eda.py                                               # indirgeme hunisi, PCA varyansı
python icc_context.py                                       # ICC ile bağlam sinyali analizi
python bench.py --features phys                             # denetimsiz yöntemlerin tümü
python bench.py --features phys --methods PCA-SPE S-NLPCA   # yalnız seçilenler
python supervised.py --features phys                        # XGBoost + TreeSHAP
python supervised.py --features phys --holdout_kind engine  # görülmemiş arıza testi
FS=phys python evaluate.py                                  # metrikler + füzyonlar -> results/phys/summary.csv
python build_report.py                                      # report.html
python build_readme.py                                      # README.md
```

`run_v3.sh` bütün deneyleri sırayla çalıştırır (RTX 4070 8 GB ile ~2 saat).

| Dosya | İçerik |
|---|---|
| `alfa_loader.py` | 36 ROS topic'ini 10 Hz tek tabloya hizalar, arıza anı etiketlerini çıkarır |
| `bench.py` | öznitelik kümeleri, ön işleme, bütün denetimsiz yöntemler, ortak protokol |
| `supervised.py` | XGBoost erken uyarı katmanı, TreeSHAP kök neden, `--holdout_kind`, `--sub spca` |
| `evaluate.py` | AUROC/AUPRC, bütçe bazlı olay metrikleri, kök neden değerlendirmesi, füzyonlar |
| `eda.py`, `icc_context.py` | veri keşfi |
| `build_report.py`, `report_template.html`, `report.html` | rapor |
| `build_readme.py` | bu README |
| `results/` | her yöntemin uçuş başına skorları (`*.pkl`) ve özet tablolar (`summary.csv`) |
| `results_v1/` | hava hızı sensörü düzeltmesinden **önceki** sonuçlar; güncel değil |
| `patches/` | GDN (PyG ≥2) ve TranAD (torch ≥2) için tek satırlık uyumluluk yamaları |

## Sınırlamalar

- Küçük veri: 37 arızalı uçuş, bazı tiplerde 2–7 örnek. Tek tohum ve 5 kat kullanıldı. ±0.03 AUROC farklarını anlamlı saymayın.
- Hiperparametreler resmî repoların varsayılanları; yöntem başına ayar yapılmadı.
- GDN (PyG ≥2) ve TranAD (torch ≥2) için tek satırlık uyumluluk yamaları yapıldı. VQRAE'de cupy çekirdeği yerine reponun saf PyTorch yolu kullanıldı. PCA-AAE ve S-NLPCA bu çalışmada uygulandı.
- Bütçe bazlı olay metrikleri test etiketleriyle seçilen bir işletim noktasıdır, dağıtım performansı değildir. Doğrulama eşiğiyle elde edilen değerler `results/phys/summary.csv` dosyasında.
- Hava hızı sensörü çıkarıldığı için motor arızasının en doğrudan fiziksel belirtisi kullanılmadı.

## Kaynakça

Kaynak 1–45 künyeleri DOI kaydından (Crossref) veya yayıncı sayfasından kontrol edildi; tam metinler okunmadı. 46 numaralı kaynak DOI ile kontrol edilmedi.

{ref_md}

Karşılaştırılan yöntemler: TranAD (Tuli ve ark., VLDB 2022), USAD (Audibert ve ark., KDD 2020), MTAD-GAT (Zhao ve ark., ICDM 2020), GDN (Deng & Hooi, AAAI 2021), VQRAE (Kieu ve ark., ICDE 2022), LSTM-NDT (Hundman ve ark., KDD 2018 [34]), Kernel PCA (Hoffmann, Pattern Recognition 2007), PCA-AAE (Ali & Almisbahi, Electronics 2025).
"""
open(os.path.join(HERE, "README.md"), "w", encoding="utf-8").write(README)
print("README.md", len(README), "karakter;", len(dec_rows), "karar;", len(refs), "kaynak;", len(methods), "yöntem")
