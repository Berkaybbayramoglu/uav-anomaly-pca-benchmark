"""results/*.csv + results/report_data.json + report_template.html -> README.md (TR) & README_ENG.md (EN)."""
import html
import json
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "results", "report_data.json"), encoding="utf-8") as f:
    D = json.load(f)
S = {fs: {r["method"]: r for r in D[f"summary_{fs}"]} for fs in ["phys", "phys_plus", "phys_pruned", "all"]}
phys = S["phys"]
V1 = {r["method"]: r for r in pd.read_csv(os.path.join(HERE, "results_v1", "phys", "summary.csv")).to_dict("records")}
with open(os.path.join(HERE, "report_template.html"), encoding="utf-8") as f:
    TPL = f.read()

UNSUP = ["PCA-SPE", "SparsePCA", "KernelPCA", "NLPCA-AE", "S-NLPCA", "PCA-AAE", "IO-ARX", "IO-GRU",
         "GRU-Forecast", "LSTM-AE", "USAD", "TranAD", "MTAD-GAT", "GDN", "VQRAE"]
TEMPORAL = ["GRU-Forecast", "LSTM-AE", "USAD", "TranAD", "MTAD-GAT", "GDN", "VQRAE"]

KIND_TR = {"engine": "Motor", "aileron": "Aileron", "elevator": "Elevatör", "rudder": "Rudder"}
KIND_EN = {"engine": "Engine", "aileron": "Aileron", "elevator": "Elevator", "rudder": "Rudder"}

TYPE_TR = {
    "PCA-SPE": "Doğrusal alt uzay",
    "SparsePCA": "Seyrek alt uzay",
    "KernelPCA": "Çekirdek alt uzay",
    "NLPCA-AE": "Nonlineer PCA (Kramer AE)",
    "S-NLPCA": "Seyrek nonlineer PCA",
    "PCA-AAE": "PCA + adversarial AE",
    "IO-ARX": "Girdi-çıktı, doğrusal",
    "IO-GRU": "Girdi-çıktı, GRU",
    "GRU-Forecast": "Tahmin (LSTM-NDT tarzı)",
    "LSTM-AE": "Yeniden yapılandırma",
    "USAD": "Adversarial AE",
    "TranAD": "Transformer",
    "MTAD-GAT": "Graf dikkat + GRU",
    "GDN": "Öğrenilen sensör grafiği",
    "VQRAE": "Robust varyasyonel QRNN",
    "SUP-XGB": "Denetimli XGBoost",
    "SUP-XGB-SPCA": "Denetimli XGBoost (Sparse PCA artıklı)",
    "SUP-XGB-PLUS": "Denetimli XGBoost (phys_plus)",
    "ENS_SUP-XGB|S-NLPCA": "Füzyon (VEYA)",
    "ENS_SUP-XGB|SparsePCA": "Füzyon (VEYA)",
    "ENS_SUP-XGB|PCA-SPE": "Füzyon (VEYA)",
}

TYPE_EN = {
    "PCA-SPE": "Linear subspace",
    "SparsePCA": "Sparse subspace",
    "KernelPCA": "Kernel subspace",
    "NLPCA-AE": "Nonlinear PCA (Kramer AE)",
    "S-NLPCA": "Sparse nonlinear PCA",
    "PCA-AAE": "PCA + adversarial AE",
    "IO-ARX": "Input-output, linear",
    "IO-GRU": "Input-output, GRU",
    "GRU-Forecast": "Forecasting (LSTM-NDT style)",
    "LSTM-AE": "Reconstruction",
    "USAD": "Adversarial AE",
    "TranAD": "Transformer",
    "MTAD-GAT": "Graph attention + GRU",
    "GDN": "Learned sensor graph",
    "VQRAE": "Robust variational QRNN",
    "SUP-XGB": "Supervised XGBoost",
    "SUP-XGB-SPCA": "Supervised XGBoost (Sparse PCA residuals)",
    "SUP-XGB-PLUS": "Supervised XGBoost (phys_plus)",
    "ENS_SUP-XGB|S-NLPCA": "Fusion (OR)",
    "ENS_SUP-XGB|SparsePCA": "Fusion (OR)",
    "ENS_SUP-XGB|PCA-SPE": "Fusion (OR)",
}

CODE = {
    "USAD": "manigalati/usad",
    "TranAD": "imperial-qore/TranAD",
    "MTAD-GAT": "ML4ITS/mtad-gat-pytorch",
    "GDN": "d-ailin/GDN",
    "VQRAE": "tungk/Bi-VQRAE",
    "PCA-SPE": "scikit-learn",
    "SparsePCA": "scikit-learn",
    "KernelPCA": "scikit-learn",
}


def f2(x, nd=2, suf=""):
    return "–" if x is None or x != x else f"{x:.{nd}f}{suf}"


def pct(x, lang="tr"):
    if x is None or x != x:
        return "–"
    v = round(100 * x)
    return f"%{v}" if lang == "tr" else f"{v}%"


def ks(r, k):
    v = r.get(f"K_{k}")
    return v.replace(" (nans)", "") if isinstance(v, str) else "–"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(out)


def mrow(name, r, lang="tr", bold=False):
    base = name.replace("+PCA", "").replace("+SPCA", "")
    if lang == "tr":
        extra = " · PCA girdisi" if name.endswith("+PCA") else (" · Sparse PCA girdisi" if name.endswith("+SPCA") else "")
        typ = TYPE_TR.get(base, "") + extra
        src = CODE.get(base, "bu çalışma")
    else:
        extra = " · PCA input" if name.endswith("+PCA") else (" · Sparse PCA input" if name.endswith("+SPCA") else "")
        typ = TYPE_EN.get(base, "") + extra
        src = CODE.get(base, "this work")
    n = f"**{name}**" if bold else name
    return [
        n, typ, f2(r["AUROC"]), f2(r["AUPRC"]), pct(r["B_det5"], lang), f2(r["B_delay_med"], 1, " s"),
        r["B_haz_warned"], ks(r, "engine"), ks(r, "aileron"), ks(r, "rudder"), ks(r, "elevator"),
        pct(r["isolation_acc"], lang), src,
    ]


def html2md(s):
    s = re.sub(r'<span class="tag (lit|dat|own)">([^<]+)</span>', r"\2", s)
    s = re.sub(r'<span class="code">([^<]+)</span>', r"`\1`", s)
    s = re.sub(r"</?em>", "*", s)
    s = re.sub(r"</?strong>", "**", s)
    s = re.sub(r"<sub>([^<]+)</sub>", r"_\1", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(re.sub(r"\s+", " ", s)).strip()
    for k, v in {"{{PCA_AUC}}": f2(phys["PCA-SPE"]["AUROC"]), "{{ALL_AUC}}": f2(S["all"]["PCA-SPE"]["AUROC"])}.items():
        s = s.replace(k, v)
    return s


def ref_to_en(r):
    return (r.replace(" ve ark.", " et al.")
             .replace("Doktora tezi", "PhD thesis")
             .replace("2. baskı", "2nd ed.")
             .replace("3. baskı", "3rd ed."))


# --- shared extracted tables & references ---------------------------------------------------------
methods = [m for m in UNSUP if m in phys] + [m + suf for m in TEMPORAL for suf in ("+PCA", "+SPCA") if m + suf in phys]
methods.sort(key=lambda m: -phys[m]["AUROC"])

sup_list = [m for m in ["SUP-XGB", "SUP-XGB-SPCA", "ENS_SUP-XGB|S-NLPCA", "ENS_SUP-XGB|SparsePCA", "ENS_SUP-XGB|PCA-SPE"]
            if m in phys]
v12_list = [m for m in ["PCA-SPE", "SparsePCA", "S-NLPCA", "NLPCA-AE", "TranAD", "TranAD+PCA", "MTAD-GAT", "SUP-XGB"]
            if m in V1 and m in phys]

dec_html = re.search(r'<table class="dec">.*?<tbody>(.*?)</tbody>', TPL, re.S).group(1)
dec_rows_tr = [[html2md(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)]
               for tr in re.findall(r"<tr>(.*?)</tr>", dec_html, re.S)]
refs_tr = [html2md(li) for li in re.findall(r"<li>(.*?)</li>", re.search(r'<ol class="refs">(.*?)</ol>', TPL, re.S).group(1), re.S)]
refs_en = [ref_to_en(r) for r in refs_tr]

fin, sup, sn = phys["ENS_SUP-XGB|S-NLPCA"], phys["SUP-XGB"], phys["S-NLPCA"]
pca_auc = f2(phys["PCA-SPE"]["AUROC"])
all_auc = f2(S["all"]["PCA-SPE"]["AUROC"])
tr = D["trace"]

# Holdout totals
tot = {"sup": [0, 0], "un": [0, 0], "ens": [0, 0]}
for k in ["engine", "aileron", "rudder", "elevator"]:
    h, e = phys.get(f"SUP-XGB_holdout-{k}"), phys.get(f"ENS_SUP-XGB_holdout-{k}|S-NLPCA")
    if h and e:
        for key, r in [("sup", h), ("un", phys["S-NLPCA"]), ("ens", e)]:
            a, b = ks(r, k).split(" ")[0].split("/")
            tot[key][0] += int(a)
            tot[key][1] += int(b)


# ==================================================================================================
# TURKISH README.md
# ==================================================================================================
MHEAD_TR = ["Yöntem", "Tür", "AUROC", "AUPRC", "≤5 s tespit", "Medyan gecikme", "Hata durumundan önce uyarı",
            "Motor", "Aileron", "Rudder", "Elevatör", "Kök neden: arıza tipi doğruluğu", "Kod"]

main_tbl_tr = table(MHEAD_TR, [mrow(m, phys[m], "tr", m in ("S-NLPCA", "NLPCA-AE")) for m in methods])
sup_tbl_tr = table(MHEAD_TR, [mrow(m, phys[m], "tr", m == "ENS_SUP-XGB|S-NLPCA") for m in sup_list])

pg_tr = [
    ["1. Başlangıç: tüm 124 sütun + PCA-SPE", S["all"]["PCA-SPE"]],
    ["2. Veri keşfi: bağlam, sızıntı, donmuş sensör ayıklandı (PCA-SPE)", phys["PCA-SPE"]],
    ["3. En iyi denetimsiz model: S-NLPCA", phys["S-NLPCA"]],
    ["4. En iyi derin zaman serisi modeli: TranAD (resmî kod)", phys["TranAD"]],
    ["5. Denetimli XGBoost katmanı", phys["SUP-XGB"]],
    ["**6. Nihai: XGBoost VEYA S-NLPCA**", phys["ENS_SUP-XGB|S-NLPCA"]],
]
prog_tbl_tr = table(
    ["Adım", "AUROC", "Motor arızası tespiti", "Hata durumundan önce uyarı", "İlk 5 s'de yakalama"],
    [[n, f2(r["AUROC"]), ks(r, "engine"), r["B_haz_warned"], pct(r["B_det5"], "tr")] for n, r in pg_tr],
)

v12_tr = table(
    ["Yöntem", "AUROC · sürüm 1", "AUROC · sürüm 2", "Motor · sürüm 1", "Motor · sürüm 2"],
    [[m, f2(V1[m]["AUROC"]), f2(phys[m]["AUROC"]), ks(V1[m], "engine"), ks(phys[m], "engine")] for m in v12_list],
)

hold_rows_tr = []
for k in ["engine", "aileron", "rudder", "elevator"]:
    h, e = phys.get(f"SUP-XGB_holdout-{k}"), phys.get(f"ENS_SUP-XGB_holdout-{k}|S-NLPCA")
    if h and e:
        hold_rows_tr.append([KIND_TR[k], ks(phys["SUP-XGB"], k), ks(h, k), ks(phys["S-NLPCA"], k), ks(e, k)])
hold_rows_tr.append(["**Toplam**", "–", f"{tot['sup'][0]}/{tot['sup'][1]}", f"{tot['un'][0]}/{tot['un'][1]}",
                     f"**{tot['ens'][0]}/{tot['ens'][1]}**"])
hold_tbl_tr = table(
    ["Test edilen arıza", "XGBoost, eğitimde görmüş", "XGBoost, hiç görmemiş", "S-NLPCA tek başına",
     "Füzyon, XGBoost görmemiş"],
    hold_rows_tr,
)

fs_rows_tr = []
for fs, label in [("all", "Tüm 124 sütun (naif)"), ("phys", "**Fiziksel küme (seçilen)**"),
                  ("phys_pruned", "Fiziksel + korelasyon budama"), ("phys_plus", "Fiziksel + fizik türetilmiş")]:
    p, s_ = S[fs].get("PCA-SPE"), S[fs].get("SUP-XGB")
    fs_rows_tr.append([label, f2(p["AUROC"]), ks(p, "engine"), f2(s_["AUROC"]) if s_ else "–",
                       pct(s_["B_det5"], "tr") if s_ else "–"])
fs_tbl_tr = table(
    ["Öznitelik kümesi", "PCA-SPE AUROC", "PCA-SPE motor tespiti", "XGBoost AUROC", "XGBoost ≤5 s tespit"],
    fs_rows_tr,
)

fs3_tr = []
for fs in ["phys", "phys_pruned", "phys_plus"]:
    for m in ["PCA-SPE", "SparsePCA", "TranAD+PCA", "SUP-XGB", "ENS_SUP-XGB|SparsePCA", "ENS_PCA-SPE+TranAD+PCA"]:
        r = S[fs].get(m)
        if r:
            fs3_tr.append([fs, m, f2(r["AUROC"]), pct(r["B_det5"], "tr"), r["B_haz_warned"],
                           ks(r, "engine"), ks(r, "aileron"), ks(r, "rudder")])
fs3_tbl_tr = table(["Küme", "Yöntem", "AUROC", "≤5 s tespit", "Hata durumundan önce uyarı", "Motor", "Aileron", "Rudder"], fs3_tr)

dumb_tbl_tr = table(
    ["Model", "Ham 40 sinyal", "PCA girdisi (15–16 bileşen)", "Sparse PCA girdisi", "Fark (PCA − ham)"],
    [[m, f2(phys[m]["AUROC"], 3), f2(phys[m + "+PCA"]["AUROC"], 3),
      f2(phys[m + "+SPCA"]["AUROC"], 3) if m + "+SPCA" in phys else "–",
      f"{phys[m + '+PCA']['AUROC'] - phys[m]['AUROC']:+.3f}"] for m in TEMPORAL if m + "+PCA" in phys],
)

rca_tbl_tr = table(
    ["Arıza", "S-NLPCA", "Sparse PCA", "XGBoost (TreeSHAP)"],
    [[KIND_TR[k]] + ["<br>".join(f"`{c}` ({n})" for c, n in D["rca"][m][k][:3]) for m in ["S-NLPCA", "SparsePCA", "SUP-XGB"]]
     for k in ["engine", "aileron", "elevator", "rudder"]],
)

dec_tbl_tr = table(["Karar", "Dayanak", "Tür"], dec_rows_tr)
ref_md_tr = "\n".join(f"{i}. {r}" for i, r in enumerate(refs_tr, 1))

README_TR = f"""# İHA Uçuş Verisinde Anomali Tespiti, Kök Neden ve Erken Uyarı

**Türkçe** | [English](README_ENG.md)

[![Veri Seti](https://img.shields.io/badge/Veri%20Seti-ALFA%20%28CC0%29-2f7a4a.svg)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963)
[![Python](https://img.shields.io/badge/Python-3.10%2B-1d5c86.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](requirements.txt)
[![Rapor](https://img.shields.io/badge/Etkile%C5%9Fimli%20Rapor-report.html-a96300.svg)](report.html)

ALFA (CMU AirLab, sabit kanatlı İHA, 47 uçuş) veri seti üzerinde PCA türevlerinin (**PCA, Sparse PCA, Kernel PCA, NLPCA, S-NLPCA, PCA-AAE**), fizik tabanlı girdi-çıktı modellerinin (**IO-ARX, IO-GRU**), derin zaman serisi dedektörlerinin (**LSTM-AE, GRU-Forecast, USAD, TranAD, MTAD-GAT, GDN, VQRAE**) ve denetimli **XGBoost + TreeSHAP** katmanının aynı veri, aynı 5 katlı uçuş bazlı bölme ve aynı metriklerle sistematik karşılaştırması. Derin modellerin beşi (`TranAD`, `GDN`, `MTAD-GAT`, `VQRAE`, `USAD`) yazarların resmî GitHub depolarıyla sabit commit'lerde çalıştırıldı. Veri hazırlığı ve deney tasarımındaki her kararın literatür dayanağı aşağıda verildi.

> Bu README, [`report.html`](report.html) etkileşimli raporundaki bütün sonuçları içerir. Grafikli ve etkileşimli sürüm için `report.html` dosyasını tarayıcıda açabilirsiniz. Önceden hesaplanmış sonuçlar (`results/`, `report.html`) repoda hazırdır; tüm tablolar `python build_readme.py` ile otomatik olarak üretilir.

## Özet Bulgular

- **Nihai model: XGBoost VEYA S-NLPCA (`ENS_SUP-XGB|S-NLPCA`).** AUROC **{f2(fin['AUROC'])}**. Motor arızaları **{ks(fin, 'engine')}** yakalandı. Hata durumuna (≥10 m irtifa kaybı) giren uçuşlarda önceden uyarı oranı **{fin['B_haz_warned']}** (medyan **{f2(fin['B_lead_med'], 1)} s** önce).
- **Görülmemiş arızaya dayanıklılık.** Bir arıza tipi eğitimden tamamen çıkarıldığında XGBoost tek başına **{tot['sup'][0]}/{tot['sup'][1]}** arıza yakalarken, denetimsiz S-NLPCA ile VEYA füzyonu **{tot['ens'][0]}/{tot['ens'][1]}** arızaya ulaştı.
- **En büyük kazanç veri keşfinden.** Bağlam sinyallerini, sızıntı kanallarını (`rc-in`) ve donmuş sensörleri ayıklamak PCA-SPE'nin AUROC'unu **{all_auc}**'dan **{pca_auc}**'e çıkardı; motor tespiti **0/23**'ten **{ks(phys['PCA-SPE'], 'engine').split(' ')[0]}**'e yükseldi. Denetimsiz en iyi yöntem **S-NLPCA ({f2(sn['AUROC'])})** oldu.
- **Kök neden analizi.** Arıza tipi ayrıştırma doğruluğunda Sparse PCA (**{pct(phys['SparsePCA']['isolation_acc'], 'tr')}**) en yüksek açıklanabilirliği sağladı; S-NLPCA ve TreeSHAP **{pct(sn['isolation_acc'], 'tr')}** doğruluğa ulaştı.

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

{prog_tbl_tr}

- **Denetimsiz taraf:** {all_auc}'dan {f2(sn['AUROC'])}'e çıktı. Kazancın çoğu veri keşfinden geldi, model değişikliğinin payı küçük.
- **Denetimli katman:** motor arızası tespitini 0/23'ten {ks(sup, 'engine')}'e çıkardı ve medyan gecikmeyi 1 s'nin altına indirdi.
- **Füzyon:** bilinen arızalarda biraz hız kaybı var (ilk 5 s'de yakalama {pct(sup['B_det5'], 'tr')} → {pct(fin['B_det5'], 'tr')}). Karşılığında görülmemiş arıza tiplerinde yakalanan arıza {tot['sup'][0]}/{tot['sup'][1]}'dan {tot['ens'][0]}/{tot['ens'][1]}'ya çıktı ve hata durumundan önce uyarı {fin['B_haz_warned']}'ya yükseldi.
- **En iyi sonuç verenler:** etiketli veri varsa XGBoost, yoksa S-NLPCA ve NLPCA-AE. Kök neden açıklaması öncelikliyse Sparse PCA (arıza tipi doğruluğu {pct(phys['SparsePCA']['isolation_acc'], 'tr')}).

## Sürüm 2'de neler değişti

Bağlam sinyallerini ICC (sınıf içi korelasyon) ile kontrol ederken kritik bir veri kalitesi sorunu ortaya çıktı: **hava hızı sensörü 47 uçuşun 34'ünde sürekli 0 değeri veriyor** ve yalnızca Temmuz 2018 oturumlarında çalışıyor. Donmuş sensör taramasında iki sinyal daha bulundu: dikey hız hedefi 44/47, bir servo kanalı 45/47 uçuşta donmuş. Sürüm 1 bu sinyalleri içeriyordu ve "fizik türetilmiş" sinyaller de hava hızını kullandığı için hatalı hesaplanmıştı.

Düzeltmeler:

- Eğitim uçuşlarının yarısından fazlasında donmuş (`std < 1e-6`) olan her sinyal otomatik olarak atılıyor (`FROZEN_FRAC = 0.5`).
- Bozuk sensörden türeyen sinyaller (hava hızı hatası, dikey hız hedefi) ve uçuşa özgü görev parametresi olan komut hava hızı çıkarıldı.
- Fizik türetilmiş sinyallerde (`phys_plus`) hız olarak GPS yer hızı (`vfr_hud/groundspeed`) kullanılıyor.
- Tüm deneyler baştan çalıştırıldı. Sürüm 1 sonuçları karşılaştırma amacıyla `results_v1/` klasöründe arşivlendi.

{v12_tr}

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
    K1 -- "s₁ / eşik₁" --> F{{"max(s₁, s₂)<br/>VEYA"}}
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

{sup_tbl_tr}

Bilinen arızalarda füzyon XGBoost'tan biraz daha yavaş, çünkü aynı yanlış alarm bütçesi iki model arasında paylaşılıyor. Buna karşılık hata durumundan önce uyarıda füzyon daha iyi ({fin['B_haz_warned']}). Asıl kazanç eğitimde hiç görülmemiş arıza tiplerinde ortaya çıkıyor:

{hold_tbl_tr}

Her satırda o arıza tipi eğitimden tamamen çıkarılıp yalnızca o tip ve normal uçuşlarla test edildi. S-NLPCA sütunu 47 uçuşluk ana deneyden alınmıştır. Aileron arızaları hâlâ zayıf nokta; bu arızaların çoğunda otopilot sapmayı birkaç saniye içinde telafi ediyor.

**Örnek uçuş** (`{D['flight'].replace('carbonZ_', '')}`, motor arızası): arıza 0 s'de, hata durumu (≥10 m irtifa kaybı) {tr['t_haz']} s'de gerçekleşiyor. S-NLPCA {tr['S-NLPCA']['det']} s'de (hata durumundan sonra), XGBoost {tr['SUP-XGB']['det']} s'de, füzyon ise {tr['ENS_SUP-XGB|S-NLPCA']['det']} s'de alarm verdi; yani hata durumundan **{tr['t_haz'] - tr['ENS_SUP-XGB|S-NLPCA']['det']:.1f} s önce**.

## Kararlar ve literatür dayanakları

Tür sütunu: **Literatür** doğrudan yayına dayanıyor. **Literatür + veri** yayına dayanıyor ve bu çalışmanın deneyiyle doğrulandı. **Tasarım kararı** literatürde doğrudan karşılığı yok; ilgili literatür ve gerekçe verildi. Köşeli parantezdeki numaralar [Kaynakça](#kaynakça-ve-lisans) bölümüne karşılık gelir.

{dec_tbl_tr}

## Veri seti

**ALFA** [45] (CMU AirLab, Carbon-Z sabit kanatlı İHA, CC0 lisansı): 47 otonom uçuş. Arızalar gerçek uçuşta enjekte edilmiş ve arıza anı ROS `failure_status-*` topic'i ile etiketlenmiştir. Veri 36 ROS topic'inden gelir ve 10 Hz ortak zaman ızgarasına hizalanır; sütunların çoğu birbirinden türetilmiş sensör/durum kanallarıdır.

- **Normal / etiketsiz (11 uçuş):** 10 `no_failure` uçuşu + arıza etiketi bulunmayan 1 `no_ground_truth` uçuşu (`alfa_loader.py` tarafından normal olarak işlenir).
- **Etiketli arızalı (36 uçuş):** 23 motor (`engine`), 7 aileron (1 çift aileron dâhil), 4 rudder (1 karma `rudder_zero__left_aileron` uçuşu dâhil), 2 elevatör.

## Veri keşfi

İndirgeme hunisi:

| Ham sayısal sütun | Sabit olmayan | Kopyasız | \\|r\\| > 0.99 grupları birleşince | Fiziksel küme (`phys`) | PCA bileşeni (%95 varyans) |
|---|---|---|---|---|---|
| 392 | 131 (261 sabit) | 124 | 77 | 40 (bağlam, sızıntı, donmuş sensör ✕) | 15–16 |

124 sütunun tamamında %95 varyans 35 bileşenle, %99 varyans 53 bileşenle açıklanıyor.

### Bulgular

- **Bağlam sinyalleri:** 124 sütunun yaklaşık yarısı uçuştan uçuşa değişen ama arızayla ilgisiz bilgi: konum, irtifa seviyesi, basınç, sıcaklık, manyetometre, yön açısı. ICC (sınıf içi korelasyon) uçuş düzeyindeki bağlamı (konum, basınç, sıcaklık, hedef koordinatlar; ICC ≈ 1) buluyor, yöne bağlı sinyalleri bulamıyor (elle seçimi ayırma AUROC'u {D['icc_auc']}).
- **Donmuş sensörler:** hava hızı sensörü 47 uçuşun 34'ünde 0 veriyor; dikey hız hedefi 44/47, bir servo kanalı 45/47 uçuşta donmuş. Bu sinyaller tutulursa oturum farkı arıza gibi görünür.
- **Mod geçişleri:** normal uçuşlardaki en yüksek skorların hepsi dizilerin ilk 2–3 s'sinde veya son anında çıkıyor; bunlar otonom moda giriş ve çıkış anları.
- **Hata durumu zamanlaması:** motor arızasından sonra ≥10 m irtifa kaybına 3.3–17 s içinde giriliyor (medyan ~7 s). 26 uçuş bu duruma giriyor (23 motor arızasının tamamı, 2 elevatör, 1 aileron).
- **Öncül yok:** arızadan önceki 10 s, tüm yöntemlerde normal uçuştan ayırt edilemiyor (AUROC 0.40–0.53). ALFA'da arızalar ani enjekte edildiği için bu beklenen bir sonuç.

### Veri keşfi seçenekleri ve dedektörler

{fs_tbl_tr}

Naif kümede (`all`) XGBoost çalıştırılmadı. Motor tespiti ≤2 yanlış alarmlı uçuş bütçesinde verilmiştir. MTAD-GAT 124 sütunla 8 GB GPU'da bellek yetersizliğine (CUDA OOM) düştü; özellik-dikkat katmanı sütun sayısının karesiyle büyür.

Ayrıntılı kıyas (öznitelik kümesi × dedektör × füzyon):

{fs3_tbl_tr}

## Deney protokolü

- **Bölme:** uçuş bazında 5 katlı gruplu çapraz doğrulama, arıza tipleri katlara dengeli dağıtıldı [29]. Aynı uçuş asla hem eğitim hem testte yer almaz.
- **Eğitim:** normal uçuşlar ve arızalı uçuşların arıza öncesi kısmı (`t_arıza − 1 s`'ye kadar). Eğitim uçuşlarının %20'si doğrulama (erken durdurma, medyan/IQR normalizasyonu, eşik) için ayrıldı.
- **Ortak skor:** her yöntem orijinal z-skorlu sinyal uzayında işaretli artık üretir. Sinyal başına kare hata, doğrulama medyanı ve IQR ile normalize edilip ortalanır, ardından 1 s nedensel hareketli ortalamadan geçer.
- **Metrikler:** nokta bazlı AUROC/AUPRC (**point-adjust yok**). Olay bazlı metrikler 47 uçuşta en fazla 2 yanlış alarmlı uçuş bütçesinde hesaplandı: ilk 5 s'de tespit oranı, medyan gecikme, hata durumundan önce uyarı.
- **Kök neden:** arızadan sonraki ilk 5 s'deki sinyal başına atıf vektöründen birini-dışarıda-bırak (LOO) kosinüs en yakın merkez ile arıza tipi sınıflaması ve top-5 fiziksel kanal isabeti.

## Denetimsiz dedektörlerin karşılaştırması

Fiziksel öznitelik kümesi (`phys`), AUROC'a göre sıralı. Olay sütunları ≤2 yanlış alarmlı uçuş bütçesinde; arıza sütunlarında `yakalanan/toplam (medyan gecikme)` gösterilir.

{main_tbl_tr}

Nonlineer PCA (**NLPCA-AE** ve seyrek sürümü **S-NLPCA**) en iyi sonucu verdi, onu **TranAD ({f2(phys['TranAD']['AUROC'])})** izliyor. Bütün denetimsiz yöntemler dar bir aralıkta ve hiçbiri motor arızasını ~10 s'den önce yakalayamıyor. Bu bulgu, doğru değerlendirildiğinde basit yöntemlerin yeni derin modellerle başa baş olduğunu gösteren güncel benchmark çalışmalarıyla uyumludur (Sarfraz ve ark., ICML 2024, *"Quo Vadis, Unsupervised Time Series Anomaly Detection?"*; Liu & Paparrizos, NeurIPS 2024, *TSB-AD*).

- **S-NLPCA:** "S-NLPCA" adıyla bir anomali makalesi bulunamadı; bu yüzden Kramer NLPCA'sına [46] L1 seyreklik eklenerek bu çalışmada uygulandı. Seyreklik sonucu belirgin değiştirmedi.
- **PCA-AAE:** makalenin (Ali & Almisbahi, Electronics 2025) kodu yayımlanmadığı için tarife göre uygulandı; PCA-SPE'nin altında kaldı.
- **VQRAE:** resmî koduyla çalıştı (CuPy çekirdeği yerine reponun saf PyTorch yolu), ancak bu veride zayıf kaldı.

### PCA, derin modellerin girdisi olarak

{dumb_tbl_tr}

Düzeltilmiş veride PCA girdisi yalnızca USAD ve VQRAE'yi biraz iyileştirdi; TranAD, LSTM-AE ve MTAD-GAT'ı kötüleştirdi. Sparse PCA girdisi de PCA ile aynı seviyede kaldı. 40 sinyallik bu ölçekte boyut indirgeme derin modellere girdi olarak kazanç sağlamıyor; 200+ parametrede ise bellek ve hız için gerekli olabilir.

## Kök neden

Her arıza tipinde en sık ilk-5'e giren sinyallerden ilk 3'ü (parantez içinde kaç uçuşta girdiği):

{rca_tbl_tr}

Motor arızasında üç yöntem de aynı fiziksel zinciri buluyor: motor duruyor, otopilot gaz komutunu (`vfr_hud/throttle`, gaz servo kanalı `rc-out/channels2`) artırıyor ama uçak hızlanmıyor ve irtifa/hız hatası büyüyor. Kontrol yüzeyi arızalarında atıf ilgili servo kanallarına ve takip hatalarına gidiyor. Kök neden ayrıştırmada Sparse PCA (**{pct(phys['SparsePCA']['isolation_acc'], 'tr')}**) S-NLPCA'dan (**{pct(sn['isolation_acc'], 'tr')}**) iyi; açıklanabilirlik ön plandaysa Katman 1'e Sparse PCA eklenebilir.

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
  .venv\\Scripts\\Activate.ps1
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

{ref_md_tr}

Karşılaştırılan yöntemler: TranAD (Tuli ve ark., VLDB 2022), USAD (Audibert ve ark., KDD 2020), MTAD-GAT (Zhao ve ark., ICDM 2020), GDN (Deng & Hooi, AAAI 2021), VQRAE (Kieu ve ark., ICDE 2022), LSTM-NDT (Hundman ve ark., KDD 2018 [34]), Kernel PCA (Hoffmann, Pattern Recognition 2007), PCA-AAE (Ali & Almisbahi, Electronics 2025).
"""


# ==================================================================================================
# ENGLISH README_ENG.md
# ==================================================================================================
MHEAD_EN = ["Method", "Type", "AUROC", "AUPRC", "≤5 s Det.", "Median Delay", "Pre-Hazard Warning",
            "Engine", "Aileron", "Rudder", "Elevator", "RCA: Fault Isolation Acc.", "Code"]

main_tbl_en = table(MHEAD_EN, [mrow(m, phys[m], "en", m in ("S-NLPCA", "NLPCA-AE")) for m in methods])
sup_tbl_en = table(MHEAD_EN, [mrow(m, phys[m], "en", m == "ENS_SUP-XGB|S-NLPCA") for m in sup_list])

pg_en = [
    ["1. Baseline: all 124 columns + PCA-SPE", S["all"]["PCA-SPE"]],
    ["2. Data curation: context, leakage, frozen sensors removed (PCA-SPE)", phys["PCA-SPE"]],
    ["3. Best unsupervised model: S-NLPCA", phys["S-NLPCA"]],
    ["4. Best deep time-series model: TranAD (official code)", phys["TranAD"]],
    ["5. Supervised XGBoost layer", phys["SUP-XGB"]],
    ["**6. Final: XGBoost OR S-NLPCA**", phys["ENS_SUP-XGB|S-NLPCA"]],
]
prog_tbl_en = table(
    ["Stage", "AUROC", "Engine Fault Detection", "Pre-Hazard Warning", "Detection Within 5 s"],
    [[n, f2(r["AUROC"]), ks(r, "engine"), r["B_haz_warned"], pct(r["B_det5"], "en")] for n, r in pg_en],
)

v12_en = table(
    ["Method", "AUROC · v1", "AUROC · v2", "Engine · v1", "Engine · v2"],
    [[m, f2(V1[m]["AUROC"]), f2(phys[m]["AUROC"]), ks(V1[m], "engine"), ks(phys[m], "engine")] for m in v12_list],
)

hold_rows_en = []
for k in ["engine", "aileron", "rudder", "elevator"]:
    h, e = phys.get(f"SUP-XGB_holdout-{k}"), phys.get(f"ENS_SUP-XGB_holdout-{k}|S-NLPCA")
    if h and e:
        hold_rows_en.append([KIND_EN[k], ks(phys["SUP-XGB"], k), ks(h, k), ks(phys["S-NLPCA"], k), ks(e, k)])
hold_rows_en.append(["**Total**", "–", f"{tot['sup'][0]}/{tot['sup'][1]}", f"{tot['un'][0]}/{tot['un'][1]}",
                     f"**{tot['ens'][0]}/{tot['ens'][1]}**"])
hold_tbl_en = table(
    ["Tested Fault Type", "XGBoost (seen in training)", "XGBoost (unseen / holdout)", "S-NLPCA alone",
     "Fusion (XGBoost unseen)"],
    hold_rows_en,
)

fs_rows_en = []
for fs, label in [("all", "All 124 columns (naive)"), ("phys", "**Physical set (selected)**"),
                  ("phys_pruned", "Physical + correlation pruning"), ("phys_plus", "Physical + physics-derived")]:
    p, s_ = S[fs].get("PCA-SPE"), S[fs].get("SUP-XGB")
    fs_rows_en.append([label, f2(p["AUROC"]), ks(p, "engine"), f2(s_["AUROC"]) if s_ else "–",
                       pct(s_["B_det5"], "en") if s_ else "–"])
fs_tbl_en = table(
    ["Feature Set", "PCA-SPE AUROC", "PCA-SPE Engine Detection", "XGBoost AUROC", "XGBoost ≤5 s Det."],
    fs_rows_en,
)

fs3_en = []
for fs in ["phys", "phys_pruned", "phys_plus"]:
    for m in ["PCA-SPE", "SparsePCA", "TranAD+PCA", "SUP-XGB", "ENS_SUP-XGB|SparsePCA", "ENS_PCA-SPE+TranAD+PCA"]:
        r = S[fs].get(m)
        if r:
            fs3_en.append([fs, m, f2(r["AUROC"]), pct(r["B_det5"], "en"), r["B_haz_warned"],
                           ks(r, "engine"), ks(r, "aileron"), ks(r, "rudder")])
fs3_tbl_en = table(["Feature Set", "Method", "AUROC", "≤5 s Det.", "Pre-Hazard Warning", "Engine", "Aileron", "Rudder"], fs3_en)

dumb_tbl_en = table(
    ["Model", "Raw 40 Signals", "PCA Input (15–16 comps)", "Sparse PCA Input", "Diff (PCA − Raw)"],
    [[m, f2(phys[m]["AUROC"], 3), f2(phys[m + "+PCA"]["AUROC"], 3),
      f2(phys[m + "+SPCA"]["AUROC"], 3) if m + "+SPCA" in phys else "–",
      f"{phys[m + '+PCA']['AUROC'] - phys[m]['AUROC']:+.3f}"] for m in TEMPORAL if m + "+PCA" in phys],
)

rca_tbl_en = table(
    ["Fault Type", "S-NLPCA", "Sparse PCA", "XGBoost (TreeSHAP)"],
    [[KIND_EN[k]] + ["<br>".join(f"`{c}` ({n})" for c, n in D["rca"][m][k][:3]) for m in ["S-NLPCA", "SparsePCA", "SUP-XGB"]]
     for k in ["engine", "aileron", "elevator", "rudder"]],
)

dec_rows_en = [
    ["Drop constant and exact-duplicate columns",
     "Eliminating non-informative variables in feature selection [1]; correlation-based redundancy analysis [2].",
     "Literature"],
    ["Do not prune correlated sensors before PCA",
     f"PCA-based monitoring and sensor validation rely on analytical redundancy among correlated sensors: a faulty sensor is detected by reconstructing it from the others [3][4]. Guyon & Elisseeff also note that correlated variables are not necessarily redundant [1]. Experiment: pruning dropped PCA-SPE AUROC from {pca_auc} to 0.70.",
     "Literature + Data"],
    ["Score using Q (SPE) statistic",
     "Residual-based control limits [5]; process monitoring via SPE / T² [4].",
     "Literature"],
    ["Number of components: 95% cumulative variance",
     "Cumulative variance criterion [6]. Valle et al. consider this criterion subjective and propose Variance of Reconstruction Error (VRE) [7]; noted as a limitation.",
     "Literature"],
    ["Remove context signals (position, altitude level, pressure, temperature, magnetometer)",
     f"In flight-data anomaly detection, flights are aligned and compared by phase or context [8][9][10][11]. Intraclass Correlation Coefficient (ICC) [12][13] was used to detect flight-level context: ICC ≈ 1 for position, pressure, temperature, and target coordinates. Using ICC for this purpose was not found in the literature. Experiment: raised PCA-SPE AUROC from {all_auc} to {pca_auc}.",
     "Literature + Data"],
    ["Remove heading-dependent signals (world-frame velocities, heading, quaternion)",
     "Expressing flight dynamics in the body frame is standard in flight mechanics [14][15]. Heading wraps at ±180°, causing spurious jumps. Because these signals vary continuously within a flight, their ICC is low; selection was motivated by frame invariance rather than ICC.",
     "Design Decision"],
    ["Drop frozen sensors (airspeed stuck at 0 in 34/47 flights)",
     "PCA-based sensor validation treats frozen/stuck and disconnected sensors as a distinct fault class [3]. Rule: any signal frozen in >50% of training flights is dropped along with signals derived from it. The 50% threshold is a design decision.",
     "Literature + Data"],
    ["Remove pilot control inputs (`rc-in`) and mode channels",
     "Target leakage from features encoding post-event information [16]. Because the safety pilot intervenes after fault injection, these channels implicitly leak the fault label.",
     "Literature"],
    ["Tracking-error features (commanded − measured) and IO-ARX residuals",
     "Analytical redundancy and residual generation [17][18][19]; input-output RLS residual-based detection on ALFA [20].",
     "Literature"],
    ["Energy rate and coordinated-turn error (`phys_plus`)",
     "Total Energy Control System (TECS) [21]; energy-metric aviation anomaly detection [22]; coordinated turn relation r = g·tanφ/V [14][15]. Experiment: negligible change for PCA-SPE (AUROC 0.746 → 0.753), slight drop for XGBoost (0.940 → 0.934). Excluded from final model.",
     "Literature + Data"],
    ["Trim mode transitions (first 5 s, last 3 s)",
     "Multimode process monitoring models modes and transitions separately [23][24]; flight phase identification [25]; switching VAR models [26]. No published source specifies a fixed trim duration; chosen because normal-flight score peaks occur in the first 2–3 s and at the very end.",
     "Design Decision"],
    ['"Hazard state" = ≥10 m altitude loss',
     "Loss-of-control (LOC) literature defines unsafe envelopes quantitatively [27][28] based on attitude and aerodynamics rather than altitude. No published UAV altitude-loss threshold was found.",
     "Design Decision"],
    ["Flight-grouped cross-validation",
     "Blocked/grouped cross-validation for data with temporal/hierarchical dependence [29][30].",
     "Literature"],
    ["No point-adjustment; event-level evaluation",
     'Point-adjustment inflates scores [31]; benchmark critique [32]; VUS [33]; event-based evaluation [34]. The "delay at fixed false-alarm budget" framing is close to Average Run Length in change-point detection, while this specific definition is ours.',
     "Literature"],
    ["Precursor test (10 s before fault onset)",
     "Searching for precursors prior to adverse aviation events [35]; VAR-based aviation anomaly detection [36].",
     "Literature"],
    ["Supervised + novelty detector hybrid with OR fusion",
     "Novelty detection [37]; combining labeled anomalies with unsupervised detection [38]; open-set recognition [39]; explainable semi-supervised deep learning in aviation [40]. No source specifically prescribing OR fusion in UAV/aviation was found; chosen for simplicity.",
     "Design Decision"],
    ["XGBoost, TreeSHAP, Sparse PCA",
     "[41][42][43]; sparse subspace learning for UAV flight-data anomaly localization [44].",
     "Literature"],
]
dec_tbl_en = table(["Decision", "Rationale & Evidence", "Category"], dec_rows_en)
ref_md_en = "\n".join(f"{i}. {r}" for i, r in enumerate(refs_en, 1))

README_EN = f"""# UAV Flight Telemetry Anomaly Detection, Root Cause Analysis, and Early Warning

[Türkçe](README.md) | **English**

[![Dataset](https://img.shields.io/badge/Dataset-ALFA%20%28CC0%29-2f7a4a.svg)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963)
[![Python](https://img.shields.io/badge/Python-3.10%2B-1d5c86.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](requirements.txt)
[![Report](https://img.shields.io/badge/Interactive%20Report-report.html-a96300.svg)](report.html)

A systematic benchmark on the **ALFA** fixed-wing UAV dataset (CMU AirLab, 47 autonomous flights) comparing PCA-family subspace methods (**PCA, Sparse PCA, Kernel PCA, NLPCA, S-NLPCA, PCA-AAE**), physics-structured input-output models (**IO-ARX, IO-GRU**), deep multivariate time-series anomaly detectors (**LSTM-AE, GRU-Forecast, USAD, TranAD, MTAD-GAT, GDN, VQRAE**), and a supervised **XGBoost + TreeSHAP** early-warning layer—evaluated under the exact same data curation, 5-fold flight-grouped split, and metrics. Five deep baselines (`TranAD`, `GDN`, `MTAD-GAT`, `VQRAE`, `USAD`) are run using the authors' official GitHub implementations at pinned commits. Every data preparation and experimental decision is backed by literature references below.

> This README contains all results from the interactive [`report.html`](report.html) report (Turkish UI with interactive SVG charts). Precomputed results (`results/`, `report.html`) are included in the repository; both `README.md` and `README_ENG.md` are generated programmatically via `python build_readme.py`.

## Key Findings

- **Final hybrid model: XGBoost OR S-NLPCA (`ENS_SUP-XGB|S-NLPCA`).** AUROC **{f2(fin['AUROC'])}**. Engine failures detected **{ks(fin, 'engine')}**. Pre-hazard warning rate (before ≥10 m altitude loss) **{fin['B_haz_warned']}** (median **{f2(fin['B_lead_med'], 1)} s** lead time).
- **Resilience to unseen fault types.** When an entire fault class is held out from training, XGBoost alone detects **{tot['sup'][0]}/{tot['sup'][1]}** faults, whereas OR-fusion with unsupervised S-NLPCA raises detection to **{tot['ens'][0]}/{tot['ens'][1]}**.
- **Data curation delivers the largest gain.** Removing context signals, target-leaking pilot inputs (`rc-in`), and frozen sensors raises PCA-SPE AUROC from **{all_auc}** to **{pca_auc}** and engine detection from **0/23** to **{ks(phys['PCA-SPE'], 'engine').split(' ')[0]}**. The strongest unsupervised model is **S-NLPCA ({f2(sn['AUROC'])})**.
- **Root cause analysis (RCA).** Sparse PCA achieves the highest fault-type isolation accuracy (**{pct(phys['SparsePCA']['isolation_acc'], 'en')}**), while S-NLPCA and XGBoost TreeSHAP reach **{pct(sn['isolation_acc'], 'en')}**.

## Table of Contents

1. [Progression](#progression)
2. [What Changed in Version 2](#what-changed-in-version-2)
3. [Final Model Architecture](#final-model-architecture)
4. [Design Decisions & Literature Grounding](#design-decisions--literature-grounding)
5. [Dataset](#dataset)
6. [Exploratory Data Analysis](#exploratory-data-analysis)
7. [Experimental Protocol](#experimental-protocol)
8. [Unsupervised Detector Benchmark](#unsupervised-detector-benchmark)
9. [Root Cause Analysis](#root-cause-analysis)
10. [Applying to Your Own Data](#applying-to-your-own-data)
11. [Installation & Usage](#installation--usage)
12. [Repository Structure](#repository-structure)
13. [Limitations](#limitations)
14. [References & License](#references--license)

## Progression

Contribution of each step under the same data, same 5-fold flight-grouped split, and same false-alarm budget (at most 2 false-alarm flights out of 47):

{prog_tbl_en}

- **Unsupervised side:** improved from {all_auc} to {f2(sn['AUROC'])}. Most of the gain comes from data curation; changing the detector architecture contributes far less.
- **Supervised layer:** boosted engine-failure detection from 0/23 to {ks(sup, 'engine')}, bringing median detection delay below 1 s.
- **OR Fusion:** trades a modest speed drop on known faults (detection within 5 s: {pct(sup['B_det5'], 'en')} → {pct(fin['B_det5'], 'en')}) for major gains on unseen fault types ({tot['sup'][0]}/{tot['sup'][1]} → {tot['ens'][0]}/{tot['ens'][1]}) and pre-hazard warnings ({fin['B_haz_warned']}).
- **Best choices by scenario:** use XGBoost when labeled fault data exist, S-NLPCA or NLPCA-AE when fully unsupervised, and Sparse PCA when root-cause interpretability is critical ({pct(phys['SparsePCA']['isolation_acc'], 'en')} fault-type isolation accuracy).

## What Changed in Version 2

While validating context signals with ICC (Intraclass Correlation Coefficient), a critical data-quality issue surfaced: **the airspeed sensor outputs a constant 0 in 34 out of 47 flights** and only functions during the July 2018 sessions. A frozen-sensor audit uncovered two additional stuck channels: vertical-velocity target frozen in 44/47 flights and one servo channel frozen in 45/47 flights. Version 1 retained these signals, and its physics-derived features were also distorted by the zero airspeed readings.

Fixes applied in Version 2:

- Any channel frozen (`std < 1e-6`) in more than 50% of training flights is dropped automatically (`FROZEN_FRAC = 0.5`).
- Signals derived from the broken airspeed sensor (airspeed error, vertical-velocity target) and the flight-specific commanded airspeed (ICC ≈ 1) were removed.
- Physics-derived features (`phys_plus`) now use GPS groundspeed (`vfr_hud/groundspeed`).
- All experiments were re-run from scratch. Version 1 results are archived in `results_v1/` for comparison.

{v12_en}

What changed:

- **PCA-SPE and Sparse PCA dropped.** Part of their v1 score came from session-level differences between July 2018 (working airspeed) and later sessions (zero airspeed).
- **S-NLPCA is now the top unsupervised detector.** The unsupervised branch of the final hybrid model switched from Sparse PCA to S-NLPCA.
- **Feeding PCA into deep temporal models** gave mixed results in v1; in v2 it mostly hurts performance, slightly improving only USAD and VQRAE.
- **Physics-derived features (`phys_plus`)** no longer improved the supervised layer and were excluded from the final model.

What remained unchanged: pruning correlated channels still hurts PCA; no pre-fault precursor signal exists; the supervised layer remains weak on unseen fault classes.

## Final Model Architecture

```mermaid
flowchart LR
    T["Telemetry<br/>36 topics · 392 cols · 10 Hz"] --> K0["Layer 0 · Curation<br/>drop const/dup/frozen sensors<br/>drop context signals<br/>drop rc-in (leakage)<br/>+ tracking errors<br/>trim mode transitions · z-score<br/>→ 40 physical signals"]
    K0 -- "trained on normal flights only" --> K1["Layer 1 · S-NLPCA<br/>autoencoder 40→15→40<br/>tanh · L1 sparsity<br/>unknown anomalies"]
    K0 -- "trained on labeled faults" --> K2["Layer 2 · XGBoost<br/>raw + rolling stats<br/>+ PCA-SPE, IO-ARX residuals<br/>~300 features · 400 trees<br/>known fault types"]
    K1 -- "s₁ / thr₁" --> F{{"max(s₁, s₂)<br/>OR"}}
    K2 -- "s₂ / thr₂" --> F
    F -- "> 1" --> A["ALARM"]
    K1 -.-> R1["root cause: per-signal<br/>reconstruction error"]
    K2 -.-> R2["root cause: TreeSHAP"]
    A -. "if only Layer 1 triggers:<br/>novel anomaly → label → retrain" .-> K2
```

Both models run in parallel without seeing each other. Each score is normalized by its own threshold set to allow at most 2 false-alarm flights across the 47 flights. Whichever branch crosses `1.0` first triggers the alarm—and knowing *which* branch fired carries operational meaning (known fault vs. novel anomaly).

### Components

- **Layer 0 · Curation:** fitted strictly on training flights within each fold. Removes constant, exact-duplicate, and >50%-frozen sensors; drops flight-context channels and pilot inputs (`rc-in`); adds roll and pitch tracking errors (`commanded − measured`); trims the first 5 s of every sequence and last 3 s of normal sequences. Yields 40 z-scored physical signals (clipped to `[-10, 10]`).
- **Layer 1 · S-NLPCA:** Kramer (1991) nonlinear PCA implemented as a bottleneck autoencoder with a single hidden layer (`128`, `tanh`). Bottleneck width matches PCA's 95% explained-variance dimension (15–16 across folds), with L1 penalties on latent activations (`1e-3`) and first-layer weights (`1e-4`). Trained strictly on normal data. Per-signal squared residuals are normalized by validation median/IQR, averaged across signals, and smoothed with a 1 s causal moving average.
- **Layer 2 · XGBoost:** 400 trees, `max_depth=5`, `learning_rate=0.05`, class-balanced via `scale_pos_weight`. Inputs: raw signals, 1 s rolling mean, 2 s rolling std, 1 s delta, squared PCA-SPE residuals, and IO-ARX (`command → response`) residuals (~300 features). Outputs fault probability every 0.1 s (0.5 s causal moving average). TreeSHAP values are aggregated back to the 40 base physical signals.
- **Decision Rule (OR Fusion):** `score = max(s₁/thr₁, s₂/thr₂)`. Thresholds are selected from the acceptable false-alarm budget (≤2 false-alarm flights out of 47 here).

### Performance

{sup_tbl_en}

On known faults, fusion is slightly slower than standalone XGBoost because the false-alarm budget is split across two detectors; however, it improves pre-hazard warnings ({fin['B_haz_warned']}). The decisive advantage appears on **unseen fault classes**:

{hold_tbl_en}

In each row, that entire fault class was excluded from training and evaluated only against normal flights and the held-out fault class. The S-NLPCA column reflects the full 47-flight benchmark. Aileron faults remain challenging because the autopilot compensates for the roll disturbance within a few seconds in several flights.

**Case study flight** (`{D['flight'].replace('carbonZ_', '')}`, engine failure): fault onset at 0 s, hazard state (≥10 m altitude loss) at {tr['t_haz']} s. S-NLPCA triggered at {tr['S-NLPCA']['det']} s (after hazard), XGBoost at {tr['SUP-XGB']['det']} s, and OR fusion at {tr['ENS_SUP-XGB|S-NLPCA']['det']} s—**{tr['t_haz'] - tr['ENS_SUP-XGB|S-NLPCA']['det']:.1f} s before the hazard state**.

## Design Decisions & Literature Grounding

Category column: **Literature** is directly grounded in published work. **Literature + Data** is grounded in literature and verified experimentally here. **Design Decision** has no direct literature prescription; related work and rationale are provided. Bracketed numbers refer to [References](#references--license).

{dec_tbl_en}

## Dataset

**ALFA** [45] (CMU AirLab, Carbon-Z fixed-wing UAV, CC0 license): 47 autonomous flights with real in-flight fault injections and ground-truth onset timestamps from ROS `failure_status-*` topics. Data originate from 36 ROS topics aligned to a uniform 10 Hz grid; many columns are mutually derived state/sensor channels.

- **Normal / unlabeled (11 flights):** 10 `no_failure` flights + 1 `no_ground_truth` flight without a `failure_status` topic (treated as normal by `alfa_loader.py`).
- **Labeled faulty (36 flights):** 23 engine, 7 aileron (including 1 dual-aileron flight), 4 rudder (including 1 combined `rudder_zero__left_aileron` flight), and 2 elevator failures.

## Exploratory Data Analysis

Feature reduction funnel:

| Raw Numeric Columns | Non-Constant | Deduplicated | Merging \\|r\\| > 0.99 Groups | Physical Set (`phys`) | PCA Components (95% Var.) |
|---|---|---|---|---|---|
| 392 | 131 (261 constant) | 124 | 77 | 40 (context, leakage, frozen removed) | 15–16 |

Across all 124 deduplicated columns, 95% variance is captured by 35 PCA components and 99% by 53 components.

### Findings

- **Context signals:** roughly half of the 124 signals vary across flights independently of faults (GPS position, altitude level, pressure, temperature, magnetometer, heading). ICC identifies flight-level context (position, pressure, temperature, target coordinates; ICC ≈ 1) but cannot capture heading-dependent signals (AUROC separating manual context selection: {D['icc_auc']}).
- **Frozen sensors:** airspeed reads 0 in 34/47 flights; vertical-velocity target is frozen in 44/47; one servo channel is frozen in 45/47. Keeping them causes session shifts to masquerade as faults.
- **Mode transitions:** peak anomaly scores in normal flights consistently occur within the first 2–3 s or at the final instant (autonomous mode entry/exit).
- **Hazard timing:** ≥10 m altitude loss occurs 3.3–17 s after engine failure (median ~7 s); 26 flights reach this hazard state (all 23 engine failures, 2 elevator, 1 aileron).
- **No precursors:** the 10 s window preceding fault onset is indistinguishable from normal flight across all models (AUROC 0.40–0.53), as expected for abrupt fault injections in ALFA.

### Feature Curation Ablation

{fs_tbl_en}

XGBoost was not run on the naive 124-column set (`all`). Engine detection is evaluated at ≤2 false-alarm flights. MTAD-GAT ran out of memory (CUDA OOM) on an 8 GB GPU with 124 columns because its feature-attention layer scales quadratically with channel count.

Detailed breakdown (feature set × detector × fusion):

{fs3_tbl_en}

## Experimental Protocol

- **Split:** 5-fold flight-grouped cross-validation with fault types balanced across folds [29]. No flight ever appears in both training and test splits.
- **Training:** normal flights plus pre-fault segments of faulty flights (up to `t_fail − 1 s`). 20% of training flights are held out as validation (early stopping, median/IQR scaling, threshold estimation).
- **Unified scoring:** every detector outputs signed residuals in the original z-scored feature space. Per-channel squared errors are normalized by validation median and IQR, averaged across channels, and passed through a 1 s causal moving average.
- **Metrics:** point-wise AUROC and AUPRC (**no point-adjustment**). Event-level metrics are evaluated at a fixed budget of ≤2 false-alarm flights across all 47 flights: detection rate within 5 s, median delay, and pre-hazard warning rate.
- **Root cause analysis:** leave-one-out (LOO) nearest-centroid cosine classification of fault types from the mean per-channel attribution vector over the first 5 s post-fault, plus top-5 physical channel hit rate.

## Unsupervised Detector Benchmark

Physical feature set (`phys`), sorted by AUROC. Event columns are reported at ≤2 false-alarm flights; per-fault columns show `detected/total (median delay)`.

{main_tbl_en}

Nonlinear PCA (**NLPCA-AE** and its sparse variant **S-NLPCA**) ranked first, followed by **TranAD ({f2(phys['TranAD']['AUROC'])})**. All unsupervised detectors cluster within a narrow band and none detects engine failures earlier than ~10 s. This aligns with recent benchmark critiques showing that well-evaluated simple methods rival complex deep models (Sarfraz et al., ICML 2024, *"Quo Vadis, Unsupervised Time Series Anomaly Detection?"*; Liu & Paparrizos, NeurIPS 2024, *TSB-AD*).

- **S-NLPCA:** no published anomaly-detection paper named "S-NLPCA" was found; implemented here as Kramer's NLPCA [46] with L1 sparsity penalties. Sparsity did not materially alter accuracy compared to NLPCA-AE.
- **PCA-AAE:** official code for Ali & Almisbahi (Electronics 2025) is unavailable; our implementation following the paper scored below PCA-SPE.
- **VQRAE:** run via the official repo using its pure-PyTorch path (replacing the CuPy QRNN kernel), yielding weak performance on this dataset.

### PCA as Input to Deep Temporal Models

{dumb_tbl_en}

On the cleaned v2 data, PCA preprocessing slightly improves only USAD and VQRAE while degrading TranAD, LSTM-AE, and MTAD-GAT. Sparse PCA input performs similarly to standard PCA. At this 40-channel scale, dimensionality reduction before deep models provides no accuracy benefit—though it may still be required for memory/speed at 200+ channels.

## Root Cause Analysis

Top-3 signals most frequently appearing in the top-5 attributions per fault type (flight count in parentheses):

{rca_tbl_en}

For engine failures, all three methods uncover the same physical chain: the engine cuts out, the autopilot commands maximum throttle (`vfr_hud/throttle`, throttle servo `rc-out/channels2`), yet the aircraft fails to accelerate and vertical/altitude error grows. For control-surface faults, attributions point to the corresponding servo channels and tracking errors. Sparse PCA achieves the highest fault-type isolation accuracy (**{pct(phys['SparsePCA']['isolation_acc'], 'en')}**) over S-NLPCA (**{pct(sn['isolation_acc'], 'en')}**); if explainability is paramount, Sparse PCA can be paired alongside Layer 1.

## Applying to Your Own Data

1. Run the reduction funnel (`eda.py`) and audit for frozen sensors by inspecting per-flight standard deviations for every channel.
2. Categorize signals into *dynamic / command / context / derived*. ICC (`icc_context.py`) automatically flags flight-level context; heading-dependent signals require domain knowledge.
3. Run the precursor test. If pre-fault windows carry signal, true advance prediction is feasible; otherwise frame the objective as pre-hazard warning.
4. Swap `alfa_loader.py` for your own telemetry loader and run `bench.py`, `supervised.py`, and `evaluate.py` unchanged. Always run the unseen-fault holdout test (`--holdout_kind`).
5. If flight-phase labels are available, model normal behavior per phase [23][25] instead of trimming mode transitions.

## Installation & Usage

This repository is cross-platform (**Linux, macOS, and Windows**), runs on **GPU (CUDA) or CPU**, and contains no machine-specific paths.

### 1. Environment Setup

```bash
git clone https://github.com/Berkaybbayramoglu/uav-anomaly-pca-benchmark.git
cd uav-anomaly-pca-benchmark
python -m venv .venv
```

Activate the virtual environment and install dependencies:

- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  pip install -r requirements.txt
  ```
- **Windows (PowerShell):**
  ```powershell
  .venv\\Scripts\\Activate.ps1
  pip install -r requirements.txt
  ```

> **Note:** `torch-geometric` is only needed for **GDN**. You can omit it if you do not run GDN. For CUDA-enabled PyTorch builds, follow the install command at [pytorch.org](https://pytorch.org/get-started/locally/).

### 2. Inspecting Precomputed Results Immediately

All experiment outputs (`results/`) and the interactive HTML report (`report.html`) are already committed. Without downloading the dataset, you can immediately run:

```bash
python evaluate.py --features phys   # regenerates results/phys/summary.csv
python build_report.py               # regenerates report.html
python build_readme.py               # regenerates README.md and README_ENG.md
```

### 3. Reproducing All Experiments from Scratch

```bash
# 1) Download ALFA dataset (~272 MB zip -> ~850 MB CSV) and build 10 Hz cache
bash scripts/download_data.sh        # data/processed/
python alfa_loader.py                # data/alfa_10hz.pkl

# 2) Clone official deep-model repos at pinned commits and apply compatibility patches
bash scripts/setup_repos.sh          # repos/ (TranAD, GDN, MTAD-GAT, Bi-VQRAE, USAD)

# 3) Exploratory data analysis & ICC context audit
python eda.py
python icc_context.py

# 4) Unsupervised benchmark (all methods or a subset)
python bench.py --features phys
python bench.py --features phys --methods PCA-SPE S-NLPCA

# 5) Supervised XGBoost + TreeSHAP and unseen-fault holdout evaluation
python supervised.py --features phys
python supervised.py --features phys --holdout_kind engine

# 6) Evaluation metrics & fusions (works on Linux, macOS, and Windows)
python evaluate.py --features phys
```

To run the entire v2/v3 benchmark suite sequentially (Linux / macOS / Git Bash):

```bash
bash run_v3.sh
```

> **Hardware note:** The full `run_v3.sh` suite takes ~2 hours on an 8 GB VRAM GPU. You can override the Python interpreter via `PYTHON=/path/to/python bash run_v3.sh`. Without a CUDA GPU, PyTorch automatically falls back to CPU (deep temporal models will take significantly longer).

## Repository Structure

| File / Directory | Description |
|---|---|
| `alfa_loader.py` | Aligns 36 ROS topics onto a 10 Hz uniform grid and extracts fault onset labels |
| `bench.py` | Feature sets (`all`, `phys`, `phys_pruned`, `phys_plus`), preprocessing, all unsupervised models, shared protocol |
| `supervised.py` | XGBoost early-warning layer, TreeSHAP root cause analysis, `--holdout_kind`, `--sub spca` |
| `evaluate.py` | AUROC/AUPRC, fixed false-alarm budget event metrics, root-cause evaluation, and fusions |
| `eda.py`, `icc_context.py` | Feature reduction funnel, PCA variance analysis, and ICC context validation |
| `build_report.py`, `report_template.html`, `report.html` | Interactive HTML report generator and output |
| `build_readme.py` | Generates both `README.md` (Turkish) and `README_ENG.md` (English) |
| `scripts/download_data.sh` | Downloads the ALFA processed CSV dataset from CMU Figshare |
| `scripts/setup_repos.sh` | Clones the 5 official deep-model repos at pinned commits and applies compatibility patches |
| `patches/` | One-line compatibility patches for `GDN` (PyG ≥2) and `TranAD` (PyTorch ≥2) |
| `run_all.sh`, `run_v2.sh`, `run_v3.sh` | Batch experiment runner scripts |
| `requirements.txt` | Python package dependencies |
| `results/` | Current (v2) per-flight score files (`*.pkl`), summary tables (`summary.csv`), and report data |
| `results_v1/` | Archived (v1) results **before** the frozen airspeed sensor fix |

## Limitations

- **Small sample size:** 36 labeled faulty flights (only 2–7 examples for some fault classes). Single random seed (`SEED=0`) with 5-fold CV; AUROC differences within ±0.03 should not be over-interpreted.
- **Hyperparameters:** official repository defaults were used without per-method tuning.
- **Compatibility patches:** one-line patches were applied for GDN (PyG ≥2) and TranAD (PyTorch ≥2) (`patches/`). VQRAE uses its pure-PyTorch path instead of the CuPy kernel. PCA-AAE and S-NLPCA (no official code available) were implemented in this work.
- **Budget-based event metrics:** represent an operating point selected using test labels (analogous to picking a point on a ROC curve) for fair fixed-FA comparison, not deployment thresholds. Validation-threshold metrics are available in `results/phys/summary.csv`.
- **Missing airspeed sensor:** removed because it is frozen in 34/47 flights, eliminating the most direct physical indicator of engine loss. On aircraft with a functioning airspeed sensor, engine failures can be detected even earlier.

## References & License

- **ALFA Dataset:** CMU AirLab, released under [CC0 (Public Domain)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963) [45].
- **Third-party models:** `TranAD`, `GDN`, `mtad-gat-pytorch`, `Bi-VQRAE`, and `usad` remain subject to their respective upstream licenses and are fetched on demand via `scripts/setup_repos.sh` (not vendored here).

Citations 1–45 were verified via Crossref DOI records or publisher pages; full texts were not audited. Citation 46 was not verified via DOI.

{ref_md_en}

Compared methods: TranAD (Tuli et al., VLDB 2022), USAD (Audibert et al., KDD 2020), MTAD-GAT (Zhao et al., ICDM 2020), GDN (Deng & Hooi, AAAI 2021), VQRAE (Kieu et al., ICDE 2022), LSTM-NDT (Hundman et al., KDD 2018 [34]), Kernel PCA (Hoffmann, Pattern Recognition 2007), PCA-AAE (Ali & Almisbahi, Electronics 2025).
"""

with open(os.path.join(HERE, "README.md"), "w", encoding="utf-8") as f:
    f.write(README_TR)
with open(os.path.join(HERE, "README_ENG.md"), "w", encoding="utf-8") as f:
    f.write(README_EN)

print(
    f"README.md ({len(README_TR)} chars) & README_ENG.md ({len(README_EN)} chars); "
    f"{len(dec_rows_tr)} decisions; {len(refs_tr)} refs; {len(methods)} methods"
)
