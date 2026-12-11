"""results/report_data.json -> report.html (yayınlanacak rapor sayfası)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "results", "report_data.json"), encoding="utf-8") as f:
    D = json.load(f)
S = {fs: {r["method"]: r for r in D[f"summary_{fs}"]} for fs in ["phys", "phys_plus", "phys_pruned", "all"]}
phys = S["phys"]

UNSUP = ["PCA-SPE", "SparsePCA", "KernelPCA", "NLPCA-AE", "S-NLPCA", "PCA-AAE", "IO-ARX", "IO-GRU",
         "GRU-Forecast", "LSTM-AE", "USAD", "TranAD", "MTAD-GAT", "GDN", "VQRAE"]
TEMPORAL = ["GRU-Forecast", "LSTM-AE", "USAD", "TranAD", "MTAD-GAT", "GDN", "VQRAE"]
KIND = {"engine": "Motor", "aileron": "Aileron", "elevator": "Elevatör", "rudder": "Rudder"}
TYPE = {"PCA-SPE": "Doğrusal alt uzay", "SparsePCA": "Seyrek alt uzay", "KernelPCA": "Çekirdek alt uzay",
        "NLPCA-AE": "Nonlineer PCA (Kramer AE)", "S-NLPCA": "Seyrek nonlineer PCA", "PCA-AAE": "PCA + adversarial AE",
        "IO-ARX": "Girdi-çıktı, doğrusal", "IO-GRU": "Girdi-çıktı, GRU", "GRU-Forecast": "Tahmin (LSTM-NDT tarzı)",
        "LSTM-AE": "Yeniden yapılandırma", "USAD": "Adversarial AE", "TranAD": "Transformer",
        "MTAD-GAT": "Graf dikkat + GRU", "GDN": "Öğrenilen sensör grafiği", "VQRAE": "Robust varyasyonel QRNN",
        "SUP-XGB": "Denetimli XGBoost", "SUP-XGB-PLUS": "Denetimli XGBoost, phys_plus",
        "ENS_SUP-XGB|S-NLPCA": "Füzyon (VEYA)", "ENS_SUP-XGB|SparsePCA": "Füzyon (VEYA)"}
CODE = {"USAD": "manigalati/usad", "TranAD": "imperial-qore/TranAD", "MTAD-GAT": "ML4ITS/mtad-gat-pytorch",
        "GDN": "d-ailin/GDN", "VQRAE": "tungk/Bi-VQRAE", "PCA-SPE": "scikit-learn", "SparsePCA": "scikit-learn",
        "KernelPCA": "scikit-learn"}


def fmt(x, nd=2, suf=""):
    if x is None or (isinstance(x, float) and x != x):
        return "–"
    return f"{x:.{nd}f}{suf}"


def pct(x):
    return "–" if x is None or x != x else f"%{round(100 * x)}"


def ks(r, k):
    v = r.get(f"K_{k}")
    return v.replace(" (nans)", "") if isinstance(v, str) else "–"


def row(name, r, best=False):
    base = name.replace("+PCA", "").replace("+SPCA", "")
    extra = " · PCA girdisi" if name.endswith("+PCA") else (" · Sparse PCA girdisi" if name.endswith("+SPCA") else "")
    return (f'<tr class="{"best" if best else ""}"><th scope="row">{name}</th><td class="muted">{TYPE.get(base, "")}{extra}</td>'
            f'<td>{fmt(r["AUROC"])}</td><td>{fmt(r["AUPRC"])}</td><td>{pct(r["B_det5"])}</td>'
            f'<td>{fmt(r["B_delay_med"], 1, " s")}</td><td>{r["B_haz_warned"]}</td>'
            f'<td>{ks(r, "engine")}</td><td>{ks(r, "aileron")}</td><td>{ks(r, "rudder")}</td>'
            f'<td>{pct(r["isolation_acc"])}</td><td class="muted code">{CODE.get(base, "bu çalışma")}</td></tr>')


methods = [m for m in UNSUP if m in phys] + [m + "+PCA" for m in TEMPORAL if m + "+PCA" in phys]
methods.sort(key=lambda m: -phys[m]["AUROC"])
main_rows = "\n".join(row(m, phys[m], best=m in ("S-NLPCA", "NLPCA-AE")) for m in methods)
sup_rows = "\n".join(row(m, phys[m], best=m == "ENS_SUP-XGB|S-NLPCA")
                     for m in ["SUP-XGB", "ENS_SUP-XGB|S-NLPCA", "ENS_SUP-XGB|SparsePCA"] if m in phys)

bars = [{"m": m, "v": phys[m]["AUROC"], "d5": phys[m]["B_det5"]} for m in methods]
dumb = [{"m": m, "raw": phys[m]["AUROC"], "pca": phys[m + "+PCA"]["AUROC"]} for m in TEMPORAL if m + "+PCA" in phys]

# veri keşfi seçenekleri x dedektör
fs_names = [("all", "Tüm 124 sütun (naif)"), ("phys", "Fiziksel küme (seçilen)"), ("phys_pruned", "Fiziksel + korelasyon budama"),
            ("phys_plus", "Fiziksel + fizik türetilmiş")]
feat_rows = ""
for fs, label in fs_names:
    p, s_ = S[fs].get("PCA-SPE"), S[fs].get("SUP-XGB")
    feat_rows += (f"<tr class='{'best' if fs == 'phys' else ''}'><th scope='row'>{label}</th>"
                  f"<td>{fmt(p['AUROC']) if p else '–'}</td><td>{ks(p, 'engine') if p else '–'}</td>"
                  f"<td>{fmt(s_['AUROC']) if s_ else '–'}</td><td>{pct(s_['B_det5']) if s_ else '–'}</td></tr>")

hold_rows, tot = "", {"sup": [0, 0], "ens": [0, 0], "un": [0, 0]}
for k in ["engine", "aileron", "rudder", "elevator"]:
    h = phys.get(f"SUP-XGB_holdout-{k}")
    e = phys.get(f"ENS_SUP-XGB_holdout-{k}|S-NLPCA")
    if not (h and e):
        continue
    for key, r in [("sup", h), ("ens", e), ("un", phys["S-NLPCA"])]:
        a, b = ks(r, k).split(" ")[0].split("/")
        tot[key][0] += int(a); tot[key][1] += int(b)
    hold_rows += (f"<tr><th scope='row'>{KIND[k]}</th><td>{ks(phys['SUP-XGB'], k)}</td><td class='warn'>{ks(h, k)}</td>"
                  f"<td>{ks(phys['S-NLPCA'], k)}</td><td class='good'>{ks(e, k)}</td></tr>")
hold_rows += (f"<tr class='tot'><th scope='row'>Toplam</th><td>–</td><td>{tot['sup'][0]}/{tot['sup'][1]}</td>"
              f"<td>{tot['un'][0]}/{tot['un'][1]}</td><td>{tot['ens'][0]}/{tot['ens'][1]}</td></tr>")

rca_rows = ""
for k in ["engine", "aileron", "elevator", "rudder"]:
    cell = lambda m: "<br>".join(f'<span class="code">{c}</span> <span class="muted">({n})</span>' for c, n in D["rca"][m][k][:3])
    rca_rows += f"<tr><th scope='row'>{KIND[k]}</th><td>{cell('S-NLPCA')}</td><td>{cell('SparsePCA')}</td><td>{cell('SUP-XGB')}</td></tr>"

fin, sup, sn = phys["ENS_SUP-XGB|S-NLPCA"], phys["SUP-XGB"], phys["S-NLPCA"]
vals = {
    "SN_AUC": fmt(sn["AUROC"]), "PCA_AUC": fmt(phys["PCA-SPE"]["AUROC"]), "ALL_AUC": fmt(S["all"]["PCA-SPE"]["AUROC"]),
    "SUP_AUC": fmt(sup["AUROC"]), "SUP_HAZ": sup["B_haz_warned"], "SUP_LEAD": fmt(sup["B_lead_med"], 1),
    "SUP_ENG": ks(sup, "engine"), "FIN_AUC": fmt(fin["AUROC"]), "FIN_HAZ": fin["B_haz_warned"],
    "FIN_LEAD": fmt(fin["B_lead_med"], 1), "FIN_ENG": ks(fin, "engine"), "FIN_DET5": pct(fin["B_det5"]),
    "SUP_DET5": pct(sup["B_det5"]), "HOLD_SUP": f"{tot['sup'][0]}/{tot['sup'][1]}", "HOLD_ENS": f"{tot['ens'][0]}/{tot['ens'][1]}",
    "TRANAD_AUC": fmt(phys["TranAD"]["AUROC"]),
}
payload = json.dumps({"bars": bars, "dumb": dumb, "trace": D["trace"]})
with open(os.path.join(HERE, "report_template.html"), encoding="utf-8") as f:
    tpl = f.read()
for k, v in {"MAIN_ROWS": main_rows, "SUP_ROWS": sup_rows, "RCA_ROWS": rca_rows, "FEAT_ROWS": feat_rows,
             "HOLD_ROWS": hold_rows, "DATA": payload, **vals}.items():
    tpl = tpl.replace("{{" + k + "}}", v)
assert "{{" not in tpl, tpl[tpl.index("{{"):tpl.index("{{") + 40]
with open(os.path.join(HERE, "report.html"), "w", encoding="utf-8") as f:
    f.write(tpl)
print("report.html", len(tpl), vals)
