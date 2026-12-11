"""results/*/summary.csv + results/report_data.json + results_v1/phys/summary.csv + report_template.html
-> docs/assets/{architecture,benchmark_auroc,flight_trace}.svg + README.md (EN default) + README.tr.md (TR).
"""
import html
import json
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "docs", "assets")
os.makedirs(ASSETS, exist_ok=True)

with open(os.path.join(HERE, "results", "report_data.json"), encoding="utf-8") as f:
    D = json.load(f)


def _load_summary(fs):
    """Read full-precision floats from results/<fs>/summary.csv (avoids double-rounding)."""
    csv_path = os.path.join(HERE, "results", fs, "summary.csv")
    if os.path.exists(csv_path):
        rows = pd.read_csv(csv_path).to_dict("records")
    else:
        rows = D[f"summary_{fs}"]
    return {r["method"]: r for r in rows}


S = {fs: _load_summary(fs) for fs in ["phys", "phys_plus", "phys_pruned", "all"]}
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


def pct(x, lang="en"):
    if x is None or x != x:
        return "–"
    v = round(100 * x)
    return f"%{v}" if lang == "tr" else f"{v}%"


def ks(r, k):
    v = r.get(f"K_{k}")
    return v.replace(" (nans)", "") if isinstance(v, str) else "–"


def _esc(cell):
    return str(cell).replace("|", "\\|")


def table(head, rows, align=None):
    sep = align or ["---"] * len(head)
    out = ["| " + " | ".join(_esc(h) for h in head) + " |", "| " + " | ".join(sep) + " |"]
    out += ["| " + " | ".join(_esc(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def mrow(name, r, lang="en", bold=False):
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
             .replace("2. baskı.", "2nd ed.")
             .replace("3. baskı.", "3rd ed.")
             .replace("2. baskı", "2nd ed.")
             .replace("3. baskı", "3rd ed."))


# --- shared metrics -------------------------------------------------------------------------------
methods = [m for m in UNSUP if m in phys] + [m + suf for m in TEMPORAL for suf in ("+PCA", "+SPCA") if m + suf in phys]
methods.sort(key=lambda m: -phys[m]["AUROC"])

sup_list = [m for m in ["SUP-XGB", "SUP-XGB-SPCA", "ENS_SUP-XGB|S-NLPCA", "ENS_SUP-XGB|SparsePCA", "ENS_SUP-XGB|PCA-SPE"]
            if m in phys]
v12_list = [m for m in ["PCA-SPE", "SparsePCA", "S-NLPCA", "NLPCA-AE", "TranAD", "TranAD+PCA", "MTAD-GAT", "SUP-XGB"]
            if m in V1 and m in phys]

dec_html = re.search(r'<table class="dec">.*?<tbody>(.*?)</tbody>', TPL, re.S).group(1)
dec_rows_tr = [[html2md(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr_row, re.S)]
               for tr_row in re.findall(r"<tr>(.*?)</tr>", dec_html, re.S)]
refs_tr = [html2md(li) for li in re.findall(r"<li>(.*?)</li>", re.search(r'<ol class="refs">(.*?)</ol>', TPL, re.S).group(1), re.S)]
refs_en = [ref_to_en(r) for r in refs_tr]

fin, sup, sn = phys["ENS_SUP-XGB|S-NLPCA"], phys["SUP-XGB"], phys["S-NLPCA"]
pca_auc = f2(phys["PCA-SPE"]["AUROC"])
all_auc = f2(S["all"]["PCA-SPE"]["AUROC"])
tr = D["trace"]
lead_s = tr["t_haz"] - tr["ENS_SUP-XGB|S-NLPCA"]["det"]
spca_rca_en = pct(phys["SparsePCA"]["isolation_acc"], "en")
spca_rca_tr = pct(phys["SparsePCA"]["isolation_acc"], "tr")
eng_hold = phys["SUP-XGB_holdout-engine"]

tot = {"sup": [0, 0], "un": [0, 0], "ens": [0, 0]}
for k in ["engine", "aileron", "rudder", "elevator"]:
    h, e = phys.get(f"SUP-XGB_holdout-{k}"), phys.get(f"ENS_SUP-XGB_holdout-{k}|S-NLPCA")
    if h and e:
        for key, r in [("sup", h), ("un", phys["S-NLPCA"]), ("ens", e)]:
            a, b = ks(r, k).split(" ")[0].split("/")
            tot[key][0] += int(a)
            tot[key][1] += int(b)


# ==================================================================================================
# SVG ASSET GENERATION (GitHub Dark-Card Aesthetic, verified zero-overlap geometry)
# ==================================================================================================
def build_architecture_svg():
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 500" width="1200" height="500" role="img" aria-labelledby="title desc">
  <title id="title">UAV Anomaly PCA Benchmark — Hybrid Fault Detection Architecture</title>
  <desc id="desc">3-layer UAV fault detection pipeline: Telemetry (392 channels, 10 Hz) passes through Layer 0 Physics-Aware Curation to 40 physical signals, then runs Layer 1 S-NLPCA (unsupervised novelty) and Layer 2 XGBoost + TreeSHAP (supervised early warning) in parallel, combined via OR Fusion.</desc>
  <defs>
    <pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse">
      <circle cx="1.5" cy="1.5" r="1" fill="#1e2736" />
    </pattern>
    <linearGradient id="frame-grad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.7" />
      <stop offset="50%" stop-color="#a371f7" stop-opacity="0.65" />
      <stop offset="100%" stop-color="#3fb950" stop-opacity="0.7" />
    </linearGradient>
    <marker id="ar-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#58a6ff" />
    </marker>
    <marker id="ar-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#39c5cf" />
    </marker>
    <marker id="ar-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#a371f7" />
    </marker>
    <marker id="ar-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#d29922" />
    </marker>
    <style>
      .sans {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
      .mono {{ font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace; }}
      .h1 {{ font-size: 20px; font-weight: 700; fill: #f0f6fc; }}
      .sub {{ font-size: 12px; fill: #8b949e; }}
      .kicker {{ font-size: 10.5px; font-weight: 700; letter-spacing: 0.85px; }}
      .ctitle {{ font-size: 13.5px; font-weight: 700; fill: #f0f6fc; }}
      .cbody {{ font-size: 11px; fill: #9ca7b4; }}
      .pill {{ font-size: 11px; font-weight: 700; }}
      .elabel {{ font-size: 10.5px; font-weight: 600; fill: #8b949e; }}
    </style>
  </defs>

  <rect width="1200" height="500" rx="14" fill="#0d1117" />
  <rect width="1200" height="500" rx="14" fill="url(#grid)" />
  <rect x="1.5" y="1.5" width="1197" height="497" rx="13" fill="none" stroke="url(#frame-grad)" stroke-width="1.5" />

  <!-- Header (wide clearance from KPI pills at x=648) -->
  <text x="26" y="37" class="sans h1">UAV Fault Detection, Root Cause &amp; Early Warning</text>
  <text x="26" y="56" class="sans sub">Hybrid Unsupervised + Supervised Pipeline · ALFA Dataset (47 Flights · 5-Fold CV)</text>

  <!-- KPI Pills -->
  <g transform="translate(648, 20)">
    <rect x="0" y="0" width="120" height="32" rx="16" fill="#132a3e" stroke="#38bdf8" stroke-opacity="0.55" />
    <text x="60" y="20" text-anchor="middle" class="mono pill" fill="#79c0ff">AUROC {f2(fin['AUROC'])}</text>

    <rect x="130" y="0" width="132" height="32" rx="16" fill="#132f28" stroke="#3fb950" stroke-opacity="0.55" />
    <text x="196" y="20" text-anchor="middle" class="mono pill" fill="#56d364">{ks(fin, 'engine').split(' ')[0]} ENGINE</text>

    <rect x="272" y="0" width="136" height="32" rx="16" fill="#2d2212" stroke="#d29922" stroke-opacity="0.55" />
    <text x="340" y="20" text-anchor="middle" class="mono pill" fill="#e3b341">{fin['B_haz_warned']} PRE-HAZARD</text>

    <rect x="418" y="0" width="108" height="32" rx="16" fill="#271c3a" stroke="#a371f7" stroke-opacity="0.55" />
    <text x="472" y="20" text-anchor="middle" class="mono pill" fill="#d2a8ff">{tot['ens'][0]}/{tot['ens'][1]} UNSEEN</text>
  </g>
  <line x1="26" y1="70" x2="1174" y2="70" stroke="#21262d" stroke-width="1" />

  <!-- Telemetry Card -->
  <g transform="translate(24, 158)">
    <rect width="164" height="150" rx="10" fill="#161b22" stroke="#30363d" stroke-width="1.4" />
    <text x="14" y="25" class="mono kicker" fill="#8b949e">INPUT STREAM</text>
    <text x="14" y="48" class="sans ctitle">UAV Telemetry</text>
    <text x="14" y="72" class="mono cbody">36 ROS topics</text>
    <text x="14" y="90" class="mono cbody">392 raw channels</text>
    <text x="14" y="108" class="mono cbody">10 Hz aligned grid</text>
    <rect x="12" y="119" width="140" height="21" rx="5" fill="#21262d" />
    <text x="82" y="133" text-anchor="middle" class="mono" font-size="10" fill="#c9d1d9">36 faulty · 11 normal</text>
  </g>

  <line x1="188" y1="233" x2="216" y2="233" stroke="#58a6ff" stroke-width="2" marker-end="url(#ar-blue)" />

  <!-- Layer 0 Card (w=286, ample right padding for every line) -->
  <g transform="translate(220, 114)">
    <rect width="286" height="238" rx="10" fill="#121e2b" stroke="#58a6ff" stroke-width="1.6" />
    <text x="16" y="26" class="mono kicker" fill="#58a6ff">LAYER 0 · DATA CURATION</text>
    <text x="16" y="48" class="sans ctitle">Physics-Aware Preprocessing</text>
    <text x="16" y="76" class="sans cbody">✕  261 constant &amp; 7 duplicate cols</text>
    <text x="16" y="98" class="sans cbody">✕  Frozen sensors (&gt;50% flt, airspeed)</text>
    <text x="16" y="120" class="sans cbody">✕  Flight context (ICC ≈ 1: GPS, baro)</text>
    <text x="16" y="142" class="sans cbody">✕  Pilot override rc-in (leakage)</text>
    <text x="16" y="164" class="sans cbody">+  Roll &amp; pitch tracking errors</text>
    <text x="16" y="186" class="sans cbody">✂  Trim transitions (5s/3s) · Z-score</text>
    <rect x="16" y="200" width="254" height="26" rx="6" fill="#1b324b" stroke="#58a6ff" stroke-opacity="0.6" />
    <text x="143" y="217" text-anchor="middle" class="mono pill" fill="#79c0ff">→ 40 Clean Physical Signals</text>
  </g>

  <!-- Fork Arrows -->
  <path d="M 506 196 C 526 196, 520 152, 536 152" fill="none" stroke="#39c5cf" stroke-width="2" marker-end="url(#ar-cyan)" />
  <path d="M 506 270 C 526 270, 520 314, 536 314" fill="none" stroke="#a371f7" stroke-width="2" marker-end="url(#ar-purple)" />

  <!-- Layer 1 Card (S-NLPCA, w=304) -->
  <g transform="translate(540, 90)">
    <rect width="304" height="124" rx="10" fill="#112228" stroke="#39c5cf" stroke-width="1.6" />
    <text x="16" y="24" class="mono kicker" fill="#39c5cf">LAYER 1 · UNSUPERVISED NOVELTY</text>
    <text x="16" y="45" class="sans ctitle">S-NLPCA (Sparse Nonlinear PCA)</text>
    <text x="16" y="67" class="mono cbody">AE 40→128→15-16→128→40 (tanh, L1)</text>
    <text x="16" y="86" class="sans cbody">Trained strictly on normal flights</text>
    <text x="16" y="106" class="sans cbody">RCA: per-signal error · AUROC {f2(sn['AUROC'])}</text>
  </g>

  <!-- Layer 2 Card (XGBoost, w=304) -->
  <g transform="translate(540, 242)">
    <rect width="304" height="142" rx="10" fill="#1c162b" stroke="#a371f7" stroke-width="1.6" />
    <text x="16" y="24" class="mono kicker" fill="#d2a8ff">LAYER 2 · SUPERVISED EARLY WARNING</text>
    <text x="16" y="45" class="sans ctitle">XGBoost + TreeSHAP</text>
    <text x="16" y="67" class="mono cbody">296 feats: raw, roll, PCA-SPE, ARX</text>
    <text x="16" y="86" class="sans cbody">400 trees · depth 5 · class-balanced</text>
    <text x="16" y="106" class="sans cbody">Engine: {ks(sup, 'engine')} · AUROC {f2(sup['AUROC'])}</text>
    <text x="16" y="126" class="sans cbody">RCA: TreeSHAP on 40 base signals</text>
  </g>

  <!-- Merge Arrows to OR Fusion -->
  <path d="M 844 152 C 868 152, 868 214, 886 222" fill="none" stroke="#39c5cf" stroke-width="2" marker-end="url(#ar-cyan)" />
  <text x="868" y="142" text-anchor="middle" class="mono elabel">s₁/τ₁</text>
  <path d="M 844 313 C 868 313, 868 256, 886 248" fill="none" stroke="#a371f7" stroke-width="2" marker-end="url(#ar-purple)" />
  <text x="868" y="331" text-anchor="middle" class="mono elabel">s₂/τ₂</text>

  <!-- Decision Gate (w=134, exact formula max(s1/t1, s2/t2)) -->
  <g transform="translate(890, 178)">
    <rect width="134" height="112" rx="14" fill="#231c10" stroke="#d29922" stroke-width="2" />
    <text x="67" y="26" text-anchor="middle" class="mono kicker" fill="#e3b341">OR FUSION</text>
    <text x="67" y="54" text-anchor="middle" class="mono" font-size="12.5" font-weight="700" fill="#f0f6fc">max(s₁/τ₁, s₂/τ₂)</text>
    <text x="67" y="76" text-anchor="middle" class="sans cbody">fixed FA budget</text>
    <text x="67" y="94" text-anchor="middle" class="mono" font-size="10.5" fill="#e3b341">≤2 FA / 47 flt</text>
  </g>

  <line x1="1024" y1="234" x2="1050" y2="234" stroke="#d29922" stroke-width="2.2" marker-end="url(#ar-amber)" />

  <!-- Alarm Box (dataset-wide median pre-hazard lead time) -->
  <g transform="translate(1054, 186)">
    <rect width="122" height="96" rx="10" fill="#2d1418" stroke="#f85149" stroke-width="2" />
    <text x="61" y="31" text-anchor="middle" class="sans" font-size="16" font-weight="800" fill="#ff7b72">ALARM</text>
    <text x="61" y="52" text-anchor="middle" class="mono" font-size="11.5" fill="#f0f6fc">score &gt; 1.0</text>
    <rect x="8" y="64" width="106" height="22" rx="5" fill="#132f28" />
    <text x="61" y="79" text-anchor="middle" class="mono" font-size="10" font-weight="700" fill="#56d364">med {f2(fin['B_lead_med'], 1)}s lead</text>
  </g>

  <!-- Active Retraining Feedback Loop (enters bottom center of Layer 2 cleanly) -->
  <path d="M 1115 282 L 1115 432 Q 1115 442 1105 442 L 702 442 Q 692 442 692 432 L 692 390"
        fill="none" stroke="#d29922" stroke-width="1.6" stroke-dasharray="6 4" marker-end="url(#ar-amber)" />
  <rect x="742" y="427" width="336" height="28" rx="14" fill="#161b22" stroke="#d29922" stroke-opacity="0.55" />
  <text x="910" y="445" text-anchor="middle" class="mono" font-size="10.5" fill="#e3b341">Layer 1 only → Novel Fault → Label → Retrain L2</text>

  <!-- Footer -->
  <text x="26" y="484" class="mono" font-size="10.5" fill="#6e7681">Zero point-adjustment · Official SOTA repos: TranAD, GDN, MTAD-GAT, Bi-VQRAE, USAD · Cross-platform CPU/GPU (Linux/macOS/Windows)</text>
</svg>
"""
    with open(os.path.join(ASSETS, "architecture.svg"), "w", encoding="utf-8") as f:
        f.write(svg)


def build_benchmark_svg():
    items = [
        ("SUP-XGB (Supervised)", phys["SUP-XGB"], "sup"),
        ("XGBoost OR S-NLPCA (Final)", phys["ENS_SUP-XGB|S-NLPCA"], "hyb"),
        ("S-NLPCA (Best Unsup.)", phys["S-NLPCA"], "pca"),
        ("NLPCA-AE", phys["NLPCA-AE"], "pca"),
        ("TranAD (Official)", phys["TranAD"], "deep"),
        ("LSTM-AE", phys["LSTM-AE"], "deep"),
        ("MTAD-GAT (Official)", phys["MTAD-GAT"], "deep"),
        ("GRU-Forecast", phys["GRU-Forecast"], "deep"),
        ("PCA-SPE (40 phys)", phys["PCA-SPE"], "pca"),
        ("SparsePCA", phys["SparsePCA"], "pca"),
        ("PCA-AAE", phys["PCA-AAE"], "pca"),
        ("GDN (Official)", phys["GDN"], "deep"),
        ("PCA-SPE (124 raw, naive)", S["all"]["PCA-SPE"], "base"),
        ("USAD (Official)", phys["USAD"], "deep"),
        ("VQRAE (Official)", phys["VQRAE"], "deep"),
        ("KernelPCA", phys["KernelPCA"], "pca"),
    ]
    items.sort(key=lambda x: -x[1]["AUROC"])
    colors = {"sup": "#3fb950", "hyb": "#e3b341", "pca": "#58a6ff", "deep": "#a371f7", "base": "#8b949e"}

    W, H = 760, 514
    x0, bar_w, y0, row_h = 216, 420, 88, 23
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Point-wise AUROC comparison across representative PCA-family, deep time-series, and hybrid models">',
        '  <defs><style>',
        '    .sans { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }',
        '    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }',
        '  </style></defs>',
        f'  <rect width="{W}" height="{H}" rx="12" fill="#0d1117" stroke="#30363d" stroke-width="1.2" />',
        '  <text x="22" y="32" class="sans" font-size="16" font-weight="700" fill="#f0f6fc">Point-Wise AUROC Across Model Families (No Point-Adjustment)</text>',
        '  <text x="22" y="50" class="sans" font-size="11.5" fill="#8b949e">ALFA 47 flights · 5-fold flight-grouped CV · Right column shows ≤5 s detection rate at ≤2 FA flights</text>',
        '  <g transform="translate(22, 62)" class="sans" font-size="11" fill="#c9d1d9">',
        '    <rect x="0" y="0" width="10" height="10" rx="2" fill="#3fb950" /><text x="15" y="9">Supervised</text>',
        '    <rect x="88" y="0" width="10" height="10" rx="2" fill="#e3b341" /><text x="103" y="9">Final Hybrid</text>',
        '    <rect x="186" y="0" width="10" height="10" rx="2" fill="#58a6ff" /><text x="201" y="9">PCA Family</text>',
        '    <rect x="282" y="0" width="10" height="10" rx="2" fill="#a371f7" /><text x="297" y="9">Deep Time-Series</text>',
        '    <rect x="408" y="0" width="10" height="10" rx="2" fill="#8b949e" /><text x="423" y="9">Naive 124-Col Baseline</text>',
        '  </g>',
    ]
    lo, hi = 0.45, 1.00
    for tick in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        tx = x0 + (tick - lo) / (hi - lo) * bar_w
        dash = ' stroke-dasharray="3 3"' if tick == 0.5 else ''
        col = "#484f58" if tick == 0.5 else "#21262d"
        lines.append(f'  <line x1="{tx:.1f}" y1="{y0 - 6}" x2="{tx:.1f}" y2="{y0 + len(items) * row_h}" stroke="{col}" stroke-width="1"{dash} />')
        lines.append(f'  <text x="{tx:.1f}" y="{y0 + len(items) * row_h + 16}" text-anchor="middle" class="mono" font-size="10" fill="#8b949e">{tick:.1f}</text>')

    for idx, (label, r, cat) in enumerate(items):
        y = y0 + idx * row_h
        auc = r["AUROC"]
        bw = max(2.0, (auc - lo) / (hi - lo) * bar_w)
        col = colors[cat]
        bold = ' font-weight="700" fill="#f0f6fc"' if cat in ("sup", "hyb") or label.startswith("S-NLPCA") else ' fill="#c9d1d9"'
        lines.append(f'  <text x="{x0 - 10}" y="{y + 13}" text-anchor="end" class="sans" font-size="11.5"{bold}>{html.escape(label)}</text>')
        lines.append(f'  <rect x="{x0}" y="{y + 2}" width="{bw:.1f}" height="14" rx="3" fill="{col}" fill-opacity="0.88" />')
        d5 = pct(r["B_det5"], "en")
        lines.append(f'  <text x="{x0 + bw + 7:.1f}" y="{y + 13}" class="mono" font-size="11" font-weight="600" fill="#f0f6fc">{auc:.2f}</text>')
        lines.append(f'  <text x="{W - 18}" y="{y + 13}" text-anchor="end" class="mono" font-size="10.5" fill="#8b949e">≤5s: {d5}</text>')

    lines.append(f'  <text x="{W - 18}" y="{H - 12}" text-anchor="end" class="mono" font-size="10" fill="#6e7681">Chance level = 0.50 · 16 representative models from results/*/summary.csv</text>')
    lines.append('</svg>')
    with open(os.path.join(ASSETS, "benchmark_auroc.svg"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def build_trace_svg():
    W, H = 760, 490
    t_haz = tr["t_haz"]
    tmin, tmax = -15.0, 14.7

    def panel_svg(series, title, subtitle, y_top, h_box, line_col, det_t, det_label, shade_lead=False):
        xL, xR = 54, W - 26
        yT, yB = y_top + 36, y_top + h_box - 22
        ts, ss, thr = series["t"], series["s"], series["thr"]
        pts = [(t, s) for t, s in zip(ts, ss) if tmin <= t <= tmax]
        ymax = max(max(s for _, s in pts), thr * 1.15, 1.05)

        def sx(t):
            return xL + (t - tmin) / (tmax - tmin) * (xR - xL)

        def sy(v):
            return yB - (min(v, ymax) / ymax) * (yB - yT)

        out = [
            f'  <rect x="18" y="{y_top}" width="{W - 36}" height="{h_box}" rx="8" fill="#161b22" stroke="#21262d" />',
            f'  <text x="30" y="{y_top + 20}" class="sans" font-size="13" font-weight="700" fill="#f0f6fc">{title}</text>',
            f'  <text x="{W - 30}" y="{y_top + 20}" text-anchor="end" class="mono" font-size="10.5" fill="#8b949e">{subtitle}</text>',
        ]
        if shade_lead:
            lx1, lx2 = sx(det_t), sx(t_haz)
            out.append(f'  <rect x="{lx1:.1f}" y="{yT}" width="{lx2 - lx1:.1f}" height="{yB - yT}" fill="#3fb950" fill-opacity="0.14" />')
            out.append(f'  <text x="{(lx1 + lx2) / 2:.1f}" y="{yT + 15}" text-anchor="middle" class="mono" font-size="10.5" font-weight="700" fill="#56d364">{lead_s:.1f}s PRE-HAZARD LEAD</text>')

        for tk in [-15, -10, -5, 0, 5, 10]:
            tx = sx(tk)
            out.append(f'  <line x1="{tx:.1f}" y1="{yT}" x2="{tx:.1f}" y2="{yB}" stroke="#21262d" stroke-width="1" />')
            out.append(f'  <text x="{tx:.1f}" y="{yB + 14}" text-anchor="middle" class="mono" font-size="9.5" fill="#8b949e">{tk}s</text>')
        out.append(f'  <line x1="{xL}" y1="{yB}" x2="{xR}" y2="{yB}" stroke="#30363d" />')

        ty = sy(thr)
        out.append(f'  <line x1="{xL}" y1="{ty:.1f}" x2="{xR}" y2="{ty:.1f}" stroke="#d29922" stroke-width="1.2" stroke-dasharray="4 3" />')
        out.append(f'  <text x="{xL + 4}" y="{ty - 4:.1f}" class="mono" font-size="9.5" fill="#e3b341">budget thr ({thr:.2f})</text>')

        fx = sx(0.0)
        out.append(f'  <line x1="{fx:.1f}" y1="{yT}" x2="{fx:.1f}" y2="{yB}" stroke="#8b949e" stroke-width="1.2" stroke-dasharray="3 3" />')
        out.append(f'  <text x="{fx - 4:.1f}" y="{yT + 11}" text-anchor="end" class="mono" font-size="9.5" fill="#c9d1d9">fault 0s</text>')

        hx = sx(t_haz)
        out.append(f'  <line x1="{hx:.1f}" y1="{yT}" x2="{hx:.1f}" y2="{yB}" stroke="#f85149" stroke-width="1.5" stroke-dasharray="4 3" />')
        out.append(f'  <text x="{hx + 4:.1f}" y="{yT + 11}" class="mono" font-size="9.5" font-weight="700" fill="#ff7b72">hazard {t_haz}s</text>')

        poly = " ".join(f"{sx(t):.1f},{sy(v):.1f}" for t, v in pts)
        out.append(f'  <polyline fill="none" stroke="{line_col}" stroke-width="2.1" points="{poly}" />')

        dx = sx(det_t)
        out.append(f'  <circle cx="{dx:.1f}" cy="{ty:.1f}" r="4.5" fill="{line_col}" stroke="#0d1117" stroke-width="1.5" />')
        # Place label to the right of marker (open dark area below rising score curve)
        out.append(f'  <text x="{dx + 8:.1f}" y="{ty + 14:.1f}" text-anchor="start" class="mono" font-size="10" font-weight="700" fill="{line_col}">{det_label}</text>')
        return out

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Engine failure flight trace comparing S-NLPCA and XGBoost OR-fusion early warning">',
        '  <defs><style>',
        '    .sans { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }',
        '    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }',
        '  </style></defs>',
        f'  <rect width="{W}" height="{H}" rx="12" fill="#0d1117" stroke="#30363d" stroke-width="1.2" />',
        '  <text x="22" y="30" class="sans" font-size="16" font-weight="700" fill="#f0f6fc">Case Study: Engine Failure Pre-Hazard Early Warning</text>',
        f'  <text x="22" y="48" class="mono" font-size="11" fill="#8b949e">Flight {D["flight"].replace("carbonZ_", "")} · Fault onset = 0.0 s · Hazard (≥10 m alt loss) = {t_haz} s</text>',
    ]
    lines += panel_svg(
        tr["S-NLPCA"],
        "Layer 1 · S-NLPCA (Unsupervised)",
        f"Detects at +{tr['S-NLPCA']['det']} s ({tr['S-NLPCA']['det'] - t_haz:.1f} s after hazard)",
        62, 190, "#58a6ff", tr["S-NLPCA"]["det"], f"alarm +{tr['S-NLPCA']['det']}s", False
    )
    lines += panel_svg(
        tr["ENS_SUP-XGB|S-NLPCA"],
        "Final Hybrid · XGBoost OR S-NLPCA",
        f"Detects at +{tr['ENS_SUP-XGB|S-NLPCA']['det']} s ({lead_s:.1f} s before hazard)",
        266, 196, "#3fb950", tr["ENS_SUP-XGB|S-NLPCA"]["det"], f"alarm +{tr['ENS_SUP-XGB|S-NLPCA']['det']}s", True
    )
    lines.append(f'  <text x="{W - 22}" y="{H - 10}" text-anchor="end" class="mono" font-size="10" fill="#6e7681">Standalone XGBoost triggers at +{tr["SUP-XGB"]["det"]} s · Generated from results/report_data.json</text>')
    lines.append('</svg>')
    with open(os.path.join(ASSETS, "flight_trace.svg"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


build_architecture_svg()
build_benchmark_svg()
build_trace_svg()


# ==================================================================================================
# TABLES (EN & TR)
# ==================================================================================================
MHEAD_EN = ["Method", "Family / Type", "AUROC", "AUPRC", "≤5 s Det.", "Median Delay", "Pre-Hazard",
            "Engine", "Aileron", "Rudder", "Elevator", "RCA Acc.", "Implementation"]
MHEAD_TR = ["Yöntem", "Tür", "AUROC", "AUPRC", "≤5 s Tespit", "Medyan Gecikme", "Hata Öncesi",
            "Motor", "Aileron", "Rudder", "Elevatör", "Kök Neden", "Kod"]

main_tbl_en = table(MHEAD_EN, [mrow(m, phys[m], "en", m in ("S-NLPCA", "NLPCA-AE")) for m in methods])
main_tbl_tr = table(MHEAD_TR, [mrow(m, phys[m], "tr", m in ("S-NLPCA", "NLPCA-AE")) for m in methods])

sup_tbl_en = table(MHEAD_EN, [mrow(m, phys[m], "en", m == "ENS_SUP-XGB|S-NLPCA") for m in sup_list])
sup_tbl_tr = table(MHEAD_TR, [mrow(m, phys[m], "tr", m == "ENS_SUP-XGB|S-NLPCA") for m in sup_list])

prog_tbl_en = table(
    ["Stage", "AUROC", "Engine Detection", "Pre-Hazard Warning", "≤5 s Detection"],
    [
        ["1. Naive baseline: all 124 columns + `PCA-SPE`", all_auc, ks(S["all"]["PCA-SPE"], "engine"), S["all"]["PCA-SPE"]["B_haz_warned"], pct(S["all"]["PCA-SPE"]["B_det5"], "en")],
        ["2. Physics curation: context, leakage, frozen sensors removed (`PCA-SPE`)", pca_auc, ks(phys["PCA-SPE"], "engine"), phys["PCA-SPE"]["B_haz_warned"], pct(phys["PCA-SPE"]["B_det5"], "en")],
        ["3. Best unsupervised detector: `S-NLPCA`", f2(sn["AUROC"]), ks(sn, "engine"), sn["B_haz_warned"], pct(sn["B_det5"], "en")],
        ["4. Best deep time-series baseline: `TranAD` (official code)", f2(phys["TranAD"]["AUROC"]), ks(phys["TranAD"], "engine"), phys["TranAD"]["B_haz_warned"], pct(phys["TranAD"]["B_det5"], "en")],
        ["5. Supervised early-warning layer: `SUP-XGB`", f2(sup["AUROC"]), ks(sup, "engine"), sup["B_haz_warned"], pct(sup["B_det5"], "en")],
        ["**6. Final Hybrid: `XGBoost OR S-NLPCA`**", f"**{f2(fin['AUROC'])}**", f"**{ks(fin, 'engine')}**", f"**{fin['B_haz_warned']}**", f"**{pct(fin['B_det5'], 'en')}**"],
    ],
    ["---", ":---:", ":---:", ":---:", ":---:"],
)

prog_tbl_tr = table(
    ["Adım", "AUROC", "Motor Tespiti", "Hata Öncesi Uyarı", "≤5 s Tespit"],
    [
        ["1. Naif başlangıç: tüm 124 sütun + `PCA-SPE`", all_auc, ks(S["all"]["PCA-SPE"], "engine"), S["all"]["PCA-SPE"]["B_haz_warned"], pct(S["all"]["PCA-SPE"]["B_det5"], "tr")],
        ["2. Veri kürasyonu: bağlam, sızıntı, donmuş sensör temizlendi (`PCA-SPE`)", pca_auc, ks(phys["PCA-SPE"], "engine"), phys["PCA-SPE"]["B_haz_warned"], pct(phys["PCA-SPE"]["B_det5"], "tr")],
        ["3. En iyi denetimsiz dedektör: `S-NLPCA`", f2(sn["AUROC"]), ks(sn, "engine"), sn["B_haz_warned"], pct(sn["B_det5"], "tr")],
        ["4. En iyi derin zaman serisi modeli: `TranAD` (resmî kod)", f2(phys["TranAD"]["AUROC"]), ks(phys["TranAD"], "engine"), phys["TranAD"]["B_haz_warned"], pct(phys["TranAD"]["B_det5"], "tr")],
        ["5. Denetimli erken uyarı katmanı: `SUP-XGB`", f2(sup["AUROC"]), ks(sup, "engine"), sup["B_haz_warned"], pct(sup["B_det5"], "tr")],
        ["**6. Nihai Hibrit: `XGBoost VEYA S-NLPCA`**", f"**{f2(fin['AUROC'])}**", f"**{ks(fin, 'engine')}**", f"**{fin['B_haz_warned']}**", f"**{pct(fin['B_det5'], 'tr')}**"],
    ],
    ["---", ":---:", ":---:", ":---:", ":---:"],
)

v12_en = table(
    ["Method", "AUROC (v1)", "AUROC (v2)", "Engine (v1)", "Engine (v2)"],
    [[m, f2(V1[m]["AUROC"]), f2(phys[m]["AUROC"]), ks(V1[m], "engine"), ks(phys[m], "engine")] for m in v12_list],
    ["---", ":---:", ":---:", ":---:", ":---:"],
)
v12_tr = table(
    ["Yöntem", "AUROC (v1)", "AUROC (v2)", "Motor (v1)", "Motor (v2)"],
    [[m, f2(V1[m]["AUROC"]), f2(phys[m]["AUROC"]), ks(V1[m], "engine"), ks(phys[m], "engine")] for m in v12_list],
    ["---", ":---:", ":---:", ":---:", ":---:"],
)

hold_rows_en, hold_rows_tr = [], []
for k in ["engine", "aileron", "rudder", "elevator"]:
    h, e = phys.get(f"SUP-XGB_holdout-{k}"), phys.get(f"ENS_SUP-XGB_holdout-{k}|S-NLPCA")
    if h and e:
        hold_rows_en.append([KIND_EN[k], ks(phys["SUP-XGB"], k), ks(h, k), ks(phys["S-NLPCA"], k), ks(e, k)])
        hold_rows_tr.append([KIND_TR[k], ks(phys["SUP-XGB"], k), ks(h, k), ks(phys["S-NLPCA"], k), ks(e, k)])
hold_rows_en.append(["**Total (Unseen)**", "–", f"{tot['sup'][0]}/{tot['sup'][1]}", f"{tot['un'][0]}/{tot['un'][1]}", f"**{tot['ens'][0]}/{tot['ens'][1]}**"])
hold_rows_tr.append(["**Toplam (Görülmemiş)**", "–", f"{tot['sup'][0]}/{tot['sup'][1]}", f"{tot['un'][0]}/{tot['un'][1]}", f"**{tot['ens'][0]}/{tot['ens'][1]}**"])

hold_tbl_en = table(
    ["Held-Out Fault Type", "XGBoost (Seen)", "XGBoost (Unseen)", "S-NLPCA Alone", "Hybrid OR (XGB Unseen)"],
    hold_rows_en,
    ["---", ":---:", ":---:", ":---:", ":---:"],
)
hold_tbl_tr = table(
    ["Test Edilen Arıza", "XGBoost (Görmüş)", "XGBoost (Hiç Görmemiş)", "S-NLPCA Tek Başına", "Hibrit VEYA (XGB Görmemiş)"],
    hold_rows_tr,
    ["---", ":---:", ":---:", ":---:", ":---:"],
)

funnel_tbl_en = table(
    ["Raw Numeric", "Non-Constant", "Deduplicated", "Merging `|r| > 0.99`", "Physical Set (`phys`)", "PCA (95% Var.)"],
    [["**392**", "**131** (261 const)", "**124**", "**77**", "**40** (context, leakage, frozen removed)", "**15–16**"]],
    [":---:"] * 6,
)
funnel_tbl_tr = table(
    ["Ham Sayısal", "Sabit Olmayan", "Kopyasız", "`|r| > 0.99` Birleşince", "Fiziksel Küme (`phys`)", "PCA (%95 Varyans)"],
    [["**392**", "**131** (261 sabit)", "**124**", "**77**", "**40** (bağlam, sızıntı, donmuş ✕)", "**15–16**"]],
    [":---:"] * 6,
)

fs_tbl_en = table(
    ["Feature Set", "PCA-SPE AUROC", "PCA-SPE Engine", "XGBoost AUROC", "XGBoost ≤5 s"],
    [[label, f2(S[fs]["PCA-SPE"]["AUROC"]), ks(S[fs]["PCA-SPE"], "engine"),
      f2(S[fs]["SUP-XGB"]["AUROC"]) if "SUP-XGB" in S[fs] else "–",
      pct(S[fs]["SUP-XGB"]["B_det5"], "en") if "SUP-XGB" in S[fs] else "–"]
     for fs, label in [("all", "All 124 columns (naive)"), ("phys", "**Physical set (`phys`, selected)**"),
                       ("phys_pruned", "Physical + correlation pruning (`|r|>0.99`)"), ("phys_plus", "Physical + physics-derived (`phys_plus`)")]],
    ["---", ":---:", ":---:", ":---:", ":---:"],
)
fs_tbl_tr = table(
    ["Öznitelik Kümesi", "PCA-SPE AUROC", "PCA-SPE Motor", "XGBoost AUROC", "XGBoost ≤5 s"],
    [[label, f2(S[fs]["PCA-SPE"]["AUROC"]), ks(S[fs]["PCA-SPE"], "engine"),
      f2(S[fs]["SUP-XGB"]["AUROC"]) if "SUP-XGB" in S[fs] else "–",
      pct(S[fs]["SUP-XGB"]["B_det5"], "tr") if "SUP-XGB" in S[fs] else "–"]
     for fs, label in [("all", "Tüm 124 sütun (naif)"), ("phys", "**Fiziksel küme (`phys`, seçilen)**"),
                       ("phys_pruned", "Fiziksel + korelasyon budama (`|r|>0.99`)"), ("phys_plus", "Fiziksel + fizik türetilmiş (`phys_plus`)")]],
    ["---", ":---:", ":---:", ":---:", ":---:"],
)

fs3_en, fs3_tr = [], []
for fs in ["phys", "phys_pruned", "phys_plus"]:
    for m in ["PCA-SPE", "SparsePCA", "TranAD+PCA", "SUP-XGB", "ENS_SUP-XGB|SparsePCA", "ENS_PCA-SPE+TranAD+PCA"]:
        r = S[fs].get(m)
        if r:
            fs3_en.append([f"`{fs}`", m, f2(r["AUROC"]), pct(r["B_det5"], "en"), r["B_haz_warned"], ks(r, "engine"), ks(r, "aileron"), ks(r, "rudder")])
            fs3_tr.append([f"`{fs}`", m, f2(r["AUROC"]), pct(r["B_det5"], "tr"), r["B_haz_warned"], ks(r, "engine"), ks(r, "aileron"), ks(r, "rudder")])
fs3_tbl_en = table(["Feature Set", "Method", "AUROC", "≤5 s", "Pre-Hazard", "Engine", "Aileron", "Rudder"], fs3_en)
fs3_tbl_tr = table(["Küme", "Yöntem", "AUROC", "≤5 s", "Hata Öncesi", "Motor", "Aileron", "Rudder"], fs3_tr)

dumb_tbl_en = table(
    ["Deep Temporal Model", "Raw 40 Signals", "+PCA (15–16 comps)", "+Sparse PCA", "Δ (PCA − Raw)"],
    [[m, f2(phys[m]["AUROC"], 3), f2(phys[m + "+PCA"]["AUROC"], 3),
      f2(phys[m + "+SPCA"]["AUROC"], 3) if m + "+SPCA" in phys else "–",
      f"`{phys[m + '+PCA']['AUROC'] - phys[m]['AUROC']:+.3f}`"] for m in TEMPORAL if m + "+PCA" in phys],
    ["---", ":---:", ":---:", ":---:", ":---:"],
)
dumb_tbl_tr = table(
    ["Derin Zamansal Model", "Ham 40 Sinyal", "+PCA (15–16 bileşen)", "+Sparse PCA", "Fark (PCA − Ham)"],
    [[m, f2(phys[m]["AUROC"], 3), f2(phys[m + "+PCA"]["AUROC"], 3),
      f2(phys[m + "+SPCA"]["AUROC"], 3) if m + "+SPCA" in phys else "–",
      f"`{phys[m + '+PCA']['AUROC'] - phys[m]['AUROC']:+.3f}`"] for m in TEMPORAL if m + "+PCA" in phys],
    ["---", ":---:", ":---:", ":---:", ":---:"],
)

rca_tbl_en = table(
    ["Fault Type", "S-NLPCA (Reconstruction)", f"Sparse PCA ({spca_rca_en} Acc.)", "XGBoost (TreeSHAP)"],
    [[KIND_EN[k]] + ["<br>".join(f"`{c}` ({n})" for c, n in D["rca"][m][k][:3]) for m in ["S-NLPCA", "SparsePCA", "SUP-XGB"]]
     for k in ["engine", "aileron", "elevator", "rudder"]],
)
rca_tbl_tr = table(
    ["Arıza Tipi", "S-NLPCA (Yeniden Yapılandırma)", f"Sparse PCA ({spca_rca_tr} Doğruluk)", "XGBoost (TreeSHAP)"],
    [[KIND_TR[k]] + ["<br>".join(f"`{c}` ({n})" for c, n in D["rca"][m][k][:3]) for m in ["S-NLPCA", "SparsePCA", "SUP-XGB"]]
     for k in ["engine", "aileron", "elevator", "rudder"]],
)

dec_rows_en = [
    ["Drop constant & exact-duplicate columns",
     "Eliminating non-informative variables in feature selection [1]; correlation-based redundancy analysis [2].",
     "Literature"],
    ["Do not prune correlated sensors before PCA",
     f"PCA-based monitoring and sensor validation rely on analytical redundancy among correlated sensors [3][4]. Guyon & Elisseeff also note correlated variables are not necessarily redundant [1]. Experiment: pruning dropped PCA-SPE AUROC from {pca_auc} to 0.70.",
     "Literature + Data"],
    ["Score using Q (SPE) statistic",
     "Residual-based control limits [5]; process monitoring via SPE / T² [4].",
     "Literature"],
    ["Number of components: 95% cumulative variance",
     "Cumulative variance criterion [6]. Valle et al. propose Variance of Reconstruction Error (VRE) [7]; noted as a limitation.",
     "Literature"],
    ["Remove context signals (position, altitude, pressure, temp, mag)",
     f"Flight-data anomaly detection aligns flights by phase/context [8][9][10][11]. ICC [12][13] flags flight-level context (ICC ≈ 1). Experiment: raised PCA-SPE AUROC from {all_auc} to {pca_auc}.",
     "Literature + Data"],
    ["Remove heading-dependent signals (world-frame vel, heading, quat)",
     "Body-frame dynamics are standard in flight mechanics [14][15]. Heading wraps at ±180°, causing spurious jumps; selected via frame invariance.",
     "Design Decision"],
    ["Drop frozen sensors (airspeed stuck at 0 in 34/47 flights)",
     "PCA sensor validation treats frozen/stuck channels as a separate fault class [3]. Any channel frozen in >50% of training flights is dropped along with derived channels.",
     "Literature + Data"],
    ["Remove pilot control inputs (`rc-in`) and mode channels",
     "Target leakage from post-event features [16]: safety pilot intervenes after fault injection, implicitly encoding the fault label.",
     "Literature"],
    ["Tracking-error features (cmd − meas) & IO-ARX residuals",
     "Analytical redundancy & residual generation [17][18][19]; input-output RLS residual detection on ALFA [20].",
     "Literature"],
    ["Energy rate & coordinated-turn error (`phys_plus`)",
     "Total Energy Control System (TECS) [21]; energy-metric aviation anomaly detection [22]; coordinated turn r = g·tanφ/V [14][15]. Experiment: negligible PCA-SPE change (0.746→0.753), slight XGBoost drop (0.940→0.934). Excluded.",
     "Literature + Data"],
    ["Trim mode transitions (first 5 s, last 3 s)",
     "Multimode monitoring models modes & transitions separately [23][24][25][26]. Chosen because normal-flight score peaks appear in the first 2–3 s and final instant.",
     "Design Decision"],
    ['"Hazard state" = ≥10 m altitude loss',
     "Loss-of-control (LOC) literature defines unsafe envelopes [27][28] via attitude/aerodynamics; no standard UAV altitude-loss threshold was found.",
     "Design Decision"],
    ["Flight-grouped 5-fold cross-validation",
     "Blocked/grouped cross-validation for temporally & hierarchically dependent data [29][30].",
     "Literature"],
    ["No point-adjustment; event-level fixed-FA metrics",
     "Point-adjustment inflates scores [31]; benchmark critique [32]; VUS [33]; event-based evaluation [34]. Fixed-FA delay parallels Average Run Length.",
     "Literature"],
    ["Precursor test (10 s before fault onset)",
     "Searching for pre-event precursors in aviation safety [35]; VAR-based aviation anomaly detection [36].",
     "Literature"],
    ["Supervised + novelty detector hybrid with OR fusion",
     "Novelty detection [37]; combining labeled anomalies with unsupervised models [38]; open-set recognition [39]; semi-supervised aviation DL [40].",
     "Design Decision"],
    ["XGBoost, TreeSHAP, Sparse PCA",
     "[41][42][43]; sparse subspace learning for UAV flight-data anomaly localization [44].",
     "Literature"],
]
dec_tbl_en = table(["Decision", "Rationale & Evidence", "Category"], dec_rows_en)
dec_tbl_tr = table(["Karar", "Dayanak", "Tür"], dec_rows_tr)

ref_md_en = "\n".join(f"{i}. {r}" for i, r in enumerate(refs_en, 1))
ref_md_tr = "\n".join(f"{i}. {r}" for i, r in enumerate(refs_tr, 1))


# ==================================================================================================
# DEFAULT README.md (ENGLISH — Star & Search Optimized)
# ==================================================================================================
README_EN = f"""<div align="center">

**[English](README.md) | [Türkçe](README.tr.md)**

# UAV Anomaly PCA Benchmark

### PCA-Family Subspace Methods vs. Deep Time-Series Detectors for UAV Fault Detection, Root Cause Analysis & Early Warning

**Rigorous benchmark of {len(methods)} unsupervised detectors (5 official SOTA GitHub repos) + supervised XGBoost & TreeSHAP OR-fusion on 47 real autonomous flights (CMU ALFA dataset) — with zero point-adjustment inflation.**

[![License: MIT](https://img.shields.io/badge/License-MIT-3fb950.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](requirements.txt)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](requirements.txt)
[![Dataset: ALFA](https://img.shields.io/badge/Dataset-ALFA%2047%20Flights%20%28CC0%29-58a6ff.svg)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963)
[![Hybrid AUROC](https://img.shields.io/badge/Hybrid%20AUROC-{f2(fin['AUROC'])}%20%7C%20{fin['B_haz_warned'].replace('/', '%2F')}%20Pre--Hazard-39c5cf.svg)](#final-model-architecture)
[![Interactive Report](https://img.shields.io/badge/Interactive%20Report-report.html-d29922.svg)](report.html)

<br />

<img src="docs/assets/architecture.svg" alt="UAV Anomaly Detection Hybrid Pipeline Architecture" width="100%" />

</div>

---

## Why This Benchmark?

Most multivariate time-series anomaly detection papers report near-perfect F1 scores using **point-adjustment** and uncurated benchmarks that hide real-world sensor failures. When deployed on real fixed-wing UAV telemetry (**CMU AirLab ALFA**, 47 autonomous flights, 392 raw channels), four critical truths emerge:

- **Data curation beats deep architecture hype.** Stripping flight-context channels (`ICC ≈ 1`), target-leaking pilot overrides (`rc-in`), and a **hidden frozen airspeed sensor (`0` in 34/47 flights)** lifts simple `PCA-SPE` AUROC from **{all_auc} → {pca_auc}** and engine-failure detection from **0/23 → {ks(phys['PCA-SPE'], 'engine').split(' ')[0]}**.
- **Simple nonlinear subspaces rival heavy SOTA transformers & GNNs.** Under strict 5-fold flight-grouped CV with **no point-adjustment**, **S-NLPCA ({f2(sn['AUROC'])} AUROC)** and **NLPCA-AE ({f2(phys['NLPCA-AE']['AUROC'])})** outperform official implementations of **TranAD ({f2(phys['TranAD']['AUROC'])})**, **MTAD-GAT ({f2(phys['MTAD-GAT']['AUROC'])})**, **GDN ({f2(phys['GDN']['AUROC'])})**, **USAD ({f2(phys['USAD']['AUROC'])})**, and **VQRAE ({f2(phys['VQRAE']['AUROC'])})**.
- **Supervised models are fast, but blind to unseen faults.** `XGBoost` detects **{ks(sup, 'engine')}** engine failures (AUROC **{f2(sup['AUROC'])}**), yet drops to **{tot['sup'][0]}/{tot['sup'][1]}** when tested on held-out unseen fault classes.
- **Hybrid OR-fusion (`XGBoost OR S-NLPCA`) gives the best of both worlds:** **{f2(fin['AUROC'])} AUROC**, **{ks(fin, 'engine')}** engine detection, **{fin['B_haz_warned']} pre-hazard warnings** (median **{f2(fin['B_lead_med'], 1)} s** before ≥10 m altitude loss), and **{tot['ens'][0]}/{tot['ens'][1]}** unseen fault detection — plus **{spca_rca_en} root-cause isolation accuracy** with Sparse PCA.

---

## Visual Benchmark Highlights

<table>
  <tr>
    <td width="50%">
      <a href="docs/assets/benchmark_auroc.svg">
        <img src="docs/assets/benchmark_auroc.svg" alt="AUROC Benchmark Across Representative Unsupervised & Hybrid Models" width="100%" />
      </a>
      <br />
      <sub><strong>AUROC Across Model Families</strong> — Point-wise AUROC (zero point-adjustment) across representative PCA-family subspaces, official deep time-series baselines, and the final hybrid model.</sub>
    </td>
    <td width="50%">
      <a href="docs/assets/flight_trace.svg">
        <img src="docs/assets/flight_trace.svg" alt="Engine Failure Early Warning Case Study Trace" width="100%" />
      </a>
      <br />
      <sub><strong>Pre-Hazard Early Warning Trace</strong> — On engine failure <code>{D['flight'].replace('carbonZ_', '')}</code>, S-NLPCA triggers at +{tr['S-NLPCA']['det']} s (after hazard), while Hybrid OR-fusion warns at <strong>+{tr['ENS_SUP-XGB|S-NLPCA']['det']} s ({lead_s:.1f} s before ≥10 m altitude loss)</strong>.</sub>
    </td>
  </tr>
</table>

> Want interactive hover charts and full score traces? Clone or download the repo and open [`report.html`](report.html) locally in any browser — precomputed results are already included in `results/`.

---

## 30-Second Quickstart

Cross-platform (**Linux, macOS, Windows**), auto-detects **CUDA GPU or CPU**, zero hardcoded machine paths.

### Option 1 — Inspect Precomputed Results Immediately (No Dataset Download)

```bash
git clone https://github.com/Berkaybbayramoglu/uav-anomaly-pca-benchmark.git
cd uav-anomaly-pca-benchmark
python -m venv .venv
source .venv/bin/activate                     # Windows PowerShell: .\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt

python evaluate.py --features phys            # Regenerates results/phys/summary.csv & ensembles
python build_report.py                        # Regenerates interactive report.html
python build_readme.py                        # Regenerates SVGs, README.md & README.tr.md
```

### Option 2 — Reproduce All Experiments from Scratch

```bash
# 1. Download ALFA processed CSV dataset (~272 MB zip -> ~850 MB) & build 10 Hz cache
bash scripts/download_data.sh
python alfa_loader.py

# 2. Clone 5 official SOTA repos at pinned commits & apply PyTorch>=2 / PyG>=2 patches
bash scripts/setup_repos.sh

# 3. Exploratory data analysis & ICC context audit
python eda.py
python icc_context.py

# 4. Run unsupervised benchmark (all {len(methods)} variants, or pick specific methods)
python bench.py --features phys --methods PCA-SPE SparsePCA S-NLPCA TranAD

# 5. Run supervised XGBoost + TreeSHAP & leave-one-fault-type-out generalization tests
python supervised.py --features phys
python supervised.py --features phys --holdout_kind engine

# 6. Compute point-wise, fixed-FA event, RCA & fusion metrics
python evaluate.py --features phys
```

Or run the entire v2/v3 benchmark suite sequentially (~2 hours on an 8 GB VRAM GPU; CPU fallback supported; on Windows run `.sh` scripts via **WSL or Git Bash**):

```bash
FORCE=--force bash run_v3.sh                  # --force overwrites precomputed results/*/*.pkl
```

> **Note:** `torch-geometric` in `requirements.txt` is only required if you run **GDN**; `matplotlib` and `seaborn` are imported by upstream official repos (`GDN`, `USAD`).

---

## Progression: Naive Baseline → Final Hybrid System

Every step evaluated on the exact same 5-fold flight-grouped split and fixed false-alarm budget (**≤2 false-alarm flights out of 47**):

{prog_tbl_en}

---

## Final Model Architecture

Two independent layers run in parallel on the **40 curated physical signals** (`Layer 0`) and combine via normalized **OR Fusion** `max(s₁/τ₁, s₂/τ₂) > 1`:

| Layer | Role | Specification | Root Cause Attribution |
| --- | --- | --- | --- |
| **Layer 0 · Curation** | Leakage-free feature cleaning | Fitted per fold on training flights only; removes 261 constant, 7 duplicate, >50%-frozen sensors, flight context (`ICC ≈ 1`), and `rc-in` pilot override; adds roll/pitch tracking errors; trims 5 s / 3 s mode transitions; z-scored (`[-10, 10]`). | — |
| **Layer 1 · S-NLPCA** | Unsupervised novelty detector | Kramer (1991) bottleneck autoencoder (`40 → 128 → 15–16 → 128 → 40`, `tanh`, L1 latent `1e-3` + weight `1e-4`), trained strictly on normal flights. Validation median/IQR normalized squared error + 1 s causal MA. | Per-signal reconstruction error (`{pct(sn['isolation_acc'], 'en')}` LOO fault isolation) |
| **Layer 2 · XGBoost** | Supervised early warning | 400 trees, depth 5, `lr=0.05`, class-balanced. Inputs (296 features: `6×40 + 2×28`): raw signals, 1 s mean, 2 s std, 1 s delta, PCA-SPE squared residuals & 1 s mean, and IO-ARX (`command → response`) residuals & 1 s squared mean. 0.5 s causal MA. | TreeSHAP summed back to the 40 base physical signals (`{pct(sup['isolation_acc'], 'en')}` isolation) |
| **OR Fusion Gate** | Unified alarm & active loop | `max(s₁/τ₁, s₂/τ₂) > 1`. Each threshold τ set at ≤2 FA flights. Alarms fired **only by Layer 1** flag novel fault types for labeling and Layer 2 retraining. | Primary layer in fusion `.pkl`; full per-layer RCA in `S-NLPCA.pkl` & `SUP-XGB.pkl` |

### Supervised & Hybrid Fusion Performance

{sup_tbl_en}

### Unseen Fault-Type Generalization (Leave-One-Fault-Kind-Out Holdout)

Each row completely removes that fault class from XGBoost's training set and evaluates at ≤2 FA on normal flights + the held-out fault class (the `S-NLPCA Alone` reference column is from the full 47-flight benchmark):

{hold_tbl_en}

> **Key takeaway:** Standalone XGBoost collapses on unseen engine failures (`{ks(eng_hold, 'engine')}`), whereas OR-fusion with unsupervised S-NLPCA recovers detection to **`{tot['ens'][0]}/{tot['ens'][1]}`** overall while keeping **`{ks(fin, 'engine')}`** on known engine failures and **`{fin['B_haz_warned']}`** pre-hazard warnings.

---

## Full Unsupervised Benchmark ({len(methods)} Models)

Physical feature set (`phys`, 40 signals), sorted by point-wise AUROC (no point-adjustment). Event columns evaluated at ≤2 false-alarm flights out of 47 (`detected/total (median delay)`):

{main_tbl_en}

> Nonlinear PCA (**S-NLPCA**, **NLPCA-AE**) leads all unsupervised detectors, followed by official **TranAD ({f2(phys['TranAD']['AUROC'])})**. All unsupervised methods sit in a tight band and none catches engine failure faster than ~10 s — consistent with recent time-series AD critiques (Sarfraz et al., ICML 2024; Liu & Paparrizos, NeurIPS 2024 TSB-AD).

### Does PCA Preprocessing Help Deep Temporal Models?

{dumb_tbl_en}

At 40 channels, feeding 15–16 PCA (or Sparse PCA) components into deep temporal models slightly helps only USAD and VQRAE while hurting TranAD, LSTM-AE, and MTAD-GAT. At 200+ channels, dimensionality reduction remains valuable primarily for memory/speed (e.g., MTAD-GAT hit CUDA OOM on 8 GB VRAM with 124 raw columns).

---

## Root Cause Analysis (RCA)

Top-3 most frequently attributed physical signals (in top-5 post-fault attributions; flight count in parentheses):

{rca_tbl_en}

All three detectors recover the true physical fault chain — e.g., on engine failure, the autopilot saturates throttle (`vfr_hud/throttle`, `rc-out/channels2`) while climb/groundspeed collapse. **Sparse PCA achieves the highest fault-type isolation accuracy ({spca_rca_en})**, making it a strong explainability companion to Layer 1.

---

## Data-Quality Discovery: Version 1 → Version 2

During our ICC context audit, we discovered a major hidden defect in ALFA: **the airspeed sensor is stuck at `0` in 34 out of 47 flights** (active only in July 2018 sessions). Two additional channels were similarly frozen (vertical velocity target in 44/47 flights, one servo channel in 45/47). Version 2 automatically drops any channel frozen (`std < 1e-6`) in >50% of training flights (`FROZEN_FRAC = 0.5`), switches physics-derived velocity features to GPS groundspeed, and re-runs the entire benchmark (v1 archived in `results_v1/`):

{v12_en}

### Feature Reduction Funnel & Curation Ablation

{funnel_tbl_en}

{fs_tbl_en}

- **ALFA dataset split (`alfa_loader.py`):** 47 autonomous flights total — **11 normal/unlabeled** (10 `no_failure` + 1 `no_ground_truth`) and **36 labeled faulty** (23 engine, 7 aileron incl. 1 dual-aileron, 4 rudder incl. 1 mixed `rudder_zero__left_aileron`, 2 elevator). 26 flights reach the ≥10 m altitude-loss hazard state (median ~7 s after engine failure).
- **Precursor audit:** 10 s pre-fault windows are indistinguishable from normal flight across all models (`AUROC 0.40–0.53`), confirming ALFA's abrupt fault injection requires **pre-hazard early warning** rather than pre-fault prediction.

<details>
<summary><strong>Detailed Feature-Set Ablation Table (phys / phys_pruned / phys_plus × detectors)</strong></summary>

<br />

{fs3_tbl_en}

</details>

---

## Experimental Protocol & Literature Grounding

- **Flight-Grouped 5-Fold CV [29]:** Fault types balanced across folds; zero flight leakage across train/test.
- **Validation Split:** 20% of training flights held out for early stopping, per-channel median/IQR residual scaling, and threshold calibration.
- **Unified Residual Interface:** Every model returns signed residuals in the original z-scored feature space so AUROC, event delay, and RCA use identical evaluation code.
- **Strict Metrics:** Point-wise AUROC/AUPRC (**no point-adjustment** [31][32]), event metrics at fixed ≤2 FA flights, and leave-one-out cosine centroid RCA.

<details>
<summary><strong>All 17 Engineering Decisions & Literature Grounding Table ([1]–[46])</strong></summary>

<br />

{dec_tbl_en}

</details>

---

## Repository Structure

```text
uav-anomaly-pca-benchmark/
├── docs/assets/                # Auto-generated architecture, AUROC & flight-trace SVGs
├── patches/                    # 2-line compatibility patches: GDN (PyG>=2) & TranAD (PyTorch>=2)
├── scripts/
│   ├── download_data.sh        # Downloads CMU ALFA processed CSV dataset (CC0)
│   └── setup_repos.sh          # Clones 5 official SOTA repos at pinned commits & applies patches
├── alfa_loader.py              # Aligns 36 ROS topics to 10 Hz uniform grid & extracts fault onset
├── eda.py & icc_context.py     # Feature reduction funnel, PCA variance & ICC flight-context audit
├── bench.py                    # Feature sets, curation & 29 unsupervised variants ({len(methods)} benchmarked)
├── supervised.py               # XGBoost early-warning layer, TreeSHAP RCA & --holdout_kind
├── evaluate.py                 # Point-wise, fixed-FA event, RCA & OR/sum fusion evaluation
├── build_report.py             # Generates standalone interactive report.html
├── build_readme.py             # Generates docs/assets/*.svg, README.md (EN) & README.tr.md (TR)
├── run_all.sh / run_v2.sh / run_v3.sh  # Portable batch benchmark runners
├── results/                    # Current (v2) per-flight scores (*.pkl), summary.csv & report_data.json
├── results_v1/                 # Archived (v1) results prior to frozen-airspeed fix
├── report.html                 # Interactive browser report with hover SVG charts
├── requirements.txt            # Cross-platform Python dependencies
├── CITATION.cff & LICENSE      # GitHub citation metadata & MIT License
```

---

## Applying to Your Own Telemetry & Limitations

**Adapting to custom UAV / industrial telemetry:**
1. Run `eda.py` and audit per-flight standard deviations to catch frozen/stuck sensors early.
2. Separate dynamic, command, context (`icc_context.py`), and target-leaking channels.
3. Run the 10 s precursor AUROC test to verify whether advance prediction or pre-hazard warning is feasible.
4. Replace `alfa_loader.py` with your loader, keep `bench.py` / `supervised.py` / `evaluate.py` unchanged, and always validate unseen faults via `--holdout_kind`.

**Limitations:**
- **Small sample size:** 36 labeled faulty flights (2–7 flights for minor classes), single seed (`SEED=0`); ±0.03 AUROC differences are within noise.
- **Official defaults:** Deep baselines use official repo defaults without per-method hyperparameter search; 2-line PyTorch ≥2 / PyG ≥2 patches applied (`patches/`); VQRAE runs its pure-PyTorch path.
- **Budget operating point:** ≤2 FA event metrics reflect a fixed-FA operating point for fair comparison (validation-threshold metrics are also logged in `results/phys/summary.csv`).
- **Missing airspeed:** Dropped due to being stuck at 0 in 34/47 flights; aircraft with healthy airspeed sensors should achieve even earlier engine-fault detection.

---

## References, Citation & License

<details>
<summary><strong>Full Verified Bibliography (46 Literature References + 8 Compared Method Papers)</strong></summary>

<br />

*Citations 1–45 were verified via Crossref DOI records or publisher pages; citation 46 was not checked via DOI.*

{ref_md_en}

**Compared baseline papers:** TranAD (Tuli et al., VLDB 2022), USAD (Audibert et al., KDD 2020), MTAD-GAT (Zhao et al., ICDM 2020), GDN (Deng & Hooi, AAAI 2021), VQRAE (Kieu et al., ICDE 2022), LSTM-NDT (Hundman et al., KDD 2018 [34]), Kernel PCA (Hoffmann, Pattern Recognition 2007), PCA-AAE (Ali & Almisbahi, Electronics 2025).

</details>

### Citation

If this benchmark or curation pipeline helps your work, please cite it (or click **"Cite this repository"** in GitHub's sidebar):

```bibtex
@software{{bayramoglu2026uav_anomaly_pca_benchmark,
  author  = {{Bayramoğlu, Berkay}},
  title   = {{UAV Anomaly PCA Benchmark: PCA-Family Subspace Methods vs. Deep Time-Series Detectors on ALFA}},
  year    = {{2026}},
  url     = {{https://github.com/Berkaybbayramoglu/uav-anomaly-pca-benchmark}},
  license = {{MIT}}
}}
```

### License & Attribution

- **Code & Benchmark Pipeline:** Released under the [MIT License](LICENSE).
- **ALFA Dataset:** CMU AirLab, [CC0 (Public Domain)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963) [45].
- **Upstream Official Models:** `TranAD`, `GDN`, `mtad-gat-pytorch`, `Bi-VQRAE`, and `usad` remain under their respective upstream licenses and are fetched on demand via `scripts/setup_repos.sh`.

---

<div align="center">
<sub><strong>Keywords:</strong> UAV anomaly detection · fixed-wing drone fault detection · ALFA dataset benchmark · PCA · Sparse PCA · Nonlinear PCA (NLPCA) · TranAD · GDN · MTAD-GAT · USAD · VQRAE · XGBoost · TreeSHAP · root cause analysis · early warning · multivariate time-series anomaly detection</sub>
</div>
"""


# ==================================================================================================
# TURKISH README.tr.md (Birebir eşdeğer vitrin)
# ==================================================================================================
README_TR = f"""<div align="center">

**[English](README.md) | [Türkçe](README.tr.md)**

# UAV Anomaly PCA Benchmark

### İHA Uçuş Verisinde Anomali Tespiti, Kök Neden Analizi ve Erken Uyarı için PCA Türevleri vs. Derin Zaman Serisi Dedektörleri

**47 gerçek otonom uçuşta (CMU ALFA veri seti) {len(methods)} denetimsiz dedektörün (5 resmî SOTA GitHub deposu) + denetimli XGBoost & TreeSHAP VEYA-füzyonunun point-adjust şişirmesi olmadan sistematik karşılaştırması.**

[![Lisans: MIT](https://img.shields.io/badge/Lisans-MIT-3fb950.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](requirements.txt)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](requirements.txt)
[![Veri Seti: ALFA](https://img.shields.io/badge/Veri%20Seti-ALFA%2047%20U%C3%A7u%C5%9F%20%28CC0%29-58a6ff.svg)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963)
[![Hibrit AUROC](https://img.shields.io/badge/Hibrit%20AUROC-{f2(fin['AUROC'])}%20%7C%20{fin['B_haz_warned'].replace('/', '%2F')}%20Hata%20%C3%96ncesi-39c5cf.svg)](#nihai-model-mimarisi)
[![Etkileşimli Rapor](https://img.shields.io/badge/Etkile%C5%9Fimli%20Rapor-report.html-d29922.svg)](report.html)

<br />

<img src="docs/assets/architecture.svg" alt="İHA Anomali Tespiti Hibrit Mimari Şeması" width="100%" />

</div>

---

## Neden Bu Karşılaştırma?

Çok değişkenli zaman serisi anomali tespiti literatüründeki pek çok çalışma **point-adjustment** ile şişirilmiş F1 skorları raporlar ve gerçek sensör kusurlarını gözden kaçırır. Gerçek sabit kanatlı İHA telemetrisinde (**CMU AirLab ALFA**, 47 otonom uçuş, 392 ham kanal) dört kritik gerçek ortaya çıkıyor:

- **Veri kürasyonu, derin mimari değişiminden çok daha büyük kazanç sağlar.** Bağlam sinyallerini (`ICC ≈ 1`), hedef sızdıran pilot kumandasını (`rc-in`) ve **47 uçuşun 34'ünde `0`'da donmuş hava hızı sensörünü** temizlemek, basit `PCA-SPE` AUROC'unu **{all_auc} → {pca_auc}**'e, motor arızası tespitini **0/23 → {ks(phys['PCA-SPE'], 'engine').split(' ')[0]}**'e çıkarıyor.
- **Basit nonlineer alt uzay yöntemleri, ağır SOTA transformer ve GNN'lerle başa baş / daha iyi.** Sıkı 5 katlı uçuş bazlı çapraz doğrulamada (**point-adjust yok**) **S-NLPCA ({f2(sn['AUROC'])} AUROC)** ve **NLPCA-AE ({f2(phys['NLPCA-AE']['AUROC'])})**, yazarların resmî depolarıyla çalıştırılan **TranAD ({f2(phys['TranAD']['AUROC'])})**, **MTAD-GAT ({f2(phys['MTAD-GAT']['AUROC'])})**, **GDN ({f2(phys['GDN']['AUROC'])})**, **USAD ({f2(phys['USAD']['AUROC'])})** ve **VQRAE ({f2(phys['VQRAE']['AUROC'])})** modellerini geride bırakıyor.
- **Denetimli modeller çok hızlı ama görülmemiş arızalarda kör.** `XGBoost`, bilinen motor arızalarını **{ks(sup, 'engine')}** hızla yakalarken (AUROC **{f2(sup['AUROC'])}**), eğitimde hiç görmediği arıza tiplerinde **{tot['sup'][0]}/{tot['sup'][1]}** seviyesine düşüyor.
- **Hibrit VEYA füzyonu (`XGBoost VEYA S-NLPCA`) iki dünyanın en iyisini birleştirir:** **{f2(fin['AUROC'])} AUROC**, **{ks(fin, 'engine')}** motor tespiti, **{fin['B_haz_warned']} hata öncesi erken uyarı** (≥10 m irtifa kaybından medyan **{f2(fin['B_lead_med'], 1)} s** önce) ve görülmemiş arızalarda **{tot['ens'][0]}/{tot['ens'][1]}** yakalama — ayrıca Sparse PCA ile **{spca_rca_tr} kök neden ayrıştırma doğruluğu**.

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
      <sub><strong>Hata Öncesi Erken Uyarı Örneği</strong> — <code>{D['flight'].replace('carbonZ_', '')}</code> motor arızasında S-NLPCA +{tr['S-NLPCA']['det']} s'de (hata sonrası), Hibrit VEYA füzyonu ise <strong>+{tr['ENS_SUP-XGB|S-NLPCA']['det']} s'de (≥10 m irtifa kaybından {lead_s:.1f} s önce)</strong> alarm verir.</sub>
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
source .venv/bin/activate                     # Windows PowerShell: .\\.venv\\Scripts\\Activate.ps1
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

{prog_tbl_tr}

---

## Nihai Model Mimarisi

**Katman 0** ile kürasyon uygulanan **40 fiziksel sinyal** üzerinde iki bağımsız model paralel çalışır ve normalize edilmiş **VEYA Füzyonu** `max(s₁/τ₁, s₂/τ₂) > 1` ile birleşir:

| Katman | Rol | Teknik Yapı | Kök Neden Atfı |
| --- | --- | --- | --- |
| **Katman 0 · Kürasyon** | Sızıntısız veri temizleme | Her katta yalnız eğitim uçuşlarıyla öğrenilir; 261 sabit, 7 kopya, >%50 donmuş sensör, uçuş bağlamı (`ICC ≈ 1`) ve `rc-in` pilot kumandası atılır; roll/pitch takip hatası eklenir; 5 s / 3 s mod geçişi kırpılır; z-skor (`[-10, 10]`). | — |
| **Katman 1 · S-NLPCA** | Denetimsiz yenilik dedektörü | Kramer (1991) darboğazlı otokodlayıcı (`40 → 128 → 15–16 → 128 → 40`, `tanh`, gizil `1e-3` + ağırlık `1e-4` L1), yalnız normal uçuşlarla eğitilir. Doğrulama medyan/IQR normalize kare hata + 1 s nedensel hareketli ortalama. | Sinyal başına yeniden yapılandırma hatası (`{pct(sn['isolation_acc'], 'tr')}` LOO ayrıştırma) |
| **Katman 2 · XGBoost** | Denetimli erken uyarı | 400 ağaç, derinlik 5, `lr=0.05`, sınıf dengesi ağırlıklı. 296 öznitelik (`6×40 + 2×28`): ham sinyaller, 1 s ortalama, 2 s std, 1 s fark, PCA-SPE artık kareleri ve 1 s ortalaması, IO-ARX (`komut → tepki`) artıkları ve 1 s kare ortalaması. 0.5 s nedensel hareketli ortalama. | 40 temel sinyale toplanmış TreeSHAP (`{pct(sup['isolation_acc'], 'tr')}` ayrıştırma) |
| **VEYA Füzyon Kapısı** | Birleşik alarm ve döngü | `max(s₁/τ₁, s₂/τ₂) > 1`. Her τ eşiği ≤2 FA uçuş bütçesiyle belirlenir. **Yalnız Katman 1'in tetiklediği** alarmlar yeni tip anomali olarak etiketlenip Katman 2 yeniden eğitilir. | Füzyon `.pkl`'de birincil katman; tam atıflar `S-NLPCA.pkl` ve `SUP-XGB.pkl`'de |

### Denetimli ve Hibrit Füzyon Performansı

{sup_tbl_tr}

### Görülmemiş Arıza Tipine Genelleme (Leave-One-Fault-Kind-Out Holdout)

Her satırda o arıza tipi XGBoost eğitiminden tamamen çıkarılıp normal uçuşlar + görülmemiş arıza tipi üzerinde ≤2 FA bütçesiyle test edilmiştir (`S-NLPCA Tek Başına` sütunu 47 uçuşluk ana deneyden alınmıştır):

{hold_tbl_tr}

> **Temel sonuç:** Tek başına XGBoost görmediği motor arızalarında `{ks(eng_hold, 'engine')}` düzeyine düşerken, denetimsiz S-NLPCA ile VEYA füzyonu toplam tespiti **`{tot['ens'][0]}/{tot['ens'][1]}`** seviyesine çıkarır; bilinen motor arızalarında **`{ks(fin, 'engine')}`** ve hata öncesi uyarıda **`{fin['B_haz_warned']}`** performansını korur.

---

## Tam Denetimsiz Karşılaştırma ({len(methods)} Model)

Fiziksel öznitelik kümesi (`phys`, 40 sinyal), nokta bazlı AUROC'a göre sıralı (point-adjust yok). Olay sütunları 47 uçuşta ≤2 yanlış alarmlı uçuş bütçesinde (`yakalanan/toplam (medyan gecikme)`):

{main_tbl_tr}

> Nonlineer PCA (**S-NLPCA**, **NLPCA-AE**) tüm denetimsiz yöntemler arasında birinci oldu; onu resmî **TranAD ({f2(phys['TranAD']['AUROC'])})** izliyor. Tüm denetimsiz yöntemler dar bir aralıkta kalıyor ve hiçbiri motor arızasını ~10 s'den önce yakalayamıyor — bu sonuç güncel zaman serisi AD eleştirileriyle uyumludur (Sarfraz ve ark., ICML 2024; Liu & Paparrizos, NeurIPS 2024 TSB-AD).

### PCA Ön İşlemesi Derin Zamansal Modellere Yardımcı Oluyor mu?

{dumb_tbl_tr}

40 sinyallik bu ölçekte derin zamansal modellere 15–16 PCA (veya Sparse PCA) bileşeni vermek yalnızca USAD ve VQRAE'yi hafif iyileştirirken TranAD, LSTM-AE ve MTAD-GAT'ı kötüleştiriyor. 200+ kanallı telemetrilerde ise bellek/hız için gerekli olabilir (ör. MTAD-GAT 124 ham sütunla 8 GB GPU'da bellek yetersizliğine düştü).

---

## Kök Neden Analizi (RCA)

Her arıza tipinde en sık ilk-5 atfa giren ilk 3 fiziksel sinyal (parantez içinde uçuş sayısı):

{rca_tbl_tr}

Üç yöntem de gerçek fiziksel arıza zincirini yakalıyor — motor arızasında otopilot gazı (`vfr_hud/throttle`, `rc-out/channels2`) artırırken tırmanma ve yer hızı çöküyor. **Sparse PCA ({spca_rca_tr})** en yüksek arıza tipi ayrıştırma doğruluğunu sunarak açıklanabilirlik gerektiğinde Katman 1 için güçlü bir tamamlayıcı oluyor.

---

## Veri Kalitesi Keşfi: Sürüm 1 → Sürüm 2

ICC bağlam denetimi sırasında ALFA veri setinde kritik bir sorun keşfedildi: **hava hızı sensörü 47 uçuşun 34'ünde sürekli `0` veriyor** (yalnızca Temmuz 2018 oturumlarında çalışıyor). İki kanal daha donmuş bulundu (dikey hız hedefi 44/47, bir servo kanalı 45/47 uçuşta). Sürüm 2, eğitim uçuşlarının >%50'sinde donmuş (`std < 1e-6`) her sinyali otomatik eliyor (`FROZEN_FRAC = 0.5`), fizik türetilmiş hız sinyallerinde GPS yer hızına geçiyor ve tüm deneyleri baştan çalıştırıyor (v1 sonuçları `results_v1/` altında arşivli):

{v12_tr}

### Öznitelik İndirgeme Hunisi ve Kürasyon Ablasyonu

{funnel_tbl_tr}

{fs_tbl_tr}

- **ALFA uçuş dağılımı (`alfa_loader.py`):** Toplam 47 otonom uçuş — **11 normal/etiketsiz** (10 `no_failure` + 1 `no_ground_truth`) ve **36 etiketli arızalı** (23 motor, 7 aileron [1 çift aileron dâhil], 4 rudder [1 karma `rudder_zero__left_aileron` dâhil], 2 elevatör). 26 uçuş ≥10 m irtifa kaybı hata durumuna giriyor (motor arızasından sonra medyan ~7 s).
- **Öncül testi:** Arızadan önceki 10 s penceresi tüm modellerde normal uçuştan ayırt edilemiyor (`AUROC 0.40–0.53`); ALFA'daki ani arıza enjeksiyonu nedeniyle hedef **hata öncesi erken uyarı** olmalıdır.

<details>
<summary><strong>Ayrıntılı Öznitelik Kümesi Ablasyon Tablosu (phys / phys_pruned / phys_plus × dedektörler)</strong></summary>

<br />

{fs3_tbl_tr}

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

{dec_tbl_tr}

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
├── bench.py                    # Öznitelik kümeleri, kürasyon ve 29 denetimsiz varyant ({len(methods)}'ü ana tabloda)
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

{ref_md_tr}

**Karşılaştırılan yöntemler:** TranAD (Tuli ve ark., VLDB 2022), USAD (Audibert ve ark., KDD 2020), MTAD-GAT (Zhao ve ark., ICDM 2020), GDN (Deng & Hooi, AAAI 2021), VQRAE (Kieu ve ark., ICDE 2022), LSTM-NDT (Hundman ve ark., KDD 2018 [34]), Kernel PCA (Hoffmann, Pattern Recognition 2007), PCA-AAE (Ali & Almisbahi, Electronics 2025).

</details>

### Atıf (Citation)

Bu karşılaştırmayı veya veri kürasyon hattını çalışmanızda kullanırsanız şu şekilde atıf verebilirsiniz (veya GitHub sağ panelindeki **"Cite this repository"** düğmesini kullanabilirsiniz):

```bibtex
@software{{bayramoglu2026uav_anomaly_pca_benchmark,
  author  = {{Bayramoğlu, Berkay}},
  title   = {{UAV Anomaly PCA Benchmark: PCA-Family Subspace Methods vs. Deep Time-Series Detectors on ALFA}},
  year    = {{2026}},
  url     = {{https://github.com/Berkaybbayramoglu/uav-anomaly-pca-benchmark}},
  license = {{MIT}}
}}
```

### Lisans ve Atıflar

- **Kod ve Karşılaştırma Hattı:** [MIT Lisansı](LICENSE) altında sunulmaktadır.
- **ALFA Veri Seti:** CMU AirLab, [CC0 (Kamu Malı)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963) [45].
- **Üçüncü Taraf Resmî Modeller:** `TranAD`, `GDN`, `mtad-gat-pytorch`, `Bi-VQRAE` ve `usad` kendi depolarının lisanslarına tabidir ve `scripts/setup_repos.sh` ile isteğe bağlı indirilir.

---

<div align="center">
<sub><strong>Anahtar Kelimeler:</strong> İHA anomali tespiti · UAV anomaly detection · ALFA veri seti · PCA · Sparse PCA · NLPCA · TranAD · GDN · MTAD-GAT · USAD · VQRAE · XGBoost · TreeSHAP · kök neden analizi · erken uyarı · çok değişkenli zaman serisi</sub>
</div>
"""

with open(os.path.join(HERE, "README.md"), "w", encoding="utf-8") as f:
    f.write(README_EN)
with open(os.path.join(HERE, "README.tr.md"), "w", encoding="utf-8") as f:
    f.write(README_TR)

print(
    f"Generated docs/assets/*.svg + README.md ({len(README_EN)} chars, EN default) & "
    f"README.tr.md ({len(README_TR)} chars, TR); {len(dec_rows_tr)} decisions; {len(refs_tr)} refs; {len(methods)} methods"
)
