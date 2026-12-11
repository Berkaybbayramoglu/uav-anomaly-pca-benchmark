"""results/<fs>/*.pkl -> metrik tablosu (results/<fs>/summary.csv) + kök neden + erken uyarı analizleri."""
import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", os.environ.get("FS", "phys"))
PRE_WIN = 10.0
TRIM_START, TRIM_END = 5.0, 3.0  # bench.py ile aynı: segment sınırı geçicileri değerlendirme dışı


def _safe_fname(name):
    """Windows/cross-platform uyumlu dosya adı (| -> _OR_)."""
    return name.replace("|", "_OR_")


def _method_name(stem):
    """Dosya adındaki _OR_ ayrıcısını metot adına (|) geri çevirir."""
    return stem.replace("_OR_", "|")


def _pkl_path(name, res_dir=None):
    res_dir = res_dir or RES
    safe = os.path.join(res_dir, f"{_safe_fname(name)}.pkl")
    if os.path.exists(safe):
        return safe
    raw = os.path.join(res_dir, f"{name}.pkl")
    return raw if os.path.exists(raw) else safe

# Kök neden için fiziksel "beklenen" sinyal grupları (arıza tipi -> eksen/alt sistem anahtar kelimeleri)
RCA_KEYS = {
    "engine": ["airspeed", "throttle", "climb", "groundspeed", "vfr_hud/altitude", "rel_alt", "velocity.twist.linear.z",
               "twist.twist.linear.z", "nav_info-velocity", "lp-velocity/twist.linear.z"],
    "aileron": ["roll", "angular_velocity.x", "angular.x", "orientation.x"],
    "elevator": ["pitch", "angular_velocity.y", "angular.y", "orientation.y", "climb", "linear.z"],
    "rudder": ["yaw", "angular_velocity.z", "angular.z", "orientation.z", "heading", "compass"],
}


def rca_hit(cols, attr, kind, k=5):
    top = np.argsort(-attr)[:k]
    return any(any(key in cols[i] for key in RCA_KEYS[kind]) for i in top)


def metrics_for(res, agg="mean"):
    pf = res["per_flight"]
    ys, ss = [], []
    det, delays, pre_fa, norm_fa, normal_minutes, leads, haz_warned, haz_n = [], [], [], [], 0.0, [], 0, 0
    pre_y, pre_s = [], []
    rows = []
    for n, d in pf.items():
        s, t, y, thr = d[f"s_{agg}"], d["t"], d["y"], d["thr"][agg]
        ys.append(y)
        ss.append(s)
        alarm = s > thr
        warm = t >= TRIM_START
        if d["t_fail"] is None:
            warm &= t < t[-1] - TRIM_END
            norm_fa.append(bool((alarm & warm).any()))
            normal_minutes += (t[-1] - TRIM_END - TRIM_START) / 60
            continue
        tf = d["t_fail"]
        pre = warm & (t < tf)
        normal_minutes += (tf - TRIM_START) / 60
        pre_fa.append(bool((alarm & pre).any()))
        post = np.where(alarm & (t >= tf))[0]
        hit = len(post) > 0
        det.append(hit)
        dly = float(t[post[0]] - tf) if hit else np.nan
        delays.append(dly)
        # erken uyarı (precursor) ayrımı: [tf-10, tf) vs [TRIM_START, tf-10)
        m1 = (t >= tf - PRE_WIN) & (t < tf)
        m0 = warm & (t < tf - PRE_WIN)
        pre_y += [1] * m1.sum() + [0] * m0.sum()
        pre_s += list(s[m1]) + list(s[m0])
        th = d["t_haz"]
        if th is not None:
            haz_n += 1
            if hit and t[post[0]] < th:
                haz_warned += 1
                leads.append(th - t[post[0]])
        rows.append(dict(flight=n, kind=d["kind"], delay=dly, hazard_after=None if th is None else th - tf,
                         lead=(th - t[post[0]]) if (hit and th is not None) else np.nan))
    y = np.concatenate(ys)
    s = np.concatenate(ss)
    n_fa_events = sum(pre_fa) + sum(norm_fa)
    valid_delays = [x for x in delays if np.isfinite(x)]
    out = dict(
        AUROC=roc_auc_score(y, s), AUPRC=average_precision_score(y, s),
        det_rate=np.mean(det) if det else np.nan,
        delay_med=float(np.median(valid_delays)) if valid_delays else np.nan,
        delay_mean=float(np.mean(valid_delays)) if valid_delays else np.nan,
        fa_flights=n_fa_events, n_flights=len(pf),
        fa_per_hour=n_fa_events / (normal_minutes / 60) if normal_minutes > 0 else np.nan,
        precursor_AUROC=roc_auc_score(pre_y, pre_s) if len(set(pre_y)) > 1 else np.nan,
        hazard_warned=f"{haz_warned}/{haz_n}", lead_med=float(np.median(leads)) if leads else np.nan,
    )
    return out, pd.DataFrame(rows)


def budget_eval(res, agg="mean", max_fa=2):
    """Eşik = uçuş başına 'normal bölge maksimum skoru'nun (max_fa+1). büyüğü -> en fazla max_fa yanlış alarmlı uçuş.
    Test etiketleriyle seçildiği için bir 'işletim eğrisi noktası'dır (ROC gibi); yöntemleri eşit FA'da kıyaslar."""
    pf = res["per_flight"]
    mx = []
    for d in pf.values():
        t, s = d["t"], d[f"s_{agg}"]
        m = (t >= TRIM_START) & ((t < d["t_fail"]) if d["t_fail"] is not None else (t < t[-1] - TRIM_END))
        mx.append(s[m].max())
    thr = np.sort(mx)[::-1][min(max_fa, len(mx) - 1)]
    per_kind = {}
    det, dl, leads, warned, nh, det_dl = [], [], [], 0, 0, []
    for d in pf.values():
        if d["t_fail"] is None:
            continue
        t, s = d["t"], d[f"s_{agg}"]
        post = np.where((s > thr) & (t >= d["t_fail"]))[0]
        det.append(len(post) > 0)
        det_dl.append(t[post[0]] - d["t_fail"] if len(post) else np.inf)
        per_kind.setdefault(d["kind"], []).append(det_dl[-1])
        if len(post):
            dl.append(t[post[0]] - d["t_fail"])
        if d["t_haz"] is not None:
            nh += 1
            if len(post) and t[post[0]] < d["t_haz"]:
                warned += 1
                leads.append(d["t_haz"] - t[post[0]])
    return dict(B_det=np.mean(det) if det else np.nan,
                B_det5=np.mean(np.array(det_dl) <= 5.0) if det_dl else np.nan,
                B_delay_med=float(np.median(dl)) if dl else np.nan,
                B_haz_warned=f"{warned}/{nh}", B_lead_med=float(np.median(leads)) if leads else np.nan,
                **{f"K_{k}": f"{int(np.sum(np.isfinite(v)))}/{len(v)} ({np.median(np.array(v)[np.isfinite(v)]) if np.isfinite(v).any() else np.nan:.1f}s)"
                   for k, v in sorted(per_kind.items())})


def rca_eval(res):
    """(a) top-5 fiziksel kanal isabeti, (b) atıf vektöründen arıza tipi sınıflama (birini-dışarıda-bırak, kosinüs)."""
    pf = {n: d for n, d in res["per_flight"].items() if d["attr"] is not None}
    if not pf:
        return dict(rca_top5_hit=np.nan, isolation_acc=np.nan)
    # katlar arasında öznitelik kümesi değişebilir -> ortak sütunlar
    common = set.intersection(*(set(d["cols"]) for d in pf.values()))
    hits, vecs, kinds = [], [], []
    for n, d in pf.items():
        hits.append(rca_hit(d["cols"], d["attr"], d["kind"]))
        idx = [d["cols"].index(c) for c in sorted(common)]
        v = np.maximum(d["attr"][idx], 0)
        vecs.append(v / (np.linalg.norm(v) + 1e-9))
        kinds.append(d["kind"])
    V, K = np.array(vecs), np.array(kinds)
    if len(set(K)) < 2:
        return dict(rca_top5_hit=float(np.mean(hits)), isolation_acc=np.nan)
    correct = []
    for i in range(len(V)):
        m = np.arange(len(V)) != i
        cents = {k: V[m & (K == k)].mean(0) for k in set(K[m])}
        pred = max(cents, key=lambda k: V[i] @ cents[k] / (np.linalg.norm(cents[k]) + 1e-9))
        correct.append(pred == K[i])
    return dict(rca_top5_hit=float(np.mean(hits)), isolation_acc=float(np.mean(correct)))


def top_features(res, kind, k=5):
    pf = [d for d in res["per_flight"].values() if d["kind"] == kind and d["attr"] is not None]
    acc = {}
    for d in pf:
        for i in np.argsort(-d["attr"])[:k]:
            acc[d["cols"][i]] = acc.get(d["cols"][i], 0) + 1
    return sorted(acc.items(), key=lambda x: -x[1])[:k]


def _budget_thr(res, agg="mean", max_fa=2):
    mx = []
    for d in res["per_flight"].values():
        t, sc = d["t"], d[f"s_{agg}"]
        m = (t >= TRIM_START) & ((t < d["t_fail"]) if d["t_fail"] is not None else (t < t[-1] - TRIM_END))
        mx.append(sc[m].max())
    return float(np.sort(mx)[::-1][min(max_fa, len(mx) - 1)])


def ensemble(names, label, mode="max"):
    """Füzyon: her yöntemin skoru kendi (≤2 FA) bütçe eşiğine bölünür; mode=max -> VEYA mantığı, sum -> toplam.
    İlk yöntemin uçuş kümesi kullanılır (holdout pkl'leri ilk sıraya konunca alt kümede çalışır)."""
    rs = []
    for n in names:
        with open(_pkl_path(n), "rb") as f:
            rs.append(pickle.load(f))
    thr = [_budget_thr(r) for r in rs]
    pf = {}
    for fn, d in rs[0]["per_flight"].items():
        e = dict(d)
        parts = [r["per_flight"][fn]["s_mean"] / max(th, 1e-12) for r, th in zip(rs, thr)]
        e["s_mean"] = e["s_max"] = np.maximum.reduce(parts) if mode == "max" else sum(parts)
        e["thr"] = {"mean": 1.0 if mode == "max" else float(len(rs)), "max": 1.0 if mode == "max" else float(len(rs))}
        pf[fn] = e
    out_path = os.path.join(RES, f"{_safe_fname(label)}.pkl")
    with open(out_path, "wb") as f:
        pickle.dump({"per_flight": pf, "folds": rs[0]["folds"]}, f)


COMBOS = [  # (isimler, etiket, mod)
    (["SUP-XGB", "SparsePCA"], "ENS_SUP-XGB|SparsePCA", "max"),
    (["SUP-XGB", "PCA-SPE"], "ENS_SUP-XGB|PCA-SPE", "max"),
    (["SUP-XGB-SPCA", "SparsePCA"], "ENS_SUP-XGB-SPCA|SparsePCA", "max"),
    (["PCA-SPE", "TranAD+PCA"], "ENS_PCA-SPE+TranAD+PCA", "sum"),
    (["SparsePCA", "S-NLPCA"], "ENS_SparsePCA+S-NLPCA", "sum"),
    (["SUP-XGB-PLUS", "SparsePCA"], "ENS_SUP-XGB-PLUS|SparsePCA", "max"),  # denetimli: phys_plus, denetimsiz: phys
    (["SUP-XGB", "S-NLPCA"], "ENS_SUP-XGB|S-NLPCA", "max"),
    (["SUP-XGB", "S-NLPCA", "SparsePCA"], "ENS_SUP-XGB|S-NLPCA|SparsePCA", "max"),
] + [([f"SUP-XGB{v}_holdout-{k}", u], f"ENS_SUP-XGB{v}_holdout-{k}|{u}", "max")
     for k in ["engine", "aileron", "rudder", "elevator"] for v in ["", "-PLUS"] for u in ["SparsePCA", "S-NLPCA"]]


def main():
    global RES
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", "--fs", dest="features", default=os.environ.get("FS", "phys"),
                    help="results/<features> klasörü (varsayılan: FS ortam değişkeni veya 'phys')")
    args = ap.parse_args()
    RES = os.path.join(HERE, "results", args.features)
    os.makedirs(RES, exist_ok=True)
    for names, label, mode in COMBOS:
        if all(os.path.exists(_pkl_path(n)) for n in names):
            ensemble(names, label, mode)
    rows = []
    for p in sorted(glob.glob(os.path.join(RES, "*.pkl"))):
        name = _method_name(os.path.basename(p)[:-4])
        with open(p, "rb") as f:
            res = pickle.load(f)
        m, _ = metrics_for(res, "mean")
        mx, _ = metrics_for(res, "max")
        r = rca_eval(res)
        b = budget_eval(res)
        fi = res["folds"]
        rows.append(dict(method=name, **m, AUROC_maxagg=mx["AUROC"], **b, **r,
                         k=fi[0].get("k"), fit_s=np.mean([f["fit_s"] for f in fi])))
    if not rows:
        print(f"No .pkl result files found under '{RES}'.")
        return
    df = pd.DataFrame(rows).sort_values("B_det5", ascending=False)
    df.to_csv(os.path.join(RES, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
