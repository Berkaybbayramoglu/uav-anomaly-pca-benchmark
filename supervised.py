"""Denetimli erken uyarı katmanı: XGBoost(ham + kayan istatistikler + PCA-SPE ve IO-ARX artıkları), SHAP ile kök neden.

Aynı uçuş-bazlı 5 kat; PCA/ARX yalnızca eğitim uçuşlarının normal kısmıyla, sınıflandırıcı eğitim uçuşlarının
tamamıyla (arıza sonrası dahil) eğitilir. Çıktı bench.py ile aynı formatta results/<fs>/<isim>.pkl.
--holdout_kind: o arıza tipini eğitimden tamamen çıkarır (görülmemiş arıza tipine genelleme testi).
"""
import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import xgboost as xgb

import bench
from alfa_loader import build_cache


def causal_roll(a, k, fn):
    s = pd.DataFrame(a).rolling(k, min_periods=1)
    return getattr(s, fn)().values.astype(np.float32)


def build_feats(z, r_pca, r_io, cols, resp):
    blocks = {"z": z, "pca_r2": r_pca ** 2, "io_r": r_io[:, resp],
              "z_mean1s": causal_roll(z, 10, "mean"), "z_std2s": causal_roll(z, 20, "std"),
              "z_d1s": z - np.vstack([np.repeat(z[:1], 10, 0), z[:-10]]),
              "io_r2_mean1s": causal_roll(r_io[:, resp] ** 2, 10, "mean"),
              "pca_r2_mean1s": causal_roll(r_pca ** 2, 10, "mean")}
    names = []
    for b, a in blocks.items():
        base = [cols[i] for i in resp] if b.startswith("io") else cols
        names += [f"{b}|{c}" for c in base]
    X = np.nan_to_num(np.concatenate(list(blocks.values()), 1))
    return X, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout_kind", default=None)
    ap.add_argument("--features", default="phys", choices=["phys", "all", "phys_pruned", "phys_plus"])
    ap.add_argument("--sub", default="pca", choices=["pca", "spca"], help="artık üreten alt uzay modeli")
    a = ap.parse_args()
    fs = bench.FEATURES = a.features
    fl = build_cache()
    folds = bench.make_folds(fl)
    label = "SUP-XGB" + ("-SPCA" if a.sub == "spca" else "") + (f"_holdout-{a.holdout_kind}" if a.holdout_kind else "")
    per_flight, finfo = {}, []
    for k in range(bench.N_FOLDS):
        test = folds[k]
        train = [n for j in range(bench.N_FOLDS) if j != k for n in folds[j]]
        if a.holdout_kind:
            train = [n for n in train if fl[n][2]["kind"] != a.holdout_kind]
            test = [n for n in test if fl[n][2]["kind"] in (a.holdout_kind, "normal")]

        def normal_part(n):
            X, y, m = fl[n]
            A = bench.feature_frame(X, fs).values
            t = X["t"].values
            end = m["t_fail"] - 1.0 if m["t_fail"] is not None else t[-1] - bench.TRIM_END
            return A[(t >= bench.TRIM_START) & (t < end)]

        cols = list(bench.feature_frame(fl[train[0]][0], fs).columns)
        prep = bench.Prep().fit([normal_part(n) for n in train], cols)
        Ztr = [prep(normal_part(n)) for n in train]
        pca = bench.SPCA() if a.sub == "spca" else bench.PCA_SPE()
        pca.fit(Ztr, None)
        arx = bench.IOARX(); arx.cols = prep.cols; arx.fit(Ztr, None)

        def flight_feats(n):
            X, y, m = fl[n]
            z = prep(bench.feature_frame(X, fs).values)
            F, names = build_feats(z, pca.residuals(z)[0], arx.residuals(z)[0], prep.cols, arx.resp)
            t = X["t"].values
            keep = t >= bench.TRIM_START
            if m["t_fail"] is None:
                keep &= t < t[-1] - bench.TRIM_END
            return F, y, keep, names

        Xs, ys = [], []
        for n in train:
            F, y, keep, names = flight_feats(n)
            Xs.append(F[keep]); ys.append(y[keep])
        Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
        clf = xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.5, scale_pos_weight=(ytr == 0).sum() / max(1, ytr.sum()),
                                tree_method="hist", n_jobs=-1, random_state=bench.SEED, eval_metric="logloss")
        t0 = time.time()
        clf.fit(Xtr, ytr)
        t_fit = time.time() - t0
        booster = clf.get_booster()
        for n in test:
            X, y, m = fl[n]
            F, _, _, names = flight_feats(n)
            p = clf.predict_proba(F)[:, 1]
            s = bench.causal_ma(p, 5)
            attr = None
            if m["t_fail"] is not None:
                t = X["t"].values
                sel = (t >= m["t_fail"]) & (t < m["t_fail"] + 5)
                sv = np.abs(booster.predict(xgb.DMatrix(F[sel]), pred_contribs=True)[:, :-1]).mean(0)  # TreeSHAP
                # SHAP'ı temel sinyale topla (z, z_mean, pca_r2, io_r ... aynı sinyal)
                base = {}
                for v, nm in zip(sv, names):
                    c = nm.split("|", 1)[1]
                    base[c] = base.get(c, 0) + v
                attr = np.array([base.get(c, 0.0) for c in prep.cols], np.float32)
            per_flight[n] = dict(kind=m["kind"], t=X["t"].values.astype(np.float32), y=y, s_mean=s.astype(np.float32),
                                 s_max=s.astype(np.float32), t_fail=m["t_fail"], t_haz=bench.hazard_time(X, m["t_fail"]),
                                 thr={"mean": 0.5, "max": 0.5}, cols=prep.cols, attr=attr)
        finfo.append(dict(fold=k, fit_s=t_fit, n_train=len(ytr), n_feat=Xtr.shape[1]))
        print(label, "fold", k, "done", flush=True)
    out = os.path.join(bench.RES, fs, f"{label}.pkl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"per_flight": per_flight, "folds": finfo}, f)


if __name__ == "__main__":
    main()
