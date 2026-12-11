"""Bağlam sinyali seçimini otomatik ölçütle doğrular: ICC(1) = uçuşlar-arası varyans / toplam varyans
(Shrout & Fleiss 1979). Yalnızca normal (arıza öncesi, kırpılmış) veriler kullanılır."""
import os

import numpy as np
import pandas as pd

import bench
from alfa_loader import build_cache

HERE = os.path.dirname(os.path.abspath(__file__))

fl = build_cache()
parts = []
for n, (X, y, m) in fl.items():
    D = X.drop(columns="t")
    t = X["t"].values
    end = m["t_fail"] - 1.0 if m["t_fail"] is not None else t[-1] - bench.TRIM_END
    sel = (t >= bench.TRIM_START) & (t < end)
    if sel.sum() > 50:
        parts.append(D[sel].assign(_f=n))
A = pd.concat(parts)
cols = [c for c in A.columns if c != "_f" and A[c].std() > 1e-6]
A = A[cols + ["_f"]].drop_duplicates()
g = A.groupby("_f")
rows = []
for c in cols:
    within = g[c].var().mean()
    between = g[c].mean().var()
    icc = between / (between + within + 1e-12)
    manual = any(k in c for k in bench.DROP_PHYS)
    rows.append((c, icc, manual))
df = pd.DataFrame(rows, columns=["col", "icc", "manual_context"]).sort_values("icc", ascending=False)
df = df[~df.col.duplicated()]
out_dir = os.path.join(HERE, "results")
os.makedirs(out_dir, exist_ok=True)
df.to_csv(os.path.join(out_dir, "icc_context.csv"), index=False)
for th in [0.5, 0.6, 0.7]:
    auto = df.icc > th
    agree = (auto == df.manual_context).mean()
    print(f"ICC>{th}: otomatik bağlam={auto.sum()}  elle={df.manual_context.sum()}  uyum=%{100*agree:.0f}  "
          f"yalnız-otomatik={list(df.col[auto & ~df.manual_context])[:8]}  yalnız-elle={len(df[~auto & df.manual_context])}")
from sklearn.metrics import roc_auc_score
print("ICC'nin elle seçimi ayırma AUROC:", round(roc_auc_score(df.manual_context, df.icc), 3))
print(df.head(12).to_string(index=False)); print(df[df.manual_context].tail(8).to_string(index=False))
