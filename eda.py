import numpy as np, pandas as pd
from alfa_loader import build_cache
fl = build_cache()
X = pd.concat([v[0] for v in fl.values()], ignore_index=True).drop(columns="t")
print("ham sütun:", X.shape[1], " toplam satır:", len(X))
nan = X.isna().mean(); print("NaN>%50:", (nan>.5).sum())
std = X.std()
const = std[std < 1e-9].index
print("sabit sütun:", len(const))
# uçuş bazında donmuş (std < 1e-6) sensör taraması
non_const = [c for c in X.columns if c not in const]
frozen_frac = pd.Series({c: np.mean([v[0][c].std() < 1e-6 for v in fl.values()]) for c in non_const})
frozen50 = frozen_frac[frozen_frac > 0.5].sort_values(ascending=False)
print(f"uçuşların >%50'sinde donmuş sütun ({len(frozen50)}):", {k: round(v, 2) for k, v in frozen50.items()})
cov = [c for c in X.columns if "covariance" in c and c not in const]
print("sabit olmayan kovaryans sütunu:", len(cov))
Xc = X.drop(columns=list(const)).fillna(0)
# birebir kopyalar
dup = Xc.T.duplicated(); print("birebir kopya:", dup.sum())
Xd = Xc.loc[:, ~dup.values]
C = np.corrcoef(Xd.values.T); np.fill_diagonal(C, 0); C = np.nan_to_num(C)
for th in [.99,.95,.9]:
    # greedy: bir sütunla |r|>th olan diğerlerini at
    keep=[]; drop=set()
    for i in range(C.shape[0]):
        if i in drop: continue
        keep.append(i); drop |= set(np.where(np.abs(C[i])>th)[0])
    print(f"|r|>{th} ile greedy indirgeme sonrası: {len(keep)}")
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
Z = StandardScaler().fit_transform(Xd.values)
p = PCA().fit(Z); cv = np.cumsum(p.explained_variance_ratio_)
for q in [.9,.95,.99,.999]: print(f"PCA {q*100:.1f}% varyans için bileşen:", int(np.searchsorted(cv,q)+1))
topics = pd.Series([c.split("/")[0] for c in Xd.columns]).value_counts()
print(topics.to_string())
