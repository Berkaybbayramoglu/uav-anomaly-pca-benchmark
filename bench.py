"""ALFA üzerinde boyut indirgeme + anomali tespiti + kök neden + erken uyarı karşılaştırması.

Protokol
- 5 katlı, uçuş bazında grup bölmesi (aynı uçuş hem eğitim hem testte olamaz).
- Eğitim: eğitim katındaki normal uçuşlar + arızalı uçuşların arıza öncesi kısmı (t_fail - 1 s'ye kadar).
  Eğitim uçuşlarının %20'si doğrulama (erken durdurma, skor normalizasyonu, eşik) için ayrılır.
- Her yöntem orijinal (z-skorlu) öznitelik uzayında işaretli artık (residual) döndürür; böylece
  skor, kök neden atfı ve eşik hesabı tüm yöntemler için aynı kodla yapılır.
"""
import argparse
import importlib.util
import os
import pickle
import sys
import time
import types
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA, KernelPCA, SparsePCA

from alfa_loader import build_cache

HERE = os.path.dirname(os.path.abspath(__file__))
REPOS = os.path.join(HERE, "repos")
RES = os.path.join(HERE, "results")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HZ = 10
W = 20  # 2 s pencere
SMOOTH = 10  # 1 s nedensel hareketli ortalama
HAZARD_ALT_LOSS = 10.0  # m
N_FOLDS = 5
TRIM_START, TRIM_END = 5.0, 3.0  # segment sınırlarındaki otonom-mod geçiş geçicileri (arıza değil)
SEED = 0


# ----------------------------------------------------------------------------- veri
def make_folds(fl):
    rng = np.random.RandomState(SEED)
    names = list(fl)
    fail = [n for n in names if fl[n][2]["t_fail"] is not None]
    norm = [n for n in names if fl[n][2]["t_fail"] is None]
    folds = [[] for _ in range(N_FOLDS)]
    # arıza tiplerini katlara dengeli dağıt
    by_kind = {}
    for n in fail:
        by_kind.setdefault(fl[n][2]["kind"], []).append(n)
    i = 0
    for k in sorted(by_kind):
        lst = by_kind[k]
        rng.shuffle(lst)
        for n in lst:
            folds[i % N_FOLDS].append(n)
            i += 1
    rng.shuffle(norm)
    for j, n in enumerate(norm):
        folds[j % N_FOLDS].append(n)
    return folds


def hazard_time(X, t_fail):
    if t_fail is None:
        return None
    t = X["t"].values
    alt = X["gp-rel_alt/data"].values
    i0 = np.searchsorted(t, t_fail)
    loss = alt[i0] - alt[i0:]
    hit = np.where(loss >= HAZARD_ALT_LOSS)[0]
    return float(t[i0 + hit[0]]) if len(hit) else None


# Bağlamdan bağımsız ("phys") öznitelik kümesi: uçuştan uçuşa değişen ama arızayla ilgisiz bağlam sinyallerini,
# dünya-çerçevesi yatay hızları (yöne bağlı), sarmalanan açıları ve pilot kumanda girişlerini (rc-in) çıkarır.
DROP_PHYS = ["latitude", "longitude", "position.x", "position.y", "position.z", "/altitude", "covariance",
             "percentage", "temperature", "fluid_pressure", "imu-mag", "compass_hdg", "heading", "orientation.",
             "yaw/commanded", "yaw/measured", "setpoint_raw-target_global/yaw", "wp_dist", "type_mask", "rc-in/",
             "rel_alt", "gp-local/twist.twist.linear.x", "gp-local/twist.twist.linear.y", "gps_vel",
             "lp-velocity/twist.linear.x", "lp-velocity/twist.linear.y", "des_x", "des_y", "meas_x", "meas_y",
             "target_global/velocity.x", "target_global/velocity.y", "acceleration_or_force.x",
             "acceleration_or_force.y", "wind_estimation",
             # veri kalitesi: hava hızı sensörü 34/47 uçuşta 0'da donmuş -> ondan türeyenler de geçersiz;
             # komut hava hızı uçuşa özgü görev parametresi (ICC≈1); des_z/hedef vz 44/47 uçuşta donmuş
             "vfr_hud/airspeed", "airspeed/measured", "aspd_error", "airspeed/commanded", "des_z",
             "target_global/velocity.z"]
FROZEN_FRAC = 0.5  # eğitim uçuşlarının >%50'sinde donmuş (std≈0) sinyal atılır (sensör doğrulama)


def feature_frame(X, fs):
    D = X.drop(columns="t")
    fs = "phys" if fs == "phys_pruned" else fs
    if fs == "all":
        return D
    D = D[[c for c in D.columns if not any(k in c for k in DROP_PHYS)]].copy()
    # türetilmiş takip hataları (komut - ölçüm)
    D["der/roll_err"] = X["nav_info-roll/commanded"] - X["nav_info-roll/measured"]
    D["der/pitch_err"] = X["nav_info-pitch/commanded"] - X["nav_info-pitch/measured"]
    if fs == "phys_plus":
        # fizik tutarlılığı öznitelikleri (birbirinden türetilen parametrelerin beklenen ilişkisinden sapma).
        # Hava hızı çoğu uçuşta yok -> hız olarak GPS yer hızı kullanılır.
        V = X["vfr_hud/groundspeed"].clip(lower=5.0)
        dV = (V - V.shift(10)).bfill() / 1.0  # 1 s fark
        D["der/energy_rate"] = V * dV / 9.81 + X["vfr_hud/climb"]  # özgül toplam enerji değişimi (m/s), TECS
        D["der/energy_rate_minus_thr"] = D["der/energy_rate"] - 0.1 * X["vfr_hud/throttle"]
        roll = np.deg2rad(X["nav_info-roll/measured"])
        D["der/turn_coord_err"] = X["imu-data/angular_velocity.z"] - 9.81 * np.tan(roll.clip(-1.2, 1.2)) / V
        D["der/gs_rate"] = dV
    return D


FEATURES = "phys"


class Prep:
    """Sabit/kopya sütun eleme + z-skor (yalnızca eğitim verisiyle)."""

    def fit(self, arrs, cols):
        A = np.concatenate(arrs)
        sd = A.std(0)
        frozen = np.mean([a.std(0) < 1e-6 for a in arrs if len(a) > 10], axis=0)
        keep = (sd > 1e-6) & ((frozen <= FROZEN_FRAC) | (FEATURES == "all"))
        A2 = A[:, keep]
        _, uidx = np.unique(A2.round(6), axis=1, return_index=True)
        idx = np.where(keep)[0][np.sort(uidx)]
        if FEATURES.endswith("pruned"):  # |r|>0.99 gruplarından ilk temsilciyi tut
            C = np.abs(np.nan_to_num(np.corrcoef(A[:, idx].T)))
            np.fill_diagonal(C, 0)
            keep2, drop = [], set()
            for i in range(len(idx)):
                if i in drop:
                    continue
                keep2.append(i)
                drop |= set(np.where(C[i] > 0.99)[0])
            idx = idx[keep2]
        self.idx = idx
        self.cols = [cols[i] for i in idx]
        self.mu = A[:, idx].mean(0)
        self.sd = A[:, idx].std(0) + 1e-6
        return self

    def __call__(self, a):
        return np.clip((a[:, self.idx] - self.mu) / self.sd, -10, 10).astype(np.float32)


def windows(seq, w):
    """(T,F) -> (T,w,F); ilk w-1 nokta ilk satır tekrarlanarak doldurulur."""
    pad = np.repeat(seq[:1], w - 1, axis=0)
    s = np.concatenate([pad, seq])
    idx = np.arange(len(seq))[:, None] + np.arange(w)[None]
    return s[idx]


# ----------------------------------------------------------------------------- eğitim yardımcıları
def fit_torch(model, loss_fn, Xtr, Xva, epochs=40, bs=256, lr=1e-3, patience=5, opt=None):
    Xtr_t = torch.tensor(Xtr, device=DEV)
    Xva_t = torch.tensor(Xva, device=DEV)
    opt = opt or torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator(device="cpu").manual_seed(SEED)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        for i in range(0, len(perm), bs):
            xb = Xtr_t[perm[i:i + bs]]
            loss = loss_fn(model, xb, ep)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = np.mean([loss_fn(model, Xva_t[i:i + 1024], ep).item() for i in range(0, len(Xva_t), 1024)])
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return ep + 1


def batched(fn, X, bs=1024):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            r = fn(torch.tensor(X[i:i + bs], device=DEV))
            r = r if isinstance(r, tuple) else (r,)
            out.append([x.float().cpu().numpy() for x in r])
    return [np.concatenate(o) for o in zip(*out)]


# ----------------------------------------------------------------------------- girdi temsilleri
class RawRep:
    name = "raw"

    def fit(self, Z):
        self.k = Z.shape[1]
        return self

    def enc(self, Z):
        return Z

    def dec_resid(self, Z, R):  # R: temsil uzayındaki işaretli artık -> orijinal uzay
        return R


class PCARep:
    """PCA(%95 varyans) + beyazlatma. Artık = PCA artığı + gizil artığın geri izdüşümü."""
    name = "pca"

    def fit(self, Z, var=0.95):
        self.p = PCA(n_components=var, svd_solver="full").fit(Z)
        self.k = self.p.n_components_
        self.s = np.sqrt(self.p.explained_variance_).astype(np.float32)
        return self

    def enc(self, Z):
        return (self.p.transform(Z) / self.s).astype(np.float32)

    def dec_resid(self, Z, R):
        pca_res = Z - self.p.inverse_transform(self.p.transform(Z))
        return (pca_res + (R * self.s) @ self.p.components_).astype(np.float32)


class SPCARep:
    """Sparse PCA ön işleme: seyrek yükler -> her bileşen az sayıda fiziksel sinyale bağlı (yorumlanabilir)."""
    name = "spca"

    def fit(self, Z):
        sub = Z[np.random.RandomState(SEED).choice(len(Z), min(5000, len(Z)), replace=False)]
        k = PCA(n_components=0.95, svd_solver="full").fit(Z).n_components_
        self.p = SparsePCA(n_components=k, alpha=0.5, max_iter=30, random_state=SEED,
                           n_jobs=min(8, os.cpu_count() or 1)).fit(sub)
        self.k = k
        S = self.p.transform(Z)
        self.s = S.std(0).astype(np.float32) + 1e-6
        return self

    def enc(self, Z):
        return (self.p.transform(Z) / self.s).astype(np.float32)

    def dec_resid(self, Z, R):
        S = self.p.transform(Z)
        base = Z - (S @ self.p.components_ + self.p.mean_)
        return (base + (R * self.s) @ self.p.components_).astype(np.float32)


# ----------------------------------------------------------------------------- yöntemler
class Method:
    temporal = False
    rep_cls = RawRep

    def __init__(self, rep="raw"):
        self.rep_cls = {"pca": PCARep, "spca": SPCARep}.get(rep, RawRep)

    def prep_rep(self, Ztr):
        self.rep = self.rep_cls().fit(np.concatenate(Ztr))

    def residuals(self, Z):  # Z: (T,F) z-skorlu bir uçuş -> liste [(T,F) işaretli artık]
        raise NotImplementedError


class PCA_SPE(Method):
    def fit(self, Ztr, Zva):
        self.p = PCA(n_components=0.95, svd_solver="full").fit(np.concatenate(Ztr))
        self.info = {"k": int(self.p.n_components_)}

    def residuals(self, Z):
        return [Z - self.p.inverse_transform(self.p.transform(Z))]


class KPCA(Method):
    def fit(self, Ztr, Zva):
        A = np.concatenate(Ztr)
        sub = A[np.random.RandomState(SEED).choice(len(A), min(3000, len(A)), replace=False)]
        k = PCA(n_components=0.95, svd_solver="full").fit(A).n_components_
        self.p = KernelPCA(n_components=k, kernel="rbf", gamma=1.0 / A.shape[1], fit_inverse_transform=True,
                           alpha=0.1, random_state=SEED).fit(sub)
        self.info = {"k": int(k)}

    def residuals(self, Z):
        return [Z - self.p.inverse_transform(self.p.transform(Z))]


class SPCA(Method):
    def fit(self, Ztr, Zva):
        A = np.concatenate(Ztr)
        sub = A[np.random.RandomState(SEED).choice(len(A), min(5000, len(A)), replace=False)]
        k = PCA(n_components=0.95, svd_solver="full").fit(A).n_components_
        self.p = SparsePCA(n_components=k, alpha=0.5, max_iter=30, random_state=SEED,
                           n_jobs=min(8, os.cpu_count() or 1)).fit(sub)
        C = self.p.components_
        self.info = {"k": int(k), "sparsity": float((np.abs(C) < 1e-8).mean())}

    def residuals(self, Z):
        S = self.p.transform(Z)
        return [Z - (S @ self.p.components_ + self.p.mean_)]


class AE(nn.Module):
    def __init__(self, f, k, h=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(f, h), nn.Tanh(), nn.Linear(h, k))
        self.dec = nn.Sequential(nn.Linear(k, h), nn.Tanh(), nn.Linear(h, f))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


class NLPCA(Method):
    """Kramer (1991) nonlineer PCA = darboğazlı otokodlayıcı. sparse=True -> S-NLPCA (L1 gizil + L1 yükler)."""
    sparse = False

    def fit(self, Ztr, Zva):
        A, V = np.concatenate(Ztr), np.concatenate(Zva)
        k = PCA(n_components=0.95, svd_solver="full").fit(A).n_components_
        torch.manual_seed(SEED)
        self.m = AE(A.shape[1], k).to(DEV)
        sp = self.sparse

        def loss(m, x, ep):
            xh, z = m(x)
            l = F.mse_loss(xh, x)
            if sp:
                l = l + 1e-3 * z.abs().mean() + 1e-4 * m.enc[0].weight.abs().mean()
            return l

        ep = fit_torch(self.m, loss, A, V)
        W1 = self.m.enc[0].weight.detach().abs().cpu().numpy()
        self.info = {"k": int(k), "epochs": ep, "w_small_frac": float((W1 < 1e-3).mean())}

    def residuals(self, Z):
        return [batched(lambda x: self.m(x)[0] - x, Z)[0]]


class SNLPCA(NLPCA):
    sparse = True


class PCA_AAE(Method):
    """PCA(%95) skorları üzerinde adversarial otokodlayıcı (gizil ~ N(0,I)); artık orijinal uzayda."""

    def fit(self, Ztr, Zva):
        self.rep = PCARep().fit(np.concatenate(Ztr))
        A, V = self.rep.enc(np.concatenate(Ztr)), self.rep.enc(np.concatenate(Zva))
        k, zd = A.shape[1], 8
        torch.manual_seed(SEED)
        self.ae = AE(k, zd, 64).to(DEV)
        D = nn.Sequential(nn.Linear(zd, 64), nn.LeakyReLU(0.2), nn.Linear(64, 1)).to(DEV)
        oa = torch.optim.Adam(self.ae.parameters(), 1e-3)
        od = torch.optim.Adam(D.parameters(), 1e-4)
        bce = nn.BCEWithLogitsLoss()

        def loss(m, x, ep):
            xh, z = m(x)
            rec = F.mse_loss(xh, x)
            if m.training:  # diskriminatör adımı
                real = torch.randn_like(z)
                dl = bce(D(real), torch.ones(len(z), 1, device=DEV)) + bce(D(z.detach()), torch.zeros(len(z), 1, device=DEV))
                od.zero_grad()
                dl.backward()
                od.step()
                return rec + 0.05 * bce(D(z), torch.ones(len(z), 1, device=DEV))
            return rec

        ep = fit_torch(self.ae, loss, A, V, opt=oa)
        self.info = {"k": int(k), "epochs": ep}

    def residuals(self, Z):
        E = self.rep.enc(Z)
        R = batched(lambda x: self.ae(x)[0] - x, E)[0]
        return [self.rep.dec_resid(Z, R)]


# --- zamansal modeller (pencere W) -------------------------------------------------
class Temporal(Method):
    temporal = True
    minmax = False  # sigmoid çıkışlı modeller [0,1] girdi bekler

    def fit(self, Ztr, Zva):
        self.prep_rep(Ztr)
        Etr = [self.rep.enc(z) for z in Ztr]
        if self.minmax:
            A = np.concatenate(Etr)
            self.lo, self.rng = A.min(0), A.max(0) - A.min(0) + 1e-6
        Xtr = np.concatenate([windows(self._mm(e), W) for e in Etr])
        Xva = np.concatenate([windows(self._mm(self.rep.enc(z)), W) for z in Zva])
        torch.manual_seed(SEED)
        self.build(Xtr.shape[2])
        ep = self.train(Xtr, Xva)
        self.info = {"k": int(self.rep.k), "epochs": ep}

    def _mm(self, E):
        return ((E - self.lo) / self.rng).astype(np.float32) if self.minmax else E

    def residuals(self, Z):
        Xw = windows(self._mm(self.rep.enc(Z)), W)
        Rs = self.predict(Xw)
        if self.minmax:
            Rs = [r * self.rng for r in Rs]
        return [self.rep.dec_resid(Z, r) if i == 0 else self.rep.dec_resid(np.zeros_like(Z), r)
                for i, r in enumerate(Rs)]

    def train(self, Xtr, Xva):
        return fit_torch(self.m, self.loss, Xtr, Xva)


class LSTMAE(Temporal):
    class Net(nn.Module):
        def __init__(self, f, h=64):
            super().__init__()
            self.e = nn.LSTM(f, h, batch_first=True)
            self.d = nn.LSTM(h, h, batch_first=True)
            self.o = nn.Linear(h, f)

        def forward(self, x):
            _, (h, _) = self.e(x)
            y, _ = self.d(h[-1][:, None].repeat(1, x.shape[1], 1))
            return self.o(y)

    def build(self, f):
        self.m = self.Net(f).to(DEV)

    def loss(self, m, x, ep):
        return F.mse_loss(m(x), x)

    def predict(self, Xw):
        return batched(lambda x: self.m(x)[:, -1] - x[:, -1], Xw)


class GRUForecast(Temporal):
    """LSTM-NDT (Hundman 2018) tarzı: geçmiş W-1 adımdan sonraki adımı tahmin et (GRU)."""

    class Net(nn.Module):
        def __init__(self, f, h=128):
            super().__init__()
            self.g = nn.GRU(f, h, num_layers=2, batch_first=True, dropout=0.1)
            self.o = nn.Linear(h, f)

        def forward(self, x):
            y, _ = self.g(x)
            return self.o(y[:, -1])

    def build(self, f):
        self.m = self.Net(f).to(DEV)

    def loss(self, m, x, ep):
        return F.mse_loss(m(x[:, :-1]), x[:, -1])

    def predict(self, Xw):
        return batched(lambda x: self.m(x[:, :-1]) - x[:, -1], Xw)


def _require_repo(name):
    path = os.path.join(REPOS, name)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Official repository not found at '{path}'. Run `bash scripts/setup_repos.sh` first.")
    return path


class USAD(Temporal):
    """manigalati/usad resmi UsadModel sınıfı (pencereler düzleştirilir, min-max girdi)."""
    minmax = True

    def build(self, f):
        root = _require_repo("usad")
        sys.path.insert(0, root)
        try:
            import usad as U
        finally:
            sys.path.pop(0)
            sys.modules.pop("utils", None)  # usad/utils.py diğer repolarla çakışmasın
        self.f = f
        self.m = U.UsadModel(W * f, 40).to(DEV)  # z boyutu: makaledeki SWaT ayarına yakın

    def train(self, Xtr, Xva):
        m = self.m
        o1 = torch.optim.Adam(list(m.encoder.parameters()) + list(m.decoder1.parameters()))
        o2 = torch.optim.Adam(list(m.encoder.parameters()) + list(m.decoder2.parameters()))
        Xt = torch.tensor(Xtr.reshape(len(Xtr), -1), device=DEV)
        g = torch.Generator().manual_seed(SEED)
        epochs = 40
        for ep in range(epochs):  # resmi kod erken durdurma kullanmıyor
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), 256):
                b = Xt[perm[i:i + 256]]
                l1, _ = m.training_step(b, ep + 1)
                l1.backward(); o1.step(); o1.zero_grad()
                _, l2 = m.training_step(b, ep + 1)
                l2.backward(); o2.step(); o2.zero_grad()
        return epochs

    def predict(self, Xw):
        f = self.f

        def fn(x):
            b = x.reshape(len(x), -1)
            w1 = self.m.decoder1(self.m.encoder(b))
            w2 = self.m.decoder2(self.m.encoder(w1))
            r = 0.5 * (w1 - b) + 0.5 * (w2 - b)  # resmi skor: alpha=beta=0.5
            return r.reshape(len(x), W, f)[:, -1]

        return batched(fn, Xw)


class TranADm(Temporal):
    """imperial-qore/TranAD resmi TranAD sınıfı ve iki fazlı eğitim kaybı."""
    minmax = True

    def build(self, f):
        root = _require_repo("TranAD")
        argv = sys.argv
        sys.argv = ["x", "--dataset", "SMAP", "--model", "TranAD"]
        sys.path.insert(0, root)
        try:
            for n in ["dgl", "dgl.nn"]:  # yalnızca kullanmadığımız GAT tabanlı modeller için gerekli
                sys.modules.setdefault(n, types.ModuleType(n))
            sys.modules["dgl.nn"].GATConv = None
            from src.models import TranAD
        finally:
            sys.path.pop(0)
            sys.argv = argv
        self.w = 10  # resmi n_window
        self.m = TranAD(f).to(DEV)

    def train(self, Xtr, Xva):
        Xtr, Xva = Xtr[:, -self.w:], Xva[:, -self.w:]
        opt = torch.optim.AdamW(self.m.parameters(), lr=self.m.lr, weight_decay=1e-5)
        sch = torch.optim.lr_scheduler.StepLR(opt, 5, 0.9)
        Xt = torch.tensor(Xtr, device=DEV)
        g = torch.Generator().manual_seed(SEED)
        epochs = 15
        for ep in range(epochs):
            n = ep + 1
            self.m.train()
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), self.m.batch):
                d = Xt[perm[i:i + self.m.batch]]
                window = d.permute(1, 0, 2)
                elem = window[-1:].clone()
                z = self.m(window, elem)
                loss = ((1 / n) * F.mse_loss(z[0], elem) + (1 - 1 / n) * F.mse_loss(z[1], elem))
                opt.zero_grad(); loss.backward(); opt.step()
            sch.step()
        self.m.eval()
        return epochs

    def predict(self, Xw):
        def fn(x):
            x = x[:, -self.w:]
            window = x.permute(1, 0, 2)
            elem = window[-1:]
            z = self.m(window, elem)
            return (z[1] - elem)[0]
        return batched(fn, Xw)


class MTADGAT(Temporal):
    """ML4ITS/mtad-gat-pytorch MTAD_GAT sınıfı: tahmin + yeniden yapılandırma (gamma=1)."""

    def build(self, f):
        root = _require_repo("mtad-gat-pytorch")
        sys.path.insert(0, root)
        try:
            from mtad_gat import MTAD_GAT
        finally:
            sys.path.pop(0)
        self.m = MTAD_GAT(f, W - 1, f, dropout=0.3).to(DEV)

    def loss(self, m, x, ep):
        p, r = m(x[:, :-1])
        return torch.sqrt(F.mse_loss(p, x[:, -1])) + torch.sqrt(F.mse_loss(r, x[:, :-1]))

    def predict(self, Xw):
        def fn(x):
            p, r = self.m(x[:, :-1])
            return p - x[:, -1], r[:, -1] - x[:, -2]
        return batched(fn, Xw)


class GDNm(Temporal):
    """d-ailin/GDN resmi GDN sınıfı (öğrenilen sensör grafiği, topk=5, pencere 5)."""

    def build(self, f):
        root = _require_repo("GDN")
        sys.path.insert(0, root)
        try:
            from models.GDN import GDN
            from util.env import set_device
        finally:
            sys.path.pop(0)
        set_device(DEV)
        self.w = 5
        src = torch.arange(f).repeat_interleave(f)
        dst = torch.arange(f).repeat(f)
        mask = src != dst
        fc = torch.stack([src[mask], dst[mask]]).to(DEV)
        self.fc = fc
        self.m = GDN([fc], f, dim=64, input_dim=self.w, out_layer_num=1, out_layer_inter_dim=128,
                     topk=min(5, f - 1)).to(DEV)

    def train(self, Xtr, Xva):
        return fit_torch(self.m, self.loss, Xtr[:, -self.w - 1:], Xva[:, -self.w - 1:], bs=128, lr=1e-3, epochs=30)

    def loss(self, m, x, ep):
        inp = x[:, :-1].permute(0, 2, 1).contiguous()
        return F.mse_loss(m(inp, self.fc), x[:, -1])

    def predict(self, Xw):
        def fn(x):
            x = x[:, -self.w - 1:]
            return self.m(x[:, :-1].permute(0, 2, 1).contiguous(), self.fc) - x[:, -1]
        return batched(fn, Xw, bs=512)


def _load_vqrae():
    root = _require_repo("Bi-VQRAE")
    for n in ["cupy", "cupy.cuda", "pynvrtc", "pynvrtc.compiler"]:
        sys.modules.setdefault(n, types.ModuleType(n))
    sys.modules["cupy.cuda"].function = None
    sys.modules["pynvrtc.compiler"].Program = None
    for n in [n for n in sys.modules if n == "utils" or n.startswith("utils.")]:
        sys.modules.pop(n)
    sys.path.insert(0, root)
    try:
        import units.forget_mult as fm
        fm.ForgetMult.forward = lambda self, f, x, h=None: fm.CPUForgetMult()(f, x, h)  # saf PyTorch yolu
        spec = importlib.util.spec_from_file_location("vqrae", os.path.join(root, "(bi)-vqrnn_ae.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    mod.device = DEV
    return mod


class VQRAEm(Temporal):
    """tungk/Bi-VQRAE resmi VQRAE sınıfı (bidirectional, beta_1 robust kayıp); QRNN için saf PyTorch yolu."""

    def build(self, f):
        mod = _load_vqrae()
        cfg = SimpleNamespace(
            dataset="alfa", x_dim=f, h_dim=64, z_dim=16, preprocessing=False, use_overlapping=True,
            use_last_point=True, rolling_size=W, epochs=40, milestone_epochs=50, lr=1e-3, gamma=0.95,
            batch_size=256, weight_decay=1e-6, annealing=False, early_stopping=True, loss_function="beta_1",
            display_epoch=10, lmbda=1e-4, use_clip_norm=True, gradient_clip_norm=10, dropout=0.0,
            continue_training=False, robustness=False, rnn_layers=1, use_PNF=False, PNF_layers=10,
            use_bidirection=True, robust_coeff=0.005, pid=0, save_model=False, load_model=False)
        self.m = mod.VQRAE("alfa", cfg).to(DEV)

    def loss(self, m, x, ep):
        xs = x.permute(1, 0, 2)
        nll, kld = m(xs, xs)[:2]
        return (nll + 1e-4 * kld) / len(x)

    def predict(self, Xw):
        def fn(x):
            xs = x.permute(1, 0, 2)
            dec_mean = self.m(xs, xs)[6]
            return dec_mean[:, -1] - x[:, -1]
        return batched(fn, Xw, bs=512)


# --- girdi-çıktı (fizik yapılı) modeller --------------------------------------------
RESP_KEYS = ["angular_velocity", "linear_acceleration", "twist.twist.angular", "twist.twist.linear", "airspeed/measured",
             "vfr_hud/airspeed", "vfr_hud/climb", "vfr_hud/groundspeed", "pitch/measured", "roll/measured", "meas_z",
             "lp-velocity/twist"]
CMD_KEYS = ["rc-out/", "vfr_hud/throttle", "commanded", "des_z", "target_global"]


def io_split(cols):
    resp = [i for i, c in enumerate(cols) if any(k in c for k in RESP_KEYS)]
    cmd = [i for i, c in enumerate(cols) if any(k in c for k in CMD_KEYS) and i not in resp]
    return np.array(resp), np.array(cmd)


class IOGRU(Temporal):
    """Geçmiş pencere (tüm sinyaller) + ŞU ANKİ komutlar -> şu anki tepki sinyalleri (açısal hız, ivme, hız...).
    Aktüatör arızası komut->tepki ilişkisini bozar; artık yalnızca tepki kanallarında hesaplanır."""

    class Net(nn.Module):
        def __init__(self, f, nc, nr, h=128):
            super().__init__()
            self.g = nn.GRU(f, h, num_layers=2, batch_first=True, dropout=0.1)
            self.o = nn.Sequential(nn.Linear(h + nc, h), nn.ReLU(), nn.Linear(h, nr))

        def forward(self, past, cmd_now):
            y, _ = self.g(past)
            return self.o(torch.cat([y[:, -1], cmd_now], 1))

    def build(self, f):
        self.resp, self.cmd = io_split(self.cols)
        self.r_t = torch.tensor(self.resp, device=DEV)
        self.c_t = torch.tensor(self.cmd, device=DEV)
        self.m = self.Net(f, len(self.cmd), len(self.resp)).to(DEV)

    def _fwd(self, x):
        return self.m(x[:, :-1], x[:, -1, self.c_t]) - x[:, -1, self.r_t]

    def loss(self, m, x, ep):
        return (self._fwd(x) ** 2).mean()

    def predict(self, Xw):
        def fn(x):
            out = torch.zeros(len(x), x.shape[2], device=DEV)
            out[:, self.r_t] = self._fwd(x)
            return out
        return batched(fn, Xw)


class IOARX(Method):
    """Doğrusal ARX (ridge): son L adım + şu anki komutlar -> tepki. Keipour ve ark. (2019) RLS modelinin toplu karşılığı."""
    L = 10

    def _design(self, Z):
        Wd = windows(Z, self.L + 1)
        past = Wd[:, :-1].reshape(len(Z), -1)
        return np.concatenate([past, Wd[:, -1][:, self.cmd], np.ones((len(Z), 1), np.float32)], 1)

    def fit(self, Ztr, Zva):
        self.resp, self.cmd = io_split(self.cols)
        A = np.concatenate([self._design(z) for z in Ztr])
        Y = np.concatenate([z[:, self.resp] for z in Ztr])
        lam = 1.0 * len(A)
        self.B = np.linalg.solve(A.T @ A + lam * 1e-3 * np.eye(A.shape[1]), A.T @ Y).astype(np.float32)
        self.info = {"n_resp": len(self.resp), "n_cmd": len(self.cmd)}

    def residuals(self, Z):
        R = np.zeros_like(Z)
        R[:, self.resp] = self._design(Z) @ self.B - Z[:, self.resp]
        return [R]


METHODS = {
    "PCA-SPE": lambda: PCA_SPE(),
    "KernelPCA": lambda: KPCA(),
    "SparsePCA": lambda: SPCA(),
    "NLPCA-AE": lambda: NLPCA(),
    "S-NLPCA": lambda: SNLPCA(),
    "PCA-AAE": lambda: PCA_AAE(),
    "IO-ARX": lambda: IOARX(),
    "IO-GRU": lambda: IOGRU("raw"),
}
for nm, cls in [("LSTM-AE", LSTMAE), ("GRU-Forecast", GRUForecast), ("USAD", USAD), ("TranAD", TranADm),
                ("MTAD-GAT", MTADGAT), ("GDN", GDNm), ("VQRAE", VQRAEm)]:
    METHODS[nm] = (lambda c: (lambda: c("raw")))(cls)
    METHODS[nm + "+PCA"] = (lambda c: (lambda: c("pca")))(cls)
    METHODS[nm + "+SPCA"] = (lambda c: (lambda: c("spca")))(cls)


# ----------------------------------------------------------------------------- değerlendirme
def causal_ma(x, k=SMOOTH):
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        j = max(0, i - k + 1)
        out[i] = (c[i + 1] - c[j]) / (i + 1 - j)
    return out


def run_method(name, fl, folds, out_path):
    per_flight, fold_info = {}, []
    for k in range(N_FOLDS):
        test = folds[k]
        train = [n for j in range(N_FOLDS) if j != k for n in folds[j]]
        rng = np.random.RandomState(SEED + k)
        rng.shuffle(train)
        nva = max(2, int(0.2 * len(train)))
        val, train = train[:nva], train[nva:]

        def normal_part(n):
            X, y, m = fl[n]
            a = feature_frame(X, FEATURES).values
            t = X["t"].values
            end = m["t_fail"] - 1.0 if m["t_fail"] is not None else t[-1] - TRIM_END
            return a[(t >= TRIM_START) & (t < end)]

        cols = list(feature_frame(fl[test[0]][0], FEATURES).columns)
        prep = Prep().fit([normal_part(n) for n in train], cols)
        Ztr = [prep(normal_part(n)) for n in train]
        Zva = [prep(normal_part(n)) for n in val]
        Ztr = [z for z in Ztr if len(z) > W]
        t0 = time.time()
        meth = METHODS[name]()
        meth.cols = prep.cols
        meth.fit(Ztr, Zva)
        t_fit = time.time() - t0

        def err(z):
            return sum(r ** 2 for r in meth.residuals(z))

        Eva = np.concatenate([err(z) for z in Zva])
        med = np.median(Eva, 0)
        iqr = np.percentile(Eva, 75, 0) - np.percentile(Eva, 25, 0) + 1e-6

        def scores(E):
            N = (E - med) / iqr
            return causal_ma(N.mean(1)), causal_ma(N.max(1)), N

        va_mean = np.concatenate([scores(err(z))[0] for z in Zva])
        va_max = np.concatenate([scores(err(z))[1] for z in Zva])
        thr = {"mean": float(np.quantile(va_mean, 0.999)), "max": float(np.quantile(va_max, 0.999))}
        t1 = time.time()
        for n in test:
            X, y, m = fl[n]
            z = prep(feature_frame(X, FEATURES).values)
            s_mean, s_max, N = scores(err(z))
            per_flight[n] = dict(kind=m["kind"], t=X["t"].values.astype(np.float32), y=y, s_mean=s_mean.astype(np.float32),
                                 s_max=s_max.astype(np.float32), t_fail=m["t_fail"], t_haz=hazard_time(X, m["t_fail"]),
                                 thr=thr, cols=prep.cols,
                                 attr=_attr(N, X["t"].values, m["t_fail"]))
        fold_info.append(dict(fold=k, fit_s=t_fit, score_s=time.time() - t1, n_feat=len(prep.cols), **meth.info))
        print(f"  [{name}] fold {k}: fit {t_fit:.0f}s, {fold_info[-1]}", flush=True)
    with open(out_path, "wb") as f:
        pickle.dump({"per_flight": per_flight, "folds": fold_info}, f)


def _attr(N, t, t_fail, span=5.0):
    """Arıza başlangıcından sonraki ilk `span` saniyede öznitelik başına ortalama normalize hata."""
    if t_fail is None:
        return None
    sel = (t >= t_fail) & (t < t_fail + span)
    return N[sel].mean(0).astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--features", default="phys", choices=["phys", "all", "phys_pruned", "phys_plus"])
    a = ap.parse_args()
    FEATURES = a.features
    RES = os.path.join(RES, FEATURES)
    os.makedirs(RES, exist_ok=True)
    fl = build_cache()
    folds = make_folds(fl)
    for nm in a.methods:
        p = os.path.join(RES, f"{nm}.pkl")
        if os.path.exists(p) and not a.force:
            print("skip", nm)
            continue
        print("==>", nm, flush=True)
        try:
            run_method(nm, fl, folds, p)
        except Exception as e:  # bir yöntem çökse de diğerleri çalışsın
            import traceback
            traceback.print_exc()
            print("FAILED", nm, e, flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
