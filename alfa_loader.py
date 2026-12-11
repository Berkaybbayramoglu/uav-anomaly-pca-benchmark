"""ALFA veri setini (processed CSV) uçuş başına tek bir çok-değişkenli zaman serisine dönüştürür.

Her ROS topic'i ortak bir zaman ızgarasına (varsayılan 10 Hz) son-bilinen-değer (asof) ile hizalanır.
Etiket: failure_status-* topic'inin ilk mesajı = arıza başlangıcı.
"""
import glob
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "data", "processed")
SKIP_TOPICS = {"mavlink-from", "diagnostics", "mavros-state", "mavros-time_reference"}
DROP_COL = re.compile(r"(header\.|frame_id|child_frame_id|^%time$)")


def _topic_name(path, flight):
    return os.path.basename(path)[len(flight) + 1:-4]


def load_flight(flight, hz=10.0):
    d = os.path.join(ROOT, flight)
    t0 = pd.read_csv(os.path.join(d, f"{flight}-mavros-imu-data_raw.csv"), usecols=["%time"])["%time"]
    step_ns = int(round(1e9 / hz))
    grid = np.arange(int(t0.iloc[0]), int(t0.iloc[-1]), step_ns, dtype=np.int64)
    out = {"t": (grid - grid[0]) / 1e9}
    fail_t = None
    fail_types = []
    for p in sorted(glob.glob(os.path.join(d, "*.csv"))):
        topic = _topic_name(p, flight)
        if topic.startswith("failure_status"):
            ft = int(pd.read_csv(p)["%time"].iloc[0])
            fail_t = ft if fail_t is None else min(fail_t, ft)
            fail_types.append(topic.split("-")[-1])
            continue
        if topic in SKIP_TOPICS:
            continue
        df = pd.read_csv(p)
        ts = df["%time"].values.astype(np.int64)
        df = df[[c for c in df.columns if not DROP_COL.search(c)]].select_dtypes("number")
        idx = np.searchsorted(ts, grid, side="right") - 1
        valid = idx >= 0
        idx = np.clip(idx, 0, None)
        short = topic.replace("mavros-", "").replace("global_position", "gp").replace("local_position", "lp")
        for c in df.columns:
            v = df[c].values[idx].astype(np.float32)
            v[~valid] = np.nan
            out[f"{short}/{c.replace('field.', '')}"] = v
    X = pd.DataFrame(out)
    X = X.bfill()  # topic'in ilk mesajından önceki kısa boşluk
    y = np.zeros(len(X), dtype=np.int8)
    t_fail = None
    if fail_t is not None:
        t_fail = (fail_t - grid[0]) / 1e9
        y[X["t"].values >= t_fail] = 1
    return X, y, {"flight": flight, "t_fail": t_fail, "fail_types": fail_types}


def list_flights():
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "carbonZ_*")))


def flight_kind(name):
    if "no_failure" in name or "no_ground_truth" in name:
        return "normal"
    for k in ["engine", "elevator", "rudder", "aileron"]:
        if k in name:
            return k
    return "other"


def build_cache(hz=10.0, path=None):
    path = path or os.path.join(HERE, "data", f"alfa_{int(hz)}hz.pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)
    flight_names = list_flights()
    if not flight_names:
        raise FileNotFoundError(
            f"ALFA flight directories not found under '{ROOT}'. "
            "Download the dataset first (e.g. `bash scripts/download_data.sh`)."
        )
    flights = {}
    for f in flight_names:
        X, y, meta = load_flight(f, hz)
        meta["kind"] = flight_kind(f)
        flights[f] = (X, y, meta)
        print(f"{f}: {X.shape}, kind={meta['kind']}, t_fail={meta['t_fail']}")
    # tüm uçuşlarda ortak sütunlar
    common = set.intersection(*(set(X.columns) for X, _, _ in flights.values()))
    cols = [c for c in next(iter(flights.values()))[0].columns if c in common]
    flights = {k: (X[cols], y, m) for k, (X, y, m) in flights.items()}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pd.to_pickle(flights, path)
    return flights


if __name__ == "__main__":
    fl = build_cache()
    X = next(iter(fl.values()))[0]
    print("ortak sütun sayısı:", X.shape[1])
