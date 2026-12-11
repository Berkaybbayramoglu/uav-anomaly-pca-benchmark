<div align="center">

**[English](README.md) | [Türkçe](README.tr.md)**

# UAV Anomaly PCA Benchmark

### PCA-Family Subspace Methods vs. Deep Time-Series Detectors for UAV Fault Detection, Root Cause Analysis & Early Warning

**Rigorous benchmark of 24 unsupervised detectors (5 official SOTA GitHub repos) + supervised XGBoost & TreeSHAP OR-fusion on 47 real autonomous flights (CMU ALFA dataset) — with zero point-adjustment inflation.**

[![License: MIT](https://img.shields.io/badge/License-MIT-3fb950.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](requirements.txt)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](requirements.txt)
[![Dataset: ALFA](https://img.shields.io/badge/Dataset-ALFA%2047%20Flights%20%28CC0%29-58a6ff.svg)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963)
[![Hybrid AUROC](https://img.shields.io/badge/Hybrid%20AUROC-0.91%20%7C%2025%2F26%20Pre--Hazard-39c5cf.svg)](#final-model-architecture)
[![Interactive Report](https://img.shields.io/badge/Interactive%20Report-report.html-d29922.svg)](report.html)

<br />

<img src="docs/assets/architecture.svg" alt="UAV Anomaly Detection Hybrid Pipeline Architecture" width="100%" />

</div>

---

## Why This Benchmark?

Most multivariate time-series anomaly detection papers report near-perfect F1 scores using **point-adjustment** and uncurated benchmarks that hide real-world sensor failures. When deployed on real fixed-wing UAV telemetry (**CMU AirLab ALFA**, 47 autonomous flights, 392 raw channels), four critical truths emerge:

- **Data curation beats deep architecture hype.** Stripping flight-context channels (`ICC ≈ 1`), target-leaking pilot overrides (`rc-in`), and a **hidden frozen airspeed sensor (`0` in 34/47 flights)** lifts simple `PCA-SPE` AUROC from **0.69 → 0.75** and engine-failure detection from **0/23 → 14/23**.
- **Simple nonlinear subspaces rival heavy SOTA transformers & GNNs.** Under strict 5-fold flight-grouped CV with **no point-adjustment**, **S-NLPCA (0.80 AUROC)** and **NLPCA-AE (0.79)** outperform official implementations of **TranAD (0.78)**, **MTAD-GAT (0.75)**, **GDN (0.71)**, **USAD (0.67)**, and **VQRAE (0.67)**.
- **Supervised models are fast, but blind to unseen faults.** `XGBoost` detects **23/23 (0.9s)** engine failures (AUROC **0.94**), yet drops to **14/36** when tested on held-out unseen fault classes.
- **Hybrid OR-fusion (`XGBoost OR S-NLPCA`) gives the best of both worlds:** **0.91 AUROC**, **23/23 (1.2s)** engine detection, **25/26 pre-hazard warnings** (median **4.0 s** before ≥10 m altitude loss), and **25/36** unseen fault detection — plus **89% root-cause isolation accuracy** with Sparse PCA.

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
      <sub><strong>Pre-Hazard Early Warning Trace</strong> — On engine failure <code>2018-07-30-16-39-00_1_engine_failure</code>, S-NLPCA triggers at +9.5 s (after hazard), while Hybrid OR-fusion warns at <strong>+0.8 s (8.4 s before ≥10 m altitude loss)</strong>.</sub>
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
source .venv/bin/activate                     # Windows PowerShell: .\.venv\Scripts\Activate.ps1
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

# 4. Run unsupervised benchmark (all 24 variants, or pick specific methods)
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

| Stage | AUROC | Engine Detection | Pre-Hazard Warning | ≤5 s Detection |
| --- | :---: | :---: | :---: | :---: |
| 1. Naive baseline: all 124 columns + `PCA-SPE` | 0.69 | 0/23 | 1/26 | 11% |
| 2. Physics curation: context, leakage, frozen sensors removed (`PCA-SPE`) | 0.75 | 14/23 (11.9s) | 6/26 | 17% |
| 3. Best unsupervised detector: `S-NLPCA` | 0.80 | 15/23 (10.7s) | 7/26 | 17% |
| 4. Best deep time-series baseline: `TranAD` (official code) | 0.78 | 3/23 (14.7s) | 1/26 | 8% |
| 5. Supervised early-warning layer: `SUP-XGB` | 0.94 | 23/23 (0.9s) | 24/26 | 78% |
| **6. Final Hybrid: `XGBoost OR S-NLPCA`** | **0.91** | **23/23 (1.2s)** | **25/26** | **69%** |

---

## Final Model Architecture

Two independent layers run in parallel on the **40 curated physical signals** (`Layer 0`) and combine via normalized **OR Fusion** `max(s₁/τ₁, s₂/τ₂) > 1`:

| Layer | Role | Specification | Root Cause Attribution |
| --- | --- | --- | --- |
| **Layer 0 · Curation** | Leakage-free feature cleaning | Fitted per fold on training flights only; removes 261 constant, 7 duplicate, >50%-frozen sensors, flight context (`ICC ≈ 1`), and `rc-in` pilot override; adds roll/pitch tracking errors; trims 5 s / 3 s mode transitions; z-scored (`[-10, 10]`). | — |
| **Layer 1 · S-NLPCA** | Unsupervised novelty detector | Kramer (1991) bottleneck autoencoder (`40 → 128 → 15–16 → 128 → 40`, `tanh`, L1 latent `1e-3` + weight `1e-4`), trained strictly on normal flights. Validation median/IQR normalized squared error + 1 s causal MA. | Per-signal reconstruction error (`83%` LOO fault isolation) |
| **Layer 2 · XGBoost** | Supervised early warning | 400 trees, depth 5, `lr=0.05`, class-balanced. Inputs (296 features: `6×40 + 2×28`): raw signals, 1 s mean, 2 s std, 1 s delta, PCA-SPE squared residuals & 1 s mean, and IO-ARX (`command → response`) residuals & 1 s squared mean. 0.5 s causal MA. | TreeSHAP summed back to the 40 base physical signals (`83%` isolation) |
| **OR Fusion Gate** | Unified alarm & active loop | `max(s₁/τ₁, s₂/τ₂) > 1`. Each threshold τ set at ≤2 FA flights. Alarms fired **only by Layer 1** flag novel fault types for labeling and Layer 2 retraining. | Primary layer in fusion `.pkl`; full per-layer RCA in `S-NLPCA.pkl` & `SUP-XGB.pkl` |

### Supervised & Hybrid Fusion Performance

| Method | Family / Type | AUROC | AUPRC | ≤5 s Det. | Median Delay | Pre-Hazard | Engine | Aileron | Rudder | Elevator | RCA Acc. | Implementation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SUP-XGB | Supervised XGBoost | 0.94 | 0.88 | 78% | 1.0 s | 24/26 | 23/23 (0.9s) | 4/7 (4.7s) | 3/4 (1.5s) | 1/2 (4.0s) | 83% | this work |
| SUP-XGB-SPCA | Supervised XGBoost (Sparse PCA residuals) | 0.94 | 0.87 | 78% | 0.9 s | 24/26 | 23/23 (0.9s) | 2/7 (2.7s) | 3/4 (2.4s) | 1/2 (4.2s) | 81% | this work |
| **ENS_SUP-XGB\|S-NLPCA** | Fusion (OR) | 0.91 | 0.80 | 69% | 1.3 s | 25/26 | 23/23 (1.2s) | 3/7 (11.0s) | 3/4 (0.4s) | 2/2 (6.7s) | 83% | this work |
| ENS_SUP-XGB\|SparsePCA | Fusion (OR) | 0.91 | 0.80 | 69% | 1.4 s | 24/26 | 23/23 (1.2s) | 3/7 (12.5s) | 4/4 (0.4s) | 2/2 (7.7s) | 83% | this work |
| ENS_SUP-XGB\|PCA-SPE | Fusion (OR) | 0.91 | 0.80 | 69% | 1.4 s | 24/26 | 23/23 (1.2s) | 3/7 (12.5s) | 4/4 (0.4s) | 2/2 (7.3s) | 83% | this work |

### Unseen Fault-Type Generalization (Leave-One-Fault-Kind-Out Holdout)

Each row completely removes that fault class from XGBoost's training set and evaluates at ≤2 FA on normal flights + the held-out fault class (the `S-NLPCA Alone` reference column is from the full 47-flight benchmark):

| Held-Out Fault Type | XGBoost (Seen) | XGBoost (Unseen) | S-NLPCA Alone | Hybrid OR (XGB Unseen) |
| --- | :---: | :---: | :---: | :---: |
| Engine | 23/23 (0.9s) | 8/23 (10.7s) | 15/23 (10.7s) | 16/23 (11.1s) |
| Aileron | 4/7 (4.7s) | 3/7 (2.5s) | 2/7 (8.5s) | 3/7 (2.7s) |
| Rudder | 3/4 (1.5s) | 2/4 (1.7s) | 3/4 (0.4s) | 4/4 (0.5s) |
| Elevator | 1/2 (4.0s) | 1/2 (3.9s) | 2/2 (6.7s) | 2/2 (6.8s) |
| **Total (Unseen)** | – | 14/36 | 22/36 | **25/36** |

> **Key takeaway:** Standalone XGBoost collapses on unseen engine failures (`8/23 (10.7s)`), whereas OR-fusion with unsupervised S-NLPCA recovers detection to **`25/36`** overall while keeping **`23/23 (1.2s)`** on known engine failures and **`25/26`** pre-hazard warnings.

---

## Full Unsupervised Benchmark (24 Models)

Physical feature set (`phys`, 40 signals), sorted by point-wise AUROC (no point-adjustment). Event columns evaluated at ≤2 false-alarm flights out of 47 (`detected/total (median delay)`):

| Method | Family / Type | AUROC | AUPRC | ≤5 s Det. | Median Delay | Pre-Hazard | Engine | Aileron | Rudder | Elevator | RCA Acc. | Implementation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **S-NLPCA** | Sparse nonlinear PCA | 0.80 | 0.53 | 17% | 10.0 s | 7/26 | 15/23 (10.7s) | 2/7 (8.5s) | 3/4 (0.4s) | 2/2 (6.7s) | 83% | this work |
| **NLPCA-AE** | Nonlinear PCA (Kramer AE) | 0.79 | 0.53 | 14% | 10.5 s | 7/26 | 15/23 (11.3s) | 2/7 (8.4s) | 3/4 (0.4s) | 2/2 (6.7s) | 83% | this work |
| TranAD | Transformer | 0.78 | 0.46 | 8% | 12.6 s | 1/26 | 3/23 (14.7s) | 1/7 (22.2s) | 3/4 (0.7s) | 2/2 (11.3s) | 86% | imperial-qore/TranAD |
| MTAD-GAT | Graph attention + GRU | 0.75 | 0.44 | 17% | 10.7 s | 5/26 | 14/23 (11.5s) | 1/7 (13.2s) | 3/4 (0.5s) | 2/2 (7.4s) | 86% | ML4ITS/mtad-gat-pytorch |
| LSTM-AE | Reconstruction | 0.75 | 0.42 | 8% | 12.8 s | 1/26 | 6/23 (13.0s) | 1/7 (23.4s) | 3/4 (0.9s) | 0/2 | 86% | this work |
| TranAD+PCA | Transformer · PCA input | 0.75 | 0.46 | 11% | 11.2 s | 5/26 | 13/23 (12.5s) | 1/7 (13.0s) | 3/4 (0.5s) | 2/2 (7.7s) | 69% | imperial-qore/TranAD |
| PCA-SPE | Linear subspace | 0.75 | 0.46 | 17% | 11.1 s | 6/26 | 14/23 (11.9s) | 1/7 (12.8s) | 4/4 (0.4s) | 2/2 (7.3s) | 89% | scikit-learn |
| TranAD+SPCA | Transformer · Sparse PCA input | 0.74 | 0.44 | 8% | 11.5 s | 1/26 | 8/23 (12.3s) | 1/7 (22.1s) | 3/4 (0.5s) | 1/2 (10.3s) | 69% | imperial-qore/TranAD |
| KernelPCA | Kernel subspace | 0.74 | 0.39 | 8% | 6.9 s | 1/26 | 1/23 (12.5s) | 1/7 (22.3s) | 3/4 (1.5s) | 2/2 (9.8s) | 89% | scikit-learn |
| GRU-Forecast | Forecasting (LSTM-NDT style) | 0.74 | 0.43 | 11% | 11.7 s | 3/26 | 10/23 (12.2s) | 1/7 (13.9s) | 3/4 (0.7s) | 2/2 (7.9s) | 89% | this work |
| GRU-Forecast+PCA | Forecasting (LSTM-NDT style) · PCA input | 0.74 | 0.43 | 11% | 11.2 s | 5/26 | 14/23 (12.3s) | 1/7 (22.2s) | 3/4 (0.7s) | 2/2 (8.1s) | 78% | this work |
| SparsePCA | Sparse subspace | 0.73 | 0.44 | 17% | 11.1 s | 6/26 | 13/23 (11.9s) | 1/7 (12.9s) | 4/4 (0.4s) | 2/2 (7.7s) | 89% | scikit-learn |
| GRU-Forecast+SPCA | Forecasting (LSTM-NDT style) · Sparse PCA input | 0.73 | 0.42 | 8% | 11.2 s | 2/26 | 12/23 (11.9s) | 1/7 (22.4s) | 3/4 (0.7s) | 1/2 (12.3s) | 75% | this work |
| PCA-AAE | PCA + adversarial AE | 0.73 | 0.42 | 8% | 11.5 s | 3/26 | 7/23 (12.9s) | 1/7 (13.6s) | 3/4 (0.8s) | 1/2 (6.6s) | 72% | this work |
| MTAD-GAT+PCA | Graph attention + GRU · PCA input | 0.72 | 0.42 | 11% | 11.4 s | 2/26 | 10/23 (12.1s) | 1/7 (22.4s) | 3/4 (0.7s) | 2/2 (7.3s) | 81% | ML4ITS/mtad-gat-pytorch |
| GDN | Learned sensor graph | 0.71 | 0.39 | 8% | 11.8 s | 2/26 | 6/23 (12.8s) | 1/7 (21.9s) | 3/4 (0.6s) | 1/2 (6.7s) | 81% | d-ailin/GDN |
| LSTM-AE+PCA | Reconstruction · PCA input | 0.70 | 0.37 | 8% | 11.4 s | 1/26 | 8/23 (12.8s) | 0/7 | 3/4 (0.8s) | 1/2 (10.3s) | 81% | this work |
| GDN+PCA | Learned sensor graph · PCA input | 0.70 | 0.40 | 8% | 10.3 s | 0/26 | 3/23 (12.9s) | 1/7 (22.6s) | 3/4 (1.4s) | 1/2 (10.5s) | 81% | d-ailin/GDN |
| VQRAE+PCA | Robust variational QRNN · PCA input | 0.68 | 0.31 | 8% | 2.1 s | 1/26 | 0/23 | 0/7 | 3/4 (1.7s) | 1/2 (6.7s) | 81% | tungk/Bi-VQRAE |
| USAD+PCA | Adversarial AE · PCA input | 0.68 | 0.27 | 0% | – | 0/26 | 0/23 | 0/7 | 0/4 | 0/2 | 83% | manigalati/usad |
| USAD | Adversarial AE | 0.67 | 0.25 | 0% | – | 0/26 | 0/23 | 0/7 | 0/4 | 0/2 | 89% | manigalati/usad |
| VQRAE | Robust variational QRNN | 0.67 | 0.24 | 0% | – | 0/26 | 0/23 | 0/7 | 0/4 | 0/2 | 86% | tungk/Bi-VQRAE |
| IO-GRU | Input-output, GRU | 0.62 | 0.29 | 8% | 9.2 s | 1/26 | 2/23 (13.8s) | 1/7 (25.0s) | 3/4 (0.7s) | 2/2 (9.2s) | 78% | this work |
| IO-ARX | Input-output, linear | 0.57 | 0.21 | 8% | 7.2 s | 0/26 | 3/23 (13.6s) | 0/7 | 3/4 (0.6s) | 0/2 | 64% | this work |

> Nonlinear PCA (**S-NLPCA**, **NLPCA-AE**) leads all unsupervised detectors, followed by official **TranAD (0.78)**. All unsupervised methods sit in a tight band and none catches engine failure faster than ~10 s — consistent with recent time-series AD critiques (Sarfraz et al., ICML 2024; Liu & Paparrizos, NeurIPS 2024 TSB-AD).

### Does PCA Preprocessing Help Deep Temporal Models?

| Deep Temporal Model | Raw 40 Signals | +PCA (15–16 comps) | +Sparse PCA | Δ (PCA − Raw) |
| --- | :---: | :---: | :---: | :---: |
| GRU-Forecast | 0.741 | 0.739 | 0.732 | `-0.002` |
| LSTM-AE | 0.749 | 0.704 | – | `-0.045` |
| USAD | 0.671 | 0.683 | – | `+0.012` |
| TranAD | 0.778 | 0.747 | 0.744 | `-0.031` |
| MTAD-GAT | 0.750 | 0.725 | – | `-0.025` |
| GDN | 0.706 | 0.704 | – | `-0.002` |
| VQRAE | 0.665 | 0.685 | – | `+0.020` |

At 40 channels, feeding 15–16 PCA (or Sparse PCA) components into deep temporal models slightly helps only USAD and VQRAE while hurting TranAD, LSTM-AE, and MTAD-GAT. At 200+ channels, dimensionality reduction remains valuable primarily for memory/speed (e.g., MTAD-GAT hit CUDA OOM on 8 GB VRAM with 124 raw columns).

---

## Root Cause Analysis (RCA)

Top-3 most frequently attributed physical signals (in top-5 post-fault attributions; flight count in parentheses):

| Fault Type | S-NLPCA (Reconstruction) | Sparse PCA (89% Acc.) | XGBoost (TreeSHAP) |
| --- | --- | --- | --- |
| Engine | `vfr_hud/throttle` (23)<br>`rc-out/channels2` (22)<br>`nav_info-errors/alt_error` (7) | `vfr_hud/throttle` (23)<br>`rc-out/channels2` (22)<br>`der/roll_err` (7) | `vfr_hud/throttle` (23)<br>`rc-out/channels2` (23)<br>`rc-out/channels4` (22) |
| Aileron | `rc-out/channels4` (5)<br>`rc-out/channels3` (3)<br>`nav_info-errors/alt_error` (3) | `rc-out/channels4` (4)<br>`rc-out/channels3` (4)<br>`der/roll_err` (4) | `rc-out/channels4` (7)<br>`nav_info-errors/alt_error` (6)<br>`imu-data_raw/angular_velocity.x` (6) |
| Elevator | `der/pitch_err` (2)<br>`nav_info-pitch/commanded` (1)<br>`rc-out/channels1` (1) | `der/pitch_err` (2)<br>`nav_info-errors/alt_error` (1)<br>`rc-out/channels1` (1) | `nav_info-errors/alt_error` (2)<br>`rc-out/channels4` (2)<br>`vfr_hud/throttle` (2) |
| Rudder | `rc-out/channels4` (4)<br>`rc-out/channels3` (3)<br>`imu-data/linear_acceleration.y` (3) | `der/roll_err` (4)<br>`rc-out/channels3` (3)<br>`rc-out/channels4` (3) | `rc-out/channels4` (4)<br>`rc-out/channels3` (4)<br>`nav_info-errors/alt_error` (3) |

All three detectors recover the true physical fault chain — e.g., on engine failure, the autopilot saturates throttle (`vfr_hud/throttle`, `rc-out/channels2`) while climb/groundspeed collapse. **Sparse PCA achieves the highest fault-type isolation accuracy (89%)**, making it a strong explainability companion to Layer 1.

---

## Data-Quality Discovery: Version 1 → Version 2

During our ICC context audit, we discovered a major hidden defect in ALFA: **the airspeed sensor is stuck at `0` in 34 out of 47 flights** (active only in July 2018 sessions). Two additional channels were similarly frozen (vertical velocity target in 44/47 flights, one servo channel in 45/47). Version 2 automatically drops any channel frozen (`std < 1e-6`) in >50% of training flights (`FROZEN_FRAC = 0.5`), switches physics-derived velocity features to GPS groundspeed, and re-runs the entire benchmark (v1 archived in `results_v1/`):

| Method | AUROC (v1) | AUROC (v2) | Engine (v1) | Engine (v2) |
| --- | :---: | :---: | :---: | :---: |
| PCA-SPE | 0.80 | 0.75 | 15/23 (9.2s) | 14/23 (11.9s) |
| SparsePCA | 0.80 | 0.73 | 15/23 (8.9s) | 13/23 (11.9s) |
| S-NLPCA | 0.78 | 0.80 | 11/23 (10.5s) | 15/23 (10.7s) |
| NLPCA-AE | 0.77 | 0.79 | 11/23 (9.3s) | 15/23 (11.3s) |
| TranAD | 0.70 | 0.78 | 4/23 (14.1s) | 3/23 (14.7s) |
| TranAD+PCA | 0.77 | 0.75 | 13/23 (12.6s) | 13/23 (12.5s) |
| MTAD-GAT | 0.74 | 0.75 | 11/23 (12.2s) | 14/23 (11.5s) |
| SUP-XGB | 0.94 | 0.94 | 23/23 (0.7s) | 23/23 (0.9s) |

### Feature Reduction Funnel & Curation Ablation

| Raw Numeric | Non-Constant | Deduplicated | Merging `\|r\| > 0.99` | Physical Set (`phys`) | PCA (95% Var.) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **392** | **131** (261 const) | **124** | **77** | **40** (context, leakage, frozen removed) | **15–16** |

| Feature Set | PCA-SPE AUROC | PCA-SPE Engine | XGBoost AUROC | XGBoost ≤5 s |
| --- | :---: | :---: | :---: | :---: |
| All 124 columns (naive) | 0.69 | 0/23 | – | – |
| **Physical set (`phys`, selected)** | 0.75 | 14/23 (11.9s) | 0.94 | 78% |
| Physical + correlation pruning (`\|r\|>0.99`) | 0.70 | 13/23 (12.5s) | 0.88 | 75% |
| Physical + physics-derived (`phys_plus`) | 0.75 | 14/23 (11.7s) | 0.93 | 81% |

- **ALFA dataset split (`alfa_loader.py`):** 47 autonomous flights total — **11 normal/unlabeled** (10 `no_failure` + 1 `no_ground_truth`) and **36 labeled faulty** (23 engine, 7 aileron incl. 1 dual-aileron, 4 rudder incl. 1 mixed `rudder_zero__left_aileron`, 2 elevator). 26 flights reach the ≥10 m altitude-loss hazard state (median ~7 s after engine failure).
- **Precursor audit:** 10 s pre-fault windows are indistinguishable from normal flight across all models (`AUROC 0.40–0.53`), confirming ALFA's abrupt fault injection requires **pre-hazard early warning** rather than pre-fault prediction.

<details>
<summary><strong>Detailed Feature-Set Ablation Table (phys / phys_pruned / phys_plus × detectors)</strong></summary>

<br />

| Feature Set | Method | AUROC | ≤5 s | Pre-Hazard | Engine | Aileron | Rudder |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `phys` | PCA-SPE | 0.75 | 17% | 6/26 | 14/23 (11.9s) | 1/7 (12.8s) | 4/4 (0.4s) |
| `phys` | SparsePCA | 0.73 | 17% | 6/26 | 13/23 (11.9s) | 1/7 (12.9s) | 4/4 (0.4s) |
| `phys` | TranAD+PCA | 0.75 | 11% | 5/26 | 13/23 (12.5s) | 1/7 (13.0s) | 3/4 (0.5s) |
| `phys` | SUP-XGB | 0.94 | 78% | 24/26 | 23/23 (0.9s) | 4/7 (4.7s) | 3/4 (1.5s) |
| `phys` | ENS_SUP-XGB\|SparsePCA | 0.91 | 69% | 24/26 | 23/23 (1.2s) | 3/7 (12.5s) | 4/4 (0.4s) |
| `phys` | ENS_PCA-SPE+TranAD+PCA | 0.76 | 14% | 6/26 | 14/23 (12.0s) | 1/7 (12.8s) | 4/4 (0.4s) |
| `phys_pruned` | PCA-SPE | 0.70 | 11% | 5/26 | 13/23 (12.5s) | 1/7 (13.3s) | 4/4 (0.4s) |
| `phys_pruned` | SparsePCA | 0.69 | 11% | 5/26 | 13/23 (12.5s) | 1/7 (13.4s) | 4/4 (0.4s) |
| `phys_pruned` | TranAD+PCA | 0.71 | 11% | 5/26 | 13/23 (12.0s) | 1/7 (14.4s) | 3/4 (0.5s) |
| `phys_pruned` | SUP-XGB | 0.88 | 75% | 24/26 | 23/23 (1.0s) | 2/7 (10.1s) | 2/4 (1.5s) |
| `phys_pruned` | ENS_SUP-XGB\|SparsePCA | 0.82 | 47% | 20/26 | 22/23 (3.3s) | 1/7 (13.4s) | 4/4 (0.4s) |
| `phys_pruned` | ENS_PCA-SPE+TranAD+PCA | 0.71 | 11% | 5/26 | 13/23 (12.2s) | 1/7 (13.4s) | 4/4 (0.4s) |
| `phys_plus` | PCA-SPE | 0.75 | 17% | 6/26 | 14/23 (11.7s) | 1/7 (12.7s) | 4/4 (0.4s) |
| `phys_plus` | SparsePCA | 0.75 | 14% | 5/26 | 13/23 (11.9s) | 1/7 (6.3s) | 4/4 (0.4s) |
| `phys_plus` | TranAD+PCA | 0.74 | 11% | 5/26 | 13/23 (12.5s) | 1/7 (13.0s) | 4/4 (0.5s) |
| `phys_plus` | SUP-XGB | 0.93 | 81% | 24/26 | 23/23 (0.9s) | 4/7 (4.6s) | 3/4 (1.2s) |
| `phys_plus` | ENS_SUP-XGB\|SparsePCA | 0.91 | 72% | 23/26 | 23/23 (1.1s) | 3/7 (9.1s) | 4/4 (0.4s) |
| `phys_plus` | ENS_PCA-SPE+TranAD+PCA | 0.75 | 11% | 5/26 | 13/23 (12.5s) | 1/7 (12.9s) | 4/4 (0.4s) |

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

| Decision | Rationale & Evidence | Category |
| --- | --- | --- |
| Drop constant & exact-duplicate columns | Eliminating non-informative variables in feature selection [1]; correlation-based redundancy analysis [2]. | Literature |
| Do not prune correlated sensors before PCA | PCA-based monitoring and sensor validation rely on analytical redundancy among correlated sensors [3][4]. Guyon & Elisseeff also note correlated variables are not necessarily redundant [1]. Experiment: pruning dropped PCA-SPE AUROC from 0.75 to 0.70. | Literature + Data |
| Score using Q (SPE) statistic | Residual-based control limits [5]; process monitoring via SPE / T² [4]. | Literature |
| Number of components: 95% cumulative variance | Cumulative variance criterion [6]. Valle et al. propose Variance of Reconstruction Error (VRE) [7]; noted as a limitation. | Literature |
| Remove context signals (position, altitude, pressure, temp, mag) | Flight-data anomaly detection aligns flights by phase/context [8][9][10][11]. ICC [12][13] flags flight-level context (ICC ≈ 1). Experiment: raised PCA-SPE AUROC from 0.69 to 0.75. | Literature + Data |
| Remove heading-dependent signals (world-frame vel, heading, quat) | Body-frame dynamics are standard in flight mechanics [14][15]. Heading wraps at ±180°, causing spurious jumps; selected via frame invariance. | Design Decision |
| Drop frozen sensors (airspeed stuck at 0 in 34/47 flights) | PCA sensor validation treats frozen/stuck channels as a separate fault class [3]. Any channel frozen in >50% of training flights is dropped along with derived channels. | Literature + Data |
| Remove pilot control inputs (`rc-in`) and mode channels | Target leakage from post-event features [16]: safety pilot intervenes after fault injection, implicitly encoding the fault label. | Literature |
| Tracking-error features (cmd − meas) & IO-ARX residuals | Analytical redundancy & residual generation [17][18][19]; input-output RLS residual detection on ALFA [20]. | Literature |
| Energy rate & coordinated-turn error (`phys_plus`) | Total Energy Control System (TECS) [21]; energy-metric aviation anomaly detection [22]; coordinated turn r = g·tanφ/V [14][15]. Experiment: negligible PCA-SPE change (0.746→0.753), slight XGBoost drop (0.940→0.934). Excluded. | Literature + Data |
| Trim mode transitions (first 5 s, last 3 s) | Multimode monitoring models modes & transitions separately [23][24][25][26]. Chosen because normal-flight score peaks appear in the first 2–3 s and final instant. | Design Decision |
| "Hazard state" = ≥10 m altitude loss | Loss-of-control (LOC) literature defines unsafe envelopes [27][28] via attitude/aerodynamics; no standard UAV altitude-loss threshold was found. | Design Decision |
| Flight-grouped 5-fold cross-validation | Blocked/grouped cross-validation for temporally & hierarchically dependent data [29][30]. | Literature |
| No point-adjustment; event-level fixed-FA metrics | Point-adjustment inflates scores [31]; benchmark critique [32]; VUS [33]; event-based evaluation [34]. Fixed-FA delay parallels Average Run Length. | Literature |
| Precursor test (10 s before fault onset) | Searching for pre-event precursors in aviation safety [35]; VAR-based aviation anomaly detection [36]. | Literature |
| Supervised + novelty detector hybrid with OR fusion | Novelty detection [37]; combining labeled anomalies with unsupervised models [38]; open-set recognition [39]; semi-supervised aviation DL [40]. | Design Decision |
| XGBoost, TreeSHAP, Sparse PCA | [41][42][43]; sparse subspace learning for UAV flight-data anomaly localization [44]. | Literature |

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
├── bench.py                    # Feature sets, curation & 29 unsupervised variants (24 benchmarked)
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

1. Guyon, I., Elisseeff, A. (2003). An Introduction to Variable and Feature Selection. *JMLR* 3:1157–1182. jmlr.org/papers/v3/guyon03a.html
2. Hall, M. A. (1999). Correlation-based Feature Selection for Machine Learning. PhD thesis, Univ. of Waikato.
3. Dunia, R., Qin, S. J., Edgar, T. F., McAvoy, T. J. (1996). Identification of faulty sensors using principal component analysis. *AIChE J.* 42(10):2797–2812. doi:10.1002/aic.690421011
4. Qin, S. J. (2003). Statistical process monitoring: basics and beyond. *J. Chemometrics* 17(8–9):480–502. doi:10.1002/cem.800
5. Jackson, J. E., Mudholkar, G. S. (1979). Control Procedures for Residuals Associated With Principal Component Analysis. *Technometrics* 21(3):341–349. doi:10.1080/00401706.1979.10489779
6. Jolliffe, I. T. (2002). *Principal Component Analysis*, 2nd ed. Springer. doi:10.1007/b98835
7. Valle, S., Li, W., Qin, S. J. (1999). Selection of the Number of Principal Components. *Ind. Eng. Chem. Res.* 38(11):4389–4401. doi:10.1021/ie990110i
8. Li, L., Das, S., Hansman, R. J., Palacios, R., Srivastava, A. N. (2015). Analysis of Flight Data Using Clustering Techniques for Detecting Abnormal Operations. *J. Aerosp. Inf. Syst.* 12(9):587–598. doi:10.2514/1.I010329
9. Das, S., Matthews, B. L., Srivastava, A. N., Oza, N. C. (2010). Multiple kernel learning for heterogeneous anomaly detection. *KDD '10*, 47–56. doi:10.1145/1835804.1835813
10. Basora, L., Olive, X., Dubot, T. (2019). Recent Advances in Anomaly Detection Methods Applied to Aviation. *Aerospace* 6(11):117. doi:10.3390/aerospace6110117
11. Matthews, B. et al. (2013). Discovering Anomalous Aviation Safety Events Using Scalable Data Mining Algorithms. *J. Aerosp. Inf. Syst.* 10(10):467–475. doi:10.2514/1.I010080
12. Shrout, P. E., Fleiss, J. L. (1979). Intraclass correlations: uses in assessing rater reliability. *Psychol. Bull.* 86(2):420–428. doi:10.1037/0033-2909.86.2.420
13. Koo, T. K., Li, M. Y. (2016). A Guideline of Selecting and Reporting Intraclass Correlation Coefficients. *J. Chiropr. Med.* 15(2):155–163. doi:10.1016/j.jcm.2016.02.012
14. Beard, R. W., McLain, T. W. (2012). *Small Unmanned Aircraft: Theory and Practice*. Princeton Univ. Press. doi:10.1515/9781400840601
15. Stevens, B. L., Lewis, F. L., Johnson, E. N. (2015). *Aircraft Control and Simulation*, 3rd ed. Wiley. doi:10.1002/9781119174882
16. Kaufman, S., Rosset, S., Perlich, C., Stitelman, O. (2012). Leakage in data mining: formulation, detection, and avoidance. *ACM TKDD* 6(4):15. doi:10.1145/2382577.2382579
17. Chow, E. Y., Willsky, A. S. (1984). Analytical redundancy and the design of robust failure detection systems. *IEEE TAC* 29(7):603–614. doi:10.1109/TAC.1984.1103593
18. Frank, P. M. (1990). Fault diagnosis in dynamic systems using analytical and knowledge-based redundancy. *Automatica* 26(3):459–474. doi:10.1016/0005-1098(90)90018-D
19. Isermann, R. (2006). *Fault-Diagnosis Systems*. Springer. doi:10.1007/3-540-30368-5
20. Keipour, A., Mousaei, M., Scherer, S. (2019). Automatic Real-time Anomaly Detection for Autonomous Aerial Vehicles. *ICRA 2019*, 5679–5685. doi:10.1109/ICRA.2019.8794286
21. Lambregts, A. A. (1983). Vertical flight path and speed control autopilot design using total energy principles. AIAA 83-2239. doi:10.2514/6.1983-2239
22. Puranik, T. G., Mavris, D. N. (2018). Anomaly Detection in General-Aviation Operations Using Energy Metrics and Flight-Data Records. *J. Aerosp. Inf. Syst.* 15(1):22–36. doi:10.2514/1.I010582
23. Zhao, S. J., Zhang, J., Xu, Y. M. (2004). Monitoring of Processes with Multiple Operating Modes through Multiple PCA Models. *Ind. Eng. Chem. Res.* 43(22):7025–7035. doi:10.1021/ie0497893
24. Ge, Z., Song, Z. (2009). Multimode process monitoring based on Bayesian method. *J. Chemometrics* 23(12):636–650. doi:10.1002/cem.1262
25. Sun, J., Ellerbroek, J., Hoekstra, J. (2017). Flight Extraction and Phase Identification for Large ADS-B Datasets. *J. Aerosp. Inf. Syst.* 14(10):566–572. doi:10.2514/1.I010520
26. Melnyk, I. et al. (2016). Semi-Markov switching vector autoregressive model-based anomaly detection in aviation systems. *KDD '16*. doi:10.1145/2939672.2939789
27. Wilborn, J. E., Foster, J. V. (2004). Defining Commercial Transport Loss-of-Control: A Quantitative Approach. AIAA 2004-4811. doi:10.2514/6.2004-4811
28. Belcastro, C. M., Foster, J. V. (2010). Aircraft Loss-of-Control Accident Analysis. AIAA 2010-8004. doi:10.2514/6.2010-8004
29. Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40(8):913–929. doi:10.1111/ecog.02881
30. Bergmeir, C., Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Inf. Sci.* 191:192–213. doi:10.1016/j.ins.2011.12.028
31. Kim, S., Choi, K., Choi, H.-S., Lee, B., Yoon, S. (2022). Towards a Rigorous Evaluation of Time-Series Anomaly Detection. *AAAI* 36(7):7194–7201. doi:10.1609/aaai.v36i7.20680
32. Wu, R., Keogh, E. J. (2021). Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress. *IEEE TKDE*. doi:10.1109/TKDE.2021.3112126
33. Paparrizos, J. et al. (2022). Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection. *PVLDB* 15(11):2774–2787. doi:10.14778/3551793.3551830
34. Hundman, K. et al. (2018). Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding. *KDD '18*, 387–395. doi:10.1145/3219819.3219845
35. Janakiraman, V. M. (2018). Explaining Aviation Safety Incidents Using Deep Temporal Multiple Instance Learning. *KDD '18*, 406–415. doi:10.1145/3219819.3219871
36. Melnyk, I., Matthews, B., Valizadegan, H., Banerjee, A., Oza, N. (2016). Vector Autoregressive Model-Based Anomaly Detection in Aviation Systems. *J. Aerosp. Inf. Syst.* 13(4):161–173. doi:10.2514/1.I010394
37. Pimentel, M. A. F., Clifton, D. A., Clifton, L., Tarassenko, L. (2014). A review of novelty detection. *Signal Processing* 99:215–249. doi:10.1016/j.sigpro.2013.12.026
38. Görnitz, N., Kloft, M., Rieck, K., Brefeld, U. (2013). Toward Supervised Anomaly Detection. *JAIR* 46:235–262. doi:10.1613/jair.3623
39. Scheirer, W. J., Rocha, A., Sapkota, A., Boult, T. E. (2013). Toward Open Set Recognition. *IEEE TPAMI* 35(7):1757–1772. doi:10.1109/TPAMI.2012.256
40. Memarzadeh, M., Akbari Asanjan, A., Matthews, B. (2022). Robust and Explainable Semi-Supervised Deep Learning Model for Anomaly Detection in Aviation. *Aerospace* 9(8):437. doi:10.3390/aerospace9080437
41. Chen, T., Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*, 785–794. doi:10.1145/2939672.2939785
42. Lundberg, S. M. et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nat. Mach. Intell.* 2(1):56–67. doi:10.1038/s42256-019-0138-9
43. Zou, H., Hastie, T., Tibshirani, R. (2006). Sparse Principal Component Analysis. *JCGS* 15(2):265–286. doi:10.1198/106186006X113430
44. He, Y., Peng, Y., Wang, S., Liu, D., Leong, P. H. W. (2018). A Structured Sparse Subspace Learning Algorithm for Anomaly Detection in UAV Flight Data. *IEEE TIM* 67(1):90–100. doi:10.1109/TIM.2017.2754698
45. Keipour, A., Mousaei, M., Scherer, S. (2021). ALFA: A dataset for UAV fault and anomaly detection. *IJRR* 40(2–3):515–520. doi:10.1177/0278364920966642
46. Kramer, M. A. (1991). Nonlinear principal component analysis using autoassociative neural networks. *AIChE J.* 37(2):233–243.

**Compared baseline papers:** TranAD (Tuli et al., VLDB 2022), USAD (Audibert et al., KDD 2020), MTAD-GAT (Zhao et al., ICDM 2020), GDN (Deng & Hooi, AAAI 2021), VQRAE (Kieu et al., ICDE 2022), LSTM-NDT (Hundman et al., KDD 2018 [34]), Kernel PCA (Hoffmann, Pattern Recognition 2007), PCA-AAE (Ali & Almisbahi, Electronics 2025).

</details>

### Citation

If this benchmark or curation pipeline helps your work, please cite it (or click **"Cite this repository"** in GitHub's sidebar):

```bibtex
@software{bayramoglu2026uav_anomaly_pca_benchmark,
  author  = {Bayramoğlu, Berkay},
  title   = {UAV Anomaly PCA Benchmark: PCA-Family Subspace Methods vs. Deep Time-Series Detectors on ALFA},
  year    = {2026},
  url     = {https://github.com/Berkaybbayramoglu/uav-anomaly-pca-benchmark},
  license = {MIT}
}
```

### License & Attribution

- **Code & Benchmark Pipeline:** Released under the [MIT License](LICENSE).
- **ALFA Dataset:** CMU AirLab, [CC0 (Public Domain)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963) [45].
- **Upstream Official Models:** `TranAD`, `GDN`, `mtad-gat-pytorch`, `Bi-VQRAE`, and `usad` remain under their respective upstream licenses and are fetched on demand via `scripts/setup_repos.sh`.

---

<div align="center">
<sub><strong>Keywords:</strong> UAV anomaly detection · fixed-wing drone fault detection · ALFA dataset benchmark · PCA · Sparse PCA · Nonlinear PCA (NLPCA) · TranAD · GDN · MTAD-GAT · USAD · VQRAE · XGBoost · TreeSHAP · root cause analysis · early warning · multivariate time-series anomaly detection</sub>
</div>
