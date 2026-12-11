# UAV Flight Telemetry Anomaly Detection, Root Cause Analysis, and Early Warning

[Türkçe](README.md) | **English**

[![Dataset](https://img.shields.io/badge/Dataset-ALFA%20%28CC0%29-2f7a4a.svg)](https://kilthub.cmu.edu/articles/dataset/ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963)
[![Python](https://img.shields.io/badge/Python-3.10%2B-1d5c86.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](requirements.txt)
[![Report](https://img.shields.io/badge/Interactive%20Report-report.html-a96300.svg)](report.html)

A systematic benchmark on the **ALFA** fixed-wing UAV dataset (CMU AirLab, 47 autonomous flights) comparing PCA-family subspace methods (**PCA, Sparse PCA, Kernel PCA, NLPCA, S-NLPCA, PCA-AAE**), physics-structured input-output models (**IO-ARX, IO-GRU**), deep multivariate time-series anomaly detectors (**LSTM-AE, GRU-Forecast, USAD, TranAD, MTAD-GAT, GDN, VQRAE**), and a supervised **XGBoost + TreeSHAP** early-warning layer—evaluated under the exact same data curation, 5-fold flight-grouped split, and metrics. Five deep baselines (`TranAD`, `GDN`, `MTAD-GAT`, `VQRAE`, `USAD`) are run using the authors' official GitHub implementations at pinned commits. Every data preparation and experimental decision is backed by literature references below.

> This README contains all results from the interactive [`report.html`](report.html) report (Turkish UI with interactive SVG charts). Precomputed results (`results/`, `report.html`) are included in the repository; both `README.md` and `README_ENG.md` are generated programmatically via `python build_readme.py`.

## Key Findings

- **Final hybrid model: XGBoost OR S-NLPCA (`ENS_SUP-XGB|S-NLPCA`).** AUROC **0.92**. Engine failures detected **23/23 (1.2s)**. Pre-hazard warning rate (before ≥10 m altitude loss) **25/26** (median **4.0 s** lead time).
- **Resilience to unseen fault types.** When an entire fault class is held out from training, XGBoost alone detects **14/36** faults, whereas OR-fusion with unsupervised S-NLPCA raises detection to **25/36**.
- **Data curation delivers the largest gain.** Removing context signals, target-leaking pilot inputs (`rc-in`), and frozen sensors raises PCA-SPE AUROC from **0.69** to **0.75** and engine detection from **0/23** to **14/23**. The strongest unsupervised model is **S-NLPCA (0.80)**.
- **Root cause analysis (RCA).** Sparse PCA achieves the highest fault-type isolation accuracy (**89%**), while S-NLPCA and XGBoost TreeSHAP reach **83%**.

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

| Stage | AUROC | Engine Fault Detection | Pre-Hazard Warning | Detection Within 5 s |
|---|---|---|---|---|
| 1. Baseline: all 124 columns + PCA-SPE | 0.69 | 0/23 | 1/26 | 11% |
| 2. Data curation: context, leakage, frozen sensors removed (PCA-SPE) | 0.75 | 14/23 (11.9s) | 6/26 | 17% |
| 3. Best unsupervised model: S-NLPCA | 0.80 | 15/23 (10.7s) | 7/26 | 17% |
| 4. Best deep time-series model: TranAD (official code) | 0.78 | 3/23 (14.7s) | 1/26 | 8% |
| 5. Supervised XGBoost layer | 0.94 | 23/23 (0.9s) | 24/26 | 78% |
| **6. Final: XGBoost OR S-NLPCA** | 0.92 | 23/23 (1.2s) | 25/26 | 69% |

- **Unsupervised side:** improved from 0.69 to 0.80. Most of the gain comes from data curation; changing the detector architecture contributes far less.
- **Supervised layer:** boosted engine-failure detection from 0/23 to 23/23 (0.9s), bringing median detection delay below 1 s.
- **OR Fusion:** trades a modest speed drop on known faults (detection within 5 s: 78% → 69%) for major gains on unseen fault types (14/36 → 25/36) and pre-hazard warnings (25/26).
- **Best choices by scenario:** use XGBoost when labeled fault data exist, S-NLPCA or NLPCA-AE when fully unsupervised, and Sparse PCA when root-cause interpretability is critical (89% fault-type isolation accuracy).

## What Changed in Version 2

While validating context signals with ICC (Intraclass Correlation Coefficient), a critical data-quality issue surfaced: **the airspeed sensor outputs a constant 0 in 34 out of 47 flights** and only functions during the July 2018 sessions. A frozen-sensor audit uncovered two additional stuck channels: vertical-velocity target frozen in 44/47 flights and one servo channel frozen in 45/47 flights. Version 1 retained these signals, and its physics-derived features were also distorted by the zero airspeed readings.

Fixes applied in Version 2:

- Any channel frozen (`std < 1e-6`) in more than 50% of training flights is dropped automatically (`FROZEN_FRAC = 0.5`).
- Signals derived from the broken airspeed sensor (airspeed error, vertical-velocity target) and the flight-specific commanded airspeed (ICC ≈ 1) were removed.
- Physics-derived features (`phys_plus`) now use GPS groundspeed (`vfr_hud/groundspeed`).
- All experiments were re-run from scratch. Version 1 results are archived in `results_v1/` for comparison.

| Method | AUROC · v1 | AUROC · v2 | Engine · v1 | Engine · v2 |
|---|---|---|---|---|
| PCA-SPE | 0.80 | 0.75 | 15/23 (9.2s) | 14/23 (11.9s) |
| SparsePCA | 0.80 | 0.73 | 15/23 (8.9s) | 13/23 (11.9s) |
| S-NLPCA | 0.78 | 0.80 | 11/23 (10.5s) | 15/23 (10.7s) |
| NLPCA-AE | 0.77 | 0.79 | 11/23 (9.3s) | 15/23 (11.3s) |
| TranAD | 0.70 | 0.78 | 4/23 (14.1s) | 3/23 (14.7s) |
| TranAD+PCA | 0.77 | 0.75 | 13/23 (12.6s) | 13/23 (12.5s) |
| MTAD-GAT | 0.74 | 0.75 | 11/23 (12.2s) | 14/23 (11.5s) |
| SUP-XGB | 0.94 | 0.94 | 23/23 (0.7s) | 23/23 (0.9s) |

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
    K1 -- "s₁ / thr₁" --> F{"max(s₁, s₂)<br/>OR"}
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

| Method | Type | AUROC | AUPRC | ≤5 s Det. | Median Delay | Pre-Hazard Warning | Engine | Aileron | Rudder | Elevator | RCA: Fault Isolation Acc. | Code |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SUP-XGB | Supervised XGBoost | 0.94 | 0.88 | 78% | 1.0 s | 24/26 | 23/23 (0.9s) | 4/7 (4.7s) | 3/4 (1.5s) | 1/2 (4.0s) | 83% | this work |
| SUP-XGB-SPCA | Supervised XGBoost (Sparse PCA residuals) | 0.94 | 0.87 | 78% | 0.9 s | 24/26 | 23/23 (0.9s) | 2/7 (2.7s) | 3/4 (2.4s) | 1/2 (4.2s) | 81% | this work |
| **ENS_SUP-XGB\|S-NLPCA** | Fusion (OR) | 0.92 | 0.80 | 69% | 1.3 s | 25/26 | 23/23 (1.2s) | 3/7 (11.0s) | 3/4 (0.4s) | 2/2 (6.7s) | 83% | this work |
| ENS_SUP-XGB\|SparsePCA | Fusion (OR) | 0.91 | 0.80 | 69% | 1.4 s | 24/26 | 23/23 (1.2s) | 3/7 (12.5s) | 4/4 (0.4s) | 2/2 (7.7s) | 83% | this work |
| ENS_SUP-XGB\|PCA-SPE | Fusion (OR) | 0.91 | 0.80 | 69% | 1.4 s | 24/26 | 23/23 (1.2s) | 3/7 (12.5s) | 4/4 (0.4s) | 2/2 (7.3s) | 83% | this work |

On known faults, fusion is slightly slower than standalone XGBoost because the false-alarm budget is split across two detectors; however, it improves pre-hazard warnings (25/26). The decisive advantage appears on **unseen fault classes**:

| Tested Fault Type | XGBoost (seen in training) | XGBoost (unseen / holdout) | S-NLPCA alone | Fusion (XGBoost unseen) |
|---|---|---|---|---|
| Engine | 23/23 (0.9s) | 8/23 (10.7s) | 15/23 (10.7s) | 16/23 (11.1s) |
| Aileron | 4/7 (4.7s) | 3/7 (2.5s) | 2/7 (8.5s) | 3/7 (2.7s) |
| Rudder | 3/4 (1.5s) | 2/4 (1.7s) | 3/4 (0.4s) | 4/4 (0.5s) |
| Elevator | 1/2 (4.0s) | 1/2 (3.9s) | 2/2 (6.7s) | 2/2 (6.8s) |
| **Total** | – | 14/36 | 22/36 | **25/36** |

In each row, that entire fault class was excluded from training and evaluated only against normal flights and the held-out fault class. The S-NLPCA column reflects the full 47-flight benchmark. Aileron faults remain challenging because the autopilot compensates for the roll disturbance within a few seconds in several flights.

**Case study flight** (`2018-07-30-16-39-00_1_engine_failure`, engine failure): fault onset at 0 s, hazard state (≥10 m altitude loss) at 9.2 s. S-NLPCA triggered at 9.5 s (after hazard), XGBoost at 0.6 s, and OR fusion at 0.8 s—**8.4 s before the hazard state**.

## Design Decisions & Literature Grounding

Category column: **Literature** is directly grounded in published work. **Literature + Data** is grounded in literature and verified experimentally here. **Design Decision** has no direct literature prescription; related work and rationale are provided. Bracketed numbers refer to [References](#references--license).

| Decision | Rationale & Evidence | Category |
|---|---|---|
| Drop constant and exact-duplicate columns | Eliminating non-informative variables in feature selection [1]; correlation-based redundancy analysis [2]. | Literature |
| Do not prune correlated sensors before PCA | PCA-based monitoring and sensor validation rely on analytical redundancy among correlated sensors: a faulty sensor is detected by reconstructing it from the others [3][4]. Guyon & Elisseeff also note that correlated variables are not necessarily redundant [1]. Experiment: pruning dropped PCA-SPE AUROC from 0.75 to 0.70. | Literature + Data |
| Score using Q (SPE) statistic | Residual-based control limits [5]; process monitoring via SPE / T² [4]. | Literature |
| Number of components: 95% cumulative variance | Cumulative variance criterion [6]. Valle et al. consider this criterion subjective and propose Variance of Reconstruction Error (VRE) [7]; noted as a limitation. | Literature |
| Remove context signals (position, altitude level, pressure, temperature, magnetometer) | In flight-data anomaly detection, flights are aligned and compared by phase or context [8][9][10][11]. Intraclass Correlation Coefficient (ICC) [12][13] was used to detect flight-level context: ICC ≈ 1 for position, pressure, temperature, and target coordinates. Using ICC for this purpose was not found in the literature. Experiment: raised PCA-SPE AUROC from 0.69 to 0.75. | Literature + Data |
| Remove heading-dependent signals (world-frame velocities, heading, quaternion) | Expressing flight dynamics in the body frame is standard in flight mechanics [14][15]. Heading wraps at ±180°, causing spurious jumps. Because these signals vary continuously within a flight, their ICC is low; selection was motivated by frame invariance rather than ICC. | Design Decision |
| Drop frozen sensors (airspeed stuck at 0 in 34/47 flights) | PCA-based sensor validation treats frozen/stuck and disconnected sensors as a distinct fault class [3]. Rule: any signal frozen in >50% of training flights is dropped along with signals derived from it. The 50% threshold is a design decision. | Literature + Data |
| Remove pilot control inputs (`rc-in`) and mode channels | Target leakage from features encoding post-event information [16]. Because the safety pilot intervenes after fault injection, these channels implicitly leak the fault label. | Literature |
| Tracking-error features (commanded − measured) and IO-ARX residuals | Analytical redundancy and residual generation [17][18][19]; input-output RLS residual-based detection on ALFA [20]. | Literature |
| Energy rate and coordinated-turn error (`phys_plus`) | Total Energy Control System (TECS) [21]; energy-metric aviation anomaly detection [22]; coordinated turn relation r = g·tanφ/V [14][15]. Experiment: negligible change for PCA-SPE (AUROC 0.746 → 0.753), slight drop for XGBoost (0.940 → 0.934). Excluded from final model. | Literature + Data |
| Trim mode transitions (first 5 s, last 3 s) | Multimode process monitoring models modes and transitions separately [23][24]; flight phase identification [25]; switching VAR models [26]. No published source specifies a fixed trim duration; chosen because normal-flight score peaks occur in the first 2–3 s and at the very end. | Design Decision |
| "Hazard state" = ≥10 m altitude loss | Loss-of-control (LOC) literature defines unsafe envelopes quantitatively [27][28] based on attitude and aerodynamics rather than altitude. No published UAV altitude-loss threshold was found. | Design Decision |
| Flight-grouped cross-validation | Blocked/grouped cross-validation for data with temporal/hierarchical dependence [29][30]. | Literature |
| No point-adjustment; event-level evaluation | Point-adjustment inflates scores [31]; benchmark critique [32]; VUS [33]; event-based evaluation [34]. The "delay at fixed false-alarm budget" framing is close to Average Run Length in change-point detection, while this specific definition is ours. | Literature |
| Precursor test (10 s before fault onset) | Searching for precursors prior to adverse aviation events [35]; VAR-based aviation anomaly detection [36]. | Literature |
| Supervised + novelty detector hybrid with OR fusion | Novelty detection [37]; combining labeled anomalies with unsupervised detection [38]; open-set recognition [39]; explainable semi-supervised deep learning in aviation [40]. No source specifically prescribing OR fusion in UAV/aviation was found; chosen for simplicity. | Design Decision |
| XGBoost, TreeSHAP, Sparse PCA | [41][42][43]; sparse subspace learning for UAV flight-data anomaly localization [44]. | Literature |

## Dataset

**ALFA** [45] (CMU AirLab, Carbon-Z fixed-wing UAV, CC0 license): 47 autonomous flights with real in-flight fault injections and ground-truth onset timestamps from ROS `failure_status-*` topics. Data originate from 36 ROS topics aligned to a uniform 10 Hz grid; many columns are mutually derived state/sensor channels.

- **Normal / unlabeled (11 flights):** 10 `no_failure` flights + 1 `no_ground_truth` flight without a `failure_status` topic (treated as normal by `alfa_loader.py`).
- **Labeled faulty (36 flights):** 23 engine, 7 aileron (including 1 dual-aileron flight), 4 rudder (including 1 combined `rudder_zero__left_aileron` flight), and 2 elevator failures.

## Exploratory Data Analysis

Feature reduction funnel:

| Raw Numeric Columns | Non-Constant | Deduplicated | Merging \|r\| > 0.99 Groups | Physical Set (`phys`) | PCA Components (95% Var.) |
|---|---|---|---|---|---|
| 392 | 131 (261 constant) | 124 | 77 | 40 (context, leakage, frozen removed) | 15–16 |

Across all 124 deduplicated columns, 95% variance is captured by 35 PCA components and 99% by 53 components.

### Findings

- **Context signals:** roughly half of the 124 signals vary across flights independently of faults (GPS position, altitude level, pressure, temperature, magnetometer, heading). ICC identifies flight-level context (position, pressure, temperature, target coordinates; ICC ≈ 1) but cannot capture heading-dependent signals (AUROC separating manual context selection: 0.602).
- **Frozen sensors:** airspeed reads 0 in 34/47 flights; vertical-velocity target is frozen in 44/47; one servo channel is frozen in 45/47. Keeping them causes session shifts to masquerade as faults.
- **Mode transitions:** peak anomaly scores in normal flights consistently occur within the first 2–3 s or at the final instant (autonomous mode entry/exit).
- **Hazard timing:** ≥10 m altitude loss occurs 3.3–17 s after engine failure (median ~7 s); 26 flights reach this hazard state (all 23 engine failures, 2 elevator, 1 aileron).
- **No precursors:** the 10 s window preceding fault onset is indistinguishable from normal flight across all models (AUROC 0.40–0.53), as expected for abrupt fault injections in ALFA.

### Feature Curation Ablation

| Feature Set | PCA-SPE AUROC | PCA-SPE Engine Detection | XGBoost AUROC | XGBoost ≤5 s Det. |
|---|---|---|---|---|
| All 124 columns (naive) | 0.69 | 0/23 | – | – |
| **Physical set (selected)** | 0.75 | 14/23 (11.9s) | 0.94 | 78% |
| Physical + correlation pruning | 0.70 | 13/23 (12.5s) | 0.88 | 75% |
| Physical + physics-derived | 0.75 | 14/23 (11.7s) | 0.93 | 81% |

XGBoost was not run on the naive 124-column set (`all`). Engine detection is evaluated at ≤2 false-alarm flights. MTAD-GAT ran out of memory (CUDA OOM) on an 8 GB GPU with 124 columns because its feature-attention layer scales quadratically with channel count.

Detailed breakdown (feature set × detector × fusion):

| Feature Set | Method | AUROC | ≤5 s Det. | Pre-Hazard Warning | Engine | Aileron | Rudder |
|---|---|---|---|---|---|---|---|
| phys | PCA-SPE | 0.75 | 17% | 6/26 | 14/23 (11.9s) | 1/7 (12.8s) | 4/4 (0.4s) |
| phys | SparsePCA | 0.73 | 17% | 6/26 | 13/23 (11.9s) | 1/7 (12.9s) | 4/4 (0.4s) |
| phys | TranAD+PCA | 0.75 | 11% | 5/26 | 13/23 (12.5s) | 1/7 (13.0s) | 3/4 (0.5s) |
| phys | SUP-XGB | 0.94 | 78% | 24/26 | 23/23 (0.9s) | 4/7 (4.7s) | 3/4 (1.5s) |
| phys | ENS_SUP-XGB\|SparsePCA | 0.91 | 69% | 24/26 | 23/23 (1.2s) | 3/7 (12.5s) | 4/4 (0.4s) |
| phys | ENS_PCA-SPE+TranAD+PCA | 0.76 | 14% | 6/26 | 14/23 (12.0s) | 1/7 (12.8s) | 4/4 (0.4s) |
| phys_pruned | PCA-SPE | 0.70 | 11% | 5/26 | 13/23 (12.5s) | 1/7 (13.3s) | 4/4 (0.4s) |
| phys_pruned | SparsePCA | 0.69 | 11% | 5/26 | 13/23 (12.5s) | 1/7 (13.4s) | 4/4 (0.4s) |
| phys_pruned | TranAD+PCA | 0.71 | 11% | 5/26 | 13/23 (12.0s) | 1/7 (14.4s) | 3/4 (0.5s) |
| phys_pruned | SUP-XGB | 0.88 | 75% | 24/26 | 23/23 (1.0s) | 2/7 (10.1s) | 2/4 (1.5s) |
| phys_pruned | ENS_SUP-XGB\|SparsePCA | 0.82 | 47% | 20/26 | 22/23 (3.3s) | 1/7 (13.4s) | 4/4 (0.4s) |
| phys_pruned | ENS_PCA-SPE+TranAD+PCA | 0.71 | 11% | 5/26 | 13/23 (12.2s) | 1/7 (13.4s) | 4/4 (0.4s) |
| phys_plus | PCA-SPE | 0.75 | 17% | 6/26 | 14/23 (11.7s) | 1/7 (12.7s) | 4/4 (0.4s) |
| phys_plus | SparsePCA | 0.75 | 14% | 5/26 | 13/23 (11.9s) | 1/7 (6.3s) | 4/4 (0.4s) |
| phys_plus | TranAD+PCA | 0.74 | 11% | 5/26 | 13/23 (12.5s) | 1/7 (13.0s) | 4/4 (0.5s) |
| phys_plus | SUP-XGB | 0.93 | 81% | 24/26 | 23/23 (0.9s) | 4/7 (4.6s) | 3/4 (1.2s) |
| phys_plus | ENS_SUP-XGB\|SparsePCA | 0.91 | 72% | 23/26 | 23/23 (1.1s) | 3/7 (9.1s) | 4/4 (0.4s) |
| phys_plus | ENS_PCA-SPE+TranAD+PCA | 0.75 | 11% | 5/26 | 13/23 (12.5s) | 1/7 (12.9s) | 4/4 (0.4s) |

## Experimental Protocol

- **Split:** 5-fold flight-grouped cross-validation with fault types balanced across folds [29]. No flight ever appears in both training and test splits.
- **Training:** normal flights plus pre-fault segments of faulty flights (up to `t_fail − 1 s`). 20% of training flights are held out as validation (early stopping, median/IQR scaling, threshold estimation).
- **Unified scoring:** every detector outputs signed residuals in the original z-scored feature space. Per-channel squared errors are normalized by validation median and IQR, averaged across channels, and passed through a 1 s causal moving average.
- **Metrics:** point-wise AUROC and AUPRC (**no point-adjustment**). Event-level metrics are evaluated at a fixed budget of ≤2 false-alarm flights across all 47 flights: detection rate within 5 s, median delay, and pre-hazard warning rate.
- **Root cause analysis:** leave-one-out (LOO) nearest-centroid cosine classification of fault types from the mean per-channel attribution vector over the first 5 s post-fault, plus top-5 physical channel hit rate.

## Unsupervised Detector Benchmark

Physical feature set (`phys`), sorted by AUROC. Event columns are reported at ≤2 false-alarm flights; per-fault columns show `detected/total (median delay)`.

| Method | Type | AUROC | AUPRC | ≤5 s Det. | Median Delay | Pre-Hazard Warning | Engine | Aileron | Rudder | Elevator | RCA: Fault Isolation Acc. | Code |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **S-NLPCA** | Sparse nonlinear PCA | 0.80 | 0.53 | 17% | 10.0 s | 7/26 | 15/23 (10.7s) | 2/7 (8.5s) | 3/4 (0.4s) | 2/2 (6.7s) | 83% | this work |
| **NLPCA-AE** | Nonlinear PCA (Kramer AE) | 0.79 | 0.53 | 14% | 10.5 s | 7/26 | 15/23 (11.3s) | 2/7 (8.4s) | 3/4 (0.4s) | 2/2 (6.7s) | 83% | this work |
| TranAD | Transformer | 0.78 | 0.47 | 8% | 12.6 s | 1/26 | 3/23 (14.7s) | 1/7 (22.2s) | 3/4 (0.7s) | 2/2 (11.3s) | 86% | imperial-qore/TranAD |
| MTAD-GAT | Graph attention + GRU | 0.75 | 0.44 | 17% | 10.7 s | 5/26 | 14/23 (11.5s) | 1/7 (13.2s) | 3/4 (0.5s) | 2/2 (7.4s) | 86% | ML4ITS/mtad-gat-pytorch |
| LSTM-AE | Reconstruction | 0.75 | 0.42 | 8% | 12.8 s | 1/26 | 6/23 (13.0s) | 1/7 (23.4s) | 3/4 (0.9s) | 0/2 | 86% | this work |
| TranAD+PCA | Transformer · PCA input | 0.75 | 0.46 | 11% | 11.2 s | 5/26 | 13/23 (12.5s) | 1/7 (13.0s) | 3/4 (0.5s) | 2/2 (7.7s) | 69% | imperial-qore/TranAD |
| PCA-SPE | Linear subspace | 0.75 | 0.46 | 17% | 11.1 s | 6/26 | 14/23 (11.9s) | 1/7 (12.8s) | 4/4 (0.4s) | 2/2 (7.3s) | 89% | scikit-learn |
| TranAD+SPCA | Transformer · Sparse PCA input | 0.74 | 0.44 | 8% | 11.5 s | 1/26 | 8/23 (12.3s) | 1/7 (22.1s) | 3/4 (0.5s) | 1/2 (10.3s) | 69% | imperial-qore/TranAD |
| KernelPCA | Kernel subspace | 0.74 | 0.39 | 8% | 6.9 s | 1/26 | 1/23 (12.5s) | 1/7 (22.3s) | 3/4 (1.5s) | 2/2 (9.8s) | 89% | scikit-learn |
| GRU-Forecast | Forecasting (LSTM-NDT style) | 0.74 | 0.42 | 11% | 11.7 s | 3/26 | 10/23 (12.2s) | 1/7 (13.9s) | 3/4 (0.7s) | 2/2 (7.9s) | 89% | this work |
| GRU-Forecast+PCA | Forecasting (LSTM-NDT style) · PCA input | 0.74 | 0.43 | 11% | 11.2 s | 5/26 | 14/23 (12.3s) | 1/7 (22.2s) | 3/4 (0.7s) | 2/2 (8.1s) | 78% | this work |
| SparsePCA | Sparse subspace | 0.73 | 0.44 | 17% | 11.1 s | 6/26 | 13/23 (11.9s) | 1/7 (12.9s) | 4/4 (0.4s) | 2/2 (7.7s) | 89% | scikit-learn |
| GRU-Forecast+SPCA | Forecasting (LSTM-NDT style) · Sparse PCA input | 0.73 | 0.42 | 8% | 11.2 s | 2/26 | 12/23 (11.9s) | 1/7 (22.4s) | 3/4 (0.7s) | 1/2 (12.3s) | 75% | this work |
| PCA-AAE | PCA + adversarial AE | 0.73 | 0.42 | 8% | 11.5 s | 3/26 | 7/23 (12.9s) | 1/7 (13.6s) | 3/4 (0.8s) | 1/2 (6.6s) | 72% | this work |
| MTAD-GAT+PCA | Graph attention + GRU · PCA input | 0.72 | 0.42 | 11% | 11.4 s | 2/26 | 10/23 (12.1s) | 1/7 (22.4s) | 3/4 (0.7s) | 2/2 (7.3s) | 81% | ML4ITS/mtad-gat-pytorch |
| GDN | Learned sensor graph | 0.71 | 0.40 | 8% | 11.8 s | 2/26 | 6/23 (12.8s) | 1/7 (21.9s) | 3/4 (0.6s) | 1/2 (6.7s) | 81% | d-ailin/GDN |
| LSTM-AE+PCA | Reconstruction · PCA input | 0.70 | 0.37 | 8% | 11.4 s | 1/26 | 8/23 (12.8s) | 0/7 | 3/4 (0.8s) | 1/2 (10.3s) | 81% | this work |
| GDN+PCA | Learned sensor graph · PCA input | 0.70 | 0.40 | 8% | 10.3 s | 0/26 | 3/23 (12.9s) | 1/7 (22.6s) | 3/4 (1.4s) | 1/2 (10.5s) | 81% | d-ailin/GDN |
| VQRAE+PCA | Robust variational QRNN · PCA input | 0.69 | 0.31 | 8% | 2.1 s | 1/26 | 0/23 | 0/7 | 3/4 (1.7s) | 1/2 (6.7s) | 81% | tungk/Bi-VQRAE |
| USAD+PCA | Adversarial AE · PCA input | 0.68 | 0.27 | 0% | – | 0/26 | 0/23 | 0/7 | 0/4 | 0/2 | 83% | manigalati/usad |
| USAD | Adversarial AE | 0.67 | 0.25 | 0% | – | 0/26 | 0/23 | 0/7 | 0/4 | 0/2 | 89% | manigalati/usad |
| VQRAE | Robust variational QRNN | 0.67 | 0.24 | 0% | – | 0/26 | 0/23 | 0/7 | 0/4 | 0/2 | 86% | tungk/Bi-VQRAE |
| IO-GRU | Input-output, GRU | 0.62 | 0.29 | 8% | 9.2 s | 1/26 | 2/23 (13.8s) | 1/7 (25.0s) | 3/4 (0.7s) | 2/2 (9.2s) | 78% | this work |
| IO-ARX | Input-output, linear | 0.57 | 0.21 | 8% | 7.2 s | 0/26 | 3/23 (13.6s) | 0/7 | 3/4 (0.6s) | 0/2 | 64% | this work |

Nonlinear PCA (**NLPCA-AE** and its sparse variant **S-NLPCA**) ranked first, followed by **TranAD (0.78)**. All unsupervised detectors cluster within a narrow band and none detects engine failures earlier than ~10 s. This aligns with recent benchmark critiques showing that well-evaluated simple methods rival complex deep models (Sarfraz et al., ICML 2024, *"Quo Vadis, Unsupervised Time Series Anomaly Detection?"*; Liu & Paparrizos, NeurIPS 2024, *TSB-AD*).

- **S-NLPCA:** no published anomaly-detection paper named "S-NLPCA" was found; implemented here as Kramer's NLPCA [46] with L1 sparsity penalties. Sparsity did not materially alter accuracy compared to NLPCA-AE.
- **PCA-AAE:** official code for Ali & Almisbahi (Electronics 2025) is unavailable; our implementation following the paper scored below PCA-SPE.
- **VQRAE:** run via the official repo using its pure-PyTorch path (replacing the CuPy QRNN kernel), yielding weak performance on this dataset.

### PCA as Input to Deep Temporal Models

| Model | Raw 40 Signals | PCA Input (15–16 comps) | Sparse PCA Input | Diff (PCA − Raw) |
|---|---|---|---|---|
| GRU-Forecast | 0.741 | 0.739 | 0.732 | -0.002 |
| LSTM-AE | 0.749 | 0.704 | – | -0.045 |
| USAD | 0.671 | 0.683 | – | +0.012 |
| TranAD | 0.778 | 0.747 | 0.744 | -0.031 |
| MTAD-GAT | 0.750 | 0.725 | – | -0.025 |
| GDN | 0.706 | 0.704 | – | -0.002 |
| VQRAE | 0.665 | 0.685 | – | +0.020 |

On the cleaned v2 data, PCA preprocessing slightly improves only USAD and VQRAE while degrading TranAD, LSTM-AE, and MTAD-GAT. Sparse PCA input performs similarly to standard PCA. At this 40-channel scale, dimensionality reduction before deep models provides no accuracy benefit—though it may still be required for memory/speed at 200+ channels.

## Root Cause Analysis

Top-3 signals most frequently appearing in the top-5 attributions per fault type (flight count in parentheses):

| Fault Type | S-NLPCA | Sparse PCA | XGBoost (TreeSHAP) |
|---|---|---|---|
| Engine | `vfr_hud/throttle` (23)<br>`rc-out/channels2` (21)<br>`nav_info-errors/alt_error` (6) | `vfr_hud/throttle` (23)<br>`rc-out/channels2` (22)<br>`rc-out/channels3` (5) | `vfr_hud/throttle` (23)<br>`rc-out/channels2` (23)<br>`nav_info-errors/alt_error` (19) |
| Aileron | `rc-out/channels4` (5)<br>`rc-out/channels3` (3)<br>`nav_info-errors/xtrack_error` (2) | `rc-out/channels4` (4)<br>`rc-out/channels3` (4)<br>`der/roll_err` (4) | `rc-out/channels4` (7)<br>`nav_info-errors/alt_error` (6)<br>`rc-out/channels3` (5) |
| Elevator | `der/pitch_err` (2)<br>`nav_info-pitch/commanded` (1)<br>`rc-out/channels1` (1) | `der/pitch_err` (2)<br>`nav_info-errors/alt_error` (1)<br>`rc-out/channels1` (1) | `nav_info-errors/alt_error` (2)<br>`rc-out/channels4` (2)<br>`vfr_hud/throttle` (2) |
| Rudder | `rc-out/channels4` (4)<br>`rc-out/channels3` (3)<br>`imu-data/linear_acceleration.y` (3) | `der/roll_err` (4)<br>`rc-out/channels3` (3)<br>`rc-out/channels4` (3) | `rc-out/channels4` (4)<br>`rc-out/channels3` (4)<br>`nav_info-errors/alt_error` (3) |

For engine failures, all three methods uncover the same physical chain: the engine cuts out, the autopilot commands maximum throttle (`vfr_hud/throttle`, throttle servo `rc-out/channels2`), yet the aircraft fails to accelerate and vertical/altitude error grows. For control-surface faults, attributions point to the corresponding servo channels and tracking errors. Sparse PCA achieves the highest fault-type isolation accuracy (**89%**) over S-NLPCA (**83%**); if explainability is paramount, Sparse PCA can be paired alongside Layer 1.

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
  .venv\Scripts\Activate.ps1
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

1. Guyon, I., Elisseeff, A. (2003). An Introduction to Variable and Feature Selection. *JMLR* 3:1157–1182. jmlr.org/papers/v3/guyon03a.html
2. Hall, M. A. (1999). Correlation-based Feature Selection for Machine Learning. PhD thesis, Univ. of Waikato.
3. Dunia, R., Qin, S. J., Edgar, T. F., McAvoy, T. J. (1996). Identification of faulty sensors using principal component analysis. *AIChE J.* 42(10):2797–2812. doi:10.1002/aic.690421011
4. Qin, S. J. (2003). Statistical process monitoring: basics and beyond. *J. Chemometrics* 17(8–9):480–502. doi:10.1002/cem.800
5. Jackson, J. E., Mudholkar, G. S. (1979). Control Procedures for Residuals Associated With Principal Component Analysis. *Technometrics* 21(3):341–349. doi:10.1080/00401706.1979.10489779
6. Jolliffe, I. T. (2002). *Principal Component Analysis*, 2nd ed.. Springer. doi:10.1007/b98835
7. Valle, S., Li, W., Qin, S. J. (1999). Selection of the Number of Principal Components. *Ind. Eng. Chem. Res.* 38(11):4389–4401. doi:10.1021/ie990110i
8. Li, L., Das, S., Hansman, R. J., Palacios, R., Srivastava, A. N. (2015). Analysis of Flight Data Using Clustering Techniques for Detecting Abnormal Operations. *J. Aerosp. Inf. Syst.* 12(9):587–598. doi:10.2514/1.I010329
9. Das, S., Matthews, B. L., Srivastava, A. N., Oza, N. C. (2010). Multiple kernel learning for heterogeneous anomaly detection. *KDD '10*, 47–56. doi:10.1145/1835804.1835813
10. Basora, L., Olive, X., Dubot, T. (2019). Recent Advances in Anomaly Detection Methods Applied to Aviation. *Aerospace* 6(11):117. doi:10.3390/aerospace6110117
11. Matthews, B. et al. (2013). Discovering Anomalous Aviation Safety Events Using Scalable Data Mining Algorithms. *J. Aerosp. Inf. Syst.* 10(10):467–475. doi:10.2514/1.I010080
12. Shrout, P. E., Fleiss, J. L. (1979). Intraclass correlations: uses in assessing rater reliability. *Psychol. Bull.* 86(2):420–428. doi:10.1037/0033-2909.86.2.420
13. Koo, T. K., Li, M. Y. (2016). A Guideline of Selecting and Reporting Intraclass Correlation Coefficients. *J. Chiropr. Med.* 15(2):155–163. doi:10.1016/j.jcm.2016.02.012
14. Beard, R. W., McLain, T. W. (2012). *Small Unmanned Aircraft: Theory and Practice*. Princeton Univ. Press. doi:10.1515/9781400840601
15. Stevens, B. L., Lewis, F. L., Johnson, E. N. (2015). *Aircraft Control and Simulation*, 3rd ed.. Wiley. doi:10.1002/9781119174882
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

Compared methods: TranAD (Tuli et al., VLDB 2022), USAD (Audibert et al., KDD 2020), MTAD-GAT (Zhao et al., ICDM 2020), GDN (Deng & Hooi, AAAI 2021), VQRAE (Kieu et al., ICDE 2022), LSTM-NDT (Hundman et al., KDD 2018 [34]), Kernel PCA (Hoffmann, Pattern Recognition 2007), PCA-AAE (Ali & Almisbahi, Electronics 2025).
