#!/bin/bash
# v3: veri kalitesi düzeltmeleri (donmuş sensörler, hava hızı) sonrası tam yeniden koşu
# Mevcut results/*/*.pkl dosyalarını ezerek sıfırdan koşmak için: FORCE=--force bash run_v3.sh
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-$(command -v python3 || command -v python)}"
FORCE_FLAG="${FORCE:-}"
"$PY" -W ignore bench.py $FORCE_FLAG --features phys --methods PCA-SPE SparsePCA KernelPCA NLPCA-AE S-NLPCA PCA-AAE IO-ARX IO-GRU \
  GRU-Forecast GRU-Forecast+PCA LSTM-AE LSTM-AE+PCA USAD USAD+PCA MTAD-GAT MTAD-GAT+PCA GDN GDN+PCA \
  VQRAE VQRAE+PCA TranAD TranAD+PCA TranAD+SPCA GRU-Forecast+SPCA
"$PY" -W ignore bench.py $FORCE_FLAG --features all --methods PCA-SPE GRU-Forecast GRU-Forecast+PCA GDN
"$PY" -W ignore supervised.py --features phys
"$PY" -W ignore supervised.py --features phys --sub spca
for k in engine aileron rudder elevator; do "$PY" -W ignore supervised.py --features phys --holdout_kind "$k"; done
for fs in phys_plus phys_pruned; do
  "$PY" -W ignore bench.py $FORCE_FLAG --features "$fs" --methods PCA-SPE SparsePCA TranAD+PCA
  "$PY" -W ignore supervised.py --features "$fs"
done
for k in engine aileron rudder elevator; do
  "$PY" -W ignore supervised.py --features phys_plus --holdout_kind "$k"
  cp "results/phys_plus/SUP-XGB_holdout-$k.pkl" "results/phys/SUP-XGB-PLUS_holdout-$k.pkl"
done
cp results/phys_plus/SUP-XGB.pkl results/phys/SUP-XGB-PLUS.pkl
for fs in phys phys_plus phys_pruned all; do "$PY" -W ignore evaluate.py --features "$fs" > "results/$fs/eval.txt"; done
"$PY" build_report.py
"$PY" build_readme.py
echo ALL_DONE
