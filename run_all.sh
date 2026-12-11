#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-$(command -v python3 || command -v python)}"
"$PY" -W ignore bench.py --features phys --methods PCA-SPE SparsePCA KernelPCA NLPCA-AE S-NLPCA PCA-AAE GRU-Forecast GRU-Forecast+PCA LSTM-AE LSTM-AE+PCA USAD USAD+PCA MTAD-GAT MTAD-GAT+PCA GDN GDN+PCA VQRAE VQRAE+PCA TranAD TranAD+PCA
"$PY" -W ignore bench.py --features all --methods PCA-SPE GRU-Forecast GRU-Forecast+PCA GDN MTAD-GAT
