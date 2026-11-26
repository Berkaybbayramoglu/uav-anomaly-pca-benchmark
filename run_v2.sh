#!/bin/bash
cd "$(dirname "$0")"
PY="${PYTHON:-$(command -v python3 || command -v python)} -W ignore"
for fs in phys_pruned phys_plus; do
  $PY bench.py --features $fs --methods PCA-SPE SparsePCA TranAD+PCA
  $PY supervised.py --features $fs
done
$PY bench.py --features phys --methods TranAD+SPCA GRU-Forecast+SPCA
$PY supervised.py --features phys --sub spca
