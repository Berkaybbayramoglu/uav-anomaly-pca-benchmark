#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-$(command -v python3 || command -v python)}"
for fs in phys_pruned phys_plus; do
  "$PY" -W ignore bench.py --features "$fs" --methods PCA-SPE SparsePCA TranAD+PCA
  "$PY" -W ignore supervised.py --features "$fs"
done
"$PY" -W ignore bench.py --features phys --methods TranAD+SPCA GRU-Forecast+SPCA
"$PY" -W ignore supervised.py --features phys --sub spca
