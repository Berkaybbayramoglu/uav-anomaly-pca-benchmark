#!/bin/bash
# ALFA veri seti (CMU AirLab, CC0) - işlenmiş CSV sürümü (~272 MB zip, açılınca ~850 MB)
set -e
cd "$(dirname "$0")/.."
if [ -d "data/processed" ] && [ "$(ls -A data/processed 2>/dev/null | wc -l)" -gt 0 ]; then
  echo "Veri zaten mevcut: data/processed ($(ls data/processed | wc -l) uçuş)"
  exit 0
fi
mkdir -p data && cd data
curl -fL -o README.txt https://ndownloader.figshare.com/files/24098639
curl -fL -o processed.zip https://ndownloader.figshare.com/files/24095870
unzip -q processed.zip && rm processed.zip
echo "Veri hazır: data/processed ($(ls processed | wc -l) uçuş)"
