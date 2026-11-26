#!/bin/bash
# ALFA veri seti (CMU AirLab, CC0) - işlenmiş CSV sürümü (~272 MB zip, açılınca ~850 MB)
set -e
cd "$(dirname "$0")/.."
mkdir -p data && cd data
curl -fL -o README.txt https://ndownloader.figshare.com/files/24098639
curl -fL -o processed.zip https://ndownloader.figshare.com/files/24095870
unzip -q processed.zip && rm processed.zip
echo "Veri hazır: data/processed ($(ls processed | wc -l) uçuş)"
