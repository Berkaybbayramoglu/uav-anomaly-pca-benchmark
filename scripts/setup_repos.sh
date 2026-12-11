#!/bin/bash
# Karşılaştırmada kullanılan resmî yöntem depolarını sabit commit'lerinde indirir ve uyumluluk yamalarını uygular.
set -e
cd "$(dirname "$0")/.."
mkdir -p repos && cd repos
clone() { [ -d "$1" ] || git clone -q "https://github.com/$2" "$1"; git -C "$1" checkout -q "$3"; }
clone TranAD            imperial-qore/TranAD          7ffb98d
clone GDN               d-ailin/GDN                   9853899
clone mtad-gat-pytorch  ML4ITS/mtad-gat-pytorch       a371941
clone Bi-VQRAE          tungk/Bi-VQRAE                bf92964
clone usad              manigalati/usad               e25af45
git -C GDN    apply --check ../../patches/GDN.patch    2>/dev/null && git -C GDN    apply ../../patches/GDN.patch    || echo "GDN yaması zaten uygulanmış olabilir"
git -C TranAD apply --check ../../patches/TranAD.patch 2>/dev/null && git -C TranAD apply ../../patches/TranAD.patch || echo "TranAD yaması zaten uygulanmış olabilir"
echo "Hazır: $(ls)"
