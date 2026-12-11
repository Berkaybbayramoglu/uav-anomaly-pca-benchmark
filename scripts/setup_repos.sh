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
apply_patch() {
  if git -C "$1" apply --reverse --check "../../patches/$2" 2>/dev/null; then
    echo "$1 yaması zaten uygulanmış"
  else
    git -C "$1" apply "../../patches/$2"
  fi
}
apply_patch GDN    GDN.patch
apply_patch TranAD TranAD.patch
echo "Hazır: $(ls)"
