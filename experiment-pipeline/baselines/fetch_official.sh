#!/usr/bin/env bash
# 比較手法の公式の実装を external/ に取ってくる（external/ は git に入れない。
# どちらもライセンスの記載がないので、このリポジトリには再配布しない）。
#   EPB / S-EPB: Wallinger et al. の S-EPB 補足資料 https://osf.io/t4h6j （Code/Python）
#   CUBu:        https://github.com/AlexTelea/CUBu （著者 Telea のアカウント）
# 取得後に sha256 を確かめる。値が違ったら止まる。
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p external/sepb_osf/code
declare -A OSF=(
  [abstractBundling.py]=578bh [epb.py]=w36cr [experiments.py]=axyv8 [main.py]=j8bkd
  [reader.py]=awqpf [sepb.py]=2h4uj [straight.py]=2xwj9 [requirements.txt]=ek56t
)
for f in "${!OSF[@]}"; do
  [ -f "external/sepb_osf/code/$f" ] || curl -sfL -m 120 -o "external/sepb_osf/code/$f" "https://osf.io/download/${OSF[$f]}/"
done
(cd external/sepb_osf && sha256sum -c - <<'SUM'
75b80c6bac159a335dbb703af81457e3122740fdc7d2ba5faba0baf616b88f8e  code/abstractBundling.py
afbf4d7cc515a78743dc8c8d3dedc656ad100f9fb599b0b33f18dfd89a364783  code/epb.py
5980ee3209ebfd053b0d87ea45e17d49b82ac2adecbd313583f1bf9535744543  code/experiments.py
f6ff9d634c7949fade607611b4bd7def0489bbd24c303ac189ec1c7663c31c6d  code/main.py
20a1c05039e8d9ab21ed81d7fcaf41c484dd9fccbc41459a2cb47017f250aac9  code/reader.py
ed1c144052a88c424614ff980d825e9471eb64ff38102225cb9028f710b4948a  code/sepb.py
7d97967cd2cd16b851341c9c45873568e08a2a60ae97ae98bc560a28a787ed3a  code/straight.py
SUM
)
if [ ! -d external/cubu/.git ]; then
  git clone -q https://github.com/AlexTelea/CUBu.git external/cubu
fi
git -C external/cubu checkout -q 6b7a073f9709c65e085069e46146c4b784d6ac88
echo "ok"
