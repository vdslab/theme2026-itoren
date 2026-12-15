#!/usr/bin/env bash
# 公式 CUBu を Docker（CUDA 11.8）でビルドし、実行ファイルと共有ライブラリを external/cubu_bin に取り出す。
# 実行は WSL の Ubuntu で直接行う（baselines/cubu_official.py）。先に bash baselines/fetch_official.sh。
set -euo pipefail
cd "$(dirname "$0")/../.."
docker build -f baselines/cubu_official/Dockerfile -t cubu-official:6b7a073 .
mkdir -p external/cubu_bin
MSYS_NO_PATHCONV=1 docker run --rm -v "$(cygpath -w "$PWD/external/cubu_bin" 2>/dev/null || echo "$PWD/external/cubu_bin"):/out" \
  --entrypoint bash cubu-official:6b7a073 -c '
    cp /usr/local/bin/cubu_batch /out/; mkdir -p /out/lib
    ldd /usr/local/bin/cubu_batch | awk "/=>/{print \$3}" \
      | grep -v -E "/(libc|libm|libpthread|libdl|librt|libstdc\+\+|libgcc_s|ld-linux)[.-]" \
      | while read f; do cp -L "$f" /out/lib/; done'
echo "ok: external/cubu_bin"
