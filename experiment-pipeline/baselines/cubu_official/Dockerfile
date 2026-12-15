# 公式 CUBu をビルドして動かす環境。公式のコードは CUDA の texture reference を使うので、
# それが削除される前の CUDA 11.8 を使う（GCC 11 の Ubuntu 22.04）。
# ビルド: docker build -f baselines/cubu_official/Dockerfile -t cubu-official:6b7a073 .
#        （experiment-pipeline で。先に bash baselines/fetch_official.sh で external/cubu を取得）
FROM nvidia/cuda:11.8.0-devel-ubuntu22.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        git ca-certificates libglew-dev freeglut3-dev libglu1-mesa-dev && rm -rf /var/lib/apt/lists/*
# helper_cuda.h, helper_timer.h など（CUDA 11.8 版のサンプルの共通ヘッダ）
RUN git clone -q --depth 1 -b v11.8 https://github.com/NVIDIA/cuda-samples.git /opt/cuda-samples
COPY external/cubu /src/cubu
COPY baselines/cubu_official/cubu_batch.cpp /src/cubu/cubu_batch.cpp
WORKDIR /src/cubu
# 公式の Makefile と同じフラグ。GPU の世代だけ RTX 3060 Ti（sm_86）にする（公式は sm_30。CUDA 11.8 は sm_30 に非対応）
RUN set -e; INC="-I. -Iinclude -m64 -O2 -I/usr/local/cuda/include -I/opt/cuda-samples/Common -DPLATFORM_LINUX"; \
    for f in gdrawing cpubundling sparsematrix polyline utils cubu_batch; do g++ -c $INC -o $f.o $f.cpp; done; \
    nvcc -ccbin g++ -c $INC -use_fast_math -gencode=arch=compute_86,code=sm_86 --maxrregcount 50 -o gpubundling.o gpubundling.cu; \
    g++ -o /usr/local/bin/cubu_batch cubu_batch.o gdrawing.o cpubundling.o gpubundling.o sparsematrix.o polyline.o utils.o \
        -L/usr/local/cuda/lib64 -lcudart -lGL -lGLU -lglut -lGLEW -lstdc++
ENTRYPOINT ["cubu_batch"]
