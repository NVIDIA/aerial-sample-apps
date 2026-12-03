# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# asim-ran client image: toolchain + runtime deps for building the _ran
# module and dt_client and running main.py.  scripts/run.sh builds this
# image automatically when missing.
#
#   docker build -t asim-ran-devel container/
#
# Deliberately excluded (needed by the DT server / asim_em, not by
# asim-ran): ClickHouse, OpenUSD, SUMO, proj/osmium GIS stack, UCX (the
# client's UCX backend is optional; LOCAL_IPC and gRPC cover both
# transports), Nsight, MATLAB tooling.
FROM nvcr.io/nvidia/cuda:12.9.1-devel-ubuntu24.04

ENV PIP_BREAK_SYSTEM_PACKAGES=1

# Apt retry config + security upgrades.
RUN echo 'Acquire::Retries "3";' > /etc/apt/apt.conf.d/80-retries && \
    apt-get update -y && \
    apt-get upgrade -y && \
    rm -rf /var/lib/apt/lists/*

# Build and runtime packages:
#   toolchain      — git, ninja, ccache (gcc/nvcc come with the base image)
#   python         — headers for the pybind11 embed in _ran, pip
#   gRPC/protobuf  — dt_client build (libgrpc++-dev also brings the runtime)
#   zlib1g-dev     — the vendored HDF5 build (deflate filter for h5 dumps)
#   automake/...   — libyaml's autotools build (below)
#   gcc-12         — cuBB 26-1's compiler baseline (12.3.0)
#   libpcap-dev    — nvIPC debug tooling
#   TensorRT       — cuPHY/cuMAC link against nvinfer
RUN apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl \
        git git-lfs ninja-build ccache \
        automake autoconf libtool m4 \
        python3-dev python3-pip python-is-python3 \
        pkg-config libgrpc++-dev libprotobuf-dev \
        protobuf-compiler protobuf-compiler-grpc \
        zlib1g-dev libpcap-dev \
        gcc-12 g++-12 \
        libnvinfer-dev libnvonnxparsers-dev && \
    rm -rf /var/lib/apt/lists/* && \
    update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 100 && \
    update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-12 100 && \
    update-alternatives --install /usr/bin/cc cc /usr/bin/gcc-12 100 && \
    update-alternatives --install /usr/bin/c++ c++ /usr/bin/g++-12 100

# CMake newer than apt's 3.22 (cuPHY requires >= 3.25).
ARG CMAKE_VERSION=3.31.7
RUN case "$(uname -m)" in \
      x86_64) CMAKE_ARCH=x86_64 ;; \
      aarch64) CMAKE_ARCH=aarch64 ;; \
      *) echo "Unsupported architecture: $(uname -m)" >&2; exit 1 ;; \
    esac && \
    curl -fsSL "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}-linux-${CMAKE_ARCH}.sh" -o /tmp/cmake.sh && \
    sh /tmp/cmake.sh --skip-license --prefix=/usr/local && \
    rm /tmp/cmake.sh


# cuBB 26-1 foundation libraries, built from the exact upstream pins its own
# container recipe uses (cuPHY-CP/container/aerial_base_recipe.py).  The OSS
# cuBB tree does not vendor these; it expects them installed system-wide.
# fmtlog.patch is staged from that same tree by scripts/build_image.sh.
COPY fmtlog.patch /tmp/fmtlog.patch
RUN set -e; cd /tmp; \
    build_cmake() { \
        repo="$1"; commit="$2"; dir="$3"; shift 3; \
        git clone -q "$repo" "$dir"; cd "$dir"; git checkout -q "$commit"; \
        cmake -B b -GNinja -DCMAKE_BUILD_TYPE=Release "$@" >/dev/null; \
        cmake --build b >/dev/null; cmake --install b >/dev/null; \
        cd /tmp; rm -rf "$dir"; \
    }; \
    # libyaml 0.2.5 (autotools) \
    git clone -q https://github.com/yaml/libyaml.git && cd libyaml && \
    git checkout -q 2c891fc7a770e8ba2fec34fc6b545c672beb37e6 && \
    ./bootstrap >/dev/null && ./configure >/dev/null && \
    make -j"$(nproc)" >/dev/null && make install >/dev/null && cd /tmp && rm -rf libyaml; \
    # yaml-cpp 0.8.0 \
    build_cmake https://github.com/jbeder/yaml-cpp.git f7320141120f720aecc4c32be25586e7da9eb978 yaml-cpp \
        -DYAML_CPP_BUILD_TESTS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON; \
    # fmt 10.2.1 \
    build_cmake https://github.com/fmtlib/fmt.git e69e5f977d458f2650bb346dadf2ad30c5320281 fmt \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=ON -DFMT_TEST=OFF; \
    # CLI11 2.5.0 \
    build_cmake https://github.com/CLIUtils/CLI11.git 4160d259d961cd393fd8d67590a8c7d210207348 CLI11 \
        -DCLI11_BUILD_TESTS=OFF -DCLI11_BUILD_EXAMPLES=OFF; \
    # gsl-lite 1.0.1 \
    build_cmake https://github.com/gsl-lite/gsl-lite.git 56dab5ce071c4ca17d3e0dbbda9a94bd5a1cbca1 gsl-lite; \
    # eigen 3.4.1 \
    build_cmake https://gitlab.com/libeigen/eigen.git d71c30c47858effcbd39967097a2d99ee48db464 eigen \
        -DEIGEN_BUILD_DOC=OFF -DBUILD_TESTING=OFF; \
    # wise_enum 3.1.0 \
    build_cmake https://github.com/quicknir/wise_enum.git 34ac79f7ea2658a148359ce82508cc9301e31dd3 wise_enum; \
    # tl-expected 1.3.1 \
    build_cmake https://github.com/TartanLlama/expected.git 1770e3559f2f6ea4a5fb4f577ad22aeb30fbd8e4 expected \
        -DBUILD_TESTING=OFF; \
    # NamedType (master pin from the cuBB recipe) \
    build_cmake https://github.com/joboccara/NamedType.git 76668abe09807f92a695ee5e868f9719e888e65f NamedType \
        -DENABLE_TEST=OFF; \
    # fmtlog (patched; headers installed by hand like the cuBB recipe) \
    git clone -q https://github.com/MengRao/fmtlog.git && cd fmtlog && \
    git checkout -q acd521b1a64480354136a745c511358da1ec7dc5 && \
    git apply /tmp/fmtlog.patch && \
    cp fmtlog.h fmtlog-inl.h /usr/local/include/ && \
    cmake -B b -GNinja -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON >/dev/null && \
    cmake --build b >/dev/null && \
    (cmake --install b >/dev/null 2>&1 || cp b/libfmtlog-*.a b/libfmtlog-*.so /usr/local/lib/ 2>/dev/null || true) && \
    ls /usr/local/lib/libfmtlog-static.a >/dev/null && \
    cd /tmp && rm -rf fmtlog /tmp/fmtlog.patch; \
    ldconfig

# NVIDIA MathDx (cuFFTDx) — cuPHY links mathdx::cufftdx.  The cuda12
# variant matches this image's CUDA 12.9 base (cuBB's own container uses
# CUDA 13; this host's driver caps at 12.x).
RUN curl -fsSL -o mathdx.tar.gz https://developer.nvidia.com/downloads/compute/cuFFTDx/redist/cuFFTDx/cuda12/nvidia-mathdx-25.06.1-cuda12.tar.gz && \
    tar xzf mathdx.tar.gz -C /usr/local --strip-components=1 && \
    rm mathdx.tar.gz

# Python dependencies of main.py (cupy, pyarrow, pyyaml), the embedded
# cuphy parameter modules (cuda-python), the dt_client build (pybind11),
# and the test suite (pytest).
RUN pip3 install --no-cache-dir \
        cuda-python==12.9.0 \
        cupy-cuda12x==13.4.1 \
        pyarrow==20.0.0 \
        pyyaml==6.0.2 \
        pybind11==3.0.1 \
        pytest==8.3.5
