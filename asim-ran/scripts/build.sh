#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Build asim-ran inside the asim-ran container and write BUILD_DIR/env.sh.
#
# Runs INSIDE the container (scripts/run.sh calls it before main.py; in a
# manual shell — scripts/shell.sh — call it yourself).  Two builds, both
# under the host-mounted BUILD_DIR so they survive the container:
#   - the native _ran module and its cuBB closure (configure once, then
#     incremental; the first build takes tens of minutes, a no-op check
#     seconds)
#   - the aodt_client python module from the aerial-omniverse-digital-twin
#     checkout at /aodt (skipped once installed)
# Finally the runtime environment (LD_LIBRARY_PATH, PYTHONPATH,
# AODT_HOST_IP) is snapshotted to BUILD_DIR/env.sh:
#   source build/env.sh && python3 main.py ...
#
# Usage (inside the container, in /asim-ran):
#   scripts/build.sh
#   source build/env.sh
set -euo pipefail

RAN_MNT=/asim-ran
AODT_MNT=/aodt
BUILD_DIR="${BUILD_DIR:-build}"          # relative to the repo root
CUDA_ARCH="${CUDA_ARCH:-}"               # default: detected from the GPU
PYTHON_BIN="${PYTHON_BIN:-python3}"
AODT_HOST_IP="${AODT_HOST_IP:-}"         # host IP for the transport negotiation

if [ ! -d "$AODT_MNT/client" ] || [ ! -f "$RAN_MNT/main.py" ]; then
  echo "error: scripts/build.sh runs inside the asim-ran container" >&2
  echo "       (scripts/run.sh or scripts/shell.sh start one)" >&2
  exit 1
fi
if [ -z "$AODT_HOST_IP" ]; then
  echo "[build.sh] warning: AODT_HOST_IP is empty; main.py cannot detect" \
       "same-host (LOCAL_IPC) transport" >&2
fi

cd "$RAN_MNT"
mkdir -p "$BUILD_DIR/logs"
PYSITE="$RAN_MNT/$BUILD_DIR/aodt_client/pysite"

# Native _ran build.
if [ ! -f "$BUILD_DIR/CMakeCache.txt" ]; then
  if [ -z "$CUDA_ARCH" ]; then
    CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)"
  fi
  echo "[build.sh] building _ran (first use, CUDA arch $CUDA_ARCH — this takes a while)..."
  cmake -B "$BUILD_DIR" -GNinja -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    > "$BUILD_DIR/logs/ran_build.log" 2>&1 \
    || { echo "configure failed — see $BUILD_DIR/logs/ran_build.log" >&2; exit 1; }
fi
echo "[build.sh] building _ran (incremental; follow $BUILD_DIR/logs/ran_build.log)..."
cmake --build "$BUILD_DIR" -t _ran >> "$BUILD_DIR/logs/ran_build.log" 2>&1 \
  || { echo "build failed — see $BUILD_DIR/logs/ran_build.log" >&2; exit 1; }

# aodt_client build (skipped when already installed).
if [ ! -d "$PYSITE/aodt_client" ]; then
  echo "[build.sh] building aodt_client (first use; follow $BUILD_DIR/logs/aodt_client_build.log)..."
  cmake -S "$AODT_MNT/client" -B /tmp/dtc -GNinja \
    -DCMAKE_BUILD_TYPE=Release -DPYTHON_INSTALL_DIR="$PYSITE" \
    -DPython3_EXECUTABLE="$(command -v "$PYTHON_BIN")" \
    -Dpybind11_DIR="$("$PYTHON_BIN" -m pybind11 --cmakedir)" \
    > "$BUILD_DIR/logs/aodt_client_build.log" 2>&1 \
    && cmake --build /tmp/dtc >> "$BUILD_DIR/logs/aodt_client_build.log" 2>&1 \
    && cmake --install /tmp/dtc >> "$BUILD_DIR/logs/aodt_client_build.log" 2>&1 \
    || { echo "aodt_client build failed — see $BUILD_DIR/logs/aodt_client_build.log" >&2; exit 1; }
fi

# Runtime environment snapshot.
ldp="$(find "$RAN_MNT/$BUILD_DIR" -name "*.so*" -printf "%h\n" | sort -u | tr '\n' ':')"
{
  echo "# Written by scripts/build.sh — source inside the asim-ran container."
  echo "export LD_LIBRARY_PATH=\"${ldp%:}\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}\""
  echo "export PYTHONPATH=\"$PYSITE:${RAN_MNT}:${RAN_MNT}/${BUILD_DIR}/src_ran_ctrl/bindings\${PYTHONPATH:+:\$PYTHONPATH}\""
  echo "export AODT_HOST_IP=\"$AODT_HOST_IP\""
  echo "export HOME=\"\${HOME:-/tmp}\""
} > "$BUILD_DIR/env.sh"
echo "[build.sh] done — runtime environment in $BUILD_DIR/env.sh"
