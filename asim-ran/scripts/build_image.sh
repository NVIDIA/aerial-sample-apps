#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Build the asim-ran image from container/Dockerfile.
#
# Usage:
#   scripts/build_image.sh            # builds asim-ran-devel
#   IMAGE=my-tag scripts/build_image.sh
set -euo pipefail

RAN_DIR="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-asim-ran-devel}"

# Stage the fmtlog patch from the cuBB tree (single source of truth there).
cp "$RAN_DIR/external/aerial-cuda-accelerated-ran/cuPHY-CP/container/patches/fmtlog.patch" \
   "$RAN_DIR/container/fmtlog.patch"

echo "[build_image.sh] building $IMAGE from container/Dockerfile"
exec docker build -t "$IMAGE" "$RAN_DIR/container"
