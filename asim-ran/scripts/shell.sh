#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Open an interactive shell in the long-lived asim-ran container.
#
# Starts the container if it is not running (same image, mounts, GPU and
# network as scripts/run.sh with KEEP_CONTAINER=1) and enters it as the
# host user, in /asim-ran.  Nothing is built or run.  Inside, build with
# scripts/build.sh and load the runtime environment with
# `source build/env.sh` (sourced automatically when it already exists).
#
# Usage:
#   GPU=0 scripts/shell.sh
#   # inside the container:
#   scripts/build.sh && source build/env.sh
#   python3 main.py --scenario ... --config_ran ... --server_address ...
set -euo pipefail

RAN_DIR="$(cd "$(dirname "$0")/.." && pwd)"

# Defaults match scripts/run.sh; every value can be overridden from the
# environment.
GPU="${GPU:-}"                           # host GPU index; REQUIRED
DEVEL_IMAGE="${DEVEL_IMAGE:-asim-ran-devel}"
CONTAINER="${CONTAINER:-asim-ran-dev}"   # long-lived container name
NETWORK="${NETWORK:-host}"
AODT_DIR="${AODT_DIR:-$RAN_DIR/external/aerial-omniverse-digital-twin}"
BUILD_DIR="${BUILD_DIR:-build}"
CUDA_ARCH="${CUDA_ARCH:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
AODT_HOST_IP="${AODT_HOST_IP:-$(ip route get 8.8.8.8 2>/dev/null | grep -oP 'src \K\S+' || true)}"

UIDGID="$(id -u):$(id -g)"
RAN_MNT=/asim-ran
AODT_MNT=/aodt

if docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
  actual_gpu="$(docker inspect "$CONTAINER" --format \
    '{{range .HostConfig.DeviceRequests}}{{range .DeviceIDs}}{{.}}{{end}}{{end}}')"
  if [ -n "$GPU" ] && [ "$actual_gpu" != "$GPU" ]; then
    echo "error: container $CONTAINER is bound to GPU '$actual_gpu', but GPU=$GPU" >&2
    echo "       was requested.  Remove it first: docker rm -f $CONTAINER" >&2
    exit 1
  fi
else
  if [ -z "$GPU" ]; then
    echo "error: set GPU=<host gpu index> (the DT server GPU recommended)" >&2
    exit 1
  fi
  if [ ! -d "$AODT_DIR/client" ]; then
    echo "error: aerial-omniverse-digital-twin not found at $AODT_DIR" >&2
    exit 1
  fi
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  cmd=(docker run -d
    --name "$CONTAINER"
    --gpus "\"device=$GPU\""
    --network "$NETWORK"
    --ipc=host
    --pid=host
    -e NVIDIA_DRIVER_CAPABILITIES=all
    -e HOME=/tmp
    -v "$RAN_DIR:$RAN_MNT"
    -v "$AODT_DIR:$AODT_MNT"
    --entrypoint sleep
    "$DEVEL_IMAGE" infinity)
  echo "[shell.sh] ${cmd[*]}"
  "${cmd[@]}" >/dev/null
fi

# Interactive shell.  The same variables scripts/build.sh reads are
# forwarded, so `scripts/build.sh` inside works without further setup.
echo "[shell.sh] entering $CONTAINER in $RAN_MNT"
exec docker exec -it -u "$UIDGID" -w "$RAN_MNT" \
  -e HOME=/tmp -e PYTHON_BIN="$PYTHON_BIN" -e BUILD_DIR="$BUILD_DIR" \
  -e CUDA_ARCH="$CUDA_ARCH" -e AODT_HOST_IP="$AODT_HOST_IP" \
  "$CONTAINER" bash -c "
    if [ -f '$BUILD_DIR/env.sh' ]; then
      source '$BUILD_DIR/env.sh'
      echo '[shell.sh] sourced $BUILD_DIR/env.sh'
    else
      echo '[shell.sh] nothing built yet — run: scripts/build.sh && source $BUILD_DIR/env.sh'
    fi
    exec bash"
