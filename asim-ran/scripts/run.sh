#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Set up the runtime environment and run asim-ran against a DT server.
#
# Runs main.py inside an asim-ran container (image built by
# scripts/build_image.sh).  By default the container exists only for the
# duration of the run and is removed afterwards (success or failure);
# pass KEEP_CONTAINER=1 to keep a long-lived container for faster
# iteration.  Only the asim-ran and aerial-omniverse-digital-twin checkouts
# are mounted — nothing else from the host is used.
#
# Prerequisites:
#   - the asim-ran image (scripts/build_image.sh)
#   - a running DT server (e.g. the aerial-omniverse-digital-twin worker
#     stack); using the same physical GPU is recommended (zero-copy CIR
#     transport)
#   - the aerial-omniverse-digital-twin submodule checked out
#     (git submodule update --init external/aerial-omniverse-digital-twin)
#
# Inside the container scripts/build.sh does the native _ran build and
# the aodt_client build (under the host repository's BUILD_DIR, bind-
# mounted, so they survive container removal) and writes BUILD_DIR/env.sh;
# then main.py runs.  The first build takes tens of minutes; later runs
# only do an incremental rebuild of what changed.
#
# Usage:
#   GPU=0 scripts/run.sh \
#     --scenario examples/basic_1ru_1ue/scenario.py \
#     --config_ran examples/basic_1ru_1ue/config_ran.json \
#     --server_address localhost:50051
set -euo pipefail

RAN_DIR="$(cd "$(dirname "$0")/.." && pwd)"

# ------------------------------------------------------------- defaults
# Every value can be overridden from the environment.
GPU="${GPU:-}"                    # host GPU index; REQUIRED (the DT server GPU recommended)
DEVEL_IMAGE="${DEVEL_IMAGE:-asim-ran-devel}"  # image from scripts/build_image.sh
KEEP_CONTAINER="${KEEP_CONTAINER:-0}"    # 1: keep a long-lived container and
                                         # reuse it across runs (default:
                                         # remove the container after the run)
CONTAINER="${CONTAINER:-asim-ran-dev}"   # container name (KEEP_CONTAINER=1;
                                         # the default mode uses
                                         # ${CONTAINER}_ephemeral)
NETWORK="${NETWORK:-host}"               # docker network
AODT_DIR="${AODT_DIR:-$RAN_DIR/external/aerial-omniverse-digital-twin}"  # aerial-omniverse-digital-twin checkout (submodule)
BUILD_DIR="${BUILD_DIR:-build}"          # native build dir, relative to this repo
CUDA_ARCH="${CUDA_ARCH:-}"               # CUDA arch for the _ran build
                                         # (default: detected from the GPU)
PYTHON_BIN="${PYTHON_BIN:-python3}"      # python inside the container
# IP the client reports in the transport negotiation.  Defaults to the
# host's routable IP (derived here, on the host) so same-host detection
# (LOCAL_IPC) works regardless of the container's network mode.
AODT_HOST_IP="${AODT_HOST_IP:-$(ip route get 8.8.8.8 2>/dev/null | grep -oP 'src \K\S+' || true)}"

UIDGID="$(id -u):$(id -g)"

# Fixed mount points inside the container.
RAN_MNT=/asim-ran
AODT_MNT=/aodt

# ------------------------------------------------------------ functions

# Step 0: sanity-check the image, the aerial-omniverse-digital-twin checkout, and GPU.
check_prerequisites() {
  if [ -z "$GPU" ]; then
    echo "error: set GPU=<host gpu index> (the DT server GPU recommended)" >&2
    exit 1
  fi
  if [ -z "$(docker images -q "$DEVEL_IMAGE" 2>/dev/null)" ]; then
    case "$DEVEL_IMAGE" in
      asim-ran-devel*)
        echo "error: asim-ran image $DEVEL_IMAGE not found — build it first:" >&2
        echo "       scripts/build_image.sh" >&2
        exit 1
        ;;
    esac  # any other tag: let docker pull it on container start
  fi
  if [ ! -d "$AODT_DIR/client" ]; then
    echo "error: aerial-omniverse-digital-twin not found at $AODT_DIR" >&2
    echo "       run: git submodule update --init external/aerial-omniverse-digital-twin (or set AODT_DIR=...)" >&2
    exit 1
  fi
}

# Step 1: start the container and re-invoke this script inside it
# (ASIM_RAN_IN_CONTAINER=1 marks the inner invocation).  Two modes:
# run_ephemeral (default) and run_kept (KEEP_CONTAINER=1).

# Environment forwarded into the container (both modes).
CONTAINER_ENV=(
  -e ASIM_RAN_IN_CONTAINER=1
  -e HOME=/tmp
  -e PYTHON_BIN="$PYTHON_BIN"
  -e BUILD_DIR="$BUILD_DIR"
  -e CUDA_ARCH="$CUDA_ARCH"
  -e AODT_HOST_IP="$AODT_HOST_IP"
)
# HOME=/tmp: the container runs as the host uid, which is unknown in the
# image, so HOME would be unwritable; pip/cmake caches need one.

# Default mode: a fresh container, removed when the run ends.  main.py
# is the container's main process, so when it exits the container exits
# and --rm removes it.
# --pid=host (both modes): zero-copy CIR sharing needs the client to
# open the server's CUDA IPC handles, which fails across separate PID
# namespaces on our hosts; sharing the host PID namespace is harmless
# otherwise.
run_ephemeral() {
  if docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "[run.sh] note: long-lived container $CONTAINER is still running" \
         "(remove with: docker rm -f $CONTAINER)"
  fi
  # Clear a leftover of the same name (possible after a daemon crash).
  docker rm -f "${CONTAINER}_ephemeral" >/dev/null 2>&1 || true
  local cmd=(docker run --rm --init
    --name "${CONTAINER}_ephemeral"
    --gpus "\"device=$GPU\""
    --network "$NETWORK"
    --ipc=host
    --pid=host
    -u "$UIDGID"
    -w "$RAN_MNT"
    -e NVIDIA_DRIVER_CAPABILITIES=all
    "${CONTAINER_ENV[@]}"
    -v "$RAN_DIR:$RAN_MNT"
    -v "$AODT_DIR:$AODT_MNT"
    --entrypoint "$RAN_MNT/scripts/run.sh"
    "$DEVEL_IMAGE" "$@")
  echo "[run.sh] ${cmd[*]}"
  exec "${cmd[@]}"
}

# KEEP_CONTAINER=1: a long-lived container (kept alive by sleep
# infinity); each run enters it with docker exec.  GPU and network are
# fixed at creation, so reuse validates them.
run_kept() {
  if docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    local actual_gpu actual_net
    actual_gpu="$(docker inspect "$CONTAINER" --format \
      '{{range .HostConfig.DeviceRequests}}{{range .DeviceIDs}}{{.}}{{end}}{{end}}')"
    actual_net="$(docker inspect "$CONTAINER" --format '{{.HostConfig.NetworkMode}}')"
    if [ "$actual_gpu" != "$GPU" ] || [ "$actual_net" != "$NETWORK" ]; then
      echo "error: container $CONTAINER is bound to GPU '$actual_gpu'," >&2
      echo "       network '$actual_net', but this run requests GPU '$GPU'," >&2
      echo "       network '$NETWORK'.  Remove it first:" >&2
      echo "       docker rm -f $CONTAINER" >&2
      exit 1
    fi
  else
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    local cmd=(docker run -d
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
    echo "[run.sh] ${cmd[*]}"
    "${cmd[@]}" >/dev/null
  fi
  exec docker exec -u "$UIDGID" -w "$RAN_MNT" \
    "${CONTAINER_ENV[@]}" \
    "$CONTAINER" "$RAN_MNT/scripts/run.sh" "$@"
}

# Steps 2-3 run inside the container (this script re-invokes itself there
# with ASIM_RAN_IN_CONTAINER=1).

# Step 2: build and write BUILD_DIR/env.sh (scripts/build.sh), then load
# that environment.
build() {
  "$RAN_MNT/scripts/build.sh"
  # shellcheck disable=SC1090
  source "$BUILD_DIR/env.sh"
}

# Step 3: run main.py, forwarding all arguments.
run_main() {
  exec "$PYTHON_BIN" main.py "$@"
}

# ----------------------------------------------------------------- main
if [ "${ASIM_RAN_IN_CONTAINER:-}" = "1" ]; then
  # Container side: steps 2-3.
  cd "$RAN_MNT"
  build
  run_main "$@"      # never returns (exec)
fi

# Host side: steps 0-1.
check_prerequisites
if [ "$KEEP_CONTAINER" = "1" ]; then
  run_kept "$@"      # never returns (exec)
else
  run_ephemeral "$@" # never returns (exec)
fi
