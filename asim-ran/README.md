# asim-ran

Runs a 5G RAN simulation against the AODT server.  The server ray-traces
the radio environment; asim-ran (this repo) requests channel impulse
responses (CIR) through the AODT client, reconstructs the frequency-domain
channel on the GPU, and runs the RAN controller (cell association,
scheduling, link adaptation, HARQ, PHY emulation), writing all results to
local files.

## Deployment

asim-ran and the AODT server run in separate, isolated containers on
one machine, sharing only the GPU:

```
        scripts/run.sh                  <AODT>/deploy/up.sh
┌── asim-ran container ────────┐       ┌── AODT worker stack ─────────────┐
│ (image built locally by      │       │ (images built by deploy/build.sh │
│  scripts/build_image.sh;     │       │  in the AODT submodule)          │
│  fresh container per run)    │       │                                  │
│                              │ gRPC  │  ┌─ AODT server (container) ──┐  │
│ main.py                      │:50051 │  │ scenario, EM ray tracing,  │  │
│  ├ aodt_client             ◄─┼───────┼─►│ CIR computation            │  │
│  ├ CIR → CFR (CuPy)          │       │  └──────────┬─────────────────┘  │
│  └ RAN controller            │       │             │ scenes, assets     │
│    (_ran: BECtrl,            │       │  ┌──────────▼─────────────────┐  │
│     cuPHY, cuMAC)            │       │  │ Local S3 (container)       │  │
│        │                     │       │  └────────────────────────────┘  │
│        ▼                     │       │                                  │
│ results → --output_dir       │       │                                  │
└────────────┬─────────────────┘       └──────────────┬───────────────────┘
             │        CIR buffers: CUDA IPC           │
             └════════════ (zero-copy) ═══════════════┘
                        same physical GPU
```

- **AODT worker stack** (started once, step 2 below): the AODT server
  ships in the `external/aerial-omniverse-digital-twin` submodule;
  `deploy/build.sh` builds its images from source and `deploy/up.sh`
  starts the stack.  The server runs in its own container, ray-traces
  the scene, and computes CIRs on the GPU; the local S3 service
  (VersityGW) stores the scenes, assets, and other AODT server
  artifacts.
- **asim-ran container** (image built locally from `container/Dockerfile`
  by `scripts/build_image.sh`, step 1; container created per run by
  `scripts/run.sh`, step 3): runs main.py — the AODT client requests
  CIRs, the channel is reconstructed to CFR on the GPU, and the RAN
  controller (scheduling, link adaptation, HARQ, PHY emulation)
  consumes it.  Results are plain local files.
- **Connections**: everything between asim-ran and the AODT stack goes
  through the AODT client: it controls the server over gRPC
  (`--server_address`) and fetches a CIR from it every slot.  On the
  same machine and GPU the fetch is zero-copy — the client maps the
  server's GPU buffer via CUDA IPC; otherwise the CIR is copied over
  gRPC, which main.py rejects by default (see Quickstart).

## Requirements

- An NVIDIA GPU and Docker with the NVIDIA container toolkit.
- A running AODT server (see Quickstart step 2).
- Submodules checked out: `git submodule update --init --recursive`.

## Quickstart

**1. Build the asim-ran image** (once):

```bash
scripts/build_image.sh
```

This builds the image as `asim-ran-devel` (override with `IMAGE=<tag>`).

**2. Start the AODT server** — the aerial-omniverse-digital-twin worker
stack (AODT server + its services, publishing gRPC on port 50051).
Build the worker images from source first (once; `deploy/up.sh` would
otherwise try to pull published images), then start the stack:

```bash
AODT_VERSION_TAG=$USER external/aerial-omniverse-digital-twin/deploy/build.sh
AODT_VERSION_TAG=$USER external/aerial-omniverse-digital-twin/deploy/up.sh
```

`AODT_VERSION_TAG` names the image tag; both commands derive the image
names from it, so use the same value for the build and the start
(`$USER` keeps your images distinct from published ones).

Check the stack with `deploy/ps.sh`; stop it with `deploy/down.sh`
(keeps the data volumes — scenes, results; add `-v` to remove them
too).  Prerequisites (Docker, the NVIDIA container toolkit) and more
stack details are in the submodule's
[deploy/README.md](external/aerial-omniverse-digital-twin/deploy/README.md).

**3. Run** — recommended on the same GPU the AODT server uses:

```bash
GPU=0 scripts/run.sh \
  --scenario examples/basic_1ru_1ue/scenario.py \
  --config_ran examples/basic_1ru_1ue/config_ran.json \
  --server_address localhost:50051 \
  --output_dir ran_out
```

Results land in `ran_out/` in this repo (paths are relative to the
repo root, which is the working directory inside the container); see
[Results](#results) for what is written there.

`scripts/run.sh` is a convenience, not a requirement — everything it does is visible and reproducible; see [Under the hood](#under-the-hood-customizing-beyond-runsh) to customize any part of the setup.

Running on the **same GPU and machine as the AODT server** is
recommended: the negotiated transport is then LOCAL_IPC and the CIR
buffers are shared zero-copy.  main.py stops otherwise; remove that
check to intentionally run on a different GPU or machine over the
slower REMOTE transport.  The first run sets everything up inside a
container and compiles the native module — this takes a while; later
runs start immediately.  The container exists only for the duration of
the run and is removed afterwards; the builds persist on the host.
Pass `KEEP_CONTAINER=1` to keep a long-lived container instead (reused
across runs; its GPU and network are validated on reuse).

Python changes take effect on the next run (the repo is mounted into
the container).  Native code (`src_ran_ctrl/`) is rebuilt incrementally
every run (a no-op check takes seconds; only changed files recompile).
Delete `build/` for a full rebuild (slow: recompiles the whole cuBB
closure).

Everything the script assumes can be overridden with environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `GPU` | (required) | host GPU index; the AODT server GPU recommended |
| `DEVEL_IMAGE` | `asim-ran-devel` | asim-ran image (from `scripts/build_image.sh`) |
| `KEEP_CONTAINER` | `0` | `1`: keep a long-lived container and reuse it across runs (default: remove the container after each run) |
| `CONTAINER` | `asim-ran-dev` | name of the long-lived container (`KEEP_CONTAINER=1` only) |
| `NETWORK` | `host` | docker network for the asim-ran container |
| `AODT_DIR` | `external/aerial-omniverse-digital-twin` | aerial-omniverse-digital-twin checkout location |
| `BUILD_DIR` | `build` | native build directory |
| `CUDA_ARCH` | detected from the GPU | CUDA architecture for the native build |
| `PYTHON_BIN` | `python3` | python inside the container |
| `AODT_HOST_IP` | host's routable IP | IP the client reports for same-host detection (LOCAL_IPC); the default works for any `NETWORK`, override only for unusual routing |

### Under the hood (customizing beyond run.sh)

run.sh does five things, each reproducible without the script (the
three build/environment steps are `scripts/build.sh`, runnable on its own
inside the container):

- **Container creation.**  run.sh prints the exact `docker run` command
  it executes; copy and adapt it for your own container setup.  The
  flags that matter: `--gpus` (the GPU shared with the AODT server),
  `--ipc=host --pid=host` (the client opens the server's CUDA IPC
  buffers across containers; both flags are required for the zero-copy
  transport), and two bind mounts — this repo at `/asim-ran`, the AODT
  submodule at `/aodt`.
- **Native `_ran` build.**  Plain CMake in the repo root: configure
  once into `BUILD_DIR` with `-DCMAKE_CUDA_ARCHITECTURES` (run.sh
  detects it from the GPU via `nvidia-smi --query-gpu=compute_cap`),
  then `cmake --build <BUILD_DIR> -t _ran` incrementally.  Logs go to
  `BUILD_DIR/logs/ran_build.log`.
- **aodt_client build.**  CMake against the submodule's `client/`
  directory, installed into `BUILD_DIR/aodt_client/pysite` (the
  `PYTHON_INSTALL_DIR`).  Alternatively `pip install aodt_client`
  inside the container works too — the builds are independent.
- **Runtime environment.**  `LD_LIBRARY_PATH` is assembled from the
  `.so` directories of the build tree; `PYTHONPATH` needs the pysite,
  the repo root, and `BUILD_DIR/src_ran_ctrl/bindings`.  `scripts/build.sh`
  (called by every run) snapshots the result to `BUILD_DIR/env.sh` —
  source it in any shell inside the container instead of rebuilding it
  by hand.
- **`AODT_HOST_IP` detection.**  The host IP the client reports during
  transport negotiation, detected on the host (it must be the host's
  routable IP, not the container's).  When it matches the server's
  host, the CIR transport is zero-copy LOCAL_IPC; otherwise main.py
  refuses the slow REMOTE fallback by default.

To work manually — your own main.py arguments, a debugger, a custom
driver script — open a shell in the long-lived container:

```bash
GPU=0 scripts/shell.sh
```

`scripts/shell.sh` starts the `asim-ran-dev` container if needed (same
image, mounts and GPU as `run.sh`) and enters it as your host user, in
`/asim-ran`.  It builds and runs nothing.  Inside, build and load the
runtime environment, then work as you like:

```bash
scripts/build.sh          # _ran + aodt_client, incremental; writes build/env.sh
source build/env.sh       # LD_LIBRARY_PATH, PYTHONPATH, AODT_HOST_IP
python3 main.py --scenario my_scenario.py --config_ran ... --server_address ...
```

`scripts/build.sh` is the same build step `run.sh` performs before
main.py (the first build takes a while; later calls only rebuild what
changed).  `shell.sh` sources `build/env.sh` automatically when it
already exists.  The same environment variables as for `run.sh` apply
(`GPU`, `BUILD_DIR`, `CONTAINER`, ...).  The container stays up until
`docker rm -f asim-ran-dev`.

### Command-line options

| Option | Meaning |
|---|---|
| `--scenario` | scenario script (required): a Python file whose `build()` returns the scenario YAML — see [Configuration](#configuration) |
| `--config_ran` | RAN controller behavior (required) |
| `--server_address` | AODT server `host:port` (required) |
| `--output_dir` | where results are written (default `./ran_out`) |
| `--log_level` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `--server_log` | file for the streamed server log (default `<output_dir>/logs/dt_server.log`; `off` disables) |
| `--force` | take over the server from an existing client session |

## Configuration

A run takes two user-owned inputs.  Start from a folder under `examples/`
— copy it and edit; nothing in it is baked into the library.

| File | Role |
|---|---|
| `scenario.py` | **What to simulate** — a Python script that authors the AODT scenario with the `aodt_client` config builder and returns it as the YAML string the server takes: scene, RU/UE deployment, antenna panels, RF parameters, timeline (batches, slots, symbols), mobility seed, storage |
| `config_ran.json` | **How the RAN controller behaves** — scheduler, HARQ, TDD pattern, CSI mode |

`main.py --scenario <file>` imports the script and calls its `build()`
function, which must return the scenario YAML as a string.  That string
is sent to the server unchanged.  Authoring the scenario through the
builder is encouraged, as the YAML schema evolves with the server while
the builder is versioned with it; hand-written YAML files can silently
go stale.  See
[Configuring the simulation YAML](https://docs.nvidia.com/aerial/aodt/configuring-sim-yaml)
for the builder API.

asim-ran reads what the RAN side needs from the YAML `build()` returns —
RU/UE ids, carrier frequency, radiated powers, panel geometry, timeline —
and checks it against the v1 constraints (FFT 4096, 30 kHz subcarrier
spacing, 100 MHz, 4T4R UE panel, 4T4R or 64T64R gNB panel).  The scenario
has no RAN-only fields, so three rules follow:

- **Slot/symbol timeline.**  Use `set_timeline(slots_per_batch=...,
  realizations_per_slot=...)`; a duration/interval timeline is rejected.
- **DUs are a RAN concept, not an EM one.**  The AODT EM scenario has
  RUs and UEs; DUs exist only inside the RAN controller.  This repo
  demonstrates a RAN with one DU owning all RUs; the DU-RU association is
  set in `src/config/scenario_yaml.py` and is yours to change.
- **One value per link side.**  All RUs must share carrier frequency,
  radiated power, FFT size and subcarrier spacing; all UEs must share
  their radiated power.

Builder calls worth knowing (see the example scripts):

- `add_tables_to_db(config.DBTable.RAYPATHS | CIRS)`: opt into
  server-side storage of result tables (off by default; slows the
  simulation — asim-ran writes its own telemetry locally).  After the
  run, main.py exports them as Parquet to the scenario's S3 bucket.
- `set_seed(n)`: fixes UE mobility for reproducible runs.
- `set_em_solver_footprint(vram_budget_bytes=...)`: device-memory budget
  for the AODT server's EM solver.  Without it the solver sizes itself
  from the whole GPU and can leave no room for the RAN pipelines on the
  shared GPU; needed for 64T64R on a single GPU (see
  `basic_1ru_1ue_64t64r`).
- `set_s3_config(S3Config(...))`: the object storage the AODT server
  reads scenes and assets from (mandatory in the scenario).  The examples
  use the worker stack's local S3 (VersityGW); change it when the server
  uses different storage.
- `enable_parquet_export(...)`, `add_parquet_s3_config(...)`,
  `set_parquet_iceberg(...)`: server-side Parquet export of the opted-in
  result tables, registered in an Iceberg catalog (the examples point at
  the worker stack's Nessie).
- `config_ran.json` → `"RX FT filename"`: when set to a `.h5` path, the
  controller dumps the received frequency-time grid there each slot.

Bundled examples:

| Example | Scenario |
|---|---|
| `examples/basic_1ru_1ue/` | 1 RU, 1 UE, 1 symbol per slot — smallest run |
| `examples/basic_1ru_1ue_64t64r/` | 1 RU with a 64T64R panel, 1 UE, 20 slots — large antenna config with an EM VRAM budget |
| `examples/basic_2ru_4ue/` | 2 RUs, 4 UEs, 14 symbols, 20 slots — association, scheduling contention, HARQ |

## Results

All artifacts are plain local files in `--output_dir`:

| File | Content |
|---|---|
| `telemetry.parquet` | per-slot RAN telemetry rows (MCS, PRBs, SINR, CRC, ...) |
| `ran_config.parquet` | one-row controller configuration record |
| `logs/` | `events.jsonl` (lifecycle events, appended live) and `dt_server.log` (streamed server log) |
| `inputs_snapshot/` | verbatim copies of both configs and the scenario sent to the server |
| `provenance_manifest.json` | run id, row counts, SHA-256 of every input |
| `<name>.h5` | RX frequency-time grid dump, if enabled (see above) |

The parquet files and the manifest are written once at session end; the
files in `logs/` stream during the run and are the ones to watch while it
is in progress.

## Limitations

- **At most 12 cells.**  The PDSCH pipelines are sized for 12 cells
  at compile time (`ASIM_PDSCH_MAX_CELL_NUM` in
  `src_ran_ctrl/asim_lib/asim_cuphy_pdsch.hpp`).  A scenario with more
  than 12 RUs passes configuration checks and starts, but the run
  stops at the first slot in which more than 12 cells have a
  scheduled UE, with
  `Number of Cells larger than pre-defined maximum in pdsch pipeline (12)!`.

## Troubleshooting

- **`start failed` / scenario rejected** — check `logs/dt_server.log` in
  the output directory; the server's reason is streamed there.
- **Another client holds the server** — add `--force`.
- **CUDA errors from a setup that worked before** — long-lived containers
  can lose GPU state; restart the AODT server container (and, with
  `KEEP_CONTAINER=1`, remove the asim-ran container:
  `docker rm -f asim-ran-dev`), then rerun.
- **Slow first slot** — expected: the server ray-traces the scene per slot;
  wall time scales with scene size and UE count.

## Contribution Guidelines

- asim-ran is not accepting code contributions at this time. See
  [CONTRIBUTING.md](CONTRIBUTING.md).

## Security

- Vulnerability disclosure: [SECURITY.md](SECURITY.md)
- **Do not file public issues for security reports.**

## License

This project is licensed under the Apache License 2.0 - see the
[LICENSE](LICENSE) file for details.

**Note**: Some dependencies may have different licenses. See
[ATTRIBUTION.rst](ATTRIBUTION.rst) for third-party attributions, including
the components vendored as git submodules and those built into the
container image.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or
interacts with external materials. Those retrieved materials are not distributed
with this software and are governed solely by separate terms, conditions and
licenses. You are solely responsible for finding, reviewing and complying with
all applicable terms, conditions, and licenses, and for verifying the security,
integrity and suitability of any retrieved materials for your specific use case.
This software is provided "AS IS", without warranty of any kind. The author
makes no representations or warranties regarding any retrieved materials, and
assumes no liability for any losses, damages, liabilities or legal consequences
from your use or inability to use this software or any retrieved materials. Use
this software and the retrieved materials at your own risk.
