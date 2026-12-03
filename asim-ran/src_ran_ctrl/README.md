# src_ran_ctrl — native RAN controller

C++/CUDA sources building the `_ran` Python module that `src/` drives.
Built automatically by `scripts/run.sh` on first use.

| Directory | Contents |
|---|---|
| `be_ctrl/` | the RAN controller: association, scheduling, PHY/channel emulation |
| `asim_lib/` | GPU pipelines the controller drives (beamformers, DL/UL preparation, scheduling, CQI, SRS) |
| `support/` | logger and shared support libraries |
| `bindings/` | the `_ran` pybind11 module |
| `cuphy_params/` | runtime parameter files (PUSCH/channel-estimation configs) |
