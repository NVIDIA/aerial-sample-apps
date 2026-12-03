# Changelog

This file details the notable new features, changes, fixes, and limitations of each release of asim-ran. Each release lists the platform versions it was validated with. For platform changes, see the release notes for [Aerial Omniverse Digital Twin][aodt] and [Aerial CUDA-Accelerated RAN][acar].

[aodt]: https://docs.nvidia.com/aerial/aodt/release-notes
[acar]: https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/release_notes/index.html

## Release 1.0.0 (December 2026)

Initial release. Validated with:

- Aerial Omniverse Digital Twin 1.6.0
- Aerial CUDA-Accelerated RAN 26-1.1

### New Features

- **5G RAN simulation with AODT.** asim-ran is an example application for AODT. The AODT server ray-traces the radio environment. asim-ran requests the channel impulse response (CIR) of every slot through the AODT client and runs the RAN on it.
- **Channel processing on the GPU.** The channel stays on the GPU from AODT to the RAN controller. When asim-ran and the AODT server share one machine and one GPU, asim-ran reads the CIR buffers of the server zero-copy over CUDA IPC. asim-ran then computes the frequency-domain channel (CFR) on the same GPU.
- **RAN controller.** The controller runs cell association, scheduling, link adaptation, HARQ, and PHY emulation, using cuPHY and cuMAC from Aerial CUDA-Accelerated RAN. The scheduler, HARQ, TDD pattern, and CSI mode are set in `config_ran.json`.
- **Scenario scripts.** A scenario is a Python script that builds the AODT scenario YAML with the `aodt_client` config builder. Supported: FFT size 4096, 30 kHz subcarrier spacing, 100 MHz bandwidth, a 4T4R UE panel, and a 4T4R or 64T64R gNB panel.
- **RAN telemetry output.** Each run writes per-slot RAN telemetry and the controller configuration as Parquet files, plus event logs, the server log, a copy of all inputs, and a provenance manifest. The received frequency-time grid can also be written to an HDF5 file.
- **Examples and tooling.** Example scenarios cover one RU with one UE, one RU with a 64T64R panel, one RU with ten UEs, and two RUs with four UEs. Scripts build the container image and run a simulation in a container.

### Known Issues and Limitations

- **Antenna panels.** The RU panel has 4 or 64 antennas. The UE panel has 4 antennas.
- **Bandwidth and numerology.** Only 100 MHz bandwidth with 273 PRBs and 30 kHz subcarrier spacing is supported.
- **Shared parameters.** All RUs must share the carrier frequency, radiated power, FFT size, and subcarrier spacing. All UEs must share the radiated power.
- **MIMO and beamforming.** With a 4-antenna RU, only SU-MIMO is supported and beamforming is not applied. With a 64-antenna RU, regularized ZF beamforming is applied.
- **Receiver.** MMSE-IRC is applied at the receivers.
- **DMRS.** DMRS positions are fixed at symbols 2, 3, 10, and 11.
- **PRB allocation.** PRBs are scheduled at PRB group level, with 4 PRBs per PRB group.
- **HARQ.** HARQ, when enabled, operates per slot and allows up to 4 transmissions: one new transmission plus three retransmissions. Retransmission is non-adaptive: it reuses the original PRB allocation, layer selection, and MCS.
- **SRS.** SRS is scheduled only on S slots, and S slots are dedicated to SRS. A 4-antenna RU can allocate all 14 symbols of the slot for SRS. A 64-antenna RU can allocate only 4 symbols.
- **Layer and MCS selection.** Layer selection is not fully optimized. MCS selection uses a SINR-to-MCS lookup table derived for single-layer AWGN transmissions, which may be inaccurate for multi-layer transmissions.
- **At most 12 cells.** The PDSCH pipelines are sized for 12 cells at compile time (`ASIM_PDSCH_MAX_CELL_NUM`). A scenario with more than 12 RUs starts, but the run stops at the first slot in which more than 12 cells have a scheduled UE.
- **One DU.** The example uses one DU that owns all RUs.
- **Running on a different GPU than AODT is off by default.** asim-ran can run on a different GPU or machine than the AODT server, but the CIR is then copied over gRPC, which is slower than the zero-copy transport. `main.py` stops in this case by default. Remove that check in `main.py` to allow it.
