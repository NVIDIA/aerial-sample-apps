# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RanSettings: what the RAN controller needs to know about the scenario.

RanSettings is a pure-Python data transfer object that mirrors the fields
set by the legacy fill_ran_settings function.  It is filled from the
scenario YAML by src.config.scenario_yaml; RU and UE counts are later
cross-checked against the server's post-Start scenario status.
to_native() constructs the _ran.RANSettings pybind object (requires the
src_ran_ctrl native module).

check_supported() enforces the v1 hard limits of the native RAN stack
(not configurable):
  - fft_size: 4096
  - subcarrier_spacing: 30 000 Hz
  - gnb_bw: 100 000 000 Hz (100 MHz)
  - samples_per_slot: 1 or 14
  - UE panel total elements: 4
  - gNB panel total elements: 4 or 64
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src import ran_compat
from src.errors import ConfigError

SUPPORTED_FFT_SIZE = 4096
SUPPORTED_SCS_HZ = 30_000
SUPPORTED_BANDWIDTH_HZ = 100_000_000
SUPPORTED_SAMPLES_PER_SLOT = (1, 14)
SUPPORTED_UE_TOTAL_ELEMENTS = (4,)
SUPPORTED_GNB_TOTAL_ELEMENTS = (4, 64)


@dataclass
class RanSettings:
    """Python representation of the RAN controller settings.

    Holds all fields that fill_ran_settings sets on _ran.RANSettings.
    ue_panel_el and gnb_panel_el are derived automatically in __post_init__
    as the product of the spatial and polarisation dimensions.

    Attributes:
        sim_id: The scenario's db.sim_id, used as the run id (telemetry,
            provenance).  Not a native field.
        samples_per_slot: OFDM symbols per slot (1 or 14).
        num_tx: Number of RUs (transmit side).
        num_rx: Number of UEs (receive side).
        ru_id_mapping: Ordered list of RU identifiers.
        ue_id_mapping: Ordered list of UE identifiers.
        bler_target: Per-UE target block error rate, length num_rx.
        du_ru_assoc: DU-to-RU association; du_ru_assoc[i] is the list of
            RU indices under DU i.
        du_id_mapping: Ordered list of DU identifiers.
        num_batch: Total number of batches.
        num_slots: Slots per batch.
        subcarrier_spacing: Subcarrier spacing in Hz.
        frequency_center: Centre frequency in Hz.
        gnb_power: Per-RU transmit power in watts, length num_tx.
        ue_power: Per-UE transmit power in watts, length num_rx.
        ue_panel_nh: UE panel spatial antenna count (rx_h * rx_v).
        ue_panel_nv: UE panel polarisation count (1 or 2).
        gnb_panel_nh: gNB panel spatial antenna count (tx_h * tx_v).
        gnb_panel_nv: gNB panel polarisation count (1 or 2).
        fft_size: FFT size in subcarriers.
        gnb_bw: Channel bandwidth in Hz.
        dual_polarized_rx: True if the UE panel is dual-polarised.
        dual_polarized_tx: True if the gNB panel is dual-polarised.
        max_num_paths_per_ant_pair: Maximum CIR taps per antenna pair.
        procedural_ue_ids: Ids of the procedural (SUMO / generated) UEs,
            ascending; a subset of ue_id_mapping.  Empty if none.
        ue_panel_el: Total UE antenna elements (ue_panel_nh * ue_panel_nv).
            Derived in __post_init__.
        gnb_panel_el: Total gNB antenna elements
            (gnb_panel_nh * gnb_panel_nv).  Derived in __post_init__.
    """

    sim_id: str
    samples_per_slot: int
    num_tx: int
    num_rx: int
    ru_id_mapping: list[int]
    ue_id_mapping: list[int]
    bler_target: list[float]
    du_ru_assoc: list[list[int]]
    du_id_mapping: list[int]
    num_batch: int
    num_slots: int
    subcarrier_spacing: int
    frequency_center: float
    gnb_power: list[float]
    ue_power: list[float]
    ue_panel_nh: int
    ue_panel_nv: int
    gnb_panel_nh: int
    gnb_panel_nv: int
    fft_size: int
    gnb_bw: int
    dual_polarized_rx: bool
    dual_polarized_tx: bool
    max_num_paths_per_ant_pair: int
    procedural_ue_ids: list[int] = field(default_factory=list)

    ue_panel_el: int = field(init=False)
    gnb_panel_el: int = field(init=False)

    def __post_init__(self) -> None:
        self.ue_panel_el = self.ue_panel_nh * self.ue_panel_nv
        self.gnb_panel_el = self.gnb_panel_nh * self.gnb_panel_nv

    def to_native(self) -> object:
        """Construct the _ran.RANSettings pybind object.

        Requires the _ran native module built from src_ran_ctrl.

        Returns:
            _ran.RANSettings instance populated from this object.

        Raises:
            EngineError: If the _ran native module is not importable.
        """
        ran_compat.ensure_ran_available()
        return ran_compat.RANSettings(
            num_tx=self.num_tx,
            num_rx=self.num_rx,
            num_batch=self.num_batch,
            num_slots=self.num_slots,
            subcarrier_spacing=float(self.subcarrier_spacing),
            frequency_center=float(self.frequency_center),
            gnb_power=self.gnb_power,
            gnb_bw=self.gnb_bw,
            ue_power=self.ue_power,
            gnb_panel_nh=self.gnb_panel_nh,
            gnb_panel_nv=self.gnb_panel_nv,
            ue_panel_nh=self.ue_panel_nh,
            ue_panel_nv=self.ue_panel_nv,
            fft_size=self.fft_size,
            samples_per_slot=self.samples_per_slot,
            du_ru_assoc=self.du_ru_assoc,
            ru_id_mapping=self.ru_id_mapping,
            ue_id_mapping=self.ue_id_mapping,
            du_id_mapping=self.du_id_mapping,
            bler_target=self.bler_target,
            dual_polarized_rx=self.dual_polarized_rx,
            dual_polarized_tx=self.dual_polarized_tx,
            max_num_paths_per_ant_pair=self.max_num_paths_per_ant_pair,
        )


def dbm_to_w(dbm: float) -> float:
    """Convert radiated power from dBm to watts.

    Args:
        dbm: Power in dBm (aodt_client config convention).

    Returns:
        Power in watts (RANSettings convention).
    """
    return 10.0 ** ((dbm - 30.0) / 10.0)


def _require(cond: bool, message: str, **context: object) -> None:
    if not cond:
        raise ConfigError(message, **context)


def check_supported(s: RanSettings) -> RanSettings:
    """Enforce the v1 hard limits of the native RAN stack.

    Args:
        s: Settings read from the scenario.

    Returns:
        The same settings, for chaining.

    Raises:
        ConfigError: Naming the field and the rule that failed.
    """
    _require(s.num_tx >= 1, "the scenario must have at least one RU")
    _require(s.num_rx >= 1, "the scenario must have at least one UE")
    for what, ids in (("RU", s.ru_id_mapping), ("UE", s.ue_id_mapping)):
        _require(len(ids) == len(set(ids)), f"{what} ids must be unique", got=ids)
    _require(s.num_batch >= 1, "sim_batches must be >= 1", got=s.num_batch)
    _require(s.num_slots >= 1, "sim_slots_per_batch must be >= 1", got=s.num_slots)
    _require(s.samples_per_slot in SUPPORTED_SAMPLES_PER_SLOT,
             "sim_samples_per_slot must be 1 or 14", got=s.samples_per_slot)
    _require(s.fft_size == SUPPORTED_FFT_SIZE,
             f"aerial_gnb_fft_size must be {SUPPORTED_FFT_SIZE}", got=s.fft_size)
    _require(s.subcarrier_spacing == SUPPORTED_SCS_HZ,
             f"aerial_gnb_subcarrier_spacing must be {SUPPORTED_SCS_HZ / 1e3:g} kHz",
             got=s.subcarrier_spacing)
    _require(s.gnb_bw == SUPPORTED_BANDWIDTH_HZ,
             f"channel bandwidth must be {SUPPORTED_BANDWIDTH_HZ} Hz (100 MHz)",
             got=s.gnb_bw)
    _require(s.ue_panel_el in SUPPORTED_UE_TOTAL_ELEMENTS,
             "the UE panel must be 4T4R (total elements == 4)", got=s.ue_panel_el)
    _require(s.gnb_panel_el in SUPPORTED_GNB_TOTAL_ELEMENTS,
             "the gNB panel must be 4T4R or 64T64R (total elements in {4, 64})",
             got=s.gnb_panel_el)
    _require(s.max_num_paths_per_ant_pair > 0,
             "sim_em_max_num_paths_per_ant_pair must be > 0",
             got=s.max_num_paths_per_ant_pair)
    for ue_id, bler in zip(s.ue_id_mapping, s.bler_target):
        _require(0.0 < bler < 1.0,
                 f"aerial_ue_bler_target of UE {ue_id} must be in (0, 1)", got=bler)
    return s
