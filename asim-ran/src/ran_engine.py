# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-slot RAN dispatch loop and BECtrl controller interface.

RanEngine owns the RANController (BECtrl) and drives the per-slot
pipeline that mirrors the legacy _run_time_step_ran_mode function.  The
legacy loop dispatched per symbol, but the only per-symbol work was at
the first and last symbol of each slot (the slot CFR fetch covers every
symbol at once), so run_slot() runs the whole pipeline for one slot.

Channel fetches are initiated by this engine, not the orchestrator.
The ChannelProvider is injected so the dispatch logic can be tested
without a live server connection.

"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.channel_client import ChannelProvider, ChannelRequest, SlotChannel
from src.config.ctrl_config import validate_ctrl_config
from src.config.ran_settings import RanSettings
from src.errors import EngineError
from src.ran_compat import CFRTensors, CSIEnum, RANController, ensure_ran_available


def _gpu_ptrs(arrays: list) -> list[int]:
    """Extract the underlying GPU device pointer from each CuPy array.

    The native controller binding accepts list[int] where each element is
    the raw device pointer obtained from a CuPy array via .data.ptr.

    Args:
        arrays: List of CuPy device arrays, one per RU.

    Returns:
        List of int64 device pointers in the same order as arrays.
    """
    return [int(arr.data.ptr) for arr in arrays]


@dataclass
class SlotResult:
    """Output of a completed slot, produced by the PHY emulation stage.

    Attributes:
        batch: Batch index for this result.
        slot: Slot index for this result.
        scheduled_ues: Per-RU list of UE ids that were scheduled this slot.
        telemetry: BECtrl telemetry rows drained after the slot.
        csi_report: BECtrl CSI report rows drained after the slot.
    """

    batch: int
    slot: int
    scheduled_ues: list[list[int]]
    telemetry: list = field(default_factory=list)
    csi_report: list = field(default_factory=list)


@dataclass
class RanConfigRecord:
    """Post-initialisation facts written to the telemetry sink.

    Produced by initialize() and passed to TelemetrySink.write_ran_config().

    Attributes:
        mac_csi: CSI mode read from the controller (CSIEnum.CFR or
            CSIEnum.SRS).
        ue_panel_el: Total UE antenna elements reported by the controller.
        gnb_panel_el: Total gNB antenna elements reported by the controller.
        ran_config_db: Raw controller config object for provenance recording.
        ctrl_config: Parsed config_ran.json dict for provenance recording.
    """

    mac_csi: CSIEnum
    ue_panel_el: int
    gnb_panel_el: int
    ran_config_db: Any
    ctrl_config: dict


def _check(ret: int, err_msg: str, what: str, **context: Any) -> None:
    """Translate a BECtrl (ret, err_msg) return pair into an EngineError.

    Args:
        ret: Return code from the BECtrl call (0 = success).
        err_msg: Error message string from the BECtrl call.
        what: Human-readable name of the operation, included in the error.
        **context: Additional context forwarded to EngineError (e.g. batch,
            slot).

    Raises:
        EngineError: If ret is non-zero.
    """
    if ret != 0:
        raise EngineError(f"{what} failed: {err_msg}", ret=ret, **context)


class RanEngine:
    """Drives the per-slot RAN pipeline for a single session.

    Wraps the BECtrl RANController and exposes run_slot() as the single
    entry point for the orchestrator loop.  run_slot() dispatches the
    internal stage methods (mirroring the legacy handler functions), so
    the caller does not need to track which stages apply when.
    """

    def __init__(
        self,
        settings: RanSettings,
        channel_provider: ChannelProvider,
        ctrl_config_path: Path,
        controller: Any | None = None,
    ) -> None:
        """Initialise the engine and construct the BECtrl controller.

        Pre-validates config_ran.json before passing it to BECtrl.  If
        controller is provided it is used directly (for testing); otherwise
        the native _ran.RANController is constructed.

        Args:
            settings: RanSettings built from the scenario and the
                server scenario status.
            channel_provider: ChannelProvider implementation (live
                ChannelClient or a test stub).
            ctrl_config_path: Path to config_ran.json, passed to BECtrl
                after pre-validation.
            controller: Optional pre-constructed controller object.  When
                None the native controller is constructed from settings.

        Raises:
            EngineError: If the _ran native module is not available and no
                controller is injected.
            ConfigError: If config_ran.json fails pre-validation.
        """
        self._settings = settings
        self._channel = channel_provider
        self._ctrl_config = validate_ctrl_config(ctrl_config_path)
        self._ctrl_config_path = Path(ctrl_config_path)

        if controller is not None:
            self._controller = controller
        else:
            self._controller = self._construct_native_controller()


    def _construct_native_controller(self) -> Any:
        """Construct _ran.RANController from the current settings.

        Returns:
            Native RANController instance.

        Raises:
            EngineError: If the _ran module is not importable, or the
                controller rejects the configuration (e.g. the estimated
                GPU memory usage exceeds the device capacity).
        """
        ensure_ran_available()
        try:
            return RANController(
                self._settings.to_native(),
                str(self._ctrl_config_path),
            )
        except RuntimeError as exc:
            # Native pre-flight rejections (such as the GPU memory
            # estimate check) arrive as RuntimeError; surface them as a
            # clean engine error instead of a traceback.
            raise EngineError(str(exc)) from None

    # ------------------------------------------------------------------ init

    def initialize(self) -> RanConfigRecord:
        """Read post-Start controller state and return it for telemetry.

        Must be called once after the server Start and before the first
        run_slot() call.

        Returns:
            RanConfigRecord containing the CSI mode, panel element counts,
            controller config, and ctrl_config dict.

        Raises:
            EngineError: If the controller reports an unrecognised CSI mode.
        """
        c = self._controller
        mac_csi = c.get_mac_csi()
        if mac_csi not in (CSIEnum.CFR, CSIEnum.SRS):
            raise EngineError("invalid MAC CSI mode", mode=mac_csi)
        return RanConfigRecord(
            mac_csi=mac_csi,
            ue_panel_el=c.get_ue_panel_el(),
            gnb_panel_el=c.get_gnb_panel_el(),
            ran_config_db=c.get_ran_config_db(),
            ctrl_config=self._ctrl_config,
        )

    # --------------------------------------------------- per-slot dispatch

    def run_slot(self, batch: int, slot: int) -> SlotResult | None:
        """Run the full pipeline for one (batch, slot) pair.

        Stage order:

        - first slot of a batch only: batch boundary cleanup + initial
          association
        - periodic association refresh (only when the controller requests one)
        - the data slot: UE selection, scheduling, the slot CFR fetch
          (one fetch covers every symbol), PHY/channel emulation, and
          telemetry logging

        Args:
            batch: Current batch index.
            slot: Current slot index within the batch.

        Returns:
            SlotResult for the completed slot, or None if no UEs were
            scheduled.

        Raises:
            EngineError: If any BECtrl call returns a non-zero return code,
                or if no slot channel is present for PHY emulation.
        """
        sps = self._settings.samples_per_slot
        self._controller.set_batch_slot(batch, slot)

        if slot == 0:
            self._run_batch_boundary(batch, slot)
        if self._controller.periodic_cfr_update_required():
            self._run_periodic_association(batch, slot)
        return self._run_slot_pipeline(batch, slot, sps)

    # -- stage 1: batch boundary cleanup and initial cell association

    def _run_batch_boundary(self, batch: int, slot: int) -> None:
        """Run batch boundary cleanup and initial cell association.

        Fetches a single-symbol, single-antenna-pair CIR for all RU-UE pairs
        and passes the CFR tensors to init_cell_association.

        Args:
            batch: Current batch index.
            slot: Current slot index.

        Raises:
            EngineError: If batch_boundary_cleanup or init_cell_association
                returns a non-zero return code.
        """
        c = self._controller
        ret, err = c.batch_boundary_cleanup()
        _check(ret, err, "batch_boundary_cleanup", batch=batch)

        all_ues = [list(range(self._settings.num_rx))
                   for _ in range(self._settings.num_tx)]
        chan = self._channel.fetch(ChannelRequest(
            batch=batch, slot=slot,
            selected_rus=list(range(self._settings.num_tx)),
            selected_ues=all_ues,
            full_antenna_pair=False,
        ))
        # Hold the contiguous copies in a local until the native call
        # returns: only the raw pointers cross the binding, so a temporary
        # would be freed (and its memory reusable) mid-call.
        assoc_cfrs = chan.first_symbol_cfrs()
        ret, err = c.init_cell_association(
            d_cfrs=_gpu_ptrs(assoc_cfrs),
            selected_ues=all_ues,
            symbols_per_slot=1, # only 1 symbol and antenna pair for association
            ue_ants=2 if self._settings.dual_polarized_rx else 1,
            gnb_ants=2 if self._settings.dual_polarized_tx else 1,
        )
        _check(ret, err, "init_cell_association", batch=batch)

    # -- stage 2: periodic cell association refresh

    def _run_periodic_association(self, batch: int, slot: int) -> None:
        """Refresh cell association and CQI when the controller requests it.

        Fetches CFRs for the subset of UEs identified by the controller.

        Args:
            batch: Current batch index.
            slot: Current slot index.

        Raises:
            EngineError: If ue_list_for_periodic_cfr_update, periodic_association,
                or periodic_cqi_update returns a non-zero return code.
        """
        c = self._controller
        selected_ues, ret, err = c.ue_list_for_periodic_cfr_update(
            self._settings.num_tx)
        _check(ret, err, "ue_list_for_periodic_cfr_update", batch=batch, slot=slot)
        if all(len(u) == 0 for u in selected_ues):
            return

        single_pair = c.use_single_antenna_pair_for_periodic_cfrs()
        chan = self._channel.fetch(ChannelRequest(
            batch=batch, slot=slot,
            selected_rus=list(range(self._settings.num_tx)),
            selected_ues=selected_ues,
            full_antenna_pair=not single_pair,
        ))
        ue_ants, gnb_ants = self._ant_sizes(single_pair)
        # Keep the contiguous copies alive across both native calls below.
        assoc_cfrs = chan.first_symbol_cfrs()
        d_cfrs = _gpu_ptrs(assoc_cfrs)
        _assoc, ret, err = c.periodic_association(
            d_cfrs=d_cfrs, selected_ues=selected_ues,
            symbols_per_slot=1, ue_ants=ue_ants, gnb_ants=gnb_ants)
        _check(ret, err, "periodic_association", batch=batch, slot=slot)
        ret, err = c.periodic_cqi_update(
            d_cfrs=d_cfrs, selected_ues=selected_ues,
            symbols_per_slot=1, ue_ants=ue_ants, gnb_ants=gnb_ants)
        _check(ret, err, "periodic_cqi_update", batch=batch, slot=slot)

    # -- stage 3: UE selection, scheduling, CFR fetch, PHY, telemetry

    def _run_slot_pipeline(
        self, batch: int, slot: int, sps: int
    ) -> SlotResult | None:
        """Select and schedule UEs, then run PHY emulation over the slot.

        In CFR mode the CIR fetch happens before scheduling so the scheduler
        sees channel-aware CFR tensors.  In SRS mode scheduling runs first
        on estimated channels, and the fetch runs after for the scheduled
        subset only.  The slot ends with time advance, PHY/channel
        emulation, and telemetry logging over the fetched slot channel.

        Args:
            batch: Current batch index.
            slot: Current slot index.
            sps: Total symbols per slot.

        Returns:
            SlotResult for the completed slot, or None if no UE is
            associated or none was selected.

        Raises:
            EngineError: If any controller call returns a non-zero return
                code, or if no UEs are scheduled in SRS mode.
        """
        c = self._controller
        if c.get_total_associated_users() == 0:
            return None

        candidate_ues, ret, err = c.ue_selection(self._settings.num_tx)
        _check(ret, err, "ue_selection", batch=batch, slot=slot)
        if all(len(u) == 0 for u in candidate_ues):
            return None

        selected_ues = candidate_ues
        slot_channel = None
        ta_applied_cfrs = CFRTensors()
        if c.get_mac_csi() == CSIEnum.CFR:
            slot_channel = self._fetch_slot_channel(batch, slot, candidate_ues)
            ta_applied_cfrs, ret, err = c.apply_time_advance(
                d_tau_mins=_gpu_ptrs(slot_channel.tau_mins),
                d_cfrs=_gpu_ptrs(slot_channel.cfr_tensors),
                selected_ues=candidate_ues,
                symbols_per_slot=sps,
                ue_ants=c.get_ue_panel_el(),
                gnb_ants=c.get_gnb_panel_el(),
                separate_tensor_copy=True,
            )
            _check(ret, err, "apply_time_advance(schedule)", batch=batch, slot=slot)

        scheduled_ues, ret, err = c.schedule(
            cfr_tensors=ta_applied_cfrs,
            candidate_ues=candidate_ues,
            symbols_per_slot=sps,
        )
        _check(ret, err, "schedule", batch=batch, slot=slot)

        if c.get_mac_csi() == CSIEnum.SRS:
            selected_ues = scheduled_ues
            if all(len(u) == 0 for u in scheduled_ues):
                raise EngineError("no UEs scheduled for any RU (SRS mode)",
                                  batch=batch, slot=slot)
            slot_channel = self._fetch_slot_channel(batch, slot, scheduled_ues)

        ta_applied_cfrs, ret, err = c.apply_time_advance(
            d_tau_mins=_gpu_ptrs(slot_channel.tau_mins),
            d_cfrs=_gpu_ptrs(slot_channel.cfr_tensors),
            selected_ues=selected_ues,
            symbols_per_slot=sps,
            ue_ants=c.get_ue_panel_el(),
            gnb_ants=c.get_gnb_panel_el(),
            separate_tensor_copy=False,
        )
        _check(ret, err, "apply_time_advance(emulation)", batch=batch, slot=slot)

        ret, err = c.run_phy_and_chan_emulation(
            cfr_tensors=ta_applied_cfrs, scheduled_ues=selected_ues)
        _check(ret, err, "run_phy_and_chan_emulation", batch=batch, slot=slot)

        ret, err = c.telemetry_logging()
        _check(ret, err, "telemetry_logging", batch=batch, slot=slot)

        return SlotResult(batch=batch, slot=slot, scheduled_ues=selected_ues)

    # ------------------------------------------------------------- helpers

    def _fetch_slot_channel(
        self, batch: int, slot: int, selected_ues: list[list[int]]
    ) -> SlotChannel:
        """Fetch full-slot, full-antenna-pair CFRs for the given UEs.

        Args:
            batch: Current batch index.
            slot: Current slot index.
            selected_ues: Per-RU list of UE indices to include in the fetch.

        Returns:
            SlotChannel containing CFR tensors and tau_min arrays for all
            requested RU-UE pairs across all symbols.
        """
        return self._channel.fetch(ChannelRequest(
            batch=batch, slot=slot,
            selected_rus=list(range(self._settings.num_tx)),
            selected_ues=selected_ues,
            full_antenna_pair=True,
        ))

    def _ant_sizes(self, use_only_first_antenna_pair: bool) -> tuple[int, int]:
        """Return (ue_ants, gnb_ants) based on the antenna pair mode.

        When use_only_first_antenna_pair is True, returns the single-pair
        sizes (1 or 2 depending on polarisation); otherwise returns the
        full panel element counts from the controller.

        Args:
            use_only_first_antenna_pair: True to use single-pair sizes,
                False to use the full panel element counts.

        Returns:
            Tuple of (ue_ants, gnb_ants).
        """
        if not use_only_first_antenna_pair:
            c = self._controller
            return c.get_ue_panel_el(), c.get_gnb_panel_el()
        ue = 2 if self._settings.dual_polarized_rx else 1
        ru = 2 if self._settings.dual_polarized_tx else 1
        return ue, ru

    def drain_telemetry(self) -> tuple[list, list]:
        """Drain and clear the controller's telemetry and CSI report buffers.

        The orchestrator controls flush cadence (frame boundary or last slot
        of batch) and calls this method at those points.

        Returns:
            Tuple of (telemetry_rows, csi_rows), each a list of record
            objects from the controller.  Empty lists when nothing has
            accumulated since the last drain.
        """
        c = self._controller
        telemetry = list(c.telemetry)
        if telemetry:
            c.clear_telemetry()
        csi = list(c.csi_report)
        if csi:
            c.clear_csi_report()
        return telemetry, csi

    def close(self) -> None:
        """Release the controller and clear per-slot state.

        Idempotent: safe to call more than once.
        """
        self._controller = None
