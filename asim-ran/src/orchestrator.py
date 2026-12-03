# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session orchestrator for a single RAN simulation run.

Attaches to a scenario the caller has already started on the DT server:
reads authoritative loop bounds from the server status, drives the
(batch, slot) loop, collects telemetry, and tears down cleanly.
Loop bounds always come from the server after Start — never from the config
file.  Channel fetches are initiated by the engine, not this loop; this
module only dispatches run_slot() and manages the telemetry flush cadence.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path

from src.channel_client import ChannelClient
from src.config.ran_settings import RanSettings
from src.errors import RanError, StartError
from src.ran_engine import RanEngine
from src.telemetry import TelemetrySink

log = logging.getLogger(__name__)

SLOTS_PER_FRAME = 20  # telemetry flush cadence: every 20 slots


@dataclass(frozen=True)
class SessionInfo:
    """Server-authoritative facts established after a successful Start call.

    Attributes:
        num_rus: Number of RUs in the loaded scenario.
        num_ues: Number of UEs in the loaded scenario.
        total_batches: Total number of batches to simulate.
        slots_per_batch: Number of slots in each batch.
        samples_per_slot: OFDM symbols per slot (from the scenario, not
            the server, since the server does not expose this field).
        server_gpu_uuid: GPU UUID reported by the server, or None if the
            server did not include it in the status response.
    """

    num_rus: int
    num_ues: int
    total_batches: int
    slots_per_batch: int
    samples_per_slot: int
    server_gpu_uuid: str | None = None


@dataclass
class RunReport:
    """Summary returned by RanOrchestrator.run_simulation().

    Attributes:
        slots_completed: Number of slots that finished successfully.
        total_slots: Total slots planned for the session
            (total_batches * slots_per_batch).
        aborted: True if the run ended due to an error.
        error: The RanError that caused the abort, or None on success.
        telemetry_manifest: Path to the provenance manifest written by the
            telemetry sink, or None if the sink was never flushed.
    """

    slots_completed: int
    total_slots: int
    aborted: bool
    error: RanError | None
    telemetry_manifest: Path | None


class RanOrchestrator:
    """Drives a complete simulation session from config to teardown.

    Constructs all components (ChannelClient, RanEngine, TelemetrySink)
    after a successful Start and tears them down on exit, even when an
    error occurs mid-run.
    """

    def __init__(
        self,
        settings: RanSettings,
        aodt_client,
        output_dir: Path | str,
        ctrl_config_path: Path | str,
        run_id: str,
        provenance: dict[str, str] | None = None,
    ) -> None:
        """Store the session inputs; components are built lazily in start().

        The caller owns the server session: connect the client and start a
        scenario (DigitalTwinClient.start) before run_simulation().  The
        settings must match that scenario; src.config.scenario_yaml reads
        them from the very YAML the caller sent — see main.py.

        Args:
            settings: RanSettings matching the started scenario.  Loop
                shape fields (num_batch, num_slots) are overridden from the
                server status.
            aodt_client: Connected DigitalTwinClient with a started scenario.
            output_dir: Directory for telemetry and provenance artifacts.
            ctrl_config_path: Path to config_ran.json, forwarded to
                RanEngine for pre-validation and BECtrl initialisation.
            run_id: Unique identifier for this run (telemetry, provenance).
            provenance: Optional {name: text} inputs to snapshot into the
                run's inputs_snapshot/ (e.g. scenario.py and the
                scenario YAML the caller sent).
        """
        self._settings = settings
        self._run_id = run_id
        self._provenance = dict(provenance or {})
        self._aodt_client = aodt_client
        self._output_dir = Path(output_dir)
        self._ctrl_config_path = Path(ctrl_config_path)
        self._ran_engine: RanEngine | None = None
        self._telemetry_sink: TelemetrySink | None = None
        self._session: SessionInfo | None = None
        self._shut_down = False

    # ---------------------------------------------------------------- run

    def run_simulation(self) -> RunReport:
        """Run the full simulation session and return a summary.

        Calls start(), iterates the (batch, slot) loop via run_slot(), and
        always calls shutdown().  Catches RanError and returns it in the
        report rather than re-raising.  The report (and the telemetry
        manifest flush inside it) is built only after shutdown, so the final
        telemetry drain is never lost.

        Returns:
            RunReport with slot counts, abort status, and telemetry manifest
            path.
        """
        slots_done = 0
        error: RanError | None = None
        try:
            session = self.start()
            for batch in range(session.total_batches):
                for slot in range(session.slots_per_batch):
                    self.run_slot(batch, slot)
                    slots_done += 1
        except RanError as exc:
            log.error("run aborted: %s", exc)
            error = exc
        finally:
            self.shutdown()

        total = (self._session.total_batches * self._session.slots_per_batch
                 if self._session else 0)
        return RunReport(slots_done, total, aborted=error is not None,
                         error=error, telemetry_manifest=self._manifest())

    # -------------------------------------------------------- lifecycle

    def start(self) -> SessionInfo:
        """Attach to the started scenario and build all session components.

        Reads authoritative loop bounds (batches, slots per batch) from the
        server status.  Constructs ChannelClient, RanEngine, and
        TelemetrySink and records config provenance.

        Returns:
            SessionInfo with server-authoritative scenario metadata.

        Raises:
            StartError: If no scenario is loaded, the scenario is not in
                slot/symbol mode, or its RU/UE counts do not match settings.
            ConfigError: If config_ran.json fails pre-validation.
        """
        session = self._read_scenario_status()
        self._session = session
        log.info(
            "session: rus=%d ues=%d batches=%d slots/batch=%d samples/slot=%d",
            session.num_rus, session.num_ues, session.total_batches,
            session.slots_per_batch, session.samples_per_slot,
        )

        settings = self._session_settings(session)

        sink = TelemetrySink(self._output_dir, run_id=self._run_id)
        for name, text in self._provenance.items():
            sink.record_config_provenance(name, text)
        sink.record_config_provenance("config_ran.json",
                                      self._ctrl_config_path.read_text())
        self._telemetry_sink = sink

        channel = ChannelClient(self._aodt_client, session, settings)
        engine = RanEngine(settings, channel_provider=channel,
                           ctrl_config_path=self._ctrl_config_path)
        self._ran_engine = engine

        record = engine.initialize()
        sink.write_ran_config(record.ran_config_db)
        sink.event("session_started", mac_csi=record.mac_csi,
                   num_rus=session.num_rus, num_ues=session.num_ues)
        return session

    def run_slot(self, batch: int, slot: int) -> None:
        """Run one slot through the engine.

        Flushes telemetry at frame boundaries (every 20 slots) and at the
        last slot of each batch.

        Args:
            batch: Current batch index.
            slot: Current slot index within the batch.
        """
        assert self._ran_engine is not None and self._session is not None
        session = self._session

        result = self._ran_engine.run_slot(batch, slot)
        if result is not None and self._telemetry_sink is not None:
            is_frame_boundary = slot % SLOTS_PER_FRAME == SLOTS_PER_FRAME - 1
            is_last_slot = slot == session.slots_per_batch - 1
            if is_frame_boundary or is_last_slot:
                telemetry, csi = self._ran_engine.drain_telemetry()
                self._telemetry_sink.write_rows(telemetry, csi)

    def shutdown(self) -> None:
        """Tear down the engine and flush the telemetry sink.

        Idempotent: safe to call more than once.  Drains any remaining
        telemetry before closing the engine and flushing the sink.  Errors
        during the final drain are logged but not re-raised.
        """
        if self._shut_down:
            return
        self._shut_down = True
        if self._ran_engine is not None:
            try:
                telemetry, csi = self._ran_engine.drain_telemetry()
                if self._telemetry_sink is not None and (telemetry or csi):
                    self._telemetry_sink.write_rows(telemetry, csi)
            except Exception:
                log.exception("final telemetry drain failed")
            self._ran_engine.close()
        if self._telemetry_sink is not None:
            self._telemetry_sink.event("session_ended")
            self._telemetry_sink.flush()

    # --------------------------------------------------------------- private

    def _read_scenario_status(self) -> SessionInfo:
        """Query get_status() and return a SessionInfo.

        The aodt_client binding returns a dict with scenario_loaded, num_rus,
        num_ues, total_batches, is_slot_symbol_mode, and
        num_slots_or_timesteps_per_batch.

        Returns:
            SessionInfo populated from the server status response.

        Raises:
            StartError: If the status call fails, the scenario is not loaded,
                or the scenario is not in slot/symbol mode.
        """
        try:
            status = self._aodt_client.get_status()
        except RuntimeError as exc:
            raise StartError("get_status raised", error=str(exc)) from exc
        if not status.get("scenario_loaded", False):
            raise StartError("scenario not loaded after start "
                             "(check the streamed dt_server.log)")
        if not status.get("is_slot_symbol_mode", False):
            raise StartError("RAN runs require slot/symbol mode")
        return SessionInfo(
            num_rus=status["num_rus"],
            num_ues=status["num_ues"],
            total_batches=status["total_batches"],
            slots_per_batch=status["num_slots_or_timesteps_per_batch"],
            samples_per_slot=self._settings.samples_per_slot,
            # The aodt_client binding does not expose a negotiated server GPU
            # UUID yet.
            server_gpu_uuid=None,
        )

    def _session_settings(self, session: SessionInfo) -> RanSettings:
        """Return settings with the server-authoritative loop shape applied.

        Cross-checks the caller-supplied RU/UE identity against the counts
        the server reports for the loaded scenario, then overrides the loop
        shape (num_batch, num_slots) with the status values.

        The server may report fewer UEs than the scenario configures: SUMO
        drops procedural UEs whose spawn point collides with a building.
        That case is accepted with a warning; see _trim_dropped_ues for
        which UEs are kept.

        Args:
            session: SessionInfo read from the server after Start.

        Returns:
            RanSettings ready for RanEngine.

        Raises:
            StartError: If the server RU count does not match the supplied
                settings, or the server UE count cannot be explained by
                dropped procedural UEs.
        """
        settings = self._settings
        if session.num_rus != settings.num_tx:
            raise StartError("server RU count does not match settings",
                             server=session.num_rus, settings=settings.num_tx)
        if session.num_ues > settings.num_rx:
            raise StartError("server UE count exceeds settings",
                             server=session.num_ues, settings=settings.num_rx)
        if session.num_ues < settings.num_rx:
            settings = _trim_dropped_ues(settings, session.num_ues)
        return replace(settings,
                       num_batch=session.total_batches,
                       num_slots=session.slots_per_batch)

    def _manifest(self) -> Path | None:
        """Return the telemetry manifest path, flushing the sink if needed.

        Returns:
            Path to the provenance manifest, or None if the sink was never
            initialised.
        """
        return self._telemetry_sink.flush() if self._telemetry_sink is not None else None


def _trim_dropped_ues(settings: RanSettings, num_ues: int) -> RanSettings:
    """Return settings reduced to the UEs the server actually loaded.

    Mirrors the server (mobility_model.utils.clean_actor_ids): manual UEs
    are never dropped, the surviving procedural UEs are renumbered to the
    lowest free ids, and all UEs are then sorted by id.  So the kept ids
    are the manual ids plus the lowest ``num_ues - num_manual`` procedural
    ids, and the per-UE lists are filtered to those ids in id order.

    Args:
        settings: Scenario settings with the configured UE set.
        num_ues: UE count the server reports.

    Returns:
        Settings with num_rx == num_ues and matching per-UE lists.

    Raises:
        StartError: If more UEs are missing than there are procedural UEs.
    """
    num_manual = settings.num_rx - len(settings.procedural_ue_ids)
    survivors = num_ues - num_manual
    if survivors < 0:
        raise StartError("server dropped more UEs than the scenario has procedural UEs",
                         server=num_ues, settings=settings.num_rx,
                         procedural=len(settings.procedural_ue_ids))
    dropped = settings.procedural_ue_ids[survivors:]
    log.warning("server reports %d UEs but the scenario has %d; SUMO drops "
                "procedural UEs on building collision, dropping UE ids %s",
                num_ues, settings.num_rx, dropped)
    keep = [i for i, uid in enumerate(settings.ue_id_mapping) if uid not in set(dropped)]
    return replace(settings,
                   num_rx=num_ues,
                   ue_id_mapping=[settings.ue_id_mapping[i] for i in keep],
                   bler_target=[settings.bler_target[i] for i in keep],
                   ue_power=[settings.ue_power[i] for i in keep],
                   procedural_ue_ids=settings.procedural_ue_ids[:survivors])
