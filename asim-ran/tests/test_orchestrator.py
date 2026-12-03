# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Orchestrator session-flow tests against a stub aodt_client.

Pins the aodt_client call shapes (start(yaml) -> bool, get_status() -> dict)
and the session lifecycle: start -> loop -> shutdown, telemetry cadence,
and abort behavior.  RanEngine and the YAML renderer are replaced with
fakes via monkeypatch; no native modules are needed.
"""

import logging
from dataclasses import replace
from pathlib import Path

import pytest

import src.orchestrator as orchestrator_mod
from src.config.scenario_yaml import build_ran_settings
from src.errors import EngineError, StartError
from src.orchestrator import RanOrchestrator
from src.ran_engine import SlotResult

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


class StubDtClient:
    """Mimics the aodt_client DigitalTwinClient surface the orchestrator uses."""

    def __init__(self, num_rus=1, num_ues=1, total_batches=1,
                 slots_per_batch=1, loaded=True, slot_mode=True) -> None:
        self.started_with: str | None = None
        self._status = {
            "scenario_loaded": loaded,
            "num_rus": num_rus,
            "num_ues": num_ues,
            "total_batches": total_batches,
            "is_slot_symbol_mode": slot_mode,
            "num_slots_or_timesteps_per_batch": slots_per_batch,
        }

    def start(self, yaml_content: str) -> bool:
        self.started_with = yaml_content
        return True

    def get_status(self) -> dict:
        return dict(self._status)


class FakeEngine:
    """Stands in for RanEngine: emits a SlotResult on each last symbol."""

    instances: list = []

    def __init__(self, settings, channel_provider, ctrl_config_path) -> None:
        self.settings = settings
        self.slots_run: list[tuple[int, int]] = []
        self.closed = False
        FakeEngine.instances.append(self)

    def initialize(self):
        from src.ran_engine import RanConfigRecord

        return RanConfigRecord(mac_csi="CFR", ue_panel_el=4, gnb_panel_el=4,
                               ran_config_db={"k": "v"}, ctrl_config={})

    def run_slot(self, batch, slot):
        self.slots_run.append((batch, slot))
        return SlotResult(batch=batch, slot=slot, scheduled_ues=[[0]])

    def drain_telemetry(self):
        return [{"m": 1}], [{"c": 2}]

    def close(self):
        self.closed = True


@pytest.fixture
def patched(monkeypatch):
    FakeEngine.instances = []
    monkeypatch.setattr(orchestrator_mod, "RanEngine", FakeEngine)
    return None


def _orchestrator(tmp_path, client, scenario_yaml, name="basic_1ru_1ue"):
    settings = build_ran_settings(scenario_yaml)
    return RanOrchestrator(
        settings=settings,
        aodt_client=client,
        output_dir=tmp_path / "out",
        ctrl_config_path=EXAMPLES / name / "config_ran.json",
        run_id=settings.sim_id,
        provenance={"scenario.py": "# test"},
    )


def test_full_run_1ru_1ue(patched, tmp_path, scenario_yaml):
    client = StubDtClient()
    report = _orchestrator(tmp_path, client, scenario_yaml).run_simulation()
    assert not report.aborted and report.error is None
    assert report.slots_completed == 1 and report.total_slots == 1
    # The caller owns client.start(); the orchestrator never calls it.
    assert client.started_with is None
    engine = FakeEngine.instances[0]
    assert engine.slots_run == [(0, 0)]
    assert engine.closed
    assert report.telemetry_manifest is not None
    assert report.telemetry_manifest.exists()


def test_scenario_not_loaded_raises(patched, tmp_path, scenario_yaml):
    client = StubDtClient(loaded=False)
    report = _orchestrator(tmp_path, client, scenario_yaml).run_simulation()
    assert report.aborted
    assert isinstance(report.error, StartError)


def test_non_slot_mode_rejected(patched, tmp_path, scenario_yaml):
    client = StubDtClient(slot_mode=False)
    with pytest.raises(StartError, match="slot/symbol mode"):
        _orchestrator(tmp_path, client, scenario_yaml).start()


def test_count_mismatch_aborts(patched, tmp_path, scenario_yaml):
    # server says 3 RUs, settings has 1 -> StartError inside start()
    client = StubDtClient(num_rus=3)
    report = _orchestrator(tmp_path, client, scenario_yaml).run_simulation()
    assert report.aborted
    assert "RU count" in str(report.error)


def test_more_ues_than_settings_aborts(patched, tmp_path, scenario_yaml):
    client = StubDtClient(num_ues=3)
    report = _orchestrator(tmp_path, client, scenario_yaml).run_simulation()
    assert report.aborted
    assert "UE count exceeds" in str(report.error)


def test_fewer_ues_than_settings_warns_and_trims(patched, tmp_path, scenario_yaml, caplog):
    # manual UE 100 plus procedural UEs 1..3; SUMO dropped one procedural UE.
    # The server keeps the manual UE and renumbers survivors to the lowest
    # free ids, so the loaded set is [1, 2, 100].
    settings = replace(build_ran_settings(scenario_yaml), num_rx=4,
                       ue_id_mapping=[1, 2, 3, 100], procedural_ue_ids=[1, 2, 3],
                       bler_target=[0.1, 0.1, 0.1, 0.5],
                       ue_power=[0.2, 0.2, 0.2, 0.9])
    orch = RanOrchestrator(
        settings=settings, aodt_client=StubDtClient(num_ues=3),
        output_dir=tmp_path / "out",
        ctrl_config_path=EXAMPLES / "basic_1ru_1ue" / "config_ran.json",
        run_id=settings.sim_id, provenance={},
    )
    with caplog.at_level(logging.WARNING, logger="src.orchestrator"):
        report = orch.run_simulation()
    assert not report.aborted
    assert "dropping UE ids [3]" in caplog.text
    used = FakeEngine.instances[0].settings
    assert used.num_rx == 3
    assert used.ue_id_mapping == [1, 2, 100]
    assert used.bler_target == [0.1, 0.1, 0.5]
    assert used.ue_power == [0.2, 0.2, 0.9]
    assert used.procedural_ue_ids == [1, 2]


def test_more_ues_missing_than_procedural_aborts(patched, tmp_path, scenario_yaml):
    # 2 manual UEs, 1 procedural; server reports 1 -> a manual UE is missing
    settings = replace(build_ran_settings(scenario_yaml), num_rx=3,
                       ue_id_mapping=[1, 5, 6], procedural_ue_ids=[1],
                       bler_target=[0.1] * 3, ue_power=[0.2] * 3)
    orch = RanOrchestrator(
        settings=settings, aodt_client=StubDtClient(num_ues=1),
        output_dir=tmp_path / "out",
        ctrl_config_path=EXAMPLES / "basic_1ru_1ue" / "config_ran.json",
        run_id=settings.sim_id, provenance={},
    )
    report = orch.run_simulation()
    assert report.aborted
    assert "more UEs than the scenario has procedural" in str(report.error)


def test_engine_error_mid_run_aborts_cleanly(patched, tmp_path, monkeypatch, scenario_yaml):
    client = StubDtClient(slots_per_batch=3)

    def boom(self, batch, slot):
        if slot == 1:
            raise EngineError("schedule failed", batch=batch, slot=slot)
        return None

    monkeypatch.setattr(FakeEngine, "run_slot", boom)
    orch = _orchestrator(tmp_path, client, scenario_yaml)
    report = orch.run_simulation()
    assert report.aborted
    assert report.slots_completed == 1  # slot 0 done, slot 1 failed
    assert FakeEngine.instances[0].closed  # shutdown ran


def test_shutdown_idempotent(patched, tmp_path, scenario_yaml):
    orch = _orchestrator(tmp_path, StubDtClient(), scenario_yaml)
    orch.run_simulation()
    orch.shutdown()  # second call must be a no-op
    orch.shutdown()

