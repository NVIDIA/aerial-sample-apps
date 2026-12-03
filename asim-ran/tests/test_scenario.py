# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scenario script loading (src.config.scenario) and the bundled examples."""

import sys
import types
from pathlib import Path

import pytest
import yaml

from src.config.scenario import load_scenario_yaml
from tests.fake_config_module import make_fake_config_module

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
EXAMPLE_NAMES = ["basic_1ru_1ue", "basic_1ru_1ue_64t64r", "basic_2ru_4ue",
                 "basic_1ru_10ue_procedural"]


@pytest.fixture
def fake_aodt_client(monkeypatch):
    """Install a fake aodt_client package so example scripts import without the native build."""
    fake = make_fake_config_module()
    pkg = types.ModuleType("aodt_client")
    pkg.config = fake
    monkeypatch.setitem(sys.modules, "aodt_client", pkg)
    monkeypatch.setitem(sys.modules, "aodt_client.config", fake)
    return fake


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_examples_build_yaml(fake_aodt_client, name):
    text = load_scenario_yaml(EXAMPLES / name / "scenario.py")
    assert isinstance(text, str) and yaml.safe_load(text)  # a non-empty document


def test_examples_drive_the_builder(fake_aodt_client):
    load_scenario_yaml(EXAMPLES / "basic_2ru_4ue" / "scenario.py")
    builder = fake_aodt_client.SimConfig.last
    assert builder.created_with["mode"] == "EM"
    assert builder.created_with["asset_config"].endswith("basic_2ru_4ue/assets.yml")
    assert [ru.id() for ru in builder.rus] == [1, 2]
    assert [ue.id() for ue in builder.ues] == [1, 2, 3, 4]
    names = builder.call_names()
    assert "set_timeline" in names and "enable_wideband" in names
    assert len(fake_aodt_client.created_panels) == 2


def test_procedural_example_drives_the_spawn_zone(fake_aodt_client):
    load_scenario_yaml(EXAMPLES / "basic_1ru_10ue_procedural" / "scenario.py")
    builder = fake_aodt_client.SimConfig.last
    calls = dict(builder.calls)
    assert builder.ues == [] and [ru.id() for ru in builder.rus] == [1]
    assert calls["set_num_procedural_ues"]["args"] == (10,)
    assert len(calls["add_spawn_zone"]["args"][0]) == 4
    assert calls["set_ue_speed"] == {"args": (), "min_speed": 1.0, "max_speed": 3.0}


def test_64t64r_example_caps_em_vram(fake_aodt_client):
    load_scenario_yaml(EXAMPLES / "basic_1ru_1ue_64t64r" / "scenario.py")
    calls = dict(fake_aodt_client.SimConfig.last.calls)
    assert calls["set_em_solver_footprint"]["vram_budget_bytes"] == 25_000_000_000


def _script(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "scenario.py"
    path.write_text(body)
    return path


def test_script_errors_surface_as_python_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_scenario_yaml(Path("/nonexistent/scenario.py"))
    with pytest.raises(KeyError, match="build"):
        load_scenario_yaml(_script(tmp_path, "x = 1\n"))
    with pytest.raises(ZeroDivisionError):
        load_scenario_yaml(_script(tmp_path, "1 / 0\n"))
    with pytest.raises(RuntimeError, match="boom"):
        load_scenario_yaml(_script(tmp_path, "def build():\n    raise RuntimeError('boom')\n"))


def test_build_returns_text_verbatim(tmp_path):
    body = "def build():\n    return 'db:\\n  sim_id: x\\n'\n"
    assert load_scenario_yaml(_script(tmp_path, body)) == "db:\n  sim_id: x\n"


def test_non_string_result_is_caught_downstream(tmp_path):
    from src.config.scenario_yaml import build_ran_settings
    from src.errors import ConfigError

    text = load_scenario_yaml(_script(tmp_path, "def build():\n    return None\n"))
    with pytest.raises(ConfigError, match="non-empty string"):
        build_ran_settings(text)
