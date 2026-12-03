# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scenario script -> builder YAML -> RanSettings tests.

The YAML under test is what examples/basic_1ru_1ue/scenario.py produces (see
conftest.scenario_yaml); mutations of that document exercise the checks.
"""

import copy
from pathlib import Path

import pytest
import yaml

from src.config.scenario import load_scenario_yaml
from src.config.scenario_yaml import build_ran_settings
from src.errors import ConfigError
from tests.conftest import EXAMPLES, SCENARIO_SCRIPT, requires_aodt_builder, snapshot_text


def _scenario_attrs(doc: dict) -> dict:
    return doc["sim"]["Scenario"]["update"][0]["attributes"]


def _panel(doc: dict, panel_id: int) -> dict:
    return [e for e in doc["sim"]["Panels"]["update"] if e["ids"] == [panel_id]][0]["attributes"]


def _read(doc: dict):
    return build_ran_settings(yaml.safe_dump(doc, sort_keys=False))


@pytest.fixture
def doc(scenario_yaml) -> dict:
    return yaml.safe_load(scenario_yaml)


@requires_aodt_builder
def test_snapshot_matches_scenario_script():
    """tests/assets/scenario_1ru_1ue.yml is the script's output; regenerate when this fails."""
    live = yaml.safe_load(load_scenario_yaml(SCENARIO_SCRIPT))
    assert yaml.safe_load(snapshot_text()) == live


def test_example_reads_into_settings(scenario_yaml):
    s = build_ran_settings(scenario_yaml, source=SCENARIO_SCRIPT)
    assert s.sim_id == "ran_basic_1ru_1ue"
    assert (s.num_batch, s.num_slots, s.samples_per_slot) == (1, 1, 1)
    assert s.frequency_center == 3.6e9
    assert s.subcarrier_spacing == 30_000
    assert s.fft_size == 4096
    assert s.gnb_bw == 100_000_000
    assert s.gnb_power[0] == pytest.approx(19.9526, rel=1e-4)  # 43 dBm
    assert s.ue_power[0] == pytest.approx(0.398107, rel=1e-4)  # 26 dBm
    assert s.max_num_paths_per_ant_pair == 1024
    # gNB panel 2x1 dual-pol -> nh=2 locations, nv=2 pol; UE 1x2 dual-pol
    assert (s.gnb_panel_nh, s.gnb_panel_nv, s.gnb_panel_el) == (2, 2, 4)
    assert (s.ue_panel_nh, s.ue_panel_nv, s.ue_panel_el) == (2, 2, 4)
    assert s.dual_polarized_tx and s.dual_polarized_rx
    assert (s.num_tx, s.num_rx) == (1, 1)
    assert s.ru_id_mapping == [1] and s.ue_id_mapping == [1]
    assert s.bler_target == [0.1]
    assert s.du_id_mapping == [1] and s.du_ru_assoc == [[0]]


@requires_aodt_builder
@pytest.mark.parametrize("name,expect", [
    ("basic_1ru_1ue", dict(rus=[1], ues=[1], slots=1, sym=1, gnb_el=4)),
    ("basic_1ru_1ue_64t64r", dict(rus=[1], ues=[1], slots=20, sym=1, gnb_el=64)),
    ("basic_2ru_4ue", dict(rus=[1, 2], ues=[1, 2, 3, 4], slots=20, sym=14, gnb_el=4)),
    ("basic_1ru_10ue_procedural",
     dict(rus=[1], ues=list(range(1, 11)), slots=20, sym=14, gnb_el=4)),
])
def test_all_examples_end_to_end(name, expect):
    s = build_ran_settings(load_scenario_yaml(EXAMPLES / name / "scenario.py"))
    assert s.sim_id == f"ran_{name}"
    assert s.ru_id_mapping == expect["rus"] and s.ue_id_mapping == expect["ues"]
    assert (s.num_slots, s.samples_per_slot, s.gnb_panel_el) == (
        expect["slots"], expect["sym"], expect["gnb_el"])
    assert s.du_ru_assoc == [list(range(len(expect["rus"])))]


def test_duration_interval_mode_is_rejected(doc):
    _scenario_attrs(doc)["sim_simulation_mode"] = 0
    with pytest.raises(ConfigError, match="sim_simulation_mode: 1"):
        _read(doc)


def test_missing_mode_is_rejected(doc):
    del _scenario_attrs(doc)["sim_simulation_mode"]
    with pytest.raises(ConfigError, match="sim_simulation_mode"):
        _read(doc)


def test_zero_slots_is_rejected(doc):
    _scenario_attrs(doc)["sim_slots_per_batch"] = 0
    with pytest.raises(ConfigError, match="sim_slots_per_batch"):
        _read(doc)


def test_missing_required_attribute_names_it(doc):
    del doc["sim"]["RUs"]["update"][0]["attributes"]["aerial_gnb_carrier_freq"]
    with pytest.raises(ConfigError, match="aerial_gnb_carrier_freq"):
        _read(doc)


def test_missing_panel_geometry_is_rejected(doc):
    gnb_panel_id = _scenario_attrs(doc)["sim_gnb_panel_type"]
    doc["sim"]["Panels"]["update"] = [
        e for e in doc["sim"]["Panels"]["update"] if e["ids"] != [gnb_panel_id]]
    with pytest.raises(ConfigError, match=f"panel {gnb_panel_id}"):
        _read(doc)


def test_defaults_for_fft_and_scs(doc):
    attrs = doc["sim"]["RUs"]["update"][0]["attributes"]
    del attrs["aerial_gnb_fft_size"], attrs["aerial_gnb_subcarrier_spacing"]
    s = _read(doc)
    assert (s.fft_size, s.subcarrier_spacing) == (4096, 30_000)


def _two_rus(doc: dict) -> dict:
    doc = copy.deepcopy(doc)
    rus = doc["sim"]["RUs"]
    rus["add"].append({"id": 2, "position": {"pos": {"lat": 35.664, "lon": 139.746}}})
    rus["update"][0]["ids"] = [1, 2]
    return doc


def test_two_rus_share_one_du(doc):
    s = _read(_two_rus(doc))
    assert s.ru_id_mapping == [1, 2]
    assert s.du_ru_assoc == [[0, 1]]
    assert len(s.gnb_power) == 2


def test_rus_with_different_power_are_rejected(doc):
    doc = _two_rus(doc)
    doc["sim"]["RUs"]["update"].append(
        {"ids": [2], "attributes": {"aerial_gnb_radiated_power": 40.0}})
    with pytest.raises(ConfigError, match="same 'aerial_gnb_radiated_power'"):
        _read(doc)


def test_update_entries_apply_in_order_and_wildcard(doc):
    doc = _two_rus(doc)
    # a later wildcard entry overrides the per-id value for every RU
    doc["sim"]["RUs"]["update"].append(
        {"ids": ["*"], "attributes": {"aerial_gnb_radiated_power": 40.0}})
    assert _read(doc).gnb_power[0] == pytest.approx(10.0, rel=1e-6)  # 40 dBm


def test_bler_target_is_the_fixed_default_for_every_ue(doc):
    doc["sim"]["UEs"]["add"].append({"id": 2, "waypoints": []})
    doc["sim"]["UEs"]["update"][0]["ids"] = [1, 2]
    # a per-UE attribute, if a scenario still carries one, is ignored
    doc["sim"]["UEs"]["update"].append(
        {"ids": [2], "attributes": {"aerial_ue_bler_target": 0.05}})
    assert _read(doc).bler_target == [0.1, 0.1]


def test_duplicate_ids_rejected(doc):
    doc["sim"]["UEs"]["add"].append({"id": 1})
    with pytest.raises(ConfigError, match="UE ids must be unique"):
        _read(doc)


def test_no_ues_at_all_rejected(doc):
    doc["sim"]["UEs"] = {"default": "test_data/assets/ue.json"}
    with pytest.raises(ConfigError, match="sim.UEs.add"):
        _read(doc)


# ---------------------------------------------------------- procedural UEs


def _procedural_only(doc: dict, n: int) -> dict:
    """The document with its manual UE removed and n procedural UEs."""
    doc = copy.deepcopy(doc)
    doc["sim"]["UEs"] = {"default": "test_data/assets/ue.json"}
    _scenario_attrs(doc)["sim_num_procedural_ues"] = n
    _scenario_attrs(doc)["sim_perc_indoor_procedural_ues"] = 0.0
    return doc


def test_procedural_ues_only(doc):
    s = _read(_procedural_only(doc, 3))
    assert s.num_rx == 3 and s.ue_id_mapping == [1, 2, 3]
    # asset default 26 dBm; panel from sim_ue_panel_type (4T4R)
    assert s.ue_power == pytest.approx([0.398107] * 3, rel=1e-4)
    assert s.bler_target == [0.1] * 3
    assert s.ue_panel_el == 4 and s.dual_polarized_rx


def test_procedural_ues_fill_the_free_ids_and_all_ues_are_sorted(doc):
    # manual UEs 2 and 5 (declared out of order) + 3 procedural -> ids 1..5,
    # the procedural ones taking 1, 3, 4 (the server's clean_actor_ids rule)
    doc["sim"]["UEs"]["add"] = [{"id": 5, "waypoints": []}, {"id": 2, "waypoints": []}]
    doc["sim"]["UEs"]["update"][0]["ids"] = [2, 5]
    _scenario_attrs(doc)["sim_num_procedural_ues"] = 3
    s = _read(doc)
    assert s.ue_id_mapping == [1, 2, 3, 4, 5]
    assert s.num_rx == 5 and len(s.ue_power) == len(s.bler_target) == 5
    assert s.procedural_ue_ids == [1, 3, 4]


def test_procedural_ues_need_the_scenario_ue_panel(doc):
    doc = _procedural_only(doc, 2)
    del _scenario_attrs(doc)["sim_ue_panel_type"]
    with pytest.raises(ConfigError, match="sim_ue_panel_type"):
        _read(doc)


def test_manual_ue_power_must_match_the_procedural_asset(doc):
    doc["sim"]["UEs"]["update"][0]["attributes"]["aerial_ue_radiated_power"] = 23.0
    _scenario_attrs(doc)["sim_num_procedural_ues"] = 2
    with pytest.raises(ConfigError, match="same radiated power as the procedural"):
        _read(doc)


def test_procedural_ue_count_zero_is_the_manual_case(doc):
    _scenario_attrs(doc)["sim_num_procedural_ues"] = 0
    assert _read(doc).ue_id_mapping == [1]
    _scenario_attrs(doc)["sim_num_procedural_ues"] = -1
    with pytest.raises(ConfigError, match="sim_num_procedural_ues"):
        _read(doc)


@pytest.mark.parametrize(
    "section,key,value,match",
    [
        ("Scenario", "sim_samples_per_slot", 7, "sim_samples_per_slot"),
        ("Scenario", "sim_em_max_num_paths_per_ant_pair", 0, "max_num_paths"),
        ("Scenario", "sim_batches", 0, "sim_batches"),
        ("RUs", "aerial_gnb_fft_size", 2048, "fft_size"),
        ("RUs", "aerial_gnb_subcarrier_spacing", 15.0, "subcarrier_spacing"),
    ],
)
def test_v1_limits_rejected(doc, section, key, value, match):
    doc["sim"][section]["update"][0]["attributes"][key] = value
    with pytest.raises(ConfigError, match=match):
        _read(doc)


def test_ue_panel_must_be_4t4r(doc):
    _panel(doc, _scenario_attrs(doc)["sim_ue_panel_type"])["num_loc_antenna_horz"] = 2  # 2x2 dual-pol = 8
    with pytest.raises(ConfigError, match="4T4R"):
        _read(doc)


def test_gnb_panel_64t64r_accepted(doc):
    _panel(doc, _scenario_attrs(doc)["sim_gnb_panel_type"]).update(
        {"num_loc_antenna_horz": 8, "num_loc_antenna_vert": 4})
    assert _read(doc).gnb_panel_el == 64


def test_bad_yaml_text():
    with pytest.raises(ConfigError, match="mapping"):
        build_ran_settings("- just\n- a list\n")
    with pytest.raises(ConfigError, match="not valid YAML"):
        build_ran_settings("db: [unclosed")
    with pytest.raises(ConfigError, match="db.sim_id"):
        build_ran_settings("sim: {}\n")
