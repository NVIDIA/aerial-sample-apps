# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""config_ran.json pre-validation tests."""

import json
from pathlib import Path

import pytest

from src.config.ctrl_config import validate_ctrl_config
from src.errors import ConfigError

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_ctrl_config_example_passes():
    raw = validate_ctrl_config(EXAMPLES / "basic_1ru_1ue" / "config_ran.json")
    assert raw["MAC CSI"] in ("CFR", "SRS")


@pytest.mark.parametrize(
    "key,value",
    [
        ("pusch channel estimation", "ML"),
        ("srs channel estimation", "ML"),
        ("MCS selection mode", "DRL"),
    ],
)
def test_ctrl_config_fails_closed_on_modelless_modes(tmp_path, key, value):
    raw = json.loads((EXAMPLES / "basic_1ru_1ue" / "config_ran.json").read_text())
    raw[key] = value
    bad = tmp_path / "config_ran.json"
    bad.write_text(json.dumps(raw))
    with pytest.raises(ConfigError, match="not supported"):
        validate_ctrl_config(bad)


def test_ctrl_config_srs_mode_is_valid(tmp_path):
    # Both CSI modes are supported — SRS must NOT be rejected.
    raw = json.loads((EXAMPLES / "basic_1ru_1ue" / "config_ran.json").read_text())
    raw["MAC CSI"] = "SRS"
    path = tmp_path / "config_ran.json"
    path.write_text(json.dumps(raw))
    assert validate_ctrl_config(path)["MAC CSI"] == "SRS"


def test_ctrl_config_missing_or_invalid(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        validate_ctrl_config(tmp_path / "missing.json")
    bad = tmp_path / "config_ran.json"
    bad.write_text("{not json")
    with pytest.raises(ConfigError, match="not valid JSON"):
        validate_ctrl_config(bad)
