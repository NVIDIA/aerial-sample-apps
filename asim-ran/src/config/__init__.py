# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""User-owned configuration layer.

Two user-owned inputs:

- ``scenario.py`` — what to simulate.  A Python script that authors the AODT
  scenario with the aodt_client config builder and returns it as the YAML
  string the server takes (:mod:`src.config.scenario`).  The RAN settings
  are read back out of that YAML (:mod:`src.config.scenario_yaml`) into
  :class:`src.config.ran_settings.RanSettings`.
- ``config_ran.json`` — how the RAN controller behaves.  Loaded directly by
  BECtrl (C++); pre-validated here (:mod:`src.config.ctrl_config`) before
  the controller is constructed.
"""

from src.config.ctrl_config import validate_ctrl_config
from src.config.ran_settings import RanSettings
from src.config.scenario import load_scenario_yaml
from src.config.scenario_yaml import build_ran_settings

__all__ = [
    "RanSettings",
    "load_scenario_yaml",
    "build_ran_settings",
    "validate_ctrl_config",
]
