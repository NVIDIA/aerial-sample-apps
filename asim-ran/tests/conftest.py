# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures: the scenario YAML comes from the example scenario script.

Tests follow the same paradigm as users do — a scenario script drives the
aodt_client config builder and returns the YAML.  When the builder is
importable (a source build under BUILD_DIR/aodt_client/pysite, or an
installed aodt_client) the YAML is produced live from
examples/basic_1ru_1ue/scenario.py; otherwise the checked-in snapshot
tests/assets/scenario_1ru_1ue.yml of that same output is used, so the suite
also runs without the native build.  Set ASIM_RAN_TESTS_SNAPSHOT=1 to force
the snapshot.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "examples"
SCENARIO_SCRIPT = EXAMPLES / "basic_1ru_1ue" / "scenario.py"
SNAPSHOT = Path(__file__).resolve().parent / "assets" / "scenario_1ru_1ue.yml"

# Make a source build of aodt_client importable, as scripts/run.sh does.
_pysite = REPO / os.environ.get("BUILD_DIR", "build") / "aodt_client" / "pysite"
if _pysite.is_dir() and str(_pysite) not in sys.path:
    sys.path.insert(0, str(_pysite))


def aodt_builder_available() -> bool:
    """True if the aodt_client config builder can be imported."""
    if os.environ.get("ASIM_RAN_TESTS_SNAPSHOT") == "1":
        return False
    try:
        import aodt_client.config  # noqa: F401
    except ImportError:
        return False
    return True


requires_aodt_builder = pytest.mark.skipif(
    not aodt_builder_available(), reason="aodt_client config builder not importable")


def snapshot_text() -> str:
    """The checked-in snapshot without its header comment lines."""
    lines = SNAPSHOT.read_text().splitlines(keepends=True)
    return "".join(line for line in lines if not line.startswith("#"))


@pytest.fixture(scope="session")
def scenario_yaml() -> str:
    """Scenario YAML for the 1 RU / 1 UE example, live from the script when possible."""
    if aodt_builder_available():
        from src.config.scenario import load_scenario_yaml

        return load_scenario_yaml(SCENARIO_SCRIPT)
    return snapshot_text()
