# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Get the scenario YAML from the user's scenario script.

A scenario script authors the scenario with the aodt_client config builder
and defines ``build() -> str`` returning the scenario YAML (see
examples/*/scenario.py).  This is the same pattern as the aodt_client
examples (``yaml_content, ret = gen_example_yaml_string(...)``), except
that the script is chosen on the command line, so it is run by path
instead of imported by name.
"""

from __future__ import annotations

import runpy
from pathlib import Path


def load_scenario_yaml(path: Path | str) -> str:
    """Run the scenario script and return the YAML its build() returns.

    Errors in the script (import errors, a missing build(), exceptions in
    build()) surface as normal Python tracebacks, like running the script
    itself would.

    Args:
        path: The scenario script (a .py file defining build()).

    Returns:
        The scenario YAML string.
    """
    return runpy.run_path(str(path))["build"]()
