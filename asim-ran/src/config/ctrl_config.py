# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""config_ran.json pre-validation.

config_ran.json is loaded by BECtrl (C++) itself; this module only rejects
controller modes that have no shipped model assets before the controller
attempts to load them.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.errors import ConfigError

# config_ran.json modes that have no shipped model assets.
_UNSUPPORTED_CTRL_VALUES = {
    "pusch channel estimation": ("ML",),
    "srs channel estimation": ("ML",),
    "MCS selection mode": ("DRL",),
}


def validate_ctrl_config(path: Path | str) -> dict:
    """Parse config_ran.json and reject unsupported controller modes.

    Fails closed on modes that have no shipped model assets (ML channel
    estimation and DRL MCS selection).  Both CFR and SRS CSI modes are
    accepted.

    Args:
        path: Path to the config_ran.json file.

    Returns:
        Parsed dict from the file, for use in provenance recording.

    Raises:
        ConfigError: If the file is not found, is not valid JSON, or
            contains an unsupported mode value.
    """
    path = Path(path)
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        raise ConfigError("config_ran.json not found", path=str(path)) from None
    except json.JSONDecodeError as exc:
        raise ConfigError("config_ran.json is not valid JSON", path=str(path),
                          error=str(exc)) from None

    for key, banned in _UNSUPPORTED_CTRL_VALUES.items():
        value = raw.get(key)
        if value in banned:
            raise ConfigError(
                f"config_ran.json '{key}' = '{value}' is not supported "
                "(no model assets are shipped); use the default from examples/",
                path=str(path),
            )
    return raw
