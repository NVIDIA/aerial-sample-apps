# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native RAN bindings boundary.

The _ran module is only available once src_ran_ctrl is built.  This module
exposes the native symbols when present and converts missing-native usage
into a clear, consistent error.  Everything else imports the RAN symbols
from here, never from _ran directly.
"""

from __future__ import annotations

from src.errors import EngineError

__all__ = [
    "CFRTensors",
    "CSIEnum",
    "RANController",
    "RANSettings",
    "ensure_ran_available",
]

NO_RAN_ERROR = (
    "the _ran native module is not built; build src_ran_ctrl first "
    "(cmake -B build -GNinja && cmake --build build -t _ran)"
)

try:
    from _ran import (  # type: ignore[attr-defined]  # noqa: F401
        CFRTensors,
        CSIEnum,
        RANController,
        RANSettings,
    )

    RAN_IMPORT_ERROR: ImportError | None = None
except ModuleNotFoundError as exc:
    if exc.name != "_ran":
        raise
    CFRTensors = None  # noqa: F811  # pylint: disable=invalid-name
    CSIEnum = None  # noqa: F811  # pylint: disable=invalid-name
    RANController = None  # noqa: F811  # pylint: disable=invalid-name
    RANSettings = None  # noqa: F811  # pylint: disable=invalid-name
    RAN_IMPORT_ERROR = exc


def ensure_ran_available() -> None:
    """Raise an actionable error if the native RAN bindings are unavailable.

    Raises:
        EngineError: If the _ran module could not be imported.
    """
    if RAN_IMPORT_ERROR is not None:
        raise EngineError(NO_RAN_ERROR) from RAN_IMPORT_ERROR
