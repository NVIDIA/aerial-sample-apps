# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed exception hierarchy for the asim-ran package.

All asim-ran code raises one of the subclasses below.  Each exception
carries an optional context dict (keyword arguments) that is appended to
the message string and stored on the instance for programmatic inspection.

# TODO
# - Evaluate whether EngineError should be split by BECtrl sub-system once
#   the src_ran_ctrl native module lands and its error codes are known.
"""

from __future__ import annotations

from typing import Any


class RanError(Exception):
    """Base class for all asim-ran exceptions.

    Accepts arbitrary keyword context (batch, slot, ru, etc.) that is
    appended to the human-readable message and stored on the instance.

    Attributes:
        context: Dict of keyword arguments passed at construction time.
    """

    def __init__(self, message: str, **context: Any) -> None:
        """Initialise the exception with a message and optional context.

        Args:
            message: Human-readable description of the error.
            **context: Arbitrary key-value pairs appended to the message
                and stored in self.context for programmatic inspection.
        """
        self.context = context
        if context:
            ctx = ", ".join(f"{k}={v!r}" for k, v in context.items())
            message = f"{message} [{ctx}]"
        super().__init__(message)


class ConfigError(RanError):
    """Raised for scenario or config_ran.json validation failures.

    Covers schema errors, missing required fields, cross-field constraint
    violations, and YAML render failures.
    """


class StartError(RanError):
    """Raised when the Start or GetScenarioStatus RPC fails.

    Indicates the server did not accept the scenario or returned an
    unexpected status after a successful Start call.
    """


class TransportError(RanError):
    """Raised for CIR buffer allocation or IPC transport failures.

    Covers AllocateCIRResultsMemory failures, get_cirs RPC errors, and
    IPC handle open/close errors.
    """


class ChannelError(RanError):
    """Raised for CIR data or CFR reconstruction failures.

    Covers whole-link no-valid-path states, gains/delays shape mismatches,
    and slots absent from computed temporal indices.
    """


class EngineError(RanError):
    """Raised for BECtrl controller call failures.

    Translated from the (ret, err_msg) return-code style used by BECtrl
    at the RanEngine boundary so callers see a uniform exception type.
    """


class TelemetryError(RanError):
    """Raised for telemetry sink write or flush failures.

    Typically indicates a missing pyarrow dependency or a filesystem error
    when writing Parquet or JSONL output files.
    """
