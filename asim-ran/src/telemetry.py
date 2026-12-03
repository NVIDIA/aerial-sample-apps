# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local file-based telemetry output for a single simulation run.

Writes four artifact types to a per-run output directory:
  - Parquet files: telemetry rows, CSI report rows, and the RAN config
    record, written atomically via a temp-file rename.
  - logs/events.jsonl: lifecycle and diagnostic events, flushed
    immediately after each write.
  - inputs_snapshot/: verbatim copies of the run inputs (configs and
    the scenario YAML), saved at session start.
  - Provenance manifest: run id, SHA-256 hashes of all input
    configs, row counts, and flush timestamp.

No database or cloud dependency is introduced here.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from src.errors import TelemetryError

MANIFEST_NAME = "provenance_manifest.json"


def _sha256_text(text: str) -> str:
    """Return the SHA-256 hex digest of a UTF-8 encoded string.

    Args:
        text: Input string to hash.

    Returns:
        Lowercase hex string of the SHA-256 digest.
    """
    return hashlib.sha256(text.encode()).hexdigest()


class TelemetrySink:
    """Collects and flushes per-run telemetry to local files.

    Buffers telemetry and CSI rows in memory and writes them to Parquet
    on flush().  Events are written and flushed immediately to a JSONL
    file.  Call flush() once at session end to produce the provenance
    manifest; subsequent calls are no-ops and return the existing path.
    """

    def __init__(self, output_dir: Path | str, run_id: str) -> None:
        """Create the output directory and open the event log.

        Args:
            output_dir: Directory where all artifacts are written.  Created
                (including parents) if it does not exist.
            run_id: Unique identifier for this run, included in every event
                record and the provenance manifest.
        """
        self._dir = Path(output_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._run_id = run_id
        self._telemetry_rows: list[dict] = []
        self._csi_rows: list[dict] = []
        self._ran_config: dict | None = None
        self._config_hashes: dict[str, str] = {}
        self._logs_dir = self._dir / "logs"
        self._logs_dir.mkdir(exist_ok=True)
        self._events_path = self._logs_dir / "events.jsonl"
        self._flushed = False

    # ------------------------------------------------------------- writers

    def record_config_provenance(self, name: str, text: str) -> None:
        """Hash a config file and save a verbatim copy under inputs_snapshot/.

        Args:
            name: Filename for the copy and manifest key
                (e.g. "scenario.py", "start.yaml").
            text: Full text content of the config file.
        """
        self._config_hashes[name] = _sha256_text(text)
        snapshot_dir = self._dir / "inputs_snapshot"
        snapshot_dir.mkdir(exist_ok=True)
        (snapshot_dir / name).write_text(text)

    def write_ran_config(self, record: Any) -> None:
        """Store the RAN config record to be written on flush.

        Should be called once per session immediately after
        RanEngine.initialize() returns the config record.

        Args:
            record: RAN config object or dict returned by the controller.
                Converted to a plain dict via _as_plain.
        """
        self._ran_config = _as_plain(record)

    def write_rows(self, telemetry: list, csi: list) -> None:
        """Buffer telemetry and CSI rows drained from the controller.

        Rows are held in memory until flush() is called.  Row position
        comes from the rows themselves (batch_id / slot_id, stamped by the
        controller when the row is produced); the sink adds nothing.

        Args:
            telemetry: List of telemetry record objects.
            csi: List of CSI report record objects.
        """
        for row in telemetry:
            self._telemetry_rows.append(_as_plain(row))
        for row in csi:
            self._csi_rows.append(_as_plain(row))

    def event(self, name: str, **fields: Any) -> None:
        """Write a lifecycle or diagnostic event to the JSONL event log.

        Written and flushed immediately; does not wait for flush().

        Args:
            name: Short event name (e.g. "session_started", "session_ended").
            **fields: Additional key-value pairs included in the event record.
        """
        record = {"ts": time.time(), "event": name, "run_id": self._run_id,
                  **fields}
        # Open per event: keeps writes durable and makes the sink safe to
        # use in any order relative to flush() (idempotent teardown paths).
        with self._events_path.open("a") as events_file:
            events_file.write(json.dumps(record, default=str) + "\n")

    # --------------------------------------------------------------- flush

    def flush(self) -> Path:
        """Write all buffered rows to Parquet and produce the provenance manifest.

        Idempotent: if called more than once, the second call returns the
        existing manifest path without rewriting any files.

        Returns:
            Path to the provenance manifest JSON file.

        Raises:
            TelemetryError: If pyarrow is not installed when rows are present.
        """
        manifest_path = self._dir / MANIFEST_NAME
        if self._flushed:
            return manifest_path

        counts = {
            "telemetry": self._write_parquet("telemetry", self._telemetry_rows),
            "csi_report": self._write_parquet("csi_report", self._csi_rows),
            "ran_config": self._write_parquet(
                "ran_config", [self._ran_config] if self._ran_config else []),
        }
        manifest = {
            "run_id": self._run_id,
            "row_counts": counts,
            "config_hashes": self._config_hashes,
            "flushed_at": time.time(),
        }
        _atomic_write_text(manifest_path, json.dumps(manifest, indent=2))
        self._flushed = True
        return manifest_path

    def _write_parquet(self, name: str, rows: list[dict]) -> int:
        """Write rows to a Parquet file atomically and return the row count.

        Skips writing if rows is empty.  Uses a temp-file rename for
        atomicity so a partial write never replaces a complete file.

        Args:
            name: Base name of the output file (without extension).
            rows: List of plain dicts to write as a Parquet table.

        Returns:
            Number of rows written (0 if rows was empty).

        Raises:
            TelemetryError: If pyarrow is not installed.
        """
        if not rows:
            return 0
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise TelemetryError(
                "pyarrow is required for Parquet telemetry output") from exc

        table = pa.Table.from_pylist(rows)
        final = self._dir / f"{name}.parquet"
        tmp = final.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp)
        tmp.rename(final)  # atomic on POSIX same-filesystem rename
        return len(rows)


def _as_plain(obj: Any) -> dict:
    """Convert a BECtrl record object to a plain dict.

    Tries __dict__ first, then falls back to inspecting public non-callable
    attributes.  Returns {"value": str(obj)} if no structure is found.

    Args:
        obj: Any object, including plain dicts and BECtrl record types.

    Returns:
        Plain dict representation of obj.
    """
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "__dict__") and obj.__dict__:
        return dict(obj.__dict__)
    fields = {
        name: getattr(obj, name)
        for name in dir(obj)
        if not name.startswith("_")
        and not callable(getattr(obj, name, None))
    }
    return fields or {"value": str(obj)}


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text to path atomically using a temp-file rename.

    Args:
        path: Destination file path.
        text: Text content to write.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.rename(path)
