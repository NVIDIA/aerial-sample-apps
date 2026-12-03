#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""asim-ran CLI entry point (thin — all session logic is RanOrchestrator).

Flag names follow the aodt_client examples (example_client.py) so the two CLIs
feel the same.  Operational choices (server address, output dir, logging)
are CLI/env only — never part of the scenario.

--scenario names a Python script that authors the scenario with the
aodt_client config builder and returns it as the YAML string the server
takes (src.config.scenario).  That YAML is sent unchanged;
src.config.scenario_yaml reads the RAN settings from it.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import aodt_client
import yaml

from src.config.scenario import load_scenario_yaml
from src.config.scenario_yaml import build_ran_settings
from src.errors import ConfigError, RanError
from src.orchestrator import RanOrchestrator

log = logging.getLogger("asim_ran")

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_RUNTIME = 3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="asim-ran",
        description="Run the RAN stack against an aodt DT server "
                    "(CIR -> local CFR reconstruction -> BECtrl).",
    )
    parser.add_argument(
        "--scenario", type=Path, required=True,
        help="Scenario script: a Python file whose build() authors the "
             "scenario with the aodt_client config builder and returns the "
             "scenario YAML string (see examples/*/scenario.py)")
    parser.add_argument(
        "--config_ran", type=Path, required=True,
        help="Path to config_ran.json — the RAN controller behavior")
    parser.add_argument(
        "--server_address", type=str, required=True,
        help="AODT DT server address (host:port), e.g. localhost:50051")
    parser.add_argument(
        "--output_dir", type=Path, default=Path("./ran_out"),
        help="Telemetry artifact directory")
    parser.add_argument(
        "--log_level", type=str, default="INFO",
        help="Logging level (DEBUG/INFO/WARNING/ERROR)")
    parser.add_argument(
        "--server_log", type=str, default=None,
        help="Local file for streamed DT-server logs "
             "(default <output_dir>/logs/dt_server.log; 'off' disables)")
    parser.add_argument(
        "--force", action="store_true",
        help="Kick an existing client session on the server")
    return parser.parse_args(argv)


def _connect(server_address: str, force: bool):
    log.info("connecting to DT server at %s", server_address)
    return aodt_client.DigitalTwinClient(server_address, force)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # Step 1: load the scenario and connect to the DT server.  The scenario
    # script builds the YAML the server understands (via the aodt_client
    # config builder).  That YAML is sent to the server unchanged; asim-ran
    # also reads the RAN settings it needs (RU/UE ids, RF, timeline) from it.
    try:
        yaml_text = load_scenario_yaml(args.scenario)
        ran_settings = build_ran_settings(yaml_text, source=args.scenario)
        client = _connect(args.server_address, args.force)
    except ConfigError as exc:
        log.error("%s", exc)
        return EXIT_CONFIG

    # Running on the same GPU (and machine) as the DT server is
    # recommended: the negotiated transport is then LOCAL_IPC and the CIR
    # buffers are shared zero-copy.  To intentionally run on a different
    # GPU or machine over the (slower) REMOTE transport, remove this check.
    transport = str(getattr(client, "transport_mode", ""))
    if "LOCAL_IPC" not in transport:
        log.error(
            "negotiated transport is %s, not LOCAL_IPC — run on the same "
            "GPU and machine as the DT server (recommended), or remove "
            "this check to accept the slower REMOTE transport",
            transport or "unknown")
        return EXIT_RUNTIME

    log.info("output directory: %s", args.output_dir.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    server_log = args.server_log
    if server_log != "off":
        default_log = args.output_dir / "logs" / "dt_server.log"
        default_log.parent.mkdir(parents=True, exist_ok=True)
        path = server_log or str(default_log)
        client.start_server_log_streaming(path, "INFO")
        log.info("server log streaming -> %s", path)

    # Step 2: start the scenario on the server.  This script owns the server
    # session; the orchestrator below only uses it.
    if not client.start(yaml_text):
        log.error("DigitalTwinClient.start failed (sim_id=%s)", ran_settings.sim_id)
        return EXIT_RUNTIME

    # Step 3: set up the RAN side.  The orchestrator drives the run slot by
    # slot: it fetches the CIR from the server, reconstructs the CFR on the
    # GPU, runs the RAN controller, and writes telemetry to output_dir.
    # provenance records the exact inputs next to the results.
    orchestrator = RanOrchestrator(
        settings=ran_settings,
        aodt_client=client,
        output_dir=args.output_dir,
        ctrl_config_path=args.config_ran,
        run_id=ran_settings.sim_id,
        provenance={
            "scenario.py": args.scenario.read_text(),
            "start.yaml": yaml_text,
        },
    )
    # Step 4: run all slots.  RAN results are written to local Parquet files
    # in output_dir.  Optionally, AODT's own opt-in tables (CIRs, raypaths)
    # are exported to S3 if the scenario configured that.
    try:
        report = orchestrator.run_simulation()
        if not report.aborted:
            raw = yaml.safe_load(yaml_text) or {}
            db = raw.get("db") or {}
            export_enabled = ("parquet_export" in db
                              and bool(db.get("opt_in_tables")))
            if export_enabled:
                result = client.export_results()
                log.info("exported %d files, %d rows",
                         result["files_exported"], result["total_rows"])
            else:
                log.info("no parquet_export/opt_in_tables configured in "
                         "scenario; skipping export")
    except (RanError, RuntimeError) as exc:
        log.error("unhandled run error: %s", exc)
        return EXIT_RUNTIME
    finally:
        if server_log != "off":
            client.stop_server_log_streaming()

    if report.aborted:
        log.error("run aborted after %d/%d slots: %s",
                  report.slots_completed, report.total_slots, report.error)
        return EXIT_RUNTIME
    log.info("run complete: %d slots; telemetry manifest: %s",
             report.slots_completed, report.telemetry_manifest)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
