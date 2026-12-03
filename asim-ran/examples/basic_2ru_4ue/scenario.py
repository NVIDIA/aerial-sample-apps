#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""asim-ran scenario: 2 RUs, 4 UEs, 14 symbols, 20 slots (association, scheduling contention, HARQ).

Authored with the aodt_client config builder — the supported way to write a
scenario for the AODT server (the YAML schema evolves with the server; the
builder is versioned with it).  `main.py --scenario <this file>` imports
the script and calls build(); the YAML string it returns goes to the server
unchanged, and asim-ran reads the RAN settings from it (RU/UE ids, RF
parameters, panel geometry, timeline).

Copy this folder and edit.  Anything the builder offers is allowed; asim-ran
needs a slot/symbol timeline (set_timeline(slots_per_batch=..., ...)), and
all RUs (UEs) must share their RF settings.  The full builder API is shown
in external/aerial-omniverse-digital-twin/client/examples/.
"""

from pathlib import Path

try:
    from aodt_client import config  # installed package (pip / cmake --install)
except ImportError:
    import _config as config  # source build via PYTHONPATH

HERE = Path(__file__).resolve().parent

SCENE = "test_data/maps/tokyo"
FREQ_MHZ = 3600.0


def build() -> str:
    """Author the scenario and return it as the YAML string for the server."""
    builder = config.SimConfig(SCENE, config.SimMode.EM, str(HERE / "assets.yml"))
    builder.set_simulation_id("ran_basic_2ru_4ue")

    # Object storage the server reads scenes and assets from (S3 is mandatory
    # in the scenario); these values match the worker stack's local S3.
    s3 = config.S3Config(
        bucket="aerial-data", provider="s3compatible", endpoint_url="http://local-s3:9000",
        access_key="aodtadmin", secret_key="aodtadmin",
    )
    builder.set_s3_config(s3)

    # Timeline: slot/symbol mode (required by the RAN loop).
    builder.set_num_batches(1)
    builder.set_timeline(slots_per_batch=20, realizations_per_slot=14)
    builder.set_seed(42)  # reproducible UE mobility

    # Server-side DB tables are opt-in (add_tables_to_db(config.DBTable.CIRS)
    # etc.; they slow the simulation).  asim-ran writes its own telemetry.
    builder.enable_wideband()
    builder.set_ray_tracing_model(
        diffuse_type=config.DiffusionModel.DIRECTIONAL, interactions=5,
        max_num_paths_per_ant_pair=1024, emitted_rays_in_thousands=500,
    )

    # Antenna panels: gNB 2x1 dual-polarised 3GPP 38.901 elements,
    # UE 1x2 dual-polarised dipoles (4T4R).
    builder.set_default_panel_ru(config.Panel.create_panel(
        antenna_elements=[config.AntennaElement.ThreeGPP38901],
        frequency_mhz=FREQ_MHZ, vertical_spacing=0.5, vertical_num=1,
        horizontal_spacing=0.5, horizontal_num=2, dual_polarized=True,
        roll_first=0.0, roll_second=90.0,
    ))
    builder.set_default_panel_ue(config.Panel.create_panel(
        antenna_elements=[config.AntennaElement.InfinitesimalDipole],
        frequency_mhz=FREQ_MHZ, vertical_spacing=0.5, vertical_num=2,
        horizontal_spacing=0.5, horizontal_num=1, dual_polarized=True,
        roll_first=-45.0, roll_second=45.0,
    ))

    # Deployment (all RUs belong to one DU inside the RAN controller).
    ru = config.Nodes.create_ru(
        ru_id=1, frequency_mhz=FREQ_MHZ, radiated_power_dbm=43.0,
        fft_size=4096, scs_khz=30.0,
    )
    ru.set_position(config.Position.georef(35.66350010610868, 139.74530874157455))
    ru.set_height(2.5)
    builder.add_ru(ru)

    ru = config.Nodes.create_ru(
        ru_id=2, frequency_mhz=FREQ_MHZ, radiated_power_dbm=43.0,
        fft_size=4096, scs_khz=30.0,
    )
    ru.set_position(config.Position.georef(35.66286378983765, 139.74606210562007))
    ru.set_height(2.5)
    builder.add_ru(ru)

    ue = config.Nodes.create_ue(ue_id=1, radiated_power_dbm=26.0)
    ue.add_waypoint(config.Position.georef(35.66376818087683, 139.7459968717682))
    ue.add_waypoint(config.Position.georef(35.663622296081414, 139.74622811587614))
    builder.add_ue(ue)

    ue = config.Nodes.create_ue(ue_id=2, radiated_power_dbm=26.0)
    ue.add_waypoint(config.Position.georef(35.66362516562424, 139.74653110368598))
    builder.add_ue(ue)

    ue = config.Nodes.create_ue(ue_id=3, radiated_power_dbm=26.0)
    ue.add_waypoint(config.Position.cartesian(150.2060449, 99.5086621, 0))
    builder.add_ue(ue)

    ue = config.Nodes.create_ue(ue_id=4, radiated_power_dbm=26.0)
    ue.add_waypoint(config.Position.georef(35.66286378983765, 139.74606210562007))
    builder.add_ue(ue)

    return _to_yaml(builder)


def _to_yaml(builder: "config.SimConfig") -> str:
    """Serialize the builder to YAML (OmegaConf if available, else PyYAML)."""
    config_dict = builder.to_dict()
    try:
        from omegaconf import OmegaConf

        return OmegaConf.to_yaml(config_dict)
    except ImportError:
        import yaml

        return yaml.safe_dump(config_dict, sort_keys=False)


if __name__ == "__main__":
    print(build())
