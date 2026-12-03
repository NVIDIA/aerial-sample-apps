# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A fake of the aodt_client ``_config`` module for scenario-script unit tests.

Mimics the builder API surface used by the example scenario scripts and
records every call into plain dicts so tests can assert what a script does
without the native aodt_client build.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


class _Recorder:
    """Base for fake builder objects: records method calls as (name, kwargs)."""

    def __init__(self, kind: str, **kwargs: Any) -> None:
        self.kind = kind
        self.created_with = kwargs
        self.calls: list[tuple[str, dict]] = []

    def __getattr__(self, name: str):
        def _record(*args: Any, **kwargs: Any):
            self.calls.append((name, {"args": args, **kwargs}))
            return None

        return _record

    def call_names(self) -> list[str]:
        return [name for name, _ in self.calls]


class _Node(_Recorder):
    def id(self) -> int:
        key = {"RU": "ru_id", "UE": "ue_id"}[self.kind]
        return self.created_with[key]


class _FakeSimConfig(_Recorder):
    last: "_FakeSimConfig | None" = None  # most recently constructed builder

    def __init__(self, scene: str, mode: Any, asset_config: str) -> None:
        super().__init__("SimConfig", scene=scene, mode=mode,
                         asset_config=asset_config)
        _FakeSimConfig.last = self
        self.rus: list[_Node] = []
        self.ues: list[_Node] = []
        self.tables: list[Any] = []

    def add_ru(self, ru: _Node) -> None:
        self.rus.append(ru)

    def add_ue(self, ue: _Node) -> None:
        self.ues.append(ue)

    def add_tables_to_db(self, table: Any) -> None:
        self.tables.append(table)

    def to_dict(self) -> dict:
        return {
            "scene": self.created_with["scene"],
            "mode": str(self.created_with["mode"]),
            "asset_config": self.created_with["asset_config"],
            "num_rus": len(self.rus),
            "num_ues": len(self.ues),
            "tables": [str(t) for t in self.tables],
        }


def make_fake_config_module() -> SimpleNamespace:
    """Build a fresh fake _config module instance.

    Returns:
        SimpleNamespace exposing SimConfig, SimMode, DBTable, Panel, Nodes,
        Position, DiffusionModel, and AntennaElement lookalikes.
    """
    created_panels: list[_Recorder] = []

    def create_panel(**kwargs: Any) -> _Recorder:
        panel = _Recorder("Panel", **kwargs)
        created_panels.append(panel)
        return panel

    fake = SimpleNamespace(
        S3Config=lambda **kw: SimpleNamespace(**kw),
        SimConfig=_FakeSimConfig,
        SimMode=SimpleNamespace(EM="EM", RAN="RAN"),
        DBTable=SimpleNamespace(CIRS="CIRS", CFRS="CFRS", RAYPATHS="RAYPATHS",
                                TELEMETRY="TELEMETRY"),
        DiffusionModel=SimpleNamespace(DIRECTIONAL="DIRECTIONAL",
                                       LAMBERTIAN="LAMBERTIAN"),
        AntennaElement=SimpleNamespace(
            ThreeGPP38901="ThreeGPP38901",
            InfinitesimalDipole="InfinitesimalDipole",
            Isotropic="Isotropic",
        ),
        Panel=SimpleNamespace(create_panel=create_panel),
        Nodes=SimpleNamespace(
            create_ru=lambda **kw: _Node("RU", **kw),
            create_ue=lambda **kw: _Node("UE", **kw),
        ),
        Position=SimpleNamespace(
            georef=lambda *c: ("georef", c),
            cartesian=lambda *c: ("cartesian", c),
        ),
        created_panels=created_panels,
    )
    return fake
