# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the RAN settings out of the scenario YAML.

The scenario YAML is the server's config format (db / gis / sim blocks with
RUs, UEs, Panels and Scenario sections).  It is produced at run start by the
user's scenario script through the aodt_client config builder
(src.config.scenario), so the text parsed here always comes from the
builder version this build ships with, never from a hand-maintained file.

build_ran_settings() extracts only what the RAN controller needs (RU/UE
identity, RF parameters, panel geometry, timeline, the run id) into
RanSettings and enforces the v1 limits.  Nothing in the YAML is rewritten: what asim-ran
requires of the scenario (slot/symbol timeline, explicit RF and panel
attributes) is reported as a ConfigError.  What the YAML does not carry is
filled in here: the channel bandwidth (fixed at 100 MHz) and the DU-RU
association (one implicit DU owning every RU — DUs are internal to the
RAN controller and not part of the server scenario).

Procedural UEs ('sim_num_procedural_ues') are not listed under sim.UEs; their
ids and RF attributes follow the server's rules (see _procedural_ue_ids and
PROCEDURAL_UE_ATTRS).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml as pyyaml

from src.config.ran_settings import (
    SUPPORTED_BANDWIDTH_HZ,
    SUPPORTED_FFT_SIZE,
    SUPPORTED_SCS_HZ,
    RanSettings,
    check_supported,
    dbm_to_w,
)
from src.errors import ConfigError

# sim_simulation_mode values of the server's Scenario: 1 = slot/symbol
# timeline (sim_slots_per_batch / sim_samples_per_slot), 0 = duration/
# interval timeline.  The RAN loop runs per slot, so it needs mode 1.
SIM_MODE_SLOT_SYMBOL = 1

# The single DU every RU is attached to.
IMPLICIT_DU_ID = 1

# BLER target of every UE (not a scenario attribute).
DEFAULT_BLER_TARGET = 0.1

# RF attributes of procedural UEs: the server takes them from the UE asset
# (assets.yml 'ue'), not from the YAML; these are the AODT reference asset's
# values.  The panel comes from sim.Scenario 'sim_ue_panel_type'.
PROCEDURAL_UE_ATTRS = {
    "aerial_ue_radiated_power": 26.0,
}


# ------------------------------------------------------------ YAML walking


def _parse_yaml(text: str, source: str) -> dict:
    """Parse scenario YAML text into a dict.

    Args:
        text: YAML document.
        source: Where the text came from, for error messages.

    Returns:
        Parsed top-level mapping.

    Raises:
        ConfigError: If text is not a non-empty string, not valid YAML, or
            not a mapping.
    """
    if not isinstance(text, str) or not text.strip():
        raise ConfigError("scenario build() must return the scenario YAML as a "
                          "non-empty string", source=source, got=type(text).__name__)
    try:
        raw = pyyaml.safe_load(text)
    except pyyaml.YAMLError as exc:
        raise ConfigError("scenario YAML is not valid YAML", source=source,
                          error=str(exc)) from None
    if not isinstance(raw, dict):
        raise ConfigError("scenario YAML must be a mapping at the top level",
                          source=source, got=type(raw).__name__)
    return raw


def _section(raw: dict, *keys: str) -> dict:
    """Return the nested mapping raw[keys[0]][keys[1]]..., or {} if absent.

    Args:
        raw: Parsed YAML.
        *keys: Path of keys to follow.

    Returns:
        The mapping found, or an empty dict when any key is missing.

    Raises:
        ConfigError: If a present value along the path is not a mapping.
    """
    node: Any = raw
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return {}
        node = node[key]
    if node is None:
        return {}
    if not isinstance(node, dict):
        raise ConfigError(f"'{'.'.join(keys)}' must be a mapping",
                          got=type(node).__name__)
    return node


def _entries(section: dict, key: str, where: str) -> list[dict]:
    """Return the list of mappings at section[key] ('add' or 'update').

    Args:
        section: A node section (RUs, UEs, Panels, Scenario).
        key: "add" or "update".
        where: Dotted path for error messages.

    Returns:
        List of entry dicts; empty when the key is absent.

    Raises:
        ConfigError: If the value is not a list of mappings.
    """
    value = section.get(key)
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(e, dict) for e in value):
        raise ConfigError(f"'{where}.{key}' must be a list of mappings")
    return value


def _node_ids(section: dict, where: str, allow_empty: bool = False) -> list[int]:
    """Return the ids of the nodes declared under section.add.

    Args:
        section: RUs or UEs section.
        where: Dotted path for error messages.
        allow_empty: Accept a section that adds no node (UEs when the
            scenario spawns procedural UEs instead).

    Returns:
        Node ids in declaration order.

    Raises:
        ConfigError: If an entry has no id or, unless allow_empty, the
            section adds no node.
    """
    ids = []
    for entry in _entries(section, "add", where):
        if "id" not in entry:
            raise ConfigError(f"'{where}.add[]' entry without an 'id'")
        ids.append(int(entry["id"]))
    if not ids and not allow_empty:
        raise ConfigError(f"'{where}.add' must declare at least one node")
    return ids


def _procedural_ue_ids(manual_ids: list[int], num_procedural: int) -> list[int]:
    """Return the ids the server assigns to procedural UEs.

    As the server's clean_actor_ids: the lowest ids in 1..(manual +
    procedural) not used by a manual UE, ascending.

    Args:
        manual_ids: Ids of the UEs declared under sim.UEs.add.
        num_procedural: sim.Scenario 'sim_num_procedural_ues'.

    Returns:
        Procedural UE ids; empty when num_procedural is 0.
    """
    free = set(range(1, len(manual_ids) + num_procedural + 1)) - set(manual_ids)
    return sorted(free)[:num_procedural]


def _attrs_for(section: dict, node_id: int | None, where: str) -> dict:
    """Merge the 'update' attributes that apply to one node.

    Update entries are applied in order; an entry applies when its ids list
    contains the node id or the wildcard "*", or when it has no ids at all
    (the Scenario section).

    Args:
        section: Node section holding an optional "update" list.
        node_id: Node id to resolve, or None for id-less sections.
        where: Dotted path for error messages.

    Returns:
        Merged attribute dict (later entries override earlier ones).
    """
    merged: dict = {}
    for entry in _entries(section, "update", where):
        ids = entry.get("ids")
        if ids is not None and node_id is not None:
            applies = any(
                str(i) == "*" or (str(i).lstrip("-").isdigit() and int(i) == node_id)
                for i in ids
            )
            if not applies:
                continue
        attrs = entry.get("attributes") or {}
        if not isinstance(attrs, dict):
            raise ConfigError(f"'{where}.update[].attributes' must be a mapping")
        merged.update(attrs)
    return merged


def _require_attr(attrs: dict, key: str, where: str) -> Any:
    """Return attrs[key] or raise a ConfigError naming the YAML attribute.

    Args:
        attrs: Merged attributes of a node.
        key: Attribute name.
        where: Dotted path for the error message.

    Returns:
        The attribute value.

    Raises:
        ConfigError: If the attribute is absent.
    """
    if key not in attrs or attrs[key] is None:
        raise ConfigError(
            f"scenario YAML does not set '{key}' for {where}; asim-ran needs "
            "it explicitly (server-side defaults are not visible to the client)"
        )
    return attrs[key]


def _uniform(values: dict[int, Any], what: str) -> Any:
    """Return the single value shared by all nodes, or raise.

    RanSettings holds one value per side of the link (one gNB power, one
    panel geometry, ...), so every RU (or UE) must agree.

    Args:
        values: node id -> value.
        what: Description for the error message.

    Returns:
        The common value.

    Raises:
        ConfigError: If the nodes disagree.
    """
    distinct = {repr(v): v for v in values.values()}
    if len(distinct) != 1:
        raise ConfigError(
            f"all nodes must share the same {what} (asim-ran keeps one value "
            "per link side)", got=dict(values),
        )
    return next(iter(distinct.values()))


# ------------------------------------------------------------- extraction


def _panel(raw: dict, panel_id: int) -> tuple[int, int, bool]:
    """Read one panel's geometry.

    Args:
        raw: Parsed YAML.
        panel_id: Panel id referenced by the RUs or UEs.

    Returns:
        (num_loc_antenna_horz, num_loc_antenna_vert, dual_polarized).

    Raises:
        ConfigError: If the panel has no geometry attributes.
    """
    where = f"sim.Panels (id={panel_id})"
    attrs = _attrs_for(_section(raw, "sim", "Panels"), panel_id, "sim.Panels")
    if not attrs:
        raise ConfigError(
            f"scenario YAML has no 'sim.Panels.update' attributes for panel "
            f"{panel_id}; asim-ran needs the geometry (num_loc_antenna_horz, "
            "num_loc_antenna_vert, dual_polarized) explicitly"
        )
    return (
        int(_require_attr(attrs, "num_loc_antenna_horz", where)),
        int(_require_attr(attrs, "num_loc_antenna_vert", where)),
        bool(_require_attr(attrs, "dual_polarized", where)),
    )


def build_ran_settings(text: str, source: Path | str | None = None) -> RanSettings:
    """Build the RAN settings from scenario YAML text.

    Args:
        text: Scenario YAML document (as returned by the scenario script).
        source: Where the scenario came from (the script path), for error
            messages.

    Returns:
        Validated RanSettings (sim_id set from db.sim_id).

    Raises:
        ConfigError: If the text is not valid YAML, is not a slot/symbol
            scenario, lacks an attribute asim-ran needs, RUs (UEs) disagree
            on an RF setting, or a v1 limit is violated.
    """
    raw = _parse_yaml(text, str(source) if source else "<scenario>")

    db = _section(raw, "db")
    if "sim_id" not in db:
        raise ConfigError("scenario YAML must set 'db.sim_id'")
    sim_id = str(db["sim_id"])

    where = "sim.Scenario"
    scenario = _attrs_for(_section(raw, "sim", "Scenario"), None, where)
    mode = int(_require_attr(scenario, "sim_simulation_mode", where))
    if mode != SIM_MODE_SLOT_SYMBOL:
        raise ConfigError(
            "asim-ran runs per slot: set 'sim_simulation_mode: 1' (slot/symbol "
            "timeline) in sim.Scenario together with 'sim_slots_per_batch' and "
            "'sim_samples_per_slot'; mode 0 (duration/interval) is not supported",
            got=mode,
        )

    rus = _section(raw, "sim", "RUs")
    ues = _section(raw, "sim", "UEs")
    ru_ids = _node_ids(rus, "sim.RUs")
    ru_attrs = {i: _attrs_for(rus, i, "sim.RUs") for i in ru_ids}

    # UEs: manual (sim.UEs.add) plus procedural, ordered by id as the server does.
    num_procedural = int(scenario.get("sim_num_procedural_ues") or 0)
    if num_procedural < 0:
        raise ConfigError("sim_num_procedural_ues must be >= 0", got=num_procedural)
    manual_ue_ids = _node_ids(ues, "sim.UEs", allow_empty=num_procedural > 0)
    if len(set(manual_ue_ids)) != len(manual_ue_ids):
        raise ConfigError("UE ids must be unique", got=manual_ue_ids)
    procedural_ue_ids = _procedural_ue_ids(manual_ue_ids, num_procedural)
    ue_attrs = {i: _attrs_for(ues, i, "sim.UEs") for i in manual_ue_ids}
    if procedural_ue_ids:
        if scenario.get("sim_ue_panel_type") is None:
            raise ConfigError(
                "procedural UEs take their panel from sim.Scenario "
                "'sim_ue_panel_type' (set_default_panel_ue in the builder); "
                "the scenario YAML does not set it",
                num_procedural_ues=num_procedural,
            )
        asset_power = PROCEDURAL_UE_ATTRS["aerial_ue_radiated_power"]
        for i in manual_ue_ids:
            power = ue_attrs[i].get("aerial_ue_radiated_power")
            if power is not None and float(power) != asset_power:
                raise ConfigError(
                    "manual UEs must use the same radiated power as the "
                    "procedural UEs, which the server takes from the UE asset "
                    f"({asset_power:g} dBm in the AODT reference asset)",
                    ue_id=i, got=power,
                )
        for i in procedural_ue_ids:
            ue_attrs[i] = dict(PROCEDURAL_UE_ATTRS)
    ue_ids = sorted(ue_attrs)

    def shared(attrs_by_id: dict[int, dict], key: str, kind: str,
               default: Any = None) -> Any:
        values = {}
        for i, attrs in attrs_by_id.items():
            if default is None:
                values[i] = _require_attr(attrs, key, f"{kind} {i} (sim.{kind}s)")
            else:
                values[i] = attrs.get(key, default)
        return _uniform(values, f"'{key}' (sim.{kind}s)")

    freq_mhz = float(shared(ru_attrs, "aerial_gnb_carrier_freq", "RU"))
    gnb_panel_id = int(shared(ru_attrs, "aerial_gnb_panel_type", "RU",
                              scenario.get("sim_gnb_panel_type")))
    ue_panel_id = int(shared(ue_attrs, "aerial_ue_panel_type", "UE",
                             scenario.get("sim_ue_panel_type")))
    gnb_h, gnb_v, gnb_dual = _panel(raw, gnb_panel_id)
    ue_h, ue_v, ue_dual = _panel(raw, ue_panel_id)
    gnb_power_dbm = float(shared(ru_attrs, "aerial_gnb_radiated_power", "RU"))
    ue_power_dbm = float(shared(ue_attrs, "aerial_ue_radiated_power", "UE"))

    settings = RanSettings(
        sim_id=sim_id,
        samples_per_slot=int(_require_attr(scenario, "sim_samples_per_slot", where)),
        num_tx=len(ru_ids),
        num_rx=len(ue_ids),
        ru_id_mapping=ru_ids,
        ue_id_mapping=ue_ids,
        bler_target=[DEFAULT_BLER_TARGET] * len(ue_ids),
        du_ru_assoc=[list(range(len(ru_ids)))],
        du_id_mapping=[IMPLICIT_DU_ID],
        num_batch=int(_require_attr(scenario, "sim_batches", where)),
        num_slots=int(_require_attr(scenario, "sim_slots_per_batch", where)),
        subcarrier_spacing=int(round(float(shared(
            ru_attrs, "aerial_gnb_subcarrier_spacing", "RU", SUPPORTED_SCS_HZ / 1e3)) * 1e3)),
        frequency_center=freq_mhz * 1e6,
        gnb_power=[dbm_to_w(gnb_power_dbm)] * len(ru_ids),
        ue_power=[dbm_to_w(ue_power_dbm)] * len(ue_ids),
        ue_panel_nh=ue_h * ue_v,
        ue_panel_nv=2 if ue_dual else 1,
        gnb_panel_nh=gnb_h * gnb_v,
        gnb_panel_nv=2 if gnb_dual else 1,
        fft_size=int(shared(ru_attrs, "aerial_gnb_fft_size", "RU", SUPPORTED_FFT_SIZE)),
        gnb_bw=SUPPORTED_BANDWIDTH_HZ,  # not part of the scenario YAML
        dual_polarized_rx=ue_dual,
        dual_polarized_tx=gnb_dual,
        max_num_paths_per_ant_pair=int(_require_attr(
            scenario, "sim_em_max_num_paths_per_ant_pair", where)),
        procedural_ue_ids=procedural_ue_ids,
    )
    return check_supported(settings)
