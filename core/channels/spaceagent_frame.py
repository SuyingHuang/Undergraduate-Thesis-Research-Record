"""Per-frame LDA radio-budget adapter backed by a real SpaceAgentEnv instance.

This is the physical backend for a later offloading/accounting stage.  LDA
``SystemConfig`` radio quantities are passed explicitly into SpaceAgentEnv's
public ``link_budget`` API and its WGS84/Skyfield geometry.  LDA's
Shadowed-Rician fading and AF-MRC relay policy are deliberately *not* applied
here; the returned values are per-hop Shannon upper bounds and must not be
added to form an end-to-end relay rate.

Two-environment exchange: run the CLI in the SpaceAgentEnv environment and
feed it the JSON produced from the LDA environment, e.g.::

    python -m core.channels.spaceagent_frame \
        --spaceagent-root /path/to/SpaceAgentEnv --scenario frame.json

The scenario JSON keys are ``timestamp``, ``cells`` (base station id -> user
ids), ``satellite_id``, ``relay_uav_id``, ``relay_tx_power_w``, ``lda_radio``
(``LdaRadioConfig.as_dict()``), and optional ``minimum_elevation_deg`` and
``nodes`` (static node specs).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, fields
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

# Mirrors core/channels/uavr_channel.SimplifiedUAVRelayChannel.G_TX_UAV_DBI.
# It is a channel-module constant, not a SystemConfig attribute.
LDA_UAV_TX_ANTENNA_GAIN_DBI = 30.0

_LINK_ROLES = {
    "ue_bs": ("user", "ground_station"),
    "ue_leo": ("user", "satellite"),
    "ue_uav": ("user", "uav"),
    "uav_leo": ("uav", "satellite"),
}
SUPPORTED_LINK_KINDS = tuple(_LINK_ROLES)

_UNITS = {
    "distance": "m",
    "propagation_delay": "s",
    "path_loss": "dB",
    "power": "dBm",
    "snr": "dB",
    "bandwidth": "Hz",
    "capacity": "bps",
}


class UnsupportedFrameLinkError(ValueError):
    code = "unsupported_frame_link"

    def __init__(self, kind: str):
        super().__init__(
            f"{self.code}: {kind!r}; supported kinds: {', '.join(SUPPORTED_LINK_KINDS)}"
        )


class NodeRoleError(ValueError):
    code = "node_role_mismatch"

    def __init__(
        self,
        kind: str,
        source_id: str,
        target_id: str,
        source_type: str,
        target_type: str,
        expected_source: str,
        expected_target: str,
    ):
        super().__init__(
            f"{self.code}: {kind} requires {expected_source}->{expected_target}, "
            f"got {source_type}->{target_type} ({source_id}->{target_id})"
        )


def _finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(value: float, name: str) -> float:
    result = _finite(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative(value: float, name: str) -> float:
    result = _finite(value, name)
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _dbm_from_w(value: float) -> float:
    return 10.0 * math.log10(_positive(value, "power_w") * 1000.0)


def _w_from_dbm(value: float) -> float:
    return 10.0 ** ((_finite(value, "power_dbm") - 30.0) / 10.0)


@dataclass(frozen=True)
class LdaRadioConfig:
    """LDA radio quantities consumed by the platform link budget.

    Values are SI/engineering units and come from ``config.SystemConfig``
    (or an equivalent JSON mapping).  ``bw_ue_bs_hz`` is ``B_c/J`` and
    ``bw_ue_sat_hz`` is ``B_sat/(I*J)`` for the *current* I/J.  The platform
    noise model references 290 K, so ``t0_k`` must be 290 K.
    """

    t0_k: float
    f_bs_hz: float
    f_uav_hz: float
    f_sat_hz: float
    bw_ue_bs_hz: float
    bw_ue_sat_hz: float
    p_tx_ue_w: float
    p_tx_ue_sat_dbm: float
    g_tx_ue_sat_dbi: float
    g_rx_bs_linear: float
    g_rx_sat_dbi: float
    g_tx_uav_dbi: float
    nf_bs_db: float
    nf_uav_db: float
    nf_sat_db: float
    t_ant_bs_k: float
    t_ant_uav_k: float
    t_ant_sat_k: float

    def __post_init__(self):
        for field in fields(self):
            object.__setattr__(
                self, field.name, _finite(getattr(self, field.name), field.name)
            )
        for name in (
            "t0_k",
            "f_bs_hz",
            "f_uav_hz",
            "f_sat_hz",
            "bw_ue_bs_hz",
            "bw_ue_sat_hz",
            "p_tx_ue_w",
            "g_rx_bs_linear",
            "t_ant_bs_k",
            "t_ant_uav_k",
            "t_ant_sat_k",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("nf_bs_db", "nf_uav_db", "nf_sat_db"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")

    @classmethod
    def from_system_config(
        cls,
        cfg: Any,
        *,
        uav_tx_antenna_gain_dbi: float = LDA_UAV_TX_ANTENNA_GAIN_DBI,
    ) -> "LdaRadioConfig":
        return cls(
            t0_k=float(cfg.T0),
            f_bs_hz=float(cfg.f_c),
            f_uav_hz=float(cfg.f_c_uav),
            f_sat_hz=float(cfg.f_c_sat),
            bw_ue_bs_hz=float(cfg.B_c) / float(cfg.J),
            bw_ue_sat_hz=float(cfg.B_sat) / (float(cfg.I) * float(cfg.J)),
            p_tx_ue_w=float(cfg.p_tx),
            p_tx_ue_sat_dbm=float(cfg.p_tx_ue_sat_dbm),
            g_tx_ue_sat_dbi=float(cfg.G_tx_ue_dbi),
            g_rx_bs_linear=float(cfg.G_rx_bs),
            g_rx_sat_dbi=float(cfg.G_rx_sat_dbi),
            g_tx_uav_dbi=float(uav_tx_antenna_gain_dbi),
            nf_bs_db=float(cfg.NF_BS_dB),
            nf_uav_db=float(cfg.NF_UAV_dB),
            nf_sat_db=float(cfg.NF_Sat_dB),
            t_ant_bs_k=float(cfg.T_ant_BS),
            t_ant_uav_k=float(cfg.T_ant_UAV),
            t_ant_sat_k=float(cfg.T_ant_Sat),
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "LdaRadioConfig":
        expected = {field.name for field in fields(cls)}
        missing = expected - set(data)
        if missing:
            raise ValueError(f"lda_radio is missing fields: {', '.join(sorted(missing))}")
        return cls(**{name: data[name] for name in expected})

    def as_dict(self) -> dict:
        return asdict(self)


def _platform_api() -> SimpleNamespace:
    """Import the lightweight platform API only when the adapter is built."""
    from spaceagentenv.communication.budget import link_budget
    from spaceagentenv.communication.config import LinkParameters
    from spaceagentenv.communication.direct import UserSatelliteGeometry
    from spaceagentenv.communication.models import (
        FreeSpacePropagation,
        SPEED_OF_LIGHT_M_S,
        calculate_noise_power_dbm,
    )
    from spaceagentenv.geometry.node_geometry import EarthEllipsoidGeometry
    from spaceagentenv.time_utils import format_utc, parse_utc

    return SimpleNamespace(
        link_budget=link_budget,
        LinkParameters=LinkParameters,
        UserSatelliteGeometry=UserSatelliteGeometry,
        FreeSpacePropagation=FreeSpacePropagation,
        SPEED_OF_LIGHT_M_S=SPEED_OF_LIGHT_M_S,
        calculate_noise_power_dbm=calculate_noise_power_dbm,
        EarthEllipsoidGeometry=EarthEllipsoidGeometry,
        format_utc=format_utc,
        parse_utc=parse_utc,
    )


def register_static_nodes(
    environment: Any, nodes: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Register caller-supplied static nodes in the platform node registry.

    Each spec has ``id``, ``type`` (``ground_station``/``user``/``uav``),
    ``latitude_deg``, ``longitude_deg`` and ``altitude_m``.  Satellite nodes
    must come from the platform catalog, not from this helper.
    """
    from spaceagentenv.nodes.core import Node, NodeType
    from spaceagentenv.nodes.providers import StaticPositionProvider

    registered = []
    for spec in nodes:
        node_type = NodeType(str(spec["type"]))
        if node_type is NodeType.SATELLITE:
            raise ValueError(
                "Static satellite nodes are not supported; use the platform catalog"
            )
        node = Node(
            str(spec["id"]),
            node_type,
            StaticPositionProvider(
                spec["latitude_deg"], spec["longitude_deg"], spec["altitude_m"]
            ),
        )
        environment.nodes.register(node)
        registered.append(node.id)
    return registered


class SpaceAgentFrameAdapter:
    """One-frame, multi-cell link budget adapter over ``SpaceEnvironment``."""

    def __init__(
        self,
        environment: Any,
        radio_config: LdaRadioConfig,
        *,
        relay_tx_power_w: float,
        minimum_elevation_deg: float = 10.0,
        minimum_snr_db: float = 0.0,
        system_loss_db: float = 0.0,
    ):
        self._platform = _platform_api()
        self.environment = environment
        if not isinstance(radio_config, LdaRadioConfig):
            raise TypeError("radio_config must be an LdaRadioConfig")
        if not math.isclose(radio_config.t0_k, 290.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                "SpaceAgentEnv's noise model uses a 290 K noise-figure reference; "
                f"LDA T0 is {radio_config.t0_k} K"
            )
        self.radio_config = radio_config
        self.relay_tx_power_w = _nonnegative(relay_tx_power_w, "relay_tx_power_w")
        self.minimum_elevation_deg = _finite(
            minimum_elevation_deg, "minimum_elevation_deg"
        )
        if not 0 <= self.minimum_elevation_deg <= 90:
            raise ValueError("minimum_elevation_deg must be in [0, 90]")
        self.minimum_snr_db = _finite(minimum_snr_db, "minimum_snr_db")
        self.system_loss_db = _finite(system_loss_db, "system_loss_db")
        if self.system_loss_db < 0:
            raise ValueError("system_loss_db must be nonnegative")
        self._propagation = self._platform.FreeSpacePropagation()
        self._ellipsoid = self._platform.EarthEllipsoidGeometry()
        self._satellite = self._platform.UserSatelliteGeometry(
            environment.timescale, True, self.minimum_elevation_deg
        )

    def _relay_power(self, override: float | None) -> float:
        return (
            self.relay_tx_power_w
            if override is None
            else _nonnegative(override, "relay_tx_power_w")
        )

    def _parameters(self, kind: str, relay_tx_power_w: float):
        p = self.radio_config
        if kind == "ue_bs":
            carrier, bandwidth = p.f_bs_hz, p.bw_ue_bs_hz
            tx, tx_gain = _dbm_from_w(p.p_tx_ue_w), 0.0
            rx_gain, nf, temperature = 10.0 * math.log10(p.g_rx_bs_linear), p.nf_bs_db, p.t_ant_bs_k
        elif kind == "ue_uav":
            carrier, bandwidth = p.f_uav_hz, p.bw_ue_bs_hz
            tx, tx_gain = _dbm_from_w(p.p_tx_ue_w), 0.0
            rx_gain, nf, temperature = 0.0, p.nf_uav_db, p.t_ant_uav_k
        elif kind == "ue_leo":
            carrier, bandwidth = p.f_sat_hz, p.bw_ue_sat_hz
            tx, tx_gain = p.p_tx_ue_sat_dbm, p.g_tx_ue_sat_dbi
            rx_gain, nf, temperature = p.g_rx_sat_dbi, p.nf_sat_db, p.t_ant_sat_k
        elif kind == "uav_leo":
            carrier, bandwidth = p.f_sat_hz, p.bw_ue_sat_hz
            tx = _dbm_from_w(relay_tx_power_w) if relay_tx_power_w else None
            tx_gain = p.g_tx_uav_dbi
            rx_gain, nf, temperature = p.g_rx_sat_dbi, p.nf_sat_db, p.t_ant_sat_k
        else:
            raise UnsupportedFrameLinkError(kind)
        return self._platform.LinkParameters(
            carrier_frequency_hz=carrier,
            bandwidth_hz=bandwidth,
            tx_power_dbm=tx,
            tx_antenna_gain_dbi=tx_gain,
            rx_antenna_gain_dbi=rx_gain,
            system_loss_db=self.system_loss_db,
            noise_figure_db=nf,
            noise_temperature_k=temperature,
            minimum_snr_db=self.minimum_snr_db,
        )

    def evaluate_link(
        self,
        kind: str,
        source_id: str,
        target_id: str,
        timestamp: Any,
        *,
        cell_id: str | None = None,
        relay_tx_power_w: float | None = None,
    ) -> dict:
        """Budget one directed link at one timestamp.

        Unsupported kinds and node-role mismatches raise instead of falling
        back to a fabricated connection.
        """
        if kind not in _LINK_ROLES:
            raise UnsupportedFrameLinkError(kind)
        expected_source, expected_target = _LINK_ROLES[kind]
        source = self.environment.nodes.get(source_id)
        target = self.environment.nodes.get(target_id)
        actual = (source.node_type.value, target.node_type.value)
        if actual != (expected_source, expected_target):
            raise NodeRoleError(
                kind, source.id, target.id, actual[0], actual[1],
                expected_source, expected_target,
            )

        timestamp = self._platform.parse_utc(timestamp)
        formatted = self._platform.format_utc(timestamp)
        relay_w = self._relay_power(relay_tx_power_w)
        parameters = self._parameters(kind, relay_w)
        if kind in ("ue_leo", "uav_leo"):
            geometry = self._satellite.calculate(source, target, timestamp)
            geometry_available = bool(geometry["geometry_available"])
            gate = (
                f"elevation_deg >= {self.minimum_elevation_deg} and line_of_sight"
            )
            elevation = float(geometry["elevation_deg"])
            azimuth = float(geometry["azimuth_deg"])
            observer = geometry.get("elevation_observer")
        else:
            geometry = self._ellipsoid.calculate(source, target, timestamp)
            geometry_available = bool(geometry["line_of_sight"])
            gate = "line_of_sight (WGS84 ellipsoid, no terrain)"
            elevation = azimuth = None
            observer = None

        relay_disabled = kind == "uav_leo" and relay_w == 0.0
        if relay_disabled:
            # Without a signal, dBm and SNR do not apply; geometry and noise do.
            budget = {
                "geometry_available": geometry_available,
                "communication_available": False,
                "budget_valid": False,
                "path_loss_db": self._propagation.path_loss_db(
                    geometry["distance_m"], parameters.carrier_frequency_hz
                ),
                "received_power_dbm": None,
                "noise_power_dbm": self._platform.calculate_noise_power_dbm(
                    parameters.bandwidth_hz, parameters.noise_figure_db,
                    parameters.noise_temperature_k,
                ),
                "snr_db": None,
                "capacity_bps": 0.0,
                "capacity_mbps": 0.0,
                "parameters": asdict(parameters),
            }
        else:
            budget = self._platform.link_budget(
                geometry["distance_m"], geometry_available, parameters, self._propagation
            )
        distance_m = float(geometry["distance_m"])
        return {
            "kind": kind,
            "cell_id": cell_id,
            "timestamp": formatted,
            "source": {"id": source.id, "type": source.node_type.value},
            "target": {"id": target.id, "type": target.node_type.value},
            "distance_m": distance_m,
            "propagation_delay_s": distance_m / self._platform.SPEED_OF_LIGHT_M_S,
            "tx_power_w": 0.0 if relay_disabled else _w_from_dbm(parameters.tx_power_dbm),
            "relay_transmitter_enabled": (not relay_disabled) if kind == "uav_leo" else None,
            "geometry_available": bool(budget["geometry_available"]),
            "communication_available": bool(budget["communication_available"]),
            "budget_valid": bool(budget["budget_valid"]),
            "path_loss_db": budget["path_loss_db"],
            "received_power_dbm": budget["received_power_dbm"],
            "noise_power_dbm": budget["noise_power_dbm"],
            "snr_db": budget["snr_db"],
            "capacity_bps": budget["capacity_bps"],
            "capacity_mbps": budget["capacity_mbps"],
            "parameters": budget["parameters"],
            "geometry": {
                "model": geometry.get(
                    "geometry_model", "WGS84 ellipsoid segment occultation (no terrain)"
                ),
                "position_frame": geometry.get("position_frame", "ITRS / ECEF"),
                "line_of_sight": bool(geometry["line_of_sight"]),
                "elevation_deg": elevation,
                "azimuth_deg": azimuth,
                "elevation_observer": observer,
                "minimum_elevation_deg": (
                    self.minimum_elevation_deg
                    if kind in ("ue_leo", "uav_leo")
                    else None
                ),
                "visibility_gate": gate,
            },
            "units": dict(_UNITS),
            "model": {
                "platform": "SpaceAgentEnv",
                "budget_function": (
                    "not applied (relay transmitter disabled)" if relay_disabled
                    else "spaceagentenv.communication.budget.link_budget"
                ),
                "propagation_model": "FreeSpacePropagation (FSPL)",
                "capacity_model": "calculate_shannon_capacity_bps",
                "rate_kind": "shannon_upper_bound_per_hop",
                "fading_model": "none (platform physical backend)",
                "relay_hop": kind in ("ue_uav", "uav_leo"),
            },
        }

    def evaluate_frame(
        self,
        timestamp: Any,
        cells: Mapping[str, Sequence[str]],
        satellite_id: str,
        relay_uav_id: str,
        *,
        relay_tx_power_w: float | None = None,
    ) -> dict:
        """Evaluate every UE->BS, UE->LEO, UE->UAV and the UAV->LEO hop."""
        normalized: dict[str, tuple[str, ...]] = {}
        seen_users: set[str] = set()
        for base_station_id, user_ids in cells.items():
            users = tuple(str(user_id) for user_id in user_ids)
            if not users:
                raise ValueError(f"Cell {base_station_id!r} has no users")
            for user_id in users:
                if user_id in seen_users:
                    raise ValueError(
                        f"User {user_id!r} is mapped to more than one cell"
                    )
                seen_users.add(user_id)
            normalized[str(base_station_id)] = users
        if not normalized:
            raise ValueError("cells must contain at least one base station")

        timestamp = self._platform.parse_utc(timestamp)
        formatted = self._platform.format_utc(timestamp)
        relay_w = self._relay_power(relay_tx_power_w)
        links = []
        for base_station_id, users in normalized.items():
            for user_id in users:
                for kind, target_id in (
                    ("ue_bs", base_station_id),
                    ("ue_leo", satellite_id),
                    ("ue_uav", relay_uav_id),
                ):
                    links.append(
                        self.evaluate_link(
                            kind,
                            user_id,
                            target_id,
                            timestamp,
                            cell_id=base_station_id,
                            relay_tx_power_w=relay_w,
                        )
                    )
        relay_link = self.evaluate_link(
            "uav_leo",
            relay_uav_id,
            satellite_id,
            timestamp,
            relay_tx_power_w=relay_w,
        )
        relay_link["cell_ids"] = list(normalized)
        links.append(relay_link)

        return {
            "schema_version": 1,
            "frame_kind": "physical_link_budget_only",
            "timestamp": formatted,
            "scenario": {
                "kind": "caller_supplied_physical_scenario",
                "cells": [
                    {"base_station_id": base_station_id, "user_ids": list(users)}
                    for base_station_id, users in normalized.items()
                ],
                "satellite_id": satellite_id,
                "relay_uav_id": relay_uav_id,
                "relay_tx_power_w": relay_w,
                "minimum_elevation_deg": self.minimum_elevation_deg,
            },
            "links": links,
            "counts": dict(Counter(link["kind"] for link in links)),
            "units": dict(_UNITS),
            "end_to_end_capacity_bps": None,
            "model": {
                "platform": "SpaceAgentEnv",
                "physical_backend": "free-space path loss + platform link_budget",
                "geometry": "WGS84/Skyfield; satellite hops gated by elevation",
                "rate_kind": "shannon_upper_bound_per_hop",
                "lda_fading": {
                    "model": "Shadowed-Rician",
                    "applied": False,
                },
                "lda_relay": {
                    "model": "AF-MRC",
                    "applied": False,
                    "end_to_end_capacity_bps": None,
                    "note": "per-hop capacities are not additive",
                },
            },
        }


def frame_to_json(frame: Mapping[str, Any], *, indent: int | None = None) -> str:
    """Serialize a frame with strict JSON (no NaN/Infinity)."""
    kwargs: dict[str, Any] = {"allow_nan": False, "sort_keys": True}
    if indent is None:
        kwargs["separators"] = (",", ":")
    return json.dumps(frame, indent=indent, **kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--spaceagent-root",
        default=os.environ.get("SPACEAGENT_ROOT"),
        help="SpaceAgentEnv project root (default: SPACEAGENT_ROOT)",
    )
    parser.add_argument(
        "--scenario", required=True, help="scenario JSON path, or - for stdin"
    )
    parser.add_argument("--output", default="-", help="output JSON path, or - for stdout")
    args = parser.parse_args(argv)
    if not args.spaceagent_root:
        parser.error("--spaceagent-root is required (or set SPACEAGENT_ROOT)")

    if args.scenario == "-":
        payload = json.load(sys.stdin)
    else:
        payload = json.loads(Path(args.scenario).read_text(encoding="utf-8"))

    from spaceagentenv import SpaceEnvironment

    environment = SpaceEnvironment(Path(args.spaceagent_root))
    if payload.get("nodes"):
        register_static_nodes(environment, payload["nodes"])
    adapter = SpaceAgentFrameAdapter(
        environment,
        LdaRadioConfig.from_mapping(payload["lda_radio"]),
        relay_tx_power_w=float(payload["relay_tx_power_w"]),
        minimum_elevation_deg=float(payload.get("minimum_elevation_deg", 10.0)),
    )
    frame = adapter.evaluate_frame(
        payload["timestamp"],
        payload["cells"],
        payload["satellite_id"],
        payload["relay_uav_id"],
    )
    text = frame_to_json(frame, indent=2)
    if args.output == "-":
        print(text)
    else:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
