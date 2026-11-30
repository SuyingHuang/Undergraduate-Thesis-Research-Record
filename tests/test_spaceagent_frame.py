"""Acceptance tests for the per-frame LDA -> SpaceAgentEnv link budget.

The tests use the checked-in SpaceAgentEnv snapshot (``SPACEAGENT_ROOT``) and
synthetic 2-BS x 2-UE local positions.  That is an acceptance fixture, not a
formal LDA scenario or a performance baseline.
"""

import ast
import contextlib
from dataclasses import asdict, replace
import importlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SystemConfig

try:
    _frame_module = importlib.import_module("core.channels.spaceagent_frame")
except ModuleNotFoundError:
    _frame_module = importlib.import_module("spaceagent_frame")

LdaRadioConfig = _frame_module.LdaRadioConfig
NodeRoleError = _frame_module.NodeRoleError
SpaceAgentFrameAdapter = _frame_module.SpaceAgentFrameAdapter
UnsupportedFrameLinkError = _frame_module.UnsupportedFrameLinkError
frame_to_json = _frame_module.frame_to_json
main = _frame_module.main
register_static_nodes = _frame_module.register_static_nodes


@unittest.skipUnless(os.environ.get("SPACEAGENT_ROOT"), "SPACEAGENT_ROOT is not set")
class SpaceAgentFrameTests(unittest.TestCase):
    FRAME_1 = "2026-09-29T12:33:00Z"
    FRAME_2 = "2026-09-29T12:33:01Z"
    INVISIBLE = "2026-09-29T12:30:00Z"
    BELOW_THRESHOLD = "2026-09-29T12:32:00Z"
    SATELLITE = "ISS_25544"
    RELAY = "UAV_001"
    CELLS = {
        "CELL_A_BS": ("CELL_A_UE_1", "CELL_A_UE_2"),
        "CELL_B_BS": ("CELL_B_UE_1", "CELL_B_UE_2"),
    }
    NODE_SPECS = (
        {"id": "CELL_A_BS", "type": "ground_station", "latitude_deg": 22.5000, "longitude_deg": 114.0000, "altitude_m": 50.0},
        {"id": "CELL_A_UE_1", "type": "user", "latitude_deg": 22.5045, "longitude_deg": 114.0045, "altitude_m": 1.5},
        {"id": "CELL_A_UE_2", "type": "user", "latitude_deg": 22.4955, "longitude_deg": 113.9955, "altitude_m": 1.5},
        {"id": "CELL_B_BS", "type": "ground_station", "latitude_deg": 22.5135, "longitude_deg": 114.0135, "altitude_m": 50.0},
        {"id": "CELL_B_UE_1", "type": "user", "latitude_deg": 22.5180, "longitude_deg": 114.0180, "altitude_m": 1.5},
        {"id": "CELL_B_UE_2", "type": "user", "latitude_deg": 22.5090, "longitude_deg": 114.0090, "altitude_m": 1.5},
    )

    @classmethod
    def setUpClass(cls):
        try:
            from spaceagentenv import SpaceEnvironment
            from spaceagentenv.communication.budget import link_budget
            from spaceagentenv.communication.config import LinkParameters
            from spaceagentenv.communication.direct import UserSatelliteGeometry
            from spaceagentenv.communication.models import (
                FreeSpacePropagation,
                SPEED_OF_LIGHT_M_S,
            )
            from spaceagentenv.geometry.node_geometry import EarthEllipsoidGeometry
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest(f"SpaceAgentEnv unavailable: {exc}")

        cls.SpaceEnvironment = SpaceEnvironment
        cls.link_budget = link_budget
        cls.LinkParameters = LinkParameters
        cls.UserSatelliteGeometry = UserSatelliteGeometry
        cls.FreeSpacePropagation = FreeSpacePropagation
        cls.SPEED_OF_LIGHT_M_S = SPEED_OF_LIGHT_M_S
        cls.EarthEllipsoidGeometry = EarthEllipsoidGeometry

        cls.cfg = SystemConfig()
        cls.env = SpaceEnvironment(Path(os.environ["SPACEAGENT_ROOT"]))
        register_static_nodes(cls.env, cls.NODE_SPECS)
        cls.radio = LdaRadioConfig.from_system_config(cls.cfg)
        cls.adapter = SpaceAgentFrameAdapter(
            cls.env, cls.radio, relay_tx_power_w=5.0
        )
        cls.frame1 = cls.adapter.evaluate_frame(
            cls.FRAME_1, cls.CELLS, cls.SATELLITE, cls.RELAY
        )
        cls.frame2 = cls.adapter.evaluate_frame(
            cls.FRAME_2, cls.CELLS, cls.SATELLITE, cls.RELAY
        )

    def _records(self, frame, kind):
        return [record for record in frame["links"] if record["kind"] == kind]

    def _first(self, frame, kind):
        return self._records(frame, kind)[0]

    def _expected_parameters(self, kind, relay_tx_power_w=5.0):
        cfg = self.cfg
        common = {
            "system_loss_db": 0.0,
            "minimum_snr_db": 0.0,
        }
        if kind == "ue_bs":
            return self.LinkParameters(
                carrier_frequency_hz=cfg.f_c,
                bandwidth_hz=cfg.B_c / cfg.J,
                tx_power_dbm=10 * math.log10(cfg.p_tx * 1000),
                tx_antenna_gain_dbi=0.0,
                rx_antenna_gain_dbi=10 * math.log10(cfg.G_rx_bs),
                noise_figure_db=cfg.NF_BS_dB,
                noise_temperature_k=cfg.T_ant_BS,
                **common,
            )
        if kind == "ue_uav":
            return self.LinkParameters(
                carrier_frequency_hz=cfg.f_c_uav,
                bandwidth_hz=cfg.B_c / cfg.J,
                tx_power_dbm=10 * math.log10(cfg.p_tx * 1000),
                tx_antenna_gain_dbi=0.0,
                rx_antenna_gain_dbi=0.0,
                noise_figure_db=cfg.NF_UAV_dB,
                noise_temperature_k=cfg.T_ant_UAV,
                **common,
            )
        if kind == "ue_leo":
            return self.LinkParameters(
                carrier_frequency_hz=cfg.f_c_sat,
                bandwidth_hz=cfg.B_sat / (cfg.I * cfg.J),
                tx_power_dbm=cfg.p_tx_ue_sat_dbm,
                tx_antenna_gain_dbi=cfg.G_tx_ue_dbi,
                rx_antenna_gain_dbi=cfg.G_rx_sat_dbi,
                noise_figure_db=cfg.NF_Sat_dB,
                noise_temperature_k=cfg.T_ant_Sat,
                **common,
            )
        if kind == "uav_leo":
            return self.LinkParameters(
                carrier_frequency_hz=cfg.f_c_sat,
                bandwidth_hz=cfg.B_sat / (cfg.I * cfg.J),
                tx_power_dbm=10 * math.log10(relay_tx_power_w * 1000),
                tx_antenna_gain_dbi=self.radio.g_tx_uav_dbi,
                rx_antenna_gain_dbi=cfg.G_rx_sat_dbi,
                noise_figure_db=cfg.NF_Sat_dB,
                noise_temperature_k=cfg.T_ant_Sat,
                **common,
            )
        raise AssertionError(f"unexpected kind {kind}")

    def test_two_consecutive_frames_cover_two_by_two_mapping(self):
        for frame, stamp in ((self.frame1, self.FRAME_1), (self.frame2, self.FRAME_2)):
            self.assertEqual(frame["frame_kind"], "physical_link_budget_only")
            self.assertEqual(frame["timestamp"], stamp)
            self.assertEqual(
                frame["counts"],
                {"ue_bs": 4, "ue_leo": 4, "ue_uav": 4, "uav_leo": 1},
            )
            self.assertIsNone(frame["end_to_end_capacity_bps"])
            self.assertEqual(frame["model"]["lda_relay"]["applied"], False)
            self.assertEqual(frame["model"]["lda_fading"]["applied"], False)
            self.assertEqual(
                len({(r["source"]["id"], r["target"]["id"], r["kind"]) for r in frame["links"]}),
                13,
            )
            self.assertEqual({r["timestamp"] for r in frame["links"]}, {stamp})

            expected_ue_bs = {
                (user, bs) for bs, users in self.CELLS.items() for user in users
            }
            actual_ue_bs = {
                (r["source"]["id"], r["target"]["id"])
                for r in self._records(frame, "ue_bs")
            }
            self.assertEqual(actual_ue_bs, expected_ue_bs)
            self.assertEqual(
                {r["target"]["id"] for r in self._records(frame, "ue_leo")},
                {self.SATELLITE},
            )
            self.assertEqual(
                {r["target"]["id"] for r in self._records(frame, "ue_uav")},
                {self.RELAY},
            )
            relay = self._first(frame, "uav_leo")
            self.assertEqual((relay["source"]["id"], relay["target"]["id"]),
                             (self.RELAY, self.SATELLITE))
            self.assertEqual(relay["cell_ids"], list(self.CELLS))
            for record in self._records(frame, "ue_bs"):
                self.assertEqual(record["cell_id"], record["target"]["id"])
            json.loads(frame_to_json(frame))

        self.assertNotEqual(
            self._first(self.frame1, "uav_leo")["distance_m"],
            self._first(self.frame2, "uav_leo")["distance_m"],
        )
        self.assertNotEqual(
            self._first(self.frame1, "uav_leo")["capacity_bps"],
            self._first(self.frame2, "uav_leo")["capacity_bps"],
        )

    def test_budget_matches_platform_with_explicit_lda_parameters(self):
        cases = (
            ("ue_bs", self._first(self.frame1, "ue_bs")),
            ("ue_uav", self._first(self.frame1, "ue_uav")),
            ("ue_leo", self._first(self.frame1, "ue_leo")),
            ("uav_leo", self._first(self.frame1, "uav_leo")),
        )
        sigma = {
            "ue_bs": self.cfg.sigma1,
            "ue_uav": self.cfg.sigma_uavr,
            "ue_leo": self.cfg.sigma2,
            "uav_leo": self.cfg.sigma2,
        }
        for kind, record in cases:
            expected_parameters = self._expected_parameters(kind)
            self.assertEqual(record["parameters"], asdict(expected_parameters))

            source = self.env.nodes.get(record["source"]["id"])
            target = self.env.nodes.get(record["target"]["id"])
            if kind in ("ue_leo", "uav_leo"):
                geometry = self.UserSatelliteGeometry(
                    self.env.timescale, True, 10.0
                ).calculate(source, target, record["timestamp"])
                available = geometry["geometry_available"]
            else:
                geometry = self.EarthEllipsoidGeometry().calculate(
                    source, target, record["timestamp"]
                )
                available = geometry["line_of_sight"]
            self.assertAlmostEqual(record["distance_m"], geometry["distance_m"], places=9)
            self.assertEqual(record["geometry_available"], bool(available))

            expected_budget = self.__class__.link_budget(
                geometry["distance_m"],
                record["geometry_available"],
                expected_parameters,
                self.FreeSpacePropagation(),
            )
            for key in (
                "path_loss_db",
                "received_power_dbm",
                "noise_power_dbm",
                "snr_db",
                "capacity_bps",
                "capacity_mbps",
            ):
                self.assertAlmostEqual(record[key], expected_budget[key], places=9)
            self.assertAlmostEqual(
                record["noise_power_dbm"],
                10 * math.log10(sigma[kind] * 1000),
                places=9,
            )

    def test_units_and_parameter_provenance(self):
        cfg = self.cfg
        self.assertEqual(self.radio.bw_ue_bs_hz, cfg.B_c / cfg.J)
        self.assertEqual(self.radio.bw_ue_sat_hz, cfg.B_sat / (cfg.I * cfg.J))
        import config
        source = Path(config.__file__).parent / "core/channels/uavr_channel.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        channel = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                       and node.name == "SimplifiedUAVRelayChannel")
        gain = next(ast.literal_eval(node.value) for node in channel.body
                    if isinstance(node, ast.Assign) and any(
                        isinstance(target, ast.Name) and target.id == "G_TX_UAV_DBI"
                        for target in node.targets))
        self.assertEqual(self.radio.g_tx_uav_dbi, gain)

        expected_frequency = {
            "ue_bs": cfg.f_c,
            "ue_uav": cfg.f_c_uav,
            "ue_leo": cfg.f_c_sat,
            "uav_leo": cfg.f_c_sat,
        }
        expected_bandwidth = {
            "ue_bs": cfg.B_c / cfg.J,
            "ue_uav": cfg.B_c / cfg.J,
            "ue_leo": cfg.B_sat / (cfg.I * cfg.J),
            "uav_leo": cfg.B_sat / (cfg.I * cfg.J),
        }
        for record in self.frame1["links"]:
            parameters = record["parameters"]
            self.assertEqual(parameters["carrier_frequency_hz"], expected_frequency[record["kind"]])
            self.assertEqual(parameters["bandwidth_hz"], expected_bandwidth[record["kind"]])
            self.assertGreater(record["distance_m"], 0)
            self.assertGreater(record["propagation_delay_s"], 0)
            self.assertAlmostEqual(
                record["propagation_delay_s"],
                record["distance_m"] / self.SPEED_OF_LIGHT_M_S,
                places=15,
            )
            self.assertAlmostEqual(
                record["capacity_mbps"], record["capacity_bps"] / 1e6, places=9
            )
            self.assertAlmostEqual(
                record["tx_power_w"],
                10 ** ((parameters["tx_power_dbm"] - 30) / 10),
                places=12,
            )
            self.assertEqual(record["units"]["bandwidth"], "Hz")
            self.assertEqual(record["units"]["capacity"], "bps")
            if record["communication_available"]:
                self.assertGreater(record["capacity_bps"], 0)
        self.assertAlmostEqual(
            self._first(self.frame1, "uav_leo")["tx_power_w"], 5.0, places=12
        )

    def test_bandwidth_change_raises_noise_and_capacity(self):
        wide_radio = replace(
            self.radio,
            bw_ue_bs_hz=2 * self.radio.bw_ue_bs_hz,
            bw_ue_sat_hz=2 * self.radio.bw_ue_sat_hz,
        )
        wide_adapter = SpaceAgentFrameAdapter(
            self.env, wide_radio, relay_tx_power_w=5.0
        )
        wide_frame = wide_adapter.evaluate_frame(
            self.FRAME_1, self.CELLS, self.SATELLITE, self.RELAY
        )
        for kind in ("ue_bs", "uav_leo"):
            narrow = self._first(self.frame1, kind)
            wide = self._first(wide_frame, kind)
            self.assertTrue(narrow["communication_available"])
            self.assertTrue(wide["communication_available"])
            self.assertEqual(
                wide["parameters"]["bandwidth_hz"],
                2 * narrow["parameters"]["bandwidth_hz"],
            )
            self.assertGreater(wide["noise_power_dbm"], narrow["noise_power_dbm"])
            self.assertLess(wide["snr_db"], narrow["snr_db"])
            self.assertAlmostEqual(
                wide["snr_db"] - narrow["snr_db"], -10 * math.log10(2), places=6
            )
            self.assertGreater(wide["capacity_bps"], narrow["capacity_bps"])

    def test_relay_power_changes_only_uav_leo(self):
        high = self.adapter.evaluate_frame(
            self.FRAME_1, self.CELLS, self.SATELLITE, self.RELAY,
            relay_tx_power_w=10.0,
        )
        low_relay = self._first(self.frame1, "uav_leo")
        high_relay = self._first(high, "uav_leo")
        self.assertAlmostEqual(
            high_relay["snr_db"] - low_relay["snr_db"], 10 * math.log10(2), places=6
        )
        self.assertGreater(high_relay["capacity_bps"], low_relay["capacity_bps"])
        self.assertAlmostEqual(high_relay["tx_power_w"], 10.0, places=12)
        self.assertAlmostEqual(high_relay["parameters"]["tx_power_dbm"], 40.0, places=9)
        self.assertEqual(high["scenario"]["relay_tx_power_w"], 10.0)
        self.assertIsNone(high["end_to_end_capacity_bps"])

        for kind in ("ue_bs", "ue_leo", "ue_uav"):
            low_total = sum(r["capacity_bps"] for r in self._records(self.frame1, kind))
            high_total = sum(r["capacity_bps"] for r in self._records(high, kind))
            self.assertEqual(low_total, high_total)

    def test_zero_relay_power_and_restore(self):
        zero_adapter = SpaceAgentFrameAdapter(self.env, self.radio, relay_tx_power_w=0.0)
        for stamp in (self.FRAME_1, "2026-09-29T12:33:05Z"):
            positive = self.adapter.evaluate_frame(stamp, self.CELLS, self.SATELLITE, self.RELAY)
            disabled = self.adapter.evaluate_frame(stamp, self.CELLS, self.SATELLITE, self.RELAY, relay_tx_power_w=0.0)
            constructed = zero_adapter.evaluate_frame(stamp, self.CELLS, self.SATELLITE, self.RELAY)
            restored = zero_adapter.evaluate_frame(stamp, self.CELLS, self.SATELLITE, self.RELAY, relay_tx_power_w=5.0)
            self.assertEqual(disabled, constructed)
            self.assertEqual(positive, restored)
            for kind in ("ue_bs", "ue_leo", "ue_uav"):
                self.assertEqual(self._records(positive, kind), self._records(disabled, kind))
                for record in self._records(disabled, kind):
                    single = self.adapter.evaluate_link(kind, record["source"]["id"], record["target"]["id"], stamp, cell_id=record["cell_id"], relay_tx_power_w=0.0)
                    self.assertEqual(single, record)
            relay = self._first(disabled, "uav_leo")
            reference = self._first(positive, "uav_leo")
            for key in ("timestamp", "source", "target", "distance_m", "geometry", "geometry_available", "path_loss_db", "noise_power_dbm"):
                self.assertEqual(relay[key], reference[key])
            self.assertFalse(relay["relay_transmitter_enabled"])
            self.assertEqual(relay["tx_power_w"], 0.0)
            self.assertFalse(relay["communication_available"])
            self.assertFalse(relay["budget_valid"])
            self.assertEqual(relay["capacity_bps"], 0.0)
            self.assertEqual(relay["capacity_mbps"], 0.0)
            self.assertIsNone(relay["parameters"]["tx_power_dbm"])
            self.assertIsNone(relay["received_power_dbm"])
            self.assertIsNone(relay["snr_db"])
            self.assertEqual(json.loads(frame_to_json(disabled)), disabled)
            single = zero_adapter.evaluate_link("uav_leo", self.RELAY, self.SATELLITE, stamp)
            self.assertEqual(single, {k: v for k, v in relay.items() if k != "cell_ids"})
        for invalid in (-1.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(power=invalid):
                with self.assertRaises(ValueError):
                    SpaceAgentFrameAdapter(self.env, self.radio, relay_tx_power_w=invalid)
                with self.assertRaises(ValueError):
                    self.adapter.evaluate_frame(self.FRAME_1, self.CELLS, self.SATELLITE, self.RELAY, relay_tx_power_w=invalid)
                with self.assertRaises(ValueError):
                    self.adapter.evaluate_link("ue_bs", "CELL_A_UE_1", "CELL_A_BS", self.FRAME_1, relay_tx_power_w=invalid)

    def test_invisible_and_below_threshold_links_are_not_fabricated(self):
        invisible = self.adapter.evaluate_frame(
            self.INVISIBLE, self.CELLS, self.SATELLITE, self.RELAY
        )
        for kind in ("ue_leo", "uav_leo"):
            for record in self._records(invisible, kind):
                self.assertFalse(record["geometry_available"])
                self.assertFalse(record["communication_available"])
                self.assertFalse(record["budget_valid"])
                self.assertEqual(record["capacity_bps"], 0.0)
                self.assertLess(record["geometry"]["elevation_deg"], 10.0)
        for kind in ("ue_bs", "ue_uav"):
            self.assertTrue(
                all(r["communication_available"] for r in self._records(invisible, kind))
            )

        below = self.adapter.evaluate_frame(
            self.BELOW_THRESHOLD, self.CELLS, self.SATELLITE, self.RELAY
        )
        record = self._first(below, "ue_leo")
        self.assertTrue(record["geometry"]["line_of_sight"])
        self.assertFalse(record["geometry_available"])
        self.assertGreaterEqual(record["geometry"]["elevation_deg"], 0)
        self.assertLess(record["geometry"]["elevation_deg"], 10)
        self.assertEqual(record["capacity_bps"], 0.0)
        self.assertFalse(record["communication_available"])

    def test_unsupported_link_and_node_mismatch_raise(self):
        user, other_user, base_station = (
            "CELL_A_UE_1", "CELL_A_UE_2", "CELL_A_BS",
        )
        with self.assertRaises(UnsupportedFrameLinkError):
            self.adapter.evaluate_link("ue_ue", user, other_user, self.FRAME_1)
        with self.assertRaises(NodeRoleError):
            self.adapter.evaluate_link("ue_bs", user, self.SATELLITE, self.FRAME_1)
        with self.assertRaises(NodeRoleError):
            self.adapter.evaluate_link("ue_leo", self.RELAY, self.SATELLITE, self.FRAME_1)
        with self.assertRaises(NodeRoleError):
            self.adapter.evaluate_frame(
                self.FRAME_1, self.CELLS, self.RELAY, self.RELAY
            )
        with self.assertRaises(ValueError):
            self.adapter.evaluate_frame(
                self.FRAME_1, self.CELLS, "NO_SUCH_SATELLITE", self.RELAY
            )
        with self.assertRaises(ValueError):
            self.adapter.evaluate_frame(
                self.FRAME_1,
                {base_station: (user,), "CELL_B_BS": (user,)},
                self.SATELLITE,
                self.RELAY,
            )

    def test_cli_json_round_trip(self):
        payload = {
            "timestamp": self.FRAME_1,
            "cells": {bs: list(users) for bs, users in self.CELLS.items()},
            "satellite_id": self.SATELLITE,
            "relay_uav_id": self.RELAY,
            "relay_tx_power_w": 0.0,
            "minimum_elevation_deg": 10.0,
            "lda_radio": self.radio.as_dict(),
            "nodes": [dict(spec) for spec in self.NODE_SPECS],
        }
        with tempfile.TemporaryDirectory() as tmp:
            scenario_path = Path(tmp) / "frame.json"
            scenario_path.write_text(json.dumps(payload), encoding="utf-8")
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                exit_code = main([
                    "--spaceagent-root", os.environ["SPACEAGENT_ROOT"],
                    "--scenario", str(scenario_path),
                ])
        self.assertEqual(exit_code, 0)
        frame = json.loads(stream.getvalue())
        self.assertEqual(frame["timestamp"], self.FRAME_1)
        self.assertEqual(frame["counts"], self.frame1["counts"])
        relay = self._first(frame, "uav_leo")
        self.assertEqual(relay["tx_power_w"], 0.0)
        self.assertIsNone(relay["snr_db"])
        self.assertEqual(relay["capacity_bps"], 0.0)
        for kind in ("ue_bs", "ue_leo", "ue_uav"):
            self.assertEqual(self._records(frame, kind), self._records(self.frame1, kind))
        payload["relay_tx_power_w"] = 5.0
        stream = io.StringIO()
        with patch("sys.stdin", io.StringIO(json.dumps(payload))), contextlib.redirect_stdout(stream):
            exit_code = main(["--spaceagent-root", os.environ["SPACEAGENT_ROOT"], "--scenario", "-"])
        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stream.getvalue()), self.frame1)

    def test_adapter_source_has_no_example_ids_or_local_paths(self):
        source = Path(_frame_module.__file__).read_text(encoding="utf-8")
        for marker in ("UE_001", "UAV_001", "ISS_25544", "CELL_A_BS", "/home/hp"):
            self.assertNotIn(marker, source)
        self.assertNotIn("import torch", source)


if __name__ == "__main__":
    unittest.main()
