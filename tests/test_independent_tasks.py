"""Deterministic E1–E4 fixtures. Run against the real scoring and commit paths."""

import copy
import unittest
from unittest.mock import patch

import numpy as np

from analysis.independent_tasks import TaskObserver
from analysis.task_audit import FrameState, check_sat_limit, drift, inspect_frame
from core.agents.baselines import HeuristicAgent
from core.env import SAGINEnvironment
from core.models.tcopq import check_local_feasibility
from tests.helpers import small_config


class Fixture:
    def __init__(self, *, users=1, relay=False, feedback="zero_delay"):
        cfg = small_config()
        cfg.I, cfg.J, cfg.use_uav_relay = 1, users, relay
        cfg._update_bandwidth_params()
        self.cfg = cfg
        self.env = SAGINEnvironment(cfg)
        self.agent = HeuristicAgent(cfg)
        self.ledger = TaskObserver("fixture", feedback=feedback)

    def step(self, bits, route="local", speed=0.0, upload=1.0, *, observe=True):
        """Use specified feasible frequencies/links to isolate the timing and accounting."""
        cfg, env = self.cfg, self.env
        shape = (cfg.I, cfg.J)

        def mat(value):
            return np.broadcast_to(np.asarray(value, float), shape).copy()

        work, rate = mat(bits), mat(bits) / mat(upload)
        rate[work == 0] = 1e6
        local = check_local_feasibility(work, mat(cfg.f_max_UE), cfg)
        if (route == "local") != bool(np.all(local)):
            raise ValueError("fixture must respect local feasibility")
        bs = mat(int(route == "BS")).astype(int)
        bs_mask = (local == 0) & (bs == 1)
        sat_mask = (local == 0) & (bs == 0)
        prop = mat(cfg.H_sat / cfg.c)
        links = (rate, rate, prop)
        env.current_snr_ue_leo = np.expm1(np.log(2) * rate / cfg.bw_per_user_sat)
        env.current_uavr_power = 2.0 if cfg.use_uav_relay else 0.0
        env.current_d_bs = env.current_h_sq = mat(1.0)
        env.prepare_frame()
        before = FrameState.capture(env)
        fb, fs = mat(speed) * bs_mask, mat(speed) * sat_mask
        G1, d = self.agent.calculate_objective(
            env,
            work,
            local,
            bs_mask,
            sat_mask,
            fb,
            fs,
            mat(cfg.f_max_UE),
            np.where(bs_mask, work / rate, 0.0),
            np.maximum(0, cfg.tau - np.where(sat_mask, work / rate, 0.0) - prop),
        )
        a = {"l": local, "b": bs, "f_bs": fb, "f_sat": fs, "details": d, "G1": G1}
        with patch.object(env.uavr_channel, "calculate_enhanced_sat_rate", return_value=rate):
            env.step(a, work)
        if observe:
            self.ledger.observe(before, env, work, links, a)
        return before, work, links, a

    def row(self, frame=0, user=0):
        return self.ledger.tasks[f"fixture/{frame}/0/{user}"]


class TimingAndBalanceTests(unittest.TestCase):
    def test_local_same_frame_feedback_and_duplicate(self):
        f = Fixture(feedback="observed")
        f.step(2e6)
        self.assertEqual(f.row()["computation_end"], 2.0)
        self.assertIsNone(f.row()["delivery_time"])
        f.ledger.accept_delivery(f.row()["task_id"], 2.25)
        self.assertEqual(f.row()["delivery_time"], 2.25)
        with self.assertRaises(ValueError):
            f.ledger.accept_delivery(f.row()["task_id"], 2.5)

    def test_cross_two_frames(self):
        f = Fixture()
        f.step(6e6, "BS", 1e8, 1.0)
        self.assertEqual(f.row()["remaining_workload"], 2e6)
        self.assertEqual(next(f.ledger.rows(5))["delivery_state"], "right_censored")
        f.step(1e6)
        row = f.row()
        self.assertEqual(
            [
                row[k]
                for k in (
                    "generation_time",
                    "transmission_start",
                    "transmission_end",
                    "computation_start",
                    "computation_end",
                    "delivery_time",
                )
            ],
            [0, 0, 1, 1, 5.05, 5.05],
        )

    def test_three_frames_out_of_order(self):
        f = Fixture()
        f.step(210e6, "BS", 1e8, 1.0)
        self.assertEqual(f.row()["remaining_workload"], 206e6)
        f.step(1e6)
        self.assertEqual(f.row()["remaining_workload"], 6e6)
        f.step(1e6)
        self.assertEqual(f.row()["delivery_time"], 10.15)
        self.assertEqual(f.row(1)["delivery_time"], 6.0)
        self.assertEqual(f.row()["generation_time"], 0.0)
        self.assertEqual(len(f.ledger.tasks), 3)

    def test_multiple_old_satellites_keep_identity(self):
        f = Fixture()
        cfg = f.cfg
        cap = (
            cfg.tau
            * min(cfg.f_max_Sat, (cfg.E_max_Sat / (cfg.kappa2 * cfg.tau)) ** (1 / 3))
            / cfg.phi
        )
        f.step(2.25 * cap, "sat")
        f.step(0.5 * cap, "sat")
        f.step(1e6)
        self.assertEqual(f.row(1)["delivery_time"], 15.0)
        f.step(1e6)
        self.assertEqual(f.row()["delivery_time"], 20.0)
        self.assertEqual(f.row()["execution_node"], "LEO-0")
        self.assertEqual(f.row(1)["execution_node"], "LEO-1")
        self.assertEqual(f.ledger.cohorts, [])

    def test_old_input_not_received_is_not_a_delivery(self):
        f = Fixture()
        f.step(12e6, "sat", upload=12 - f.cfg.H_sat / f.cfg.c)
        f.step(1e6)
        row = f.row()
        self.assertEqual(row["transmission_end"], 12.0)
        self.assertEqual(row["computation_end"], 10.0)
        self.assertEqual(row["issues"], ["service_before_input"])
        self.assertIsNone(row["delivery_time"])
        self.assertEqual(next(f.ledger.rows(10))["delivery_state"], "unidentified")

    def test_multiple_generations_share_old_service_without_assigned_order(self):
        f = Fixture()
        f.step(405e6, "BS")
        f.step(9e6, "BS")
        f.step(1e6)
        old, second = f.row(), f.row(1)
        self.assertEqual(f.env.Q_bs.item(), 14e6)
        self.assertIsNone(old["remaining_workload"])
        self.assertIsNone(second["remaining_workload"])
        self.assertAlmostEqual(f.ledger.unattributed[("BS-0", 0, 0)], 14e6)
        unresolved = [r for r in f.ledger.service if not r["task_id"]]
        self.assertEqual(len(unresolved), 1)
        self.assertEqual(set(unresolved[0]["possible_ids"]), {old["task_id"], second["task_id"]})
        f.step(1e6)
        self.assertEqual(old["cleared_by"], 20.0)
        self.assertIsNone(old["delivery_time"])
        self.assertIsNone(second["delivery_time"])
        self.assertEqual(len(f.ledger.tasks), 4)

    def test_per_id_balance_in_mixed_bs_frame(self):
        f = Fixture()
        f.step(7e6, "BS", 0.0)
        f.step(9e6, "BS", 1.25e8)
        self.assertAlmostEqual(f.env.Q_bs.item(), 4e6)
        self.assertEqual(f.row()["remaining_workload"], 0.0)
        self.assertEqual(f.row(1)["remaining_workload"], 4e6)
        for row in f.ledger.tasks.values():
            served = sum(x["bits"] for x in f.ledger.service if x["task_id"] == row["task_id"])
            self.assertEqual(row["initial_bits"] - served, row["remaining_workload"])

    def test_zero_slot_and_frame_boundary_preserve_both_generations(self):
        f = Fixture()
        # An offloaded 8 Mbit job completes exactly on the next sampling boundary.
        f.step(8e6, "BS", 2e8, 1.0)
        f.step(0.0)
        self.assertEqual(f.row()["delivery_time"], 5.0)
        self.assertEqual(f.row(1)["generation_time"], 5.0)
        self.assertIsNone(f.row(1)["delivery_time"])
        self.assertIn("zero_work_slot_unspecified", f.row(1)["issues"])

    def test_missing_and_duplicated_cohorts_and_swapped_ids(self):
        f = Fixture()
        f.step(140e6, "sat")
        before, work, links, a = f.step(20e6, "sat", observe=False)
        for invalid in [f.env.sat_ledger[1:], f.env.sat_ledger + [f.env.sat_ledger[-1]]]:
            alt = copy.deepcopy(f.env)
            alt.sat_ledger = invalid
            with self.assertRaisesRegex(ValueError, "cohort"):
                inspect_frame(before, alt, work, links, a)
        f.ledger.observe(before, f.env, work, links, a)
        # Swap two generations of the same user. Per-user aggregate bits do not change.
        one, two = ("LEO-0", 0, 0), ("LEO-1", 0, 0)
        f.ledger.pending[one], f.ledger.pending[two] = f.ledger.pending[two], f.ledger.pending[one]
        before, work, links, a = f.step(1e6, observe=False)
        with self.assertRaisesRegex(ValueError, "identity"):
            f.ledger.observe(before, f.env, work, links, a)


class EnergyAndDriftTests(unittest.TestCase):
    def test_real_bs_budget_bursts_and_projection(self):
        f = Fixture()
        hz = 2e9
        for joules, z in [
            (150, 0),
            (240, 60),
            (150, 30),
            (150, 0),
            (179.99, 0),
            (180, 0),
            (180.01, 0.01),
            (240, 60.01),
            (240, 120.01),
        ]:
            bits = joules / (f.cfg.kappa1 * f.cfg.phi * hz**2)
            f.step(bits, "BS", hz, 0.01)
            self.assertAlmostEqual(f.env.E_BS.item(), z, places=7)

    def test_each_satellite_has_its_own_cap(self):
        f = Fixture()
        cfg = f.cfg
        for e in [79.99, 80.0]:
            check_sat_limit(e, cfg.E_max_Sat)
            valid = Fixture()
            valid.step(e / (cfg.kappa2 * cfg.phi * (2e9) ** 2), "sat", 2e9, 0.01)
            self.assertAlmostEqual(valid.env.history["E_sat_node_max"][-1], e)
        with self.assertRaises(ValueError):
            check_sat_limit(80.01, cfg.E_max_Sat)
        w = (70 / (cfg.kappa2 * cfg.phi**3 / cfg.tau**2)) ** (1 / 3)
        f.env.sat_ledger = [np.array([[w]]), np.array([[w]])]
        pre, L, links, a = f.step(1e6, observe=False)
        aud = inspect_frame(pre, f.env, L, links, a)
        np.testing.assert_allclose([v[2] for v in aud["old_sats"]], [70, 70])
        self.assertAlmostEqual(a["details"]["e_sat"], 140.0, places=6)
        # Force a physically over-cap allocation at the commit boundary.
        with self.assertRaisesRegex(RuntimeError, "energy constraint"):
            Fixture().step(80.01 / (cfg.kappa2 * cfg.phi * (2e9) ** 2), "sat", 2e9, 0.01)

    def test_uav_meter_is_independent_of_g1_for_identical_rates(self):
        off, on = Fixture(users=2), Fixture(users=2, relay=True)
        a = off.step([8e6, 12e6], "sat", 0.0, [0.2, 0.3])[-1]
        b = on.step([8e6, 12e6], "sat", 0.0, [0.2, 0.3])[-1]
        self.assertEqual(off.env.current_uavr_energy, 0.0)
        self.assertAlmostEqual(on.env.current_uavr_energy, 1.0)
        self.assertEqual(a["G1"], b["G1"])

    def test_projection_slack_and_incorrect_upper_bound(self):
        out = drift((4, 2, 1), (3, 3, 0), (-1, 1, -3), (1, 1, 1))
        self.assertEqual((out["actual"], out["upper"]), (-1.5, 0.5))
        self.assertEqual(drift((4,), (5,), (1,), (1,))["excess"], 0.0)
        with self.assertRaises(ValueError):
            drift((4,), (5,), (-1,), (1,))
        # A zero linear term can coexist with a positive actual drift.
        self.assertEqual(drift((0,), (10,), (10,), (1,))["actual"], 50.0)
        self.assertNotEqual(drift((2, 2), (3, 1), (1, -1), (1, 1))["actual"], 0.0)
        self.assertEqual(drift((4,), (4,), (0,), (1,))["actual"], 0.0)

    def test_detect_omitted_old_service_and_large_balance(self):
        f = Fixture()
        f.step(100e6, "sat")
        pre, L, links, a = f.step(1e6, observe=False)
        f.env.current_q_sat_reduction_mat[:] = 0
        with self.assertRaisesRegex(ValueError, "aggregate satellite service"):
            inspect_frame(pre, f.env, L, links, a)
        out = drift((1e14,), (1e14 + 1,), (1,), (1,))
        self.assertEqual(out["excess"], 0.0)
