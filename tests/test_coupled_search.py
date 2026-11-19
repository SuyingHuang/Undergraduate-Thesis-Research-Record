"""Regression checks for bounded A/B search and physical branch boundaries."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize

from config import SystemConfig
from core.optimizers.bs_optimizer import LegacyBS_Optimizer
from core.optimizers.coupled import (
    mandatory_partial_mask, node_metrics, recover_primal,
)
from utils.objective import objective_coefficients


def physical_score(L, Q, t, f, cfg, *, capacity, kappa,
                   energy_weight=0.0, old_left=0.0,
                   future_frequency=None):
    left, age, energy = node_metrics(
        L, f, t, cfg, kappa,
        capacity if future_frequency is None else future_frequency, old_left)
    weights = objective_coefficients(cfg)
    return (weights['queue'] * np.dot(Q, left)
            + weights['paoi'] * age.sum()
            + energy_weight * energy.sum())


class CoupledSearchTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SystemConfig()
        self.weights = objective_coefficients(self.cfg)

    def solve(self, L, Q, t, *, satellite=False, seed=None, old_left=0.0,
              energy_limit=None):
        cfg = self.cfg
        cap, kappa = ((cfg.f_max_Sat, cfg.kappa2) if satellite
                      else (cfg.f_max_BS, cfg.kappa1))
        if seed is None:
            seed = np.zeros_like(L)
        future = (min(cap, (cfg.E_max_Sat / (cfg.kappa2 * cfg.tau)) ** (1 / 3))
                  if satellite else cap)
        return recover_primal(
            L, Q, t, seed, cfg, capacity=cap, kappa=kappa,
            queue_weight=self.weights['queue'],
            paoi_weight=self.weights['paoi'],
            energy_weight=0.0, energy_limit=energy_limit,
            future_frequency=future, old_left=old_left)

    def test_only_impossible_completion_is_pruned(self):
        cfg = self.cfg
        L = np.array([10e6, 21e6, 10e6, 20e6])
        t = np.array([0., 1., 1., 1.])
        np.testing.assert_array_equal(
            mandatory_partial_mask(
                L, t, cfg, capacity=cfg.f_max_Sat, kappa=cfg.kappa2),
            [True, True, False, False])
        self.assertTrue(mandatory_partial_mask(
            [10e6], [1.], cfg, capacity=cfg.f_max_Sat,
            kappa=cfg.kappa2, energy_limit=5.)[0])
        # A completion threshold at the frequency and energy caps is feasible.
        self.assertFalse(mandatory_partial_mask(
            [20e6], [1.], cfg, capacity=cfg.f_max_Sat,
            kappa=cfg.kappa2, energy_limit=80.)[0])
        tiny = np.array([1e3])
        near_cap_time = cfg.phi * tiny / (cfg.f_max_Sat * (1 + 1e-10))
        # f_th is nominally above the cap, but node_metrics rounds the tiny
        # residual to completion; this is not a provable B case.
        self.assertEqual(node_metrics(
            tiny, np.array([cfg.f_max_Sat]), near_cap_time,
            cfg, cfg.kappa2, cfg.f_max_Sat)[0][0], 0.)
        self.assertFalse(mandatory_partial_mask(
            tiny, near_cap_time, cfg, capacity=cfg.f_max_Sat,
            kappa=cfg.kappa2)[0])

    def test_forced_b_still_receives_positive_frequency_and_respects_energy(self):
        cfg = self.cfg
        L, Q, t = np.array([10e6]), np.array([1e8]), np.array([1.])
        f = self.solve(L, Q, t, satellite=True, energy_limit=5.)
        left, _, energy = node_metrics(
            L, f, t, cfg, cfg.kappa2, cfg.f_max_Sat)
        self.assertGreater(f[0], 0)
        self.assertGreater(left[0], 0)
        self.assertLess(f.sum(), cfg.f_max_Sat)
        self.assertLessEqual(energy.sum(), 5. * (1 + 1e-10))
        np.testing.assert_array_equal(
            self.solve(L, Q, t, satellite=True, energy_limit=0.), [0.])

    def test_completion_at_frequency_and_energy_caps_is_type_a(self):
        cfg = self.cfg
        L, Q, t = np.array([20e6]), np.array([1e9]), np.array([1.])
        threshold = cfg.phi * L[0] / t[0]
        self.assertEqual(threshold, cfg.f_max_Sat)
        f = self.solve(L, Q, t, satellite=True, energy_limit=80.)
        left, age, energy = node_metrics(
            L, f, t, cfg, cfg.kappa2, cfg.f_max_Sat)
        self.assertEqual(node_metrics(
            L, np.array([threshold]), t, cfg, cfg.kappa2,
            cfg.f_max_Sat)[0][0], 0.)
        self.assertAlmostEqual(f[0], threshold, delta=1e-3)
        self.assertEqual(left[0], 0.)
        self.assertAlmostEqual(age[0], cfg.tau)
        self.assertLessEqual(energy.sum(), 80. * (1 + 1e-10))

    def test_wrong_partial_seed_is_not_a_final_classification(self):
        cfg = self.cfg
        L, Q, t = np.array([12e6]), np.array([0.]), np.array([4.9])
        seed = np.zeros(1)
        f = self.solve(L, Q, t, seed=seed)
        self.assertEqual(node_metrics(
            L, f, t, cfg, cfg.kappa1, cfg.f_max_BS)[0][0], 0.)
        self.assertLess(physical_score(
            L, Q, t, f, cfg, capacity=cfg.f_max_BS, kappa=cfg.kappa1),
            physical_score(
                L, Q, t, seed, cfg, capacity=cfg.f_max_BS,
                kappa=cfg.kappa1))

    def test_corrected_legacy_classification_is_only_a_proposal(self):
        cfg = self.cfg
        cfg.J = 3
        L = np.array([11066622.51210755, 12413034.01679306,
                      18917337.56106565])
        Q = np.array([12024656.86387378, 75822118.81687652,
                      88376760.68489173])
        t = np.array([2.63809015, 2.46787117, 1.14401648])
        seed = LegacyBS_Optimizer(cfg).optimize_vectorized(
            L, Q, 500., cfg.tau - t, 0.)
        f = recover_primal(
            L, Q, t, seed, cfg, capacity=cfg.f_max_BS,
            kappa=cfg.kappa1, queue_weight=self.weights['queue'],
            paoi_weight=self.weights['paoi'],
            energy_weight=500. * self.weights['energy'])
        seed_left = node_metrics(
            L, seed, t, cfg, cfg.kappa1, cfg.f_max_BS)[0]
        final_left = node_metrics(
            L, f, t, cfg, cfg.kappa1, cfg.f_max_BS)[0]
        self.assertGreater(seed_left[0], 0.)
        self.assertEqual(final_left[0], 0.)
        self.assertLessEqual(f.sum(), cfg.f_max_BS * (1 + 1e-10))
        self.assertLess(physical_score(
            L, Q, t, f, cfg, capacity=cfg.f_max_BS,
            kappa=cfg.kappa1,
            energy_weight=500. * self.weights['energy']),
            physical_score(
                L, Q, t, seed, cfg, capacity=cfg.f_max_BS,
                kappa=cfg.kappa1,
                energy_weight=500. * self.weights['energy']))

    def test_infeasible_slsqp_endpoint_is_projected_under_energy_cap(self):
        from types import SimpleNamespace
        cfg = self.cfg
        L, Q, t = np.array([10e6]), np.array([1e8]), np.array([1.])
        with patch('core.optimizers.coupled.minimize',
                   return_value=SimpleNamespace(x=np.array([0.4]))):
            f = self.solve(L, Q, t, satellite=True, energy_limit=5.)
        energy = node_metrics(
            L, f, t, cfg, cfg.kappa2, cfg.f_max_Sat)[2].sum()
        self.assertGreater(f[0], 0.)
        self.assertLess(f[0], .4 * cfg.f_max_Sat)
        self.assertLessEqual(energy, 5. * (1 + 1e-10))

    def test_one_to_four_tasks_match_all_bs_and_leo_classifications(self):
        cfg = self.cfg
        loads = np.array([12., 18., 8., 25.]) * 1e6
        queues = np.array([10., 30., 5., 45.]) * 1e6
        times = np.array([4.9, 3., 2., 4.])
        for satellite, n in product((False, True), range(1, 5)):
            with self.subTest(satellite=satellite, n=n):
                L, Q, t = loads[:n], queues[:n], times[:n]
                old_left = 9e6 if n == 4 and not satellite else 0.0
                cap, kappa = ((cfg.f_max_Sat, cfg.kappa2) if satellite
                              else (cfg.f_max_BS, cfg.kappa1))
                energy_limit = 20. if satellite else None
                future = (min(cap, (cfg.E_max_Sat / (cfg.kappa2 * cfg.tau)) ** (1 / 3))
                          if satellite else cap)
                f = self.solve(L, Q, t, satellite=satellite,
                               old_left=old_left, energy_limit=energy_limit)
                score = physical_score(
                    L, Q, t, f, cfg, capacity=cap, kappa=kappa,
                    old_left=old_left, future_frequency=future)
                self.assertLessEqual(f.sum(), cap * (1 + 1e-10))
                if satellite:
                    self.assertLessEqual(node_metrics(
                        L, f, t, cfg, kappa, future)[2].sum(),
                        energy_limit * (1 + 1e-10))
                completion_lower = ((L - 1e-6 + 128 * np.spacing(L))
                                    * cfg.phi / (cap * t))
                all_mask_scores = []
                for mask_tuple in product((False, True), repeat=n):
                    mask = np.asarray(mask_tuple)
                    lo = np.where(mask, completion_lower, 0.)
                    # Keep B strictly on the incomplete side of node_metrics.
                    hi_b = (L - 1e-6 - 128 * np.spacing(L)) * cfg.phi / (cap * t)
                    hi = np.where(mask, 1., np.minimum(1., hi_b))
                    if np.any(lo > hi) or lo.sum() > 1:
                        continue
                    bounds = list(zip(lo, hi))
                    objective = lambda x: physical_score(
                        L, Q, t, x * cap, cfg,
                        capacity=cap, kappa=kappa,
                        old_left=old_left, future_frequency=future)
                    physical_energy = lambda x: node_metrics(
                        L, x * cap, t, cfg, kappa, future)[2].sum()
                    if energy_limit is not None and physical_energy(lo) > energy_limit:
                        continue
                    constraints = [{'type': 'ineq',
                                    'fun': lambda x: 1 - x.sum()}]
                    if energy_limit is not None:
                        constraints.append({
                            'type': 'ineq',
                            'fun': lambda x: 1 - physical_energy(x) / energy_limit})
                    for start in (lo, (lo + hi) / 2):
                        result = minimize(
                            objective, start, bounds=bounds,
                            constraints=constraints,
                            method='SLSQP', options={'ftol': 1e-11})
                        for x in (lo, result.x):
                            if (np.isfinite(x).all() and x.sum() <= 1 + 1e-10
                                    and (energy_limit is None or
                                         physical_energy(x) <= energy_limit * (1 + 1e-10))):
                                all_mask_scores.append(objective(x))
                self.assertTrue(all_mask_scores)
                self.assertLessEqual(score, min(all_mask_scores) + 1e-5)

    def test_high_load_neighbor_budget_is_bounded_and_preserves_incumbent(self):
        cfg = self.cfg
        L = np.array([9, 12, 15, 20, 24, 8, 18, 10, 22, 16.]) * 1e6
        Q = np.linspace(8e6, 40e6, len(L))
        t = np.linspace(2.5, 4.9, len(L))
        import core.optimizers.coupled as coupled
        cfg.completion_neighbor_budget = 0
        with patch.object(coupled, 'minimize', wraps=coupled.minimize) as base_call:
            f_base = self.solve(L, Q, t)
        cfg.completion_neighbor_budget = 1
        with patch.object(coupled, 'minimize', wraps=coupled.minimize) as extra_call:
            f_extra = self.solve(L, Q, t)
        self.assertLessEqual(extra_call.call_count, base_call.call_count + 1)
        self.assertLessEqual(physical_score(
            L, Q, t, f_extra, cfg, capacity=cfg.f_max_BS,
            kappa=cfg.kappa1), physical_score(
                L, Q, t, f_base, cfg, capacity=cfg.f_max_BS,
                kappa=cfg.kappa1) + 1e-10)
        self.assertLessEqual(f_extra.sum(), cfg.f_max_BS * (1 + 1e-10))

    def test_one_legacy_neighbor_repairs_high_load_bs_classification(self):
        cfg = self.cfg
        L = np.array([18184176.8696961, 27687338.98797533,
                      23063823.2103923, 9443298.73464581,
                      14187999.66847892, 18290739.35487135,
                      23391980.37200779, 15909860.64380568,
                      8122110.3342517, 19107232.67828563])
        Q = np.array([41873542.91713516, 88426214.1079618,
                      5690931.21723094, 38877173.45674779,
                      5909071.00552218, 82366203.68814714,
                      57074941.83564993, 99360710.42707358,
                      55346775.09839532, 29605263.44616365])
        t = np.array([1.19385617, 2.10330807, 4.22306862,
                      1.59547681, 3.21463764, 4.74983707,
                      0.69362689, 3.44606407, 3.47101821,
                      1.55479238])
        weight = 400. * self.weights['energy']
        seed = LegacyBS_Optimizer(cfg).optimize_vectorized(
            L, Q, 400., cfg.tau - t, 0.)
        def solve_with_budget(budget):
            cfg.completion_neighbor_budget = budget
            return recover_primal(
                L, Q, t, seed, cfg, capacity=cfg.f_max_BS,
                kappa=cfg.kappa1, queue_weight=self.weights['queue'],
                paoi_weight=self.weights['paoi'], energy_weight=weight)
        without = solve_with_budget(0)
        with_neighbor = solve_with_budget(1)
        old_score = physical_score(
            L, Q, t, without, cfg, capacity=cfg.f_max_BS,
            kappa=cfg.kappa1, energy_weight=weight)
        new_score = physical_score(
            L, Q, t, with_neighbor, cfg, capacity=cfg.f_max_BS,
            kappa=cfg.kappa1, energy_weight=weight)
        self.assertLess(new_score, old_score - 0.01)
        self.assertLessEqual(with_neighbor.sum(), cfg.f_max_BS * (1 + 1e-10))


if __name__ == '__main__':
    unittest.main()
