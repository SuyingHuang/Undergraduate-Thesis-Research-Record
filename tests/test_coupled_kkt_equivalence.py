"""Independent convex reference cases for the resource KKT solver."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize

from config import SystemConfig
from core.optimizers import coupled


def separable_cost(frequency, complete, delay, benefit, quadratic, cubic):
    a, b = frequency[complete], frequency[~complete]
    return float(np.sum(delay[complete] / a + quadratic[complete] * a * a)
                 + np.sum(-benefit[~complete] * b + cubic[~complete] * b ** 3))


def reference_box(lo, hi, complete, delay, benefit, quadratic, cubic):
    """Reference SciPy optimization directly in normalized frequency."""
    def objective(x):
        return separable_cost(x, complete, delay, benefit, quadratic, cubic)

    def gradient(x):
        g = np.zeros_like(x)
        a, b = x[complete], x[~complete]
        g[complete] = -delay[complete] / a ** 2 + 2 * quadratic[complete] * a
        g[~complete] = -benefit[~complete] + 3 * cubic[~complete] * b ** 2
        return g

    direction = hi - lo
    start = lo + direction * min(0.5, 0.5 * (1 - lo.sum()) / max(direction.sum(), 1e-30))
    return minimize(objective, start, jac=gradient, bounds=list(zip(lo, hi, strict=True)),
                    constraints=[{'type': 'ineq', 'fun': lambda x: 1 - x.sum(),
                                  'jac': lambda x: -np.ones_like(x)}],
                    method='SLSQP', options={'ftol': 1e-13, 'maxiter': 1000})


class CoupledKKTEquivalenceTests(unittest.TestCase):
    def check_box(self, lo, hi, complete, delay, benefit, quadratic, cubic):
        lo, hi = np.asarray(lo), np.asarray(hi)
        complete = np.asarray(complete, dtype=bool)
        terms = tuple(np.asarray(value, dtype=float) for value in (delay, benefit, quadratic, cubic))
        with patch.object(coupled, 'minimize', side_effect=AssertionError('capacity-only called SLSQP')):
            actual = coupled._solve_capacity_kkt(lo, hi, complete, *terms)
        reference = reference_box(lo, hi, complete, *terms)
        self.assertIsNotNone(actual)
        self.assertTrue(np.isfinite(actual).all())
        self.assertTrue(np.all(actual >= lo))
        self.assertTrue(np.all(actual <= hi))
        self.assertLessEqual(float(np.sum(actual)), 1.0)
        self.assertTrue(reference.success, reference.message)
        actual_cost = separable_cost(actual, complete, *terms)
        self.assertLessEqual(actual_cost - reference.fun, 1e-9)
        self.assertLessEqual(abs(actual_cost - reference.fun), 1e-8)
        return actual

    def test_reciprocal_unweighted_energy_has_exact_square_root_shares(self):
        delay = np.array([0.03, 0.07, 0.11])
        actual = self.check_box([0.01] * 3, [0.8] * 3, [True] * 3, delay, [0.] * 3, [0.] * 3, [0.] * 3)
        np.testing.assert_allclose(actual, np.sqrt(delay) / np.sqrt(delay).sum(), rtol=0, atol=3e-15)

    def test_positive_energy_supports_mixed_complete_and_partial(self):
        self.check_box([0.07, 0.09, 0., 0.], [0.51, .62, .72, .91],
                       [True, True, False, False], [.03, .08, 0., 0.], [0., 0., .30, .57],
                       [.17, .41, 0., 0.], [0., 0., .20, .39])

    def test_no_paoi_convex_partial_optimum_and_zero_dual(self):
        benefit, cubic = np.array([0.12, 0.06, 0.036]), np.array([1., 1., 1.2])
        actual = self.check_box([0.] * 3, [.83] * 3, [False] * 3, [0.] * 3, benefit, [0.] * 3, cubic)
        np.testing.assert_allclose(actual, np.sqrt(benefit / (3 * cubic)), rtol=0, atol=3e-15)
        self.assertLess(float(np.sum(actual)), 1.)

    def test_equal_slope_linear_partial_tasks_use_stable_tie_order(self):
        actual = self.check_box([0.] * 4, [.3, .6, .6, .2], [False] * 4,
                                [0.] * 4, [4., 3., 3., 2.], [0.] * 4, [0.] * 4)
        np.testing.assert_allclose(actual, [.3, .6, .1, 0.], rtol=0, atol=2e-15)

    def test_capacity_bounds_approach_feasibility_edge(self):
        actual = self.check_box([.2, .3, .4999999999997], [.4, .7, .61], [False] * 3,
                                [0.] * 3, [.9, .6, .2], [0.] * 3, [.03] * 3)
        self.assertGreaterEqual(float(np.sum(actual)), 1 - 4e-15)
        lo = np.array([.4, .61])
        self.assertIsNone(coupled._solve_capacity_kkt(
            lo, np.ones(2), np.zeros(2, dtype=bool), np.zeros(2), np.ones(2), np.zeros(2), np.zeros(2)))

    def compare_satellite_energy_branch(self, available, binding):
        cfg = SystemConfig()
        L = np.array([60e6])
        Q = np.array([20e6])
        times = np.array([available])
        cap, limit, penalty, queue_weight = cfg.f_max_Sat, cfg.E_max_Sat, cfg.kappa2, 1e-15
        normalized_energy = penalty * cap ** 3 * available / limit
        value = queue_weight * Q[0] * cap * available / cfg.phi
        reference = minimize(
            lambda x: -value * x[0], [.3], jac=lambda x: np.array([-value]),
            bounds=[(0, 1)], constraints=[{'type': 'ineq', 'fun': lambda x: 1 - normalized_energy * x[0] ** 3,
                                           'jac': lambda x: -3 * normalized_energy * x ** 2}],
            method='SLSQP', options={'ftol': 1e-13})
        self.assertTrue(reference.success, reference.message)
        with patch.object(coupled, 'minimize', wraps=minimize) as calls:
            output = coupled.recover_primal(
                L, Q, times, np.zeros(1), cfg, capacity=cap, kappa=penalty,
                queue_weight=queue_weight, paoi_weight=0., energy_limit=limit)
        self.assertEqual(bool(calls.call_count), binding)
        self.assertLessEqual(float(output.sum()), cap)
        _, _, energy = coupled.node_metrics(L, output, times, cfg, penalty, cap)
        self.assertLessEqual(float(energy.sum()), limit)
        self.assertAlmostEqual(float(output[0]) / cap, reference.x[0], places=11)
        if binding:
            self.assertAlmostEqual(float(energy.sum()), 80.0, places=8)
        else:
            self.assertLess(float(energy.sum()), 80.0)

    def test_nonbinding_energy_constraint_skips_slsqp(self):
        self.compare_satellite_energy_branch(0.35, binding=False)

    def test_binding_eighty_joule_constraint_retains_slsqp(self):
        self.compare_satellite_energy_branch(2.0, binding=True)

    def test_promoted_completion_boundary_uses_realized_incomplete_count(self):
        # Frozen RF / seed 42 / frame 123 / BS2. The archived recovery
        # scores an adjacent completion boundary after its B-branch solve.
        # Its realized future-delay multiplier changes from five to four.
        cfg = SystemConfig()
        cfg.Q_ref, cfg.PAoI_ref, cfg.E_ref = 753822.7996027403, 14.261291125341119, 70223.63028913195
        L = np.array([7692271.428394417, 8052552.550717479, 12843027.75084542,
                      5602213.121535491, 15037912.228932215, 11525538.46688304,
                      21729278.9087842, 18923748.751848333, 11455652.79225745,
                      11680988.992406055])
        Q = np.array([0.0, 0.0, 7.450580596923828e-09, 4006621.0565964393,
                      0.0, 3.725290298461914e-09, 7774713.331804749,
                      7.450580596923828e-09, 4145200.124030728, 0.0])
        warm = np.array([268970925.94356817, 268970925.94410616, 80537358.18299997,
                         268970925.9390817, 80537358.18299882, 80537358.18299939,
                         444179248.8507078, 80537358.18299997, 268970925.9475187,
                         80537358.18299882])
        available = np.full_like(L, 4.601836637189202)
        queue_weight = 1 / (1e9 * cfg.Q_ref)
        paoi_weight = cfg.K_p / cfg.PAoI_ref
        energy_weight = 0.009008762733825228
        with patch.object(coupled, 'minimize', side_effect=AssertionError('BS called SLSQP')):
            actual = coupled.recover_primal(
                L, Q, available, warm, cfg, capacity=cfg.f_max_BS, kappa=cfg.kappa1,
                queue_weight=queue_weight, paoi_weight=paoi_weight, energy_weight=energy_weight)
        left, age, energy = coupled.node_metrics(L, actual, available, cfg, cfg.kappa1, cfg.f_max_BS)
        score = queue_weight * np.dot(Q, left) + paoi_weight * age.sum() + energy_weight * energy.sum()
        frozen_slsqp_score = 0.5047954079633591
        self.assertLessEqual(score - frozen_slsqp_score, 1e-9)

    def test_empty_or_unavailable_tasks_return_zero(self):
        cfg = SystemConfig()
        with patch.object(coupled, 'minimize', side_effect=AssertionError('empty solve')):
            actual = coupled.recover_primal(
                np.array([0.0, 10e6, 20e6]), np.ones(3), np.array([3., 0., -1.]),
                np.full(3, 1e6), cfg, capacity=cfg.f_max_BS, kappa=cfg.kappa1,
                queue_weight=1e-15, paoi_weight=0.02)
        np.testing.assert_array_equal(actual, np.zeros(3))
