"""High-backlog regression for the Lyapunov drift audit."""
import unittest

import numpy as np

from config import SystemConfig
from utils.lyapunov import (
    drift_decomposition, lyapunov_drift_from_states, lyapunov_value,
)
from utils.objective import objective_coefficients


class LyapunovNumericsTests(unittest.TestCase):
    def test_energy_update_order_at_large_backlog_needs_roundoff_allowance(self):
        cfg = SystemConfig()
        weights = objective_coefficients(cfg)
        q = np.zeros((1, 1))
        e_before = np.array([850000.])
        e_total = np.array([cfg.E_max_BS + 1e-9])
        intended_delta = e_total - cfg.E_max_BS
        # The environment evaluates (E + e_total) - E_max_BS, while the
        # decomposition is built with E + (e_total - E_max_BS).
        e_after = np.maximum(0., e_before + e_total - cfg.E_max_BS)
        upper = drift_decomposition(
            q, q, e_before, q, q, intended_delta,
            queue_weight=weights['queue'],
            energy_weight=weights['energy'])['upper_bound']
        stable = lyapunov_drift_from_states(
            q, q, e_before, q, q, e_after,
            queue_weight=weights['queue'],
            energy_weight=weights['energy'])
        before = lyapunov_value(q, q, e_before, weights['queue'], weights['energy'])
        after = lyapunov_value(q, q, e_after, weights['queue'], weights['energy'])
        original_tolerance = 1e-9 * max(1., abs(stable), abs(upper))
        roundoff_floor = 16 * np.finfo(float).eps * (abs(before) + abs(after))
        self.assertGreater(stable, upper + original_tolerance)
        self.assertLessEqual(stable, upper + max(original_tolerance, roundoff_floor))

    def test_large_energy_queue_does_not_create_a_false_drift_violation(self):
        cfg = SystemConfig()
        weights = objective_coefficients(cfg)
        q_before = np.zeros((1, 1))
        q_after = q_before.copy()
        delta_q = np.array([[-300.]])  # Clipped service gives bound slack.
        e_before = np.array([850000.])
        delta_e = np.array([1e-6])
        e_after = np.maximum(0., e_before + delta_e)
        upper = drift_decomposition(
            q_before, q_before, e_before,
            delta_q, np.zeros_like(delta_q), delta_e,
            queue_weight=weights['queue'],
            energy_weight=weights['energy'])['upper_bound']
        before = lyapunov_value(
            q_before, q_before, e_before,
            queue_weight=weights['queue'],
            energy_weight=weights['energy'])
        after = lyapunov_value(
            q_after, q_after, e_after,
            queue_weight=weights['queue'],
            energy_weight=weights['energy'])
        old_drift = after - before
        old_tolerance = 1e-9 * max(1., abs(old_drift), abs(upper))
        self.assertGreater(old_drift, upper + old_tolerance)

        stable = lyapunov_drift_from_states(
            q_before, q_before, e_before,
            q_after, q_after, e_after,
            queue_weight=weights['queue'],
            energy_weight=weights['energy'])
        roundoff_floor = (16 * np.finfo(float).eps
                          * (abs(before) + abs(after)))
        self.assertLessEqual(stable, upper + max(old_tolerance, roundoff_floor))
        # A material discrepancy remains well beyond this numerical floor.
        erroneous = lyapunov_drift_from_states(
            q_before, q_before, e_before,
            q_after, q_after, e_after + 1e-3,
            queue_weight=weights['queue'],
            energy_weight=weights['energy'])
        self.assertGreater(erroneous, upper + max(old_tolerance, roundoff_floor))


if __name__ == '__main__':
    unittest.main()
