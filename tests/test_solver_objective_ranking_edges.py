"""Regression checks for tolerance and invalid scores in the objective audit."""
import unittest

from analysis.solver_objective_audit import rank_summary


class ObjectiveRankingEdgesTests(unittest.TestCase):
    def test_top1_can_flip_even_when_tolerance_sets_overlap(self):
        result = rank_summary([
            {"G1": 1.0, "true_dpp": 2.0},
            {"G1": 1.0 + 0.5e-9, "true_dpp": 1.0},
            {"G1": 2.0, "true_dpp": 1.0 + 0.5e-9},
        ])
        self.assertEqual(result["g1_best_indices"], [0, 1])
        self.assertEqual(result["true_best_indices"], [1, 2])
        self.assertTrue(result["top1_flip"])
        self.assertEqual(result["true_loss"], 1.0)

    def test_nonfinite_objective_fields_are_rejected(self):
        for field in ("G1", "true_dpp"):
            for value in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(field=field, value=value):
                    rows = [{"G1": 1.0, "true_dpp": 1.0}, {"G1": 2.0, "true_dpp": 2.0}]
                    rows[1][field] = value
                    with self.assertRaisesRegex(ValueError, "nonfinite objective"):
                        rank_summary(rows)
