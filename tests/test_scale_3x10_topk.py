"""Unit tests for legal deterministic Top-k candidate generation."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from analysis.scale_3x10_topk_decoder import TopKDecoder


class TopKDecoderTests(unittest.TestCase):
    def test_rf_masks_fix_sole_available_routes_across_both_batches(self):
        scores = np.arange(30, dtype=float).reshape(3, 10)
        local = np.ones((3, 10), dtype=int)
        workload = np.full((3, 10), 12e6)
        local[0, :4] = 0
        local[1, 3] = 0
        local[2, :2] = 0
        workload[2, 1] = 0
        bs_ok = np.ones((3, 10), dtype=bool)
        sat_ok = bs_ok.copy()
        sat_ok[0, 0] = False
        bs_ok[0, 1] = False
        sat_ok[2, 1] = bs_ok[2, 1] = False

        decoder = TopKDecoder(scores, local, workload, sat_ok=sat_ok, bs_ok=bs_ok)
        self.assertEqual(decoder.ranking, (20, 13, 3, 2))
        self.assertEqual(int(decoder.forced_leo.sum()), 1)
        self.assertEqual(int(decoder.eligible.sum()), 5)
        direct = decoder.first_batch(1, k_fixed=2)
        self.assertEqual(len(direct), 1)
        self.assertEqual(decoder.optional_count(direct[0]), 2)
        first = decoder.first_batch(16)
        self.assertEqual(len(first), 5)
        second = decoder.second_batch(first, first[2])
        self.assertLessEqual(len(first) + len(second), 16)
        self.assertEqual(len({mask.tobytes() for mask in first + second}),
                         len(first) + len(second))
        for mask in direct + first + second:
            self.assertTrue(decoder.is_legal(mask))
            self.assertEqual(mask[0, 0], 1)
            self.assertEqual(mask[0, 1], 0)
            self.assertEqual(mask[2, 1], 1)
            self.assertTrue(np.all(mask[local == 1] == 0))
            active = (local == 0) & (workload > 0)
            self.assertFalse(np.any(active & (mask == 0) & ~sat_ok))
            self.assertFalse(np.any(active & (mask == 1) & ~bs_ok))

        invalid = direct[0].copy()
        invalid[0, 1] = 1
        self.assertFalse(decoder.is_legal(invalid))
        with self.assertRaisesRegex(ValueError, "physically legal"):
            decoder.optional_count(invalid)

    def test_tied_scores_use_row_major_order_and_b8_is_exact_prefix_scan(self):
        shape = (3, 10)
        decoder = TopKDecoder(np.zeros(shape), np.zeros(shape), np.ones(shape))
        self.assertEqual(decoder.ranking, tuple(range(30)))
        first = decoder.first_batch(8)
        self.assertEqual(len(first), 8)
        self.assertEqual(len({mask.tobytes() for mask in first}), 8)
        for k, mask in enumerate(first):
            np.testing.assert_array_equal(np.flatnonzero(mask.ravel() == 0), np.arange(k))
        for b8, b16 in zip(first, decoder.first_batch(16), strict=True):
            np.testing.assert_array_equal(b8, b16)

    def test_limited_rf_eligibility_deduplicates_truncated_prefixes_and_swaps(self):
        shape = (3, 10)
        sat_ok = np.zeros(shape, dtype=bool)
        sat_ok[0, 6] = sat_ok[1, 4] = True
        decoder = TopKDecoder(np.zeros(shape), np.zeros(shape), np.ones(shape), sat_ok=sat_ok)
        first = decoder.first_batch(16)
        self.assertEqual([decoder.optional_count(mask) for mask in first], [0, 1, 2])
        second = decoder.second_batch(first, first[1])
        self.assertEqual(len(second), 1)
        np.testing.assert_array_equal(np.flatnonzero(second[0].ravel() == 0), [14])
        self.assertEqual(len({mask.tobytes() for mask in first + second}), 4)
        self.assertEqual(len(decoder.first_batch(1, k_fixed=7)), 1)
        self.assertEqual(decoder.optional_count(decoder.first_batch(1, k_fixed=7)[0]), 2)

    def test_all_local_and_all_bs_only_each_offer_exactly_one_candidate(self):
        shape = (3, 10)
        workload = np.ones(shape)
        for local in (np.zeros(shape, dtype=int), np.ones(shape, dtype=int)):
            decoder = TopKDecoder(np.zeros(shape), local, workload,
                                  sat_ok=np.zeros(shape, dtype=bool))
            for budget in (1, 8, 16):
                first = decoder.first_batch(budget)
                self.assertEqual(len(first), 1)
                np.testing.assert_array_equal(first[0], 1 - local)
            self.assertEqual(decoder.second_batch(first, first[0]), [])

    def test_b16_prioritizes_cross_station_boundary_swaps_then_longer_prefixes(self):
        shape = (3, 10)
        scores = np.arange(30, dtype=float).reshape(10, 3).T[::-1, ::-1]
        decoder = TopKDecoder(scores, np.zeros(shape), np.ones(shape))
        first = decoder.first_batch(16)
        winner = first[4]
        second = decoder.second_batch(first, winner)
        self.assertEqual(len(first) + len(second), 16)
        self.assertEqual(len({mask.tobytes() for mask in first + second}), 16)
        rank = decoder.ranking
        exchanges = [(inside, outside) for inside in (rank[3], rank[2])
                     for outside in rank[4:8] if inside // 10 != outside // 10]
        self.assertEqual(len(exchanges), 6)
        for (inside, outside), mask in zip(exchanges, second[:6], strict=True):
            self.assertEqual(decoder.optional_count(mask), 4)
            np.testing.assert_array_equal(np.flatnonzero((winner == 0) & (mask == 1)), [inside])
            np.testing.assert_array_equal(np.flatnonzero((winner == 1) & (mask == 0)), [outside])
        np.testing.assert_array_equal(second[6], decoder.prefix(8))
        np.testing.assert_array_equal(second[7], decoder.prefix(9))
        for before, after in zip(second, decoder.second_batch(first, winner), strict=True):
            np.testing.assert_array_equal(before, after)

    def test_same_station_boundary_users_fall_through_to_single_bit_flips(self):
        shape = (3, 10)
        scores = -np.arange(30, dtype=float).reshape(shape)
        decoder = TopKDecoder(scores, np.zeros(shape), np.ones(shape))
        first = decoder.first_batch(16)
        winner = first[3]
        second = decoder.second_batch(first, winner)
        np.testing.assert_array_equal(second[0], decoder.prefix(8))
        np.testing.assert_array_equal(second[1], decoder.prefix(9))
        for mask in second[2:]:
            self.assertEqual(np.count_nonzero(mask != winner), 1)
        self.assertLessEqual(len(first) + len(second), 16)
        self.assertEqual(len({mask.tobytes() for mask in first + second}),
                         len(first) + len(second))

    def test_infeasible_positive_nonlocal_task_is_rejected(self):
        score = np.ones((3, 10))
        unavailable = np.zeros(score.shape, dtype=bool)
        with self.assertRaisesRegex(ValueError, "no available offload link"):
            TopKDecoder(score, np.zeros(score.shape), score,
                        sat_ok=unavailable, bs_ok=unavailable)


class TopKSelectorTests(unittest.TestCase):
    def test_actual_selector_scores_only_unique_legal_ranked_actions_and_never_calls_fallback(self):
        from analysis.scale_3x10_topk_trajectory import (
            BUDGETS, DNN_METHODS, HEURISTIC_B8, TOPK_B1, TOPK_B16, TopKAgent,
        )

        shape = (3, 10)
        work = np.full(shape, 12e6)
        local = np.zeros(shape, dtype=int)
        local[0, 5] = 1
        bs_ok = np.ones(shape, dtype=bool)
        sat_ok = bs_ok.copy()
        sat_ok[0, 0] = False
        bs_ok[0, 1] = False
        env = SimpleNamespace(prepare_frame=lambda: None,
                              platform_route_feasibility=lambda *_: (bs_ok, sat_ok))
        sat_rate = (np.arange(30, dtype=float).reshape(shape) + 1) * 1e7
        sat_rate[0, 0] = 0
        rates = (np.full(shape, 1e8), sat_rate, np.zeros(shape))
        probabilities = np.arange(30, dtype=float).reshape(shape) / 30

        for method, budget in BUDGETS.items():
            with self.subTest(method=method):
                agent = object.__new__(TopKAgent)
                agent.cfg = SimpleNamespace(eval_budget=budget, include_baseline_candidates=False,
                                            channel_backend="spaceagent")
                agent.uses_dnn = method in DNN_METHODS
                agent.k_fixed = 5
                agent.scoring_seconds = 0.0
                agent._dnn_probabilities = Mock(return_value=(None, probabilities))
                agent._resolve_platform_rates = lambda _env, _work, *channels: channels
                agent._apply_fallback = Mock(side_effect=AssertionError("fallback cannot be called"))

                scores = -work / (sat_rate + 1e-9) if method == HEURISTIC_B8 else 1 - probabilities
                decoder = TopKDecoder(scores, local, work, sat_ok=sat_ok, bs_ok=bs_ok)
                observed = []

                def score(_env, _work, _bs, _sat, _prop, current_local, proposals,
                          *, solution_cache, phase):
                    observed.append((phase, proposals))
                    for mask in proposals:
                        self.assertTrue(decoder.is_legal(mask))
                        key = agent._candidate_key(mask, current_local)
                        self.assertNotIn(key, solution_cache)
                        k = decoder.optional_count(mask) + 1
                        solution_cache[key] = {"b": mask.copy(), "G1": float((k - 5)**2)}
                    agent.used += len(proposals)
                    agent.phase_used[phase] = agent.phase_used.get(phase, 0) + len(proposals)

                agent._evaluate_joint_candidates = score
                with patch("analysis.scale_3x10_topk_trajectory.local_decisions", return_value=local):
                    action = agent.select_action(env, work, *rates)
                record = action["search_record"]
                expected_first = decoder.first_batch(budget, k_fixed=4)
                expected_batch_sizes = [len(expected_first)]
                expected_phases = ["direct" if method == TOPK_B1 else "search"]
                for expected, actual in zip(expected_first, observed[0][1], strict=True):
                    np.testing.assert_array_equal(actual, expected)
                if method == TOPK_B16:
                    expansion = decoder.second_batch(expected_first, expected_first[4])
                    expected_batch_sizes.append(len(expansion))
                    expected_phases.append("search")
                    for expected, actual in zip(expansion, observed[1][1], strict=True):
                        np.testing.assert_array_equal(actual, expected)
                self.assertEqual([phase for phase, _ in observed], expected_phases)
                self.assertEqual(record["evaluated_batches"], expected_batch_sizes)
                self.assertEqual(record["used"], sum(expected_batch_sizes))
                self.assertLessEqual(record["used"], budget)
                self.assertEqual(record["fallback_used"], 0)
                self.assertEqual(record["reserved_fallback"], 0)
                self.assertEqual(action["candidate_audit"]["evaluated"], [])
                self.assertEqual(action["topk_diagnostics"]["forced_sat_users_count"], 1)
                self.assertEqual(action["topk_diagnostics"]["selected_k"], 5)
                agent._apply_fallback.assert_not_called()
                self.assertEqual(agent._dnn_probabilities.call_count, int(agent.uses_dnn))


if __name__ == "__main__":
    unittest.main()
