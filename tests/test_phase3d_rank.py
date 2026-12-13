"""Check ranking helpers and True DPP parity on a short historical CPU replay."""

from itertools import product
import random
from struct import pack
import unittest
from unittest.mock import patch

import numpy as np

from analysis import phase3d_rank as rank


class MaskEnumerationTest(unittest.TestCase):
    def test_sparse_swaps_and_combination_order(self):
        mask = np.array([[0, 0, 1, 1, 0], [0, 0, 0, 1, 1], [1, 0, 1, 0, 1]])
        # (0, 0) is local, (0, 2) is BS-only and (2, 1) is LEO-only.
        optional = np.array([[0, 1, 0, 1, 1], [0, 0, 0, 0, 0], [1, 0, 1, 1, 0]], dtype=bool)
        original = mask.copy()
        a, b, c = (0, 1), (0, 3), (0, 4)
        d, e, f = (2, 0), (2, 2), (2, 3)
        for swaps, pairs in (
            (rank.within, [(a, b), (c, b), (f, d), (f, e)]),
            (rank.cross, [(a, d), (a, e), (c, d), (c, e), (f, b)]),
        ):
            with self.subTest(swaps=swaps.__name__):
                moves = list(swaps(mask, optional))
                self.assertCountEqual([(source, target) for source, target, _ in moves], pairs)
                for source, target, candidate in moves:
                    expected = original.copy()
                    expected[source], expected[target] = 1, 0
                    np.testing.assert_array_equal(candidate, expected)

        candidates = list(rank.combinations_for(mask, optional))
        self.assertEqual(rank.size(mask, optional), 9)
        self.assertEqual(len(candidates), 9)
        order = [((1, 3), 0), ((1, 3), 2), ((1, 3), 3),
                 ((1, 4), 0), ((1, 4), 2), ((1, 4), 3),
                 ((3, 4), 0), ((3, 4), 2), ((3, 4), 3)]
        for candidate, (first_users, last_user) in zip(candidates, order, strict=True):
            expected = original.copy()
            expected[optional] = 1
            expected[0, first_users] = expected[2, last_user] = 0
            np.testing.assert_array_equal(candidate, expected)
        np.testing.assert_array_equal(mask, original)

    def test_empty_and_saturated_station_quotas(self):
        for shape in ((0, 3), (3, 0), (3, 3)):
            with self.subTest(shape=shape):
                mask = np.zeros(shape, dtype=np.uint8)
                optional = np.zeros(shape, dtype=bool)
                self.assertEqual(list(rank.within(mask, optional)), [])
                self.assertEqual(list(rank.cross(mask, optional)), [])
                self.assertEqual(rank.size(mask, optional), 1)
                only, = rank.combinations_for(mask, optional)
                np.testing.assert_array_equal(only, mask)

        # The optional stations have quotas zero, all, and one out of one.
        mask = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 0]])
        optional = np.array([[1, 0, 1], [1, 0, 1], [0, 1, 0]], dtype=bool)
        self.assertEqual(list(rank.within(mask, optional)), [])
        self.assertEqual(len(list(rank.cross(mask, optional))), 6)
        self.assertEqual(rank.size(mask, optional), 1)
        only, = rank.combinations_for(mask, optional)
        np.testing.assert_array_equal(only, mask)

    def test_small_masks_match_independent_exhaustive_search(self):
        all_masks = [np.array(bits).reshape(2, 3) for bits in product((0, 1), repeat=6)]
        for optional in (np.ones((2, 3), dtype=bool),
                         np.array([[False, True, True], [True, False, True]])):
            for mask in all_masks:
                with self.subTest(mask=mask.tolist(), optional=optional.tolist()):
                    combinations, within, cross = set(), set(), set()
                    bs_counts = (mask * optional).sum(axis=1)
                    for trial in all_masks:
                        if not np.array_equal(trial[~optional], mask[~optional]):
                            continue
                        trial_counts = (trial * optional).sum(axis=1)
                        key = tuple(trial.flat)
                        if np.array_equal(trial_counts, bs_counts):
                            combinations.add(key)
                        changed = np.argwhere(trial != mask)
                        if len(changed) == 2 and trial_counts.sum() == bs_counts.sum():
                            expected = within if changed[0, 0] == changed[1, 0] else cross
                            expected.add(key)
                    self.assertEqual(rank.size(mask, optional), len(combinations))
                    actual = [tuple(trial.flat) for trial in rank.combinations_for(mask, optional)]
                    self.assertCountEqual(actual, combinations)
                    for swaps, expected in ((rank.within, within), (rank.cross, cross)):
                        actual = [tuple(trial.flat) for _, _, trial in swaps(mask, optional)]
                        self.assertCountEqual(actual, expected)

    def test_4500_distinct_combinations(self):
        mask = np.ones((3, 10), dtype=np.uint8)
        optional = np.arange(10) < np.array([[10], [5], [5]])
        mask[0, :2] = mask[1, :2] = mask[2, :3] = 0
        # C(10, 2) * C(5, 2) * C(5, 3)
        self.assertEqual(rank.size(mask, optional), 4500)
        keys = set()
        for candidate in rank.combinations_for(mask, optional):
            key = candidate.tobytes()
            self.assertNotIn(key, keys)
            keys.add(key)
        self.assertEqual(len(keys), 4500)

    def test_rejects_malformed_mask_inputs(self):
        for mask, optional in (([[0, 2]], [[1, 1]]), ([[np.nan]], [[1]]),
                               ([0, 1], [1, 1]), ([[0, 1]], [[1], [1]])):
            for helper in (rank.within, rank.cross, rank.combinations_for, rank.size):
                with self.subTest(mask=mask, optional=optional, helper=helper.__name__):
                    with self.assertRaises(ValueError):
                        result = helper(mask, optional)
                        if helper is not rank.size:
                            list(result)


class EqualBudgetTest(unittest.TestCase):
    def test_fixed_seed_matches_independent_index_draws(self):
        short = [-3.0, 1.0, 2.0]
        long = [1.0, -3.0, -1.0, 1.0, 4.0, 8.0, 16.0]
        seed = 8127
        for pools in ((short, long), (long, short)):
            with self.subTest(sizes=tuple(map(len, pools))):
                rng = np.random.default_rng(seed)
                expected = []
                for _ in range(100):
                    expected.append([max(0.0, *(pool[i] for i in rng.choice(len(pool), 3, replace=False)))
                                     for pool in pools])
                actual = rank.equal_budget(*pools, seed)
                self.assertIsInstance(actual, np.ndarray)
                self.assertEqual(actual.shape, (100, 2))
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(rank.equal_budget(*pools, seed), actual)

    def test_no_swap_is_available_and_empty_pools_have_no_draws(self):
        for left, right, expected in (([-2], [-7], [0.0, 0.0]),
                                      ([-5, -3], [0, 2], [0.0, 2.0])):
            with self.subTest(left=left, right=right):
                np.testing.assert_array_equal(rank.equal_budget(left, right, 0), [expected] * 100)
        for left, right in (([], []), ([1], []), ([], [1])):
            with self.subTest(left=left, right=right):
                result = rank.equal_budget(left, right, 0)
                self.assertIsInstance(result, np.ndarray)
                self.assertEqual(result.shape, (0, 2))


class TrueDPPScoreTest(unittest.TestCase):
    def test_historical_batch_scores_match_single_actions_bit_for_bit(self):
        import torch
        from analysis import phase3c_inputs, phase3c_policy, phase3c_states

        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        scenario, replicate, method = 'A4', 1, 'C_trueDPP_b16'
        job = (scenario, replicate, method)
        binding = phase3c_inputs.binding(replicate)
        channel_seed = binding['channel_seed']
        with torch.random.fork_rng(devices=[]):
            case = phase3c_inputs.case_for(scenario, replicate, frames=2)
            case.cfg.dnn_device = 'cpu'
            rows = phase3c_policy.trajectory(case, method, None, channel_seed)
            for row in rows:
                row.update(binding, load_scenario=scenario)

            self.assertEqual(len(rows), 2)
            states = phase3c_states.iter_states(job, rows, case, channel_seed)
            for state, row in zip(states, rows, strict=True):
                with self.subTest(frame=state['frame']):
                    self._check_scores(state, row)
                    if state['frame'] == 0:
                        self._check_illegal_candidates(state)
                        self._check_physical_audit(state)

    def _check_scores(self, state, row):
        path = row['search_record']['candidate_path']
        self.assertGreaterEqual(len(path), 3)
        picks = [path[2], path[0], path[1], row['action'], path[0]]
        masks = [np.array(item['b']) for item in picks]
        expected = [path[2]['active_score'], path[0]['active_score'], path[1]['active_score'],
                    row['active_score'], path[0]['active_score']]
        batch = rank.score(state, masks)
        single = [rank.score(state, [mask])[0] for mask in masks]
        self.assertIsInstance(batch, list)
        self.assertTrue(all(type(value) is float and np.isfinite(value) for value in batch))
        self.assertEqual(pack('!5d', *batch), pack('!5d', *single))
        self.assertEqual(pack('!5d', *batch), pack('!5d', *expected))
        self.assertEqual(rank.score(state, []), [])

    def _check_illegal_candidates(self, state):
        mask = state['action']['b']
        nonbinary = mask.copy()
        nonbinary[0, 0] = 2
        wrong_local = mask.copy()
        local = state['action']['l'] == 1
        self.assertTrue(local.any())
        wrong_local[local] = 1
        for illegal in (nonbinary, wrong_local, mask[:, :-1]):
            with self.subTest(illegal=illegal.tolist()):
                with self.assertRaises(ValueError):
                    rank.score(state, [mask, illegal])
        wrong_optional = state['optional'].copy()
        wrong_optional[0, 0] = not wrong_optional[0, 0]
        with self.assertRaises(ValueError):
            rank.score(dict(state, optional=wrong_optional), [mask])

    def _check_physical_audit(self, state):
        from analysis import v2_milestone3_policy as policy

        physical_metrics = policy.base.physical_metrics
        for field, violation in (('physical_violations', 1), ('physical_raw_excess', 1e-6)):
            def invalid_metrics(*args, **kwargs):
                metrics = physical_metrics(*args, **kwargs)
                metrics[field]['sat_energy'] = violation
                return metrics

            with self.subTest(field=field), patch.object(policy.base, 'physical_metrics', invalid_metrics):
                with self.assertRaises(ValueError):
                    rank.score(state, [state['action']['b']])


if __name__ == '__main__':
    unittest.main()
