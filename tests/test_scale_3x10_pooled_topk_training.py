"""CPU-only checks for the pooled teacher training protocol."""

import unittest

import numpy as np

from analysis.scale_3x10_pooled_topk_training import (
    EVAL_SEEDS, FRAMES, TRAIN_FRAMES, pooled_split, selection_key, state_coverage,
)


class PooledTrainingTests(unittest.TestCase):
    def test_split_preserves_teacher_chronology_and_tensor_alignment(self):
        datasets = {}
        for seed in reversed(EVAL_SEEDS):
            frame_ids = seed * 1000 + np.arange(FRAMES)
            datasets[seed] = (
                frame_ids[:, None, None],
                np.broadcast_to(frame_ids[:, None, None] + 1, (FRAMES, 3, 10)),
                np.broadcast_to(frame_ids[:, None, None] % 2 == 0, (FRAMES, 3, 10)),
            )

        train, validation = pooled_split(datasets)
        self.assertEqual(train[1].size, 40_320)
        self.assertEqual(validation[1].size, 5_760)
        self.assertEqual(len(train[0]), 1344)
        self.assertEqual(len(validation[0]), 192)
        for arrays, start, end in ((train, 0, TRAIN_FRAMES), (validation, TRAIN_FRAMES, FRAMES)):
            values = np.concatenate([seed * 1000 + np.arange(start, end) for seed in EVAL_SEEDS])
            np.testing.assert_array_equal(arrays[0][:, 0, 0], values)
            np.testing.assert_array_equal(arrays[1][:, 2, 9], values + 1)
            np.testing.assert_array_equal(arrays[2][:, 2, 9], values % 2 == 0)
        self.assertFalse(np.intersect1d(train[0], validation[0]).size)

    def test_split_requires_every_complete_teacher(self):
        complete = np.zeros((FRAMES, 3, 1))
        datasets = {seed: (complete,) * 3 for seed in EVAL_SEEDS}
        datasets[42] = (complete[:-1], complete, complete)
        with self.assertRaisesRegex(ValueError, 'three complete'):
            pooled_split(datasets)

    def test_selection_orders_pr_auc_then_precision_then_earliest_epoch(self):
        def key(ap, precision, epoch):
            return selection_key({'average_precision': ap, 'top5_precision': precision}, epoch)

        self.assertGreater(key(0.51, 0.2, 4), key(0.5, 0.8, 3))
        self.assertGreater(key(0.51, 0.3, 5), key(0.51, 0.2, 4))
        self.assertGreater(key(0.51, 0.3, 4), key(0.51, 0.3, 5))
        with self.assertRaisesRegex(ValueError, 'finite'):
            key(None, 0.4, 4)

    def test_state_coverage_uses_predecision_feature_units(self):
        states = np.zeros((FRAMES, 3, 186), dtype=np.float32)
        states[0, :, 30] = 5.0
        states[-1, :, 60] = 6.0
        states[-1, :, 90] = 2.0
        datasets = {seed: (states, None, None) for seed in EVAL_SEEDS}
        coverage = state_coverage(datasets)
        self.assertEqual(len(coverage), 9)
        rows = {row['split']: row for row in coverage if row['teacher_seed'] == 7042}
        self.assertEqual(rows['train']['frames_with_nonzero_bs_queue'], 1)
        self.assertEqual(rows['train']['frames_with_nonzero_virtual_energy'], 0)
        self.assertEqual(rows['validation']['frames_with_nonzero_sat_queue'], 1)
        self.assertEqual(rows['validation']['max_virtual_energy_j'], 20.0)
        self.assertAlmostEqual(rows['all']['mean_total_bs_queue_mbit'], 5.0 / FRAMES)


if __name__ == '__main__':
    unittest.main()
