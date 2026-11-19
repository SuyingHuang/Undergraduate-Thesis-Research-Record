import unittest

import numpy as np
import torch

from analysis.run_local_task_input_ablation import (
    mask_local_current, mask_local_tensor, offline_summary,
)


class LocalTaskInputAblationTests(unittest.TestCase):
    def test_only_current_local_features_are_masked(self):
        states = np.arange(2 * 26, dtype=np.float32).reshape(2, 26)
        local = np.array([[[1, 0, 0, 0]], [[0, 0, 1, 0]]])
        masked = mask_local_current(states, local)
        self.assertEqual(masked[0, 0], 0)
        self.assertEqual(masked[1, 2], 0)
        self.assertEqual(masked[0, 22], 0)
        self.assertEqual(masked[1, 24], 0)
        np.testing.assert_array_equal(masked[:, 4:22], states[:, 4:22])
        np.testing.assert_array_equal(
            mask_local_tensor(torch.from_numpy(states),
                              torch.from_numpy(local[0])).numpy()[0],
            mask_local_current(states[:1], local[:1])[0])
        self.assertEqual(states[1, 2], 28)

    def test_offline_summary_separates_local_states(self):
        rows = []
        for seed in (100, 200):
            for policy in (42, 123):
                for variant in ('full_l', 'mask_local_current'):
                    for has_local in (0, 1):
                        rows.append({
                            'environment_seed': seed, 'policy_seed': policy,
                            'variant': variant, 'has_local': has_local,
                            'top16_hit': int(variant == 'full_l' and has_local),
                            'support_gap_abs': 0.0,
                            'production_gap_abs': 0.0,
                        })
        summary = offline_summary(rows, [100, 200], [42, 123])
        local = next(row for row in summary if row['scope'] == 'has_local'
                     and row['metric'] == 'top16_hit')
        self.assertEqual(local['mean_difference'], -1.0)
        self.assertEqual(local['environment_count'], 2)


if __name__ == '__main__':
    unittest.main()
