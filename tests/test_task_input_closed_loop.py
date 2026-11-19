import unittest

import numpy as np
import torch

from analysis.run_task_input_closed_loop import mask_tensor, paired_summary, tail_slope
from analysis.run_task_input_oracle import mask_states


class TaskInputClosedLoopTests(unittest.TestCase):
    def test_tensor_masks_match_oracle_training_masks(self):
        states = np.arange(2 * 26, dtype=np.float32).reshape(2, 26)
        for variant in ('full_l', 'no_raw_l', 'no_l_info'):
            with self.subTest(variant=variant):
                actual = mask_tensor(torch.from_numpy(states), variant, 1, 4)
                np.testing.assert_array_equal(
                    actual.numpy(), mask_states(states, variant, 1, 4))
        np.testing.assert_array_equal(states, np.arange(52).reshape(2, 26))

    def test_slope_and_environment_level_pairing(self):
        self.assertAlmostEqual(tail_slope([0, 2, 4, 6]), 2.0)
        rows = []
        for environment, shift in ((100, 1.0), (200, 3.0)):
            for policy in (42, 123):
                for variant in ('full_l', 'no_raw_l', 'no_l_info'):
                    row = {'environment_seed': environment,
                           'policy_seed': policy, 'variant': variant}
                    for metric in ('cost', 'queue_mbit', 'energy_j',
                                   'max_energy_queue_slope', 'queue_slope_mbit'):
                        row[metric] = shift if variant == 'no_raw_l' else 0.0
                    rows.append(row)
        summary = paired_summary(rows)
        cost = next(row for row in summary if row['comparison'] ==
                    'no_raw_l - full_l' and row['metric'] == 'cost')
        self.assertEqual(cost['environment_count'], 2)
        self.assertEqual(cost['mean_difference'], 2.0)


if __name__ == '__main__':
    unittest.main()
