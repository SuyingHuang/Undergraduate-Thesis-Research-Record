import unittest

import numpy as np

from analysis.run_task_input_oracle import (
    action_codes,
    audit_state,
    canonical_offload_action,
    decode_codes,
    enumerate_joint_actions,
    mask_states,
    state_block_slices,
)


class TaskInputOracleTests(unittest.TestCase):
    def test_baseline_action_is_canonicalized_before_oracle_lookup(self):
        local = np.array([[1, 0], [0, 1]])
        action = np.ones((2, 2), dtype=int)
        canonical = canonical_offload_action(action, local)
        np.testing.assert_array_equal(
            canonical, np.array([[0, 1], [1, 0]]))
        _, codes = enumerate_joint_actions(local, max_bits=2)
        self.assertIn(action_codes(canonical[None, ...])[0], codes)

    def test_joint_enumeration_respects_local_mask(self):
        local = np.array([[0, 1], [0, 0]])
        actions, codes = enumerate_joint_actions(local, max_bits=3)
        self.assertEqual(actions.shape, (8, 2, 2))
        self.assertTrue(np.all(actions[:, 0, 1] == 0))
        self.assertEqual(len(set(map(int, codes))), 8)
        np.testing.assert_array_equal(
            decode_codes(codes, local.shape), actions)
        np.testing.assert_array_equal(action_codes(actions), codes)

    def test_input_masks_do_not_change_unrelated_blocks(self):
        i_count, j_count = 2, 2
        width = 6 * i_count * j_count + 2 * i_count
        states = np.arange(2 * width, dtype=np.float32).reshape(2, width)
        blocks = state_block_slices(i_count, j_count)
        no_raw = mask_states(states, 'no_raw_l', i_count, j_count)
        no_info = mask_states(states, 'no_l_info', i_count, j_count)
        self.assertTrue(np.all(no_raw[:, blocks['L_t']] == 0))
        np.testing.assert_array_equal(
            no_raw[:, blocks['sat_available']],
            states[:, blocks['sat_available']])
        self.assertTrue(np.all(no_info[:, blocks['L_t']] == 0))
        self.assertTrue(np.all(no_info[:, blocks['sat_available']] == 0))
        np.testing.assert_array_equal(
            no_info[:, blocks['Q_bs']], states[:, blocks['Q_bs']])

    def test_audit_separates_dnn_miss_from_baseline_guard(self):
        local = np.zeros((2, 2), dtype=int)
        probability = np.full((2, 2), 0.9)
        score_grid = np.arange(16, dtype=float)
        result = audit_state(
            probability, local, score_grid,
            cob_code=15, mtd_code=0,
            top_k=[1, 16], delta=0.0, rounds=3,
            epsilon_rel=0.01,
        )
        self.assertEqual(result['oracle_score'], 0.0)
        self.assertEqual(result['top1_hit'], 0)
        self.assertEqual(result['top16_hit'], 1)
        self.assertEqual(result['base_hit'], 0)
        self.assertEqual(result['support_hit'], 0)
        self.assertEqual(result['visited_hit'], 0)
        self.assertEqual(result['production_hit'], 1)
        self.assertEqual(result['production_gap_abs'], 0.0)
        self.assertGreater(result['visited_gap_abs'], 0.0)


if __name__ == '__main__':
    unittest.main()
