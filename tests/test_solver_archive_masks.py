"""Ensure archive replay checks nested evaluated masks independently of timing."""
import copy
import unittest

from analysis.solver_search_diagnostics import compare_archive


class ArchiveMaskTests(unittest.TestCase):
    def test_nested_timing_changes_do_not_mask_action_changes(self):
        archived = dict(
            state_hash="state", exogenous_hash="input", workload_hash="workload",
            channel_hash="channel", used=2, oracle_actions=4, final_G1=1.0, oracle_G1=0.5,
            timeline=[{"seconds": 0.01, "evaluated_masks": [[0, 1], [1, 1]]}],
        )
        replay = copy.deepcopy(archived)
        replay["timeline"][0]["seconds"] = 0.5
        self.assertEqual(compare_archive(replay, archived), [])

        replay["timeline"][0]["evaluated_masks"][1][0] = 0
        self.assertEqual(
            compare_archive(replay, archived),
            [{"field": "timeline[0].evaluated_masks[1][0]", "actual": 0, "archived": 1}],
        )
