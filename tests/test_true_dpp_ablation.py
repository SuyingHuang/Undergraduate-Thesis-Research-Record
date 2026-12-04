"""Numerical and search checks for upper true DPP and interleaved proposals."""
import copy
import unittest
from unittest.mock import patch

import numpy as np

from analysis.run_search_ablation import make_env
from analysis.search_ablation import enumerate_valid_actions, local_decisions
from analysis.solver_objective_audit import transition
from analysis.solver_search_diagnostics import RecordingAAgent, RecordingCAgent
from config import SystemConfig
from core.agents.baselines import HeuristicAgent
from core.agents.heuristic_actions import baseline_actions
from core.agents.lda_agent import LDAAgent
from tests.test_search_ablation import config


def station_candidates(vectors):
    return [(np.zeros(len(mask), dtype=int), np.asarray(mask, dtype=int))
            for mask in vectors]


class TrueDppAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = config(budget=8, channel_backend='legacy',
                         online_training_enabled=False)
        cls.env = make_env(cls.cfg, 101)
        previous_rng = np.random.get_state()
        try:
            np.random.seed(101)
            cls.rates = cls.env.generate_channel_states()
        finally:
            np.random.set_state(previous_rng)
        cls.workload = np.array([[12, 16, 19], [13, 15, 20]], dtype=float) * 1e6

    def score_grid(self, env, mode):
        env.cfg.upper_objective_mode = mode
        scorer = HeuristicAgent(env.cfg)
        local = local_decisions(env.cfg, self.workload)
        masks = enumerate_valid_actions(local)
        cache = {}
        with patch.object(type(env), '__deepcopy__', create=True,
                          side_effect=AssertionError('candidate copied environment')):
            scorer._evaluate_joint_candidates(
                env, self.workload, *self.rates, local, masks,
                solution_cache=cache)
        self.assertEqual(len(cache), 64)
        return {tuple(row['b'].ravel()): row for row in cache.values()}

    def test_candidate_score_equals_private_step_for_all_64_masks(self):
        cfg = SystemConfig()
        self.assertEqual(cfg.upper_objective_mode, 'linear')
        self.assertEqual(cfg.coordinate_proposal_order, 'sequential')

        empty = copy.deepcopy(self.env)
        old_work = copy.deepcopy(self.env)
        old_work.Q_bs[:] = [[1.5e6, 0, 4.5e6], [0, 9e6, 2e6]]
        old_work.L_BS_left_prev_vec[:] = old_work.Q_bs
        old_work.T_BS_left_prev[:] = (old_work.Q_bs.sum(axis=1)
                                      * old_work.cfg.phi / old_work.cfg.f_max_BS)
        # One satellite clears, while another must carry a remainder.
        old_work.sat_ledger = [
            np.full(self.workload.shape, 1e6),
            np.full(self.workload.shape, 25e6),
        ]
        old_work.E_BS[:] = [250, 2_050]
        clipping = copy.deepcopy(self.env)
        clipping.E_BS[:] = [4.25, 850_000.]

        largest_error = 0.0
        for name, env in (('empty', empty), ('old_bs_and_sat', old_work),
                          ('clipped_virtual_energy', clipping)):
            with self.subTest(state=name):
                sat_plan = env.prepare_frame()
                linear = self.score_grid(env, 'linear')
                quadratic = self.score_grid(env, 'true_dpp')
                for mask, action in quadratic.items():
                    old_action = linear[mask]
                    original, details = old_action['details'], action['details']
                    reconstructed = sum(details['objective_terms'][term] for term in
                                        ('queue_weighted', 'paoi_weighted', 'energy_weighted'))
                    self.assertEqual(old_action['G1'], reconstructed)
                    self.assertEqual(details['G1_linear'], old_action['G1'])
                    self.assertEqual(original['G1_linear'], old_action['G1'])
                    self.assertEqual(original['true_dpp'], details['true_dpp'])
                    self.assertEqual(action['G1'], details['true_dpp'])
                    for key in ('f_bs', 'f_sat'):
                        np.testing.assert_array_equal(action[key], old_action[key])
                    replay = transition(env, self.workload, action)
                    self.assertEqual(replay['G1'], old_action['G1'])
                    error = abs(action['G1'] - replay['true_dpp'])
                    largest_error = max(largest_error, error)
                    self.assertLessEqual(error, 1e-12, (name, mask))
                all_sat = quadratic[(0,) * self.workload.size]
                if name == 'old_bs_and_sat':
                    self.assertGreater(np.sum(all_sat['details']['l_proc_old_bs']), 0)
                    self.assertGreater(np.sum(sat_plan['service']), 0)
                    self.assertEqual(len(sat_plan['remaining']), 1)
                if name == 'clipped_virtual_energy':
                    self.assertLess(env.E_BS[0] + all_sat['details']['energy_delta_bs'][0], 0)
                    self.assertEqual(transition(
                        env, self.workload, all_sat)['after']['E_BS_j'][0], 0)
                self.assertEqual(env.frame_count, 0)
        self.assertLessEqual(largest_error, 1e-12)

    def test_exact_proposal_order_with_uneven_lists_and_duplicates(self):
        start = np.zeros((2, 3), dtype=int)
        left = [(0, 0, 0), (1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        right = [(0, 0, 0), (0, 0, 1), (0, 1, 0)]
        lists = [station_candidates(left), station_candidates(right)]
        interleaved = LDAAgent._coordinate_proposals(start, lists, order='interleaved')
        self.assertEqual([tuple(p.ravel()) for p in interleaved], [
            (0, 0, 0, 0, 0, 0), (1, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 1),
            (0, 1, 0, 0, 0, 0), (0, 0, 0, 0, 1, 0), (0, 0, 1, 0, 0, 0),
        ])
        sequential = LDAAgent._coordinate_proposals(start, lists)
        self.assertEqual([tuple(p.ravel()) for p in sequential], [
            (0, 0, 0, 0, 0, 0), (1, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0),
            (0, 0, 1, 0, 0, 0), (0, 0, 0, 0, 0, 1), (0, 0, 0, 0, 1, 0),
        ])

    def test_budget_eight_evaluates_both_stations_with_interleaving(self):
        station_vectors = [
            (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
            (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1),
        ]
        candidates = [station_candidates(station_vectors) for _ in range(2)]
        for order, expected_stations in (('sequential', [0] * 5),
                                         ('interleaved', [0, 1, 0, 1, 0])):
            with self.subTest(order=order):
                cfg = copy.deepcopy(self.cfg)
                cfg.coordinate_proposal_order = order
                agent = RecordingAAgent(cfg)
                env = copy.deepcopy(self.env)
                env.prepare_frame()
                agent._begin_frame(8)
                local = local_decisions(cfg, self.workload)
                _, cache, _ = agent._coordinate_search(
                    env, self.workload, *self.rates, local, candidates)
                self.assertEqual(agent.search_limit, 6)
                self.assertEqual(agent.used, 6)
                self.assertEqual(len(cache), 6)
                event = agent.events[0]
                masks = np.asarray(event['evaluated_masks']).reshape(-1, 2, 3)
                self.assertEqual(event['phase'], 'search')
                self.assertEqual(event['new'], len(masks))
                self.assertEqual(len(masks), 6)
                for mask, station in zip(masks[1:], expected_stations):
                    changed = np.flatnonzero(np.any(mask != masks[0], axis=1))
                    self.assertEqual(changed.tolist(), [station])

    def test_a_fallback_and_c_climb_keep_budget_and_rank_active_score(self):
        env = copy.deepcopy(self.env)
        env.prepare_frame()
        reference = self.score_grid(env, 'true_dpp')
        for cls in (RecordingAAgent, RecordingCAgent):
            with self.subTest(method=cls.__name__):
                agent = cls(env.cfg)
                action = agent.select_action(env, self.workload, *self.rates)
                trace = action['search_record']
                scored = {tuple(mask) for event in trace['events']
                          for mask in event['evaluated_masks']}
                self.assertEqual(trace['used'], len(scored))
                self.assertLessEqual(trace['used'], 8)
                target = min(reference[mask]['G1'] for mask in scored)
                self.assertAlmostEqual(action['G1'], target, delta=1e-12)
                self.assertEqual(action['G1'], action['details']['true_dpp'])
                if cls is RecordingAAgent:
                    self.assertEqual(trace['used'],
                                     trace['search_used'] + trace['fallback_used'])
                    self.assertLessEqual(trace['search_used'], 6)
                    self.assertLessEqual(trace['fallback_used'], 2)
                    local = local_decisions(env.cfg, self.workload)
                    witness_masks = baseline_actions(local, self.workload, self.rates[1])
                    for name, witness in zip(('COB', 'MTD'), witness_masks):
                        self.assertIn(name, trace['fallback']['evaluated'])
                        expected = reference[tuple(witness.ravel())]['G1']
                        self.assertAlmostEqual(
                            trace['fallback'][name + '_G1'], expected, delta=1e-12)
                else:
                    self.assertIsNone(trace['fallback'])
                    self.assertEqual(trace['used'], trace['climb_used'])
                    self.assertTrue(trace['moves'])
                    for move in trace['moves']:
                        mask = tuple(np.ravel(move['b']))
                        incumbent = tuple(np.ravel(move['incumbent_b']))
                        score = reference[mask]['G1']
                        incumbent_score = reference[incumbent]['G1']
                        self.assertAlmostEqual(move['G1'], score, delta=1e-12)
                        self.assertEqual(move['accepted'], score < incumbent_score - 1e-12)


if __name__ == '__main__':
    unittest.main()
