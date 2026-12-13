"""CPU-only tests for the phase-1 candidate-search treatments.

The tests exercise the treatment context manager, the four candidate rules,
the maximum-pressure load metric and one small synthetic closed loop.  No
formal trajectory, production file, checkpoint or GPU is touched.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from analysis import v2_hybrid_search as hybrid
from analysis import phase1_candidate_search as phase1
from analysis.run_v2_physical_v_sweep import case_config
from analysis.scale_3x10_topk_decoder import TopKDecoder


SHAPE = (3, 10)
CPU = torch.device('cpu')


def _fixture(*, stations=3, users=10, q=None, scores=None):
    local = np.zeros((stations, users), dtype=int)
    workload = np.ones((stations, users), dtype=float)
    if scores is None:
        # Station 0 leads the global ranking while the pressure station can be
        # chosen independently through Q_bs.
        scores = np.tile(np.arange(users, 0, -1, dtype=float), (stations, 1))
    q = np.zeros(stations, dtype=float) if q is None else np.asarray(q, dtype=float)
    if q.shape != (stations,):
        raise ValueError('fixture Q_bs shape')
    env = SimpleNamespace(Q_bs=q)
    return local, workload, np.asarray(scores, dtype=float), env


def _decoder(method, k, *, stations=3, users=10, mandatory=0, forecast=None,
             budget=16, q=None, scores=None):
    local, workload, scores, env = _fixture(
        stations=stations, users=users, q=q, scores=scores)
    bs_ok = np.ones(local.shape, dtype=bool)
    sat_ok = np.ones(local.shape, dtype=bool)
    if mandatory:
        candidates = np.flatnonzero(((local == 0) & (workload > 0)).ravel())
        if len(candidates) < mandatory:
            raise ValueError('fixture cannot force the requested mandatory count')
        # Force real satellite routes at TopK construction: these users are
        # excluded from the optional ranking and counted as mandatory.
        bs_ok.ravel()[candidates[:mandatory]] = False
    topk = TopKDecoder(scores, local, workload, bs_ok=bs_ok, sat_ok=sat_ok)
    if int(topk.forced_leo.sum()) != mandatory:
        raise ValueError('fixture mandatory count did not survive TopK construction')
    total_forecast = mandatory + k if forecast is None else forecast
    decoder = phase1.Phase1HybridSearchDecoder(
        method, topk, total_forecast, budget=budget,
        env=env, workload=workload, local=local)
    return decoder, topk


def _record(decoder):
    return decoder.phase1_record()


class ContractTests(unittest.TestCase):
    def test_methods_and_invalid_treatment(self):
        self.assertEqual(phase1.METHODS,
                         ('Baseline', 'MultiScale', 'LoadAware', 'MultiScale_LoadAware'))
        with self.assertRaises(ValueError):
            with phase1.treatment('NotAMethod'):
                pass

    def test_context_restores_even_after_failure(self):
        original = hybrid.Milestone2Agent._hybrid_search
        original_decoder = hybrid.HybridSearchDecoder
        for method in phase1.METHODS:
            with self.subTest(method=method):
                with phase1.treatment(method):
                    self.assertIsNot(hybrid.Milestone2Agent._hybrid_search, original)
                    # The decoder patch is deliberately scoped to the agent
                    # call, not to the whole treatment block.
                    self.assertIs(hybrid.HybridSearchDecoder, original_decoder)
                self.assertIs(hybrid.Milestone2Agent._hybrid_search, original)
                self.assertIs(hybrid.HybridSearchDecoder, original_decoder)

        with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
            with phase1.treatment('LoadAware'):
                raise RuntimeError('fixture failure')
        self.assertIs(hybrid.Milestone2Agent._hybrid_search, original)
        self.assertIs(hybrid.HybridSearchDecoder, original_decoder)

    def test_nested_treatments_are_rejected_without_leaking(self):
        original = hybrid.Milestone2Agent._hybrid_search
        with phase1.treatment('Baseline'):
            with self.assertRaisesRegex(RuntimeError, 'already active'):
                with phase1.treatment('MultiScale'):
                    pass
            self.assertIsNot(hybrid.Milestone2Agent._hybrid_search, original)
        self.assertIs(hybrid.Milestone2Agent._hybrid_search, original)


class CandidateRuleTests(unittest.TestCase):
    def test_raw_slots_truncate_before_mask_deduplication(self):
        self.assertEqual(phase1.candidate_slot_specs('Baseline', 0, 10),
                         (('prefix', 0), ('prefix', 0), ('prefix', 0),
                          ('prefix', 1), ('prefix', 2)))
        self.assertEqual(phase1.candidate_slot_specs('Baseline', 10, 10),
                         (('prefix', 0), ('prefix', 9), ('prefix', 10),
                          ('prefix', 10), ('prefix', 10)))
        self.assertEqual(phase1.candidate_slot_specs('MultiScale', 7, 10),
                         (('prefix', 0), ('prefix', 2), ('prefix', 4),
                          ('prefix', 6), ('prefix', 7)))
        self.assertEqual(phase1.candidate_slot_specs('LoadAware', 10, 10),
                         (('prefix', 0), ('prefix', 9), ('prefix', 10),
                          ('prefix', 10), ('load', 10)))
        self.assertEqual(phase1.candidate_slot_specs('MultiScale_LoadAware', 10, 10),
                         (('prefix', 0), ('prefix', 2), ('prefix', 4),
                          ('prefix', 10), ('load', 10)))

    def test_four_methods_at_k_zero_six_seven_and_n(self):
        q = [0., 100.]
        expected = {
            'Baseline': {
                0: ([0, 1, 2], ['prefix'] * 3),
                6: ([0, 5, 6, 7, 8], ['prefix'] * 5),
                7: ([0, 6, 7, 8, 9], ['prefix'] * 5),
                10: ([0, 9, 10], ['prefix'] * 3),
            },
            'MultiScale': {
                0: ([0, 1, 2], ['prefix'] * 3),
                6: ([0, 5, 6, 7, 8], ['prefix'] * 5),
                7: ([0, 2, 4, 6, 7], ['prefix'] * 5),
                10: ([0, 2, 4, 6, 10], ['prefix'] * 5),
            },
            'LoadAware': {
                0: ([0, 1], ['prefix', 'prefix']),
                6: ([0, 5, 6, 7, 6], ['prefix'] * 4 + ['load']),
                7: ([0, 6, 7, 8, 7], ['prefix'] * 4 + ['load']),
                10: ([0, 9, 10], ['prefix'] * 3),
            },
            'MultiScale_LoadAware': {
                0: ([0, 1], ['prefix', 'prefix']),
                6: ([0, 5, 6, 7, 6], ['prefix'] * 4 + ['load']),
                7: ([0, 2, 4, 7, 7], ['prefix'] * 4 + ['load']),
                10: ([0, 2, 4, 10], ['prefix'] * 4),
            },
        }
        for method in phase1.METHODS:
            for k in (0, 6, 7, 10):
                with self.subTest(method=method, k=k):
                    decoder, topk = _decoder(
                        method, k, stations=2, users=5, q=q)
                    record = _record(decoder)
                    counts, kinds = expected[method][k]
                    self.assertEqual(record['first_counts'], counts)
                    self.assertEqual(record['first_kinds'], kinds)
                    self.assertEqual(record['load_proposed'],
                                     method in ('LoadAware', 'MultiScale_LoadAware'))
                    self.assertEqual(record['multiscale_triggered'],
                                     method in ('MultiScale', 'MultiScale_LoadAware') and k >= 7)
                    if 'load' in kinds:
                        self.assertTrue(record['load_unique'])
                        self.assertEqual(record['load_index'], kinds.index('load'))
                    else:
                        self.assertFalse(record['load_unique'])
                        self.assertIsNone(record['load_index'])

                    masks = decoder.first_batch()
                    self.assertEqual(len(masks), len(counts))
                    self.assertEqual([topk.optional_count(mask) for mask in masks], counts)
                    self.assertTrue(all(topk.is_legal(mask) for mask in masks))
                    self.assertEqual(len({np.asarray(mask, dtype=np.uint8).tobytes()
                                          for mask in masks}), len(masks))

    def test_python_round_half_integers_and_forecast_floor(self):
        for forecast, k in ((7.5, 6), (6.5, 4), (5.49, 3)):
            with self.subTest(forecast=forecast):
                decoder, topk = _decoder(
                    'Baseline', 0, mandatory=2, forecast=forecast)
                self.assertEqual(decoder.mandatory, 2)
                self.assertEqual(int(np.count_nonzero(topk.forced_leo)), 2)
                self.assertEqual(decoder.forecast_optional_k, k)
                self.assertEqual(_record(decoder)['first_counts'],
                                 [max(0, value) for value in
                                  dict.fromkeys((0, k - 1, k, k + 1, k + 2))])

    def test_budget_truncates_a_unique_load_without_scoring_it(self):
        decoder, topk = _decoder('LoadAware', 6, q=[0., 0., 4.], budget=4)
        record = _record(decoder)
        self.assertEqual(record['first_counts'], [0, 5, 6, 7])
        self.assertEqual(record['first_kinds'], ['prefix'] * 4)
        self.assertFalse(record['load_unique'])
        self.assertIsNone(record['load_index'])
        self.assertEqual(len(decoder.first_batch()), 4)
        self.assertLessEqual(record['first_total'], 16)

    def test_n_zero_and_all_local_keep_only_the_empty_prefix(self):
        for method in phase1.METHODS:
            with self.subTest(method=method):
                local = np.ones((2, 4), dtype=int)
                workload = np.ones((2, 4), dtype=float)
                scores = np.zeros((2, 4), dtype=float)
                topk = TopKDecoder(scores, local, workload)
                decoder = phase1.Phase1HybridSearchDecoder(
                    method, topk, 0.0, budget=16,
                    env=SimpleNamespace(Q_bs=np.zeros(2)),
                    workload=workload, local=local)
                record = _record(decoder)
                self.assertEqual(record['first_counts'], [0])
                self.assertEqual(record['first_kinds'], ['prefix'])
                self.assertFalse(record['load_unique'])
                self.assertIsNone(record['load_index'])
                self.assertTrue(topk.is_legal(decoder.first_batch()[0]))

    def test_duplicate_load_is_dropped_stably(self):
        # The priority station owns the head of the global ranking, so load(k)
        # is exactly the ranked prefix and must not add a second candidate.
        scores = np.array([[4., 3., 2., 1., 0.],
                           [9., 8., 7., 6., 5.]])
        decoder, topk = _decoder(
            'LoadAware', 8, stations=2, users=5, q=[0., 100.], scores=scores)
        record = _record(decoder)
        self.assertEqual(record['first_counts'], [0, 7, 8, 9])
        self.assertEqual(record['first_kinds'], ['prefix'] * 4)
        self.assertFalse(record['load_unique'])
        self.assertIsNone(record['load_index'])
        masks = decoder.first_batch()
        self.assertEqual(len({mask.tobytes() for mask in masks}), len(masks))
        self.assertTrue(all(topk.is_legal(mask) for mask in masks))

    def test_load_fills_priority_station_then_global_order(self):
        scores = np.array([[9., 8., 7., 6., 5.],
                           [4., 3., 2., 1., 0.]])
        decoder, topk = _decoder(
            'LoadAware', 8, stations=2, users=5, q=[0., 100.], scores=scores)
        record = _record(decoder)
        self.assertEqual(record['first_counts'], [0, 7, 8, 9, 8])
        self.assertEqual(record['first_kinds'], ['prefix'] * 4 + ['load'])
        self.assertTrue(record['load_unique'])
        self.assertEqual(record['load_index'], 4)
        load = decoder.first_batch()[4]
        # Five station-1 users plus the first three global users fill k=8.
        expected = {5, 6, 7, 8, 9, 0, 1, 2}
        selected = set(np.flatnonzero(load.ravel() == 0).tolist())
        self.assertEqual(selected, expected)
        self.assertTrue(topk.is_legal(load))

    def test_real_3x10_max_pressure_load_matrix(self):
        workload = np.full(SHAPE, 6e6)
        local = np.zeros(SHAPE, dtype=int)
        q_bs = np.zeros(SHAPE)
        q_bs[2, 0] = 12e6
        scores = np.arange(30, 0, -1, dtype=float).reshape(SHAPE)
        env = SimpleNamespace(Q_bs=q_bs)
        topk = TopKDecoder(scores, local, workload)

        bits = phase1.pressure_bits(env, workload, local)
        self.assertEqual(bits, [60e6, 60e6, 72e6])
        self.assertEqual(phase1.priority_station(bits), 2)
        self.assertEqual(list(topk.ranking), list(range(30)))

        expected = {
            'LoadAware': ([0, 6, 7, 8, 7], ['prefix'] * 4 + ['load']),
            'MultiScale_LoadAware': ([0, 2, 4, 7, 7], ['prefix'] * 4 + ['load']),
        }
        for method, (counts, kinds) in expected.items():
            with self.subTest(method=method):
                decoder = phase1.Phase1HybridSearchDecoder(
                    method, topk, 7.0, budget=16,
                    env=env, workload=workload, local=local)
                record = _record(decoder)
                self.assertEqual(record['pressure_bits'], bits)
                self.assertEqual(record['priority_station'], 2)
                self.assertEqual(record['load_station'], 2)
                self.assertEqual(record['first_counts'], counts)
                self.assertEqual(record['first_kinds'], kinds)
                self.assertTrue(record['load_unique'])
                self.assertEqual(record['load_index'], 4)
                load = decoder.first_batch()[record['load_index']]
                selected = np.flatnonzero(load.ravel() == 0).tolist()
                self.assertEqual(selected, list(range(20, 27)))

    def test_forced_local_and_zero_workload_bits_survive(self):
        workload = np.array([[5., 6., 7., 0., 3.],
                             [2., 3., 0., 4., 0.]])
        local = np.array([[1, 0, 0, 0, 0],
                          [1, 1, 0, 0, 0]])
        scores = np.array([[9., 8., 7., 6., 5.],
                           [5., 4., 3., 2., 1.]])
        bs_ok = np.array([[1, 1, 0, 1, 1],
                          [1, 1, 0, 1, 1]], dtype=bool)
        sat_ok = np.array([[1, 1, 1, 1, 1],
                           [1, 1, 1, 0, 1]], dtype=bool)
        topk = TopKDecoder(scores, local, workload, bs_ok=bs_ok, sat_ok=sat_ok)
        env = SimpleNamespace(Q_bs=np.array([1., 5.]))
        bits = phase1.pressure_bits(env, workload, local)
        self.assertEqual(bits, [17., 9.])
        self.assertEqual(phase1.priority_station(bits), 0)
        decoder = phase1.Phase1HybridSearchDecoder(
            'LoadAware', topk, 2.0, budget=16,
            env=env, workload=workload, local=local)
        record = _record(decoder)
        self.assertEqual(record['pressure_bits'], [17., 9.])
        self.assertEqual(record['priority_station'], 0)
        self.assertTrue(np.array_equal(topk.forced_leo,
                                       np.array([[False, False, True, False, False],
                                                 [False, False, False, False, False]])))
        base = topk.prefix(0)
        for mask in decoder.first_batch():
            self.assertTrue(topk.is_legal(mask))
            # Fixed local and forced-BS bits never move; the forced-LEO bit
            # stays at zero in every candidate.
            fixed = ~topk.optional
            self.assertTrue(np.array_equal(mask[fixed], base[fixed]))
            self.assertFalse(bool(mask[0, 2]))

    def test_pressure_metric_excludes_local_and_zero_workload(self):
        workload = np.array([[5., 0., 7., 3.],
                             [2., 3., 0., 4.],
                             [0., 0., 0., 0.]])
        local = np.array([[1, 0, 0, 0],
                          [1, 1, 0, 0],
                          [1, 1, 1, 1]])
        env = SimpleNamespace(Q_bs=np.array([1., 5., 3.]))
        self.assertEqual(phase1.pressure_bits(env, workload, local), [11., 9., 3.])
        # Production Q_bs is (stations, users); the formula sums each row.
        per_user = SimpleNamespace(Q_bs=np.array([[1., 0., 0., 0.],
                                                  [0., 5., 0., 0.],
                                                  [3., 0., 0., 0.]]))
        self.assertEqual(phase1.pressure_bits(per_user, workload, local), [11., 9., 3.])
        # Maximum pressure wins; only an exact maximum-pressure tie falls back
        # to the smallest station ID.
        self.assertEqual(phase1.priority_station([4., 4., 9.]), 2)
        self.assertEqual(phase1.priority_station([9., 4., 4.]), 0)
        self.assertEqual(phase1.priority_station([9., 9., 4.]), 0)
        self.assertEqual(phase1.priority_station([4., 9., 9.]), 1)


class ClosedLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    @staticmethod
    def _env():
        zeros = np.zeros(SHAPE)
        q_bs = np.zeros(SHAPE)
        # Station 0 carries the backlog, so it is the maximum-pressure station;
        # the synthetic ranking is descending within every station.
        q_bs[0, 0] = 9e6
        return SimpleNamespace(
            prepare_frame=lambda: None,
            Q_bs=q_bs,
            Q_sat=zeros,
            E_BS=np.zeros(3),
            T_BS_left_prev=np.zeros(3),
            platform_bs_transmission_time=lambda work, rate: work / rate,
        )

    @classmethod
    def _run(cls, method, frame=0, forecast=6.0):
        cfg = case_config(.3, 1)
        cfg.dnn_device = 'cpu'
        cfg.eval_budget = 16
        load = np.full(SHAPE, 8e6)
        rates = (np.full(SHAPE, 20e6), np.full(SHAPE, 12e6), np.full(SHAPE, .01))
        env = cls._env()
        agent = hybrid.Milestone2Agent(
            cfg, hybrid.HYBRID, None, None, CPU, profile=False, cache_enabled=True)
        logits = np.tile(np.arange(10, 0, -1, dtype=float), (3, 1))

        def fake_dnn(env, workload, *rates):
            agent.leo_logits = logits.copy()
            agent.forecast = forecast
            probability = 1. / (1. + np.exp(-logits))
            return torch.zeros(1, np.prod(SHAPE)), probability

        def synthetic_scorer(env, workload, bs, sat, prop, local, proposals,
                             solution_cache=None, phase='search'):
            if solution_cache is None:
                raise AssertionError('synthetic scorer needs a cache')
            for proposal in proposals:
                key = agent._candidate_key(proposal, local)
                if key in solution_cache:
                    raise AssertionError('duplicate synthetic proposal')
                solution_cache[key] = {
                    'b': np.asarray(proposal).copy(),
                    'l': np.asarray(local).copy(),
                    'f_bs': np.zeros(SHAPE),
                    'f_sat': np.zeros(SHAPE),
                    'G1': 5.0,
                }
            agent.used += len(proposals)
            agent.scored_candidates += len(proposals)
            agent.phase_used['search'] = agent.used

        with (patch.object(agent, '_dnn_probabilities', side_effect=fake_dnn),
              patch.object(agent, '_evaluate_joint_candidates',
                           side_effect=synthetic_scorer)):
            if method is None:
                action = agent.select_action(env, load, *rates, t=frame)
            else:
                with phase1.treatment(method):
                    action = agent.select_action(env, load, *rates, t=frame)
        hybrid._check_selection(agent, action, load, ('fixture', frame, 'cpu'))
        return action

    def test_baseline_reproduces_the_untreated_frame(self):
        plain = self._run(None)
        baseline = self._run('Baseline')
        for key in ('b', 'l', 'f_bs', 'f_sat', 'G1'):
            np.testing.assert_array_equal(
                np.asarray(baseline[key]), np.asarray(plain[key]))
        self.assertEqual(float(baseline['G1']).hex(), float(plain['G1']).hex())
        old, new = plain['search_record'], baseline['search_record']
        for key in ('budget', 'used', 'rounds', 'evaluated_batches',
                    'candidate_optional_cardinalities',
                    'prefix_optional_cardinalities', 'ranked_optional_flat_indices',
                    'initial_G1', 'selected_kind', 'successful_moves'):
            self.assertEqual(new[key], old[key], key)
        self.assertEqual([item['b'] for item in new['candidate_path']],
                         [item['b'] for item in old['candidate_path']])
        self.assertEqual([item['active_score'] for item in new['candidate_path']],
                         [item['active_score'] for item in old['candidate_path']])
        self.assertEqual([item['move'] for item in new['candidate_path']],
                         [item['move'] for item in old['candidate_path']])
        self.assertIn('phase1', new)
        self.assertNotIn('phase1', old)
        self.assertEqual(new['phase1']['method'], 'Baseline')
        self.assertEqual(new['phase1']['first_counts'],
                         new['candidate_optional_cardinalities'][:len(new['phase1']['first_counts'])])

    def test_closed_loop_marks_only_a_unique_load_as_load(self):
        action = self._run('LoadAware')
        search = action['search_record']
        phase = search['phase1']
        self.assertEqual(phase['method'], 'LoadAware')
        self.assertEqual(phase['pressure_bits'], [89e6, 80e6, 80e6])
        self.assertEqual(phase['priority_station'], 0)
        self.assertEqual(phase['first_counts'], [0, 5, 6, 7, 6])
        self.assertEqual(phase['first_kinds'], ['prefix'] * 4 + ['load'])
        self.assertTrue(phase['load_unique'])
        self.assertEqual(phase['load_index'], 4)
        self.assertEqual(search['candidate_path'][4]['move'], 'load')
        load = np.asarray(search['candidate_path'][4]['b'])
        self.assertEqual(np.flatnonzero(load.ravel() == 0).tolist(), list(range(6)))
        self.assertEqual(sum(item['move'] == 'load'
                             for item in search['candidate_path']), 1)
        self.assertEqual(search['successful_moves'], 0)
        self.assertEqual(search['used'], 16)
        self.assertLessEqual(search['used'], 16)
        self.assertEqual(search['candidate_optional_cardinalities'][:5],
                         phase['first_counts'])

    def test_closed_loop_multiscale_trigger_and_budget(self):
        action = self._run('MultiScale_LoadAware', forecast=7.0)
        search = action['search_record']
        phase = search['phase1']
        self.assertTrue(phase['multiscale_triggered'])
        self.assertEqual(phase['pressure_bits'], [89e6, 80e6, 80e6])
        self.assertEqual(phase['priority_station'], 0)
        self.assertEqual(phase['first_counts'], [0, 2, 4, 7, 7])
        self.assertEqual(phase['first_kinds'], ['prefix'] * 4 + ['load'])
        self.assertEqual(search['candidate_path'][phase['load_index']]['move'], 'load')
        load = np.asarray(search['candidate_path'][phase['load_index']]['b'])
        self.assertEqual(np.flatnonzero(load.ravel() == 0).tolist(), list(range(7)))
        self.assertLessEqual(sum(search['evaluated_batches']), 16)
        self.assertEqual(sum(search['evaluated_batches']), search['used'])


if __name__ == '__main__':
    unittest.main()
