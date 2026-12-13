"""Red-light contract tests for the Phase-2 gate / restoration ablation.

The implementation module is deliberately absent while this file is written.
Imports are lazy so a missing ``analysis.phase2_search`` shows up as individual
red tests instead of one collection error.  Only the public Phase-2 surface is
used: ``METHODS``, ``History.commit``, ``Phase2Decoder`` and ``treatment``.

These tests never write results, archives, policies, algorithms, training,
neighbourhoods or physics.  NumPy is optional here so the file can be parsed in
a bare worker; the formal environment supplies it.
"""
from __future__ import annotations

import importlib
import unittest
from types import SimpleNamespace

try:  # keep the module importable in a bare worker
    import numpy as np
except ImportError:  # pragma: no cover - the formal environment has numpy
    np = None

METHODS = ('Always_Restore', 'Always_DropDuplicate', 'Always_AdaptiveBudget',
           'Gated_Restore', 'Gated_DropDuplicate', 'Gated_AdaptiveBudget')

PHASE1_FIELDS = (
    'method', 'pressure_bits', 'priority_station', 'multiscale_triggered',
    'load_proposed', 'load_unique', 'load_index', 'first_counts',
    'first_kinds', 'forecast_optional_k', 'mandatory',
    'available_optional_users', 'budget', 'first_total', 'load_station',
)
PHASE2_FIELDS = (
    'station_demand_bits', 'rolling_station_demand_bits',
    'demand_history_length', 'demand_max', 'demand_min', 'gate_threshold',
    'gate_enabled', 'gate_reason', 'load_duplicate',
    'previous_prediction_errors', 'error_history_length',
    'historical_median_bias', 'estimated_optional_k',
    'restoration_candidate_k', 'coverage_distance_before',
    'coverage_distance_after', 'restoration_attempted',
    'restoration_performed', 'original_candidate_restored', 'budget_policy',
    'budget_decision_reason', 'first_batch_unique_count',
)


def _phase2():
    return importlib.import_module('analysis.phase2_search')


def _v1():
    return importlib.import_module('analysis.phase1_candidate_search')


def _phase11():
    return importlib.import_module('analysis.phase11_search')


def _numpy():
    if np is None:
        raise unittest.SkipTest('numpy is required for phase-2 fixtures')
    return np


def _fixture(stations=1, users=10, *, workload=None, local=None, scores=None,
             bs_ok=None, sat_ok=None, mandatory=0, q=None):
    """Build one accepted TopKDecoder plus the arrays its decoders need."""
    np = _numpy()
    shape = (stations, users)
    local = np.zeros(shape, dtype=int) if local is None else np.asarray(local)
    workload = (np.full(shape, 6e6) if workload is None
                else np.asarray(workload, dtype=float))
    if scores is None:
        scores = np.arange(stations * users, 0, -1, dtype=float).reshape(shape)
    scores = np.asarray(scores, dtype=float)
    bs_ok = (np.ones(shape, dtype=bool) if bs_ok is None
             else np.asarray(bs_ok, dtype=bool)).copy()
    sat_ok = (np.ones(shape, dtype=bool) if sat_ok is None
              else np.asarray(sat_ok, dtype=bool)).copy()
    if mandatory:
        candidates = np.flatnonzero(((local == 0) & (workload > 0)).ravel())
        if len(candidates) < mandatory:
            raise ValueError('fixture cannot force the requested mandatory count')
        bs_ok.ravel()[candidates[:mandatory]] = False

    from analysis.scale_3x10_topk_decoder import TopKDecoder
    topk = TopKDecoder(scores, local, workload, bs_ok=bs_ok, sat_ok=sat_ok)
    q = np.zeros(stations, dtype=float) if q is None else np.asarray(q)
    return topk, workload, local, q


def _p2(method, fixture, forecast, *, budget=16, history=None,
        force_gate=None):
    phase2 = _phase2()
    topk, workload, local, q = fixture
    return phase2.Phase2Decoder(
        method, topk, forecast, budget=budget,
        env=SimpleNamespace(Q_bs=q), workload=workload, local=local,
        history=phase2.History() if history is None else history,
        force_gate=force_gate)


def _v1_decoder(method, fixture, forecast, *, budget=16):
    topk, workload, local, q = fixture
    return _v1().Phase1HybridSearchDecoder(
        method, topk, forecast, budget=budget,
        env=SimpleNamespace(Q_bs=q), workload=workload, local=local)


def _p11_decoder(method, fixture, forecast, *, budget=16):
    topk, workload, local, q = fixture
    return _phase11().Phase1HybridSearchDecoder(
        method, topk, forecast, budget=budget,
        env=SimpleNamespace(Q_bs=q), workload=workload, local=local)


def _keys(masks):
    np = _numpy()
    return [np.asarray(mask, dtype=np.uint8).tobytes() for mask in masks]


def _assert_first_batch(test, decoder, topk, *, budget=16):
    record = decoder.phase1_record()
    masks = decoder.first_batch()
    test.assertGreaterEqual(len(masks), 1)
    test.assertLessEqual(len(masks), min(5, budget, 16))
    test.assertEqual(len(set(_keys(masks))), len(masks))
    for mask in masks:
        test.assertTrue(topk.is_legal(mask))
    test.assertEqual(record['first_total'], len(masks))
    test.assertEqual(record['first_batch_unique_count'], len(masks))
    test.assertEqual(record['first_counts'],
                     [topk.optional_count(mask) for mask in masks])
    return record


def _assert_same_batch(test, decoder, expected):
    test.assertEqual(_keys(decoder.first_batch()),
                     _keys(expected.first_batch()))
    test.assertEqual(decoder.phase1_record()['first_counts'],
                     expected.phase1_record()['first_counts'])


def _seed_demand(history, demand, frames, *, forecast_k=1, selected_k=1,
                 n=2, verified=False):
    for _ in range(frames):
        history.commit(list(demand), forecast_k, selected_k, n, verified)


def _seed_errors(history, errors, *, forecast_k=4, n=10, demand=(10,),
                 verified=True):
    for error in errors:
        history.commit(list(demand), forecast_k, forecast_k + error, n,
                       verified)


class ContractTests(unittest.TestCase):
    def test_method_order_and_record_shape(self):
        phase2 = _phase2()
        _numpy()
        self.assertEqual(tuple(phase2.METHODS), METHODS)

        fx = _fixture(1, 10)
        for method in METHODS:
            with self.subTest(method=method):
                decoder = _p2(method, fx, 4)
                record = decoder.phase1_record()
                for field in PHASE1_FIELDS + PHASE2_FIELDS:
                    self.assertIn(field, record)
                self.assertEqual(record['method'], method)
                self.assertAlmostEqual(record['gate_threshold'], 1.5)
                self.assertIsInstance(record['gate_reason'], str)
                self.assertIsInstance(record['budget_policy'], str)
                self.assertIsInstance(record['budget_decision_reason'], str)
                _assert_first_batch(self, decoder, fx[0])

    def test_constructing_a_decoder_does_not_mutate_history(self):
        phase2 = _phase2()
        fx = _fixture(1, 10)
        history = phase2.History()
        _seed_errors(history, [2, 2])

        first = _p2('Gated_AdaptiveBudget', fx, 4, history=history,
                    force_gate=True)
        before = first.phase1_record()
        first.first_batch()
        first.phase1_record()

        second = _p2('Gated_AdaptiveBudget', fx, 4, history=history,
                     force_gate=True)
        after = second.phase1_record()
        self.assertEqual(after['previous_prediction_errors'],
                         before['previous_prediction_errors'])
        self.assertEqual(after['error_history_length'],
                         before['error_history_length'])
        self.assertAlmostEqual(after['historical_median_bias'],
                               before['historical_median_bias'])

        # A commit made after construction is future data for the old decoder.
        history.commit([10], 4, 10, 10, True)
        self.assertEqual(first.phase1_record()['previous_prediction_errors'],
                         before['previous_prediction_errors'])

    def test_treatment_context_is_available(self):
        _numpy()
        phase2 = _phase2()
        for method in ('Always_Restore', 'Gated_AdaptiveBudget'):
            with phase2.treatment(method):
                pass
            with phase2.treatment(method, force_gate=True):
                pass
        with self.assertRaises(ValueError):
            with phase2.treatment('NotAMethod'):
                pass


class GateTests(unittest.TestCase):
    def test_threshold_equality_seen_frames_and_zero_pressure(self):
        np = _numpy()
        phase2 = _phase2()
        cases = (
            ('equality', 3, (12., 8.), True),
            ('just_below', 3, (11.9, 8.), False),
            ('too_few_seen', 2, (12., 8.), False),
            ('zero_minimum', 3, (10., 0.), True),
        )
        for name, priors, demand, expected in cases:
            with self.subTest(name=name):
                fx = _fixture(
                    2, 1, workload=np.array([[demand[0]], [demand[1]]]),
                    local=np.zeros((2, 1), dtype=int),
                    scores=np.array([[2.], [1.]]))
                history = phase2.History()
                _seed_demand(history, demand, priors)
                decoder = _p2('Gated_Restore', fx, 1, history=history)
                record = _assert_first_batch(self, decoder, fx[0])
                self.assertEqual(record['gate_enabled'], expected)
                self.assertEqual(record['demand_history_length'], priors + 1)
                self.assertAlmostEqual(record['demand_max'], max(demand))
                self.assertAlmostEqual(record['demand_min'], min(demand))
                for got, want in zip(record['rolling_station_demand_bits'],
                                     demand):
                    self.assertAlmostEqual(got, want)
                if expected:
                    _assert_same_batch(
                        self, decoder,
                        _p11_decoder('MultiScale_LoadAware', fx, 1))
                else:
                    _assert_same_batch(
                        self, decoder, _v1_decoder('MultiScale', fx, 1))

    def test_rolling_demand_uses_current_frame_and_last_eight(self):
        np = _numpy()
        phase2 = _phase2()
        fx = _fixture(2, 1,
                      workload=np.array([[12.], [8.]]),
                      local=np.zeros((2, 1), dtype=int),
                      scores=np.array([[2.], [1.]]))
        history = phase2.History()
        _seed_demand(history, (100., 0.), 8)
        _seed_demand(history, (12., 8.), 7)
        decoder = _p2('Gated_Restore', fx, 1, history=history)
        record = _assert_first_batch(self, decoder, fx[0])
        self.assertEqual(record['demand_history_length'], 8)
        self.assertAlmostEqual(record['rolling_station_demand_bits'][0], 12.)
        self.assertAlmostEqual(record['rolling_station_demand_bits'][1], 8.)
        self.assertTrue(record['gate_enabled'])
        _assert_same_batch(self, decoder,
                           _p11_decoder('MultiScale_LoadAware', fx, 1))

    def test_zero_optional_frame_still_counts_in_gate(self):
        np = _numpy()
        phase2 = _phase2()
        fx = _fixture(2, 1, workload=np.zeros((2, 1)),
                      local=np.zeros((2, 1), dtype=int),
                      scores=np.zeros((2, 1)))
        history = phase2.History()
        _seed_demand(history, (12., 8.), 7)
        decoder = _p2('Gated_Restore', fx, 0, history=history)
        record = _assert_first_batch(self, decoder, fx[0])
        self.assertEqual(record['station_demand_bits'], [0., 0.])
        self.assertEqual(record['demand_history_length'], 8)
        # (7 * [12, 8] + [0, 0]) / 8 == [10.5, 7], which is exactly 1.5x.
        self.assertAlmostEqual(record['rolling_station_demand_bits'][0], 10.5)
        self.assertAlmostEqual(record['rolling_station_demand_bits'][1], 7.)
        self.assertTrue(record['gate_enabled'])
        self.assertEqual(record['first_counts'], [0])

    def test_all_zero_demand_and_forced_gate(self):
        np = _numpy()
        phase2 = _phase2()
        fx = _fixture(2, 1, workload=np.zeros((2, 1)),
                      local=np.zeros((2, 1), dtype=int),
                      scores=np.zeros((2, 1)))
        history = phase2.History()
        _seed_demand(history, (0., 0.), 3)
        gated = _p2('Gated_Restore', fx, 0, history=history)
        record = _assert_first_batch(self, gated, fx[0])
        self.assertFalse(record['gate_enabled'])
        self.assertAlmostEqual(record['demand_max'], 0.)
        self.assertAlmostEqual(record['demand_min'], 0.)
        self.assertEqual(record['station_demand_bits'], [0., 0.])

        forced = _p2('Gated_Restore', fx, 0, history=history,
                     force_gate=True)
        self.assertTrue(forced.phase1_record()['gate_enabled'])
        always = _p2('Always_Restore', fx, 0, history=history)
        self.assertTrue(always.phase1_record()['gate_enabled'])
        _assert_first_batch(self, forced, fx[0])
        _assert_first_batch(self, always, fx[0])

    def test_gate_ignores_queue_pressure(self):
        np = _numpy()
        phase2 = _phase2()
        fx = _fixture(2, 1, workload=np.array([[10.], [10.]]),
                      local=np.zeros((2, 1), dtype=int),
                      scores=np.array([[2.], [1.]]),
                      q=np.array([0., 1e9]))
        history = phase2.History()
        _seed_demand(history, (10., 10.), 3)
        decoder = _p2('Gated_Restore', fx, 1, history=history)
        record = _assert_first_batch(self, decoder, fx[0])
        self.assertFalse(record['gate_enabled'])
        self.assertEqual(record['station_demand_bits'], [10., 10.])
        self.assertAlmostEqual(record['pressure_bits'][1], 1e9 + 10.)
        _assert_same_batch(self, decoder, _v1_decoder('MultiScale', fx, 1))

    def test_force_gate_off_and_on(self):
        np = _numpy()
        phase2 = _phase2()
        flat = _fixture(1, 10)
        history = phase2.History()
        _seed_demand(history, (10.,), 3)

        forced_on = _p2('Gated_Restore', flat, 4, history=history,
                        force_gate=True)
        self.assertTrue(forced_on.phase1_record()['gate_enabled'])
        _assert_same_batch(self, forced_on,
                           _p11_decoder('MultiScale_LoadAware', flat, 4))

        forced_drop = _p2('Gated_DropDuplicate', flat, 4, history=history,
                          force_gate=True)
        _assert_same_batch(self, forced_drop,
                           _v1_decoder('MultiScale_LoadAware', flat, 4))

        split = _fixture(2, 1, workload=np.array([[12.], [8.]]),
                         local=np.zeros((2, 1), dtype=int),
                         scores=np.array([[2.], [1.]]))
        history = phase2.History()
        _seed_demand(history, (12., 8.), 3)
        forced_off = _p2('Gated_Restore', split, 1, history=history,
                         force_gate=False)
        record = _assert_first_batch(self, forced_off, split[0])
        self.assertFalse(record['gate_enabled'])
        _assert_same_batch(self, forced_off,
                           _v1_decoder('MultiScale', split, 1))


class CandidateTests(unittest.TestCase):
    def test_rounding_mandatory_and_k_limits(self):
        np = _numpy()
        fx = _fixture(1, 10, mandatory=2)
        cases = ((7.5, 6), (6.5, 4), (5.49, 3), (0.5, 0), (1.5, 0),
                 (999., 8), (-3., 0))
        for forecast, expected_k in cases:
            with self.subTest(forecast=forecast):
                decoder = _p2('Gated_Restore', fx, forecast,
                              force_gate=False)
                record = _assert_first_batch(self, decoder, fx[0])
                self.assertEqual(record['forecast_optional_k'], expected_k)
                self.assertEqual(record['mandatory'], 2)
                self.assertEqual(record['available_optional_users'], 8)
                self.assertEqual(record['multiscale_triggered'],
                                 expected_k >= 7)
                self.assertEqual(int(np.count_nonzero(fx[0].forced_leo)), 2)
                _assert_same_batch(self, decoder,
                                   _v1_decoder('MultiScale', fx, forecast))

                restore = _p2('Always_Restore', fx, forecast)
                _assert_same_batch(
                    self, restore,
                    _p11_decoder('MultiScale_LoadAware', fx, forecast))

    def test_k_matrix_restore_and_drop_equivalence(self):
        np = _numpy()
        fx = _fixture(1, 10)  # all optional, q=0 makes the load a duplicate
        for k in (0, 1, 2, 6, 7, 8, 10):
            with self.subTest(k=k):
                restore = _p2('Always_Restore', fx, k)
                record = _assert_first_batch(self, restore, fx[0])
                self.assertTrue(record['load_duplicate'])
                self.assertTrue(record['restoration_attempted'])
                self.assertTrue(record['restoration_performed'])
                self.assertTrue(record['original_candidate_restored'])
                expected_k = 6 if k >= 7 else min(10, k + 2)
                self.assertEqual(record['restoration_candidate_k'],
                                 expected_k)
                _assert_same_batch(
                    self, restore,
                    _p11_decoder('MultiScale_LoadAware', fx, k))

                drop = _p2('Always_DropDuplicate', fx, k)
                drop_record = _assert_first_batch(self, drop, fx[0])
                self.assertTrue(drop_record['load_duplicate'])
                self.assertFalse(drop_record['restoration_attempted'])
                self.assertFalse(drop_record['restoration_performed'])
                self.assertFalse(drop_record['original_candidate_restored'])
                self.assertEqual(drop_record['restoration_candidate_k'],
                                 expected_k)
                _assert_same_batch(
                    self, drop,
                    _v1_decoder('MultiScale_LoadAware', fx, k))

                gated = _p2('Gated_AdaptiveBudget', fx, k,
                            force_gate=True)
                _assert_first_batch(self, gated, fx[0])

    def test_gated_force_off_matches_multiscale_for_all_k(self):
        _numpy()
        fx = _fixture(1, 10)
        for method in ('Gated_Restore', 'Gated_DropDuplicate',
                       'Gated_AdaptiveBudget'):
            for k in (0, 1, 2, 6, 7, 8, 10):
                with self.subTest(method=method, k=k):
                    decoder = _p2(method, fx, k, force_gate=False)
                    record = _assert_first_batch(self, decoder, fx[0])
                    self.assertFalse(record['gate_enabled'])
                    self.assertFalse(record['load_duplicate'])
                    self.assertFalse(record['restoration_attempted'])
                    self.assertIsNone(record['restoration_candidate_k'])
                    _assert_same_batch(
                        self, decoder, _v1_decoder('MultiScale', fx, k))

    def test_retruncated_restore_is_deduped(self):
        _numpy()
        fx = _fixture(1, 6)  # k=5: restore k+2 truncates to the present prefix 6
        for method in ('Always_Restore', 'Gated_AdaptiveBudget'):
            with self.subTest(method=method):
                decoder = _p2(method, fx, 5, force_gate=True)
                record = _assert_first_batch(self, decoder, fx[0])
                self.assertTrue(record['load_duplicate'])
                self.assertTrue(record['restoration_attempted'])
                self.assertFalse(record['restoration_performed'])
                self.assertFalse(record['original_candidate_restored'])
                self.assertEqual(record['restoration_candidate_k'], 6)
                self.assertEqual(record['first_counts'], [0, 4, 5, 6])
                _assert_same_batch(
                    self, decoder,
                    _p11_decoder('MultiScale_LoadAware', fx, 5))

    def test_same_headcount_different_mask_is_not_duplicate(self):
        _numpy()
        fx = _fixture(2, 5, q=np.array([0., 100.]))
        for method in ('Always_Restore', 'Always_DropDuplicate',
                       'Gated_AdaptiveBudget'):
            with self.subTest(method=method):
                decoder = _p2(method, fx, 6, force_gate=True)
                record = _assert_first_batch(self, decoder, fx[0])
                self.assertFalse(record['load_duplicate'])
                self.assertTrue(record['load_unique'])
                self.assertFalse(record['restoration_attempted'])
                self.assertFalse(record['restoration_performed'])
                self.assertFalse(record['original_candidate_restored'])
                self.assertIsNone(record['restoration_candidate_k'])
                self.assertEqual(record['first_counts'], [0, 5, 6, 7, 6])
                load = decoder.first_batch()[record['load_index']]
                self.assertNotEqual(
                    np.asarray(load).tobytes(),
                    np.asarray(fx[0].prefix(6)).tobytes())
                expected = ('multi' if method == 'Always_Restore' else 'v1')
                _assert_same_batch(
                    self, decoder,
                    _p11_decoder('MultiScale_LoadAware', fx, 6)
                    if expected == 'multi'
                    else _v1_decoder('MultiScale_LoadAware', fx, 6))

    def test_last_station_max_pressure_and_smallest_tie(self):
        np = _numpy()
        local = np.zeros((3, 3), dtype=int)
        workload = np.full((3, 3), 6e6)
        scores = np.arange(9, 0, -1, dtype=float).reshape(3, 3)

        fx = _fixture(3, 3, workload=workload, local=local, scores=scores,
                      q=np.array([0., 0., 9e6]))
        decoder = _p2('Always_Restore', fx, 4)
        record = _assert_first_batch(self, decoder, fx[0])
        self.assertEqual(record['station_demand_bits'], [18e6, 18e6, 18e6])
        self.assertEqual(record['pressure_bits'], [18e6, 18e6, 27e6])
        self.assertEqual(record['priority_station'], 2)
        self.assertEqual(record['load_station'], 2)
        self.assertTrue(record['load_unique'])
        load = decoder.first_batch()[record['load_index']]
        self.assertEqual(
            set(np.flatnonzero(np.asarray(load).ravel() == 0).tolist()),
            {0, 6, 7, 8})
        _assert_same_batch(self, decoder,
                           _p11_decoder('MultiScale_LoadAware', fx, 4))

        # Production Q_bs may be (stations, users): only row sums matter.
        q_matrix = np.zeros((3, 3))
        q_matrix[2, :] = 3e6
        matrix = _fixture(3, 3, workload=workload, local=local, scores=scores,
                          q=q_matrix)
        matrix_decoder = _p2('Always_Restore', matrix, 4)
        self.assertEqual(matrix_decoder.phase1_record()['pressure_bits'],
                         [18e6, 18e6, 27e6])
        self.assertEqual(matrix_decoder.phase1_record()['priority_station'], 2)

        for q, expected in (([9e6, 9e6, 0.], 0), ([0., 9e6, 9e6], 1)):
            tie = _fixture(3, 3, workload=workload, local=local,
                           scores=scores, q=np.asarray(q))
            tied = _p2('Always_Restore', tie, 4)
            self.assertEqual(tied.phase1_record()['priority_station'],
                             expected)

    def test_forced_routes_and_unavailable_links(self):
        np = _numpy()
        workload = np.array([[5., 6., 7., 0., 3.],
                             [2., 3., 0., 4., 0.]])
        local = np.array([[1, 0, 0, 0, 0],
                          [1, 1, 0, 0, 0]])
        scores = np.array([[9., 8., 7., 1., 0.],
                           [0., 0., 0., 8.5, 0.]])
        bs_ok = np.array([[1, 1, 0, 1, 1],
                          [1, 1, 0, 1, 1]], dtype=bool)
        sat_ok = np.ones((2, 5), dtype=bool)
        fx = _fixture(2, 5, workload=workload, local=local, scores=scores,
                      bs_ok=bs_ok, sat_ok=sat_ok, q=np.array([1., 5.]))
        decoder = _p2('Always_Restore', fx, 3)
        record = _assert_first_batch(self, decoder, fx[0])
        self.assertEqual(record['mandatory'], 1)
        # Demand ignores the unavailable satellite/BS links; pressure then adds
        # the pre-frame queue.
        self.assertEqual(record['station_demand_bits'], [16., 4.])
        self.assertEqual(record['pressure_bits'], [17., 9.])
        self.assertTrue(record['load_unique'])
        self.assertEqual(record['first_counts'], [0, 1, 2, 3, 2])
        load = decoder.first_batch()[record['load_index']]
        self.assertEqual(
            set(np.flatnonzero(
                fx[0].optional.ravel() & (np.asarray(load).ravel() == 0))
                .tolist()),
            {1, 4})
        fixed = ~fx[0].optional
        for mask in decoder.first_batch():
            self.assertTrue(np.array_equal(
                np.asarray(mask)[fixed], fx[0].prefix(0)[fixed]))
        _assert_same_batch(self, decoder,
                           _p11_decoder('MultiScale_LoadAware', fx, 3))

        blocked_sat = sat_ok.copy()
        blocked_sat[0, 1] = False
        blocked = _fixture(2, 5, workload=workload, local=local,
                           scores=scores, bs_ok=bs_ok, sat_ok=blocked_sat,
                           q=np.array([1., 5.]))
        self.assertFalse(bool(blocked[0].optional[0, 1]))
        blocked_decoder = _p2('Always_Restore', blocked, 3)
        _assert_first_batch(self, blocked_decoder, blocked[0])
        for mask in blocked_decoder.first_batch():
            self.assertEqual(int(np.asarray(mask)[0, 1]), 1)
        _assert_same_batch(
            self, blocked_decoder,
            _p11_decoder('MultiScale_LoadAware', blocked, 3))

    def test_first_round_budget_and_actual_restoration(self):
        _numpy()
        fx = _fixture(1, 10)
        for k in (6, 8):
            for budget in (1, 2, 3, 4, 5, 16):
                with self.subTest(k=k, budget=budget):
                    decoder = _p2('Always_Restore', fx, k, budget=budget)
                    record = _assert_first_batch(
                        self, decoder, fx[0], budget=budget)
                    self.assertEqual(record['budget'], budget)
                    self.assertLessEqual(record['first_total'], 5)
                    self.assertLessEqual(record['first_total'], budget)
                    _assert_same_batch(
                        self, decoder,
                        _p11_decoder('MultiScale_LoadAware', fx, k,
                                     budget=budget))

        # Budget 4 keeps the first four restored slots: prefix 6 replaces the
        # forecast prefix 8, so the restored original candidate is really new.
        decoder = _p2('Always_Restore', fx, 8, budget=4)
        record = _assert_first_batch(self, decoder, fx[0], budget=4)
        self.assertEqual(record['first_counts'], [0, 2, 4, 6])
        self.assertTrue(record['restoration_performed'])
        self.assertTrue(record['original_candidate_restored'])
        self.assertEqual(record['restoration_candidate_k'], 6)


class AdaptiveTests(unittest.TestCase):
    def test_no_history_is_cold_start_with_no_estimate(self):
        _numpy()
        fx = _fixture(1, 10)
        decoder = _p2('Gated_AdaptiveBudget', fx, 4, force_gate=True)
        record = _assert_first_batch(self, decoder, fx[0])
        self.assertEqual(list(record['previous_prediction_errors']), [])
        self.assertEqual(record['error_history_length'], 0)
        self.assertIsNone(record['historical_median_bias'])
        self.assertIsNone(record['estimated_optional_k'])
        self.assertTrue(record['restoration_attempted'])
        self.assertTrue(record['restoration_performed'])
        self.assertEqual(record['first_counts'], [0, 3, 4, 5, 6])
        _assert_same_batch(
            self, decoder,
            _p11_decoder('MultiScale_LoadAware', fx, 4))

    def test_fewer_than_four_valid_errors_use_cold_start_restore(self):
        phase2 = _phase2()
        _numpy()
        fx = _fixture(1, 10)
        history = phase2.History()
        _seed_errors(history, [0, 0, 0])
        decoder = _p2('Gated_AdaptiveBudget', fx, 4, history=history,
                      force_gate=True)
        record = _assert_first_batch(self, decoder, fx[0])
        self.assertEqual(record['error_history_length'], 3)
        self.assertAlmostEqual(record['historical_median_bias'], 0.)
        self.assertAlmostEqual(record['estimated_optional_k'], 4.)
        # The strict equal-distance rule would drop, but cold start restores.
        self.assertTrue(record['restoration_performed'])
        self.assertEqual(record['first_counts'], [0, 3, 4, 5, 6])

    def test_strictly_better_and_equal_coverage_distance(self):
        phase2 = _phase2()
        _numpy()
        fx = _fixture(1, 10)

        equal_history = phase2.History()
        _seed_errors(equal_history, [0, 0, 0, 0])
        equal = _p2('Gated_AdaptiveBudget', fx, 4,
                    history=equal_history, force_gate=True)
        record = _assert_first_batch(self, equal, fx[0])
        self.assertAlmostEqual(record['estimated_optional_k'], 4.)
        self.assertAlmostEqual(record['coverage_distance_before'], 0.)
        self.assertAlmostEqual(record['coverage_distance_after'], 0.)
        self.assertTrue(record['restoration_attempted'])
        self.assertFalse(record['restoration_performed'])
        self.assertFalse(record['original_candidate_restored'])
        self.assertEqual(record['restoration_candidate_k'], 6)
        self.assertEqual(record['first_counts'], [0, 3, 4, 5])
        _assert_same_batch(
            self, equal, _v1_decoder('MultiScale_LoadAware', fx, 4))

        better_history = phase2.History()
        _seed_errors(better_history, [4, 4, 4, 4])
        better = _p2('Gated_AdaptiveBudget', fx, 4,
                     history=better_history, force_gate=True)
        record = _assert_first_batch(self, better, fx[0])
        self.assertAlmostEqual(record['estimated_optional_k'], 8.)
        self.assertAlmostEqual(record['coverage_distance_before'], 3.)
        self.assertAlmostEqual(record['coverage_distance_after'], 2.)
        self.assertTrue(record['restoration_performed'])
        self.assertEqual(record['first_counts'], [0, 3, 4, 5, 6])
        _assert_same_batch(
            self, better,
            _p11_decoder('MultiScale_LoadAware', fx, 4))

        # k >= 7 restores 6 and can still strictly improve coverage.
        wide_history = phase2.History()
        _seed_errors(wide_history, [-2, -2, -2, -2], forecast_k=8)
        wide = _p2('Gated_AdaptiveBudget', fx, 8,
                   history=wide_history, force_gate=True)
        record = _assert_first_batch(self, wide, fx[0])
        self.assertAlmostEqual(record['estimated_optional_k'], 6.)
        self.assertAlmostEqual(record['coverage_distance_before'], 2.)
        self.assertAlmostEqual(record['coverage_distance_after'], 0.)
        self.assertTrue(record['restoration_performed'])
        self.assertEqual(record['restoration_candidate_k'], 6)
        self.assertEqual(record['first_counts'], [0, 2, 4, 6, 8])

    def test_half_integer_median_bias_and_estimate(self):
        phase2 = _phase2()
        _numpy()
        fx = _fixture(1, 10)
        history = phase2.History()
        _seed_errors(history, [2, 3, 2, 3])
        decoder = _p2('Gated_AdaptiveBudget', fx, 4, history=history,
                      force_gate=True)
        record = _assert_first_batch(self, decoder, fx[0])
        self.assertAlmostEqual(record['historical_median_bias'], 2.5)
        self.assertAlmostEqual(record['estimated_optional_k'], 6.5)
        self.assertAlmostEqual(record['coverage_distance_before'], 1.5)
        self.assertAlmostEqual(record['coverage_distance_after'], .5)
        self.assertTrue(record['restoration_performed'])
        self.assertEqual(record['first_counts'], [0, 3, 4, 5, 6])

    def test_error_filtering_uses_only_verified_positive_n(self):
        phase2 = _phase2()
        _numpy()
        fx = _fixture(1, 10)
        history = phase2.History()
        _seed_errors(history, [2, 2, 2, 2])
        history.commit([10], 4, 104, 0, True)       # N == 0: ignored
        history.commit([10], 4, 104, 10, False)     # not true-DPP: ignored
        decoder = _p2('Gated_AdaptiveBudget', fx, 4, history=history,
                      force_gate=True)
        record = _assert_first_batch(self, decoder, fx[0])
        self.assertEqual(list(record['previous_prediction_errors']),
                         [2, 2, 2, 2])
        self.assertEqual(record['error_history_length'], 4)
        self.assertAlmostEqual(record['historical_median_bias'], 2.)
        self.assertAlmostEqual(record['estimated_optional_k'], 6.)

    def test_error_history_keeps_only_the_last_eight(self):
        phase2 = _phase2()
        _numpy()
        fx = _fixture(1, 10)
        history = phase2.History()
        _seed_errors(history, [10] * 8)
        _seed_errors(history, [2] * 8)
        decoder = _p2('Gated_AdaptiveBudget', fx, 4, history=history,
                      force_gate=True)
        record = _assert_first_batch(self, decoder, fx[0])
        self.assertEqual(list(record['previous_prediction_errors']), [2] * 8)
        self.assertEqual(record['error_history_length'], 8)
        self.assertAlmostEqual(record['historical_median_bias'], 2.)
        self.assertAlmostEqual(record['estimated_optional_k'], 6.)
        self.assertTrue(record['restoration_performed'])

    def test_adaptive_r_candidate_is_duplicate_and_clipped(self):
        phase2 = _phase2()
        _numpy()
        fx = _fixture(1, 6)
        history = phase2.History()
        _seed_errors(history, [5, 5, 5, 5], forecast_k=5, n=6)
        decoder = _p2('Gated_AdaptiveBudget', fx, 5, history=history,
                      force_gate=True)
        record = _assert_first_batch(self, decoder, fx[0])
        self.assertAlmostEqual(record['estimated_optional_k'], 6.)
        self.assertAlmostEqual(record['coverage_distance_before'], 0.)
        self.assertAlmostEqual(record['coverage_distance_after'], 0.)
        self.assertEqual(record['restoration_candidate_k'], 6)
        self.assertTrue(record['restoration_attempted'])
        self.assertFalse(record['restoration_performed'])
        self.assertFalse(record['original_candidate_restored'])
        self.assertEqual(record['first_counts'], [0, 4, 5, 6])

    def test_gate_off_frames_still_feed_error_history(self):
        np = _numpy()
        phase2 = _phase2()
        fx = _fixture(2, 5)  # equal demand on both stations: gate stays off
        history = phase2.History()
        _seed_errors(history, [4, 4, 4, 4], demand=(10., 10.))
        decoder = _p2('Gated_AdaptiveBudget', fx, 4, history=history)
        record = _assert_first_batch(self, decoder, fx[0])
        self.assertFalse(record['gate_enabled'])
        self.assertEqual(list(record['previous_prediction_errors']),
                         [4, 4, 4, 4])
        self.assertAlmostEqual(record['historical_median_bias'], 4.)
        _assert_same_batch(self, decoder, _v1_decoder('MultiScale', fx, 4))

        # The "Always" arm ignores the gate but uses the same error history.
        always = _p2('Always_AdaptiveBudget', fx, 4, history=history)
        always_record = _assert_first_batch(self, always, fx[0])
        self.assertTrue(always_record['gate_enabled'])
        self.assertTrue(always_record['restoration_performed'])
        _assert_same_batch(
            self, always, _p11_decoder('MultiScale_LoadAware', fx, 4))

    def test_histories_are_independent(self):
        phase2 = _phase2()
        _numpy()
        fx = _fixture(1, 10)
        better = phase2.History()
        equal = phase2.History()
        _seed_errors(better, [4, 4, 4, 4])
        _seed_errors(equal, [0, 0, 0, 0])

        first = _p2('Gated_AdaptiveBudget', fx, 4, history=better,
                    force_gate=True)
        second = _p2('Gated_AdaptiveBudget', fx, 4, history=equal,
                     force_gate=True)
        self.assertAlmostEqual(
            first.phase1_record()['historical_median_bias'], 4.)
        self.assertAlmostEqual(
            second.phase1_record()['historical_median_bias'], 0.)
        self.assertTrue(first.phase1_record()['restoration_performed'])
        self.assertFalse(second.phase1_record()['restoration_performed'])

        better.commit([10], 4, 100, 10, True)
        self.assertEqual(second.phase1_record()['error_history_length'], 4)
        self.assertAlmostEqual(
            second.phase1_record()['historical_median_bias'], 0.)

    def test_future_commit_does_not_change_the_current_decision(self):
        phase2 = _phase2()
        _numpy()
        fx = _fixture(1, 10)
        history = phase2.History()
        _seed_errors(history, [0, 0, 0, 0])
        decoder = _p2('Gated_AdaptiveBudget', fx, 4, history=history,
                      force_gate=True)
        before = decoder.phase1_record()
        masks = _keys(decoder.first_batch())
        self.assertFalse(before['restoration_performed'])

        # Results become visible only through an explicit later commit.
        _seed_errors(history, [10, 10, 10, 10])
        self.assertEqual(_keys(decoder.first_batch()), masks)
        after = decoder.phase1_record()
        self.assertEqual(list(after['previous_prediction_errors']),
                         [0, 0, 0, 0])
        self.assertFalse(after['restoration_performed'])

        later = _p2('Gated_AdaptiveBudget', fx, 4, history=history,
                    force_gate=True)
        later_record = later.phase1_record()
        self.assertAlmostEqual(later_record['historical_median_bias'], 5.)
        self.assertAlmostEqual(later_record['estimated_optional_k'], 9.)
        self.assertTrue(later_record['restoration_performed'])


if __name__ == '__main__':
    unittest.main()
