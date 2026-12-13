"""Red-light contract tests for the Phase 1.1 candidate ablation.

The implementation modules are deliberately absent while this file is written.
Everything is imported lazily so the missing ``analysis.phase11_search`` and
``analysis.phase11_metrics`` show up as individual red tests rather than one
collection error.  These tests only read the sealed old archive; they never
write results, production defaults, algorithms, neighbourhoods, physics,
weights or archives.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

try:  # keep the module importable in a bare worker
    import numpy as np
except ImportError:  # pragma: no cover - the formal environment has numpy
    np = None

PROJECT = Path(__file__).resolve().parents[1]
OLD = PROJECT / ('results/v2_physical_scaling_20261205/'
                 'phase1_candidate_ablation_5seed')
OLD_SCIENCE_SHA256 = ('cd9298372eda0303facb156679cfb37c31df80446993d1d9f151aecb'
                      '8ba82477')

CORE_METHODS = ('Baseline', 'MultiScale', 'LoadAware', 'MultiScale_LoadAware')
# The two "DropDuplicate" labels are only historical lookback aliases for the
# old archive's original method names.  They are not decoder treatments and
# must never be passed to the new decoder or added to phase11.METHODS.


def _phase11():
    return importlib.import_module('analysis.phase11_search')


def _metrics():
    return importlib.import_module('analysis.phase11_metrics')


def _numpy():
    if np is None:
        raise unittest.SkipTest('numpy is required for candidate fixtures')
    return np


def _decoder(method, k, *, module=None, stations=3, users=10, mandatory=0,
             forecast=None, budget=16, q=None, scores=None, local=None,
             workload=None, bs_ok=None, sat_ok=None):
    """Build the accepted TopKDecoder and one Phase 1/1.1 decoder."""
    module = _phase11() if module is None else module
    np = _numpy()
    shape = (stations, users)
    local = np.zeros(shape, dtype=int) if local is None else np.asarray(local)
    workload = (np.full(shape, 6e6) if workload is None
                else np.asarray(workload, dtype=float))
    if scores is None:
        scores = np.arange(stations * users, 0, -1, dtype=float).reshape(shape)
    scores = np.asarray(scores, dtype=float)
    q = np.zeros(stations, dtype=float) if q is None else np.asarray(q, dtype=float)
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
    total_forecast = mandatory + k if forecast is None else forecast
    decoder = module.Phase1HybridSearchDecoder(
        method, topk, total_forecast, budget=budget,
        env=SimpleNamespace(Q_bs=q), workload=workload, local=local)
    return decoder, topk


def _mask_keys(masks):
    np = _numpy()
    return [np.asarray(mask, dtype=np.uint8).tobytes() for mask in masks]


def _assert_first_batch(test, decoder, topk):
    masks = decoder.first_batch()
    keys = _mask_keys(masks)
    test.assertLessEqual(len(masks), 5)
    test.assertEqual(len(set(keys)), len(masks))
    for mask in masks:
        test.assertTrue(topk.is_legal(mask))


def _window(windows, *needles, exact=None):
    if exact is not None:
        for name, start, stop in windows:
            if name == exact:
                return start, stop
    for name, start, stop in windows:
        if all(needle in name for needle in needles):
            return start, stop
    raise AssertionError('missing window %r in %r' % (needles or exact, windows))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _old_chunk(method):
    path = OLD / 'chunks' / 'S3' / 'seed42' / (method + '.json')
    document = json.loads(path.read_text(encoding='utf-8'))
    return document['records']


class ContractTests(unittest.TestCase):
    def test_method_matrix_and_treatment_scope(self):
        phase11 = _phase11()
        # The new module has exactly the same four treatments as the old one.
        # DropDuplicate is only a historical lookback label, not a decoder API.
        self.assertEqual(tuple(phase11.METHODS), CORE_METHODS)
        self.assertNotIn('LoadAware_DropDuplicate', phase11.METHODS)
        self.assertNotIn('MultiScale_LoadAware_DropDuplicate', phase11.METHODS)

        from analysis import v2_hybrid_search as hybrid
        original = hybrid.Milestone2Agent._hybrid_search
        with phase11.treatment('LoadAware'):
            self.assertIsNot(hybrid.Milestone2Agent._hybrid_search, original)
            with self.assertRaisesRegex(RuntimeError, 'already active'):
                with phase11.treatment('MultiScale'):
                    pass
        self.assertIs(hybrid.Milestone2Agent._hybrid_search, original)

        with self.assertRaises(ValueError):
            with phase11.treatment('NotAMethod'):
                pass
        with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
            with phase11.treatment('LoadAware'):
                raise RuntimeError('fixture failure')
        self.assertIs(hybrid.Milestone2Agent._hybrid_search, original)


class CandidateRestorationTests(unittest.TestCase):
    def test_duplicate_load_restores_baseline_or_multiscale_order(self):
        q = [100., 0.]
        available = 10
        for k in (0, 1, 2, 6, 7, 8, 10):
            baseline, _ = _decoder('Baseline', k, stations=2, users=5, q=q)
            multiscale, _ = _decoder('MultiScale', k, stations=2, users=5, q=q)
            for method in ('LoadAware', 'MultiScale_LoadAware'):
                with self.subTest(method=method, k=k):
                    decoder, topk = _decoder(
                        method, k, stations=2, users=5, q=q)
                    record = decoder.phase1_record()
                    self.assertTrue(record['load_duplicate'])
                    self.assertFalse(record['load_unique'])
                    self.assertIsNone(record['load_index'])
                    self.assertEqual(record['first_counts'],
                                     [topk.optional_count(mask)
                                      for mask in decoder.first_batch()])
                    expected = (baseline if method == 'LoadAware' or k < 7
                                else multiscale)
                    self.assertEqual(_mask_keys(decoder.first_batch()),
                                     _mask_keys(expected.first_batch()))
                    if method == 'MultiScale_LoadAware' and k >= 7:
                        expected_restored, restored = True, 6
                    elif k + 2 <= available:
                        expected_restored, restored = True, k + 2
                    else:
                        # The restoration slot is truncated to a mask that is
                        # already present.  The truncated k is still published,
                        # but no new candidate is added.
                        expected_restored = False
                        restored = (6 if method == 'MultiScale_LoadAware' and k >= 7
                                    else min(available, k + 2))
                    if expected_restored:
                        self.assertTrue(record['restore_attempted'])
                        self.assertTrue(record['original_candidate_restored'])
                        self.assertEqual(record['restored_candidate_k'], restored)
                    else:
                        self.assertTrue(record['restore_attempted'])
                        self.assertFalse(record['original_candidate_restored'])
                        self.assertIsNone(record['restored_candidate_index'])
                        self.assertEqual(record['restored_candidate_k'], restored)
                    _assert_first_batch(self, decoder, topk)

    def test_explicit_n10_k8_and_multiscale_k10(self):
        q = [100., 0.]
        decoder, topk = _decoder('LoadAware', 8, stations=2, users=5, q=q)
        record = decoder.phase1_record()
        self.assertEqual(record['first_counts'], [0, 7, 8, 9, 10])
        self.assertEqual(record['first_kinds'], ['prefix'] * 5)
        self.assertEqual(record['restored_candidate_k'], 10)
        self.assertTrue(record['restore_attempted'])
        self.assertTrue(record['original_candidate_restored'])
        self.assertTrue(record['load_duplicate'])
        self.assertFalse(record['load_unique'])
        _assert_first_batch(self, decoder, topk)

        decoder, topk = _decoder(
            'MultiScale_LoadAware', 10, stations=2, users=5, q=q)
        record = decoder.phase1_record()
        self.assertEqual(record['first_counts'], [0, 2, 4, 6, 10])
        self.assertEqual(record['first_kinds'], ['prefix'] * 5)
        self.assertEqual(record['restored_candidate_k'], 6)
        self.assertTrue(record['restore_attempted'])
        self.assertTrue(record['original_candidate_restored'])
        self.assertTrue(record['load_duplicate'])
        self.assertFalse(record['load_unique'])
        _assert_first_batch(self, decoder, topk)

    def test_truncated_restoration_is_deduped_too(self):
        # N=9: the restored Baseline k+2 slot truncates to prefix(9), which is
        # already present, so it is dropped by the same stable deduplication.
        for k, expected in ((8, [0, 7, 8, 9]), (9, [0, 8, 9])):
            with self.subTest(k=k):
                decoder, topk = _decoder(
                    'LoadAware', k, stations=1, users=9, q=[100.])
                record = decoder.phase1_record()
                self.assertEqual(record['first_counts'], expected)
                self.assertTrue(record['load_duplicate'])
                self.assertFalse(record['load_unique'])
                # The restoration candidate truncates to prefix(9), which is
                # already in the batch; the attempt adds nothing, but the
                # truncated restoration k is still published.
                self.assertTrue(record['restore_attempted'])
                self.assertFalse(record['original_candidate_restored'])
                self.assertIsNone(record['restored_candidate_index'])
                self.assertEqual(record['restored_candidate_k'], min(9, k + 2))
                _assert_first_batch(self, decoder, topk)

    def test_same_headcount_different_mask_is_not_a_duplicate(self):
        q = [0., 100.]
        cases = (
            ('LoadAware', 6, [0, 5, 6, 7, 6], {0, 5, 6, 7, 8, 9}),
            ('MultiScale_LoadAware', 6, [0, 5, 6, 7, 6],
             {0, 5, 6, 7, 8, 9}),
            ('LoadAware', 8, [0, 7, 8, 9, 8], {0, 1, 2, 5, 6, 7, 8, 9}),
            ('MultiScale_LoadAware', 8, [0, 2, 4, 8, 8],
             {0, 1, 2, 5, 6, 7, 8, 9}),
        )
        for method, k, counts, selected in cases:
            with self.subTest(method=method, k=k):
                decoder, topk = _decoder(
                    method, k, stations=2, users=5, q=q)
                record = decoder.phase1_record()
                self.assertFalse(record['load_duplicate'])
                self.assertFalse(record['original_candidate_restored'])
                self.assertIsNone(record['restored_candidate_k'])
                self.assertTrue(record['load_unique'])
                self.assertEqual(record['first_counts'], counts)
                self.assertEqual(record['first_kinds'],
                                 ['prefix'] * 4 + ['load'])
                self.assertEqual(record['load_index'], 4)
                load = decoder.first_batch()[4]
                self.assertNotEqual(
                    np.asarray(load).tobytes(),
                    np.asarray(topk.prefix(k)).tobytes())
                self.assertEqual(
                    set(np.flatnonzero(np.asarray(load).ravel() == 0).tolist()),
                    selected)
                _assert_first_batch(self, decoder, topk)

    def test_budget_truncates_restoration_but_not_the_budget(self):
        q = [100., 0.]
        decoder, topk = _decoder(
            'LoadAware', 8, stations=2, users=5, q=q, budget=4)
        record = decoder.phase1_record()
        self.assertEqual(record['first_counts'], [0, 7, 8, 9])
        self.assertEqual(record['first_total'], 4)
        self.assertEqual(record['budget'], 4)
        self.assertFalse(record['load_unique'])
        # Restoration was attempted but the four-slot budget was already full.
        # The truncated restoration k is still published, with no new slot.
        self.assertTrue(record['restore_attempted'])
        self.assertFalse(record['original_candidate_restored'])
        self.assertIsNone(record['restored_candidate_index'])
        self.assertEqual(record['restored_candidate_k'], 10)
        _assert_first_batch(self, decoder, topk)

        decoder, topk = _decoder(
            'LoadAware', 8, stations=2, users=5, q=q, budget=16)
        record = decoder.phase1_record()
        self.assertEqual(record['budget'], 16)
        self.assertEqual(record['first_total'], 5)
        self.assertLessEqual(record['first_total'], record['budget'])
        self.assertEqual(record['first_counts'], [0, 7, 8, 9, 10])
        self.assertTrue(record['original_candidate_restored'])
        self.assertEqual(record['restored_candidate_k'], 10)
        self.assertTrue(record['restore_attempted'])
        _assert_first_batch(self, decoder, topk)

    def test_full_16_budget_keeps_the_restored_original_slots(self):
        q = [100., 0.]
        cases = (
            ('LoadAware', 8, [0, 7, 8, 9, 10], 10),
            ('MultiScale_LoadAware', 10, [0, 2, 4, 6, 10], 6),
        )
        for method, k, counts, restored in cases:
            with self.subTest(method=method, k=k):
                decoder, topk = _decoder(
                    method, k, stations=2, users=5, q=q, budget=16)
                record = decoder.phase1_record()
                self.assertEqual(record['budget'], 16)
                self.assertEqual(record['first_total'], len(counts))
                self.assertEqual(record['first_total'], len(decoder.first_batch()))
                self.assertLessEqual(record['first_total'], 16)
                self.assertEqual(record['first_counts'], counts)
                self.assertEqual(record['first_kinds'], ['prefix'] * len(counts))
                self.assertTrue(record['restore_attempted'])
                self.assertTrue(record['original_candidate_restored'])
                self.assertEqual(record['restored_candidate_k'], restored)
                _assert_first_batch(self, decoder, topk)

    def test_half_integer_forecast_and_mandatory_routes(self):
        for forecast, expected_k in ((7.5, 6), (6.5, 4), (5.49, 3)):
            with self.subTest(forecast=forecast):
                baseline, _ = _decoder(
                    'Baseline', 0, stations=3, users=10, mandatory=2,
                    forecast=forecast)
                decoder, topk = _decoder(
                    'LoadAware', 0, stations=3, users=10, mandatory=2,
                    forecast=forecast)
                self.assertEqual(decoder.mandatory, 2)
                self.assertEqual(decoder.forecast_optional_k, expected_k)
                self.assertEqual(int(np.count_nonzero(topk.forced_leo)), 2)
                record = decoder.phase1_record()
                self.assertTrue(record['load_duplicate'])
                self.assertEqual(_mask_keys(decoder.first_batch()),
                                 _mask_keys(baseline.first_batch()))
                _assert_first_batch(self, decoder, topk)

    def test_n_zero_all_local_keeps_only_the_empty_prefix(self):
        _phase11()
        np = _numpy()
        for method in CORE_METHODS:
            with self.subTest(method=method):
                decoder, topk = _decoder(
                    method, 0, stations=2, users=4,
                    local=np.ones((2, 4), dtype=int),
                    workload=np.ones((2, 4), dtype=float),
                    scores=np.zeros((2, 4), dtype=float))
                record = decoder.phase1_record()
                self.assertEqual(record['first_counts'], [0])
                self.assertEqual(record['first_kinds'], ['prefix'])
                self.assertFalse(record['load_unique'])
                self.assertIsNone(record['load_index'])
                _assert_first_batch(self, decoder, topk)

    def test_last_station_max_pressure_and_smallest_tie(self):
        _phase11()
        np = _numpy()
        local = np.zeros((3, 3), dtype=int)
        workload = np.full((3, 3), 6e6)
        scores = np.arange(9, 0, -1, dtype=float).reshape(3, 3)

        decoder, topk = _decoder(
            'LoadAware', 4, stations=3, users=3, local=local,
            workload=workload, scores=scores, q=[0., 0., 9e6])
        record = decoder.phase1_record()
        self.assertEqual(record['pressure_bits'], [18e6, 18e6, 27e6])
        self.assertEqual(record['priority_station'], 2)
        self.assertEqual(record['load_station'], 2)
        self.assertTrue(record['load_unique'])
        load = decoder.first_batch()[record['load_index']]
        self.assertEqual(
            set(np.flatnonzero(np.asarray(load).ravel() == 0).tolist()),
            {0, 6, 7, 8})
        _assert_first_batch(self, decoder, topk)

        # Production Q_bs is (stations, users): only the row sums matter.
        q_matrix = np.zeros((3, 3))
        q_matrix[2, 0] = 9e6
        matrix_decoder, _ = _decoder(
            'LoadAware', 4, stations=3, users=3, local=local,
            workload=workload, scores=scores, q=q_matrix)
        self.assertEqual(matrix_decoder.phase1_record()['pressure_bits'],
                         [18e6, 18e6, 27e6])

        for q, expected in (([9e6, 9e6, 0.], 0), ([0., 9e6, 9e6], 1)):
            tie, _ = _decoder(
                'LoadAware', 4, stations=3, users=3, local=local,
                workload=workload, scores=scores, q=q)
            self.assertEqual(tie.phase1_record()['priority_station'], expected)

    def test_forced_routes_local_and_zero_workload_pressure(self):
        _phase11()
        np = _numpy()
        workload = np.array([[5., 6., 7., 0., 3.],
                             [2., 3., 0., 4., 0.]])
        local = np.array([[1, 0, 0, 0, 0],
                          [1, 1, 0, 0, 0]])
        scores = np.array([[9., 8., 7., 1., 0.],
                           [0., 0., 0., 8.5, 0.]])
        bs_ok = np.array([[1, 1, 0, 1, 1],
                          [1, 1, 0, 1, 1]], dtype=bool)
        sat_ok = np.array([[1, 1, 1, 1, 1],
                           [1, 1, 1, 1, 1]], dtype=bool)
        decoder, topk = _decoder(
            'LoadAware', 2, stations=2, users=5, local=local,
            workload=workload, scores=scores, bs_ok=bs_ok, sat_ok=sat_ok,
            q=[1., 5.], forecast=3)
        record = decoder.phase1_record()
        self.assertEqual(record['pressure_bits'], [17., 9.])
        self.assertEqual(record['priority_station'], 0)
        self.assertTrue(np.array_equal(
            topk.forced_leo,
            np.array([[False, False, True, False, False],
                      [False, False, False, False, False]])))
        self.assertTrue(record['load_unique'])
        self.assertEqual(record['first_counts'], [0, 1, 2, 3, 2])
        self.assertEqual(record['first_kinds'], ['prefix'] * 4 + ['load'])
        load = decoder.first_batch()[record['load_index']]
        # {1, 4} is an assertion about optional bits only.  Local users and the
        # forced-satellite user are fixed bits, not optional selections.
        self.assertEqual(
            set(np.flatnonzero(
                topk.optional.ravel() & (np.asarray(load).ravel() == 0)).tolist()),
            {1, 4})
        _assert_first_batch(self, decoder, topk)
        base = topk.prefix(0)
        self.assertTrue(np.all(np.asarray(load)[local.astype(bool)] == 0))
        self.assertTrue(np.all(np.asarray(load)[topk.forced_leo] == 0))
        for mask in decoder.first_batch():
            fixed = ~topk.optional
            self.assertTrue(np.array_equal(mask[fixed], base[fixed]))
            self.assertFalse(bool(mask[0, 2]))

        # A nonlocal task whose satellite link is unavailable but whose BS
        # link is available is a legal fixed-BS route, not an optional bit.
        blocked_sat = sat_ok.copy()
        blocked_sat[0, 1] = False
        fixed_decoder, fixed_topk = _decoder(
            'LoadAware', 2, stations=2, users=5, local=local,
            workload=workload, scores=scores, bs_ok=bs_ok,
            sat_ok=blocked_sat, q=[1., 5.], forecast=3)
        self.assertFalse(bool(fixed_topk.optional[0, 1]))
        self.assertFalse(bool(fixed_topk.forced_leo[0, 1]))
        fixed_base = fixed_topk.prefix(0)
        self.assertEqual(int(fixed_base[0, 1]), 1)
        fixed_record = fixed_decoder.phase1_record()
        self.assertEqual(fixed_record['pressure_bits'], [17., 9.])
        for mask in fixed_decoder.first_batch():
            self.assertTrue(fixed_topk.is_legal(mask))
            self.assertEqual(int(mask[0, 1]), 1)

    def test_old_implementation_omits_restored_candidates(self):
        phase11 = _phase11()
        old = importlib.import_module('analysis.phase1_candidate_search')
        self.assertEqual(tuple(old.METHODS), CORE_METHODS)
        self.assertEqual(tuple(phase11.METHODS), CORE_METHODS)
        q = [100., 0.]
        for k in (0, 1, 2, 6, 7, 8, 10):
            with self.subTest(k=k):
                old_load, _ = _decoder(
                    'LoadAware', k, module=old, stations=2, users=5, q=q)
                new_load, _ = _decoder(
                    'LoadAware', k, stations=2, users=5, q=q)
                old_ms, _ = _decoder(
                    'MultiScale_LoadAware', k, module=old, stations=2,
                    users=5, q=q)
                new_ms, _ = _decoder(
                    'MultiScale_LoadAware', k, stations=2, users=5, q=q)
                self.assertFalse(old_load.phase1_record()['load_unique'])
                self.assertFalse(old_ms.phase1_record()['load_unique'])
                self.assertLessEqual(
                    len(old_load.first_batch()), len(new_load.first_batch()))
                self.assertLessEqual(
                    len(old_ms.first_batch()), len(new_ms.first_batch()))

        # The DropDuplicate labels only look back at the old archive under its
        # original method names.  They are not new decoder treatments, so this
        # test compares the two repaired methods with the old module directly.

        old_load, _ = _decoder(
            'LoadAware', 8, module=old, stations=2, users=5, q=q)
        new_load, _ = _decoder('LoadAware', 8, stations=2, users=5, q=q)
        self.assertEqual(old_load.phase1_record()['first_counts'], [0, 7, 8, 9])
        self.assertEqual(new_load.phase1_record()['first_counts'],
                         [0, 7, 8, 9, 10])
        self.assertEqual(new_load.phase1_record()['restored_candidate_k'], 10)
        self.assertTrue(new_load.phase1_record()['original_candidate_restored'])
        self.assertNotEqual(old_load.phase1_record()['first_counts'],
                            new_load.phase1_record()['first_counts'])

        old_ms, _ = _decoder(
            'MultiScale_LoadAware', 10, module=old, stations=2, users=5, q=q)
        new_ms, _ = _decoder(
            'MultiScale_LoadAware', 10, stations=2, users=5, q=q)
        self.assertEqual(old_ms.phase1_record()['first_counts'], [0, 2, 4, 10])
        self.assertEqual(new_ms.phase1_record()['first_counts'],
                         [0, 2, 4, 6, 10])
        self.assertEqual(new_ms.phase1_record()['restored_candidate_k'], 6)
        self.assertTrue(new_ms.phase1_record()['original_candidate_restored'])


class StatisticsContractTests(unittest.TestCase):
    def test_old_archive_hash_and_load_rate_denominators(self):
        metrics = _metrics()
        self.assertEqual(_sha256(OLD / 'science.json'), OLD_SCIENCE_SHA256)

        rows = _old_chunk('MultiScale_LoadAware')
        self.assertEqual(len(rows), 128)
        self.assertEqual(len(rows[34:108]), 74)
        rates = metrics.load_rates(rows[34:108])
        self.assertAlmostEqual(float(rates['load_first_win_given_unique']),
                               18. / 58., places=15)
        self.assertAlmostEqual(float(rates['load_selected_given_unique']),
                               6. / 58., places=15)

        for method in ('Baseline', 'MultiScale'):
            with self.subTest(method=method):
                empty = metrics.load_rates(_old_chunk(method)[34:108])
                self.assertIsNone(empty['load_first_win_given_unique'])
                self.assertIsNone(empty['load_selected_given_unique'])

        # Old _search_window_metrics divides wins by every defined load,
        # including proposals whose load mask was a duplicate and hence never
        # had a unique-load first-round outcome.
        report = importlib.import_module('analysis.phase1_candidate_report')
        old = report._search_window_metrics(rows, 34, 108, 'S3')
        old_denominator = sum(
            report._load_flags(row)['first_win'] is not None
            for row in rows[34:108])
        self.assertNotEqual(old_denominator, 58)
        self.assertGreater(old_denominator, 58)
        self.assertAlmostEqual(float(old['load_first_win_given_unique']),
                               18. / old_denominator, places=15)
        self.assertAlmostEqual(float(old['load_selected_given_unique']),
                               6. / old_denominator, places=15)
        self.assertLess(float(old['load_first_win_given_unique']), 18. / 58.)
        self.assertLess(float(old['load_selected_given_unique']), 6. / 58.)

    def test_windows_and_station_key(self):
        metrics = _metrics()
        self.assertIsInstance(metrics.WINDOWS, dict)
        for scenario in ('legacy', 'S1', 'S2', 'S3'):
            self.assertIn(scenario, metrics.WINDOWS)
            windows = metrics.WINDOWS[scenario]
            self.assertIsInstance(windows, tuple)
            horizon = 128 if scenario == 'S3' else 512
            for item in windows:
                self.assertEqual(len(item), 3)
                name, start, stop = item
                self.assertIsInstance(name, str)
                self.assertIsInstance(start, int)
                self.assertIsInstance(stop, int)
                self.assertGreaterEqual(start, 0)
                self.assertLess(start, stop)
                self.assertLessEqual(stop, horizon)

        # S3 has exactly the four frozen single-satellite windows.
        windows = metrics.WINDOWS['S3']
        self.assertEqual(len(windows), 4)
        self.assertEqual({name for name, _, _ in windows},
                         {'pass_window', 'continuous_all',
                          'pass_early', 'pass_late'})
        pass_start, pass_stop = _window(windows, exact='pass_window')
        self.assertEqual((pass_start, pass_stop), (34, 108))
        self.assertEqual(_window(windows, exact='continuous_all'), (0, 128))

        early_start, early_stop = _window(windows, exact='pass_early')
        late_start, late_stop = _window(windows, exact='pass_late')
        self.assertEqual(early_start, pass_start)
        self.assertEqual(late_stop, pass_stop)
        self.assertEqual(early_stop, late_start)
        self.assertGreater(early_stop, early_start)
        self.assertGreater(late_stop, late_start)

        # The 64-frame transition is a long-scenario (legacy/S1/S2) window,
        # not a front window of the 128-frame S3 pass.
        for scenario in ('legacy', 'S1', 'S2'):
            intervals = {(start, stop)
                         for _, start, stop in metrics.WINDOWS[scenario]}
            self.assertIn((64, 128), intervals, scenario)

        # S2 migrates at frames 128, 256 and 384.  Check the first 16 and 32
        # frames after each migration by interval, independent of their names.
        s2_intervals = {(start, stop)
                        for _, start, stop in metrics.WINDOWS['S2']}
        for migration in (128, 256, 384):
            self.assertIn((migration, migration + 16), s2_intervals)
            self.assertIn((migration, migration + 32), s2_intervals)

        row = {'scenario': 'S3', 'seed': 42, 'method': 'LoadAware',
               'window': 'pass_window', 'station': 2, 'metric': 'delay_s'}
        self.assertEqual(metrics.station_key(row),
                         ('S3', 42, 'LoadAware', 'pass_window', 2))
        other = dict(row, metric='energy_j')
        self.assertEqual(metrics.station_key(other), metrics.station_key(row))

    def test_task_delay_right_censoring_does_not_borrow_future_frames(self):
        report = importlib.import_module('analysis.p0_report')
        np = _numpy()
        tau = float(report.TAU)
        self.assertGreater(tau, 0.)

        # Two frames, one BS, two users.  User 0 completes in the first frame;
        # user 1 is still unfinished there and completes after the second.
        rows = [
            {'workload_bits': [[1., 1.]], 'cost_mean_seconds': tau / 5.,
             'backlog_total_mbit': 0., 'bs_node_energy_j': [0.]},
            {'workload_bits': [[0., 0.]], 'cost_mean_seconds': 0.,
             'backlog_total_mbit': 0., 'bs_node_energy_j': [0.]},
        ]
        exact = np.full((2, 1, 2), np.nan)
        exact[0, 0, 0] = tau / 5.          # same-frame completion
        exact[0, 0, 1] = 2. * tau          # completion after the next frame
        raw_residual = np.zeros((2, 1, 2))
        raw_residual[0, 0, 1] = 1.         # unfinished in the first frame

        # Slicing the window at the first frame must censor the unfinished task
        # instead of reading its later completion.
        first = report.measures(rows, exact, raw_residual, 0, 1, False)
        self.assertEqual(first['total_tasks'], 2)
        self.assertEqual(first['completed_tasks'], 1)
        self.assertEqual(first['censored_tasks'], 1)
        self.assertAlmostEqual(float(first['same_frame_completion_rate']), .5)
        self.assertAlmostEqual(float(first['delay_completed_max_s']), tau / 5.)
        self.assertAlmostEqual(float(first['delay_censored_max_s']), tau)

        # Over the complete two-frame window the crossing task is completed.
        full = report.measures(rows, exact, raw_residual, 0, 2, False)
        self.assertEqual(full['total_tasks'], 2)
        self.assertEqual(full['completed_tasks'], 2)
        self.assertEqual(full['censored_tasks'], 0)
        self.assertAlmostEqual(float(full['delay_completed_max_s']), 2. * tau)


if __name__ == '__main__':
    unittest.main()
