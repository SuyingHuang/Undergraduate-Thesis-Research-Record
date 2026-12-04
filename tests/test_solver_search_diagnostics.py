"""Focused regression checks for the static solver/search diagnostic."""
import copy
import csv
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from analysis.run_solver_static_diagnostics import (
    aggregate_native, anytime_rows, main, run,
)
from analysis.search_ablation import canonical_b, local_decisions
from analysis.solver_search_diagnostics import (
    ControlledAgent, HIT_TOL, RecordingBAgent, build_equal_pool,
    cartesian_pool, compare_archive, exhaustive_scores, frame_metrics,
    mask_key,
)
from tests.test_search_ablation import frame

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'tmp/solver-objective-diagnostic-20261201/reference'


class _FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class StaticDiagnosticTests(unittest.TestCase):
    def test_real_oracle_is_lower_bound_and_reproducible(self):
        cfg, env, workload, r_bs, r_sat, propagation = frame(
            workload=np.array([[1e6, 12e6, 1e6], [1e6, 12e6, 1e6]]))
        env.prepare_frame()
        local = local_decisions(cfg, workload)
        first = exhaustive_scores(cfg, env, workload, r_bs, r_sat, propagation, local)
        second = exhaustive_scores(cfg, env, workload, r_bs, r_sat, propagation, local)
        self.assertEqual(len(first), 2 ** int(np.sum(local == 0)))
        self.assertEqual(first.keys(), second.keys())
        oracle = min(float(s['G1']) for s in first.values())
        for key in first:
            self.assertLessEqual(oracle, float(first[key]['G1']))
            self.assertAlmostEqual(float(first[key]['G1']), float(second[key]['G1']))
            self.assertIn('f_bs', first[key])
            self.assertIn('f_sat', first[key])

    def test_cartesian_includes_unvisited_and_fallback_can_be_outside(self):
        local = np.zeros((2, 2), dtype=int)
        candidates = [[(local[i], np.array(bits)) for bits in options]
                      for i, options in enumerate(([(0, 0), (1, 0)],
                                                   [(0, 0), (0, 1)]))]
        pool = cartesian_pool(candidates, local)
        visited = {(0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 1)}
        unseen_best = (1, 0, 0, 1)
        self.assertIn(unseen_best, pool - visited)
        self.assertNotIn(mask_key(np.ones((2, 2)), local), pool)

    def test_frame_metrics_uses_unvisited_pool_best_and_negative_fallback(self):
        # The pool's best mask (1, 0) is never visited.  The final fallback
        # mask (1, 1, 1) lies outside the pool and is strictly better than the
        # best visited search mask, so the final-minus-search term is negative.
        table = {
            (0, 0): {'G1': 4.0}, (0, 1): {'G1': 3.0},
            (1, 0): {'G1': 2.0}, (1, 1): {'G1': 1.0},
            (1, 1, 1): {'G1': 0.5},
        }
        pool = {(0, 0), (0, 1), (1, 0)}
        visited = {(0, 0), (0, 1)}
        metrics = frame_metrics(table, pool, visited, (1, 1, 1), True)
        self.assertEqual(metrics['oracle_G1'], 0.5)
        self.assertEqual(metrics['pool_best_G1'], 2.0)
        self.assertEqual(metrics['search_best_G1'], 3.0)
        self.assertEqual(metrics['final_G1'], 0.5)
        self.assertLess(metrics['leak_final_search'], 0.0)
        self.assertTrue(metrics['fallback_outside_pool'])
        self.assertTrue(metrics['fallback_strict'])
        self.assertAlmostEqual(metrics['identity_residual'], 0.0, places=12)
        self.assertGreater(metrics['leak_pool_oracle'], 0.0)
        self.assertFalse(metrics['pool_hit'])
        self.assertFalse(metrics['search_hit'])
        self.assertTrue(metrics['oracle_hit'])

    def test_pool_hit_uses_unvisited_pool_best_not_final(self):
        table = {(0,): {'G1': 1.0}, (1,): {'G1': 2.0},
                 (2,): {'G1': 3.0}}
        metrics = frame_metrics(table, {(0,), (1,)}, {(1,)}, (1,), False)
        self.assertTrue(metrics['pool_hit'])
        self.assertFalse(metrics['search_hit'])
        self.assertFalse(metrics['oracle_hit'])

    def test_hit_ties_and_tolerance_are_not_final_proxies(self):
        exact = {(0,): {'G1': 1.0}, (1,): {'G1': 2.0},
                 (2,): {'G1': 1.0}}
        metrics = frame_metrics(exact, {(0,), (1,), (2,)}, {(2,)}, (2,), False)
        self.assertTrue(metrics['pool_hit'])
        self.assertTrue(metrics['search_hit'])
        self.assertTrue(metrics['oracle_hit'])
        close = {(0,): {'G1': 1.0},
                 (1,): {'G1': 1.0 + 0.5 * HIT_TOL},
                 (2,): {'G1': 2.0}}
        metrics = frame_metrics(close, {(0,), (1,)}, {(1,)}, (1,), False)
        self.assertTrue(metrics['pool_hit'])
        self.assertTrue(metrics['search_hit'])
        far = {(0,): {'G1': 1.0},
               (1,): {'G1': 1.0 + 2.0 * HIT_TOL}}
        metrics = frame_metrics(far, {(1,)}, {(1,)}, (1,), False)
        self.assertFalse(metrics['pool_hit'])
        self.assertTrue(metrics['search_hit'])

    def test_c_null_hits_and_aggregate_exclude_them(self):
        table = {(0,): {'G1': 1.0}, (1,): {'G1': 2.0}}
        metrics = frame_metrics(table, None, {(1,)}, (1,), False)
        self.assertIsNone(metrics['pool_hit'])
        self.assertIsNone(metrics['search_hit'])
        self.assertFalse(metrics['oracle_hit'])
        base = dict(budget=8, final_G1=1.0, oracle_G1=1.0, oracle_gap=0.0,
                    oracle_hit=True, pool_gap=0.0, search_gap=0.0,
                    fallback_gap=0.0, fallback_strict=False,
                    fallback_outside_pool=False, fallback_gain=0.0,
                    used=1, cache_hits=0, truncated=0, table_size=2,
                    decision_seconds=0.01)
        rows = [dict(base, method='A', pool_hit=True, search_hit=False),
                dict(base, method='A', pool_hit=False, search_hit=True),
                dict(base, method='C', pool_hit=None, search_hit=None)]
        summary = aggregate_native(rows)
        a = next(row for row in summary if row['method'] == 'A')
        c_row = next(row for row in summary if row['method'] == 'C')
        self.assertAlmostEqual(a['pool_hit_rate'], 0.5)
        self.assertAlmostEqual(a['search_hit_rate'], 0.5)
        self.assertIsNone(c_row['pool_hit_rate'])
        self.assertIsNone(c_row['search_hit_rate'])

    def test_decision_clock_excludes_copy_and_includes_return_packing(self):
        cfg, env, workload, r_bs, r_sat, propagation = frame()
        cfg.eval_budget = 4
        env.prepare_frame()
        snapshot = copy.deepcopy(env)
        clock = _FakeClock()
        packing = [0.0]

        class PackedTiming(dict):
            def items(self):
                clock.advance(packing[0])
                return super().items()

        class DelayedB(RecordingBAgent):
            delay = 0.0

            def _evaluate_joint_candidates(self, *args, **kwargs):
                clock.advance(self.delay)
                return super()._evaluate_joint_candidates(*args, **kwargs)

            def _finish_action(self, *args, **kwargs):
                action = super()._finish_action(*args, **kwargs)
                if packing[0]:
                    record = action['search_record']
                    record['timing_seconds'] = PackedTiming(
                        record['timing_seconds'])
                return action

        def decide(delay, copy_delay, packing_delay=0.0):
            agent = DelayedB(cfg)
            agent.delay = delay
            packing[0] = packing_delay
            clock.now = 0.0
            clock.advance(copy_delay)
            with mock.patch('time.perf_counter', clock):
                started = clock.now
                action = agent.select_action(snapshot, workload, r_bs, r_sat,
                                             propagation, t=0)
                elapsed = clock.now - started
            return action['search_record'], elapsed

        fast, fast_elapsed = decide(0.01, 0.0)
        delayed_copy, _ = decide(0.01, 0.25)
        slow, _ = decide(0.125, 0.0)
        packed, packed_elapsed = decide(0.01, 0.0, 0.125)
        self.assertAlmostEqual(delayed_copy['decision_seconds'],
                               fast['decision_seconds'])
        self.assertLess(delayed_copy['decision_seconds'], 0.05)
        for copied, fast_event in zip(delayed_copy['events'],
                                      fast['events']):
            self.assertAlmostEqual(copied['sync_seconds'],
                                   fast_event['sync_seconds'])
        self.assertGreaterEqual(slow['events'][0]['sync_seconds'], 0.125)
        self.assertGreaterEqual(slow['decision_seconds'] -
                                fast['decision_seconds'], 0.125)
        self.assertAlmostEqual(packed['decision_seconds'],
                               fast['decision_seconds'] + 0.125)
        # The public return span and the recorded decision share one boundary.
        self.assertAlmostEqual(fast_elapsed, fast['decision_seconds'])
        self.assertAlmostEqual(packed_elapsed, packed['decision_seconds'])
        for record in (fast, delayed_copy, slow, packed):
            times = [event['sync_seconds'] for event in record['events']]
            self.assertTrue(all(
                0.0 <= value <= record['decision_seconds'] + 1e-12
                for value in times))
        # The 125 ms packing is after the last completed batch, so the 50 ms
        # window still exposes a batch even though the return timed out.
        row = {'budget': 16, 'environment_seed': 303, 'train_seed': 7303,
               'load': 'high', 'frame': 0, 'state_index': 0, 'method': 'B',
               'timeline': packed['events'],
               'decision_seconds': packed['decision_seconds'],
               'used': packed['used']}
        result = anytime_rows([row], {(303, 7303, 'high', 0): 0.0}, [50])
        self.assertTrue(result[0]['available'])
        self.assertTrue(result[0]['timed_out'])

    def test_controlled_decision_clock_ends_after_return_packing(self):
        cfg, env, workload, r_bs, r_sat, propagation = frame()
        cfg.eval_budget = 4
        local = local_decisions(cfg, workload)
        start = canonical_b(np.ones(local.shape), local)
        source = [[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                  [[0, 0, 0], [1, 0, 0], [0, 1, 0]]]
        candidates, _, _ = build_equal_pool(start, source, local, 3)
        clock = _FakeClock()

        class DelayedFinish(ControlledAgent):
            def _finish_action(self, *args, **kwargs):
                clock.advance(0.125)
                return super()._finish_action(*args, **kwargs)

        agent = DelayedFinish(cfg)
        with mock.patch('time.perf_counter', clock):
            started = clock.now
            action = agent.run(env, workload, r_bs, r_sat, propagation, local,
                               candidates, rule='coordinate')
            elapsed = clock.now - started
        self.assertAlmostEqual(elapsed,
                               action['search_record']['decision_seconds'])
        self.assertGreaterEqual(action['search_record']['decision_seconds'],
                                0.125)

    def test_anytime_deadline_is_strict_at_every_window(self):
        key = (303, 7303, 'high', 0)
        for window in (50, 150, 300):
            exact = window / 1000.0
            event = {'sync_seconds': exact, 'seconds': exact,
                     'best_after': 1.0, 'best_mask': [0, 0]}
            row = {'budget': 16, 'environment_seed': 303, 'train_seed': 7303,
                   'load': 'high', 'frame': 0, 'state_index': 0, 'method': 'A',
                   'timeline': [event], 'decision_seconds': exact, 'used': 1}
            result = anytime_rows([row], {key: 1.0}, [window])[0]
            self.assertTrue(result['available'])
            self.assertFalse(result['timed_out'])
            just_above = math.nextafter(exact, math.inf)
            event['sync_seconds'] = event['seconds'] = just_above
            result = anytime_rows([row], {key: 1.0}, [window])[0]
            self.assertFalse(result['available'])
            self.assertTrue(result['no_completed_batch'])
            row['decision_seconds'] = just_above
            result = anytime_rows([row], {key: 1.0}, [window])[0]
            self.assertTrue(result['timed_out'])
            just_below = math.nextafter(exact, -math.inf)
            event['sync_seconds'] = event['seconds'] = just_below
            row['decision_seconds'] = exact
            result = anytime_rows([row], {key: 1.0}, [window])[0]
            self.assertTrue(result['available'])
            self.assertFalse(result['timed_out'])
        # The review's concrete edge: 50.0000000005 ms is strictly late.
        event = {'sync_seconds': 50.0000000005 / 1000.0,
                 'seconds': 50.0000000005 / 1000.0,
                 'best_after': 1.0, 'best_mask': [0, 0]}
        row = {'budget': 16, 'environment_seed': 303, 'train_seed': 7303,
               'load': 'high', 'frame': 0, 'state_index': 0, 'method': 'A',
               'timeline': [event], 'decision_seconds': event['sync_seconds'],
               'used': 1}
        result = anytime_rows([row], {key: 1.0}, [50])[0]
        self.assertFalse(result['available'])
        self.assertTrue(result['no_completed_batch'])
        self.assertTrue(result['timed_out'])
        # An earlier completed batch stays available even when the later final
        # return itself is past the deadline.
        event['sync_seconds'] = event['seconds'] = 0.049
        row['decision_seconds'] = 0.0500000005
        result = anytime_rows([row], {key: 1.0}, [50])[0]
        self.assertTrue(result['available'])
        self.assertFalse(result['no_completed_batch'])
        self.assertTrue(result['timed_out'])

    def test_controlled_batches_charge_only_new_masks_and_cache_hits_are_free(self):
        cfg, env, workload, r_bs, r_sat, propagation = frame()
        cfg.eval_budget = 4
        local = local_decisions(cfg, workload)
        start = canonical_b(np.ones(local.shape), local)
        source = [[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                  [[0, 0, 0], [1, 0, 0], [0, 1, 0]]]
        candidates, station_lists, _ = build_equal_pool(start, source, local, 3)
        agent = ControlledAgent(cfg)
        action = agent.run(env, workload, r_bs, r_sat, propagation, local,
                           candidates, rule='coordinate')
        record = action['search_record']
        self.assertLessEqual(record['used'], 4)
        self.assertEqual(record['used'], sum(event['new']
                                             for event in record['events']))
        visited = set()
        for event in record['events']:
            self.assertEqual(event['new'], len(event['evaluated_masks']))
            self.assertEqual(event['cache_hits'], len(event['cache_hit_masks']))
            visited.update(tuple(mask) for mask in event['evaluated_masks'])
            for mask in event['truncated_masks']:
                self.assertNotIn(tuple(mask), visited)
        # A second request for an already cached mask is free and is not a visit.
        agent._begin_frame(4)
        cache, target = {}, start
        agent._evaluate_joint_candidates(
            env, workload, r_bs, r_sat, propagation, local, [target],
            solution_cache=cache, phase='search')
        used = agent.used
        agent._evaluate_joint_candidates(
            env, workload, r_bs, r_sat, propagation, local, [target],
            solution_cache=cache, phase='search')
        self.assertEqual(agent.used, used)
        self.assertEqual(agent.events[-1]['new'], 0)
        self.assertEqual(agent.events[-1]['cache_hits'], 1)

    def test_equal_pool_and_pool_constrained_proposals_hold_one_factor(self):
        cfg, env, workload, r_bs, r_sat, propagation = frame()
        cfg.eval_budget = 6
        local = local_decisions(cfg, workload)
        start = canonical_b(np.ones(local.shape), local)
        source = [[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                  [[0, 0, 0], [1, 0, 0], [0, 1, 0]]]
        candidates, station_lists, _ = build_equal_pool(start, source, local, 3)
        pool = cartesian_pool(candidates, local)
        self.assertEqual(len(pool), 9)
        self.assertEqual(len(station_lists[0]), 3)
        self.assertEqual(len(station_lists[1]), 3)
        self.assertEqual(station_lists[0][0], start[0].tolist())
        rows = []
        for rule in ('coordinate', 'pool_neighborhood', 'two_station'):
            agent = ControlledAgent(cfg)
            action = agent.run(env, workload, r_bs, r_sat, propagation, local,
                               candidates, rule=rule)
            record = action['search_record']
            self.assertLessEqual(record['used'], 6)
            self.assertEqual(record['station_candidates'][0][0],
                             start[0].tolist())
            rows.append((rule, float(action['G1']), record))
        self.assertEqual({rule for rule, _, _ in rows},
                         {'coordinate', 'pool_neighborhood', 'two_station'})
        for _, _, record in rows:
            self.assertEqual(record['candidate_counts'], [3, 3])

    def test_archive_comparison_is_strict_and_stale_rows_do_not_match(self):
        row = dict(state_hash='s', exogenous_hash='e', workload_hash='w',
                   channel_hash='c', used=4, oracle_actions=4,
                   final_G1=1., oracle_G1=.5)
        self.assertEqual(compare_archive(row, copy.deepcopy(row)), [])
        changed = dict(row, used=5, final_G1=1.1)
        del changed['state_hash']
        self.assertEqual({x['field'] for x in compare_archive(row, changed)},
                         {'state_hash', 'used', 'final_G1'})
        stale = dict(row, state_hash='other')
        self.assertEqual([x['field'] for x in compare_archive(row, stale)],
                         ['state_hash'])

    def test_missing_or_wrong_archive_exits_non_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / 'reference'
            reference.mkdir()
            output = Path(tmp) / 'output'
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = main(['--reference', str(reference),
                             '--output', str(output), '--seed', '202',
                             '--load', 'high', '--frames', '1'])
            self.assertEqual(code, 1)
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(manifest['status'], 'failed')
            self.assertFalse(manifest['sampling_complete'])
            self.assertFalse(manifest['formal_240_complete'])
            self.assertIn('manifest', manifest['error'])

            # A structurally valid but incomplete archive is also rejected.
            (reference / 'manifest.json').write_text(json.dumps({
                'status': 'complete', 'arguments': {
                    'frames': 16, 'loads': ['high'], 'methods': ['A'],
                    'budgets': [8]}, 'seed_pairs': [[202, 7202]],
                'source_hashes': {}}))
            output2 = Path(tmp) / 'output2'
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = main(['--reference', str(reference),
                             '--output', str(output2), '--frames', '1'])
            self.assertEqual(code, 1)
            self.assertEqual(json.loads(
                (output2 / 'manifest.json').read_text())['status'], 'failed')

    @unittest.skipUnless(REFERENCE.is_dir(), 'frozen archive is unavailable')
    def test_real_cli_smoke_writes_every_required_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'run'
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                manifest = run(REFERENCE, output, seed=202, load='high',
                               frames=1, device='cpu')
            self.assertTrue(manifest['sampling_complete'])
            self.assertFalse(manifest['formal_240_complete'])
            self.assertEqual(manifest['native_rows'], 12)
            self.assertEqual(manifest['oracle_rows'], 64)
            self.assertEqual(manifest['anytime_rows'], 12)
            self.assertEqual(manifest['isolation_rows'], 6)
            self.assertEqual(manifest['archive_mismatched_rows'], 0)
            rows = [json.loads(line) for line in
                    (output / 'states.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 12)
            self.assertEqual({(row['method'], row['budget']) for row in rows},
                             {(method, budget) for method in ('A', 'A0', 'B', 'C')
                              for budget in (4, 8, 16)})
            self.assertTrue(all(row['used'] <= row['budget'] for row in rows))
            self.assertTrue(all(row['identity_residual'] is None or
                                abs(row['identity_residual']) < 1e-7
                                for row in rows))
            for row in rows:
                self.assertIn('bs_optimizer', row['timing_seconds'])
                self.assertIn('leo_optimizer', row['timing_seconds'])
                self.assertIn('objective', row['timing_seconds'])
                self.assertEqual(row['pool_hit'], row['metrics']['pool_hit'])
                self.assertEqual(row['search_hit'], row['metrics']['search_hit'])
                if row['method'] == 'C':
                    self.assertIsNone(row['pool_best_G1'])
                    self.assertIsNone(row['fallback'])
                    self.assertIsNone(row['pool_hit'])
                    self.assertIsNone(row['search_hit'])
                else:
                    self.assertIsNotNone(row['station_candidates'])
                    self.assertIsNotNone(row['pool_hit'])
                    self.assertIsNotNone(row['search_hit'])
            summary = json.loads((output / 'summary.json').read_text())
            c_summary = next(row for row in summary if row['method'] == 'C')
            self.assertIsNone(c_summary['pool_hit_rate'])
            self.assertIsNone(c_summary['search_hit_rate'])
            with (output / 'metrics.csv').open(newline='') as handle:
                metrics_csv = list(csv.DictReader(handle))
            for row in metrics_csv:
                if row['method'] == 'C':
                    self.assertEqual(row['pool_hit'], '')
                    self.assertEqual(row['search_hit'], '')
                else:
                    self.assertIn(row['pool_hit'], ('True', 'False'))
                    self.assertIn(row['search_hit'], ('True', 'False'))
            oracle_rows = [json.loads(line) for line in
                           (output / 'oracle_table.jsonl').read_text().splitlines()]
            self.assertEqual(len({tuple(row['mask']) for row in oracle_rows}), 64)
            anytime = [json.loads(line) for line in
                       (output / 'anytime.jsonl').read_text().splitlines()]
            self.assertEqual({row['window_ms'] for row in anytime},
                             {50, 150, 300})
            self.assertEqual(len({row['method'] for row in anytime}), 4)
            isolation = [json.loads(line) for line in
                         (output / 'isolation.jsonl').read_text().splitlines()]
            self.assertEqual({row['group'] for row in isolation},
                             {'candidate_source', 'proposal_rule'})
            self.assertTrue(all(row['search_rule'] for row in isolation))
            probe = manifest['probe_effect']
            self.assertIn('overhead_ms', probe)
            self.assertEqual(probe['method'], 'A')


if __name__ == '__main__':
    unittest.main()
