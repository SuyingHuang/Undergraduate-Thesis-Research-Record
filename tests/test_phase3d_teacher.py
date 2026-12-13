"""Teacher search contracts and short, archive-free Phase 3C CPU regressions."""

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import permutations, zip_longest
import math
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch

from analysis import phase3a_policy, phase3c_inputs, phase3c_policy, phase3d_teacher
from analysis import v2_hybrid_search as hybrid
from analysis.run_search_ablation import make_env
from analysis.run_v2_physical_step2_benchmark import scientific_projection
from analysis.search_ablation import TOL
from core.agents.lda_agent import LDAAgent
from core.models.v2_actors import make_actor


C0 = 'C_trueDPP_b16'
BLOCK_ROTATE = 'C_BlockRotate_b16'
INTERLEAVE = 'C_Interleave_b16'
INTERLEAVE_ROTATE = 'C_InterleaveRotate_b16'
USER_ROTATE = 'C_InterleaveUserRotate_b16'
METHODS = (C0, BLOCK_ROTATE, INTERLEAVE, INTERLEAVE_ROTATE, USER_ROTATE)
BUDGET = 16
CHANNEL_SEED = 33001
FRAMES = 9


def _plan(valid, stations, interleave):
    rows = [[(i, j) for j in valid[i]] for i in stations]
    if interleave:
        return [step for layer in zip_longest(*rows) for step in layer if step is not None]
    return [step for row in rows for step in row]


class TeacherOrderTest(TestCase):
    def test_blocks_and_interleave_rotate_through_empty_station(self):
        valid = [[1, 4, 9], [], [0, 7]]
        self.assertEqual(phase3d_teacher.order(INTERLEAVE, 5, valid),
                         ([0, 1, 2], [0, 0, 0], [(0, 1), (2, 0), (0, 4), (2, 7), (0, 9)]))
        for method in METHODS[:-1]:
            interleave = method in (INTERLEAVE, INTERLEAVE_ROTATE)
            for t in range(6):
                with self.subTest(method=method, frame=t):
                    start = t % 3 if method in (BLOCK_ROTATE, INTERLEAVE_ROTATE) else 0
                    stations = [(start + i) % 3 for i in range(3)]
                    self.assertEqual(phase3d_teacher.order(method, t, valid),
                                     (stations, [0, 0, 0], _plan(valid, stations, interleave)))
        for method in METHODS:
            self.assertEqual(phase3d_teacher.order(method, 4, [[], [], []])[1:], ([0, 0, 0], []))

    def test_user_offsets_index_physical_stations_and_sparse_user_lists(self):
        valid = [[1, 3, 5, 9], [], [2, 6, 8]]
        starts = defaultdict(set)
        for t in range(36):
            with self.subTest(frame=t):
                stations, offsets, plan = phase3d_teacher.order(USER_ROTATE, t, valid)
                expected_stations, _, _ = phase3d_teacher.order(INTERLEAVE_ROTATE, t, valid)
                self.assertEqual(stations, expected_stations)
                self.assertIsInstance(offsets, list)
                self.assertEqual(len(offsets), len(valid))
                shifted = []
                for i, (users, offset) in enumerate(zip(valid, offsets, strict=True)):
                    self.assertTrue(0 <= offset < max(1, len(users)))
                    shifted.append(users[offset:] + users[:offset])
                    if users:
                        starts[i].add(shifted[-1][0])
                self.assertEqual(plan, _plan(shifted, stations, interleave=True))
        self.assertEqual(starts, {0: set(valid[0]), 2: set(valid[2])})
        self.assertEqual(valid, [[1, 3, 5, 9], [], [2, 6, 8]])


class TeacherLedgerTest(TestCase):
    def _assert_ledger(self, search, scored, final_b):
        evidence = search['teacher']
        self.assertEqual(set(evidence), {'station_order', 'valid', 'offsets', 'plan', 'attempts'})
        self.assertEqual((search['budget'], search['search_limit']), (BUDGET, BUDGET))
        before, incumbent = scored[0]
        self.assertEqual((search['initial_b'], search['initial_G1']), (before, incumbent))
        self.assertEqual(before, [[int(j in users) for j in range(10)] for users in evidence['valid']])
        seen = {tuple(map(tuple, before)): incumbent}
        used, hits, cuts = 1, 0, 0
        moves = []
        events = [(1, 0, 1)]
        plan = evidence['plan']
        for index, attempt in enumerate(evidence['attempts']):
            i, j = plan[index % len(plan)]
            b = deepcopy(before)
            b[i][j] = 1 - b[i][j]
            key = tuple(map(tuple, b))
            hit = key in seen
            fresh = not hit and used < BUDGET
            if fresh:
                self.assertEqual(scored[used][0], b, f'attempt {index}')
                seen[key] = scored[used][1]
                used += 1
            score = seen.get(key)
            accepted = score is not None and score < incumbent - TOL
            self.assertEqual(attempt, dict(i=i, j=j, before=before, b=b, incumbent_score=incumbent,
                                           score=score, accepted=accepted, cache_hit=hit,
                                           scored=fresh, remaining=BUDGET - used), f'attempt {index}')
            self.assertIs(attempt['scored'], fresh)
            self.assertIs(attempt['cache_hit'], hit)
            self.assertIs(attempt['accepted'], accepted)
            if score is None:
                cuts += 1
                self.assertEqual(index, len(evidence['attempts']) - 1)
            else:
                moves.append(dict(b=b, incumbent_b=before, G1=score,
                                  incumbent_G1=incumbent, accepted=accepted))
                events.append((int(fresh), int(hit), used))
            hits += hit
            if accepted:
                before, incumbent = b, score
        self.assertEqual(final_b, before)
        self.assertEqual(search['moves'], moves)
        self.assertEqual(search['accepted_single_bit_moves'], sum(move['accepted'] for move in moves))
        self.assertEqual(len(scored), used)
        self.assertEqual((search['used'], search['climb_used']), (used, used))
        self.assertEqual((search['cache_hits'], search['truncated']), (hits, cuts))
        self.assertEqual([(ev['new'], ev['cache_hits'], ev['used_after']) for ev in search['events']],
                         events)

    def _controlled(self, method, valid, scores=None, *, t=0, permutation=None, passes=2):
        """Keep the real cache and budget, replacing only the lower-level scorer."""
        cfg = phase3c_inputs._case_config(1)
        cfg.dnn_device, cfg.upper_objective_mode, cfg.eval_budget = 'cpu', 'true_dpp', BUDGET
        cfg.include_baseline_candidates = cfg.audit_baseline_candidates = False
        cfg.online_training_enabled = False
        cfg.climb_max_passes = passes
        workload = np.full((3, 10), 1e6)
        for i, users in enumerate(valid):
            workload[i, users] = 12e6
        agent = phase3d_teacher.TeacherAgent(cfg, method, permutation=permutation)
        scored = []

        def evaluate(agent, env, work, bs, sat, prop, local, candidates, solution_cache):
            for b in candidates:
                offloads = frozenset(zip(*np.nonzero((local == 0) & (b == 0)), strict=True))
                score = 0.0 if scores is None else scores.get(offloads, 1.0)
                scored.append((b.tolist(), score))
                solution = dict(b=b.copy(), l=local.copy(), G1=score, f_bs=np.zeros_like(work),
                                f_sat=np.zeros_like(work), details={'l_proc_total': np.zeros_like(work)})
                solution_cache[agent._candidate_key(b, local)] = solution
                agent.scored_candidates += 1
            return solution

        env = make_env(cfg, CHANNEL_SEED)
        rates = (np.full_like(workload, 100e6), np.full_like(workload, 100e6), np.zeros_like(workload))
        with patch.object(LDAAgent, '_evaluate_joint_candidates', evaluate):
            action = agent.select_action(env, workload, *rates, t=t)
        self.assertIsInstance(agent, phase3a_policy._ClimbWithLedger)
        self.assertTrue(math.isfinite(agent.order_ms) and agent.order_ms >= 0)
        search = action['search_record']
        self.assertNotIn('order_ms', search)
        self.assertEqual(search['teacher']['valid'], valid)
        actual_order = tuple(search['teacher'][key] for key in ('station_order', 'offsets', 'plan'))
        self.assertEqual(actual_order, phase3d_teacher.order(method, t, valid, permutation=permutation))
        self._assert_ledger(search, scored, action['b'].tolist())
        return search

    def test_all_local_scores_only_initial_mask(self):
        search = self._controlled(USER_ROTATE, [[], [], []], t=8)
        self.assertEqual(search['teacher']['attempts'], [])
        self.assertEqual((search['used'], search['passes'], search['stop_reason']), (1, 1, 'local_optimum'))

    def test_all_six_permutations_reach_the_actual_path(self):
        valid = [[1, 4], [3, 5], [2, 7]]
        for stations in permutations(range(3)):
            for method in (C0, INTERLEAVE):
                with self.subTest(stations=stations, method=method):
                    search = self._controlled(method, valid, permutation=stations)
                    evidence = search['teacher']
                    expected = _plan(valid, stations, method == INTERLEAVE)
                    self.assertEqual(evidence['station_order'], list(stations))
                    self.assertEqual([(a['i'], a['j']) for a in evidence['attempts']], expected)

    def test_sequential_incumbent_strict_tolerance_and_revisited_mask(self):
        a, b, c = (0, 1), (2, 3), (0, 6)
        improving = math.nextafter(-TOL, -math.inf)
        scores = {frozenset(): 0.0, frozenset([a]): -TOL, frozenset([b]): improving,
                  frozenset([b, c]): improving - TOL / 2, frozenset([a, b]): -1.0}
        search = self._controlled(INTERLEAVE, [[1, 6], [], [3]], scores)
        attempts = search['teacher']['attempts']
        self.assertEqual([(item['i'], item['j']) for item in attempts], [a, b, c] * 2)
        self.assertEqual([item['accepted'] for item in attempts], [False, True, False, True, False, False])
        self.assertEqual([index for index, item in enumerate(attempts) if item['cache_hit']], [4])
        self.assertEqual((search['used'], search['passes'], search['stop_reason']), (6, 2, 'max_passes'))

    def test_budget_allows_cache_hits_at_zero_and_records_first_cut(self):
        valid = [list(range(5)) for _ in range(3)]
        scores = {frozenset(): 0.0, frozenset([(0, 0)]): -1.0}
        search = self._controlled(INTERLEAVE, valid, scores)
        self.assertEqual((search['used'], search['cache_hits'], search['stop_reason']),
                         (16, 15, 'local_optimum'))
        self.assertTrue(all(a['cache_hit'] and a['remaining'] == 0
                            for a in search['teacher']['attempts'][15:]))

        valid[0].append(7)
        search = self._controlled(INTERLEAVE, valid)
        attempts = search['teacher']['attempts']
        self.assertEqual((search['used'], search['truncated'], search['stop_reason']), (16, 1, 'budget'))
        self.assertEqual((len(attempts), len(search['moves'])), (16, 15))
        self.assertIsNone(attempts[-1]['score'])

    def test_symmetric_station_opportunity_with_a_binding_budget(self):
        valid = [list(range(10)) for _ in range(3)]
        for method in METHODS:
            counts = Counter()
            for t in range(3):
                with self.subTest(method=method, frame=t):
                    search = self._controlled(method, valid, t=t)
                    by_station = Counter(a['i'] for a in search['teacher']['attempts'] if a['scored'])
                    if method in (C0, BLOCK_ROTATE):
                        first = t if method == BLOCK_ROTATE else 0
                        self.assertEqual(by_station, {first: 10, (first + 1) % 3: 5})
                    else:
                        self.assertEqual(by_station, {0: 5, 1: 5, 2: 5})
                    counts.update(by_station)
            self.assertEqual(counts, {0: 30, 1: 15} if method == C0 else {0: 15, 1: 15, 2: 15})

    def test_c0_matches_historical_3c_action_scores_visits_and_state(self):
        case = _historical_case()
        baseline, baseline_visits = self._visit_history(case)
        original = phase3a_policy._ClimbWithLedger
        with phase3d_teacher.treatment(C0) as clocks:
            rows, visits = self._visit_history(case)
        self.assertIs(phase3a_policy._ClimbWithLedger, original)
        self.assertEqual(len(clocks), FRAMES)
        self.assertTrue(all(math.isfinite(ms) and ms >= 0 for ms in clocks))
        self.assertEqual(visits, baseline_visits)
        self.assertEqual(set(visits), set(range(FRAMES)))
        for frame, (row, expected) in enumerate(zip(rows, baseline, strict=True)):
            with self.subTest(frame=frame):
                self.assertEqual(row['compute_device'], 'cpu')
                self.assertNotIn('order_ms', row)
                self.assertEqual(visits[frame], [(item['b'], item['active_score'])
                                                for item in row['search_record']['candidate_path']])
                search = row['search_record']
                self._assert_ledger(search, visits[frame], row['action']['b'])
                valid = [[j for j, local in enumerate(station) if local == 0]
                         for station in row['action']['l']]
                self.assertEqual(search['teacher']['valid'], valid)
                self.assertEqual(search['teacher']['plan'], _plan(valid, [0, 1, 2], interleave=False))
                shared = {key: value for key, value in search.items() if key != 'teacher'}
                self.assertEqual(scientific_projection(shared),
                                 scientific_projection(expected['search_record']))
                _assert_frame_parity(self, row, expected)

    def _visit_history(self, case):
        visits = defaultdict(list)
        calculate = LDAAgent.calculate_objective

        def observe(agent, env, workload, local, ground, *args, **kwargs):
            score, details = calculate(agent, env, workload, local, ground, *args, **kwargs)
            visits[env.frame_count].append((ground.astype(int).tolist(), float(score)))
            return score, details

        with patch.object(LDAAgent, 'calculate_objective', observe):
            rows = phase3c_policy.trajectory(deepcopy(case), C0, None, CHANNEL_SEED)
        self.assertEqual(len(rows), FRAMES)
        return rows, visits


def _historical_case():
    case = phase3c_inputs.case_for('A4', 1, frames=FRAMES)
    case.cfg.dnn_device = 'cpu'
    return case


def _assert_frame_parity(test, row, expected):
    for key in ('action', 'candidate_count', 'upper_objective_mode', 'active_score',
                'true_dpp_posterior', 'state_hash', 'after_state_hash', 'exogenous_hash', 'after',
                'online_adaptation_enabled', 'online_update_frame', 'online_updates',
                'online_updates_shared', 'online_updates_by_bs', 'replay_size', 'online_update',
                'parameter_sha256_before', 'parameter_sha256_after'):
        test.assertEqual(row[key], expected[key], key)


class TeacherTreatmentTest(TestCase):
    def test_context_restores_legacy_agent_on_error(self):
        original = phase3a_policy._ClimbWithLedger
        with self.assertRaisesRegex(RuntimeError, 'test sentinel'), phase3d_teacher.treatment(BLOCK_ROTATE):
            self.assertIsNot(phase3a_policy._ClimbWithLedger, original)
            raise RuntimeError('test sentinel')
        self.assertIs(phase3a_policy._ClimbWithLedger, original)

    def test_context_preserves_historical_online_sd_update(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        case = _historical_case()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(case.seed)
            actor = make_actor('HierAttn').eval()

        # Use a smaller replay batch to exercise the frame-eight update.
        with patch.object(hybrid, 'BATCH_SIZE', 4):
            expected = phase3c_policy.trajectory(deepcopy(case), 'Baseline', actor, CHANNEL_SEED)
            with phase3d_teacher.treatment(INTERLEAVE_ROTATE) as clocks:
                rows = phase3c_policy.trajectory(deepcopy(case), 'Baseline', actor, CHANNEL_SEED)
        self.assertEqual(clocks, [])
        self.assertEqual([row['frame'] for row in expected if row['online_update_frame']], [7])
        self.assertNotEqual(expected[7]['parameter_sha256_before'], expected[7]['parameter_sha256_after'])
        self.assertEqual(len(rows), FRAMES)
        for frame, (row, control) in enumerate(zip(rows, expected, strict=True)):
            with self.subTest(frame=frame):
                _assert_frame_parity(self, row, control)
                self.assertEqual(scientific_projection(row['search_record']),
                                 scientific_projection(control['search_record']))


if __name__ == '__main__':
    main()
