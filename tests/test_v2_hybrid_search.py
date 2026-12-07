"""CPU tests for hybrid search, strict replay, and exact KKT parity."""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from analysis import v2_hybrid_search as policy
from analysis.run_formal_parametric_sweeps import strict_topk
from analysis.run_scale_3x10_true_dpp import legacy_workloads
from analysis.run_search_ablation import build_exogenous_tape, make_env
from analysis.run_v2_physical_step2_benchmark import BASE_V, first_difference, scientific_projection
from analysis.run_v2_physical_v_sweep import VALUES, case_config
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.scale_3x10_topk_trajectory import HEURISTIC_B8, TopKAgent
from analysis.scale_3x10_trajectory import exogenous_reference, prepare_inputs
from analysis.search_ablation import local_decisions, parameter_summary
from core.env import SAGINEnvironment
from core.optimizers.bs_optimizer import BS_Optimizer


SEED = 42
CPU = torch.device('cpu')
SHAPE = (3, 10)


class FixtureActor(nn.Module):
    def __init__(self, count=3.2):
        super().__init__()
        self.logits = nn.Parameter(torch.linspace(1.7, -1.4, np.prod(SHAPE)).reshape(SHAPE))
        self.count = nn.Parameter(torch.tensor(count))

    def forward(self, state):
        # Use the normalized workload block so the output exercises the state contract.
        load = state[:, :np.prod(SHAPE)].reshape(-1, *SHAPE)
        return self.logits + .01 * load, self.count.expand(state.shape[0])


def outputs(actor, state):
    return actor(state)


def workload():
    load = np.full(SHAPE, 3e6)
    load[0, :2] = (7.1e6, 8.2e6)
    load[1, :2] = (8.4e6, 6.9e6)
    load[2, :2] = (8.3e6, 7.5e6)
    return load


class SyntheticRF(SAGINEnvironment):
    """Inject pass boundaries and RF routes, keeping the real queue and old-task ledger."""

    def __init__(self, cfg, passes):
        self.passes = passes
        super().__init__(cfg)

    def _init_spaceagent(self):
        self._space_adapter = object()
        self._space_start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def generate_channel_states(self):
        available = self.passes[self.frame_count]
        bs = np.full(SHAPE, 14e6)
        sat = np.full(SHAPE, 11e6 if available else 0.)
        prop = np.full(SHAPE, .006)
        self.current_platform_bs_delay = np.full(SHAPE, .003)
        if available:
            bs[0, 0] = 0.  # Mandatory LEO.
            sat[2, 1] = 0.  # Mandatory BS.
        self.current_platform_rates = bs, sat, prop
        self.current_uavr_power = 6. if available else 0.
        self.current_platform_relay = sat > 0
        stamp = self._space_start + timedelta(seconds=self.frame_count * self.cfg.tau)
        self.current_platform_frame = {
            'reference_relay_link': {'communication_available': available, 'tx_power_w': 10.,
                                     'timestamp': stamp.isoformat()},
            'decision': {},
        }
        return self.current_platform_rates

    def finalize_platform_budget(self, workload):
        return self.current_platform_rates


def run_cpu(arm, method, loads, *, mask=None, tape=None, hashes=None, profile=False,
            cache=True, model=None, env_factory=make_env):
    cfg = case_config(.3, len(loads))
    cfg.channel_backend = 'spaceagent' if arm == 'rf' else 'legacy'
    configured = policy._configured(arm, method, cfg, loads, mask, tape, hashes, profile=profile)
    return policy._play_trajectory(
        arm, SEED, method, configured, loads, mask, tape,
        model=FixtureActor() if model is None else model, expected_hashes=hashes,
        profile=profile, cache_enabled=cache, device=CPU, outputs=outputs, env_factory=env_factory,
    )


def exact_projection(row, *, cache=False, method=False):
    row = scientific_projection(row)
    if cache:
        del row['search_record']['bs_cache']
    if method:
        del row['method']
    return row


def expected_replay_frames(rng, verified):
    corrected = [frame for frame, flag in verified if flag]
    first = rng.choice(corrected, min(32, len(corrected)), replace=False).astype(int).tolist()
    unpicked = sorted({frame for frame, _ in verified}.difference(first))
    return first + rng.choice(unpicked, 64 - len(first), replace=False).tolist()


class CPUFixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)


class StationCacheTests(CPUFixtureTest):
    def test_exact_station_reuse_batch_coalescing_and_copy(self):
        cfg = case_config(.3, 1)
        opt = BS_Optimizer(cfg)
        loads = np.zeros((3, np.prod(SHAPE)))
        loads[:, [0, 1, 10, 11, 20, 21]] = (8.3e6, 9e6, 12e6, 8e6, 6e6, 11e6)
        loads[1, 0] = 0.
        loads[2, 10] = 0.
        queue = np.linspace(1e5, 4e6, np.prod(SHAPE))
        energy = np.array([2., 25., 48.])
        occupied = np.array([.5, .8, 1.2])
        old = np.array([1e5, 8e6, 2e6])
        previous = OrderedDict()
        opt._primal_cache = previous
        reference = None

        for enabled in (False, True):
            with self.subTest(enabled=enabled), policy._frame_station_cache(opt, enabled) as cache:
                with patch.object(opt, '_solve_candidate_groups', wraps=opt._solve_candidate_groups) as solve:
                    result = opt.optimize_multi_candidate(
                        loads, queue, energy, loads / 15e6, occupied, old_left_per_bs=old)
                    before = result.copy()
                    dual = opt._last_lambda.hex()
                    result.fill(-1.)
                    repeated = opt.optimize_multi_candidate(
                        loads[::-1], queue, energy, loads[::-1] / 15e6, occupied, old_left_per_bs=old)
                if reference is None:
                    reference = before.tobytes(), dual
                self.assertEqual((before.tobytes(), dual), reference)
                self.assertEqual(repeated.tobytes(), before[::-1].tobytes())
                self.assertEqual(opt._last_lambda.hex(), dual)
                self.assertEqual([len(call.args[0]) for call in solve.call_args_list],
                                 [5] if enabled else [5, 5])
                self.assertEqual((cache.hits, cache.misses), (5, 5) if enabled else (0, 10))
            self.assertIs(opt._primal_cache, previous)
            self.assertFalse(cache)
            self.assertFalse(previous)
        with self.assertRaisesRegex(RuntimeError, 'scorer failed'):
            with policy._frame_station_cache(opt, True) as cache:
                cache['temporary'] = np.empty(1)
                raise RuntimeError('scorer failed')
        self.assertIs(opt._primal_cache, previous)
        self.assertFalse(cache)

    def test_raw_solver_rejects_bounds_before_any_score_and_clears(self):
        cfg = case_config(.3, 1)
        load = workload()
        env = make_env(cfg, SEED)
        rates, _ = prepare_inputs(env, load)
        model = FixtureActor().eval()
        agent = policy.Milestone2Agent(cfg, policy.HYBRID, model, outputs, CPU,
                                       profile=False, cache_enabled=True)
        raw = np.zeros((4, np.prod(SHAPE)))
        raw[:, 0] = np.nextafter(cfg.f_max_BS, np.inf)
        with (patch.object(agent, '_solve_bs', return_value=raw),
              patch.object(agent, '_solve_leo', wraps=agent._solve_leo) as leo):
            with self.assertRaisesRegex(ValueError, 'raw Top-k bs_frequency'):
                agent.select_action(env, load, *rates)
            leo.assert_not_called()
        self.assertEqual(agent.scored_candidates, 0)
        self.assertFalse(hasattr(agent.bs_opt, '_primal_cache'))


class SearchTests(CPUFixtureTest):
    def test_neighbors_interleave_flip_sites_and_swap_destinations(self):
        b = np.ones(SHAPE, dtype=int)
        b[:, 1] = 0
        order = [2, 0, 1]
        moves = list(policy._neighbor_moves(
            b, order, [[0], [10], [20]], [[1], [11], [21]], swaps_first=False))
        flips = [move for move in moves if len(move) == 1]
        swaps = [move for move in moves if len(move) == 2]
        self.assertEqual(flips, [(20,), (0,), (10,), (21,), (1,), (11,)])
        self.assertEqual([add // SHAPE[1] for add, _ in swaps], order * 2)
        self.assertTrue(all(add // SHAPE[1] != drop // SHAPE[1] for add, drop in swaps))

    def test_three_topk_arms_keep_original_batches_scores_and_ties(self):
        loads = [workload()]
        tape = build_exogenous_tape(case_config(.3, 1), 1, SEED)
        cfg = policy._configured('legacy', policy.RESMLP_TOPK, case_config(.3, 1),
                                 loads, None, tape, None)
        env = make_env(cfg, SEED)
        rates, _ = prepare_inputs(env, loads[0], tape[0])
        actor = FixtureActor()
        raw = TopKAgent(cfg, HEURISTIC_B8, k_fixed=5)
        raw.uses_dnn = True
        raw.limit_corrections = dict.fromkeys(policy.LIMIT_NAMES, 0)
        raw.limit_excess = dict.fromkeys(policy.LIMIT_NAMES, 0.)
        state = policy.get_input_vector(loads[0], env.Q_bs, env.Q_sat, env.E_BS, env.T_BS_left_prev,
                                        *rates[:2], T_prop=rates[2], tau=cfg.tau)[:1]
        probabilities = torch.sigmoid(-actor(state)[0])[0].detach().numpy()
        with (patch.object(raw, '_dnn_probabilities', return_value=(state, probabilities)),
              strict_topk()):
            archived = raw.select_action(env, loads[0], *rates)
        for method in policy.TOPK_METHODS:
            with self.subTest(method=method):
                row, = run_cpu('legacy', method, loads, tape=tape, model=actor)
                old = scientific_projection(archived['search_record'])
                new = scientific_projection(row['search_record'])
                self.assertEqual({key: new[key] for key in old}, old)
                self.assertEqual(row['action'], {key: archived[key].tolist()
                                                for key in ('b', 'l', 'f_bs', 'f_sat')})
                self.assertEqual(row['active_score'].hex(), float(archived['G1']).hex())
                decoder = TopKDecoder(1. - probabilities, local_decisions(cfg, loads[0]), loads[0])
                first = decoder.first_batch(16)
                second = decoder.second_batch(first, decoder.prefix(row['first_batch_optional_k']))
                self.assertEqual([item['b'] for item in new['candidate_path']],
                                 [mask.tolist() for mask in first + second])

    def test_hybrid_batches_recenter_after_strict_improvements(self):
        load = np.full(SHAPE, 8e6)
        cfg = case_config(.3, 1)
        rates = np.full(SHAPE, 20e6), np.full(SHAPE, 12e6), np.full(SHAPE, .01)
        zeros = np.zeros(SHAPE)
        env = SimpleNamespace(prepare_frame=lambda: None, Q_bs=zeros, Q_sat=zeros,
                              E_BS=np.zeros(3), T_BS_left_prev=np.zeros(3),
                              platform_bs_transmission_time=lambda work, rate: work / rate)
        agent = policy.Milestone2Agent(cfg, policy.HYBRID, FixtureActor(2.), outputs, CPU,
                                       profile=False, cache_enabled=True)
        agent.committed_leo_by_bs[:] = (7, 0, 3)
        next_lower = float(np.nextafter(8., -np.inf))
        batch_scores = [(10., 9., 8., 9., 10.),
                        (next_lower, 7., next_lower, 7., 6., 8., 6., 9., 5., 5.),
                        (4.,)]
        scored_masks = []

        def synthetic_scorer(env, work, bs, sat, prop, local, proposals, solution_cache, phase):
            scores = batch_scores[len(scored_masks)]
            scored_masks.append([b.tolist() for b in proposals])
            for b, score in zip(proposals, scores, strict=True):
                solution_cache[agent._candidate_key(b, local)] = {'b': b, 'l': local, 'G1': score}
            agent.used += len(proposals)
            agent.phase_used['search'] = agent.used

        with patch.object(agent, '_evaluate_joint_candidates', side_effect=synthetic_scorer):
            best = agent.select_action(env, load, *rates, t=0)
        search = best['search_record']
        self.assertEqual(search['station_order'], [1, 2, 0])
        self.assertEqual(search['committed_leo_users_by_bs'], [7, 0, 3])
        np.testing.assert_array_equal(agent.committed_leo_by_bs, [7, 0, 3])
        self.assertEqual(search['prefix_optional_cardinalities'], [0, 1, 2, 3, 4])
        self.assertEqual(search['used'], policy.BUDGET)
        self.assertEqual(search['search_limit'], policy.BUDGET)
        self.assertEqual(search['reserved_fallback'], 0)
        self.assertEqual(search['evaluated_batches'], [5, 10, 1])
        path = search['candidate_path']
        keys = {np.asarray(candidate['b']).tobytes() for candidate in path}
        self.assertEqual(len(keys), search['used'])
        self.assertEqual([item['b'] for item in path], [b for batch in scored_masks for b in batch])
        incumbent = path[2]
        seen_moves = set()
        self.assertEqual(len(search['neighbor_batches']), 2)
        for batch, items in zip(search['neighbor_batches'], (path[5:15], path[15:]), strict=True):
            origin = incumbent
            self.assertEqual(batch['proposal_origin_b'], origin['b'])
            self.assertEqual(batch['proposal_origin_active_score'], origin['active_score'])
            self.assertEqual(batch['candidate_count'], len(items))
            for item in items:
                self.assertEqual(item['parent_b'], origin['b'])
                self.assertEqual(item['parent_active_score'], origin['active_score'])
                self.assertEqual(item['incumbent_b'], incumbent['b'])
                self.assertEqual(item['incumbent_active_score'], incumbent['active_score'])
                changes = np.argwhere(np.asarray(item['b']) != np.asarray(origin['b']))
                seen_moves.add(item['move'])
                if item['move'] == 'swap':
                    self.assertEqual(len(changes), 2)
                    self.assertNotEqual(changes[0, 0], changes[1, 0])
                    self.assertEqual(item['optional_k'], origin['optional_k'])
                else:
                    self.assertEqual(len(changes), 1)
                self.assertEqual(item['accepted_move'], item['active_score'] < incumbent['active_score'])
                if item['accepted_move']:
                    incumbent = item
        self.assertEqual(seen_moves, {'flip', 'swap'})
        self.assertEqual([i for i, item in enumerate(path) if item['accepted_move']], [5, 6, 9, 13, 15])
        self.assertEqual(search['neighbor_batches'][1]['proposal_origin_b'], path[13]['b'])
        self.assertEqual(search['successful_moves'], 5)
        self.assertEqual(best['G1'], min(item['active_score'] for item in path))
        self.assertEqual(best['b'].tolist(), incumbent['b'])
        self.assertFalse(best['candidate_audit']['evaluated'])


class TrajectoryTests(CPUFixtureTest):
    def test_four_prefixes_leave_two_neighbors_after_ten_wide_batch(self):
        row, = run_cpu('legacy', policy.HYBRID, [np.full(SHAPE, 8e6)], model=FixtureActor(1.))
        search = row['search_record']
        self.assertEqual(search['prefix_optional_cardinalities'], [0, 1, 2, 3])
        self.assertEqual(search['evaluated_batches'], [4, 10, 2])
        self.assertEqual(search['used'], 16)
        self.assertEqual(search['truncated'], 0)

    def test_real_kkt_batches_charge_all_16_masks_and_match_serial_scoring(self):
        cfg = case_config(.3, 1)
        load, = legacy_workloads(cfg, 1, SEED)
        cfg = policy._configured('legacy', policy.HYBRID, cfg, [load], None, None, None)
        tape = build_exogenous_tape(cfg, 1, SEED)
        env = make_env(cfg, SEED)
        rates, _ = prepare_inputs(env, load, tape[0])
        actor = FixtureActor().eval()
        agent = policy.Milestone2Agent(cfg, policy.HYBRID, actor, outputs, CPU,
                                       profile=False, cache_enabled=True)
        with (patch.object(agent, '_solve_bs', wraps=agent._solve_bs) as bs,
              patch.object(agent, '_solve_leo', wraps=agent._solve_leo) as leo,
              patch.object(agent, '_evaluate_joint_candidates',
                           wraps=agent._evaluate_joint_candidates) as score):
            action = agent.select_action(env, load, *rates)

        search = action['search_record']
        path = search['candidate_path']
        self.assertEqual(search['evaluated_batches'], [5, 10, 1])
        for solver in (bs, leo):
            widths = [len(call.args[0]) for call in solver.call_args_list]
            self.assertEqual(widths, search['evaluated_batches'])
            self.assertEqual(sum(widths), policy.BUDGET)
        policy._check_selection(agent, action, load, ('legacy', SEED, policy.HYBRID, 0))
        self.assertEqual({len(path), search['used'], agent.scored_candidates}, {16})
        self.assertEqual([event['new'] for event in search['events']], [5, 10, 1])
        self.assertTrue(any(not item['accepted_move'] for item in path[5:]))
        batched = score.call_args.kwargs['solution_cache']

        local = action['l']
        decoder = TopKDecoder(agent.leo_logits, local, load)
        serial = {}
        agent._begin_frame(policy.BUDGET)
        with policy._frame_station_cache(agent.bs_opt, False):
            for item in path:
                mask = np.asarray(item['b'], dtype=np.int8)
                TopKAgent._score_batch(agent, env, load, rates, local, decoder, [mask], serial, 'search')
        self.assertEqual(list(serial), list(batched))
        for key, expected in serial.items():
            actual = batched[key]
            self.assertEqual(float(actual['G1']).hex(), float(expected['G1']).hex())
            for name in ('f_bs', 'f_sat'):
                self.assertEqual(actual[name].tobytes(), expected[name].tobytes())

    def test_real_legacy_kkt_cache_orders_and_frames_match_bitwise(self):
        loads = [workload(), workload() * 1.03, workload() * 1.09]
        cfg = case_config(.3, len(loads))
        tape = build_exogenous_tape(cfg, len(loads), SEED)
        hashes = [row['exogenous_hash']
                  for row in exogenous_reference(cfg, loads, SEED, legacy_tape=tape)]
        for method in (policy.HIER_ATTN_TOPK, policy.HYBRID):
            with self.subTest(method=method):
                cached = run_cpu('legacy', method, loads, tape=tape, hashes=hashes, cache=True)
                uncached = run_cpu('legacy', method, loads, tape=tape, hashes=hashes, cache=False)
                for a, b in zip(cached, uncached, strict=True):
                    self.assertIsNone(first_difference(exact_projection(a, cache=True),
                                                       exact_projection(b, cache=True)))
                    self.assertEqual(b['search_record']['bs_cache']['hits'], 0)
                    counts = a['search_record']['bs_cache']
                    self.assertEqual(counts['requested'], a['candidate_count'] * SHAPE[0])
                    self.assertEqual(counts['hits'] + counts['misses'] + counts['coalesced'],
                                     counts['requested'])
                    self.assertTrue(a['true_dpp_state_consistent'])
                    self.assertTrue(a['true_dpp_accepted'])
                    self.assertFalse(any(a['physical_raw_excess'].values()))
                self.assertGreater(sum(row['search_record']['bs_cache']['hits'] for row in cached), 0)

    def test_synthetic_rf_edges_legal_kkt_parity_and_frozen_online_label(self):
        passes = [False, True, True, False]
        loads = [workload()] * len(passes)
        cfg = case_config(.3, len(loads))
        cfg.channel_backend = 'spaceagent'
        factory = lambda cfg, seed: SyntheticRF(cfg, passes)
        reference = factory(cfg, SEED)
        hashes = []
        for load in loads:
            _, inputs = prepare_inputs(reference, load)
            hashes.append(inputs['exogenous_hash'])
            reference.frame_count += 1
        settings = dict(mask=passes, hashes=hashes, env_factory=factory)
        frozen = run_cpu('rf', policy.HYBRID, loads, **settings)
        with patch.object(policy, 'OnlineSelfDistiller', side_effect=AssertionError('RF learner constructed')):
            fifth = run_cpu('rf', policy.ONLINE_SD, loads, **settings)
        uncached = run_cpu('rf', policy.HYBRID, loads, cache=False, **settings)
        for frame, (a, b, c) in enumerate(zip(frozen, fifth, uncached, strict=True)):
            self.assertEqual((a['frame'], a['pass_available']), (frame, passes[frame]))
            self.assertIsNone(first_difference(exact_projection(a, method=True),
                                               exact_projection(b, method=True)))
            self.assertIsNone(first_difference(exact_projection(a, cache=True),
                                               exact_projection(c, cache=True)))
            self.assertEqual(b['online_updates'], 0)
            self.assertEqual(b['training_ms'], 0.)
            self.assertEqual(b['replay_size'], 0)
            self.assertIsNone(b['online_update'])
            self.assertFalse(b['online_adaptation_enabled'])
            search = a['search_record']
            self.assertEqual(a['action']['b'][0][0], int(not passes[frame]))
            self.assertEqual(a['action']['b'][2][1], 1)
            if passes[frame]:
                self.assertEqual(a['forced_sat_users_count'], 1)
                self.assertEqual(search['forecast_optional_k'], 2)
                self.assertEqual(search['prefix_optional_cardinalities'], [0, 1, 2, 3, 4])
            else:
                self.assertEqual(search['prefix_optional_cardinalities'], [0])
                self.assertEqual(search['used'], 1)
                self.assertEqual(search['stop_reason'], 'neighbors_exhausted')
            self.assertEqual(b['parameter_sha256_before'], b['parameter_sha256_after'])
        self.assertEqual(fifth[0]['initial_parameter_sha256'], fifth[-1]['final_parameter_sha256'])
        with self.assertRaisesRegex(RuntimeError, 'RF reference clock, relay power or pass mask'):
            run_cpu('rf', policy.HYBRID, loads, **dict(settings, mask=[True, *passes[1:]]))
        on = run_cpu('rf', policy.HIER_ATTN_TOPK, loads, **settings)
        off = run_cpu('rf', policy.HIER_ATTN_TOPK, loads, cache=False, **settings)
        for a, b in zip(on, off, strict=True):
            self.assertIsNone(first_difference(exact_projection(a, cache=True),
                                               exact_projection(b, cache=True)))

    def test_warm_profile_has_real_updates_and_verified_labels_only(self):
        # Two nonlocal tasks keep the real exact solve inexpensive across the warm prefix.
        load = np.full(SHAPE, 2e6)
        load[0, 0], load[1, 0] = 7e6, 8e6
        loads = [load] * 96
        cfg = case_config(.3, len(loads))
        tape = build_exogenous_tape(cfg, len(loads), SEED)
        model = FixtureActor()
        checkpoint_sha = parameter_summary(SimpleNamespace(actors=model))['hash']
        rows = run_cpu('legacy', policy.ONLINE_SD, loads, tape=tape, profile=True, model=model)
        self.assertEqual(parameter_summary(SimpleNamespace(actors=model))['hash'], checkpoint_sha)
        self.assertEqual(rows[0]['initial_parameter_sha256'], checkpoint_sha)
        self.assertNotEqual(rows[-1]['final_parameter_sha256'], checkpoint_sha)
        self.assertEqual([row['frame'] for row in rows if row['online_updates']], [63, 71, 79, 87, 95])
        window = rows[64:96]
        self.assertEqual(sum(row['online_updates'] for row in window), 4)
        self.assertTrue(all(row['dnn_forward_ms'] > 0 for row in window))
        rng = np.random.default_rng(SEED)
        verified = []
        for i, row in enumerate(rows):
            self.assertEqual(row['replay_size'], i + 1)
            expected_before = checkpoint_sha if i == 0 else rows[i - 1]['parameter_sha256_after']
            self.assertEqual(row['parameter_sha256_before'], expected_before)
            self.assertTrue(row['true_dpp_accepted'])
            self.assertTrue(np.any(row['eligible_sat_mask']))
            verified.append((row['frame'], row['search_record']['successful_moves'] > 0))
            self.assertGreaterEqual(row['frame_elapsed_ms'], row['decision_ms'] + row['training_ms'])
            self.assertEqual(row['online_update_frame'], row['training_ms'] > 0)
            if row['online_update_frame']:
                self.assertNotEqual(row['parameter_sha256_after'], expected_before)
                batch = row['online_update']['batch_frames']
                self.assertEqual(len(set(batch)), policy.BATCH_SIZE)
                self.assertTrue(all(0 <= frame <= i and rows[frame]['true_dpp_accepted'] for frame in batch))
                self.assertEqual(batch, expected_replay_frames(rng, verified))
                self.assertEqual(row['online_update']['corrected_batch_count'],
                                 sum(verified[frame][1] for frame in batch))
            else:
                self.assertEqual(row['parameter_sha256_after'], expected_before)
        self.assertTrue(json.dumps(rows, allow_nan=False))

        replay_score = policy.score_replay
        record = policy.OnlineSelfDistiller.record
        captured = []

        def reject_frame(env, before, action):
            score = replay_score(env, before, action)
            if env.frame_count == 4:
                score['true_dpp_accepted'] = False
            return score

        def track_record(learner, frame, state, b, eligible, *, corrected):
            captured.append((frame, corrected))
            return record(learner, frame, state, b, eligible, corrected=corrected)

        with (patch.object(policy, 'score_replay', side_effect=reject_frame),
              patch.object(policy.OnlineSelfDistiller, 'record', track_record)):
            with self.assertRaisesRegex(RuntimeError, 'true DPP replay failed'):
                run_cpu('legacy', policy.ONLINE_SD, loads[:4], tape=tape[:4])
        self.assertEqual(captured, verified[:3])
        self.assertTrue(all(type(corrected) is bool for _, corrected in captured))

    def test_public_runner_passes_each_legacy_online_v_through_to_exact_replay(self):
        loads = [workload()]
        model = FixtureActor()
        for value in VALUES:
            with self.subTest(value=value):
                cfg = case_config(value, len(loads))
                cfg.dnn_device = 'cpu'
                tape = build_exogenous_tape(cfg, len(loads), SEED)
                with patch.object(policy, 'assert_pinned_cuda', wraps=policy.assert_pinned_cuda) as gate:
                    with self.assertRaisesRegex(RuntimeError, 'pinned host GPU gate'):
                        policy.run_trajectory('legacy', SEED, policy.ONLINE_SD, cfg, loads,
                                              model=model, legacy_tape=tape)
                gate.assert_called_once()
                configured, = gate.call_args.args
                self.assertIsNot(configured, cfg)
                self.assertEqual(configured.K_p, value)
                self.assertEqual(cfg.K_p, value)
                row, = policy._play_trajectory(
                    'legacy', SEED, policy.ONLINE_SD, configured, loads, None, tape,
                    model=model, expected_hashes=None, profile=False, cache_enabled=True,
                    device=CPU, outputs=outputs,
                )
                self.assertTrue(row['true_dpp_accepted'])
                self.assertTrue(row['true_dpp_state_consistent'])
                self.assertFalse(any(row['physical_raw_excess'].values()))
                penalty = (value / (cfg.J * cfg.tau)) * (row['cost_mean_seconds'] * cfg.I * cfg.J)
                self.assertAlmostEqual(row['true_dpp_operation_roundoff']['replayed_penalty'], penalty)

    def test_public_runner_refuses_other_v_and_preserves_strict_physical_settings(self):
        loads = [workload()]
        model = FixtureActor()
        with patch.object(policy, 'assert_pinned_cuda', side_effect=AssertionError('GPU gate reached')):
            for value in (0., -.3, .2, np.nextafter(BASE_V, np.inf), np.inf, np.nan, '1.0', True):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'Path B configuration'):
                    policy.run_trajectory('legacy', SEED, policy.ONLINE_SD, case_config(value, 1),
                                          loads, model=model)
            for value in VALUES:
                if value == BASE_V:
                    continue
                for arm, method, profile in (
                    *(('legacy', method, False) for method in policy.METHODS if method != policy.ONLINE_SD),
                    ('legacy', policy.ONLINE_SD, True),
                    *(('rf', method, False) for method in policy.METHODS),
                ):
                    cfg = case_config(value, 1)
                    pass_mask = [True] if arm == 'rf' else None
                    if arm == 'rf':
                        cfg.channel_backend = 'spaceagent'
                    with (self.subTest(value=value, arm=arm, method=method, profile=profile),
                          self.assertRaisesRegex(ValueError, 'Path B configuration')):
                        policy.run_trajectory(arm, SEED, method, cfg, loads, pass_mask,
                                              model=model, profile=profile)
            for field, value in (('objective_scaling_mode', 'legacy_empirical'), ('Q_ref_phys', 1e6),
                                 ('energy_weight_beta', 2.), ('resource_solver', 'legacy')):
                cfg = case_config(10., 1)
                setattr(cfg, field, value)
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'Path B configuration'):
                    policy.run_trajectory('legacy', SEED, policy.ONLINE_SD, cfg, loads, model=model)

    def test_public_runner_fails_closed_and_prefix_must_align(self):
        cfg = case_config(.3, 1)
        with self.assertRaisesRegex(ValueError, 'same nonempty prefix'):
            policy.run_trajectory('legacy', SEED, policy.ONLINE_SD, cfg, [workload()],
                                  model=FixtureActor(), expected_hashes=[])
        cfg.dnn_device = 'cpu'
        with self.assertRaisesRegex(RuntimeError, 'pinned host GPU gate'):
            policy.run_trajectory('legacy', SEED, policy.HYBRID, cfg, [workload()], model=FixtureActor())


class DistillationTests(CPUFixtureTest):
    def test_select_replay_indices_is_unique_deterministic_and_preserves_draw_order(self):
        size = 100
        for corrected in (set(), {3, 29, 82}, set(range(0, size, 2)), set(range(size))):
            with self.subTest(n_corrected=len(corrected)):
                flags = [i in corrected for i in range(size)]
                verified = list(enumerate(flags))
                rng = np.random.default_rng(SEED)
                replayed_rng = np.random.default_rng(SEED)
                reference_rng = np.random.default_rng(SEED)
                for _ in range(2):
                    indices = policy.select_replay_indices(rng, flags)
                    self.assertEqual(indices, policy.select_replay_indices(replayed_rng, flags))
                    self.assertEqual(indices, expected_replay_frames(reference_rng, verified))
                    self.assertEqual(len(set(indices)), policy.BATCH_SIZE)
                    self.assertTrue(all(type(i) is int and 0 <= i < size for i in indices))
                    priority_count = min(32, len(corrected))
                    self.assertTrue(set(indices[:priority_count]) <= corrected)
                    if len(corrected) <= 32:
                        self.assertEqual(set(indices) & corrected, corrected)
        rng = np.random.default_rng(SEED)
        with self.assertRaisesRegex(ValueError, 'full replay batch'):
            policy.select_replay_indices(rng, [True] * 63)
        self.assertEqual(policy.select_replay_indices(rng, [False] * 64),
                         np.random.default_rng(SEED).choice(64, 64, replace=False).tolist())

    def test_archived_loss_sign_mask_and_eligible_count(self):
        logits = torch.tensor([[[-1., 1., 8.]], [[1., -1., -8.]]], requires_grad=True)
        original_b = torch.tensor([[[1, 0, 0]], [[1, 0, 0]]])
        mask = torch.tensor([[[True, True, False]], [[True, False, False]]])
        forecast = torch.tensor([1., 0.], requires_grad=True)
        expected = policy.FocalLoss(alpha=.25, gamma=0)(-logits, original_b.float(), mask)
        loss = policy.distillation_loss(logits, original_b, mask, forecast)
        self.assertTrue(torch.equal(loss, expected))
        loss.backward()
        self.assertTrue(torch.equal(logits.grad[~mask], torch.zeros(3)))
        self.assertTrue(torch.equal(forecast.grad, torch.zeros(2)))
        offset = torch.tensor([2., 0.])
        self.assertTrue(torch.equal(policy.distillation_loss(logits, original_b, mask, offset),
                                    expected + .02 * .25))

    def test_replay_cap_schedule_and_repeatable_single_update(self):
        state = torch.zeros(1, 186)
        b = np.ones(SHAPE, dtype=int)
        mask = np.ones(SHAPE, dtype=bool)
        b[1, 1] = 0
        results = []
        for _ in range(2):
            actor = FixtureActor()
            learner = policy.OnlineSelfDistiller(actor, outputs, CPU, SEED)
            learner.record(0, state, b, np.zeros_like(mask))
            self.assertEqual(len(learner.replay), 0)
            for frame in range(1, 520):
                learner.record(frame, state, b, mask, corrected=frame % 2 == 0)
                if frame < 71:
                    self.assertFalse(learner.ready(frame))
                elif frame == 71:
                    self.assertTrue(learner.ready(frame))
            self.assertEqual(len(learner.replay), 512)
            self.assertEqual([item[0] for item in learner.replay], list(range(8, 520)))
            self.assertTrue(learner.ready(519))
            before = parameter_summary(SimpleNamespace(actors=actor))['hash']
            update = learner.update()
            after = parameter_summary(SimpleNamespace(actors=actor))['hash']
            self.assertNotEqual(before, after)
            self.assertFalse(actor.training)
            expected = expected_replay_frames(np.random.default_rng(SEED),
                                              [(frame, frame % 2 == 0) for frame in range(8, 520)])
            self.assertEqual(update['batch_frames'], expected)
            self.assertEqual(update['corrected_batch_count'], sum(frame % 2 == 0 for frame in expected))
            self.assertGreater(update['corrected_batch_count'], 32)
            self.assertTrue(np.isfinite(update['loss']))
            results.append((update, after))
        self.assertEqual(*results)


if __name__ == '__main__':
    unittest.main()
