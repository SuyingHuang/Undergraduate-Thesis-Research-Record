"""Regression checks for the search-mechanism ablation."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from analysis.run_search_ablation import (
    build_exogenous_tape, make_env, replay_channel, rotate, run_fixed_group,
)
from analysis.search_ablation import (
    AAgent, BAgent, CAgent, OracleScorer, canonical_b, coin_candidates,
    enumerate_valid_actions, local_decisions, pretrain_a,
)
from config import SystemConfig
from core.agents.lda_agent import LDAAgent
from core.env import SAGINEnvironment


def config(budget=32, **updates):
    cfg = SystemConfig()
    cfg.I, cfg.J, cfg.hidden_dim = 2, 3, 16
    cfg.dnn_device, cfg.eval_budget = 'cpu', budget
    cfg.batch_size, cfg.memory_capacity, cfg.train_interval = 2, 8, 1
    cfg.coordinate_search_rounds, cfg.climb_max_passes = 3, 4
    cfg._update_bandwidth_params()
    for key, value in updates.items():
        setattr(cfg, key, value)
    return cfg


def frame(seed=55, workload=None):
    cfg = config()
    np.random.seed(seed)
    env = SAGINEnvironment(cfg)
    np.random.seed(seed)
    R_bs, R_sat, T_prop = env.generate_channel_states()
    L = np.full((cfg.I, cfg.J), 12e6) if workload is None else workload
    return cfg, env, L, R_bs, R_sat, T_prop


class SearchAblationTests(unittest.TestCase):
    def test_budget_dedup_and_symmetric_fallback(self):
        cfg, env, L, R_bs, R_sat, T_prop = frame()
        for cls in (AAgent, BAgent):
            with self.subTest(agent=cls.__name__):
                cfg.eval_budget = 5
                agent = cls(cfg)
                with redirect_stdout(io.StringIO()):
                    action = agent.select_action(env, L, R_bs, R_sat, T_prop)
                record = action['search_record']
                self.assertLessEqual(record['used'], 5)
                self.assertEqual(record['used'],
                                 record['search_used'] + record['fallback_used'])
                self.assertLessEqual(record['fallback_used'], 2)
                self.assertIn('evaluated', record['fallback'])
                self.assertEqual(action['b'].shape, L.shape)

    def test_budget_truncates_and_cache_hits_are_free(self):
        cfg, env, L, R_bs, R_sat, T_prop = frame()
        cfg.eval_budget = 2
        agent = BAgent(cfg)
        agent._begin_frame(2)
        local = local_decisions(cfg, L)
        action = canonical_b(np.ones(L.shape), local)
        cache = {}
        agent._evaluate_joint_candidates(
            env, L, R_bs, R_sat, T_prop, local, [action],
            solution_cache=cache, phase='search')
        used = agent.used
        agent._evaluate_joint_candidates(
            env, L, R_bs, R_sat, T_prop, local, [action],
            solution_cache=cache, phase='search')
        self.assertEqual(agent.used, used)
        self.assertEqual(agent.events[-1]['new'], 0)
        self.assertEqual(agent.events[-1]['cache_hits'], 1)
        agent._begin_frame(2)
        agent._evaluate_joint_candidates(
            env, L, R_bs, R_sat, T_prop, local,
            [np.zeros(L.shape), np.ones(L.shape), canonical_b(
                np.array([[0, 1, 0], [1, 0, 1]]), local)],
            solution_cache={}, phase='search')
        self.assertLessEqual(agent.used, 2)
        self.assertGreater(agent.truncated, 0)

    def test_c_single_bit_local_fixed_and_stop(self):
        cfg = config(budget=64)
        cfg, env, L, R_bs, R_sat, T_prop = frame(
            workload=np.array([[1e6, 12e6, 1e6], [12e6, 1e6, 12e6]]))
        agent = CAgent(cfg)
        with redirect_stdout(io.StringIO()):
            action = agent.select_action(env, L, R_bs, R_sat, T_prop)
        record = action['search_record']
        self.assertTrue(np.array_equal(
            np.asarray(record['initial_b']), canonical_b(np.ones(L.shape),
                                                         local_decisions(cfg, L))))
        self.assertTrue(np.all(action['b'][local_decisions(cfg, L) == 1] == 0))
        self.assertIn(record['stop_reason'], ('local_optimum', 'budget', 'max_passes'))
        self.assertGreater(record['accepted_single_bit_moves'], 0)
        for move in record['moves']:
            diff = np.asarray(move['b']) != np.asarray(move['incumbent_b'])
            self.assertEqual(int(diff.sum()), 1)
            self.assertTrue(np.all(np.asarray(move['b'])[
                local_decisions(cfg, L) == 1] == 0))

    def test_b_and_c_do_not_construct_a_network(self):
        cfg = config()
        for cls in (BAgent, CAgent):
            agent = cls(cfg)
            self.assertFalse(cls.uses_dnn)
            self.assertFalse(hasattr(agent, 'actors'))
            self.assertFalse(hasattr(agent, 'optimizers'))
            self.assertFalse(hasattr(agent, 'device'))

    def test_coin_candidates_cap_and_local_bits(self):
        local = np.array([0, 1, 0, 0, 1, 0])
        candidates = coin_candidates(local, np.random.default_rng(7))
        self.assertLessEqual(len(candidates), 1 + 2 * int(np.sum(local == 0)))
        keys = {tuple(b.ravel()) for _, b in candidates}
        self.assertEqual(len(keys), len(candidates))
        for _, b in candidates:
            self.assertTrue(np.all(b[local == 1] == 0))

    def test_oracle_enumerates_valid_actions_with_isolated_cache(self):
        cfg, env, L, R_bs, R_sat, T_prop = frame()
        local = local_decisions(cfg, L)
        actions = enumerate_valid_actions(local, max_bits=8)
        self.assertEqual(len(actions), 2 ** int(np.sum(local == 0)))
        self.assertTrue(np.all(actions.reshape(len(actions), -1)[:, local.ravel() == 1] == 0))
        scorer = OracleScorer(cfg)
        oracle = scorer.score(env, L, R_bs, R_sat, T_prop, local, max_bits=8)
        self.assertEqual(oracle['actions'], len(actions))
        self.assertEqual(oracle['cache_size'], len(actions))
        self.assertTrue(np.isfinite(oracle['best_G1']))

    def test_pretraining_makes_nonzero_updates(self):
        cfg = config(budget=8, I=1, hidden_dim=8)
        cfg._update_bandwidth_params()
        with redirect_stdout(io.StringIO()):
            result = pretrain_a(cfg, 8, 9101, 42)
        self.assertGreater(result['gradient_updates'], 0)
        self.assertNotEqual(result['initial']['hash'], result['final']['hash'])
        self.assertGreater(len(result['loss_history']), 0)
        json.dumps(result['loss_history'])

    def test_a_matches_original_select_action_with_ample_budget(self):
        cfg, env, L, R_bs, R_sat, T_prop = frame()
        cfg.eval_budget, cfg.online_training_enabled = 1000, False
        agent, original = AAgent(cfg), LDAAgent(cfg)
        original.actors.load_state_dict(agent.actors.state_dict())
        original.delta_t = agent.delta_t
        with redirect_stdout(io.StringIO()):
            ours = agent.select_action(env, L, R_bs, R_sat, T_prop)
            reference = original.select_action(env, L, R_bs, R_sat, T_prop)
        self.assertAlmostEqual(float(ours['G1']), float(reference['G1']), places=10)
        # Equal G1 and equal first-seen tie-breaking are asserted separately so
        # a tie cannot be hidden as an approximate equivalence.
        np.testing.assert_array_equal(ours['b'], reference['b'])
        self.assertEqual(ours['candidate_audit']['baseline_selected'],
                         reference['candidate_audit']['baseline_selected'])

    def test_paired_environment_channels_are_seed_identical(self):
        cfg = config()
        streams = []
        for _ in range(2):
            np.random.seed(313)
            env = SAGINEnvironment(cfg)
            np.random.seed(313)
            streams.append([env.generate_channel_states() for _ in range(2)])
        for a, b in zip(streams[0], streams[1]):
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)


    def test_a_valid_bit_metadata_is_per_station(self):
        cfg, env, L, R_bs, R_sat, T_prop = frame(
            workload=np.array([[1e6, 12e6, 12e6], [12e6, 1e6, 1e6]]))
        cfg.eval_budget = 64
        expected = [int(np.sum(local_decisions(cfg, L)[i] == 0))
                    for i in range(cfg.I)]
        self.assertEqual(expected, [2, 1])
        agent = AAgent(cfg)
        with redirect_stdout(io.StringIO()):
            action = agent.select_action(env, L, R_bs, R_sat, T_prop)
        record = action['search_record']
        self.assertEqual(record['valid_bits_per_bs'], expected)
        self.assertEqual(record['candidate_caps'], [1 + 2 * n for n in expected])
        self.assertTrue(all(count <= cap for count, cap in zip(
            record['candidate_counts'], record['candidate_caps'])))
        self.assertNotEqual(record['valid_bits_per_bs'][0],
                            record['valid_bits_per_bs'][1])

    def test_batch_timeline_is_completed_batch_only(self):
        cfg, env, L, R_bs, R_sat, T_prop = frame()
        cfg.eval_budget = 5
        agent = BAgent(cfg)
        with redirect_stdout(io.StringIO()):
            action = agent.select_action(env, L, R_bs, R_sat, T_prop)
        record = action['search_record']
        events = record['events']
        self.assertTrue(events)
        previous_used, previous_seconds = 0, 0.0
        best_values = []
        for event in events:
            self.assertGreaterEqual(event['seconds'], previous_seconds)
            self.assertEqual(event['used_after'], previous_used + event['new'])
            if event['scored']:
                self.assertGreater(event['new'], 0)
            else:
                self.assertEqual(event['new'], 0)
            if event['best_after'] is not None:
                best_values.append(event['best_after'])
            previous_used = event['used_after']
            previous_seconds = event['seconds']
        self.assertEqual(previous_used, record['used'])
        self.assertEqual(record['used'],
                         record['search_used'] + record['fallback_used'])
        self.assertEqual(record['fallback_used'], sum(
            event['new'] for event in events
            if event['phase'] == 'fallback'))
        self.assertEqual(best_values, sorted(best_values, reverse=True))
        self.assertAlmostEqual(events[-1]['best_after'],
                               float(action['G1']), places=12)

    def test_exogenous_tape_ignores_agent_rng_consumption(self):
        cfg = config()
        tape = build_exogenous_tape(cfg, 2, 313)
        env = make_env(cfg, 313)
        first = replay_channel(env, tape[0])
        np.random.seed(999)
        np.random.random(64)
        second = replay_channel(env, tape[1])
        for actual, expected in zip(first, (tape[0]['R_bs'], tape[0]['R_sat'],
                                           tape[0]['T_prop'])):
            np.testing.assert_array_equal(actual, expected)
        for actual, expected in zip(second, (tape[1]['R_bs'], tape[1]['R_sat'],
                                            tape[1]['T_prop'])):
            np.testing.assert_array_equal(actual, expected)

    def test_method_order_rotates_by_group_and_state(self):
        methods = ['A', 'A0', 'B', 'C']
        self.assertEqual(rotate(methods, 0), methods)
        self.assertEqual(rotate(methods, 1), ['A0', 'B', 'C', 'A'])
        self.assertEqual(rotate(methods, 5), ['A0', 'B', 'C', 'A'])
        self.assertEqual(rotate(methods, 3), ['C', 'A', 'A0', 'B'])

    def test_common_snapshot_fixed_replay_and_frozen_weights(self):
        args = SimpleNamespace(
            frames=2, i=2, j=3, hidden_dim=16, device='cpu', rounds=3,
            climb_passes=4, search_seed=202405, max_oracle_bits=8,
            oracle=True, methods=['A', 'A0', 'B', 'C'], policy_seed=42,
        )
        pretrain_cfg = config(budget=8)
        with redirect_stdout(io.StringIO()):
            pretrain = pretrain_a(pretrain_cfg, 8, 9101, 42)
        self.assertGreater(pretrain['gradient_updates'], 0)
        self.assertNotEqual(pretrain['initial']['hash'],
                            pretrain['final']['hash'])
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'a.pt'
            torch.save(pretrain['state_dicts'], checkpoint)
            result = run_fixed_group(
                args, 8, 'default', 101, 7171, checkpoint, {101: pretrain})
        rows = result['rows']
        self.assertEqual(len(rows), args.frames * len(args.methods))
        meta = result['meta']
        self.assertTrue(meta['frozen'])
        self.assertEqual(meta['budget_overrun_rows'], 0)
        self.assertEqual(meta['paired_exogenous_mismatches'], 0)
        self.assertEqual(meta['oracle_reference_mismatches'], 0)
        self.assertTrue(meta['a0_matches_pretrain_initialization'])
        for state_index in sorted({row['state_index'] for row in rows}):
            state_rows = [row for row in rows
                          if row['state_index'] == state_index]
            self.assertEqual(len(state_rows), len(args.methods))
            self.assertEqual(len({row['state_hash'] for row in state_rows}), 1)
            self.assertEqual(len({row['exogenous_hash']
                                  for row in state_rows}), 1)
            self.assertEqual(len({row['oracle_G1']
                                  for row in state_rows}), 1)
            for row in state_rows:
                self.assertTrue(row['frozen'])
                self.assertLessEqual(row['used'], row['budget'])
                self.assertEqual(
                    row['used'], row['search_used'] + row['fallback_used']
                    + row['climb_used'])
                seconds = row['timeline_seconds']
                used = row['timeline_used']
                self.assertEqual(seconds, sorted(seconds))
                self.assertEqual(used, sorted(used))
                self.assertEqual(used[-1], row['used'])
                self.assertGreater(row['decision_seconds'], 0.0)
        a_row = next(row for row in rows if row['method'] == 'A')
        a0_row = next(row for row in rows if row['method'] == 'A0')
        self.assertEqual(a_row['initial_parameter_hash'],
                         a_row['final_parameter_hash'])
        self.assertEqual(a0_row['initial_parameter_hash'],
                         a0_row['final_parameter_hash'])
        self.assertNotEqual(a_row['initial_parameter_hash'],
                            a0_row['initial_parameter_hash'])

if __name__ == '__main__':
    unittest.main()
