"""CPU unit tests for the cross-site b=16 hybrid policies.

These tests use the real SAGIN queue/energy ledger but inject a fixed channel
tape.  They never run a formal experiment.
"""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from analysis import cross_site_search as cross_site
from analysis import v2_hybrid_search as accepted
from analysis import v2_milestone3_policy as policy
from analysis import scale_3x10_trajectory as base
from analysis.run_v2_physical_v_sweep import case_config
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.search_ablation import local_decisions
from core.env import SAGINEnvironment


SHAPE = (3, 10)
SEED = 42
CPU = torch.device('cpu')
FIXED_RATES = (np.full(SHAPE, 14e6), np.full(SHAPE, 11e6), np.full(SHAPE, .006))


class FixedRatesEnv(SAGINEnvironment):
    """Keep the real ledgers while replacing the stochastic radio with one tape."""

    def generate_channel_states(self):
        # The parent call initializes the physical UAV/LEO attributes that
        # ``step`` needs.  Only the rates returned to the policy are fixed.
        super().generate_channel_states()
        return (FIXED_RATES[0].copy(), FIXED_RATES[1].copy(), FIXED_RATES[2].copy())


def load_frame():
    """Three local tasks and six nonlocal two-route tasks per station pair."""
    load = np.full(SHAPE, 3e6)
    load[0, :2] = (7.1e6, 8.2e6)
    load[1, :2] = (8.4e6, 6.9e6)
    load[2, :2] = (8.3e6, 7.5e6)
    return load


def _case(frames):
    cfg = case_config(.3, frames)
    cfg.dnn_device = 'cpu'
    cfg.channel_backend = 'legacy'
    cfg.sim_frames = frames
    cfg.online_training_enabled = False
    cfg.upper_objective_mode = 'true_dpp'
    cfg.coordinate_proposal_order = 'interleaved'
    cfg.eval_budget = accepted.BUDGET
    cfg.candidate_mode = 'tcopq'
    cfg.include_baseline_candidates = cfg.audit_baseline_candidates = False
    cfg.search_pretrain_path = None
    setattr(cfg, base.TRAJECTORY_AUDIT_FIELD, base.TRAJECTORY_AUDIT_MIXED)
    loads = [load_frame() for _ in range(frames)]

    tape_env = FixedRatesEnv(cfg)
    saved = np.random.get_state()
    np.random.seed(SEED)
    tape = []
    for _ in range(frames):
        rng_state = deepcopy(np.random.get_state())
        bs, sat, prop = tape_env.generate_channel_states()
        tape.append({'rng_state': rng_state, 'R_bs': bs.copy(),
                     'R_sat': sat.copy(), 'T_prop': prop.copy()})
    np.random.set_state(saved)

    reference = FixedRatesEnv(cfg)
    saved = np.random.get_state()
    np.random.seed(SEED)
    hashes = []
    for frame, load in enumerate(loads):
        reference.frame_count = frame
        _, inputs = base.prepare_inputs(reference, load, tape[frame])
        hashes.append(inputs['exogenous_hash'])
    np.random.set_state(saved)

    case = SimpleNamespace(scenario='S1', seed=SEED, workloads=loads, cfg=cfg,
                           pass_mask=None, legacy_tape=tape, hashes=hashes)
    return case, FixedRatesEnv(cfg)


def _run(name, frames, *, model=None, anchor=None):
    case, env = _case(frames)
    agent = cross_site.make(case.cfg, name, model=model, anchor=anchor)
    rows = policy._play(case, name, case.cfg, env, agent, CPU, None, None, False, None)
    return agent, rows


class CountActor(nn.Module):
    """A tiny actor with the count-head output contract used by v2_actors."""

    def __init__(self, count):
        super().__init__()
        self.logits = nn.Parameter(
            torch.linspace(1.7, -1.4, int(np.prod(SHAPE))).reshape(SHAPE))
        self.count = nn.Parameter(torch.tensor(float(count)))

    def forward(self, state):
        logits = self.logits.unsqueeze(0).expand(state.shape[0], -1, -1)
        return logits, self.count.reshape(1).expand(state.shape[0])


def _fixture(cfg=None):
    cfg = case_config(.3, 1) if cfg is None else cfg
    cfg.dnn_device = 'cpu'
    workload = load_frame()
    q_bs = np.array([
        [1.0e6, 2.0e6, 3.0e6, 4.0e6, 5.0e6, 6.0e6, 7.0e6, 8.0e6, 9.0e6, 1.0e7],
        [2.0e6, 3.0e6, 4.0e6, 5.0e6, 6.0e6, 7.0e6, 8.0e6, 9.0e6, 1.0e7, 1.1e7],
        [3.0e6, 4.0e6, 5.0e6, 6.0e6, 7.0e6, 8.0e6, 9.0e6, 1.0e7, 1.1e7, 1.2e7],
    ])
    env = SimpleNamespace(cfg=cfg, Q_bs=q_bs, Q_sat=np.zeros(SHAPE),
                          E_BS=np.zeros(cfg.I), T_BS_left_prev=np.zeros(cfg.I))
    return cfg, workload, q_bs, FIXED_RATES, env


def _logits(agent, env, workload, rates):
    agent._dnn_probabilities(env, workload, *rates)
    return agent.leo_logits


def _decoder(cfg, logits, workload):
    return TopKDecoder(logits, local_decisions(cfg, workload), workload)


def _inverse(perm):
    inverse = np.empty(len(perm), dtype=int)
    for position, old in enumerate(perm):
        inverse[int(old)] = position
    return inverse


def _permute_columns(array, permutations):
    array = np.asarray(array)
    return np.stack([row[perm] for row, perm in zip(array, permutations, strict=True)])


def _permute_rows(array, permutation):
    return np.stack([np.asarray(array)[old] for old in permutation])


def _map_users(users, station, inverse, users_per_station):
    return [station * users_per_station + int(inverse[user - station * users_per_station])
            for user in users]


def _map_users_across(users, old_station, new_station, users_per_station):
    return [new_station * users_per_station + (user - old_station * users_per_station)
            for user in users]


class BuildTests(unittest.TestCase):
    def test_names_model_ownership_and_anchor_validation(self):
        cfg, *_ = _fixture()
        for name in cross_site.NAMES:
            with self.subTest(name=name):
                if name in cross_site.ZERO_PARAMETER_NAMES:
                    agent = cross_site.make(cfg, name)
                    self.assertIsInstance(agent, accepted.Milestone2Agent)
                    self.assertIsNone(agent.actors)
                    self.assertIsNone(agent.outputs)
                else:
                    agent = cross_site.make(cfg, name, model=CountActor(3.0))
                    self.assertIsInstance(agent, accepted.Milestone2Agent)
                    self.assertIsNotNone(agent.actors)
        with self.assertRaisesRegex(ValueError, 'zero-parameter'):
            cross_site.make(cfg, cross_site.PressureRule_K4, model=CountActor(3.0))
        with self.assertRaisesRegex(ValueError, 'count-head'):
            cross_site.make(cfg, cross_site.LocalEquiv_K)
        with self.assertRaisesRegex(ValueError, 'unknown cross-site policy'):
            cross_site.make(cfg, 'MissingPolicy')
        for anchor in (-1, float('nan'), float('inf')):
            with self.subTest(anchor=anchor), self.assertRaisesRegex(ValueError, 'anchor'):
                cross_site.make(cfg, cross_site.PressureRule_K4, anchor=anchor)

    def test_local_equiv_uses_m3_expected_count_and_ignores_actor_head(self):
        cfg, workload, _, rates, env = _fixture()
        agent = cross_site.make(cfg, cross_site.LocalEquiv, model=CountActor(9.0))
        state, probability_bs = agent._dnn_probabilities(env, workload, *rates)
        self.assertEqual(tuple(state.shape), (1, 186))
        self.assertEqual(probability_bs.shape, SHAPE)
        local = local_decisions(cfg, workload)
        decoder = TopKDecoder(agent.leo_logits, local, workload)
        self.assertAlmostEqual(agent.forecast, policy.expected_leo_count(agent.leo_logits, decoder))
        self.assertNotAlmostEqual(agent.forecast, 9.0)
        self.assertEqual(agent.forecast_source, 'eligible_expected_leo_count')

    def test_count_head_names_use_actor_outputs(self):
        cfg, workload, _, rates, env = _fixture()
        for name in (cross_site.LocalEquiv_K, cross_site.CrossPool_K, cross_site.HierAttn):
            with self.subTest(name=name):
                agent = cross_site.make(cfg, name, model=CountActor(3.0))
                agent._dnn_probabilities(env, workload, *rates)
                self.assertAlmostEqual(agent.forecast, 3.0)
                self.assertEqual(agent.forecast_source, 'actor_count_head')
                anchored = cross_site.make(cfg, name, model=CountActor(3.0), anchor=7.0)
                anchored._dnn_probabilities(env, workload, *rates)
                self.assertAlmostEqual(anchored.forecast, 7.0)
                self.assertEqual(anchored.forecast_source, 'anchor')
                np.testing.assert_array_equal(anchored.leo_logits, agent.leo_logits)

    def test_satdelay_ranks_ascending_delay(self):
        cfg, workload, _, rates, env = _fixture()
        agent = cross_site.make(cfg, cross_site.SatDelay)
        agent._dnn_probabilities(env, workload, *rates)
        delay = workload / rates[1] + rates[2]
        np.testing.assert_allclose(agent.leo_logits, -delay)
        decoder = _decoder(cfg, agent.leo_logits, workload)
        ranked_delay = [float(delay.ravel()[user]) for user in decoder.ranking]
        self.assertEqual(ranked_delay, sorted(ranked_delay))
        self.assertAlmostEqual(
            agent.forecast, policy.expected_leo_count(agent.leo_logits, decoder))
        anchored = cross_site.make(cfg, cross_site.SatDelay, anchor=2.0)
        anchored._dnn_probabilities(env, workload, *rates)
        self.assertAlmostEqual(anchored.forecast, 2.0)
        self.assertEqual(anchored.forecast_source, 'anchor')
        np.testing.assert_array_equal(anchored.leo_logits, agent.leo_logits)


class PressureRuleTests(unittest.TestCase):
    def test_default_forecast_prefixes_and_actual_budget(self):
        for frames in (0, 3, 4, 5, 6):
            with self.subTest(frames=frames):
                agent, rows = _run(cross_site.PressureRule_K4, frames)
                self.assertEqual(len(rows), frames)
                self.assertEqual(agent.forecast, 4.0)
                for row in rows:
                    search = row['search_record']
                    self.assertEqual(search['budget'], 16)
                    self.assertEqual(search['search_limit'], 16)
                    self.assertLessEqual(row['candidate_count'], 16)
                    self.assertGreaterEqual(row['candidate_count'], 1)
                    self.assertEqual(row['candidate_count'], search['used'])
                    self.assertEqual(search['prefix_optional_cardinalities'], [0, 3, 4, 5, 6])
                    self.assertEqual(search['forecast_total_leo'], 4.0)
                    self.assertEqual(search['forecast_optional_k'], 4)
                    self.assertEqual(search['reserved_fallback'], 0)
                    self.assertEqual(search['fallback_used'], 0)
                    self.assertEqual(row['candidate_audit']['evaluated'], [])
                    self.assertEqual(row['ranking_source'], cross_site.PressureRule_K4)

    def test_anchor_overrides_only_the_locked_count(self):
        base_agent, base_rows = _run(cross_site.PressureRule_K4, 1)
        anchored, anchored_rows = _run(cross_site.PressureRule_K4, 1, anchor=6)
        base_search = base_rows[0]['search_record']
        anchored_search = anchored_rows[0]['search_record']
        self.assertEqual(anchored_search['forecast_total_leo'], 6.0)
        self.assertEqual(anchored_search['forecast_optional_k'], 6)
        self.assertEqual(anchored_search['forecast_source'], 'anchor')
        self.assertEqual(anchored_search['prefix_optional_cardinalities'], [0, 5, 6])
        np.testing.assert_array_equal(anchored.leo_logits, base_agent.leo_logits)
        np.testing.assert_array_equal(anchored_search['optional_leo_pressure'],
                                      base_search['optional_leo_pressure'])
        self.assertEqual(anchored_search['station_order'], base_search['station_order'])
        np.testing.assert_array_equal(anchored.leo_logits, base_agent.leo_logits)

    def test_pressure_within_site_permutation_equivariance(self):
        cfg, workload, q_bs, rates, env = _fixture()
        agent = cross_site.make(cfg, cross_site.PressureRule_K4)
        logits = _logits(agent, env, workload, rates)
        decoder = _decoder(cfg, logits, workload)
        order, adds, drops, _ = agent._priority(env, workload, rates, decoder, 0)

        perms = ([2, 5, 0, 7, 1, 9, 3, 4, 6, 8],
                 [4, 0, 6, 1, 8, 2, 9, 3, 5, 7],
                 [1, 3, 5, 7, 9, 0, 2, 4, 6, 8])
        workload_p = _permute_columns(workload, perms)
        q_bs_p = _permute_columns(q_bs, perms)
        rates_p = tuple(_permute_columns(rate, perms) for rate in rates)
        env_p = SimpleNamespace(cfg=cfg, Q_bs=q_bs_p, Q_sat=np.zeros(SHAPE),
                                E_BS=np.zeros(cfg.I), T_BS_left_prev=np.zeros(cfg.I))
        logits_p = _logits(agent, env_p, workload_p, rates_p)
        decoder_p = _decoder(cfg, logits_p, workload_p)
        order_p, adds_p, drops_p, _ = agent._priority(
            env_p, workload_p, rates_p, decoder_p, 0)

        self.assertEqual(order_p, order)
        for station in range(cfg.I):
            np.testing.assert_allclose(logits_p[station], logits[station][perms[station]])
            inverse = _inverse(perms[station])
            self.assertEqual(adds_p[station],
                             _map_users(adds[station], station, inverse, cfg.J))
            self.assertEqual(drops_p[station],
                             _map_users(drops[station], station, inverse, cfg.J))

    def test_pressure_cross_site_permutation_equivariance(self):
        cfg, workload, q_bs, rates, env = _fixture()
        agent = cross_site.make(cfg, cross_site.PressureRule_K4)
        logits = _logits(agent, env, workload, rates)
        decoder = _decoder(cfg, logits, workload)
        order, adds, drops, recorded = agent._priority(env, workload, rates, decoder, 0)

        permutation = [2, 0, 1]
        inverse = _inverse(permutation)
        workload_p = _permute_rows(workload, permutation)
        q_bs_p = _permute_rows(q_bs, permutation)
        rates_p = tuple(_permute_rows(rate, permutation) for rate in rates)
        env_p = SimpleNamespace(cfg=cfg, Q_bs=q_bs_p, Q_sat=np.zeros(SHAPE),
                                E_BS=np.zeros(cfg.I), T_BS_left_prev=np.zeros(cfg.I))
        logits_p = _logits(agent, env_p, workload_p, rates_p)
        decoder_p = _decoder(cfg, logits_p, workload_p)
        order_p, adds_p, drops_p, recorded_p = agent._priority(
            env_p, workload_p, rates_p, decoder_p, 0)

        self.assertEqual(order_p, [int(inverse[station]) for station in order])
        np.testing.assert_allclose(sorted(recorded_p), sorted(recorded))
        for new_station, old_station in enumerate(permutation):
            np.testing.assert_allclose(logits_p[new_station], logits[old_station])
            self.assertEqual(
                adds_p[new_station],
                _map_users_across(adds[old_station], old_station, new_station, cfg.J))
            self.assertEqual(
                drops_p[new_station],
                _map_users_across(drops[old_station], old_station, new_station, cfg.J))


class IntegrationTests(unittest.TestCase):
    def test_satdelay_and_count_head_play(self):
        cases = ((cross_site.SatDelay, None), (cross_site.HierAttn, CountActor(4.0)))
        for name, model in cases:
            with self.subTest(name=name):
                agent, rows = _run(name, 1, model=model)
                self.assertEqual(len(rows), 1)
                row = rows[0]
                search = row['search_record']
                self.assertEqual(search['budget'], 16)
                self.assertEqual(search['search_limit'], 16)
                self.assertLessEqual(row['candidate_count'], 16)
                self.assertEqual(row['candidate_count'], search['used'])
                self.assertEqual(search['reserved_fallback'], 0)
                self.assertEqual(search['fallback_used'], 0)
                self.assertEqual(row['candidate_audit']['evaluated'], [])
                self.assertEqual(row['ranking_source'], name)
                self.assertEqual(row['online_updates'], 0)


if __name__ == '__main__':
    unittest.main()
