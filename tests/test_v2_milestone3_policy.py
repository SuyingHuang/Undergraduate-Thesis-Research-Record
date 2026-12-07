"""Portable Milestone 3 policy tests with real actors and coupled allocation."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from itertools import product
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import v2_hybrid_search as accepted
from analysis import v2_milestone3_policy as policy
from analysis import run_v2_physical_step2_benchmark as step2
from analysis import scale_3x10_trajectory as base
from analysis.run_search_ablation import build_exogenous_tape
from analysis.run_v2_physical_v_sweep import case_config
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.search_ablation import parameter_summary
from core.env import SAGINEnvironment
from core.models.v2_actors import actor_outputs, make_actor
from utils.reproducibility import set_seed


SEEDS = (42, 123, 456, 789, 1000)
SHAPE = (3, 10)
CPU = torch.device('cpu')
CONTROLS = ('LDA_G1', 'MTD', 'C_trueDPP_b16', 'LDA_trueDPP')
LEGACY = (*CONTROLS, 'ResMLP_hybrid_b16', 'LocalEquiv_hybrid_b16',
          'LocalEquiv_hybrid_b16_onlineSD', 'HierAttn_hybrid_b16', 'HierAttn_hybrid_b16_onlineSD')
RF_NEW = ('ResMLP_hybrid_b16', 'ResMLP_hybrid_b16_fastSD', 'LocalEquiv_hybrid_b16',
          'LocalEquiv_hybrid_b16_fastSD', 'HierAttn_hybrid_b16_fastSD')
RF_REPLAY = (*CONTROLS, 'HierAttn_hybrid_b16')
SOURCE_HYBRID = 'Arch4_HierAttn_hybrid_b16'
VALID_LABEL_FRAMES = [frame for frame in range(34, 56) if frame not in (37, 45)]
DISTILLATION_LOSS = accepted.distillation_loss


def load_with_offload(users=1):
    load = np.full(SHAPE, 3e6)
    load.flat[:users] = 8e6
    return load


class FixtureRF(SAGINEnvironment):
    """Supply radio inputs and the pass clock while running the real queue ledgers."""

    def _init_spaceagent(self):
        self._space_adapter = object()
        self._space_start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def generate_channel_states(self):
        frame = self.frame_count
        in_pass = 34 <= frame < 108
        bs = np.full(SHAPE, 14e6)
        sat = np.full(SHAPE, 11e6 if frame in VALID_LABEL_FRAMES else 0.)
        if frame == 34:
            bs[0, :6] = 0.
        self.current_platform_rates = bs, sat, np.full(SHAPE, .006)
        self.current_platform_bs_delay = np.full(SHAPE, .003)
        self.current_uavr_power = 6. if sat.any() else 0.
        self.current_platform_relay = sat > 0
        self.current_platform_frame = {
            'reference_relay_link': {
                'communication_available': in_pass, 'tx_power_w': 10.,
                'timestamp': (self._space_start + timedelta(seconds=frame * self.cfg.tau)).isoformat(),
            },
            'decision': {},
        }
        return self.current_platform_rates

    def finalize_platform_budget(self, workload):
        return self.current_platform_rates


def rf_env(cfg, seed):
    return FixtureRF(cfg)


def make_case(scenario, loads):
    cfg = case_config(step2.BASE_V, len(loads))
    cfg.dnn_device = 'cpu'
    if scenario == 'S3':
        cfg.channel_backend = 'spaceagent'
        mask = [34 <= frame < 108 for frame in range(len(loads))]
        env = rf_env(cfg, SEEDS[0])
        hashes = []
        for frame, load in enumerate(loads):
            env.frame_count = frame
            _, inputs = base.prepare_inputs(env, load)
            hashes.append(inputs['exogenous_hash'])
        tape = None
    else:
        mask = None
        tape = build_exogenous_tape(cfg, len(loads), SEEDS[0])
        hashes = [row['exogenous_hash']
                  for row in base.exogenous_reference(cfg, loads, SEEDS[0], legacy_tape=tape)]
    return SimpleNamespace(scenario=scenario, seed=SEEDS[0], workloads=loads, cfg=cfg,
                           pass_mask=mask, legacy_tape=tape, hashes=hashes)


def tensor_hash(actor):
    return parameter_summary(SimpleNamespace(actors=actor))['hash']


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    def test_exact_method_product_and_wrong_arms(self):
        self.assertEqual(policy.S1_S2_METHODS, LEGACY)
        self.assertEqual(policy.S3_NEW_METHODS, RF_NEW)
        self.assertEqual(policy.S3_REPLAY_METHODS, RF_REPLAY)
        rejected = ('DeepSets_hybrid_b16', 'Arch3_DeepSets_hybrid_b16', SOURCE_HYBRID,
                    'Arch2_LocalEquiv_hybrid_b16_onlineSD', 'Arch4_HierAttn_hybrid_b16_fastSD',
                    'ResMLP_topk_b16', 'LocalEquiv_topk_b16', 'HierAttn_topk_b16',
                    'Arch1_ResMLP_topk_b16', 'Heuristic_satdelay_topk_b8', 'COB',
                    'ResMLP_hybrid_b16_onlineSD')
        universe = sorted(set((*LEGACY, *RF_NEW, *RF_REPLAY, *rejected)))
        cases = {s: make_case(s, [load_with_offload()]) for s in ('S1', 'S2', 'S3')}
        allowed = {('S1', False): LEGACY, ('S2', False): LEGACY,
                   ('S3', False): RF_NEW, ('S3', True): RF_REPLAY}
        observed = set()
        for (scenario, case), seed, method, archive in product(cases.items(), SEEDS, universe, (False, True)):
            case.seed = seed
            job = (scenario, seed, method, archive)
            if method in allowed.get((scenario, archive), ()):
                cfg, learning = policy._configured(case, method, archive=archive)
                schedule = next((mode for mode in ('fastSD', 'onlineSD') if method.endswith(mode)), None)
                self.assertEqual(learning, schedule, job)
                self.assertEqual(cfg.online_training_enabled,
                                 not archive and (method in ('LDA_G1', 'LDA_trueDPP') or schedule is not None),
                                 job)
                if method not in CONTROLS:
                    self.assertEqual(policy.architecture_for(method), method.split('_')[0], job)
                observed.add(job)
            else:
                with self.assertRaisesRegex(ValueError, 'assigned arm|archived treatments', msg=job):
                    if archive:
                        policy.replay_archive(case, method, [])
                    else:
                        policy.run_trajectory(case, method)
        self.assertEqual(observed, {(s, seed, m, a) for (s, a), methods in allowed.items()
                                    for seed, m in product(SEEDS, methods)})
        for method in rejected:
            with self.assertRaises(KeyError):
                policy.architecture_for(method)

    def test_sigmoid_forecast_ignores_bs_only_local_empty_and_mandatory_logits(self):
        load = np.array([[8., 8., 8., 3., 0., 8.]])
        local = np.array([[0, 0, 0, 1, 0, 0]])
        logits = np.array([[50., 0., -50., 50., 50., math.log(3.)]])
        decoder = TopKDecoder(logits, local, load, bs_ok=[[False, True, True, True, True, True]],
                              sat_ok=[[True, True, False, True, True, True]])
        self.assertEqual(decoder.ranking, (5, 1))
        self.assertEqual(policy.expected_leo_count(logits, decoder), 2.25)
        logits[~decoder.optional] *= -1
        self.assertEqual(policy.expected_leo_count(logits, decoder), 2.25)

    def check_loss(self, logits, target, mask, count):
        actual = DISTILLATION_LOSS(logits, target, mask, count)
        if count is None:
            expected = accepted.CLASSIFIER(-logits, target.to(logits), mask)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(torch.autograd.grad(actual, logits, retain_graph=True)[0][~mask],
                                        torch.zeros_like(logits[~mask])))
        return actual

    def check_frozen_input(self, case, method, actor, original, initial, rows):
        policy.verify_initial_weight(rows, {'seed': case.seed, 'architecture': method.split('_')[0],
                                            'tensor_sha256': initial}, (case.scenario, case.seed, method))
        for name, tensor in actor.state_dict().items():
            self.assertTrue(torch.equal(tensor, original[name]), name)
        self.assertFalse(actor.training)
        self.assertTrue(all(not p.requires_grad for p in actor.parameters()))
        self.assertNotEqual(rows[-1]['final_parameter_sha256'], initial)
        self.assertTrue(all(row['parameter_sha256_after'] != row['parameter_sha256_before']
                            if row['online_update_frame'] else
                            row['parameter_sha256_after'] == row['parameter_sha256_before']
                            for row in rows))

    def check_shared_training_times(self, rows):
        for row in rows:
            with self.subTest(frame=row['frame']):
                training_ms = row['training_ms']
                if row['online_update_frame']:
                    self.assertGreater(training_ms, 0.)
                else:
                    self.assertEqual(training_ms, 0.)
                self.assertGreaterEqual(row['frame_elapsed_ms'], row['decision_ms'] + training_ms)

    def test_local_online_sd_updates_at_64_then_every_eight(self):
        case = make_case('S1', [load_with_offload()] * 72)
        set_seed(case.seed, use_cuda=False)
        actor = make_actor('LocalEquiv').eval().requires_grad_(False)
        original = deepcopy(actor.state_dict())
        method = 'LocalEquiv_hybrid_b16_onlineSD'
        with patch.object(accepted, 'distillation_loss', side_effect=self.check_loss) as loss:
            rows = policy.run_trajectory(case, method, model=actor)
        updates = [row for row in rows if row['online_update_frame']]
        self.assertEqual([row['frame'] for row in updates], [63, 71])
        self.check_shared_training_times(rows)
        self.assertEqual(loss.call_count, 2)
        for call, row in zip(loss.call_args_list, updates, strict=True):
            self.assertIsNone(call.args[3])
            self.assertEqual(len(set(row['online_update']['batch_frames'])), 64)
            self.assertEqual(row['online_updates_shared'], 1)
            self.assertEqual(row['search_record']['forecast_source'], 'eligible_expected_leo_count')
        self.check_frozen_input(case, method, actor, original, tensor_hash(actor), rows)

    def test_rf_fast_sd_real_label_cadence_repeats_and_post_pass_inference(self):
        for architecture, frames in (('ResMLP', 56), ('LocalEquiv', 109), ('HierAttn', 56)):
            with self.subTest(architecture=architecture):
                loads = [load_with_offload(int(frame in VALID_LABEL_FRAMES or frame == 108))
                         for frame in range(frames)]
                loads[34] = load_with_offload(7)
                case = make_case('S3', loads)
                set_seed(case.seed, use_cuda=False)
                actor = make_actor(architecture).eval().requires_grad_(False)
                original, initial = deepcopy(actor.state_dict()), tensor_hash(actor)
                method = architecture + '_hybrid_b16_fastSD'
                inference_hashes = []

                def track_inference(model, state):
                    if torch.is_inference_mode_enabled():
                        inference_hashes.append(tensor_hash(model))
                    return actor_outputs(model, state)

                with (patch.object(policy, 'make_env', side_effect=rf_env),
                      patch.object(accepted, 'distillation_loss', side_effect=self.check_loss) as loss,
                      patch('core.models.v2_actors.actor_outputs', side_effect=track_inference)):
                    rows = policy.run_trajectory(case, method, model=actor)
                updates = [row for row in rows if row['online_update_frame']]
                self.assertEqual([row['frame'] for row in updates], [51, 55])
                self.check_shared_training_times(rows)
                self.assertEqual([row['fastsd_available_labels'] for row in updates], [16, 20])
                self.assertEqual([row['frame'] for row in rows if row['fastsd_label_sha256']],
                                 VALID_LABEL_FRAMES)
                self.assertEqual(inference_hashes, [row['parameter_sha256_before'] for row in rows])
                self.assertEqual(loss.call_count, 2)
                rng = np.random.default_rng(case.seed)
                for row, call in zip(updates, loss.call_args_list, strict=True):
                    update = row['online_update']
                    verified = VALID_LABEL_FRAMES[:row['fastsd_available_labels']]
                    flags = [rows[f]['search_record']['successful_moves'] > 0 for f in verified]
                    indices = policy.fast_replay_indices(rng, flags)
                    self.assertEqual(update['batch_indices'], indices)
                    self.assertEqual(update['batch_frames'], [verified[i] for i in indices])
                    size = len(verified)
                    self.assertEqual(len(indices), 32)
                    self.assertEqual(set(indices[:size]), set(range(size)))
                    self.assertEqual(update['distinct_batch_count'], size)
                    self.assertEqual(update['repeated_frames'], update['batch_frames'][size:])
                    logits, target, mask, count = call.args
                    self.assertEqual(count is not None, architecture == 'HierAttn')
                    np.testing.assert_array_equal(target.numpy(), [rows[f]['action']['b']
                                                                  for f in update['batch_frames']])
                    np.testing.assert_array_equal(mask.numpy(), [rows[f]['eligible_sat_mask']
                                                                for f in update['batch_frames']])
                self.assertEqual(rows[34]['forced_sat_users_count'], 6)
                self.assertGreaterEqual(rows[34]['leo_users'], 6)
                for row in rows:
                    search = row['search_record']
                    self.assertTrue(1 <= row['candidate_count'] == search['used'] <= 16)
                    self.assertEqual(search['fallback_used'] + search['reserved_fallback']
                                     + search['direct_used'], 0)
                    self.assertEqual(row['candidate_audit']['evaluated'], [])
                    self.assertEqual(row['ranking_source'], architecture)
                    self.assertFalse(any(row['solver_rounding_corrections'].values()))
                    self.assertTrue(row['true_dpp_accepted'])
                    self.assertEqual(row['online_updates_by_bs'], [0, 0, 0])
                    if row['frame'] in VALID_LABEL_FRAMES:
                        label = step2.checksum({'frame': row['frame'], 'state_hash': row['state_hash'],
                                                'b': row['action']['b'], 'eligible': row['eligible_sat_mask'],
                                                'corrected': search['successful_moves'] > 0,
                                                'exogenous_hash': row['exogenous_hash']})
                        self.assertEqual(row['fastsd_label_sha256'], label)
                self.check_frozen_input(case, method, actor, original, initial, rows)
                if frames > 108:
                    before, after = rows[33], rows[108]
                    self.assertEqual(before['parameter_sha256_before'], initial)
                    self.assertEqual(after['parameter_sha256_before'], rows[55]['parameter_sha256_after'])
                    self.assertFalse(after['pass_available'])

    def test_fast_sd_ignores_unverified_empty_and_out_of_window_labels(self):
        actor = make_actor('ResMLP')
        learner = policy._FastSelfDistiller(actor, actor_outputs, CPU, SEEDS[0])
        state = torch.zeros(1, 186)
        target = np.ones(SHAPE, dtype=np.uint8)
        mask = np.ones(SHAPE, dtype=bool)
        initial = tensor_hash(actor)
        for frame in range(34, 49):
            self.assertFalse(learner.record_commit(frame, state, target, mask, corrected=False,
                                                   verified=True, in_pass=True))
        for frame, eligible, verified, in_pass in ((33, mask, True, True), (49, mask, False, True),
                                                    (49, ~mask, True, True), (49, mask, True, False),
                                                    (108, mask, True, True)):
            self.assertFalse(learner.record_commit(frame, state, target, eligible, corrected=True,
                                                   verified=verified, in_pass=in_pass))
            self.assertEqual(learner.available_labels, 15)
            self.assertEqual(len(learner.replay), 15)
        self.assertEqual(tensor_hash(actor), initial)
        self.assertTrue(learner.record_commit(49, state, target, mask, corrected=False,
                                              verified=True, in_pass=True))
        update = learner.update()
        self.assertEqual(update['available_labels'], 16)
        self.assertEqual(update['corrected_batch_count'], 0)
        with self.assertRaisesRegex(ValueError, 'chronological'):
            learner.record_commit(49, state, target, mask, corrected=False, verified=True, in_pass=True)

    def test_raw_candidate_gate_rejects_before_scoring(self):
        case = make_case('S1', [load_with_offload()])
        cfg, _ = policy._configured(case, 'ResMLP_hybrid_b16')
        env = policy.make_env(cfg, case.seed)
        load, rates, _ = policy._inputs(case, env, 0, 'fixture')
        agent = policy._shared_agent(cfg, 'ResMLP_hybrid_b16', make_actor('ResMLP').eval(),
                                     actor_outputs, CPU, False)

        def excess(workload, queue, available):
            result = np.zeros_like(workload)
            result[-1, 0] = np.nextafter(cfg.f_max_Sat, np.inf)
            return result

        with (patch.object(agent, '_solve_leo', side_effect=excess),
              patch.object(agent, 'calculate_objective', wraps=agent.calculate_objective) as score):
            with self.assertRaisesRegex(ValueError, 'raw Top-k sat_'):
                agent.select_action(env, load, *rates)
        score.assert_not_called()
        self.assertEqual(env.frame_count, 0)

    def test_native_b16_and_exact_nonbinding_comparison(self):
        for method in ('LDA_G1', 'LDA_trueDPP'):
            with self.subTest(method=method):
                case = make_case('S2', [load_with_offload(), np.full(SHAPE, 12e6)])
                small, full = policy.run_trajectory(case, method)
                self.assertFalse(small['online_update_frame'])
                self.assertGreater(small['training_ms'], 0.)
                self.assertEqual(full['candidate_count'], 16)
                self.assertEqual(full['candidate_audit']['evaluated'], [])
                self.assertEqual(full['search_record']['fallback_used'], 0)

                cfg, _ = policy._configured(case, method)
                set_seed(case.seed, use_cuda=False)
                env = policy.make_env(cfg, case.seed)
                original = base.AuditedLDAAgent(cfg)
                load, rates, _ = policy._inputs(case, env, 0, 'fixture')
                action = original.select_action(env, load, *rates)
                observed = {**small['action'], 'active_score': small['active_score']}
                expected = {key: action[key].tolist() for key in small['action']}
                expected['active_score'] = float(action['G1'])
                self.assertIsNone(step2.first_difference(observed, expected))

    def test_archive_numpy_roundoff_bound_compares_exactly(self):
        case = make_case('S3', [load_with_offload()])
        method = step2.CLIMB
        field = 'true_dpp_inherited_roundoff_bound'
        cfg, _ = policy._configured(case, method, archive=True)
        with patch.object(base, 'make_env', side_effect=rf_env):
            source = base.execute_trajectory('rf', case.seed, method, cfg, case.workloads, case.pass_mask)
        self.assertIsInstance(source[0][field], np.float64)
        archived = json.loads(step2.json_bytes(source))
        original = deepcopy(archived)
        with patch.object(policy, 'make_env', side_effect=rf_env):
            policy.replay_archive(case, method, archived)
            self.assertEqual(archived, original)
            self.assertIs(type(archived[0][field]), float)
            altered = [{**archived[0], field: math.nextafter(archived[0][field], math.inf)}]
            with self.assertRaises(step2.ParityError) as caught:
                policy.replay_archive(case, method, altered)
        self.assertEqual(caught.exception.evidence['frame'], 0)
        self.assertEqual(caught.exception.evidence['field'], field)

    def test_archived_alias_exact_compare_and_chronological_delay_bounds(self):
        loads = [load_with_offload(0)] * 38
        loads[34] = load_with_offload(7)
        loads[34][0, :6] = 18e6
        case = make_case('S3', loads)
        cfg, _ = policy._configured(case, 'HierAttn_hybrid_b16', archive=True)
        set_seed(case.seed, use_cuda=False)
        source = accepted._play_trajectory(
            'rf', case.seed, SOURCE_HYBRID, cfg, loads, case.pass_mask, None,
            model=make_actor('HierAttn'), expected_hashes=case.hashes, profile=False,
            cache_enabled=True, device=CPU, outputs=actor_outputs, env_factory=rf_env)
        original = deepcopy(source)
        with patch.object(policy, 'make_env', side_effect=rf_env):
            enriched = policy.replay_archive(case, 'HierAttn_hybrid_b16', source)
            self.assertEqual(source, original)
            for old, new in zip(source, enriched, strict=True):
                self.assertEqual(new['archive_method'], SOURCE_HYBRID)
                self.assertEqual(new['method'], 'HierAttn_hybrid_b16')
                self.assertIsNone(step2.first_difference(old, {k: old['method'] if k == 'method'
                                                               else new[k] for k in old}))
            altered = deepcopy(source)
            altered[34]['active_score'] = math.nextafter(altered[34]['active_score'], math.inf)
            with self.assertRaises(step2.ParityError) as caught:
                policy.replay_archive(case, 'HierAttn_hybrid_b16', altered)
        self.assertEqual(caught.exception.evidence['frame'], 34)
        self.assertEqual(caught.exception.evidence['field'], 'active_score')

        prefix = enriched[:35]
        lower, upper = policy.resolve_task_delay_bounds(prefix)
        extended_lower, extended_upper = policy.resolve_task_delay_bounds(enriched)
        self.assertEqual(lower[0, 0, 8], 3.)
        self.assertEqual(upper[0, 0, 8], 3.)
        self.assertTrue(np.isnan(upper[34, 0, :6]).any())
        self.assertTrue(np.isfinite(extended_upper[34, 0, :6]).any())
        np.testing.assert_array_equal(extended_lower[:35], lower)
        for row in enriched:
            for event in row['task_delay_resolutions']:
                birth, site, user = (event[key] for key in ('task_source_frame', 'station', 'user'))
                self.assertLess(birth, row['frame'])
                self.assertEqual(event['upper_s'], (row['frame'] + 1 - birth) * cfg.tau)
                self.assertEqual(extended_upper[birth, site, user], event['upper_s'])
        invalid = deepcopy(enriched)
        invalid[35]['task_delay_resolutions'].append({
            'task_source_frame': 35, 'station': 0, 'user': 0, 'upper_s': 5.,
        })
        with self.assertRaisesRegex(ValueError, 'invalid or repeated task drain'):
            policy.resolve_task_delay_bounds(invalid)


if __name__ == '__main__':
    unittest.main()
