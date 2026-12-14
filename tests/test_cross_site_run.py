"""CPU-only design and accounting checks for the cross-site ablation runner."""
from copy import deepcopy
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import ANY, Mock, call, patch

import numpy as np

from analysis import cross_site_run as runner
from analysis import run_v2_physical_v_sweep as step1
from analysis import scale_3x10_trajectory as base
from analysis.v2_milestone3_scenarios import ScenarioCase


SHA = 'a' * 64


def _case(frames=2, scenario='S1'):
    workloads = np.full((frames, 3, 10), 12e6, dtype=np.float64)
    channels = np.ones((3, 10), dtype=np.float64)
    inputs, hashes = [], []
    for frame in range(frames):
        workload = workloads[frame].copy()
        workload.flat[0] += frame * 1e6
        row = {
            'workload_bits': workload.tolist(),
            'channels': {'R_bs_bps': channels.tolist(), 'R_sat_bps': channels.tolist(),
                         'T_prop_s': channels.tolist()},
        }
        inputs.append(row)
        hashes.append(base.hash_inputs(row))
    case = SimpleNamespace(scenario=scenario, seed=42, workloads=workloads,
                           hashes=tuple(hashes))
    return case, inputs, hashes


def _rows(case, inputs, name, adaptive=True):
    rows = []
    for index, frame_input in enumerate(inputs):
        before = SHA if adaptive else None
        row = {
            'scenario': case.scenario, 'seed': case.seed, 'method': name, 'frame': index,
            'exogenous_hash': case.hashes[index],
            'workload_bits': deepcopy(frame_input['workload_bits']),
            'channels': deepcopy(frame_input['channels']),
            'physical_violations': {'bs_frequency': False},
            'physical_raw_excess': {'bs_frequency': 0.0},
            'fallback_selected': False,
            'candidate_audit': {'evaluated': [], 'baseline_selected': False},
            'search_record': {'used': 1, 'budget': 16, 'search_limit': 16,
                              'reserved_fallback': 0, 'fallback_used': 0,
                              'forecast_optional_k': 4, 'initial_G1': 10.0},
            'candidate_count': 1,
            'online_adaptation_enabled': adaptive,
            'online_updates': 0, 'online_updates_shared': 0,
            'online_updates_by_bs': [0, 0, 0], 'online_update_frame': False,
            'online_update': None,
            'parameter_sha256_before': before, 'parameter_sha256_after': before,
            'state_hash': f'state-{index}', 'after_state_hash': f'state-{index + 1}',
            'action': {
                'b': np.zeros((3, 10), dtype=int).tolist(),
                'l': np.zeros((3, 10), dtype=int).tolist(),
                'f_bs': np.zeros((3, 10), dtype=float).tolist(),
                'f_sat': np.zeros((3, 10), dtype=float).tolist(),
            },
            'G1': 1.0, 'active_score': 9.0,
        }
        if index == 0 and adaptive:
            row['initial_parameter_sha256'] = SHA
        if index == len(inputs) - 1 and adaptive:
            row['final_parameter_sha256'] = SHA
        rows.append(row)
    return rows


def _cf(frames=None):
    records = []
    for frame in (runner.CF_FRAMES if frames is None else frames):
        for snapshot in runner.CF_SNAPSHOTS:
            for ranker in runner.CF_RANKERS:
                records.append({'frame': frame, 'anchor': 4, 'snapshot': snapshot,
                                'ranker': ranker, 'phase_a': 10.0, 'final': 9.0})
    return records


class DesignTest(TestCase):
    def test_fixed_product_and_frames(self):
        jobs = list(runner.jobs())
        self.assertEqual(len(jobs), 15)
        self.assertEqual(len(set(jobs)), 15)
        self.assertEqual(set(jobs), {(scenario, seed) for scenario in runner.SCENARIOS
                                    for seed in runner.SEEDS})
        self.assertEqual(runner.ARMS, ('LocalEquiv', 'LocalEquiv_K', 'CrossPool_K',
                                       'HierAttn', 'PressureRule_K4'))
        self.assertEqual(runner.HEADED, ('LocalEquiv_K', 'CrossPool_K', 'HierAttn'))
        self.assertEqual(runner.CF_RANKERS,
                         ('LocalEquiv_K', 'CrossPool_K', 'HierAttn', 'PressureRule', 'SatDelay'))
        self.assertEqual(tuple(runner.CF_FRAMES), tuple(range(256, 512, 8)))
        self.assertEqual(len(runner.CF_FRAMES), 32)
        self.assertEqual(runner.expected_cf('S1'), 320)
        self.assertEqual(runner.expected_cf('S2'), 320)
        self.assertEqual(runner.expected_cf('legacy'), 0)

    def test_configure_matches_p0_online_and_does_not_mutate_case(self):
        cfg = step1.case_config(.3, 1)
        case = ScenarioCase('S1', 42, cfg, np.zeros((1, 3, 10)), (SHA,), legacy_tape=({},))
        configured = runner.configure(case)
        self.assertEqual(configured.completion_accounting_mode, 'unified')
        self.assertEqual(configured.completion_tolerance_bits, 1e-6)
        self.assertEqual(configured.K_p, .3)
        self.assertEqual(configured.upper_objective_mode, 'true_dpp')
        self.assertEqual(configured.resource_solver, 'coupled')
        self.assertEqual(configured.old_bs_policy, 'legacy')
        self.assertEqual(configured.channel_backend, 'legacy')
        self.assertEqual(configured.sim_frames, 1)
        self.assertTrue(configured.online_training_enabled)
        self.assertEqual(configured.eval_budget, 16)
        self.assertEqual(case.cfg.completion_accounting_mode, 'legacy')
        self.assertEqual(case.cfg.upper_objective_mode, 'linear')
        legacy = ScenarioCase('legacy', 42, cfg, np.zeros((1, 3, 10)), (SHA,), legacy_tape=({},))
        renamed = runner.configure(legacy)
        self.assertEqual(renamed.K_p, .3)
        self.assertEqual(legacy.scenario, 'legacy')

    def test_build_case_verifies_legacy_canonical_hashes(self):
        canonical = [SHA] * runner.FRAMES
        tape = tuple({'R_bs': np.ones((3, 10)), 'R_sat': np.ones((3, 10)),
                      'T_prop': np.zeros((3, 10)),
                      'rng_state': (None, np.zeros(1, dtype=np.uint8))}
                     for _ in range(runner.FRAMES))
        workloads = np.zeros((runner.FRAMES, 3, 10))
        with patch.object(runner.step1, 'prepare_case',
                          return_value=(canonical, list(canonical), workloads, tape)):
            case = runner.build_case('legacy', 42)
        self.assertEqual((case.scenario, case.seed), ('legacy', 42))
        self.assertEqual(len(case.workloads), runner.FRAMES)
        self.assertEqual(list(case.hashes), canonical)
        self.assertFalse(case.workloads.flags.writeable)
        self.assertFalse(case.legacy_tape[0]['R_bs'].flags.writeable)

    def test_build_case_checks_m3_reference_and_length(self):
        cfg = step1.case_config(.3, runner.FRAMES)
        workloads = np.zeros((runner.FRAMES, 3, 10))
        good = ScenarioCase('S1', 42, cfg, workloads, (SHA,) * runner.FRAMES,
                            legacy_tape=({},) * runner.FRAMES)
        digest = runner.m3.checksum(list(good.hashes))
        with patch.object(runner.sc, 'legacy_case', return_value=good), \
                patch.object(runner, '_m3_reference', return_value=digest) as reference:
            self.assertIs(runner.build_case('S1', 42), good)
            reference.assert_called_once_with('S1', 42)
            reference.return_value = SHA
            with self.assertRaisesRegex(ValueError, 'M3 reference changed'):
                runner.build_case('S1', 42)
        short = ScenarioCase('S1', 42, cfg, np.zeros((1, 3, 10)), (SHA,), legacy_tape=({},))
        with patch.object(runner.sc, 'legacy_case', return_value=short), \
                patch.object(runner, '_m3_reference', return_value=digest):
            with self.assertRaisesRegex(ValueError, 'length differs'):
                runner.build_case('S1', 42)


class RowVerificationTest(TestCase):
    def test_accepts_adaptive_and_pressure_rows(self):
        case, inputs, _ = _case()
        runner.verify_rows(_rows(case, inputs, 'HierAttn'), case, 'HierAttn')
        runner.verify_rows(_rows(case, inputs, 'PressureRule_K4', adaptive=False),
                           case, 'PressureRule_K4')

    def test_rejects_each_closed_loop_invariant(self):
        case, inputs, _ = _case()
        valid = _rows(case, inputs, 'HierAttn')
        mutations = (
            ('exogenous hash', lambda r: r[0].update(exogenous_hash='wrong')),
            ('physical hard violation',
             lambda r: r[0]['physical_violations'].update(bs_frequency=True)),
            ('fallback selected', lambda r: r[0].update(fallback_selected=True)),
            ('candidate budget b>16', lambda r: r[0].update(candidate_count=17)),
            ('state chain', lambda r: r[1].update(state_hash='wrong')),
            ('adaptation flag', lambda r: r[0].update(online_adaptation_enabled=False)),
            ('update', lambda r: r[0].update(online_update_frame=True)),
        )
        for label, mutate in mutations:
            rows = deepcopy(valid)
            mutate(rows)
            with self.subTest(label), self.assertRaises(ValueError):
                runner.verify_rows(rows, case, 'HierAttn')

    def test_counterfactual_product_and_records(self):
        rows = [{'search_record': {'forecast_optional_k': 4, 'initial_G1': 10.0},
                 'G1': 1.0, 'active_score': 9.0} for _ in range(512)]
        records = _cf()
        runner.verify_cf(records, rows, 'S1', 'HierAttn')
        runner.verify_cf(records, rows, 'S2', 'LocalEquiv_K')
        runner.verify_cf([], rows, 'S1', 'LocalEquiv')
        runner.verify_cf([], rows, 'legacy', 'HierAttn')
        record = runner._cf_record(256, 4, 'online', 'LocalEquiv_K',
                                   {'search_record': {'initial_G1': 5.0}, 'G1': 3.0})
        self.assertEqual(record, {'frame': 256, 'anchor': 4, 'snapshot': 'online',
                                  'ranker': 'LocalEquiv_K', 'phase_a': 5.0, 'final': 3.0})
        bad_anchor = deepcopy(records)
        bad_anchor[0]['anchor'] = 5
        with self.assertRaisesRegex(ValueError, 'anchor differs'):
            runner.verify_cf(bad_anchor, rows, 'S1', 'HierAttn')
        bad_final = deepcopy(records)
        bad_final[0]['final'] = 11.0
        with self.assertRaisesRegex(ValueError, 'final score exceeds'):
            runner.verify_cf(bad_final, rows, 'S1', 'HierAttn')
        missing = deepcopy(records)
        del missing[0]['phase_a']
        with self.assertRaisesRegex(ValueError, 'keys differ'):
            runner.verify_cf(missing, rows, 'S1', 'HierAttn')
        for key, description, value in (('phase_a', 'Phase A', 10.5), ('final', 'final', 1.0)):
            changed = deepcopy(records)
            mother_online = next(record for record in changed
                                 if record['ranker'] == 'HierAttn' and record['snapshot'] == 'online')
            mother_online[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f'mother online {description}'):
                runner.verify_cf(changed, rows, 'S1', 'HierAttn')

    def test_mother_replay_comparison(self):
        case, inputs, _ = _case()
        stored = _rows(case, inputs, 'HierAttn')
        runner.compare_replay(deepcopy(stored), stored, case, 'HierAttn')
        changed = deepcopy(stored)
        changed[0]['action']['b'][0][0] = 1
        with self.assertRaisesRegex(ValueError, 'action b differs'):
            runner.compare_replay(changed, stored, case, 'HierAttn')
        changed = deepcopy(stored)
        changed[0]['active_score'] += 1.0
        with self.assertRaisesRegex(ValueError, 'active_score differs'):
            runner.compare_replay(changed, stored, case, 'HierAttn')
        changed = deepcopy(stored)
        changed[0]['search_record']['initial_G1'] += 1.0
        with self.assertRaisesRegex(ValueError, 'initial_G1 differs'):
            runner.compare_replay(changed, stored, case, 'HierAttn')


class ArtifactTest(TestCase):
    def test_raw_round_trip_atomic_and_stale_identity(self):
        case, inputs, _ = _case()
        rows = _rows(case, inputs, 'HierAttn')
        with TemporaryDirectory() as temporary:
            out = Path(temporary)
            runner.write_raw(out, case, 'identity-1', 'HierAttn', rows, [])
            loaded, cf = runner.read_raw(out, case, 'identity-1', 'HierAttn')
            self.assertEqual(loaded, rows)
            self.assertEqual(cf, [])
            path = runner.raw_path(out, case.scenario, case.seed, 'HierAttn')
            path.write_text('{', encoding='utf-8')
            self.assertEqual(runner.read_raw(out, case, 'identity-1', 'HierAttn'), (None, []))
            runner.write_raw(out, case, 'identity-2', 'HierAttn', rows, [])
            with self.assertRaisesRegex(ValueError, 'stale or mismatched'):
                runner.read_raw(out, case, 'identity-1', 'HierAttn')

    def test_offline_delegates_after_verified_gate_is_exported(self):
        import analysis

        trace = Mock()
        fake = SimpleNamespace(run=trace.offline)
        with TemporaryDirectory() as temporary:
            out = Path(temporary)
            log = out / 'formal_gpu_gate.log'
            log.write_text('', encoding='utf-8')
            gate = {'path': 'formal_gpu_gate.log'}
            trace.run_gate.return_value = gate
            trace.verify_gate.return_value = log

            def offline(path):
                self.assertEqual(os.environ['LDA_GPU_GATE_LOG'], str(log))
                return 'offline-result'

            trace.offline.side_effect = offline
            with patch.dict(sys.modules, {'analysis.cross_site_offline': fake}), \
                    patch.object(analysis, 'cross_site_offline', fake, create=True), \
                    patch.dict(os.environ, {'LDA_GPU_GATE_LOG': 'stale'}), \
                    patch.object(runner.m3, 'gpu_environment', trace.gpu_environment), \
                    patch.object(runner.m3, 'run_gate', trace.run_gate), \
                    patch.object(runner.m3, 'verify_gate', trace.verify_gate), \
                    patch.object(runner, 'build_case', side_effect=AssertionError('online case setup')):
                result = runner.run(out, offline=True)
                trace.verify_gate.side_effect = ValueError('gate verification failed')
                with self.assertRaisesRegex(ValueError, 'gate verification failed'):
                    runner.run(out, offline=True)
            self.assertEqual(result, 'offline-result')
            self.assertEqual(trace.mock_calls, [
                call.gpu_environment(), call.run_gate(runner.ROOT, out, ANY),
                call.verify_gate(out, out, gate), call.offline(out),
                call.gpu_environment(), call.run_gate(runner.ROOT, out, ANY),
                call.verify_gate(out, out, gate),
            ])


class ArmWiringTest(TestCase):
    def test_pressure_ranker_maps_to_k4_search(self):
        import analysis

        cfg = object()
        search = SimpleNamespace(make=Mock())
        with patch.dict(sys.modules, {'analysis.cross_site_search': search}), \
                patch.object(analysis, 'cross_site_search', search, create=True):
            self.assertIs(runner.make_agent(cfg, 'PressureRule', anchor=4), search.make.return_value)
            search.make.assert_called_once_with(cfg, 'PressureRule_K4', model=None, anchor=4)

    def test_counterfactual_search_checks_budget_fallback_and_locked_anchor(self):
        cfg = step1.case_config(.3, 1)
        workload = np.full((cfg.I, cfg.J), 12e6)
        local = runner.policy.local_decisions(cfg, workload)
        eligible = local == 0
        b = eligible.astype(np.int8)
        audit = {'evaluated': [], 'baseline_selected': False}
        action = {
            'G1': 9.0, 'b': b, 'l': local, 'candidate_audit': audit,
            'search_record': {
                'used': 1, 'budget': 16, 'search_limit': 16, 'search_used': 1,
                'reserved_fallback': 0, 'fallback_used': 0, 'forecast_optional_k': 4,
                'evaluated_batches': [1], 'truncated': 0, 'duplicate_inputs': 0,
                'cache_hits': 0, 'direct_used': 0, 'fallback': audit,
                'candidate_path': [{'b': b.tolist(), 'active_score': 9.0}],
            },
            'topk_diagnostics': {'selected_k': 0, 'eligible_sat_mask': eligible,
                                 'forced_sat_mask': np.zeros_like(eligible)},
        }
        agent = SimpleNamespace(cfg=cfg, scored_candidates=1, committed_leo_by_bs=np.zeros(cfg.I),
                                limit_corrections={}, limit_excess={})
        where = ('S1', 42, 'HierAttn', 256, 'online', 'SatDelay')
        runner._check_cf_selection(agent, action, workload, 4, where)
        for key, value in (('used', 17), ('budget', 17), ('search_limit', 17),
                           ('reserved_fallback', 1), ('fallback_used', 1),
                           ('forecast_optional_k', 5)):
            changed = deepcopy(action)
            changed['search_record'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner._check_cf_selection(agent, changed, workload, 4, where)
        changed = deepcopy(action)
        changed['candidate_audit']['evaluated'] = ['MTD']
        with self.assertRaisesRegex(ValueError, 'fallback'):
            runner._check_cf_selection(agent, changed, workload, 4, where)

    def test_run_arm_binds_online_learner_except_for_pressure(self):
        case, inputs, _ = _case()
        cfg = step1.case_config(.3, len(case.workloads))
        model = __import__('torch').nn.Linear(1, 1)

        class Agent:
            def __init__(self, actors):
                self.actors = actors
                self.outputs = None
                self.committed_leo_by_bs = np.zeros(3, dtype=int)

        class Learner:
            def __init__(self, *args):
                self.args = args

        def make_agent(cfg_, name, model=None, anchor=None):
            return Agent(model)

        for name in ('HierAttn', 'PressureRule_K4'):
            rows = _rows(case, inputs, name, adaptive=name != 'PressureRule_K4')
            with patch.object(runner, 'load_model', return_value=model) as load, \
                    patch.object(runner, 'make_agent', side_effect=make_agent) as make, \
                    patch.object(runner.policy, 'make_env', return_value=object()), \
                    patch.object(runner.policy, '_play', return_value=rows) as play, \
                    patch('analysis.v2_hybrid_search.OnlineSelfDistiller', Learner):
                runner.run_arm(Path('/tmp/unused'), case, cfg, name)
            if name == 'PressureRule_K4':
                load.assert_not_called()
                self.assertIsNone(play.call_args.args[7])
                self.assertEqual(play.call_args.args[5].type, 'cpu')
            else:
                load.assert_called_once()
                self.assertIsInstance(play.call_args.args[7], Learner)
                self.assertEqual(play.call_args.args[8], False)
                self.assertIsNone(play.call_args.args[9])
            self.assertEqual(make.call_args.args[1], name)

    def test_run_arm_captures_and_verifies_preselection_actors(self):
        import torch

        case, inputs, _ = _case(frames=4)
        cfg = step1.case_config(.3, len(case.workloads))
        model = torch.nn.Linear(1, 1)
        frames = frozenset({1, 3})
        action = object()
        env = object()
        rates = (object(), object(), object())

        def make_agent(cfg_, name, model=None, anchor=None):
            def select_action(env_, workload, *rates_, t=0):
                self.assertIs(env_, env)
                np.testing.assert_array_equal(workload, case.workloads[t])
                self.assertEqual(rates_, rates)
                self.assertEqual(set(snapshots), {frame for frame in frames if frame <= t})
                if t in frames:
                    self.assertIsNot(snapshots[t], model)
                    self.assertFalse(snapshots[t].training)
                    self.assertTrue(all(not parameter.requires_grad for parameter in
                                        snapshots[t].parameters()))
                    self.assertEqual(runner._model_hash(snapshots[t]), runner._model_hash(model))
                self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))
                return action

            return SimpleNamespace(actors=model, select_action=select_action)

        def play(case_, name, cfg_, env_, agent, device, initial, learner, profile, measured):
            rows = _rows(case, inputs, name)
            rows[0]['initial_parameter_sha256'] = initial
            for t, row in enumerate(rows):
                row['parameter_sha256_before'] = runner._model_hash(agent.actors)
                self.assertIs(agent.select_action(env_, case.workloads[t], *rates, t=t), action)
                with torch.no_grad():
                    agent.actors.weight.add_(1)
                row.update(parameter_sha256_after=runner._model_hash(agent.actors),
                           online_updates=1, online_updates_shared=1,
                           online_update_frame=True, online_update={'loss': 1.0})
            rows[-1]['final_parameter_sha256'] = rows[-1]['parameter_sha256_after']
            if failure == 'before hash differs':
                snapshots[1] = snapshots[3]
            elif failure == 'incomplete online snapshots':
                del snapshots[3]
            return rows

        for failure in (None, 'before hash differs', 'incomplete online snapshots'):
            snapshots = {}
            with self.subTest(failure=failure), \
                    patch.object(runner, 'CF_FRAME_SET', frames), \
                    patch.object(runner, 'load_model', return_value=model), \
                    patch.object(runner, 'make_agent', side_effect=make_agent), \
                    patch.object(runner.policy, 'make_env', return_value=env), \
                    patch.object(runner.policy, '_play', side_effect=play), \
                    patch('analysis.v2_hybrid_search.OnlineSelfDistiller'):
                if failure:
                    with self.assertRaisesRegex(ValueError, failure):
                        runner.run_arm(Path('/tmp/unused'), case, cfg, 'HierAttn', snapshots)
                else:
                    rows = runner.run_arm(Path('/tmp/unused'), case, cfg, 'HierAttn', snapshots)
                    self.assertEqual(set(snapshots), frames)
                    for frame in frames:
                        self.assertEqual(runner._model_hash(snapshots[frame]),
                                         rows[frame]['parameter_sha256_before'])


class GroupResumeTest(TestCase):
    def test_group_reuses_live_snapshots_and_recovers_missing_ones_once(self):
        case, inputs, _ = _case()
        out, cfg = Path('/tmp/unused'), object()
        fresh = 'LocalEquiv_K'
        archived = {name: _rows(case, inputs, name, adaptive=name != runner.PRESSURE)
                    for name in runner.ARMS if name != fresh}
        captured = {name: {1: object()} for name in runner.HEADED}
        records = _cf((1,))

        def run_arm(out_, case_, cfg_, name, snapshots):
            snapshots.update(captured[name])
            if name == fresh:
                return _rows(case, inputs, name)
            return deepcopy(archived[name])

        with patch.object(runner, 'FRAMES', len(case.workloads)), \
                patch.object(runner, 'CF_FRAMES', (1,)), \
                patch.object(runner, 'CF_FRAME_SET', frozenset({1})), \
                patch.object(runner, 'configure', return_value=cfg), \
                patch.object(runner, 'read_raw', side_effect=lambda *args: (archived.get(args[-1]), [])), \
                patch.object(runner, 'run_arm', side_effect=run_arm) as run, \
                patch.object(runner, 'compare_replay', wraps=runner.compare_replay) as compare, \
                patch.object(runner, 'counterfactual', return_value=records) as cf, \
                patch.object(runner, 'write_raw') as write, patch.object(runner.m3, 'receipt'):
            runner.execute_group(case, out, 'identity')

        self.assertEqual([args[3] for args, _ in run.call_args_list],
                         [fresh, 'CrossPool_K', 'HierAttn'])
        self.assertEqual([args[3] for args, _ in compare.call_args_list], ['CrossPool_K', 'HierAttn'])
        self.assertEqual([args[3] for args, _ in cf.call_args_list], list(runner.CF_MOTHERS))
        first, second = (item.args for item in cf.call_args_list)
        self.assertIs(first[5], second[5])
        self.assertEqual(first[5], captured)
        self.assertIs(first[4]['HierAttn'], archived['HierAttn'])
        self.assertEqual(write.call_args_list, [
            call(out, case, 'identity', fresh, first[4][fresh], []),
            call(out, case, 'identity', 'HierAttn', archived['HierAttn'], records),
            call(out, case, 'identity', fresh, first[4][fresh], records),
        ])

    def test_group_rejects_resume_divergence_outside_sampled_frames(self):
        case, inputs, _ = _case()
        archived = {name: _rows(case, inputs, name, adaptive=name != runner.PRESSURE)
                    for name in runner.ARMS}
        replayed = deepcopy(archived['LocalEquiv_K'])
        replayed[0]['state_hash'] = 'different unsampled state'
        with patch.object(runner, 'CF_FRAMES', (1,)), \
                patch.object(runner, 'CF_FRAME_SET', frozenset({1})), \
                patch.object(runner, 'configure'), \
                patch.object(runner, 'read_raw', side_effect=lambda *args: (archived[args[-1]], [])), \
                patch.object(runner, 'run_arm', return_value=replayed), \
                patch.object(runner, 'counterfactual') as cf, patch.object(runner, 'write_raw') as write:
            with self.assertRaisesRegex(ValueError, 'state_hash differs'):
                runner.execute_group(case, Path('/tmp/unused'), 'identity')
        cf.assert_not_called()
        write.assert_not_called()
