"""CPU-only Milestone 2 protocol, recovery, archive, and publication tests."""
from __future__ import annotations

import copy
from collections import deque
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analysis import run_v2_milestone2_upgrade as benchmark
from analysis import v2_milestone2_offline as offline
from analysis import v2_milestone2_report as report

step1, step2 = benchmark.step1, benchmark.step2
NUMERIC = all(importlib.util.find_spec(name) is not None
              for name in ('numpy', 'torch', 'scipy', 'matplotlib'))


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


class PlanAndArchiveTests(unittest.TestCase):
    def test_formal_and_smoke_products(self):
        formal = benchmark.plan_for('run')
        self.assertEqual(len(set(formal.phase1)), 50)
        self.assertEqual(len(set(formal.phase3)), 35)
        self.assertEqual(benchmark.POLICY_MODULE, 'analysis.v2_hybrid_search')
        self.assertEqual(benchmark.NEW_METHODS, (
            'Arch1_ResMLP_topk_b16', 'Arch2_LocalEquiv_topk_b16', 'Arch4_HierAttn_topk_b16',
            'Arch4_HierAttn_hybrid_b16', 'Arch4_HierAttn_hybrid_b16_onlineSD'))
        self.assertEqual(benchmark.BUDGET, dict.fromkeys(benchmark.NEW_METHODS, 16))
        self.assertEqual(benchmark.ARCHIVED_METHODS, (
            'LDA_G1', 'COB', 'MTD', 'Heuristic_satdelay_topk_b8', 'C_trueDPP_b16',
            'A_equiv_pooled_topk_b16', 'LDA_trueDPP'))
        self.assertEqual(benchmark.UNIFIED_METHODS, (*benchmark.NEW_METHODS, *benchmark.ARCHIVED_METHODS))
        self.assertEqual(benchmark.PARETO_METHODS, (
            'LDA_G1', 'LDA_trueDPP', 'A_equiv_pooled_topk_b16', 'A_equiv_pooled_topk_b16_G1',
            'Arch4_HierAttn_hybrid_b16_onlineSD'))
        self.assertEqual(benchmark.UNIFIED_ARCHIVE_SOURCES['legacy']['LDA_G1'], 'step1')
        self.assertEqual(benchmark.UNIFIED_ARCHIVE_SOURCES['rf']['LDA_G1'], 'step2')
        self.assertEqual(benchmark.PARETO_ARCHIVE_SOURCES, {
            'LDA_G1': 'step1', 'LDA_trueDPP': 'step1', 'A_equiv_pooled_topk_b16': 'step2',
            'A_equiv_pooled_topk_b16_G1': 'step2'})
        self.assertEqual(formal.phase1, tuple(
            (arm, seed, method) for arm in ('legacy', 'rf') for seed in (42, 123, 456, 789, 1000)
            for method in benchmark.NEW_METHODS))
        self.assertEqual(formal.phase3, tuple(
            (value, seed, benchmark.FLAGSHIP) for value in (.01, .1, .3, 1., 3., 10., 100.)
            for seed in (42, 123, 456, 789, 1000)))
        command = benchmark.child_command(Path('/project'), Path('attempt'), formal, Path('request.json'))
        self.assertEqual(command[-8:], ['--stage', 'run', '--project-root', '/project', '--child',
                                        'request.json', '--attempt', 'attempt'])
        if sys.version_info >= (3, 11):
            self.assertEqual(command[1:-8], ['-B', '-P', '-m', 'analysis.run_v2_milestone2_upgrade'])
        for option in ('--policy-module', '--policy-method', '--policy-budget', '--archive-method',
                       '--pareto-method', '--policy-sha256'):
            with self.subTest(option=option), patch('sys.stderr'), self.assertRaises(SystemExit) as error:
                benchmark.main(['--stage', 'run', '--project-root', '/project', option, 'override'])
            self.assertEqual(error.exception.code, 2)
        self.assertEqual(len(set(benchmark.UNIFIED_METHODS)), 12)
        self.assertEqual(len(set(benchmark.PARETO_METHODS)), 5)
        self.assertEqual((formal.legacy_frames, formal.rf_frames, formal.epochs), (512, 128, 50))
        self.assertEqual(len([job for job in formal.phase3 if job[0] == .3]), 5)
        smoke = benchmark.plan_for('smoke')
        self.assertEqual((smoke.legacy_frames, smoke.rf_frames), (96, 128))
        self.assertEqual((report.PROFILE_START, report.PROFILE_STOP, report.LATENCY_LIMIT), (64, 96, 150))
        self.assertEqual(report.windows('rf', 128)['pass_window'], (34, 108))
        self.assertEqual(sum(benchmark.expected_update(('legacy', 42, benchmark.FLAGSHIP), frame)
                             for frame in range(64, 96)), 4)
        self.assertEqual(sum(benchmark.expected_update(('rf', 42, benchmark.FLAGSHIP), frame)
                             for frame in range(128)), 0)

    def test_child_uses_checked_source_with_explicit_data_cwd(self):
        source = step2.SOURCE
        plan = benchmark.plan_for('smoke')
        for project in (source / 'analysis', source):
            with self.subTest(project=project):
                attempt = Path('attempt')
                request = Path('gate/request.json')
                command = benchmark.child_command(project, attempt, plan, request)
                inherited = (str(project), '', '/external-rf', '.', str(source), '/dependencies')
                with patch.dict('os.environ', {'PYTHONPATH': os.pathsep.join(inherited)}):
                    env = benchmark.child_environment(project)
                self.assertEqual(env['PYTHONPATH'].split(os.pathsep),
                                 [str(source), '/external-rf', '/dependencies'])
                child = subprocess.run([*command, '--help'], cwd=project, env=env,
                                       capture_output=True, text=True)
                self.assertEqual(child.returncode, 0, child.stderr)

                _, _, output = benchmark.stage_output(plan.stage, project)
                with patch.object(Path, 'cwd', return_value=project), patch.dict('os.environ'), patch.object(
                        sys, 'dont_write_bytecode', True):
                    with patch.object(benchmark, 'policy_module'), patch.object(benchmark, 'project_module'), patch.object(
                            step2, 'attempt_directory', return_value=attempt), patch.object(
                            benchmark, 'configure_scratch'), patch.object(benchmark, 'enter_child') as enter:
                        benchmark.main(command[-8:])
                enter.assert_called_once_with(project, output, attempt, plan, request)

    def test_visible_archive_manifests_are_pinned_and_use_recovered_phase1(self):
        root = Path(__file__).resolve().parents[1]
        for rel, expected in ((step1.OUTPUT_RELATIVE, step2.STEP1_SHA),
                              (step2.OUTPUT_RELATIVE, benchmark.STEP2_SHA)):
            path = root / rel / 'manifest.json'
            if not path.exists():
                self.skipTest('checked archive manifest is absent in this checkout')
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
            doc = json.loads(path.read_bytes())
            self.assertEqual(step2.checksum(doc['identity']), doc['identity_sha256'])
            if rel == step2.OUTPUT_RELATIVE:
                self.assertNotEqual(doc['phase1']['attempt'], doc['attempt'])
                self.assertEqual(len(doc['phase1']['chunks']), 90)
                self.assertTrue(all(item['chunk']['path'].startswith(doc['phase1']['attempt'] + '/')
                                    for item in doc['phase1']['chunks']))

    def test_policy_identity_requires_the_live_snapshot(self):
        sources = {benchmark.POLICY_SOURCE: sha('actual policy'),
                   benchmark.ACTOR_SOURCE: sha('actual actor')}
        identity = {'source_sha256': sources, 'policy_module': benchmark.POLICY_MODULE,
                    'policy_sha256': sources[benchmark.POLICY_SOURCE], 'hybrid_neighbor_batch_size': 10}
        benchmark.verify_source_identity(identity, sources)
        for field, changed in (('policy_sha256', sha('old policy')), ('hybrid_neighbor_batch_size', 6),
                               ('source_sha256', dict(sources, **{benchmark.ACTOR_SOURCE: sha('old actor')}))):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'source snapshot'):
                benchmark.verify_source_identity(dict(identity, **{field: changed}), sources)

    def test_output_paths_and_seals_reject_aliases_and_mutation(self):
        with TemporaryDirectory() as path:
            project = Path(path)
            _, experiment, smoke = benchmark.stage_output('smoke', project)
            _, _, formal = benchmark.stage_output('run', project)
            self.assertEqual(formal, project / benchmark.OUTPUT_RELATIVE)
            self.assertEqual(smoke, formal / 'smoke')
            experiment.mkdir(parents=True)
            self.assertEqual(benchmark.stage_output('run', project)[-1], formal)
            with self.assertRaisesRegex(ValueError, 'canonical'):
                benchmark.stage_output('run', Path('.'))
            target = project / 'archive'
            target.mkdir()
            (experiment / 'smoke').symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'symlink'):
                benchmark.stage_output('smoke', project)
            witness = target / 'immutable.json'
            witness.write_text('unchanged')
            link = formal / 'foreign.json'
            link.hardlink_to(witness)
            with self.assertRaisesRegex(ValueError, 'hard-linked'):
                benchmark.stable_document(formal, link, {'replace': True})
            self.assertEqual(witness.read_text(), 'unchanged')
            with self.assertRaises(ValueError):
                benchmark.stable_document(formal, witness, {'replace': True})

    def test_five_seed_string_keys_roundtrip_and_resume_conflict(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            doc = {'models': {benchmark.checkpoint_key(arch, seed): {'seed': seed, 'sha': sha(str(seed))}
                              for arch in report.ARCHITECTURES for seed in step1.SEEDS},
                   'rf': dict.fromkeys(step1.SEEDS, 128),
                   'V': {f'{v:g}': v for v in step1.VALUES},
                   'mixed_keys': {'metadata': 'profile', 42: {0: 'observed'}}}
            artifact = root / 'manifest.json'
            receipt = benchmark.stable_document(root, artifact, doc, resume=False)
            self.assertEqual(str(artifact.relative_to(root)), receipt['path'])
            self.assertEqual(hashlib.sha256(artifact.read_bytes()).hexdigest(), receipt['sha256'])
            decoded = step2.read_sealed(artifact)
            self.assertEqual(decoded['rf']['1000'], 128)
            self.assertEqual(decoded['mixed_keys'], {'metadata': 'profile', '42': {'0': 'observed'}})
            self.assertEqual(benchmark.stable_document(root, artifact, doc), receipt)
            self.assertEqual(benchmark.stable_document(root, artifact, decoded), receipt)
            with self.assertRaisesRegex(ValueError, 'duplicate normalized'):
                benchmark.stable_document(root, artifact, {42: 'one', '42': 'two'})
            damaged = copy.deepcopy(doc)
            damaged['rf'][1000] = 127
            with self.assertRaisesRegex(ValueError, 'prior sealed document differs'):
                benchmark.stable_document(root, artifact, damaged)
            self.assertEqual(step2.file_receipt(root, artifact), receipt)
            artifact.write_text(artifact.read_text().replace('127', '129') + '\n')
            with self.assertRaisesRegex(ValueError, 'receipt changed'):
                step2.check_receipt(root, receipt)

    def test_sealed_phase_resume_binds_original_request_and_gate(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            attempt = root / 'attempt'
            invocation = attempt / 'invocations' / 'first'
            phase = 'phase1'
            plan = benchmark.plan_for('run')
            gate = benchmark.stable_document(root, invocation / 'gate.json', {'seed': 42})
            new_gate = benchmark.stable_document(root, invocation / 'new_gate.json', {'seed': 42})
            details = {'identity_sha256': sha('identity'), 'policy_sha256': sha('policy'),
                       'gate': gate, 'models': {'HierAttn/seed42': {}}}
            req = step2.write_sealed(root, invocation / 'request.json',
                                     dict(details, phase=phase, stage=plan.stage))
            result = {'chunks': {'V=0.3/legacy/seed42/method': {'synthetic': True}}}
            response = step2.write_sealed(root, invocation / 'response.json', {'request': req, 'data': result})
            phase_path = attempt / f'{phase}.json'
            seal = benchmark.stable_document(root, phase_path, {
                'identity_sha256': details['identity_sha256'],
                'launch': {'request': req, 'response': response},
                'result': result})
            with patch.object(benchmark, 'launch_child') as launch:
                reopened = benchmark.complete_trajectory_phase(
                    root, root, attempt, invocation, plan, phase, dict(details, gate=new_gate))
                self.assertEqual(reopened, (result, seal))
                launch.assert_not_called()
                with self.assertRaisesRegex(ValueError, 'recovery request'):
                    benchmark.complete_trajectory_phase(
                        root, root, attempt, invocation, plan, phase, dict(details, models={}))
                with self.assertRaisesRegex(ValueError, 'recovery request'):
                    benchmark.complete_trajectory_phase(
                        root, root, attempt, invocation, plan, phase,
                        dict(details, policy_sha256=sha('drift')))
            self.assertEqual(step2.file_receipt(root, phase_path), seal)

    def test_profile_and_rf_exact_gates_and_online_weight_evidence(self):
        job = ('rf', 42, benchmark.FLAGSHIP)
        frozen = {'frame': 0, 'method': benchmark.HYBRID, 'training_ms': 0.,
                  'after_state_hash': sha('state'), 'online_updates': 0}
        online = dict(frozen, method=benchmark.FLAGSHIP, decision_ms=30.)
        self.assertEqual(benchmark.exact_frames(job, [online], [frozen], rf_parity=True), 1)
        with self.assertRaises(step2.ParityError):
            benchmark.exact_frames(job, [dict(online, online_updates=1)], [frozen], rf_parity=True)
        before, after = sha('before'), sha('after')
        self.assertEqual(benchmark.check_weight_transition(
            {'parameter_sha256_before': before, 'parameter_sha256_after': before}, before, 0, job), before)
        self.assertEqual(benchmark.check_weight_transition(
            {'parameter_sha256_before': before, 'parameter_sha256_after': after}, before, 1, job), after)
        with self.assertRaisesRegex(ValueError, 'missing'):
            benchmark.check_weight_transition({}, before, 1, job)
        with self.assertRaisesRegex(ValueError, 'invalid'):
            benchmark.check_weight_transition(
                {'parameter_sha256_before': before, 'parameter_sha256_after': after}, before, 0, job)
        self.assertTrue(benchmark.other_gpu_process(['31, python, 8'], pid=30))
        self.assertFalse(benchmark.other_gpu_process(['30, python, 8'], pid=30))

    def test_before_and_during_contention_fails(self):
        names = benchmark.NEW_METHODS
        core = {'cpu': 7, 'online_siblings': [7, 27], 'quiet_threshold': .05}
        idle = {7: [0, 0, 0, 100, 0, 0, 0, 0], 27: [0, 0, 0, 100, 0, 0, 0, 0]}
        zero = {cpu: [0] * 8 for cpu in idle}
        quiet = step2.occupancy(zero, idle, [7, 27])
        counts = {7: [50, 0, 0, 50, 0, 0, 0, 0], 27: [0, 0, 0, 100, 0, 0, 0, 0]}
        during = step2.occupancy(zero, counts, [7, 27])
        accounting = {'clock_ticks_per_second': 100,
                      'self_before': [0., 0.], 'self_after': [.5, 0.],
                      'nvidia_smi_seconds': {name: {'before': 0., 'after': 0.} for name in names}}
        gpu = [{'entries': ['90, python, 8']}]
        data = dict(core=core, pid=90, affinity=[7], gpu_initial=[], accounting=accounting,
                    gpu_by_method={name: {'before': [], 'after': ['90, python, 8']} for name in names},
                    method_cpu={name: {'occupancy': during, 'self_before': [0., 0.],
                                       'self_after': [.5, 0.]} for name in names},
                    occupancy_during=during)
        acceptance = benchmark.profile_acceptance(data, core, quiet, quiet, gpu)
        self.assertEqual(acceptance['aggregate']['adjusted_unattributed_busy_fraction'], 0.)
        with self.assertRaisesRegex(benchmark.ProfileContention, 'unexpected GPU'):
            benchmark.profile_acceptance(data, core, quiet, quiet, [{'entries': ['21, other, 5']}])
        with self.assertRaisesRegex(benchmark.ProfileContention, 'busy'):
            benchmark.profile_acceptance(data, core, quiet, during, gpu)
        broken = copy.deepcopy(data)
        broken['accounting']['self_after'][0] = 0.
        with self.assertRaisesRegex(benchmark.ProfileContention, 'unattributed'):
            benchmark.profile_acceptance(broken, core, quiet, quiet, gpu)


    def test_profile_retries_only_identified_contention_without_short_poll_limit(self):
        from contextlib import contextmanager

        @contextmanager
        def acquire(root, directory, progress):
            yield {'cpu': 7}, {}, {}, []

        plan = benchmark.plan_for('smoke')
        accepted = ({}, {'response': {}}, [])
        with TemporaryDirectory() as path:
            root = Path(path)
            busy = benchmark.ProfileContention('another GPU PID')
            with patch.object(step2, 'acquire_profile_core', side_effect=acquire), patch.object(
                    step2, 'sample_core', return_value={}), patch.object(
                    benchmark, 'launch_child', side_effect=[busy] * 7 + [accepted]) as launch, patch.object(
                    benchmark, 'profile_acceptance', return_value={}), patch.object(
                    benchmark.time, 'sleep') as wait, patch('builtins.print'):
                seal, receipt = benchmark.serial_profile(root, root, root, root / 'invocation', plan, {})
                self.assertEqual(launch.call_count, 8)
                self.assertEqual(wait.call_count, 7)
                self.assertEqual(len(seal['rejected_trials']), 7)
                self.assertEqual(step2.read_sealed(step2.check_receipt(root, receipt)), seal)
            with patch.object(step2, 'acquire_profile_core', side_effect=acquire), patch.object(
                    benchmark, 'launch_child', side_effect=ValueError('invalid GPU topology')), patch.object(
                    benchmark.time, 'sleep') as wait:
                other = root / 'other_attempt'
                with self.assertRaisesRegex(ValueError, 'invalid GPU topology'):
                    benchmark.serial_profile(root, root, other, other, plan, {})
                wait.assert_not_called()


@unittest.skipUnless(NUMERIC, 'requires project Python numeric dependencies')
class SyntheticIntegrationTests(unittest.TestCase):
    def test_hybrid_ledger_replays_width_ten_and_requires_cross_site_exchange(self):
        import numpy as np
        from analysis.scale_3x10_topk_decoder import TopKDecoder

        workload = np.ones((3, 4))
        decoder = TopKDecoder(-np.arange(workload.size).reshape(workload.shape),
                              np.zeros_like(workload), workload)
        sizes = [0, 2, 3, 4, 5]
        prefixes = [decoder.prefix(k) for k in sizes]
        origin = decoder.prefix(3)
        masks = []
        for outgoing in range(3):
            for incoming in range(4, 12):
                neighbor = origin.copy()
                neighbor.ravel()[[outgoing, incoming]] = [1, 0]
                masks.append(neighbor)
        masks = masks[:10]
        winner = masks[0].copy()
        winner.ravel()[3] = 0
        path = [dict(b=b.tolist(), optional_k=k, active_score=score, move='prefix', parent_b=None,
                     parent_active_score=None, accepted_move=False)
                for b, k, score in zip(prefixes, sizes, [3., 3., 1., 3., 3.], strict=True)]
        path.extend(dict(b=b.tolist(), optional_k=3, active_score=.9 if n == 0 else 2., move='swap',
                         parent_b=origin.tolist(), parent_active_score=1.,
                         incumbent_b=(origin if n == 0 else masks[0]).tolist(),
                         incumbent_active_score=1. if n == 0 else .9, accepted_move=n == 0)
                    for n, b in enumerate(masks))
        path.append(dict(b=winner.tolist(), optional_k=4, active_score=.8, move='flip',
                         parent_b=masks[0].tolist(), parent_active_score=.9,
                         incumbent_b=masks[0].tolist(), incumbent_active_score=.9, accepted_move=True))
        zero = dict.fromkeys(('cache_hits', 'duplicate_inputs', 'truncated'), 0)
        events = [dict(zero, phase='search', scored=True, requested=n, new=n, used_after=stop,
                       best_after=score) for n, stop, score in ((5, 5, 1.), (10, 15, .9), (1, 16, .8))]
        fallback = {'evaluated': False, 'baseline_selected': False}
        counts = [r['optional_k'] for r in path]
        search = dict(zero, budget=16, search_limit=16, used=16, search_used=16, rounds=3,
                      evaluated_batches=[5, 10, 1], candidate_path=path, events=events, reserved_fallback=0,
                      fallback_used=0, direct_used=0, fallback=fallback, candidate_optional_cardinalities=counts,
                      candidate_cardinalities=counts, initial_G1=1., forecast_total_leo=3.,
                      forecast_optional_k=3, prefix_optional_cardinalities=sizes, climb_used=11,
                      neighbor_batches=[dict(proposal_origin_b=b.tolist(), proposal_origin_active_score=score,
                                             candidate_count=n)
                                        for b, score, n in ((origin, 1., 10), (masks[0], .9, 1))],
                      successful_moves=2, selected_kind='strict_improvement', stop_reason='budget_exhausted')
        row = dict(search_record=search, candidate_count=16, candidate_audit=fallback, fallback_winner=None,
                   active_score=.8, first_batch_optional_k=3, first_batch_k=3)
        validate = benchmark.validate_candidate_ledger
        self.assertEqual(validate(row, decoder, winner, benchmark.HYBRID, 'synthetic'), 2)
        same_site = origin.copy()
        same_site.ravel()[[0, 3]] = [1, 0]
        wrong = copy.deepcopy(row)
        wrong['search_record']['candidate_path'][5]['b'] = same_site.tolist()
        with self.assertRaisesRegex(ValueError, 'neighbor move'):
            validate(wrong, decoder, winner, benchmark.HYBRID, 'synthetic')
        wrong = copy.deepcopy(row)
        wrong['search_record']['candidate_path'][6]['incumbent_b'] = origin.tolist()
        with self.assertRaisesRegex(ValueError, 'neighbor move or improvement'):
            validate(wrong, decoder, winner, benchmark.HYBRID, 'synthetic')

    def test_online_replay_checks_slots_order_and_priority(self):
        import numpy as np

        replay = deque(((frame, frame % 2 == 0) for frame in range(530)), maxlen=512)
        rng = np.random.default_rng(17)
        self.assertEqual(replay[0][0], 18)
        draws = list(range(64))
        evidence = {'batch_frames': list(range(18, 82)), 'corrected_batch_count': 32, 'loss': .1}
        selector = unittest.mock.Mock(return_value=draws)
        benchmark.validate_replay_batch(replay, rng, selector, evidence, 'synthetic')
        selector.assert_called_once_with(rng, [corrected for _, corrected in replay])
        for bad_draws in ([0] * 64, list(range(63)), list(range(63)) + [512]):
            selector.return_value = bad_draws
            with self.assertRaisesRegex(ValueError, 'invalid replay slots'):
                benchmark.validate_replay_batch(replay, rng, selector, evidence, 'synthetic')
        selector.return_value = draws
        for changed in (dict(evidence, batch_frames=evidence['batch_frames'][::-1]),
                        dict(evidence, corrected_batch_count=31)):
            with self.assertRaisesRegex(ValueError, 'corrected priority'):
                benchmark.validate_replay_batch(replay, rng, selector, changed, 'synthetic')
        selector.return_value = list(range(1, 128, 2))
        uncorrected = dict(evidence, batch_frames=[replay[i][0] for i in selector.return_value],
                           corrected_batch_count=0)
        with self.assertRaisesRegex(ValueError, 'corrected priority'):
            benchmark.validate_replay_batch(replay, rng, selector, uncorrected, 'synthetic')

    def test_strict_raw_row_replays_score_and_rejects_tampering(self):
        import numpy as np
        from analysis.run_formal_3x10_unified_5seed import LIMITS
        from analysis.scale_3x10_trajectory import hash_inputs, score_replay

        cfg = step1.case_config(.3, 1)
        job = ('legacy', 42, benchmark.HYBRID)
        weight = dict(seed=42, architecture=benchmark.ARCHITECTURE[job[2]], tensor_sha256=sha('w'))
        q = np.zeros((3, 10))
        e = np.zeros(3)
        zero_ledgers = dict.fromkeys(LIMITS, 0.)
        env = SimpleNamespace(cfg=cfg, Q_bs=q, Q_sat=q, E_BS=e, sat_ledger=[], history={'Cost': [0.]})
        score = score_replay(env, (q, q, e), dict(G1=0., details={
            'true_dpp': 0., 'G1_linear': 0., 'upper_objective_mode': 'true_dpp',
            'queue_delta_bs': q, 'queue_delta_sat': q, 'energy_delta_bs': e,
            'l_proc_bs': q, 'l_proc_sat': q, 'objective_terms': {'paoi_weighted': 0.},
        }))
        fallback = {'evaluated': False, 'baseline_selected': False}
        candidate = dict(move='prefix', b=q.tolist(), optional_k=0, active_score=0., parent_b=None,
                         parent_active_score=None, accepted_move=False)
        ledger = dict.fromkeys(('reserved_fallback', 'fallback_used', 'truncated', 'duplicate_inputs',
                               'cache_hits', 'direct_used', 'climb_used', 'successful_moves'), 0)
        event = dict(phase='search', requested=1, new=1, used_after=1, best_after=0., scored=True,
                     cache_hits=0, duplicate_inputs=0, truncated=0)
        ledger.update(budget=16, search_limit=16, used=1, search_used=1, rounds=1, candidate_path=[candidate],
                      events=[event], evaluated_batches=[1], fallback=fallback, ranked_optional_flat_indices=[],
                      candidate_optional_cardinalities=[0], candidate_cardinalities=[0], initial_G1=0.,
                      forecast_total_leo=0., forecast_optional_k=0, prefix_optional_cardinalities=[0],
                      neighbor_batches=[], stop_reason='neighbors_exhausted', selected_kind='scored_prefix')
        unavailable = np.zeros_like(q, dtype=bool).tolist()
        row = dict(
            score, arm=job[0], seed=42, method=job[2], policy_seed=42, frame=0,
            compute_device='cuda:0', state_hash=sha('state'), after_state_hash=sha('next'),
            workload_bits=np.ones_like(q).tolist(), local_users=30, leo_users=0, leo_users_by_bs=[0] * 3,
            channels={'R_bs_bps': q.tolist(), 'R_sat_bps': q.tolist(), 'T_prop_s': q.tolist()},
            action={'b': q.tolist(), 'l': np.ones_like(q).tolist(), 'f_bs': q.tolist(), 'f_sat': q.tolist()},
            physical_violations=zero_ledgers, physical_raw_excess=zero_ledgers,
            solver_rounding_corrections=zero_ledgers, solver_rounding_max_raw_excess=zero_ledgers,
            bs_node_frequency_hz=e.tolist(), bs_old_node_frequency_hz=e.tolist(),
            sat_node_frequency_hz=[0.], sat_node_energy_j=[0.], bs_node_energy_j=e.tolist(),
            candidate_count=1, search_record=ledger, fallback_selected=False, fallback_winner=None,
            bs_cache={'enabled': True, 'requested': 3, 'hits': 0, 'misses': 3, 'coalesced': 0},
            candidate_audit=fallback, eligible_sat_mask=unavailable, forced_sat_mask=unavailable,
            forced_sat_users_count=0, selected_optional_k=0, selected_k=0, first_batch_k=0,
            first_batch_optional_k=0, eligible_sat_users=0, eligible_optional_users=0, ranking_source='HierAttn',
            after={'Q_bs_bits': q.tolist(), 'Q_sat_bits': q.tolist(), 'E_BS_j': e.tolist()},
            backlog_total_mbit=0., bs_virtual_queue_j=e.tolist(),
            online_updates=0, online_update_frame=False, online_updates_shared=0, online_updates_by_bs=[0] * 3,
            online_adaptation_enabled=False, replay_size=0, online_update=None, decision_ms=.1,
            training_ms=0., scoring_ms=.05, frame_elapsed_ms=.2, cost_mean_seconds=0., dnn_forward_ms=.05,
            bs_opt_ms=.02, leo_opt_ms=.01, other_ms=.02,
            parameter_sha256_before=weight['tensor_sha256'], parameter_sha256_after=weight['tensor_sha256'],
            initial_parameter_sha256=weight['tensor_sha256'], final_parameter_sha256=weight['tensor_sha256'])
        row['exogenous_hash'] = hash_inputs(row)
        spec = dict(cfg=cfg, pass_mask=None)
        hashes = [row['exogenous_hash']]
        checks = benchmark.validate_new(job, .3, spec, [row], hashes, weight, profile=True)
        self.assertEqual(checks['true_dpp_frames'], 1)
        self.assertEqual(checks['bs_cache'], {'requested': 3, 'hits': 0, 'misses': 3, 'coalesced': 0})
        for field, value, message in (
                ('exogenous_hash', sha('wrong'), 'exogenous input'),
                ('online_updates', 1, 'online update'),
                ('fallback_selected', True, 'fallback gate'),
                ('bs_cache', dict(row['bs_cache'], enabled=False), 'BS cache accounting'),
                ('bs_cache', dict(row['bs_cache'], coalesced=-1, hits=1), 'BS cache accounting'),
                ('bs_cache', dict(row['bs_cache'], requested=6, hits=3), 'BS cache accounting'),
                ('bs_cache', dict(row['bs_cache'], coalesced=1), 'BS cache accounting'),
                ('bs_cache', {}, 'missing or ambiguous'),
                ('true_dpp_posterior', 1., 'true DPP score'),
                ('sat_node_energy_j', [80.000000001], 'strict caps'),
                ('bs_node_frequency_hz', [1., 0., 0.], 'allocated resources'),
                ('selected_optional_k', 1, 'optional cardinality'),
                ('solver_rounding_corrections', dict(zero_ledgers, sat_energy=1), 'physical ledger')):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                benchmark.validate_new(job, .3, spec, [dict(row, **{field: value})], hashes, weight)

    def test_live_policies_supply_exact_b16_and_different_legal_hybrid_paths(self):
        import numpy as np
        import torch
        from analysis.run_formal_parametric_sweeps import strict_topk
        from analysis.run_search_ablation import make_env
        from analysis.scale_3x10_topk_decoder import TopKDecoder
        from analysis.scale_3x10_topk_trajectory import HEURISTIC_B8, LIMIT_NAMES, TopKAgent, _configured
        from analysis.scale_3x10_trajectory import prepare_inputs

        root = Path(__file__).resolve().parents[1]
        missing = [name for name in (benchmark.POLICY_SOURCE, benchmark.ACTOR_SOURCE)
                   if not (root / name).is_file()]
        if missing:
            self.skipTest(f'isolated assignment omits canonical production source: {", ".join(missing)}')
        from analysis import v2_hybrid_search as policy
        from core.models import v2_actors as actor

        self.assertIs(benchmark.policy_module(), policy)
        self.assertIs(benchmark.project_module(benchmark.ACTOR_MODULE, benchmark.ACTOR_SOURCE), actor)
        self.assertEqual(Path(policy.__spec__.origin), root / benchmark.POLICY_SOURCE)
        self.assertEqual(Path(actor.__spec__.origin), root / benchmark.ACTOR_SOURCE)
        sources = benchmark.source_snapshot()
        policy_sha = sources[benchmark.POLICY_SOURCE]
        self.assertEqual(policy_sha, hashlib.sha256(Path(policy.__file__).read_bytes()).hexdigest())
        flags = ['-P'] if sys.version_info >= (3, 11) else []
        bootstrap = '' if flags else 'import sys; sys.path.pop(0); '
        for project in (root / 'analysis', root):
            with self.subTest(project=project):
                child = subprocess.run(
                    [sys.executable, '-B', *flags, '-c', bootstrap
                     + 'import sys; first_path = sys.path[0]; '
                     'from analysis import run_v2_milestone2_upgrade as b; '
                     'b.policy_module(); b.project_module(b.ACTOR_MODULE, b.ACTOR_SOURCE); '
                     'print(first_path); print(b.step2.SOURCE); print(b.step2.checksum(b.source_snapshot()))'],
                    cwd=project, env=benchmark.child_environment(project), capture_output=True, text=True)
                self.assertEqual(child.returncode, 0, child.stderr)
                self.assertEqual(child.stdout.splitlines()[-3:], [str(root), str(root), step2.checksum(sources)])

        seed = 17
        cfg = step1.case_config(.3, 1)
        _, hashes, workloads, tape = step1.prepare_case(cfg, seed, 1)
        spec = dict(cfg=cfg, pass_mask=None)
        by_method = {}
        for method in benchmark.NEW_METHODS:
            with self.subTest(method=method):
                torch.manual_seed(seed)
                architecture = benchmark.ARCHITECTURE[method]
                model = actor.make_actor(architecture)
                weight = dict(offline.model_signature(model), seed=seed, architecture=architecture)
                configured = policy._configured('legacy', method, cfg, workloads, None, tape, hashes)
                job = ('legacy', seed, method)
                rows = policy._play_trajectory(
                    *job, configured, workloads, None, tape, model=model, expected_hashes=hashes,
                    profile=True, cache_enabled=True, device=torch.device('cpu'), outputs=actor.actor_outputs)
                [row] = rows
                by_method[method] = row
                self.assertEqual(row['compute_device'], 'cpu')
                self.assertGreater(row['candidate_count'], 1)
                self.assertEqual(row['search_record']['budget'], 16)
                # The scientific audit also checks the formal device label.
                audit_row = dict(row, compute_device='cuda:0')
                benchmark.validate_new(job, .3, spec, [audit_row], hashes, weight, profile=True)
                duplicate = copy.deepcopy(audit_row)
                path = duplicate['search_record']['candidate_path']
                path[1]['b'] = path[0]['b']
                with self.assertRaisesRegex(ValueError, 'duplicate candidate'):
                    benchmark.validate_new(job, .3, spec, [duplicate], hashes, weight)
                illegal = copy.deepcopy(audit_row)
                illegal['search_record']['candidate_path'][0]['b'][0][0] = 2
                with self.assertRaisesRegex(ValueError, 'illegal candidate'):
                    benchmark.validate_new(job, .3, spec, [illegal], hashes, weight)

        old, hybrid = (by_method[method] for method in (benchmark.HIER, benchmark.HYBRID))
        old_search, hybrid_search = (row['search_record'] for row in (old, hybrid))
        self.assertEqual(old_search['ranked_optional_flat_indices'], hybrid_search['ranked_optional_flat_indices'])
        local = np.asarray(old['action']['l'])
        workload = np.asarray(old['workload_bits'])
        scores = np.zeros(local.shape)
        indices = old_search['ranked_optional_flat_indices']
        scores.ravel()[indices] = np.arange(len(indices), 0, -1)
        decoder = TopKDecoder(scores, local, workload)
        old_first = decoder.first_batch(16)
        old_second = decoder.second_batch(old_first, decoder.prefix(old['first_batch_optional_k']))
        self.assertEqual([entry['b'] for entry in old_search['candidate_path']],
                         [mask.tolist() for mask in old_first + old_second])
        self.assertEqual(old_search['evaluated_batches'], [8, len(old_second)])

        # Give the previous selector the same ranking and retain its real CPU scorer.
        reference_cfg = _configured(cfg, HEURISTIC_B8, 1, None, False)
        reference_cfg.eval_budget = 16
        reference = TopKAgent(reference_cfg, HEURISTIC_B8, 5)
        reference.uses_dnn = True
        reference._dnn_probabilities = lambda *_: (None, 1. - scores / (len(indices) + 1))
        reference.limit_corrections = dict.fromkeys(LIMIT_NAMES, 0)
        reference.limit_excess = dict.fromkeys(LIMIT_NAMES, 0.)
        env = make_env(reference_cfg, seed)
        rates, inputs = prepare_inputs(env, workloads[0], tape[0])
        self.assertEqual(inputs['exogenous_hash'], hashes[0])
        with strict_topk():
            previous = reference.select_action(env, workloads[0], *rates)
        self.assertEqual(previous['search_record']['ranked_optional_flat_indices'], indices)
        self.assertEqual(previous['search_record']['evaluated_batches'], old_search['evaluated_batches'])
        self.assertEqual(previous['b'].tolist(), old['action']['b'])
        self.assertEqual(float(previous['G1']), old['active_score'])

        self.assertGreater(hybrid['candidate_count'], hybrid_search['evaluated_batches'][0])
        self.assertNotEqual(old_search['evaluated_batches'][0], hybrid_search['evaluated_batches'][0])
        self.assertNotEqual([entry['b'] for entry in old_search['candidate_path']],
                            [entry['b'] for entry in hybrid_search['candidate_path']])
        self.assertTrue(all(decoder.is_legal(entry['b']) for entry in hybrid_search['candidate_path']))

        for value in step1.VALUES:
            with self.subTest(V=value):
                settings = step1.case_config(value, 1)
                self.assertEqual(policy._configured('legacy', benchmark.FLAGSHIP, settings, workloads,
                                                    None, tape, hashes).K_p, value)
        self.assertEqual(policy.BASE_V, .3)
        launch = dict(cfg=step1.case_config(.1, 1), workloads=workloads, pass_mask=None, legacy_tape=tape)
        with self.assertRaisesRegex(ValueError, 'fixed flagship sweep'):
            benchmark.trajectory(None, ('legacy', seed, benchmark.HYBRID), launch, hashes, {})
        with self.assertRaisesRegex(ValueError, 'fixed flagship sweep'):
            benchmark.trajectory(None, ('legacy', seed, benchmark.FLAGSHIP), launch, hashes, {}, profile=True)
        replay = deque(((i, i % 3 == 0) for i in range(120)), maxlen=512)
        flags = [corrected for _, corrected in replay]
        chosen = policy.select_replay_indices(np.random.default_rng(seed), flags)
        evidence = {'batch_frames': [replay[i][0] for i in chosen],
                    'corrected_batch_count': sum(flags[i] for i in chosen), 'loss': .1}
        benchmark.validate_replay_batch(replay, np.random.default_rng(seed),
                                        policy.select_replay_indices, evidence, 'live policy')

    def test_teacher_archives_bind_committed_actions_before_pooling(self):
        import numpy as np

        with TemporaryDirectory() as directory:
            root = Path(directory)
            teachers, datasets, split_by_seed = {}, {}, {}
            for index, (base, seed) in enumerate(zip(step2.TEACHER_BASE_SEEDS, step2.TEACHER_SEEDS, strict=True)):
                path = root / f'seed{seed}' / 'labels.npz'
                path.parent.mkdir()
                states = np.full((512, 3, 186), index, dtype=np.float32)
                states[448:] += 10
                b = np.ones((512, 3, 10), dtype=np.int8)
                b[:, :, 0] = 0
                mask = np.ones_like(b, dtype=bool)
                hashes = [sha(f'teacher:{seed}/{frame}') for frame in range(512)]
                np.savez(path, states=states, best_action_b=b, offload_mask=mask, source_frames=np.arange(512),
                         train_seed=seed, eval_seed=base, channel_backend='legacy', exogenous_hashes=hashes)
                datasets[base] = states, b, mask
                evidence = [dict(arm='legacy', seed=seed, frame=frame, method=step2.TEACHER,
                                 exogenous_hash=hashes[frame], action={'b': b[frame].tolist(),
                                                                     'l': (~mask[frame]).astype(int).tolist()})
                            for frame in range(512)]
                reference = step2.checksum(hashes)
                trajectory = benchmark.stable_document(
                    root, path.with_name('trajectory.json'),
                    dict(schema=step2.SCHEMA, job=['legacy', seed, step2.TEACHER],
                         records=evidence, reference_sha256=reference))
                teachers[str(seed)] = dict(teacher_seed=seed, base_eval_seed=base, reference_sha256=reference,
                                           labels=step2.file_receipt(root, path), trajectory=trajectory)
                split_by_seed[str(base)] = {
                    label: step2.split_counts(tuple(a[s] for a in datasets[base]))
                    for label, s in (('train', slice(0, 448)), ('validation', slice(448, None)))}
            from analysis.scale_3x10_pooled_topk_training import pooled_split

            train, valid = pooled_split(datasets)
            source = {'offline': {'teachers': teachers, 'split_counts_by_base_seed': split_by_seed,
                                  'pooled_counts': {'train': step2.split_counts(train),
                                                    'validation': step2.split_counts(valid)}}}
            evaluation = {(arm, 42): tuple(sha(f'{arm}/{i}') for i in range(frames))
                          for arm, frames in step2.HORIZONS.items()}
            real_train, real_valid, provenance = offline.datasets_from_archive(root, source, evaluation)
            self.assertEqual(real_train[0][[0, 447, 448, 895, 896, 1343], 0, 0].tolist(), [0, 0, 1, 1, 2, 2])
            self.assertEqual(real_valid[0][[0, 63, 64, 127, 128, 191], 0, 0].tolist(), [10, 10, 11, 11, 12, 12])
            self.assertEqual(provenance['isolation']['teacher_unique_frames'], 1536)
            last = teachers[str(seed)]
            raw_path = root / last['trajectory']['path']
            altered = step2.read_sealed(raw_path)
            altered['records'][0]['action']['b'][0][0] = 1
            last['trajectory'] = step2.write_sealed(root, raw_path, altered)
            with self.assertRaisesRegex(ValueError, 'committed action differs'):
                offline.datasets_from_archive(root, source, evaluation)

    def test_complete_formal_summary_profiles_and_real_plots(self):
        plan = benchmark.plan_for('run')
        all_rows, pareto_data = {}, {}
        for arm, frames in (('legacy', 512), ('rf', 128)):
            for seed_idx, seed in enumerate(plan.seeds):
                for method_idx, method in enumerate(benchmark.UNIFIED_METHODS):
                    all_rows[arm, seed, method] = [
                        dict(arm=arm, seed=seed, method=method, window=window, frame_start=start,
                             frame_stop_exclusive=stop,
                             **{metric: float((1 + seed_idx) * (1 + method_idx) / 250)
                                for metric in report.UNIFIED_METRICS})
                        for window, (start, stop) in report.windows(arm, frames).items()]
        for value in plan.values:
            for seed in plan.seeds:
                for index, method in enumerate(benchmark.PARETO_METHODS):
                    pareto_data[value, seed, method] = {
                        window: {metric: 165 + index + value / 7 + seed / 2000 if metric == step1.ENERGY
                                 else .1 + value / 130 + index / 100 + seed / 10000
                                 for metric in report.PHYSICAL_METRICS} for window in step1.WINDOWS}
        unified, pairs = report.intervals(all_rows, plan, benchmark.UNIFIED_METHODS)
        pareto = report.pareto_intervals(pareto_data, plan, benchmark.PARETO_METHODS)
        self.assertEqual(len(all_rows), 120)
        self.assertEqual(len(unified), 6 * 12 * len(report.UNIFIED_METRICS))
        self.assertEqual(len(pairs), 6 * 66 * len(report.PHYSICAL_METRICS))
        self.assertEqual(len(pareto), 7 * 2 * len(report.PHYSICAL_METRICS) * 15)
        selected = next(row for row in pairs if row['method_a'] == benchmark.FLAGSHIP
                        and row['method_b'] == step2.CLIMB and row['metric'] == step1.JAIN)
        self.assertEqual(selected['n'], 5)
        self.assertIsNotNone(selected['seed_1000'])
        self.assertEqual(selected['direction'], 'below_zero')
        offline_rows = [
            dict(architecture=arch, init_seed=seed, validation_teacher_seed=teacher,
                 average_precision=.5 + index / 20, top5_precision=.4 + index / 20,
                 forward_mean_ms=.2 + index / 10, forward_p95_ms=.7 + index / 10,
                 forward_max_ms=4. if arch == 'ResMLP' and seed == 1000 else 1.7)
            for index, arch in enumerate(report.ARCHITECTURES) for seed in plan.seeds
            for teacher in (None, *step2.TEACHER_SEEDS)]
        profiles = []
        for method in benchmark.NEW_METHODS:
            job = ('legacy', 42, method)
            prefix = [dict(frame=frame, decision_ms=150. if frame % 2 else 149., frame_elapsed_ms=151.,
                           training_ms=1. if benchmark.expected_update(job, frame) else 0.,
                           dnn_forward_ms=.25, bs_opt_ms=40., leo_opt_ms=30., other_ms=5.,
                           online_updates=benchmark.expected_update(job, frame))
                      for frame in range(96)]
            profiles.append(report.profile_rows(job, prefix))
        self.assertEqual(profiles[-1]['online_updates'], 4)
        self.assertEqual(profiles[-1]['warmup_updates'], 1)
        self.assertEqual(profiles[-1]['decision_le_150_ms_rate'], 1.)
        self.assertEqual(profiles[-1]['frame_le_150_ms_rate'], 0.)
        targets = report.hard_targets(plan, offline_rows, profiles, unified, benchmark.FLAGSHIP)
        self.assertEqual(targets['status'], 'targets_unmet')
        self.assertFalse(targets['architecture_gpu_forward']['ResMLP']['met'])
        self.assertTrue(targets['flagship_serial_decision']['met'])
        self.assertEqual(targets['flagship_serial_decision']['decision_p95_ms'], 150.)
        self.assertEqual(targets['flagship_serial_decision']['decision_lt_150_ms_rate'], .5)
        self.assertEqual(targets['flagship_serial_decision']['frame_mean_ms'], 151.)
        self.assertEqual({key for key, row in targets['flagship_jain'].items() if row['primary']},
                         {'legacy/full512', 'rf/pass_window'})
        self.assertEqual(targets['flagship_jain']['legacy/second_half']['by_seed'][1000], .1)
        self.assertFalse(targets['flagship_jain']['rf/pass_window']['met'])
        exact_limits = copy.deepcopy(unified)
        for row in exact_limits:
            if row['method'] == benchmark.FLAGSHIP and row['metric'] == step1.JAIN:
                row.update(mean=.98, **{f'seed_{seed}': .98 for seed in plan.seeds})
        exact_profiles = [dict(row, decision_mean_ms=150.) for row in profiles]
        boundary = report.hard_targets(plan, offline_rows, exact_profiles, exact_limits, benchmark.FLAGSHIP)
        self.assertFalse(boundary['flagship_serial_decision']['met'])
        self.assertTrue(boundary['flagship_jain']['legacy/full512']['met'])
        self.assertTrue(boundary['flagship_jain']['rf/pass_window']['met'])
        comparisons = report.scientific_comparisons(plan, unified, pairs, benchmark.FLAGSHIP)
        self.assertEqual(len(comparisons['flagship_vs_c']), 15)
        for arm in ('legacy', 'rf'):
            judgment = comparisons['primary_window_judgments'][arm]
            self.assertFalse(judgment['flagship_observed_means_beat_c_on_all_four'])
            self.assertEqual(judgment['metrics'][step1.DELAY]['observed_mean_favors'], 'flagship')
            self.assertEqual(judgment['metrics'][step1.JAIN]['observed_mean_favors'], 'C')
            self.assertEqual(judgment['metrics'][step1.JAIN]['conclusion'], '95% CI favors C')
            self.assertEqual(judgment['metrics'][step1.JAIN]['n'], 5)
        self.assertFalse(comparisons['primary_window_judgments']['legacy'][
            'ci_shows_all_three_baseline_gaps_narrowed'])
        gap = next(row for row in comparisons['gap_change_to_lda_true_dpp']
                   if (row['arm'], row['window'], row['metric']) == ('rf', 'pass_window', step1.DELAY))
        self.assertAlmostEqual(gap['by_seed'][1000]['absolute_gap_change'], .12)
        self.assertIn('wider gap', gap['conclusion'])
        gates = {'rf_online_updates': 0, 'rf_frozen_exact_seeds': 5, 'V=.3_exact_seeds': 5,
                 'bs_cache': {'requested': 12, 'hits': 2, 'misses': 7, 'coalesced': 3,
                              'reuse_fraction': 5 / 12}}
        archives = {'step1': {'sha256': step2.STEP1_SHA}, 'step2': {'sha256': benchmark.STEP2_SHA}}
        contents = report.render_report(plan, unified, pairs, profiles, pareto, offline_rows,
                                        gates, benchmark.NEW_METHODS, targets, comparisons,
                                        archives, benchmark.ONLINE_RECIPE)
        self.assertIn('exact frozen-hybrid parity checks', contents)
        self.assertIn('beat C on all four metrics (delay, backlog, BS energy and Jain)? No.', contents)
        self.assertIn('Did the 95% CIs show narrowing of all three gaps? No.', contents)
        self.assertIn('41.7% of requests', contents)
        self.assertIn('Wins / paired n', contents)
        self.assertIn(benchmark.STEP2_SHA, contents)
        self.assertIn('trajectories matched Phase 1 exactly for 5 seeds', contents)
        self.assertIn('150 ms', contents)
        self.assertIn('180 J/station/frame', contents)
        with TemporaryDirectory() as path:
            root = Path(path)
            with patch.dict('os.environ', {'MPLCONFIGDIR': str(root / 'mpl')}):
                figures = report.render_figures(plan, offline_rows, unified, pareto,
                                                 benchmark.NEW_METHODS, benchmark.PARETO_METHODS,
                                                 benchmark.LABELS)
            artifacts = report.publish_files(root, dict(zip(
                report.TABLES, (offline_rows, unified, pairs, profiles, pareto), strict=True)), contents, figures)
            self.assertEqual(set(artifacts), {
                'report.md', 'offline_arch_comparison.csv', 'unified_ablation_summary.csv',
                'unified_pair_differences.csv', 'latency_serial_profile.csv', 'v_pareto_upgrade_summary.csv',
                'offline_architecture_ablation.png', 'offline_architecture_ablation.pdf',
                'closed_loop_search_ablation.png', 'closed_loop_search_ablation.pdf',
                'pareto_upgrade_full512.png', 'pareto_upgrade_full512.pdf',
                'pareto_upgrade_second_half.png', 'pareto_upgrade_second_half.pdf'})
            report.verify_artifacts(root, artifacts)
            with self.assertRaisesRegex(ValueError, 'receipt'):
                report.verify_artifacts(root, dict(artifacts, **{'report.md': artifacts['latency_serial_profile.csv']}))
            self.assertIn('seed_1000', (root / 'unified_pair_differences.csv').read_text().splitlines()[0])
            for name in report.FIGURES:
                self.assertTrue((root / f'{name}.png').read_bytes().startswith(b'\x89PNG'))
                self.assertTrue((root / f'{name}.pdf').read_bytes().startswith(b'%PDF'))
            for item in artifacts.values():
                self.assertTrue(step2.check_receipt(root, item).is_file())
        del all_rows['legacy', 42, benchmark.FLAGSHIP]
        with self.assertRaisesRegex(ValueError, 'unified jobs product mismatch'):
            report.intervals(all_rows, plan, benchmark.UNIFIED_METHODS)
        with self.assertRaisesRegex(ValueError, '96-frame'):
            report.profile_rows(('legacy', 42, benchmark.FLAGSHIP), prefix[64:])

    def test_chunk_exact_resume_uses_loaded_cpu_model_and_revalidates(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            cfg = SimpleNamespace(K_p=.3)
            job = ('rf', 42, benchmark.FLAGSHIP)
            spec = {'cfg': cfg, 'workloads': [1, 2], 'pass_mask': [False, True], 'legacy_tape': None}
            hashes = [sha('0'), sha('1')]
            gate = benchmark.stable_document(root, root / 'gate.json', {'synthetic': True})
            weight = dict(seed=42, architecture=benchmark.ARCHITECTURE[job[2]], tensor_sha256=sha('weight'))
            captured = []

            def policy(*args, **kwargs):
                captured.append((args, kwargs))
                return [dict(frame=n, exogenous_hash=digest) for n, digest in enumerate(hashes)]

            checks = {'frames': 2, 'true_dpp_frames': 2}
            with patch.object(offline, 'bound_model', return_value='injected CPU model'), patch.object(
                    benchmark, 'validate_new', return_value=checks) as validate:
                rows, receipts = benchmark.chunk_document(
                    root, root, sha('identity'), job, .3, spec, hashes, sha('full'), weight, 'phase1',
                    gate_ref=gate, execute=True, runner=policy)
                again, reopened = benchmark.chunk_document(
                    root, root, sha('identity'), job, .3, spec, hashes, sha('full'), weight, 'phase1')
                self.assertEqual((again, reopened), (rows, receipts))
                self.assertEqual(validate.call_count, 2)
                self.assertEqual(len(captured), 1)
                args, kwargs = captured[0]
                self.assertEqual(args[0:3], job)
                self.assertIsNot(args[3], cfg)
                self.assertEqual(args[5], [False, True])
                self.assertEqual(kwargs['expected_hashes'], hashes)
                self.assertEqual(kwargs['model'], 'injected CPU model')
                self.assertTrue(kwargs['cache_enabled'])
                with self.assertRaisesRegex(ValueError, 'sealed execution request'):
                    benchmark.chunk_document(root, root, sha('identity'), job, .3, spec,
                                             hashes[::-1], sha('full'), weight, 'phase1')
            with patch.object(benchmark, 'validate_new', return_value=dict(checks, true_dpp_frames=1)):
                with self.assertRaisesRegex(ValueError, 'prior sealed document differs'):
                    benchmark.chunk_document(root, root, sha('identity'), job, .3, spec,
                                             hashes, sha('full'), weight, 'phase1')

    def test_synthetic_offline_training_and_checkpoint_roundtrip(self):
        import numpy as np
        import torch

        class SyntheticHier(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.body = torch.nn.Linear(6, 31)

            def forward(self, states):
                output = self.body(states)
                return output[:, :30].reshape(-1, 3, 10), output[:, 30]

        random = np.random.default_rng(88)

        def dataset(n):
            states = random.random((n, 1, 6), dtype=np.float32)
            targets = random.integers(0, 2, (n, 3, 10))
            mask = random.random(targets.shape) > .1
            return states, targets, mask

        validation = dataset(192)
        training = dataset(64)
        with patch.object(offline, 'make_actor', side_effect=lambda architecture: SyntheticHier()), patch.object(
                offline, 'actor_outputs', side_effect=lambda model, states: model(states)):
            model, ranks, details = offline.fit_model('HierAttn', 42, training, validation,
                                                     epochs=2, device='cpu')
            self.assertEqual(details['optimizer_steps'], 2)
            self.assertIn(details['best_epoch'], (1, 2))
            self.assertEqual([row['validation_teacher_seed'] for row in ranks], [None, 7042, 7123, 7456])
            self.assertTrue(all(row['count_mae'] > 0 for row in ranks))
            with TemporaryDirectory() as directory:
                root = Path(directory)
                receipt = offline.save_checkpoint(root, root / 'synthetic.pt', model, 'HierAttn', 42)
                reopened = offline.bound_model(root, receipt)
                self.assertEqual(offline.model_signature(model), offline.model_signature(reopened))
                with self.assertRaisesRegex(ValueError, 'tensor signature'):
                    offline.bound_model(root, dict(receipt, tensor_sha256=sha('wrong')))


if __name__ == '__main__':
    unittest.main()
