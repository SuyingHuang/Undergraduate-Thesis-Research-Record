"""Focused protocol and failure-path tests for the Path B Step 2 runner."""
from __future__ import annotations

import copy
from collections import Counter
from contextlib import ExitStack, contextmanager
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analysis import run_v2_physical_step2_benchmark as benchmark
from analysis import run_v2_physical_v_sweep as step1


NUMERIC = all(importlib.util.find_spec(name) is not None
              for name in ('numpy', 'torch', 'scipy', 'matplotlib'))
MODERN = sys.version_info >= (3, 10)


def sha(value):
    return benchmark.checksum(value)


def sealed(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(benchmark.json_bytes({**payload, 'checksum': sha(payload)}))


class ExactParityTests(unittest.TestCase):
    def setUp(self):
        self.job = ('legacy', 42, benchmark.NATIVE)
        self.row = dict(frame=0, decision_ms=12., cost_mean_seconds=1.5, active_score=0.4,
                        channels={'T_prop_s': [[0.02]]}, action={'b': [[1]]},
                        state_hash='state', after={'E_BS_j': [10.]}, online_updates=0,
                        search_record={'used': 3, 'elapsed_seconds': .1,
                                       'timing_seconds': {'network': 12.},
                                       'events': [{'seconds': .1, 'new': 3, 'best_after': .4}]})

    def test_nested_time_changes_only(self):
        observed = copy.deepcopy(self.row)
        observed.update(decision_ms=52., leo_opt_ms=0.05)
        observed['search_record']['elapsed_seconds'] = .9
        observed['search_record']['timing_seconds'] = {'different_clock': 97.}
        observed['search_record']['events'][0]['seconds'] = .8
        self.assertEqual(benchmark.scientific_projection(observed),
                         benchmark.scientific_projection(self.row))
        if MODERN:
            self.assertEqual(benchmark.compare_frames(self.job, [observed], [self.row], frames=1), 1)

    @unittest.skipUnless(MODERN, 'uses Python 3.10 strict zip')
    def test_drift_is_exact_and_keeps_first_evidence(self):
        for path, changed in (
                ('active_score', dict(self.row, active_score=math.nextafter(.4, 1.))),
                ('cost_mean_seconds', dict(self.row, cost_mean_seconds=1.6)),
                ('channels.T_prop_s[0][0]', dict(self.row, channels={'T_prop_s': [[0.021]]})),
                ('state_hash', dict(self.row, state_hash='changed')),
                ('action.b[0][0]', dict(self.row, action={'b': [[True]]})),
                ('online_updates', dict(self.row, online_updates=1))):
            with self.subTest(field=path):
                with self.assertRaises(benchmark.ParityError) as error:
                    benchmark.compare_frames(self.job, [changed], [self.row], frames=1)
                evidence = error.exception.evidence
                self.assertEqual((evidence['seed'], evidence['frame'], evidence['field']),
                                 (42, 0, path))
                self.assertIn('observed', evidence)
                self.assertIn('expected', evidence)

    @unittest.skipUnless(MODERN, 'uses Python 3.10 strict zip')
    def test_missing_frame_and_committed_field_are_failures(self):
        with self.assertRaisesRegex(benchmark.ParityError, 'frame_count'):
            benchmark.compare_frames(self.job, [], [self.row], frames=1)
        observed = dict(self.row)
        del observed['after']
        with self.assertRaises(benchmark.ParityError) as error:
            benchmark.compare_frames(self.job, [observed], [self.row], frames=1)
        self.assertEqual(error.exception.evidence['field'], 'after')
        self.assertEqual(error.exception.evidence['observed'], '<missing>')

    @unittest.skipUnless(MODERN, 'uses Python 3.10 strict zip')
    def test_prefix_excludes_only_separately_audited_endpoint(self):
        cut = [dict(self.row, final_parameter_sha256=sha('bound'))]
        full = [self.row, dict(self.row, frame=1, final_parameter_sha256=sha('bound'))]
        self.assertEqual(benchmark.compare_frames(self.job, cut, full, frames=1, profile_prefix=True), 1)
        with self.assertRaisesRegex(benchmark.ParityError, 'frame_count'):
            benchmark.compare_frames(self.job, cut, full, frames=1)


class ArchiveAndProductTests(unittest.TestCase):
    def test_formal_and_smoke_products(self):
        formal = benchmark.plan_for('run')
        self.assertEqual(len(set(formal.unified_jobs)), 90)
        self.assertEqual(len(set(formal.ablation_jobs)), 70)
        self.assertEqual(len({job[:2] for job in formal.ablation_jobs}), 35)
        self.assertEqual(len([job for job in formal.ablation_jobs
                              if (job[0], job[2]) == (.3, benchmark.B16)]), 5)
        self.assertEqual((formal.legacy_frames, formal.rf_frames, formal.workers), (512, 128, 12))
        smoke = benchmark.plan_for('smoke')
        self.assertEqual(len(smoke.unified_jobs), 18)
        self.assertIn(34, range(smoke.rf_frames))
        self.assertIn(107, range(smoke.rf_frames))
        self.assertGreater(smoke.rf_frames, 108)
        self.assertEqual(smoke.epochs, 1)
        self.assertNotEqual(benchmark.checkpoint_name('run', 42), benchmark.checkpoint_name('smoke', 42))
        self.assertEqual(benchmark.checkpoint_name('run', 1000),
                         'v2_physical_v03_pooled_equivariant_seed1000.pt')

    def test_products_reject_duplicates_and_foreign_jobs(self):
        with self.assertRaisesRegex(ValueError, 'duplicate|product mismatch'):
            benchmark.require_product([1, 2, 2], [1, 2], 'example')
        with self.assertRaisesRegex(ValueError, 'missing=.*2.*extra=.*3'):
            benchmark.require_product([1, 3], [1, 2], 'example')

    def test_reference_requires_canonical_and_used_archive_seals(self):
        expected = sha(['frame 0', 'frame 1'])
        binding = dict(canonical_list_sha256=expected, used_list_sha256=expected)
        benchmark.verify_reference(binding, expected, 'V=0.3/seed42')
        for candidate in (sha(['frame 1', 'frame 0']), 'missing'):
            with self.assertRaisesRegex(ValueError, 'canonical reference mismatch'):
                benchmark.verify_reference(binding, candidate, 'V=0.3/seed42')
        binding['used_list_sha256'] = sha(['frame 0'])
        with self.assertRaisesRegex(ValueError, 'canonical reference mismatch'):
            benchmark.verify_reference(binding, expected, 'V=0.3/seed42')

    def test_archive_manifest_index_reads_actual_list_schema(self):
        path = benchmark.SOURCE / step1.OUTPUT_RELATIVE / 'manifest.json'
        if not path.exists():
            self.skipTest('Step1 manifest is not visible')
        import hashlib
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), benchmark.STEP1_SHA)
        manifest = benchmark.read_json(path)
        result = benchmark.archive_index(manifest)
        self.assertEqual(len(result), 175)
        self.assertEqual(len(manifest['references']), 35)
        self.assertIn((0.3, 789, benchmark.NATIVE), result)
        broken = copy.deepcopy(manifest)
        broken['chunks'][-1] = broken['chunks'][0]
        with self.assertRaisesRegex(ValueError, 'Step1 chunks product mismatch'):
            benchmark.archive_index(broken)
        broken = copy.deepcopy(manifest)
        broken['teacher_baseline_V_selection']['selected']['V'] = 1
        with self.assertRaisesRegex(ValueError, 'accepted completed physical sweep'):
            benchmark.archive_index(broken)

    @unittest.skipUnless(MODERN, 'uses Python 3.10 receipt paths')
    def test_real_relative_receipt_pattern_and_seal_fail_closed(self):
        job = (0.3, 42, benchmark.NATIVE)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            attempt = root / 'attempts' / ('0' * 32)
            path = attempt / 'chunks' / 'V=0.3' / 'seed42' / f'{benchmark.NATIVE}.json'
            reference, identity = sha('ref'), sha('identity')
            payload = dict(schema=step1.SCHEMA, identity_sha256=identity, job=list(job),
                           reference_sha256=reference, elapsed_seconds=4., records=[{}] * 512)
            sealed(path, payload)
            receipt = benchmark.file_receipt(root, path)
            item = dict(receipt=receipt, verified_input_list_sha256=reference, frames=512,
                        elapsed_seconds=4.)
            self.assertEqual(len(benchmark.archive_chunk(root, attempt, identity, job, item, reference)), 512)

            # A valid file hash and internal checksum do not rescue a wrong reference.
            sealed(path, dict(payload, reference_sha256=sha('foreign ref')))
            item['receipt'] = benchmark.file_receipt(root, path)
            with self.assertRaisesRegex(ValueError, 'input seal mismatch'):
                benchmark.archive_chunk(root, attempt, identity, job, item, reference)
            item['receipt'] = receipt
            with self.assertRaisesRegex(ValueError, 'file receipt changed'):
                benchmark.archive_chunk(root, attempt, identity, job, item, reference)
            with self.assertRaisesRegex(ValueError, 'unexpected receipt path'):
                benchmark.archive_chunk(root, attempt, identity, (0.1, 42, benchmark.NATIVE),
                                        item, reference)

    def test_observed_cpu_telemetry(self):
        self.assertEqual(benchmark.cpu_list('0-2,6,8-9'), [0, 1, 2, 6, 8, 9])
        if not MODERN:
            return
        zero = {5: [0] * 8, 19: [0] * 8}
        current = {5: [1, 0, 0, 99, 0, 0, 0, 0], 19: [0, 0, 0, 100, 0, 0, 0, 0]}
        sample = benchmark.occupancy(zero, current, [5, 19])
        benchmark.check_quiet(sample, {'cpu': 5, 'quiet_threshold': .05})
        current[19][0] = 50
        sample = benchmark.occupancy(zero, current, [5, 19])
        with self.assertRaisesRegex(ValueError, 'physical core was busy'):
            benchmark.check_quiet(sample, {'cpu': 5, 'quiet_threshold': .05})


@unittest.skipUnless(MODERN, 'uses Python 3.10 strict zip')
class ProfileCPUTests(unittest.TestCase):
    def setUp(self):
        self.core = {'cpu': 0, 'online_siblings': [0, 20], 'quiet_threshold': .05}
        self.before = self.sample(50)
        self.after = self.sample(50, pinned=3)
        self.during = self.sample(10238, pinned=8000, sibling=1)
        self.accounting = {
            'clock_ticks_per_second': 100, 'self_before': [1., .25], 'self_after': [70.875, 10.25],
            'nvidia_smi_seconds': {method: {'before': 0., 'after': 0.} for method in benchmark.METHODS},
        }
        self.accounting['nvidia_smi_seconds'][benchmark.METHODS[0]]['before'] = .125

    def sample(self, total, *, pinned=0, sibling=0, iowait=0):
        before = {0: [0] * 8, 20: [0] * 8}
        after = {0: [pinned, 0, 0, total - pinned - iowait, iowait, 0, 0, 0],
                 20: [sibling, 0, 0, total - sibling, 0, 0, 0, 0]}
        return benchmark.occupancy(before, after, self.core['online_siblings'])

    def test_busy_post_exit_is_diagnostic_and_prelaunch_still_gates(self):
        snapshot = copy.deepcopy(self.after)
        self.assertGreater(self.after['0']['busy_fraction'], .05)
        estimate = benchmark.check_profile_cpu(self.core, self.before, self.after, self.during,
                                               self.accounting)
        self.assertEqual(self.after, snapshot)
        self.assertEqual(estimate['self_seconds'], 79.875)
        self.assertEqual(estimate['nvidia_smi_seconds'], .125)
        self.assertEqual(estimate['accounted_ticks'], 8000)
        self.assertEqual(estimate['estimated_unattributed_busy_fraction'], 0.)
        with self.assertRaisesRegex(ValueError, 'physical core was busy'):
            benchmark.check_profile_cpu(self.core, self.after, self.before, self.during, self.accounting)

    def test_during_competing_sibling_and_pinned_cpu_fail(self):
        for during, error in (
                (self.sample(10238, pinned=8000, sibling=512), 'physical core was busy'),
                (self.sample(10238, pinned=8514), 'pinned CPU had unattributed busy time'),
                (self.sample(10238, pinned=8000, iowait=512), 'pinned CPU had unattributed busy time')):
            with self.subTest(error=error, during=during):
                with self.assertRaisesRegex(ValueError, error):
                    benchmark.check_profile_cpu(self.core, self.before, self.after, during, self.accounting)

    def test_tick_rate_and_exact_quiet_boundary(self):
        accounting = dict(self.accounting, clock_ticks_per_second=250)
        during = self.sample(30000, pinned=21502, sibling=1500)
        estimate = benchmark.check_profile_cpu(self.core, self.before, self.after, during, accounting)
        self.assertEqual(estimate['quantization_allowance_ticks'], 2)
        self.assertEqual(estimate['accounted_ticks'], 20000)
        self.assertEqual(estimate['estimated_unattributed_busy_fraction'], 1502 / 30000)
        self.assertEqual(estimate['adjusted_unattributed_busy_fraction'], .05)
        during = self.sample(30000, pinned=21503, sibling=1500)
        with self.assertRaisesRegex(ValueError, 'pinned CPU had unattributed busy time'):
            benchmark.check_profile_cpu(self.core, self.before, self.after, during, accounting)
        during = self.sample(10238, pinned=7998)
        estimate = benchmark.check_profile_cpu(self.core, self.before, self.after, during, self.accounting)
        self.assertEqual(estimate['estimated_unattributed_busy_fraction'], 0.)

    def test_missing_and_invalid_evidence_fails_closed(self):
        for accounting, error in (
                (None, 'missing profile CPU accounting'),
                (dict(self.accounting, clock_ticks_per_second=-1), 'invalid host CPU tick rate'),
                (dict(self.accounting, self_after=None), 'invalid getrusage CPU sample'),
                (dict(self.accounting, self_after=[70.875, math.nan]), 'invalid getrusage CPU sample'),
                (dict(self.accounting, self_after=[70.875, .125]), 'counters moved backwards'),
                (dict(self.accounting, self_after=[71., 10.25]), 'exceeds pinned CPU busy ticks'),
                (dict(self.accounting, nvidia_smi_seconds={}), 'nvidia-smi CPU accounting product mismatch')):
            with self.subTest(error=error):
                with self.assertRaisesRegex(ValueError, error):
                    benchmark.check_profile_cpu(self.core, self.before, self.after, self.during, accounting)
        for after, error in (
                ({'0': self.after['0']}, 'profile SMT observations'),
                (dict(self.after, **{'0': dict(self.after['0'], busy_fraction=0.)}), 'inconsistent'),
                (dict(self.after, **{'0': {'ticks': [0] * 8}}), 'invalid /proc/stat')):
            with self.subTest(error=error):
                with self.assertRaisesRegex(ValueError, error):
                    benchmark.check_profile_cpu(self.core, self.before, after, self.during, self.accounting)
        with self.assertRaisesRegex(ValueError, 'missing /proc/stat'):
            benchmark.occupancy({}, {}, [0])
        with self.assertRaisesRegex(ValueError, 'invalid /proc/stat'):
            benchmark.occupancy({0: [0] * 7}, {0: [1] * 7}, [0])

    def test_acquisition_waits_for_selection_and_recheck_with_parent_off_core(self):
        initial = {0, 1, 20, 21}
        affinity = initial.copy()

        def set_affinity(pid, cpus):
            affinity.clear()
            affinity.update(cpus)

        def topology(cpu):
            core = cpu % 20
            return {'cpu': cpu, 'package': 0, 'core': core, 'siblings': [core, core + 20]}

        def read_sysfs(path):
            if path.name == 'online':
                return '0-1,20-21'
            self.assertEqual(str(path), '/proc/cpuinfo')
            return 'model name: fixture'

        def recheck(core):
            self.assertEqual(affinity, {1})
            self.assertTrue(affinity.isdisjoint(core['siblings']))
            self.assertFalse((attempt / 'profile_core_before.json').exists())
            return next(samples)

        def write_fixture(root, path, document):
            sealed(path, document)
            return benchmark.file_receipt(root, path)

        def sleep(seconds):
            self.assertEqual(affinity, initial)
            delays.append(seconds)

        zero = {cpu: [0] * 8 for cpu in initial}
        busy = {cpu: [6, 0, 0, 94, 0, 0, 0, 0] for cpu in initial}
        idle = {cpu: [0, 0, 0, 100, 0, 0, 0, 0] for cpu in initial}
        samples = iter((self.sample(100, sibling=6), self.sample(100, pinned=3, iowait=2)))
        delays, events = [], []
        with TemporaryDirectory() as directory:
            attempt = Path(directory) / 'new-attempt'
            with patch.object(Path, 'read_text', read_sysfs), \
                    patch.object(benchmark.os, 'sched_getaffinity', side_effect=lambda pid: affinity.copy()), \
                    patch.object(benchmark.os, 'sched_setaffinity', side_effect=set_affinity), \
                    patch.object(benchmark, 'core_topology', side_effect=topology), \
                    patch.object(benchmark, 'cpu_ticks', side_effect=[zero, busy, zero, idle, zero, idle]), \
                    patch.object(benchmark, 'sample_core', side_effect=recheck), \
                    patch.object(benchmark, 'write_sealed', side_effect=write_fixture), \
                    patch.object(benchmark.time, 'sleep', side_effect=sleep):
                with benchmark.acquire_profile_core(
                        attempt.parent, attempt, lambda phase, **data: events.append((phase, data))) as result:
                    core, sample, accepted, rejected = result
                    self.assertEqual((affinity, core['cpu']), ({1}, 0))
                    self.assertEqual(benchmark.busy_with_iowait(sample['0']), .05)
                self.assertEqual(affinity, initial)
            expected = [.5, benchmark.PROFILE_POLL_SECONDS, .5, benchmark.PROFILE_POLL_SECONDS, .5]
            self.assertEqual(delays, expected)
            self.assertEqual([phase for phase, _ in events], ['phase2_waiting_for_quiet_core'] * 2)
            documents = [benchmark.read_sealed(benchmark.check_receipt(attempt.parent, receipt))
                         for receipt in rejected]
            self.assertEqual([item['phase'] for item in documents], ['selection', 'before_child'])
            self.assertEqual(len(documents[0]['samples']), 2)
            self.assertEqual(documents[1]['parent_affinity'], [1])
            self.assertEqual(benchmark.check_receipt(attempt.parent, accepted),
                             attempt / 'profile_core_before.json')
            self.assertFalse((attempt / 'phase2').exists())

    def test_acquisition_fails_closed_on_malformed_sample_and_restores_affinity(self):
        affinity = {0, 1, 20}
        core = {**self.core, 'parent_cpu': 1, 'siblings': [0, 20]}
        malformed = {**self.sample(100, pinned=60), '20': {'ticks': [0] * 8}}
        with TemporaryDirectory() as directory, \
                patch.object(benchmark, 'choose_quiet_core', return_value=core) as select, \
                patch.object(benchmark, 'sample_core', return_value=malformed), \
                patch.object(benchmark.os, 'sched_getaffinity', side_effect=[affinity, {1}]), \
                patch.object(benchmark.os, 'sched_setaffinity') as pin, \
                patch.object(benchmark.time, 'sleep') as sleep:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, 'invalid /proc/stat'):
                with benchmark.acquire_profile_core(root, root / 'attempt', self.fail):
                    self.fail('launched profile after invalid CPU evidence')
            self.assertEqual([call.args for call in pin.call_args_list], [(0, {1}), (0, affinity)])
            select.assert_called_once()
            sleep.assert_not_called()


def synthetic_capture(root, attempt, actual_plan, base_seed):
    import numpy as np

    seed = 7000 + base_seed
    n = actual_plan.teacher_frames
    rng = np.random.default_rng(seed)
    states = rng.uniform(0, 1, size=(n, 3, 186)).astype(np.float32)
    targets = rng.integers(0, 2, size=(n, 3, 10), dtype=np.uint8)
    mask = np.ones_like(targets, dtype=bool)
    hashes = [sha([seed, frame]) for frame in range(n)]
    folder = attempt / 'teachers' / f'seed{seed}'
    trajectory = folder / 'trajectory.json'
    reference = sha(hashes)
    sealed(trajectory, dict(schema=benchmark.SCHEMA, job=['legacy', seed, benchmark.TEACHER],
                            reference_sha256=reference, records=[
                                {'exogenous_hash': label, 'action': {'b': target.tolist(),
                                                                     'l': [[0] * 10] * 3}}
                                for label, target in zip(hashes, targets, strict=True)]))
    labels = folder / 'labels.npz'
    np.savez(labels, states=states, best_action_b=targets, offload_mask=mask,
             source_frames=np.arange(n), train_seed=seed, eval_seed=base_seed,
             exogenous_hashes=hashes, channel_backend='legacy')
    return (states, targets, mask), hashes, {
        'trajectory': benchmark.file_receipt(root, trajectory),
        'labels': benchmark.file_receipt(root, labels), 'reference_sha256': reference,
        'audit': {'frames': n, 'true_dpp_frames': n, 'online_updates': 0, 'max_raw_excess': {}},
        'teacher_seed': seed, 'base_eval_seed': base_seed,
        'recipe': benchmark.teacher_recipe(actual_plan, seed)[1],
    }


class TrainingProvenanceTests(unittest.TestCase):
    def test_per_frame_and_seed_isolation(self):
        teachers = {seed: [sha(seed), sha([seed, 1])] for seed in benchmark.TEACHER_SEEDS}
        evaluation = {('legacy', 42): [sha('legacy')], ('rf', 42): [sha('rf')]}
        result = benchmark.teacher_isolation(teachers, evaluation, 2, 2)
        self.assertEqual((result['teacher_unique_frames'], result['evaluation_unique_frames']), (6, 2))
        self.assertEqual((result['shared_frames'], result['shared_seeds']), (0, 0))
        with self.assertRaisesRegex(ValueError, 'frame hash overlap'):
            benchmark.teacher_isolation(teachers, {('rf', 42): [sha(7042)]}, 2, 1)
        with self.assertRaisesRegex(ValueError, 'seeds overlap'):
            benchmark.teacher_isolation(teachers, {('rf', 7042): [sha('unique frame')]}, 2, 1)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            benchmark.teacher_isolation(teachers, {('legacy', 42): [sha('same')] * 2}, 2, 2)

    def test_seed_binding_rejects_substitution_and_missing_endpoint(self):
        weight = {'seed': 42, 'tensor_sha256': sha('seed 42')}
        rows = [{'initial_parameter_sha256': sha('seed 42')},
                {'final_parameter_sha256': sha('seed 42')}]
        benchmark.verify_weight_use(rows, weight, ('legacy', 42, benchmark.B16))
        with self.assertRaisesRegex(ValueError, 'bound seed'):
            benchmark.verify_weight_use(rows, weight, ('legacy', 123, benchmark.B16))
        with self.assertRaisesRegex(ValueError, 'bound seed'):
            benchmark.verify_weight_use(rows[:1], weight, ('legacy', 42, benchmark.B16))
        rows[-1]['final_parameter_sha256'] = sha('unrelated frozen tensor')
        with self.assertRaisesRegex(ValueError, 'bound seed'):
            benchmark.verify_weight_use(rows, weight, ('legacy', 42, benchmark.B16))

    @unittest.skipUnless(NUMERIC and MODERN, 'requires the project Python and scientific stack')
    def test_epoch_zero_excluded_and_ties_take_earliest_trained_epoch(self):
        from analysis.scale_3x10_topk_offline import METRICS

        plan = benchmark.plan_for('run')
        metrics = dict.fromkeys(METRICS, .5)
        history = [dict(metrics, frames=192, epoch=i) for i in range(51)]
        history[0]['average_precision'] = 1.
        matrix = [dict(metrics, init_seed=42, validation_teacher_seed=seed,
                       frames=192 if seed is None else 64) for seed in (None, *benchmark.TEACHER_SEEDS)]
        details = dict(history=history, init_seed=42, shuffle_seed=42, optimizer_steps=1050, best_epoch=1)
        benchmark.validate_ranking(42, matrix, details, plan)
        for wrong_epoch in (0, 2):
            with self.assertRaisesRegex(ValueError, 'epoch selection'):
                benchmark.validate_ranking(42, matrix, dict(details, best_epoch=wrong_epoch), plan)
        with self.assertRaisesRegex(ValueError, 'validation matrix'):
            benchmark.validate_ranking(42, matrix[:-1], details, plan)

    @unittest.skipUnless(NUMERIC and MODERN, 'requires the project Python and scientific stack')
    def test_checkpoint_file_and_ordered_tensor_binding(self):
        import torch
        from core.models.equivariant_actor import EquivariantOffloadingActor

        with TemporaryDirectory() as directory:
            root = Path(directory)
            attempt = root / 'attempts' / ('a' * 32)
            path = attempt / 'checkpoints' / benchmark.checkpoint_name('smoke', 42)
            path.parent.mkdir(parents=True)
            actor = EquivariantOffloadingActor(num_bs=3, num_users=10, hidden_dim=64)
            state = actor.state_dict()
            tensor = benchmark.tensor_summary(state)
            torch.save(state, path)
            binding = dict(seed=42, file=benchmark.file_receipt(root, path), tensor_sha256=tensor)
            self.assertEqual(benchmark.bound_weight(root, attempt, 'smoke', 42, binding), path)
            with self.assertRaisesRegex(ValueError, 'checkpoint seed'):
                benchmark.bound_weight(root, attempt, 'smoke', 123, binding)
            name = next(iter(state))
            state[name] = state[name] + 1
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, 'file receipt changed'):
                benchmark.bound_weight(root, attempt, 'smoke', 42, binding)
            binding['file'] = benchmark.file_receipt(root, path)
            with self.assertRaisesRegex(ValueError, 'tensor SHA-256 differs'):
                benchmark.bound_weight(root, attempt, 'smoke', 42, binding)

    @unittest.skipUnless(NUMERIC and MODERN, 'requires the project Python and scientific stack')
    def test_synthetic_teacher_labels_drive_real_smoke_fit_and_reload(self):
        import torch
        from analysis import scale_3x10_equivariant_offline as actor
        from analysis import scale_3x10_pooled_topk_training as trainer

        plan = benchmark.plan_for('smoke')
        fingerprints = {('legacy', 42): [sha(['legacy', f]) for f in range(512)],
                        ('rf', 42): [sha(['rf', f]) for f in range(128)]}
        evaluation = [{'arm': arm, 'seed': seed, 'frame_hashes': hashes}
                      for (arm, seed), hashes in fingerprints.items()]

        # This is a fixture-driven unit test of the fit/save/reload path. The
        # public smoke and formal entry points both require the pinned GPU.
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            attempt = root / 'attempts' / ('b' * 32)
            with patch.object(benchmark, 'capture_teacher', side_effect=synthetic_capture), \
                    patch.object(actor, 'DEVICE', torch.device('cpu')), \
                    patch.object(trainer, 'DEVICE', torch.device('cpu')), \
                    patch.object(torch.cuda, 'synchronize'):
                offline = benchmark.offline_child(root, attempt, plan, evaluation)
            self.assertEqual(len(offline['ranking']), 4)
            self.assertEqual(offline['models']['42']['best_epoch'], 1)
            self.assertEqual(len(benchmark.validate_offline(root, attempt, plan, offline, fingerprints)), 8)
            tampered = copy.deepcopy(offline)
            tampered['pooled_counts']['train']['frames'] -= 1
            with self.assertRaisesRegex(ValueError, 'pooled split counts'):
                benchmark.validate_offline(root, attempt, plan, tampered, fingerprints)


@unittest.skipUnless(NUMERIC and MODERN, 'requires the project Python and scientific stack')
class OfflineRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from analysis.run_scale_3x10_true_dpp import GPU_UUID, SCALES, arm_config
        from analysis.run_solver_objective_audit import atomic_json
        from analysis.scale_3x10_topk_offline import METRICS
        from config import SystemConfig
        from core.models.equivariant_actor import EquivariantOffloadingActor

        workspace = TemporaryDirectory()
        cls.addClassCleanup(workspace.cleanup)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.project = Path(workspace.name).resolve()
        cls.root = cls.project / benchmark.OUTPUT_RELATIVE
        cls.prior = cls.root / 'attempts' / ('a' * 32)
        cls.prior.mkdir(parents=True)
        cls.plan = plan = benchmark.plan_for('run')
        cls.fingerprints = {(arm, seed): tuple(sha([arm, seed, frame]) for frame in range(frames))
                            for arm, frames in benchmark.HORIZONS.items() for seed in plan.seeds}
        cls.rf_binding = {'protocol_sha256': sha('protocol'), 'scene_sha256': sha('scene'),
                          'snapshot_manifest_sha256': sha('snapshot'), 'calibration_scales': SCALES}
        rf = arm_config(SystemConfig())
        rf.sim_frames, rf.channel_backend = plan.rf_frames, 'spaceagent'
        rf.spaceagent_root, rf.spaceagent_scenario = str(cls.project / 'snapshot'), str(cls.project / 'scenario')
        for key, value in SCALES.items():
            setattr(rf, key, value)
        rf = benchmark.apply_physical(rf, benchmark.BASE_V)
        rf.online_training_enabled = False
        legacy = step1.case_config(benchmark.BASE_V, plan.legacy_frames)
        cls.specs = {(arm, seed): {'cfg': cfg} for arm, cfg in (('legacy', legacy), ('rf', rf))
                     for seed in plan.seeds}
        cls.archive = {'identity_sha256': sha('step1'), 'manifest': {'sha256': benchmark.STEP1_SHA},
                       'references': {}}
        for seed in plan.seeds:
            digest = sha(list(cls.fingerprints['legacy', seed]))
            cls.archive['references'][step1.case_id(benchmark.BASE_V, seed)] = {
                'canonical_list_sha256': digest, 'used_list_sha256': digest}
        with patch.dict(os.environ, step1.MATH_ENV):
            cls.fields = benchmark.identity_fields(cls.project, cls.root, plan, cls.specs, cls.archive, {})
        cls.sources = benchmark.source_snapshot()
        old_sources = {**cls.sources, **{key: sha(key) for key in benchmark.RECOVERY_SOURCE_FILES}}
        cls.weights, models, rankings, teachers, hashes, counts = {}, {}, [], {}, {}, {}
        for base, seed in zip(benchmark.TEACHER_BASE_SEEDS, benchmark.TEACHER_SEEDS, strict=True):
            arrays, hashes[seed], teachers[str(seed)] = synthetic_capture(cls.root, cls.prior, plan, base)
            counts[str(base)] = {
                'train': benchmark.split_counts(tuple(a[:plan.teacher_split] for a in arrays)),
                'validation': benchmark.split_counts(tuple(a[plan.teacher_split:] for a in arrays)),
            }
        pooled = {split: {key: sum(c[split][key] for c in counts.values()) for key in counts['42'][split]}
                  for split in ('train', 'validation')}
        selection, training_spec = benchmark.training_recipe(plan)
        lineage = sha({'teachers': teachers, 'pooled_counts': pooled, 'selection': selection,
                       'epochs': plan.epochs, 'batch_size': plan.batch, 'init_and_shuffle_seeds': list(plan.seeds)})
        metric_values = dict.fromkeys(METRICS, .5)
        history = [dict(metric_values, frames=192, epoch=i) for i in range(51)]
        for seed in plan.seeds:
            path = cls.prior / 'checkpoints' / benchmark.checkpoint_name('run', seed)
            path.parent.mkdir(exist_ok=True)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                state = EquivariantOffloadingActor(num_bs=3, num_users=10, hidden_dim=64).state_dict()
            torch.save(state, path)
            weight = {'seed': seed, 'file': benchmark.file_receipt(cls.root, path),
                      'tensor_sha256': benchmark.tensor_summary(state), 'training_lineage_sha256': lineage}
            matrix = [dict(metric_values, init_seed=seed, validation_teacher_seed=teacher,
                           frames=192 if teacher is None else 64) for teacher in (None, *benchmark.TEACHER_SEEDS)]
            receipt = benchmark.write_sealed(cls.root, path.with_suffix('.json'), {
                'schema': benchmark.SCHEMA, 'binding': weight, 'ranking': matrix,
                'details': {'history': history, 'init_seed': seed, 'shuffle_seed': seed,
                            'best_epoch': 1, 'optimizer_steps': 1050}})
            cls.weights[seed] = weight
            models[str(seed)] = {'weight': weight, 'history': receipt, 'best_epoch': 1}
            rankings.extend(dict(row, best_epoch=1, history_sha256=receipt['sha256'],
                                 checkpoint_tensor_sha256=weight['tensor_sha256']) for row in matrix)
        cls.offline = {'teachers': teachers, 'models': models, 'ranking': rankings, 'pooled_counts': pooled,
                       'split_counts_by_base_seed': counts, 'training_spec': training_spec,
                       'training_lineage_sha256': lineage, 'selection': selection,
                       'data_isolation': benchmark.teacher_isolation(hashes, cls.fingerprints, 512, 3200)}
        gate_path = cls.prior / 'formal_gpu_gate.log'
        gate_path.write_text(f'Formal GPU gate: PASS - {GPU_UUID} is healthy and mapped exclusively as cuda:0\n')
        gate_log = benchmark.file_receipt(cls.root, gate_path)
        cls.gate = {'gate': {'path': str(gate_path), 'sha256': gate_log['sha256'], 'status': 'PASS'},
                    'gate_receipt': gate_log,
                    'hardware': {'name': 'NVIDIA GeForce RTX 4090', 'uuid': GPU_UUID.removeprefix('GPU-')},
                    'pin_environment': {'LDA_EXPECTED_GPU_UUID': GPU_UUID, 'CUDA_VISIBLE_DEVICES': GPU_UUID,
                                        'PYTHON_BIN': sys.executable}}
        evaluation = benchmark.evaluation_document(cls.fingerprints, cls.rf_binding)
        eval_receipt = benchmark.write_sealed(cls.root, cls.prior / 'evaluation_references.json', evaluation)
        for phase, details, data in (('gate', {}, cls.gate),
                                     ('offline', {'gate': gate_log, 'evaluation': evaluation['references']},
                                      cls.offline)):
            request = benchmark.write_sealed(cls.root, cls.prior / f'{phase}.request.json',
                                             {'phase': phase, 'stage': 'run', **details})
            response = benchmark.write_sealed(cls.root, cls.prior / f'{phase}.response.json',
                                              {'request': request, 'data': data})
        cls.legacy_path = cls.prior / 'identity.json'
        cls.legacy_identity = {**cls.fields, 'weights': cls.weights, 'attempt': cls.prior.name,
                               'source_sha256': old_sources, 'host_gpu': cls.gate,
                               'training_lineage_sha256': lineage, 'offline_result': response,
                               'evaluation_references': eval_receipt}
        benchmark.write_sealed(cls.root, cls.legacy_path, cls.legacy_identity)
        atomic_json(cls.prior / 'status.json', {
            'stage': 'run', 'attempt': cls.prior.name, 'phase': 'offline_teacher_and_fit', 'status': 'failed',
            'error': repr(ValueError(f'seal failed: {cls.legacy_path}')), 'evaluation_reference': eval_receipt})

        cls.phase1_prior = cls.root / 'attempts' / ('b' * 32)
        cls.phase1_prior.mkdir()
        cls.evaluation = evaluation
        _, recovered, _ = benchmark.recover_offline(
            cls.root, cls.prior.name, plan, cls.fields, cls.sources, cls.gate, cls.fingerprints, cls.rf_binding)
        cls.phase1_identity = {**cls.legacy_identity, 'attempt': cls.phase1_prior.name,
                               'source_head': 'c' * 40, 'offline_recovery': recovered,
                               'worker_affinity': list(range(12)),
                               'evaluation_references': benchmark.write_sealed(
                                   cls.root, cls.phase1_prior / 'evaluation_references.json', evaluation)}
        cls.phase1_identity['host_gpu'], _, _ = cls.record_gate(cls.phase1_prior)
        _, cls.phase1_digest = benchmark.write_identity(cls.root, cls.phase1_prior / 'identity.json',
                                                       cls.phase1_identity, cls.weights)
        cls.core = {'cpu': 7, 'parent_cpu': 0, 'package': 0, 'core': 7, 'siblings': [7, 27],
                    'online_siblings': [7, 27], 'quiet_threshold': .05, 'cpu_model': 'fixture'}
        cls.idle = {str(cpu): benchmark.cpu_occupancy([0, 0, 0, 50, 0, 0, 0, 0], cpu) for cpu in (7, 27)}
        cls.core['selection_occupancy'] = cls.idle
        busy = {**cls.idle, '7': benchmark.cpu_occupancy([25, 0, 0, 25, 0, 0, 0, 0], 7)}
        benchmark.write_sealed(cls.root, cls.phase1_prior / 'profile_core_before.json',
                               {'core': cls.core, 'before_child': busy})
        atomic_json(cls.phase1_prior / 'status.json', {
            'stage': 'run', 'attempt': cls.phase1_prior.name, 'phase': 'phase2_serial_profile',
            'status': 'failed', 'prior_attempt': cls.prior.name, 'expected': 90, 'sealed': 90,
            'sealed_phase1': 90, 'error': repr(ValueError(f'profile physical core was busy: 7: {busy}')),
            'evaluation_reference': cls.phase1_identity['evaluation_references']})
        for index, job in enumerate(plan.unified_jobs):
            cls.record_chunk(cls.phase1_prior, cls.phase1_digest, 'phase1', job, benchmark.BASE_V,
                             elapsed=index + .25)
        cls.phase1_pins = {name: benchmark.file_receipt(cls.root, cls.phase1_prior / name)['sha256']
                           for name in benchmark.PHASE1_ARCHIVE_SHA256}

    @classmethod
    def record_gate(cls, attempt):
        path = attempt / 'formal_gpu_gate.log'
        path.write_bytes((cls.prior / path.name).read_bytes())
        log = benchmark.file_receipt(cls.root, path)
        gate = {**cls.gate, 'gate_receipt': log, 'gate': {**cls.gate['gate'], 'path': str(path)}}
        request = benchmark.write_sealed(cls.root, attempt / 'gate.request.json', {'phase': 'gate', 'stage': 'run'})
        response = benchmark.write_sealed(cls.root, attempt / 'gate.response.json', {'request': request, 'data': gate})
        return gate, response, request

    @classmethod
    def records(cls, job, hashes, phase):
        arm, seed, method = job
        rows = [dict(arm=arm, seed=seed, method=method, frame=i, exogenous_hash=label,
                     state_hash=label, after_state_hash=label, after={}, action={},
                     frame_elapsed_ms=5. if phase == 'phase1' else 6.) for i, label in enumerate(hashes)]
        if phase == 'phase2':
            for row in rows:
                row.update(decision_ms=1., dnn_forward_ms=.25, bs_opt_ms=.25, leo_opt_ms=.25, other_ms=.25)
        if method in benchmark.ACTOR_METHODS:
            tensor = cls.weights[seed]['tensor_sha256']
            rows[0]['initial_parameter_sha256'] = rows[-1]['final_parameter_sha256'] = tensor
        elif method in (benchmark.NATIVE, benchmark.LINEAR):
            rows[0]['initial_parameter_sha256'] = sha(seed)
        return rows

    @staticmethod
    def checks(rows, hashes):
        return {'frames': len(rows), 'verified_input_list_sha256': sha(list(hashes)),
                'initial_parameter_sha256': rows[0].get('initial_parameter_sha256'),
                'true_dpp_frames': 0, 'max_raw_excess': {}, 'max_true_dpp_abs_error': None}

    @classmethod
    def record_chunk(cls, attempt, identity, phase, job, value, *, elapsed=1.):
        full = cls.fingerprints[job[:2]]
        hashes = full[:benchmark.PROFILE_FRAMES] if phase == 'phase2' else full
        rows = cls.records(job, hashes, phase)
        path = benchmark.chunk_path(attempt, phase, job, value)
        receipt = benchmark.write_sealed(cls.root, path, {
            'schema': benchmark.SCHEMA, 'identity_sha256': identity, 'phase': phase,
            'job': list(job), 'V': value, 'reference_sha256': sha(list(full)),
            'prefix_sha256': sha(list(hashes)), 'weight': cls.weights[job[1]] if job[2] in benchmark.ACTOR_METHODS else None,
            'records': rows, 'elapsed_seconds': elapsed})
        audit = benchmark.write_sealed(cls.root, path.with_suffix('.audit.json'),
                                       {'chunk': receipt, 'checks': cls.checks(rows, hashes)})
        return {'chunk': receipt, 'audit': audit}

    def recover(self, **overrides):
        options = dict(root=self.root, identifier=self.prior.name, plan=self.plan,
                       fields=self.fields, sources=self.sources, gate=self.gate,
                       fingerprints=self.fingerprints, rf_binding=self.rf_binding)
        return benchmark.recover_offline(**{**options, **overrides})

    def recover_phase1(self, **overrides):
        current = {**self.phase1_identity, 'attempt': 'd' * 32, 'source_sha256': self.sources, 'host_gpu': self.gate}
        options = dict(root=self.root, identifier=self.phase1_prior.name, plan=self.plan, fields=self.fields,
                       current=current, weights=self.weights, evaluation=self.evaluation)
        with patch.multiple(benchmark, PHASE1_RECOVERY_PAIR=(self.phase1_prior.name, self.prior.name),
                            PHASE1_ARCHIVE_SHA256=self.phase1_pins):
            return benchmark.recover_phase1(**{**options, **overrides})

    def test_five_seed_formal_matrix_round_trips_through_real_identity_seal(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / 'identity.json'
            receipt, digest = benchmark.write_identity(root, path, self.fields, self.weights)
            identity = benchmark.read_sealed(benchmark.check_receipt(root, receipt, path))
        self.assertEqual(digest, sha(identity))
        self.assertEqual(benchmark.json_bytes({k: v for k, v in identity.items() if k != 'weights'}),
                         benchmark.json_bytes(self.fields))
        self.assertEqual(set(identity['weights']), {'42', '123', '456', '789', '1000'})
        self.assertEqual((len(identity['phase1_jobs']), len(identity['phase3_jobs']),
                          len(identity['coefficients_by_V'])), (90, 70, 7))
        self.assertEqual(set(identity['methods']['legacy']), {*benchmark.METHODS, benchmark.B16_LINEAR})
        self.assertEqual(set(identity['methods']['rf']), set(benchmark.METHODS))

    def test_resume_revalidates_all_prior_files_and_keeps_original_bytes(self):
        before = {path: benchmark.file_receipt(self.root, path)
                  for path in self.prior.rglob('*') if path.is_file()}
        with self.assertRaisesRegex(ValueError, 'seal failed'):
            benchmark.read_sealed(self.legacy_path)
        offline, recovery, artifacts = self.recover()
        self.assertEqual(offline, self.offline)
        self.assertEqual(recovery['identity_sha256'], sha(self.legacy_identity))
        self.assertEqual(recovery['weights'], {str(seed): weight for seed, weight in self.weights.items()})
        self.assertEqual(len(artifacts), 16)
        self.assertEqual({receipt['path'] for receipt in (*artifacts, *recovery['receipts'].values())},
                         {receipt['path'] for receipt in before.values()})
        self.assertEqual(before, {path: benchmark.file_receipt(self.root, path)
                                  for path in self.prior.rglob('*') if path.is_file()})

    def test_resume_cli_dispatches_new_phase1_with_prior_weights(self):
        def gate_child(root, attempt, plan, phase, details):
            self.assertEqual(phase, 'gate')
            path = attempt / 'formal_gpu_gate.log'
            path.write_bytes((self.prior / path.name).read_bytes())
            log = benchmark.file_receipt(root, path)
            gate = {**self.gate, 'gate_receipt': log, 'gate': {**self.gate['gate'], 'path': str(path)}}
            return gate, log, log

        def phase1_boundary(tasks, cores, plan, phase):
            self.assertEqual(phase, 'phase1')
            self.assertEqual(set(tasks), set(plan.unified_jobs))
            for job, task in tasks.items():
                attempt, digest, weight, offline_attempt = task[1], task[3], task[-2], task[-1]
                self.assertNotEqual(attempt, self.prior)
                self.assertEqual(offline_attempt, self.prior)
                self.assertEqual(weight, self.weights[job[1]] if job[2] in benchmark.ACTOR_METHODS else None)
            identity = benchmark.read_sealed(attempt / 'identity.json')
            self.assertEqual(identity['offline_recovery']['attempt'], self.prior.name)
            self.assertEqual(digest, sha(identity))
            raise RuntimeError('fixture reached Phase 1')

        cwd = Path.cwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.project)
        with patch.dict(os.environ), \
                patch.object(benchmark, 'launch_child', side_effect=gate_child), \
                patch.object(benchmark, 'configure_threads'), \
                patch('analysis.run_scale_3x10_true_dpp.physical_cores', return_value=list(range(12))), \
                patch.object(benchmark, 'audit_step1', return_value=(self.project, self.archive, {}, {})), \
                patch.object(benchmark, 'prepare_specs', return_value=(self.specs, self.fingerprints,
                                                                      self.rf_binding)), \
                patch.object(benchmark, 'identity_fields', return_value=self.fields), \
                patch.object(benchmark, 'run_pool', side_effect=phase1_boundary), \
                self.assertRaisesRegex(RuntimeError, 'fixture reached Phase 1'):
            benchmark.main(['--stage', 'run', '--project-root', str(self.project),
                            '--resume-offline', self.prior.name])

    def test_resume_rejects_tampered_identity_and_resealed_response_binding(self):
        original = self.legacy_path.read_bytes()
        identity = benchmark.read_json(self.legacy_path)
        identity['weights']['1000']['tensor_sha256'] = sha('substituted tensor')
        self.addCleanup(self.legacy_path.write_bytes, original)
        self.legacy_path.write_bytes(benchmark.json_bytes(identity))
        with self.assertRaisesRegex(ValueError, 'prior identity legacy seal failed'):
            self.recover()
        self.legacy_path.write_bytes(original)

        response_path = self.prior / 'offline.response.json'
        response = benchmark.read_sealed(response_path)
        self.addCleanup(response_path.write_bytes, response_path.read_bytes())
        response['request']['sha256'] = sha('unrelated request')
        benchmark.write_sealed(self.root, response_path, response)
        with self.assertRaisesRegex(ValueError, 'response has wrong request binding'):
            self.recover()

    def test_resume_rejects_changed_inputs_other_sources_and_configuration(self):
        arm_seed = ('rf', 1000)
        changed_frames = (sha('different frame'), *self.fingerprints[arm_seed][1:])
        cases = [
            ('references', {'fingerprints': {**self.fingerprints, arm_seed: changed_frames}}),
            ('frozen RF', {'rf_binding': {**self.rf_binding, 'scene_sha256': sha('another scene')}}),
            ('source hashes', {'sources': {**self.sources, 'config.py': sha('different source')}}),
            ('rf_config', {'fields': {**self.fields, 'rf_config': {**self.fields['rf_config'], 'tau': 6.0}}}),
            ('GPU gate', {'gate': {**self.gate, 'hardware': {**self.gate['hardware'], 'uuid': 'other'}}}),
        ]
        for message, options in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.recover(**options)

    def test_resume_requires_every_checkpoint_and_history_receipt(self):
        for suffix in ('.pt', '.json'):
            path = (self.root / self.weights[1000]['file']['path']).with_suffix(suffix)
            backup = path.with_suffix('.held')
            with self.subTest(suffix=suffix):
                path.rename(backup)
                try:
                    with self.assertRaisesRegex(ValueError, 'missing regular receipt file'):
                        self.recover()
                finally:
                    backup.rename(path)

    def test_phase1_archive_rejects_missing_changed_and_foreign_chunk_seals(self):
        job = ('rf', 1000, benchmark.B16)
        path = benchmark.chunk_path(self.phase1_prior, 'phase1', job, benchmark.BASE_V)
        audit_path = path.with_suffix('.audit.json')
        for candidate in (path, audit_path):
            with self.subTest(missing=candidate.name):
                original = candidate.read_bytes()
                candidate.unlink()
                try:
                    with self.assertRaisesRegex(ValueError, 'receipt files product mismatch'):
                        self.recover_phase1()
                finally:
                    candidate.write_bytes(original)

        def load(bundle):
            hashes = self.fingerprints[job[:2]]
            return benchmark.load_chunk(self.root, self.phase1_prior, self.phase1_digest, 'phase1', job,
                                        benchmark.BASE_V, sha(list(hashes)), hashes, self.weights[job[1]], bundle)

        originals = {file: file.read_bytes() for file in (path, audit_path)}
        try:
            path.write_bytes(originals[path] + b' ')
            _, receipts, _ = self.recover_phase1()
            with self.assertRaisesRegex(ValueError, 'file receipt changed'):
                load(receipts[job])
            path.write_bytes(originals[path])
            audit_path.write_bytes(benchmark.json_bytes({**benchmark.read_json(audit_path), 'checksum': sha('bad')}))
            with self.assertRaisesRegex(ValueError, 'seal failed'):
                self.recover_phase1()
            audit_path.write_bytes(originals[audit_path])
            self.record_chunk(self.phase1_prior, sha('foreign identity'), 'phase1', job, benchmark.BASE_V)
            _, receipts, _ = self.recover_phase1()
            with self.assertRaisesRegex(ValueError, 'chunk seal metadata mismatch'):
                load(receipts[job])
        finally:
            for file, original in originals.items():
                file.write_bytes(original)

    def test_phase1_archive_rejects_source_worker_gpu_weight_or_attempt_mismatch(self):
        current = {**self.phase1_identity, 'attempt': 'd' * 32,
                   'source_sha256': self.sources, 'host_gpu': self.gate}
        for error, options in (
                ('source hashes', {'current': {**current, 'source_sha256': {**self.sources, 'config.py': sha('bad')}}}),
                ('worker affinity', {'current': {**current, 'worker_affinity': list(range(1, 13))}}),
                ('GPU gate', {'current': {**current, 'host_gpu': {**self.gate, 'hardware': {}}}}),
                ('weight bindings', {'weights': {**self.weights, 42: self.weights[123]}}),
                ('phase1_jobs', {'fields': {**self.fields, 'phase1_jobs': self.plan.unified_jobs[:-1]}}),
                ('approved formal attempt pair', {'identifier': self.prior.name})):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.recover_phase1(**options)

    def test_phase1_archive_rejects_rewritten_status_and_later_evidence(self):
        status_path = self.phase1_prior / 'status.json'
        original = status_path.read_bytes()
        try:
            status_path.write_bytes(original + b' ')
            with self.assertRaisesRegex(ValueError, 'receipt changed: status.json'):
                self.recover_phase1()
        finally:
            status_path.write_bytes(original)
        for name in ('phase2', 'profile.request.json', 'phase3', 'publication', 'references'):
            path = self.phase1_prior / name
            path.touch()
            try:
                with self.subTest(path=name), self.assertRaisesRegex(ValueError, 'Phase 2 or later evidence'):
                    self.recover_phase1()
            finally:
                path.unlink()

    def test_phase1_resume_revalidates_90_jobs_and_compares_original_bytes_through_phase3(self):
        from analysis.run_formal_3x10_unified_5seed import COMPONENTS
        from analysis.run_scale_3x10_true_dpp import window_bounds

        before = {p: benchmark.file_receipt(self.root, p) for p in self.phase1_prior.rglob('*') if p.is_file()}
        checks, comparisons, published = [], [], []
        real_compare = benchmark.compare_frames

        def validate(job, value, spec, rows, hashes, weight):
            self.assertIs(spec['cfg'], self.specs[job[:2]]['cfg'])
            self.assertEqual(value, benchmark.BASE_V)
            self.assertEqual([row['exogenous_hash'] for row in rows], list(hashes))
            self.assertEqual(tuple(hashes), self.fingerprints[job[:2]])
            if weight:
                benchmark.verify_weight_use(rows, weight, job)
            checks.append(job)
            return self.checks(rows, hashes)

        def compare(job, observed, expected, **kwargs):
            comparisons.append((job, observed[0]['frame_elapsed_ms'], expected[0]['frame_elapsed_ms'],
                                kwargs.get('profile_prefix', False)))
            return real_compare(job, observed, expected, **kwargs)

        def measure(job, rows):
            windows = window_bounds(job[0], len(rows))
            windows.pop('first_half', None)
            if job[0] == 'rf':
                windows['pre_pass'] = (0, 34)
            return [dict(window=window, frame_start=start, frame_stop_exclusive=stop,
                         frame_elapsed_mean_ms=rows[0]['frame_elapsed_ms'], **{step1.DELAY: 1.})
                    for window, (start, stop) in windows.items()]

        @contextmanager
        def acquire(root, attempt, progress):
            receipt = benchmark.write_sealed(root, attempt / 'profile_core_before.json', {'before_child': self.idle})
            yield self.core, self.idle, receipt, []

        def child(root, attempt, plan, phase, request, *, cpu=None):
            if phase == 'gate':
                return self.record_gate(attempt)
            self.assertEqual((phase, cpu), ('profile', 7))
            receipts = {method: self.record_chunk(attempt, request['identity_sha256'], 'phase2',
                                                 ('legacy', 42, method), benchmark.BASE_V)
                        for method in benchmark.METHODS}
            details = {'core': self.core, 'affinity': [7], 'receipts': receipts, 'pid': 123,
                       'gpu_by_method': {method: {'before': [], 'after': ['123, fixture']}
                                         for method in benchmark.METHODS},
                       'gpu_before': [], 'gpu_after': ['123, fixture'], 'occupancy_during': self.idle,
                       'cpu_accounting_during': {'clock_ticks_per_second': 100, 'self_before': [0, 0],
                                                 'self_after': [0, 0], 'nvidia_smi_seconds': {
                                                     method: {'before': 0., 'after': 0.} for method in benchmark.METHODS}}}
            details['cpu_competition_during'] = benchmark.profile_cpu_estimate(
                self.idle, self.core, details['cpu_accounting_during'])
            request_receipt = benchmark.write_sealed(root, attempt / 'profile.request.json', request)
            response = benchmark.write_sealed(root, attempt / 'profile.response.json', details)
            return details, response, request_receipt

        def pool(tasks, cores, plan, phase):
            self.assertEqual(phase, 'phase3')
            self.assertEqual(set(tasks), set(plan.ablation_jobs))
            return {key: self.record_chunk(task[1], task[3], phase, task[5], task[6])
                    for key, task in tasks.items()}

        def publish(root, attempt, plan, manifest, unified, pairs, profile, pareto, pareto_pairs, verify, **kwargs):
            verify()
            self.assertFalse((attempt / 'phase1').exists())
            delay_pairs = [row for row in pairs if row['metric'] == step1.DELAY]
            self.assertEqual(len(delay_pairs), 6 * 36)
            self.assertTrue(all(row['ties'] == 5 and row['undefined_pairs'] == 0 for row in delay_pairs))
            manifest['status'] = 'complete'
            published.append(manifest)

        archive_root = self.project / step1.OUTPUT_RELATIVE
        archive_attempt = archive_root / 'attempts' / ('c' * 32)
        replay = {}
        archive = copy.deepcopy(self.archive)
        archive['attempt'] = str(archive_attempt.relative_to(archive_root))
        for value in self.plan.values:
            for seed in self.plan.seeds:
                hashes = self.fingerprints['legacy', seed]
                reference = sha(list(hashes))
                archive['references'][step1.case_id(value, seed)] = {
                    'canonical_list_sha256': reference, 'used_list_sha256': reference, 'receipt': {}}
                if value == benchmark.BASE_V:
                    for method in step1.METHODS:
                        archive_job = value, seed, method
                        path = archive_attempt / 'chunks' / step1.case_id(value, seed) / f'{method}.json'
                        sealed(path, {'schema': step1.SCHEMA, 'identity_sha256': archive['identity_sha256'],
                                      'job': list(archive_job), 'reference_sha256': reference, 'elapsed_seconds': 1.,
                                      'records': self.records(('legacy', seed, method), hashes, 'step1')})
                        replay[seed, method] = {'receipt': benchmark.file_receipt(archive_root, path), 'frames': 512,
                                                'verified_input_list_sha256': reference, 'elapsed_seconds': 1.}
        cwd = Path.cwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.project)
        with ExitStack() as stack:
            mocks = (
                patch.dict(os.environ),
                patch.multiple(benchmark, PHASE1_RECOVERY_PAIR=(self.phase1_prior.name, self.prior.name),
                               PHASE1_ARCHIVE_SHA256=self.phase1_pins),
                patch.object(benchmark, 'launch_child', side_effect=child),
                patch.object(benchmark, 'configure_threads'),
                patch('analysis.run_scale_3x10_true_dpp.physical_cores', return_value=list(range(12))),
                patch.object(benchmark, 'audit_step1', return_value=(archive_root, archive, {}, replay)),
                patch.object(benchmark, 'prepare_specs', return_value=(self.specs, self.fingerprints, self.rf_binding)),
                patch.object(benchmark, 'identity_fields', return_value=self.fields),
                patch.object(benchmark, 'run_pool', side_effect=pool),
                patch.object(benchmark, 'validate_trajectory', side_effect=validate),
                patch.object(benchmark, 'compare_frames', side_effect=compare),
                patch.object(benchmark, 'unified_measure', side_effect=measure),
                patch.object(benchmark, 'acquire_profile_core', side_effect=acquire),
                patch.object(benchmark, 'sample_core', return_value=self.idle),
                patch.object(step1, 'prepare_case', side_effect=lambda cfg, seed, frames: (
                    list(self.fingerprints['legacy', seed]), self.fingerprints['legacy', seed], None, None)),
                patch.object(benchmark, 'pareto_measure'),
                patch.object(benchmark, 'pareto_statistics', return_value=([None] * 490, [None] * 140)),
                patch.object(benchmark, 'recheck_archive'), patch.object(benchmark, 'recheck_rf'),
                patch.object(benchmark, 'publish', side_effect=publish),
            )
            for mock in mocks:
                stack.enter_context(mock)
            benchmark.main(['--stage', 'run', '--project-root', str(self.project),
                            '--resume-offline', self.prior.name, '--resume-phase1', self.phase1_prior.name])
        manifest, = published
        self.assertEqual(checks, list(self.plan.unified_jobs))
        self.assertEqual(Counter((observed, expected, prefix) for _, observed, expected, prefix in comparisons),
                         {(5., 6., False): 25, (6., 5., True): 9, (6., 5., False): 5})
        phase1 = manifest['phase1']
        self.assertEqual(phase1['identity_sha256'], self.phase1_digest)
        self.assertNotEqual(manifest['identity_sha256'], self.phase1_digest)
        self.assertEqual(len(phase1['exact_step1_matches']), 25)
        self.assertEqual([entry['elapsed_seconds'] for entry in phase1['chunks']], [i + .25 for i in range(90)])
        self.assertTrue(all(row['frame_elapsed_mean_ms'] == 5.
                            for entry in phase1['chunks'] for row in entry['metrics']))
        for row in manifest['profile']['rows']:
            self.assertEqual(row['phase1_identity_sha256'], self.phase1_digest)
            self.assertTrue(row['phase1_chunk'].startswith(phase1['attempt'] + '/phase1/'))
            self.assertEqual(sum(row[key] for key in COMPONENTS), row['decision_mean_ms'])
        for row in manifest['phase3']['exact_v03_matches']:
            self.assertEqual(row['phase1_identity_sha256'], self.phase1_digest)
            self.assertTrue(row['phase1_receipt']['path'].startswith(phase1['attempt'] + '/phase1/'))
        self.assertEqual(before, {p: benchmark.file_receipt(self.root, p)
                                  for p in self.phase1_prior.rglob('*') if p.is_file()})


@unittest.skipUnless(NUMERIC and MODERN, 'requires the project Python and scientific stack')
class ScientificGateTests(unittest.TestCase):
    def test_legacy_ordering_and_rf_freeze(self):
        cfg = step1.case_config(.3, 512)
        for method in (benchmark.LINEAR, benchmark.NATIVE):
            policy, order = benchmark.native_policy(cfg, method, 'legacy')
            self.assertEqual(order, 'sequential')
            self.assertTrue(policy.online_training_enabled)
            self.assertIsNone(policy.search_pretrain_path)
            policy, order = benchmark.native_policy(cfg, method, 'rf')
            self.assertEqual(order, 'interleaved' if method == benchmark.NATIVE else 'sequential')
            self.assertFalse(policy.online_training_enabled)

    def test_mixed_true_dpp_witness_and_linear_score_regressions(self):
        import numpy as np
        from analysis.scale_3x10_trajectory import mixed_tolerance_bounds, roundoff_envelope
        from utils.lyapunov import lyapunov_drift_from_states
        from utils.objective import objective_coefficients

        cfg = step1.case_config(.3, 512)
        before = np.zeros((3, 10)), np.zeros((3, 10)), np.zeros(3)
        after = before[0], before[1], np.array([30_000., 0., 0.])
        coeffs = objective_coefficients(cfg)
        posterior = lyapunov_drift_from_states(*before, *after, queue_weight=coeffs['queue'],
                                               energy_weight=coeffs['energy'])
        analytic = math.nextafter(posterior, math.inf)
        error = analytic - posterior
        self.assertGreater(error, 1e-12)
        eps = np.finfo(float).eps
        envelope, magnitudes = roundoff_envelope(0., analytic, 0., posterior, 0., units=8, epsilon=eps)
        scale, limit = mixed_tolerance_bounds(analytic, 0., posterior, 0.)
        witness = dict(units=8, epsilon=eps, absolute_error=error, scale=scale,
                       mixed_tolerance=limit, analytic_drift=analytic, analytic_penalty=0.,
                       replayed_drift=posterior, replayed_penalty=0., predicted_state_effect=0.,
                       magnitudes=magnitudes, bound=envelope, state_consistent=True,
                       state_drift=[0., 0., 0.], state_limits=[1e-10] * 3)
        row = dict(G1=.1, upper_objective_mode='true_dpp', cost_mean_seconds=0.,
                   active_score=analytic, true_dpp_analytic=analytic, true_dpp_posterior=posterior,
                   true_dpp_signed_error=error, true_dpp_abs_error=error,
                   true_dpp_operation_roundoff=witness, true_dpp_roundoff_bound=envelope,
                   true_dpp_inherited_roundoff_bound=16 * eps * analytic,
                   true_dpp_mixed_tolerance=limit, true_dpp_state_consistent=True,
                   true_dpp_within_roundoff=True, true_dpp_mixed_tolerance_met=True,
                   true_dpp_absolute_tolerance_met=False, true_dpp_accepted=True)
        self.assertEqual(benchmark.validate_score(cfg, row, before, after, 'true_dpp', ('job',)), error)
        for change in (dict(row, true_dpp_posterior=analytic), dict(row, active_score=.1),
                       dict(row, true_dpp_operation_roundoff=dict(witness, state_drift=[1., 0., 0.]))):
            with self.assertRaisesRegex(ValueError, 'posterior|state'):
                benchmark.validate_score(cfg, change, before, after, 'true_dpp', ('job',))
        linear = dict(row, upper_objective_mode='linear', active_score=.1, true_dpp_abs_error=None)
        self.assertIsNone(benchmark.validate_score(cfg, linear, before, after, 'linear', ('job',)))
        with self.assertRaisesRegex(ValueError, 'linear score'):
            benchmark.validate_score(cfg, dict(linear, active_score=.11), before, after, 'linear', ('job',))

    def test_real_cpu_heuristic_trace_and_profile_replay(self):
        from analysis.run_formal_3x10_unified_5seed import COMPONENTS

        cfg = step1.case_config(.3, 6)
        canonical, hashes, loads, tape = step1.prepare_case(cfg, 42, 6)
        self.assertEqual(canonical[:6], hashes)
        spec = dict(cfg=cfg, workloads=loads, legacy_tape=tape, pass_mask=None)
        job = ('legacy', 42, benchmark.HEURISTIC)
        rows = benchmark.run_trajectory(job, spec, hashes, None)
        audit = benchmark.validate_trajectory(job, .3, spec, rows, hashes)
        self.assertEqual(audit['true_dpp_frames'], 6)
        self.assertLessEqual(audit['max_candidate_count'], 8)
        profiled = benchmark.run_trajectory(job, spec, hashes, None, profile=True)
        self.assertEqual(benchmark.compare_frames(job, profiled, rows, frames=6), 6)
        self.assertTrue(all(all(row[name] >= 0 for name in COMPONENTS) for row in profiled))
        broken = copy.deepcopy(rows)
        broken[0]['search_record']['fallback_used'] = 1
        with self.assertRaisesRegex(ValueError, 'fallback'):
            benchmark.validate_trajectory(job, .3, spec, broken, hashes)

    def test_rf_forced_and_direct_route_ledger(self):
        import numpy as np

        shape = (3, 10)
        workload = np.ones(shape)
        local = np.zeros(shape)
        sat_ok, bs_ok = np.ones(shape, dtype=bool), np.ones(shape, dtype=bool)
        sat_ok[0, 0] = False
        bs_ok[0, 1] = False
        b = np.ones(shape)
        b[0, 1:6] = 0
        ranking = list(range(2, 30))
        fallback = dict(evaluated=[], baseline_selected=False)
        ledger = dict(ranked_optional_flat_indices=ranking, budget=1, search_limit=1, used=1, search_used=0,
                      direct_used=1, rounds=0, reserved_fallback=0, fallback_used=0, climb_used=0,
                      truncated=0, duplicate_inputs=0, cache_hits=0, evaluated_batches=[1],
                      candidate_optional_cardinalities=[4], candidate_cardinalities=[5],
                      selected_kind='fixed_prefix', fallback=fallback)
        row = dict(search_record=ledger, first_batch_optional_k=4, first_batch_k=5, candidate_count=1,
                   eligible_sat_mask=sat_ok.tolist(), forced_sat_mask=(~bs_ok).tolist(),
                   eligible_sat_users=29, eligible_optional_users=28, forced_sat_users_count=1,
                   fallback_selected=False, fallback_winner=None, fallback_score_tie=False,
                   candidate_audit=fallback, selected_k=5, selected_optional_k=4,
                   solver_rounding_corrections=dict.fromkeys(('sat_energy', 'sat_frequency', 'bs_frequency'), 0),
                   solver_rounding_max_raw_excess=dict.fromkeys(('sat_energy', 'sat_frequency', 'bs_frequency'), 0))
        args = benchmark.B1, workload, local, b, sat_ok, bs_ok, ('rf', 42, 'b1', 34)
        benchmark.validate_topk(row, *args)
        invalid = copy.deepcopy(row)
        invalid['forced_sat_mask'][0][1] = False
        with self.assertRaisesRegex(ValueError, 'masks'):
            benchmark.validate_topk(invalid, *args)
        invalid = dict(row, search_record=dict(ledger, direct_used=0, search_used=1))
        with self.assertRaisesRegex(ValueError, 'budget'):
            benchmark.validate_topk(invalid, *args)


@unittest.skipUnless(NUMERIC and MODERN, 'requires the project Python and scientific stack')
class MetricsAndPublicationTests(unittest.TestCase):
    def observations(self, plan):
        observations = {}
        for value in plan.values:
            for seed in plan.seeds:
                for index, method in enumerate(benchmark.PARETO_METHODS):
                    windows = {}
                    for window in ('full512', 'second_half'):
                        score = (index + 1) * (1 + value / 100) * (1.1 if window == 'second_half' else 1)
                        sample = score + seed / 10000
                        windows[window] = {step1.DELAY: sample, step1.BACKLOG: 2 * sample,
                                           step1.ENERGY: 100 + 8 * sample, step1.VIRTUAL: 3 * sample,
                                           step1.JAIN: sample / 20}
                        if method == 'COB' or (method == benchmark.B16_LINEAR and value == .1):
                            windows[window][step1.JAIN] = None
                    observations[value, seed, method] = windows
        return observations

    def test_pareto_t_interval_counts_seed_delta_and_undefined_jain(self):
        plan = benchmark.plan_for('run')
        summary, pairs = benchmark.pareto_statistics(self.observations(plan), plan)
        self.assertEqual((len(summary), len(pairs)), (490, 140))
        cob = next(row for row in summary if row['method'] == 'COB' and row['metric'] == step1.JAIN)
        self.assertEqual((cob['n'], cob['undefined_seeds'], cob['mean']), (0, 5, None))
        pair = next(row for row in pairs if row['window'] == 'full512' and row['metric'] == step1.DELAY
                    and row['method_a'] == benchmark.NATIVE)
        self.assertEqual((pair['wins'], pair['ties'], pair['losses'], pair['n']), (0, 0, 5, 5))
        self.assertAlmostEqual(pair['t_critical'], 2.776445105, places=7)
        self.assertAlmostEqual(pair['seed_42'], pair['mean'])
        incomplete = self.observations(plan)
        incomplete.pop(next(iter(incomplete)))
        with self.assertRaisesRegex(ValueError, 'merged Pareto product mismatch'):
            benchmark.pareto_statistics(incomplete, plan)

    def test_real_report_renders_full_and_smoke_tables(self):
        for stage in ('run', 'smoke'):
            with self.subTest(stage=stage):
                plan = benchmark.plan_for(stage)
                base_frames = len(plan.seeds) * plan.legacy_frames
                windows = {'legacy': benchmark.legacy_windows(plan.legacy_frames),
                           'rf': {'continuous_all': (0, plan.rf_frames), 'pass_window': (34, 108),
                                  'pre_pass': (0, 34), 'post_pass': (108, plan.rf_frames)}}
                observations = {}
                for job in plan.unified_jobs:
                    arm, _, method = job
                    shift = benchmark.METHODS.index(method) + (2 if arm == 'rf' else 0)
                    observations[job] = [
                        {'window': window, 'frame_start': start, 'frame_stop_exclusive': stop,
                         step1.DELAY: 1 + shift, step1.BACKLOG: 20 + shift, step1.ENERGY: 100 + shift,
                         step1.VIRTUAL: 4 + shift, 'bs_virtual_final_j': 5 + shift,
                         step1.JAIN: None if method == 'COB' else .75}
                        for window, (start, stop) in windows[arm].items()]
                unified, unified_pairs = benchmark.unified_statistics(observations, plan)
                pareto, pareto_pairs = benchmark.pareto_statistics(self.observations(plan), plan)
                profile = [dict(method=method, frames=32, decision_mean_ms=120., decision_p95_ms=160.,
                                decision_le_150_ms_count=24, decision_le_150_ms_rate=.75)
                           for method in benchmark.METHODS]
                manifest = {
                    'offline': {
                        'data_isolation': {'teacher_unique_frames': 3 * plan.teacher_frames,
                                           'evaluation_unique_frames': base_frames + len(plan.seeds) * plan.rf_frames},
                        'pooled_counts': {'train': {'frames': 3 * plan.teacher_split},
                                          'validation': {'frames': 3 * (plan.teacher_frames - plan.teacher_split)}},
                        'ranking': [dict(init_seed=seed, validation_teacher_seed=teacher, best_epoch=1,
                                         average_precision=.8, roc_auc=.9, top5_precision=.7, top5_recall=.6)
                                    for seed in plan.seeds for teacher in (None, *benchmark.TEACHER_SEEDS)],
                    },
                    'profile': {'core': {'cpu': 5, 'package': 0, 'core': 5, 'online_siblings': [5, 19]}},
                    'gates': {'phase1_chunks': len(plan.unified_jobs), 'phase3_chunks': len(plan.ablation_jobs),
                              'canonical_cases': len(plan.values) * len(plan.seeds),
                              'step1_exact_chunks': 5 * len(plan.seeds), 'step1_exact_frames': 5 * base_frames,
                              'b16_exact_chunks': len(plan.seeds), 'b16_exact_frames': base_frames,
                              'max_true_dpp_abs_error': 2e-10},
                    'step1': {'chunks': range(175), 'references': range(35)},
                }
                report = benchmark.report_text(plan, manifest, unified, unified_pairs, profile, pareto, pareto_pairs)
                self.assertTrue(report.startswith(f'# Path B · Physical benchmark · {stage}\n'))
                self.assertEqual('Smoke used shortened legacy and RF trajectories' in report, stage == 'smoke')
                self.assertIn('| 42 | Pooled | 1 | 0.8 | 0.9 | 0.7 | 0.6 |', report)
                self.assertIn('| 42 | 7042 | 1 | 0.8 | 0.9 | 0.7 | 0.6 |', report)
                self.assertIn('pass frames 34–107', report)
                self.assertIn(f'| {benchmark.B16} | 120 | 160 | 24/32 | 75.0% |', report)
                self.assertIn('175 chunk receipts and 35 canonical reference receipts', report)

                for heading, shift in (('legacy · full512', 0), ('rf · pass_window', 2)):
                    main = report.split(f'### {heading}\n', 1)[1].split('\n\n| Method A', 1)[0]
                    self.assertIn('| Delay penalty (s/task) | Total backlog (Mbit) | BS energy (J/station/frame) |', main)
                    self.assertIn('| Mean BS virtual-energy queue (J) | Final mean BS virtual-energy queue (J) | '
                                  'LEO route-count Jain index (3 BSs) |', main)
                    for index, method in enumerate(benchmark.METHODS):
                        offset = index + shift
                        cells = [1 + offset, 20 + offset, 100 + offset, 4 + offset, 5 + offset]
                        if method != 'COB':
                            cells.append(.75)
                        expected = [f'{n} [{n}, {n}]' if stage == 'run' else str(n) for n in cells]
                        if method == 'COB':
                            expected.append('undefined')
                        self.assertIn('| ' + ' | '.join([method, *expected]) + ' |', main.splitlines())

                self.assertIn('](v_pareto_pair_differences.csv)', report)
                for window in ('full512', 'second_half'):
                    phase3 = report.split(f'### {window}\n', 1)[1].split('\n### ', 1)[0]
                    summary, detail = phase3.split('#### Paired differences at V = 0.3', 1)
                    for value in plan.values:
                        for left, right in benchmark.DPP_PAIRS:
                            means = [row['mean'] for row in pareto_pairs if row['window'] == window
                                     and row['V'] == value and (row['method_a'], row['method_b']) == (left, right)]
                            cells = ['undefined' if mean is None else f'{mean:.5g}' for mean in means]
                            self.assertIn('| ' + ' | '.join([f'{value:g}', f'{left} − {right}', *cells]) + ' |', summary)
                    self.assertIn('| Wins | Ties | Losses | Undefined |', detail)
                    for left, right in benchmark.DPP_PAIRS:
                        for metric in step1.METRICS:
                            self.assertIn(f'| {left} | {right} | {metric} |', detail)

    def test_plot_filenames_valid_pdf_and_png_for_both_windows(self):
        from analysis import run_exp4_kp_pareto_ablation as plotting

        plan = benchmark.plan_for('run')
        summary, _ = benchmark.pareto_statistics(self.observations(plan), plan)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(plotting, 'save_figure', wraps=plotting.save_figure) as save:
                paths = [name for window in ('full512', 'second_half')
                         for name in benchmark.plot_pareto(root, summary, window, plan)]
            ablated = {method for pair in benchmark.DPP_PAIRS for method in pair}
            for call in save.call_args_list:
                figure, _, name = call.args
                if not name.startswith('pareto_'):
                    continue
                ax = figure.axes[0]
                lines = {line.get_label(): line for line in ax.lines}
                self.assertEqual(set(lines), ablated | {benchmark.CLIMB, 'MTD', '180 J threshold'})
                self.assertEqual(list(lines['180 J threshold'].get_xdata()), [180., 180.])
                expected = Counter((f'{value:g}', tuple(point)) for method in ablated
                                   for value, point in zip(plan.values, lines[method].get_xydata(), strict=True))
                actual = Counter((label.get_text(), label.xy) for label in ax.texts if label.get_text())
                self.assertEqual(actual, expected)
            self.assertEqual(len(paths), 12)
            self.assertIn('v_ablation_curves_full512.pdf', paths)
            self.assertIn('pareto_backlog_vs_energy_second_half.png', paths)
            self.assertEqual({p.name for p in root.iterdir()}, set(paths))
            for name in paths:
                data = (root / name).read_bytes()
                self.assertTrue(data.startswith(b'%PDF-' if name.endswith('.pdf') else b'\x89PNG\r\n\x1a\n'))
                if name.endswith('.pdf'):
                    self.assertNotIn(b'/Subtype /Image', data)

    def test_cli_smoke_dispatch_and_scoped_lock(self):
        with TemporaryDirectory() as directory:
            project = Path(directory).resolve()
            original_cwd = Path.cwd()
            try:
                os.chdir(project)
                with patch.object(benchmark, 'run_attempt') as dispatch, patch.dict(os.environ):
                    benchmark.main(['--stage', 'smoke', '--project-root', str(project)])
                    actual_project, output, attempt, plan = dispatch.call_args.args
                self.assertEqual(actual_project, project)
                self.assertEqual(output, project / benchmark.OUTPUT_RELATIVE / 'smoke')
                self.assertEqual(attempt.parent, output / 'attempts')
                self.assertEqual(plan.stage, 'smoke')
                self.assertTrue((output.parent / '.solver-objective-audit.lock').is_file())
                self.assertFalse((output.parent / 'manifest.json').exists())
                self.assertFalse((project / step1.OUTPUT_RELATIVE).exists())
            finally:
                os.chdir(original_cwd)

    def test_publication_checks_integrity_before_complete_manifest(self):
        import torch
        from core.models.equivariant_actor import EquivariantOffloadingActor

        plan = benchmark.plan_for('smoke')
        with TemporaryDirectory() as directory:
            root = Path(directory)
            attempt = root / 'attempts' / ('c' * 32)
            path = attempt / 'checkpoints' / benchmark.checkpoint_name(plan.stage, 42)
            path.parent.mkdir(parents=True)
            state = EquivariantOffloadingActor(num_bs=3, num_users=10, hidden_dim=64).state_dict()
            torch.save(state, path)
            weights = dict(seed=42, file=benchmark.file_receipt(root, path),
                           tensor_sha256=benchmark.tensor_summary(state))
            manifest = {'offline': {'models': {'42': {'weight': weights}},
                                    'ranking': [{'init_seed': 42}]}}
            rows = [{'method': benchmark.B16}]

            def render_sample_plots(staging, summary, window, stage_plan):
                names = benchmark.figure_names(window)
                for name in names:
                    (staging / name).write_text('synthetic figure artifact')
                return names

            def fail_integrity():
                self.assertFalse((root / 'manifest.json').exists())
                raise ValueError('synthetic integrity failure')

            with patch.object(benchmark, 'plot_pareto', side_effect=render_sample_plots), \
                    patch.object(benchmark, 'report_text', return_value='# Synthetic benchmark'):
                with self.assertRaisesRegex(ValueError, 'synthetic integrity failure'):
                    benchmark.publish(root, attempt, plan, manifest, rows, rows, rows, rows, rows,
                                      fail_integrity)
                self.assertFalse((root / 'manifest.json').exists())
                self.assertFalse((root / 'offline_ranking.csv').exists())
                benchmark.publish(root, attempt, plan, manifest, rows, rows, rows, rows, rows,
                                  lambda: None)
            actual = benchmark.read_json(root / 'manifest.json')
            self.assertEqual(actual['status'], 'smoke_complete')
            self.assertEqual(len(actual['artifacts']), 20)
            for receipt in actual['artifacts'].values():
                benchmark.check_receipt(root, receipt)
            self.assertNotIn('v2_physical_v03_pooled_equivariant_seed42.pt',
                             [p.name for p in (root / 'checkpoints').iterdir()])


class CLIScopeTests(unittest.TestCase):
    def test_phase1_resume_requires_the_approved_pair_before_writing(self):
        phase1, offline = benchmark.PHASE1_RECOVERY_PAIR
        with TemporaryDirectory() as directory:
            project = Path(directory).resolve()
            cwd = Path.cwd()
            try:
                os.chdir(project)
                for stage, arguments in (
                        ('smoke', ['--resume-phase1', phase1, '--resume-offline', offline]),
                        ('run', ['--resume-phase1', phase1]),
                        ('run', ['--resume-phase1', phase1, '--resume-offline', 'a' * 32]),
                        ('run', ['--resume-phase1', 'a' * 32, '--resume-offline', offline]),
                        ('run', ['--resume-phase1', phase1, '--resume-offline', offline, '--child', 'profile'])):
                    with self.subTest(stage=stage, arguments=arguments), \
                            self.assertRaisesRegex(ValueError, 'top-level formal run|approved formal attempt pair'):
                        benchmark.main(['--stage', stage, '--project-root', directory, *arguments])
                with self.assertRaisesRegex(ValueError, 'missing or noncanonical attempt directory'):
                    benchmark.main(['--stage', 'run', '--project-root', directory,
                                    '--resume-phase1', phase1, '--resume-offline', offline])
                self.assertFalse((project / benchmark.OUTPUT_RELATIVE).exists())
            finally:
                os.chdir(cwd)

    def test_resume_is_formal_only_and_requires_an_in_tree_uuid(self):
        with TemporaryDirectory() as directory:
            project = Path(directory).resolve()
            cwd = Path.cwd()
            try:
                os.chdir(project)
                args = ['--project-root', str(project), '--resume-offline']
                with self.assertRaisesRegex(ValueError, 'top-level formal run'):
                    benchmark.main(['--stage', 'smoke', *args, 'a' * 32])
                with self.assertRaisesRegex(ValueError, 'top-level formal run'):
                    benchmark.main(['--stage', 'run', '--child', 'offline', *args, 'a' * 32])
                with self.assertRaisesRegex(ValueError, 'canonical attempt UUID'):
                    benchmark.main(['--stage', 'run', *args, str(project / ('a' * 32))])
                root = project / benchmark.OUTPUT_RELATIVE
                self.assertFalse(root.exists())
                (root / 'attempts').mkdir(parents=True)
                (root / 'attempts' / ('a' * 32)).symlink_to(project, target_is_directory=True)
                with self.assertRaisesRegex(ValueError, 'noncanonical attempt directory'):
                    benchmark.main(['--stage', 'run', *args, 'a' * 32])
                self.assertFalse((root / '.solver-objective-audit.lock').exists())
            finally:
                os.chdir(cwd)

    def test_cli_accepts_smoke_and_rejects_invalid_root_before_writes(self):
        with TemporaryDirectory() as directory:
            missing = Path(directory) / 'missing'
            proc = subprocess.run([sys.executable, '-B', '-m', 'analysis.run_v2_physical_step2_benchmark',
                                   '--stage', 'smoke', '--project-root', str(missing)],
                                  cwd=benchmark.SOURCE, capture_output=True, text=True, check=False)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn('invalid canonical project root', proc.stderr)
            self.assertFalse(missing.exists())

    def test_output_containment_rejects_smoke_symlink(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / 'project'
            (project / benchmark.OUTPUT_RELATIVE).mkdir(parents=True)
            (project / benchmark.OUTPUT_RELATIVE / 'smoke').symlink_to(root, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'symlink in output path'):
                benchmark.stage_output('smoke', project)
            self.assertEqual(benchmark.stage_output('run', project)[2],
                             project / benchmark.OUTPUT_RELATIVE)

    @unittest.skipUnless(MODERN, 'uses Python 3.10 receipt paths')
    def test_outside_and_symlink_receipts_are_rejected(self):
        with TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / 'root'
            root.mkdir()
            outsider = parent / 'file'
            outsider.write_text('data')
            inside = root / 'linked'
            inside.symlink_to(outsider)
            for path in (inside, outsider):
                with self.assertRaisesRegex(ValueError, 'noncanonical or uncontained receipt'):
                    benchmark.file_receipt(root, path)


if __name__ == '__main__':
    unittest.main()
