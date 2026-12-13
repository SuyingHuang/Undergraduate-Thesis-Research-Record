"""Unit checks for the isolated Phase 1 candidate-ablation runner.

These tests deliberately use no archive, no GPU and no live
``analysis.phase1_candidate_search`` module.  The runner must import cleanly
without that work order and must load it only when a formal trajectory is run.
"""
import contextlib
import copy
import sys
import types
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:  # keep this isolated suite runnable without the full stack
    np = None

from analysis import run_phase1_candidate_ablation as ablation


def phase1(method='Baseline', **overrides):
    value = {
        'method': method,
        'pressure_bits': [0, 1, 0],
        'priority_station': 1,
        'multiscale_triggered': False,
        'load_proposed': False,
        'load_unique': False,
        'load_index': None,
        'first_counts': [2, 4],
        'first_kinds': ['prefix', 'prefix'],
    }
    value.update(overrides)
    return value


def action(mask=None):
    mask = [[1, 0], [0, 1]] if mask is None else mask
    zeros = [[0, 0], [0, 0]]
    return {'b': mask, 'l': mask, 'f_bs': zeros, 'f_sat': zeros}


def row(index=0, method='Baseline', original=None, **overrides):
    selected = action()
    second = action([[0, 1], [1, 0]])
    value = {
        'frame': index,
        'scenario': 'S1',
        'seed': 42,
        'method': ablation.ONLINE if original is None else original,
        'exogenous_hash': 'a' * 64,
        'upper_objective_mode': 'true_dpp',
        'true_dpp_accepted': True,
        'physical_violations': {'q': 0, 'e': 0},
        'physical_raw_excess': {'q': 0.0, 'e': 0.0},
        'action': selected,
        'active_score': 1.0,
        'after_state_hash': 'b' * 64,
        'parameter_sha256_after': 'c' * 64,
        'initial_parameter_sha256': 'c' * 64,
        'final_parameter_sha256': 'c' * 64,
        'online_updates': 0,
        'online_adaptation_enabled': True,
        'candidate_count': 2,
        'state_hash': 'd' * 64,
        'search_record': {
            'budget': 16,
            'used': 2,
            'search_limit': 16,
            'candidate_path': [
                {'b': selected['b'], 'active_score': 1.0},
                {'b': second['b'], 'active_score': 2.0},
            ],
            'phase1': phase1(method),
        },
    }
    value.update(overrides)
    return value


class FakeModules:
    def __init__(self):
        self.verifications = []
        self.tensor_checks = []

    def p0(self):
        def verify(rows, job, hashes, weight):
            self.verifications.append((job, len(rows), len(hashes), weight))
        return types.SimpleNamespace(verify=verify)

    def m3(self, failure=None):
        def validate_tensors(rows, weight, job, *, frozen):
            self.tensor_checks.append((job, weight, frozen))
            if failure is not None:
                raise failure
        return types.SimpleNamespace(validate_tensors=validate_tensors)


class Matrix(unittest.TestCase):
    def test_exact_method_matrix_and_frame_budget(self):
        self.assertEqual(ablation.METHODS,
                         ('Baseline', 'MultiScale', 'LoadAware', 'MultiScale_LoadAware'))
        self.assertNotIn('C_trueDPP_b16', ablation.METHODS)
        self.assertEqual(ablation.SEEDS, (42, 123, 456, 789, 1000))
        self.assertEqual(ablation.SCENARIOS, ('legacy', 'S1', 'S2', 'S3'))
        self.assertEqual(ablation.HORIZONS,
                         {'legacy': 512, 'S1': 512, 'S2': 512, 'S3': 128})
        jobs = list(ablation.jobs())
        self.assertEqual(len(jobs), 80)
        self.assertEqual(len(set(jobs)), 80)
        self.assertEqual(sum(ablation.job_frames(job) for job in jobs), 33280)
        self.assertEqual(ablation.FRAME_COUNT, 33280)
        self.assertEqual(len({(scenario, seed) for scenario, seed, _ in jobs}), 20)
        for scenario in ablation.SCENARIOS:
            expected = ({(scenario, seed, method) for seed in ablation.SEEDS
                         for method in ablation.METHODS})
            self.assertEqual({job for job in jobs if job[0] == scenario}, expected)
        self.assertEqual(sum(job[0] == 'S3' for job in jobs), 20)
        self.assertEqual(sum(ablation.job_frames(job) for job in jobs if job[0] == 'S3'),
                         20 * 128)

    def test_output_namespace_and_chunk_keys(self):
        self.assertEqual(ablation.OUT,
                         ablation.ROOT / 'results/v2_physical_scaling_20261205/'
                         'phase1_candidate_ablation_5seed')
        self.assertIn(ablation.OUT, ablation.SCIENCE.parents)
        for job in ablation.jobs():
            path = ablation.chunk_path(job)
            self.assertIn(ablation.OUT, path.parents)
            self.assertEqual(path.relative_to(ablation.OUT).parts,
                             ('chunks', job[0], 'seed{}'.format(job[1]), job[2] + '.json'))
        self.assertEqual(ablation.reference_method('S3'), ablation.FAST)
        self.assertEqual(ablation.reference_method('legacy'), ablation.ONLINE)
        self.assertEqual(ablation.reference_method('S1'), ablation.ONLINE)
        self.assertEqual(ablation.reference_method('S2'), ablation.ONLINE)


class Identity(unittest.TestCase):
    def test_source_input_and_weight_credentials_are_bound(self):
        cases = {key: types.SimpleNamespace(
            hashes=('a' * 64,) * ablation.HORIZONS[key[0]],
            workloads=[0] * ablation.HORIZONS[key[0]])
            for key in ((scenario, seed) for scenario in ablation.SCENARIOS
                        for seed in ablation.SEEDS)}
        weights = {seed: {'tensor_sha256': 'c' * 64, 'seed': seed}
                   for seed in ablation.SEEDS}
        references = {}
        for scenario in ablation.SCENARIOS:
            for seed in ablation.SEEDS:
                references[scenario, seed] = {
                    'kind': 'archive' if scenario == 'legacy' else 'p0',
                    'scenario': scenario,
                    'seed': seed,
                    'method': ablation.reference_method(scenario),
                    'source': {'path': 'm2/{}/{}'.format(scenario, seed),
                               'sha256': 'd' * 64},
                    'receipt': {'path': 'chunks/{}/{}'.format(scenario, seed),
                                'bytes': 1, 'sha256': 'e' * 64},
                    'weight': weights[seed],
                }
        kwargs = dict(
            sources={'analysis/run_phase1_candidate_ablation.py': 'f' * 64,
                     'tests/test_phase1_candidate_ablation.py': '0' * 64},
            cases=cases, weights=weights, references=references,
            p0_science={'identity': 'i' * 64}, protocol={'pass': [34, 107]},
            evidence={'cases': {}},
        )
        identity = ablation.build_identity(**kwargs)
        self.assertEqual(len(identity['jobs']), 80)
        self.assertEqual(len(identity['inputs']), 20)
        self.assertNotIn('tests/test_phase1_candidate_ablation.py', identity['sources'])
        self.assertEqual(len(identity['p0']['chunks']), 15)
        self.assertTrue(all(isinstance(key, str) and key.count('/') == 2
                            for key in identity['p0']['chunks']))
        first = ablation.checksum(identity)
        kwargs['sources']['analysis/run_phase1_candidate_ablation.py'] = '1' * 64
        self.assertNotEqual(first, ablation.checksum(ablation.build_identity(**kwargs)))
        kwargs['sources']['analysis/run_phase1_candidate_ablation.py'] = 'f' * 64
        kwargs['weights'][42]['tensor_sha256'] = '9' * 64
        self.assertNotEqual(first, ablation.checksum(ablation.build_identity(**kwargs)))


class Phase1Contract(unittest.TestCase):
    def test_valid_record_and_optional_counts(self):
        ablation.validate_phase1(phase1('Baseline'), 'Baseline')
        optional = phase1('LoadAware', load_proposed=True, load_unique=True, load_index=3)
        optional.pop('first_counts')
        optional['first_kinds'] = []
        ablation.validate_phase1(optional, 'LoadAware')
        two_k = phase1('MultiScale', first_counts=[2, 5],
                       first_kinds=['prefix', 'load'])
        ablation.validate_phase1(two_k, 'MultiScale')

    def test_exact_method_name_not_p0_alias(self):
        with self.assertRaises(ValueError):
            ablation.validate_phase1(phase1('LoadAware'), 'C_trueDPP_b16')
        with self.assertRaises(ValueError):
            ablation.validate_phase1(phase1('C_trueDPP_b16'), 'C_trueDPP_b16')

    def test_malformed_records(self):
        bad = [
            phase1('Baseline', pressure_bits=(0, 1)),
            phase1('Baseline', pressure_bits=[0, '1']),
            phase1('Baseline', priority_station=True),
            phase1('Baseline', priority_station=1.0),
            phase1('Baseline', multiscale_triggered=1),
            phase1('Baseline', load_proposed=0),
            phase1('Baseline', load_unique=0),
            phase1('Baseline', load_unique=True, load_index=None),
            phase1('Baseline', load_unique=True, load_index=1),
            phase1('Baseline', load_unique=False, load_index=0),
            phase1('Baseline', first_counts='2,4'),
            phase1('Baseline', first_counts=[2, -1]),
            phase1('Baseline', first_counts=[2, 4], first_kinds=['prefix']),
            phase1('Baseline', first_kinds=['prefix', 'other']),
        ]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                ablation.validate_phase1(value, 'Baseline')
        missing = phase1()
        missing.pop('first_kinds')
        with self.assertRaises(ValueError):
            ablation.validate_phase1(missing, 'Baseline')
        missing = phase1()
        missing.pop('method')
        with self.assertRaises(ValueError):
            ablation.validate_phase1(missing, 'Baseline')

    def test_dependency_is_lazy_and_methods_are_bound(self):
        fake = types.ModuleType('analysis.phase1_candidate_search')
        fake.METHODS = ablation.METHODS

        @contextlib.contextmanager
        def treatment(method):
            self.assertIn(method, ablation.METHODS)
            yield

        fake.treatment = treatment
        import analysis
        with mock.patch.dict(sys.modules, {'analysis.phase1_candidate_search': fake}), \
                mock.patch.object(analysis, 'phase1_candidate_search', fake, create=True):
            self.assertIs(ablation._phase1_module(), fake)
        wrong = types.ModuleType('analysis.phase1_candidate_search')
        wrong.METHODS = ('Baseline', 'MS', 'LA')
        with mock.patch.dict(sys.modules, {'analysis.phase1_candidate_search': wrong}), \
                mock.patch.object(analysis, 'phase1_candidate_search', wrong, create=True):
            with self.assertRaises(ValueError):
                ablation._phase1_module()


class Acceptance(unittest.TestCase):
    def verify(self, rows, job=('S1', 42, ablation.ONLINE), hashes=None,
               weight=None, candidate='Baseline', fake=None):
        fake = fake or FakeModules()
        if weight is None:
            weight = {'tensor_sha256': 'c' * 64, 'seed': 42}
        ablation.verify_original(rows, job, hashes or [r['exogenous_hash'] for r in rows],
                                 weight, candidate, p0_module=fake.p0(),
                                 m3_module=fake.m3())
        return fake

    def test_valid_rows_pass_and_verify_p0_first(self):
        rows = [row()]
        fake = self.verify(rows)
        self.assertEqual(fake.verifications[0][0], ('S1', 42, ablation.ONLINE))
        self.assertEqual(fake.tensor_checks[0][0], ('S1', 42, ablation.ONLINE))
        self.assertFalse(fake.tensor_checks[0][2])

    def test_true_dpp_physical_budget_and_score_optimal(self):
        cases = [
            {'true_dpp_accepted': False},
            {'upper_objective_mode': 'linear'},
            {'physical_violations': {'q': 1, 'e': 0}},
            {'physical_raw_excess': {'q': 0.0, 'e': 1e-9}},
            {'search_record': dict(row()['search_record'], budget=0)},
            {'search_record': dict(row()['search_record'], used=17)},
            {'candidate_count': 17},
        ]
        for change in cases:
            value = copy.deepcopy(row())
            value.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.verify([value])
        not_optimal = copy.deepcopy(row())
        not_optimal['candidate_count'] = 1
        not_optimal['search_record']['used'] = 1
        not_optimal['search_record']['candidate_path'] = [
            {'b': not_optimal['action']['b'], 'active_score': 2.0}]
        with self.assertRaises(ValueError):
            self.verify([not_optimal])
        duplicate = copy.deepcopy(row())
        duplicate['search_record']['candidate_path'][1]['b'] = duplicate['action']['b']
        with self.assertRaises(ValueError):
            self.verify([duplicate])

    def test_phase1_record_is_required(self):
        value = row()
        value['search_record'].pop('phase1')
        with self.assertRaises(ValueError):
            self.verify([value])

    def test_fast_sd_updates_only_inside_pass_window(self):
        def s3_row(index, updates=0):
            search = row(index)['search_record']
            search['phase1'] = phase1('Baseline')
            return row(index, method=ablation.FAST, original=ablation.FAST,
                       scenario='S3', online_updates=updates,
                       parameter_sha256_after=('e' if updates else 'c') * 64,
                       state_hash='b' * 64, after_state_hash='b' * 64,
                       search_record=search)
        early = [s3_row(0), s3_row(1, updates=1)]
        with self.assertRaises(ValueError):
            self.verify(early, job=('S3', 42, ablation.FAST),
                        hashes=[r['exogenous_hash'] for r in early])
        rows = [s3_row(index, updates=1 if index == 60 else 0)
                for index in range(61)]
        self.verify(rows, job=('S3', 42, ablation.FAST),
                    hashes=[r['exogenous_hash'] for r in rows])

    def test_p0_or_tensor_acceptance_failure_propagates(self):
        bad_p0 = FakeModules()
        bad_p0.p0 = lambda: types.SimpleNamespace(
            verify=lambda *args: (_ for _ in ()).throw(RuntimeError('p0')))
        with self.assertRaises(RuntimeError):
            self.verify([row()], fake=bad_p0)
        bad_tensor = FakeModules()
        bad_tensor.m3 = lambda: types.SimpleNamespace(
            validate_tensors=lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('tensor')))
        with self.assertRaises(RuntimeError):
            self.verify([row()], fake=bad_tensor)

    def test_relabel_and_restore_do_not_mutate_source(self):
        original = [row()]
        new_job = ('legacy', 42, 'Baseline')
        relabeled = ablation.relabel(original, new_job)
        self.assertEqual((relabeled[0]['scenario'], relabeled[0]['seed'],
                          relabeled[0]['method']), new_job)
        self.assertEqual(original[0]['scenario'], 'S1')
        restored = ablation.restore(relabeled, ('S1', 42, ablation.ONLINE))
        self.assertEqual((restored[0]['scenario'], restored[0]['seed'],
                          restored[0]['method']), ('S1', 42, ablation.ONLINE))


class BaselineComparison(unittest.TestCase):
    def test_exact_reference_match(self):
        rows = [row()]
        reference = [row(original=ablation.ONLINE)]
        ablation.compare_reference(rows, reference, ('S1', 42, 'Baseline'))

    def test_each_required_field_and_candidate_ledger_is_compared(self):
        rows = [row()]
        reference = [row(original=ablation.ONLINE)]
        fields = ('exogenous_hash', 'action', 'active_score', 'after_state_hash',
                  'parameter_sha256_after', 'online_updates')
        for field in fields:
            changed = copy.deepcopy(reference)
            current = changed[0][field]
            changed[0][field] = ('f' * 64 if field.endswith('hash') else
                                 1 if field == 'online_updates' else
                                 {'changed': True} if field == 'action' else 9.0)
            with self.subTest(field=field), self.assertRaises(ValueError):
                ablation.compare_reference(rows, changed, ('S1', 42, 'Baseline'))
        changed_mask = copy.deepcopy(reference)
        changed_mask[0]['search_record']['candidate_path'][1]['b'][0][0] = 1
        with self.assertRaises(ValueError):
            ablation.compare_reference(rows, changed_mask, ('S1', 42, 'Baseline'))
        changed_score = copy.deepcopy(reference)
        changed_score[0]['search_record']['candidate_path'][1]['active_score'] = 3.0
        with self.assertRaises(ValueError):
            ablation.compare_reference(rows, changed_score, ('S1', 42, 'Baseline'))
        changed_count = copy.deepcopy(reference)
        changed_count[0]['candidate_count'] = 1
        changed_count[0]['search_record']['used'] = 1
        changed_count[0]['search_record']['candidate_path'] = [
            changed_count[0]['search_record']['candidate_path'][0]]
        with self.assertRaises(ValueError):
            ablation.compare_reference(rows, changed_count, ('S1', 42, 'Baseline'))

    def test_input_hash_mismatch_is_rejected_against_reference(self):
        rows = [row(exogenous_hash='0' * 64)]
        reference = [row(original=ablation.ONLINE)]
        with self.assertRaises(ValueError):
            ablation.compare_reference(rows, reference, ('S1', 42, 'Baseline'))


class Checkpoint(unittest.TestCase):
    def key(self):
        return ablation.checkpoint_key(
            ('S1', 42, 'LoadAware'), 'i' * 64,
            {'upper_objective_mode': 'true_dpp'}, {'tensor_sha256': 'c' * 64},
            {'inputs': 'a' * 64, 'p0': {'sha256': 'b' * 64}})

    def test_sealed_checkpoint_binding_is_exact(self):
        key = self.key()
        doc = dict(key, gate={'path': 'invocations/x/formal_gpu_gate.log',
                              'bytes': 1, 'sha256': 'd' * 64},
                   records=[row(method='LoadAware')])
        ablation.validate_checkpoint(doc, key)
        for field in ('job', 'identity', 'config', 'weight', 'reference'):
            changed = copy.deepcopy(doc)
            changed[field] = 'changed'
            with self.subTest(field=field), self.assertRaises(ValueError):
                ablation.validate_checkpoint(changed, key)
        missing = copy.deepcopy(doc)
        missing.pop('records')
        with self.assertRaises(ValueError):
            ablation.validate_checkpoint(missing, key)
        missing = copy.deepcopy(doc)
        missing.pop('gate')
        with self.assertRaises(ValueError):
            ablation.validate_checkpoint(missing, key)


class ExecuteReferenceGate(unittest.TestCase):
    """Drive execute() with all IO and trajectory work replaced by fakes."""

    def setUp(self):
        self.p0_verifications = []
        self.tensor_checks = []
        self.trajectories = []
        self.treatments = []
        self.seals = []
        self.reads = []
        self.gate_checks = []
        self.loads = []

    def _original_rows(self, scenario, seed, method, candidate):
        return [row(index=index, method=candidate, original=method,
                    scenario=scenario, seed=seed,
                    state_hash='d' * 64, after_state_hash='d' * 64)
                for index in range(ablation.HORIZONS[scenario])]

    def _p0_module(self, rows):
        def verify(frame_rows, job, hashes, weight):
            self.p0_verifications.append((job, len(frame_rows), weight))

        def trajectory(case, method, model):
            self.trajectories.append((case.scenario, method))
            return copy.deepcopy(rows)

        return types.SimpleNamespace(
            OUT=object(), M2=object(),
            verify=verify,
            trajectory=trajectory,
            bound_model=lambda module, weight: object(),
            policy=types.SimpleNamespace(
                _archive_comparison_value=lambda value: copy.deepcopy(value)),
        )

    def _m3_module(self, cached_doc):
        def read_sealed(path):
            self.reads.append(path)
            return copy.deepcopy(cached_doc)

        def verify_gate(root, path, gate):
            self.gate_checks.append(gate)
            return gate

        def seal(root, path, value):
            self.seals.append(copy.deepcopy(value))
            return {'path': 'sealed', 'bytes': 1, 'sha256': 'e' * 64}

        def receipt(root, path):
            return {'path': 'chunk', 'bytes': 1, 'sha256': 'f' * 64}

        def validate_tensors(frame_rows, weight, job, *, frozen):
            self.tensor_checks.append((job, weight, frozen))

        return types.SimpleNamespace(
            read_sealed=read_sealed, verify_gate=verify_gate, seal=seal,
            receipt=receipt, validate_tensors=validate_tensors)

    def _phase1_module(self):
        fake = types.SimpleNamespace(METHODS=ablation.METHODS)

        @contextlib.contextmanager
        def treatment(method):
            self.treatments.append(method)
            yield

        fake.treatment = treatment
        return fake

    @staticmethod
    def _p0_binding(scenario, seed):
        return {
            'kind': 'p0', 'scenario': scenario, 'seed': seed,
            'method': ablation.reference_method(scenario),
            'receipt': {'path': 'chunks/x', 'bytes': 1, 'sha256': 'e' * 64},
            'p0_identity': 'i' * 64,
        }

    @staticmethod
    def _archive_binding(scenario, seed):
        return {
            'kind': 'archive', 'scenario': scenario, 'seed': seed,
            'method': ablation.reference_method(scenario),
            'source': {'path': 'm2/x', 'sha256': 'd' * 64},
        }

    def _run(self, job, binding, *, cached=False, mutate=None,
             reference_mutate=None):
        for values in (self.p0_verifications, self.tensor_checks,
                       self.trajectories, self.treatments, self.seals,
                       self.reads, self.gate_checks, self.loads):
            values.clear()
        scenario, seed, method = job
        original_method = ablation.reference_method(scenario)
        original_scenario = 'S1' if scenario == 'legacy' else scenario
        rows = self._original_rows(original_scenario, seed, original_method, method)
        if mutate is not None:
            mutate(rows)
        case = types.SimpleNamespace(
            scenario=scenario, seed=seed,
            hashes=[item['exogenous_hash'] for item in rows])
        weight = {'tensor_sha256': 'c' * 64, 'seed': seed}
        binding = dict(binding, weight=weight)
        p0 = self._p0_module(rows)
        path = mock.Mock()
        path.exists.return_value = cached
        reference = ablation._reference_signature(case, binding)
        key = ablation.checkpoint_key(job, 'i' * 64, {'config': 'x'}, weight, reference)
        if cached:
            cached_doc = dict(
                key, gate={'path': 'g', 'bytes': 1, 'sha256': 'd' * 64},
                records=ablation.relabel(rows, job))
            m3 = self._m3_module(cached_doc)
        else:
            m3 = self._m3_module(None)
        phase1 = self._phase1_module()

        def load(binding_arg, hashes, p0_module, m3_module):
            self.loads.append((binding_arg, list(hashes)))
            reference_rows = copy.deepcopy(rows)
            if reference_mutate is not None:
                reference_mutate(reference_rows)
            return reference_rows

        original_compare = ablation.compare_reference
        with mock.patch.object(ablation, '_p0', return_value=p0), \
                mock.patch.object(ablation, '_m3', return_value=m3), \
                mock.patch.object(ablation, '_phase1_module', return_value=phase1), \
                mock.patch.object(ablation, '_run_case', side_effect=lambda case, scenario: case), \
                mock.patch.object(ablation, 'chunk_path', return_value=path), \
                mock.patch.object(ablation, 'load_p0_reference', side_effect=load) as load_mock, \
                mock.patch.object(ablation, 'compare_reference',
                                  wraps=original_compare) as compare_mock:
            returned = ablation.execute(case, job, weight, 'i' * 64,
                                        {'path': 'g'}, binding, {'config': 'x'})
        return types.SimpleNamespace(receipt=returned, load=load_mock,
                                     compare=compare_mock, p0=p0, m3=m3)

    def test_only_baseline_loads_and_compares_a_p0_reference(self):
        for method in ablation.METHODS:
            with self.subTest(method=method):
                result = self._run(('S3', 42, method),
                                   self._p0_binding('S3', 42))
                expected = int(method == 'Baseline')
                self.assertEqual(result.load.call_count, expected)
                self.assertEqual(result.compare.call_count, expected)
                self.assertEqual(len(self.p0_verifications), 1)
                self.assertEqual(len(self.tensor_checks), 1)
                self.assertEqual(len(self.seals), 1)
                self.assertEqual(self.treatments, [method])

    def test_baseline_p0_comparison_is_still_enforced(self):
        def change_action(reference):
            reference[0]['action'] = action([[0, 1], [1, 0]])

        with self.assertRaises(ValueError):
            self._run(('S3', 42, 'Baseline'),
                      self._p0_binding('S3', 42),
                      reference_mutate=change_action)
        self.assertEqual(len(self.loads), 1)

    def test_legacy_has_no_original_reference_for_any_method(self):
        for method in ablation.METHODS:
            with self.subTest(method=method):
                result = self._run(('legacy', 42, method),
                                   self._archive_binding('legacy', 42))
                self.assertEqual(result.load.call_count, 0)
                self.assertEqual(result.compare.call_count, 0)
                self.assertEqual(len(self.p0_verifications), 1)
                self.assertEqual(len(self.tensor_checks), 1)
                self.assertEqual(self.treatments, [method])

    def test_treatment_keeps_true_dpp_and_independent_verification(self):
        result = self._run(('S3', 42, 'MultiScale'),
                           self._p0_binding('S3', 42))
        self.assertEqual(result.load.call_count, 0)
        self.assertEqual(result.compare.call_count, 0)
        self.assertEqual(len(self.p0_verifications), 1)
        self.assertEqual(self.p0_verifications[0][0], ('S3', 42, ablation.FAST))
        self.assertEqual(len(self.tensor_checks), 1)

        def reject_true_dpp(frame_rows):
            frame_rows[0]['true_dpp_accepted'] = False

        with self.assertRaises(ValueError):
            self._run(('S3', 42, 'MultiScale'),
                      self._p0_binding('S3', 42), mutate=reject_true_dpp)
        self.assertEqual(len(self.p0_verifications), 1)

    def test_cached_seal_recovery_skips_trajectory_and_reseal(self):
        result = self._run(('S3', 42, 'LoadAware'),
                           self._p0_binding('S3', 42), cached=True)
        self.assertEqual(self.trajectories, [])
        self.assertEqual(self.treatments, [])
        self.assertEqual(self.seals, [])
        self.assertEqual(len(self.reads), 1)
        self.assertEqual(len(self.gate_checks), 1)
        self.assertEqual(len(self.tensor_checks), 1)
        self.assertEqual(result.load.call_count, 0)
        self.assertEqual(result.compare.call_count, 0)

        baseline = self._run(('S3', 42, 'Baseline'),
                             self._p0_binding('S3', 42), cached=True)
        self.assertEqual(self.trajectories, [])
        self.assertEqual(self.seals, [])
        self.assertEqual(baseline.load.call_count, 1)
        self.assertEqual(baseline.compare.call_count, 1)


class ActionChecks(unittest.TestCase):
    def test_binary_b_and_l_masks_are_required(self):
        ablation._check_action({'action': action()})
        for key in ('b', 'l'):
            for value in (2, -1, 0.5, True, '1'):
                bad = action()
                bad[key] = [[value, 0], [0, 1]]
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    ablation._check_action({'action': bad})
            empty = action()
            empty[key] = []
            with self.subTest(key=key, value='empty'), self.assertRaises(ValueError):
                ablation._check_action({'action': empty})
            tuple_mask = action()
            tuple_mask[key] = ((1, 0), (0, 1))
            with self.subTest(key=key, value='tuple'), self.assertRaises(ValueError):
                ablation._check_action({'action': tuple_mask})

    def test_missing_action_and_negative_frequency_are_rejected(self):
        missing = action()
        missing.pop('l')
        with self.assertRaises(ValueError):
            ablation._check_action({'action': missing})
        negative = action()
        negative['f_bs'] = [[-1, 0], [0, 0]]
        with self.assertRaises(ValueError):
            ablation._check_action({'action': negative})
        nonfinite = action()
        nonfinite['f_sat'] = [[float('inf'), 0], [0, 0]]
        with self.assertRaises(ValueError):
            ablation._check_action({'action': nonfinite})


class JsonScalars(unittest.TestCase):
    def test_scalar_adapter_is_json_clean(self):
        class Scalar:
            def __init__(self, value):
                self.value = value

            def item(self):
                return self.value

        cleaned = ablation._clean({'integer': Scalar(3), 'flag': Scalar(True)})
        self.assertEqual(cleaned, {'integer': 3, 'flag': True})
        self.assertIs(type(cleaned['integer']), int)
        self.assertIs(type(cleaned['flag']), bool)
        self.assertIsInstance(ablation.checksum({'integer': Scalar(3)}), str)

        class FloatScalar(float):
            def item(self):
                return float(self)

        self.assertIs(type(ablation._clean(FloatScalar(1.5))), float)

    @unittest.skipUnless(np is not None, 'numpy is not installed')
    def test_numpy_scalars_are_json_clean(self):
        value = {'integer': np.int64(3), 'count': np.int32(2),
                 'real': np.float64(1.5), 'flag': np.bool_(True)}
        cleaned = ablation._clean(value)
        self.assertIs(type(cleaned['integer']), int)
        self.assertIs(type(cleaned['count']), int)
        self.assertIs(type(cleaned['real']), float)
        self.assertIs(type(cleaned['flag']), bool)
        self.assertIsInstance(ablation.checksum(value), str)
        with self.assertRaises(ValueError):
            ablation._clean({'real': np.float64('inf')})


if __name__ == '__main__':
    unittest.main()
