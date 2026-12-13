"""Read-only checks of Phase 3A inputs and short CPU policy trajectories."""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import torch

from analysis import p0_experiment as p0
from analysis import phase1_candidate_search, phase2_search
from analysis import phase3a_inputs as inputs
from analysis import phase3a_policy as policy
from analysis import v2_milestone3_scenarios as m3_scenarios
from analysis.run_search_ablation import build_exogenous_tape
from analysis.run_v2_physical_step2_benchmark import scientific_projection
from analysis.scale_3x10_trajectory import hash_inputs


FRAMES = 512
SEEDS = (42, 123, 456, 789, 1000)
STATIC_RATIOS = dict(zip(('A0', 'A1', 'A2', 'A3', 'A4'), (1, 1.35, 1.5, 1.65, 3)))
SCENARIOS = (*STATIC_RATIOS, 'B0', 'B1', 'B2')
METHODS = (
    'Baseline', 'MultiScale', 'Always_DropDuplicate', 'Gated_DropDuplicate',
    'Gated_AdaptiveBudget', 'C_trueDPP_b16',
)


def _expected_means(scenario, replicate):
    frame = np.arange(FRAMES)
    if scenario == 'B1':
        stages = [np.roll([16., 12., 8.], replicate + stage) for stage in range(4)]
        result = np.tile(stages[0], (FRAMES, 1))
        for stage, center in enumerate((128, 256, 384)):
            fraction = np.clip((frame - center + 16) / 32, 0, 1)
            result += fraction[:, None] * (stages[stage + 1] - stages[stage])
        return result
    if scenario == 'B2':
        result = np.full((FRAMES, 3), 12.)
        for block, duration in enumerate((4, 8, 16, 32, 32, 16, 8, 4)):
            start = 64 * block + 16
            result[start:start + duration] = np.roll([18., 12., 6.], replicate + block)
        return result

    if scenario == 'B0':
        ratio = 2 - np.abs(frame % 128 - 64) / 64
    else:
        ratio = np.full(FRAMES, STATIC_RATIOS[scenario])
    amplitude = 12 * (ratio - 1) / (ratio + 1)
    return np.roll(12 + amplitude[:, None] * np.array([1, 0, -1]), replicate % 3, axis=1)


def _input_hash(workload, entry):
    return hash_inputs({'workload_bits': workload, 'channels': {
        'R_bs_bps': entry['R_bs'], 'R_sat_bps': entry['R_sat'], 'T_prop_s': entry['T_prop'],
    }})


def _climb_path(search):
    """Recover the scored insertion order from P0's initial candidate and moves."""
    path = {}
    candidates = [(search['initial_b'], search['initial_G1'])]
    candidates.extend((move['b'], move['G1']) for move in search['moves'])
    for mask, score in candidates:
        path.setdefault(tuple(map(tuple, mask)), {'b': mask, 'active_score': score})
    return list(path.values())


class Phase3aInputsTest(unittest.TestCase):
    def test_public_rosters_paths_and_windows(self):
        self.assertEqual(inputs.ROOT, Path(__file__).resolve().parents[1])
        self.assertEqual(inputs.OUT, inputs.ROOT / 'results/v2_physical_scaling_20261205'
                         / 'phase3a_load_generalization')
        self.assertEqual(inputs.SCENARIOS, SCENARIOS)
        self.assertEqual(inputs.METHODS, METHODS)
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario):
                windows = inputs.windows(scenario)
                self.assertIsInstance(windows, list)
                self.assertTrue(windows)
                for name, start, stop in windows:
                    self.assertIsInstance(name, str)
                    self.assertTrue(name)
                    self.assertIsInstance(start, (int, np.integer))
                    self.assertIsInstance(stop, (int, np.integer))
                    self.assertTrue(0 <= start < stop <= FRAMES, (name, start, stop))
                self.assertEqual(len(windows), len({tuple(window) for window in windows}))

    def test_workloads_match_every_frame_and_share_disturbance(self):
        for replicate in range(10):
            draws = np.random.default_rng(41000 + replicate).standard_normal((FRAMES, 3, 10))
            disturbance = np.clip(3 * draws, -5, 5)
            expected_total = 360 + disturbance.sum(axis=(1, 2))
            for scenario in SCENARIOS:
                with self.subTest(scenario=scenario, replicate=replicate):
                    nominal = inputs.means(scenario, replicate)
                    actual = inputs.workloads(scenario, replicate) / 1e6
                    self.assertEqual(nominal.shape, (FRAMES, 3))
                    self.assertEqual(actual.shape, (FRAMES, 3, 10))
                    np.testing.assert_allclose(nominal, _expected_means(scenario, replicate),
                                               rtol=0, atol=1e-13)
                    np.testing.assert_allclose(nominal.sum(axis=1), 36, rtol=0, atol=1e-13)
                    self.assertTrue(np.all((1 <= actual) & (actual <= 28)))
                    np.testing.assert_allclose(actual - nominal[:, :, None], disturbance,
                                               rtol=0, atol=1e-13)
                    np.testing.assert_allclose(actual.sum(axis=(1, 2)), expected_total,
                                               rtol=0, atol=1e-12)

    def test_bindings_shared_tapes_hashes_and_route_feasibility(self):
        for replicate in range(10):
            seed = SEEDS[replicate % len(SEEDS)]
            channel_seed = 31000 + replicate
            with self.subTest(replicate=replicate):
                binding = inputs.binding(replicate)
                self.assertEqual(binding, dict(replicate_id=replicate, model_seed=seed,
                                               policy_seed=seed, workload_seed=41000 + replicate,
                                               channel_seed=channel_seed))
                self.assertTrue(all(type(value) is int for value in binding.values()))
                base = inputs.case_for('A0', replicate)
                tape = tuple(build_exogenous_tape(base.cfg, FRAMES, channel_seed))
                for scenario in SCENARIOS:
                    with self.subTest(scenario=scenario):
                        case = base if scenario == 'A0' else inputs.case_for(scenario, replicate)
                        self.assertIsInstance(case, m3_scenarios.ScenarioCase)
                        self.assertEqual((case.scenario, case.seed, case.cfg.sim_frames),
                                         ('S1', seed, FRAMES))
                        self.assertIsNone(case.pass_mask)
                        np.testing.assert_array_equal(case.workloads, inputs.workloads(scenario, replicate))
                        np.testing.assert_equal(case.legacy_tape, tape)
                        self.assertSequenceEqual(case.hashes, tuple(
                            _input_hash(work, entry)
                            for work, entry in zip(case.workloads, tape, strict=True)
                        ))
                        audit = m3_scenarios.case_evidence(case)['raw_transfer_audit']
                        self.assertGreater(audit['nonlocal_tasks'], 0)
                        for key in ('max_bs_transfer_s', 'max_leo_transfer_s'):
                            self.assertGreater(audit[key], 0)
                            self.assertLessEqual(audit[key], case.cfg.tau)


class Phase3aPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.weights = policy.weights()

    def test_frozen_checkpoint_bindings(self):
        self.assertEqual(set(self.weights), set(SEEDS))
        for seed, weight in self.weights.items():
            with self.subTest(seed=seed):
                self.assertIs(type(seed), int)
                self.assertEqual((weight['architecture'], weight['seed']), ('HierAttn', seed))

    def _verified_rows(self, case, method, model, weight, channel_seed):
        rows = policy.trajectory(case, method, model, channel_seed, profile=False)
        policy.verify(rows, case, method, weight, formal=False)
        for frame, row in enumerate(rows):
            with self.subTest(frame=frame):
                self.assertEqual((row['scenario'], row['seed'], row['method'], row['compute_device']),
                                 ('S1', case.seed, method, 'cpu'))
                search = row['search_record']
                path = search['candidate_path']
                self.assertEqual(len(path), row['candidate_count'])
                if method != p0.C:
                    accepted = sum(item['accepted_move'] for item in path)
                    self.assertEqual(search['successful_moves'], accepted)
                if method in phase2_search.METHODS:
                    corrected = search['successful_moves'] > 0
                    self.assertIs(search['phase1']['corrected'], corrected)
        return deepcopy(rows)

    def test_future_workload_and_trajectory_reset(self):
        replicate, burst_start = 5, 16
        frames = burst_start + 1
        method = 'Gated_AdaptiveBudget'
        binding = inputs.binding(replicate)
        weight = self.weights[binding['model_seed']]
        model = p0.bound_model(p0.M2, weight)
        original = inputs.case_for('A0', replicate, frames=frames)
        original.cfg.dnn_device = 'cpu'
        np.testing.assert_array_equal(original.workloads, inputs.workloads('A0', replicate)[:frames])

        workloads = original.workloads.copy()
        burst = inputs.workloads('B2', replicate)
        np.testing.assert_array_equal(workloads[:burst_start], burst[:burst_start])
        self.assertFalse(np.array_equal(workloads[burst_start], burst[burst_start]))
        workloads[burst_start] = burst[burst_start]
        last_hash = _input_hash(workloads[-1], original.legacy_tape[-1])
        self.assertNotEqual(last_hash, original.hashes[-1])
        changed = replace(original, workloads=workloads,
                          hashes=(*original.hashes[:burst_start], last_hash))

        initial = self._verified_rows(original, method, model, weight, binding['channel_seed'])
        intervened = self._verified_rows(changed, method, model, weight, binding['channel_seed'])
        repeated = self._verified_rows(original, method, model, weight, binding['channel_seed'])
        self.assertEqual(scientific_projection(initial[:burst_start]),
                         scientific_projection(intervened[:burst_start]))
        self.assertEqual(intervened[-1]['state_hash'], initial[-1]['state_hash'])
        self.assertEqual(intervened[-1]['exogenous_hash'], last_hash)
        self.assertEqual(scientific_projection(initial), scientific_projection(repeated))

        tagged = [dict(row, load_scenario='A0', **binding) for row in initial]
        policy.verify(tagged, original, method, weight, formal=False)
        for key, bad in dict(load_scenario='A1', replicate_id=0, model_seed=123,
                             policy_seed=123, workload_seed=41000, channel_seed=31000).items():
            with self.subTest(identity_field=key):
                tampered = [*tagged[:-1], dict(tagged[-1], **{key: bad})]
                with self.assertRaisesRegex(ValueError, 'frame load binding differs'):
                    policy.verify(tampered, original, method, weight, formal=False)

    def test_short_historical_s1_cpu_equivalence(self):
        seed, frames = SEEDS[0], 8
        historical = m3_scenarios.legacy_case('S1', seed, frames=frames)
        historical.cfg.dnn_device = 'cpu'
        bound_weight = self.weights[seed]
        actor = p0.bound_model(p0.M2, bound_weight)
        for method in METHODS:
            with self.subTest(method=method):
                if method == p0.C:
                    old_method, model, weight = p0.C, None, None
                    treatment = nullcontext()
                else:
                    old_method, model, weight = p0.ONLINE, actor, bound_weight
                    search = phase1_candidate_search if method in METHODS[:2] else phase2_search
                    treatment = search.treatment(method)
                with treatment:
                    old_rows = p0.trajectory(deepcopy(historical), old_method, model)
                new_rows = self._verified_rows(deepcopy(historical), method, model, weight, seed)
                self.assertEqual(len(old_rows), frames)
                self.assertEqual(len(new_rows), frames)
                for frame, (old, new) in enumerate(zip(old_rows, new_rows, strict=True)):
                    with self.subTest(frame=frame):
                        self.assertEqual(old['method'], old_method)
                        old = scientific_projection(dict(old, method=method))
                        new = scientific_projection(new)
                        old_search = old['search_record']
                        if method == p0.C and 'candidate_path' not in old_search:
                            old_search['candidate_path'] = _climb_path(old_search)
                        self.assertEqual(new, old)
