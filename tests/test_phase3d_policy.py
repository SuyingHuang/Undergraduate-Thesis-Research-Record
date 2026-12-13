"""Phase 3D input, decoder, and historical CPU trajectory contracts."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import p0_experiment as p0
from analysis import phase3a_inputs, phase3b_inputs, phase3b_train
from analysis import phase3c_inputs as historical
from analysis import phase3c_policy as previous
from analysis import phase3d_inputs as inputs
from analysis import phase3d_policy as policy
from analysis import phase3d_verify as verifier
from analysis import run_v2_milestone3_realistic as m3
from analysis import v2_hybrid_search as hybrid
from analysis.run_search_ablation import build_exogenous_tape
from analysis.run_v2_physical_step2_benchmark import first_difference, scientific_projection
from analysis.scale_3x10_topk_decoder import TopKDecoder
from analysis.scale_3x10_trajectory import hash_inputs


C = ('C_trueDPP_b16', 'C_BlockRotate_b16', 'C_Interleave_b16',
     'C_InterleaveRotate_b16', 'C_InterleaveUserRotate_b16')
N = ('Baseline', 'Gated_DropDuplicate', 'MultiScale', 'Uniform_K0', 'Pressure_K0',
     'Station_K0', 'Global_K4', 'Uniform_K4', 'Pressure_K4', 'Station_K4')
HEAD = ('Station_K0', 'Station_K4')
PRESSURE = ('Pressure_K0', 'Pressure_K4')
SCENARIOS = ('A0', 'A1', 'A2', 'A3', 'A4', 'B0', 'B1', 'B2')
SEEDS = (42, 123, 456, 789, 1000)
CHANNEL_SEED = 33000
CLOCKS = (*previous.DECISION_CLOCKS, 'backbone_train_ms', 'pressure_ms', 'order_ms')
CHANNELS = {'R_bs_bps': 'R_bs', 'R_sat_bps': 'R_sat', 'T_prop_s': 'T_prop'}


def _cpu_case(frames):
    case = historical.case_for('B2', 0, frames=frames)
    case.cfg.dnn_device = 'cpu'
    return case


def _science(row):
    return scientific_projection({key: value for key, value in row.items() if key not in CLOCKS})


class Phase3dInputsTest(unittest.TestCase):
    def test_bindings_and_exogenous_seed_isolation(self):
        self.assertEqual(inputs.ROOT, Path(__file__).resolve().parents[1])
        self.assertEqual(inputs.OUT, inputs.ROOT / 'results/v2_physical_scaling_20261205'
                         / 'phase3d_teacher_ranking_5seed')
        self.assertEqual((inputs.SCENARIOS, inputs.C, inputs.N, inputs.METHODS,
                          inputs.HEAD, inputs.FACTOR, policy.QUOTA_METHODS),
                         (SCENARIOS, C, N, C + N, HEAD, N[2:], N[3:]))
        self.assertIs(policy.weights, previous.weights)
        self.assertEqual(list(inputs.jobs()), [(s, r, method) for s in SCENARIOS
                                               for r in range(10) for method in C + N])
        fresh, old = set(), set()
        for r in range(10):
            seed = SEEDS[r % len(SEEDS)]
            binding = inputs.binding(r)
            self.assertEqual(binding, dict(replicate_id=r, model_seed=seed, policy_seed=seed,
                                           workload_seed=44000 + r, channel_seed=34000 + r))
            for key in ('workload_seed', 'channel_seed'):
                fresh.add(binding[key])
                old.update(phase.binding(r)[key] for phase in (phase3a_inputs, phase3b_inputs, historical))
        self.assertEqual(len(fresh), 20)
        self.assertTrue(fresh.isdisjoint(old))

    def test_legacy_input_hashes_and_prefix_alignment(self):
        scenario, r, frames = 'B2', 5, 20
        case = inputs.case_for(scenario, r)
        prefix = inputs.case_for(scenario, r, frames=frames)
        rng = np.random.Generator(np.random.PCG64(44000 + r))
        noise = np.clip(3 * rng.standard_normal((512, 3, 10)), -5, 5)
        expected_work = (phase3a_inputs.means(scenario, r)[:, :, None] + noise) * 1e6
        rates = build_exogenous_tape(prefix.cfg, frames, 34000 + r)
        self.assertEqual((case.scenario, case.seed, case.cfg.channel_backend,
                          case.cfg.upper_objective_mode, case.cfg.eval_budget, case.cfg.sim_frames),
                         ('S1', 42, 'legacy', 'true_dpp', 16, 512))
        self.assertIsNone(case.pass_mask)
        self.assertFalse(case.workloads.flags.writeable)
        np.testing.assert_array_equal(case.workloads, expected_work)
        np.testing.assert_array_equal(prefix.workloads, expected_work[:frames])
        self.assertEqual(prefix.cfg.sim_frames, frames)
        self.assertEqual(prefix.hashes, case.hashes[:frames])
        for frame, (work, entry, digest) in enumerate(zip(
                expected_work, case.legacy_tape, case.hashes, strict=True)):
            channels = {key: entry[name] for key, name in CHANNELS.items()}
            self.assertEqual(digest, hash_inputs(dict(workload_bits=work, channels=channels)), frame)
            if frame < frames:
                np.testing.assert_equal(entry, rates[frame])
                np.testing.assert_equal(prefix.legacy_tape[frame], rates[frame])

    def test_stratified_samples_and_all_80_stable_period_picks(self):
        checked = 0
        for i, scenario in enumerate(SCENARIOS):
            self.assertEqual(inputs.windows(scenario), historical.windows(scenario))
            for r in range(10):
                with self.subTest(scenario=scenario, replicate=r):
                    samples = inputs.sample_frames(scenario, r)
                    self.assertEqual(samples, historical.sample_frames(scenario, r))
                    self.assertEqual(samples, [8 * b + (b + 3 * r + i) % 8 for b in range(64)])
                    frame = inputs.exact_frame(scenario, r)
                    self.assertIn(frame, range(128, 512))
                    self.assertEqual(frame, samples[16 + (7 * r + 11 * i) % 48])
                    checked += 1
        self.assertEqual(checked, 80)


def _decoder(method, *, capacity=(4, 0, 4), forecast=7, scores=None, queue=None,
             mu=None, **overrides):
    work = np.zeros((3, 10))
    for i, n in enumerate(capacity):
        work[i, :n] = 1e6
    work[1, 7:] = (1e6, 1e6, 28e6)
    local = np.zeros_like(work, dtype=np.uint8)
    local[1, 9] = 1
    bs_ok = np.ones_like(work, dtype=bool)
    sat_ok = bs_ok.copy()
    bs_ok[1, 7] = sat_ok[1, 8] = False  # Forced LEO and forced BS.
    logits = np.zeros_like(work) if scores is None else scores
    topk = TopKDecoder(logits, local, work, bs_ok=bs_ok, sat_ok=sat_ok)
    env = SimpleNamespace(Q_bs=np.zeros_like(work) if queue is None else queue)
    return policy.QuotaDecoder(method, topk, forecast, budget=16, env=env, workload=work,
                               local=local, logits=logits, n=topk.optional.sum(axis=1),
                               mu=mu, **overrides)


class Phase3dDecoderTest(unittest.TestCase):
    def test_uniform_integer_allocation_capacity_and_ties(self):
        high_right = np.zeros((3, 10))
        high_right[2, :2] = 1.
        cases = (
            ('Uniform_K4', (4, 4, 4), 7, None, 6, (2, 1, 1), [0, 3, 4, 5, 6]),
            ('Uniform_K4', (4, 4, 4), 7, high_right, 6, (1, 1, 2), [0, 3, 4, 5, 6]),
            ('Uniform_K4', (1, 0, 1), 30, None, 2, (1, 0, 1), [0, 1, 2]),
            ('Uniform_K4', (0, 0, 0), 30, None, 0, (0, 0, 0), [0]),
            ('Uniform_K0', (4, 0, 4), 2, None, 1, (1, 0, 0), [0, 1, 2, 3]),
            ('Uniform_K0', (4, 0, 4), 1, None, 0, (0, 0, 0), [0, 1, 2]),
            ('Uniform_K0', (4, 0, 4), 30, None, 8, (4, 0, 4), [0, 2, 4, 6, 8]),
        )
        for method, capacity, forecast, scores, k0, q, counts in cases:
            with self.subTest(method=method, capacity=capacity, forecast=forecast, logits=scores is not None):
                decoder = _decoder(method, capacity=capacity, forecast=forecast, scores=scores)
                topk, quota = decoder.topk, decoder.decoded
                k = sum(q)
                self.assertEqual((quota['k0'], quota['kq'], quota['k']), (k0, None, k))
                np.testing.assert_array_equal(decoder.mu, [k / 3] * 3)
                np.testing.assert_array_equal(quota['q'], q)
                np.testing.assert_array_equal(quota['global_mask'], topk.prefix(k))
                target = topk.prefix(0)
                for i, count in enumerate(q):
                    target[i, :count] = 0
                np.testing.assert_array_equal(quota['target_mask'], target)
                record = decoder.phase1_record()
                self.assertEqual(record['first_counts'], counts)
                self.assertIs(record['multiscale_triggered'], k >= 7)
                for mask, count in zip(decoder.first_batch(), counts, strict=True):
                    np.testing.assert_array_equal(mask, target if count == k else topk.prefix(count))
                    self.assertEqual(mask[1, 7:].tolist(), [0, 1, 0])

    def test_pressure_in_bits_includes_forced_routes_and_excludes_local_work(self):
        queue = np.zeros((3, 10))
        queue[0, :2], queue[1, 9] = (2e6, 4e6), 1e6
        expected = np.array([10e6, 3e6, 4e6])
        for method, k, q in (('Pressure_K0', 6, (4, 0, 2)), ('Pressure_K4', 4, (3, 0, 1))):
            with self.subTest(method=method):
                decoder = _decoder(method, queue=queue, profile=True)
                np.testing.assert_array_equal(decoder.phase1_record()['pressure_bits'], expected)
                np.testing.assert_allclose(decoder.mu, k * expected / expected.sum(), rtol=0, atol=1e-12)
                self.assertEqual(decoder.decoded['k'], k)
                np.testing.assert_array_equal(decoder.decoded['q'], q)
                self.assertTrue(m3.nonnegative(decoder.pressure_ms))

    def test_zero_pressure_falls_back_to_uniform(self):
        # Positive optional capacity implies positive new work in the physical model.
        # Supply a zero pressure ledger to exercise the fallback at positive K.
        with patch('analysis.phase1_candidate_search.pressure_bits', return_value=[0., 0., 0.]):
            for method in PRESSURE:
                with self.subTest(method=method):
                    decoder = _decoder(method, capacity=(4, 4, 4))
                    uniform = _decoder(method.replace('Pressure', 'Uniform'), capacity=(4, 4, 4))
                    np.testing.assert_array_equal(decoder.mu, uniform.mu)
                    np.testing.assert_array_equal(decoder.decoded['q'], uniform.decoded['q'])
                    self.assertGreater(decoder.decoded['k'], 0)

    def test_same_k_target_override_and_multiscale_global_counterfactual(self):
        means = (2., 0., 2.)
        original = _decoder('Station_K4', mu=means)
        target = original.decoded['target_mask'].copy()
        target[0, 0], target[0, 2] = 1, 0
        override = _decoder('Station_K4', mu=means, override_mask=target)
        self.assertEqual(override.phase1_record(), original.phase1_record())
        self.assertEqual(override.decoded.keys(), original.decoded.keys())
        for key in original.decoded:
            expected = target if key == 'target_mask' else original.decoded[key]
            np.testing.assert_array_equal(override.decoded[key], expected, err_msg=key)
        slot = original.phase1_record()['first_counts'].index(original.decoded['k'])
        for i, (mask, before) in enumerate(zip(override.first_batch(), original.first_batch(), strict=True)):
            np.testing.assert_array_equal(mask, target if i == slot else before)
        illegal = target.copy()
        illegal[1, 7] = 1
        for invalid in (illegal, original.decoded['global_mask'], target.ravel()):
            with self.assertRaises(ValueError):
                _decoder('Station_K4', mu=means, override_mask=invalid)

        global_replay = _decoder('MultiScale', override_k=original.decoded['k'])
        quota = global_replay.decoded
        self.assertEqual((quota['k0'], quota['k']), (6, 4))
        self.assertIsNone(global_replay.mu)
        np.testing.assert_array_equal(quota['q'], [4, 0, 0])
        np.testing.assert_array_equal(quota['target_mask'], global_replay.topk.prefix(4))
        self.assertEqual(global_replay.phase1_record()['first_counts'], [0, 3, 4, 5, 6])
        for k in (-1, 9):
            with self.assertRaises(ValueError):
                _decoder('MultiScale', override_k=k)


class Phase3dTeacherTest(unittest.TestCase):
    def test_cpu_teacher_trajectory_and_independent_visit_audit(self):
        case = _cpu_case(4)
        legacy = previous.trajectory(deepcopy(case), C[0], None, CHANNEL_SEED)
        for method in C:
            with self.subTest(method=method):
                snapshots = {}
                rows = policy.trajectory(deepcopy(case), method, None, CHANNEL_SEED, profile=True,
                                         snapshots=snapshots)
                verifier.verify(rows, case, method, None, formal=False)
                verifier.verify_snapshots(snapshots, rows, method, None)
                self.assertEqual(snapshots, {})
                for row, expected in zip(rows, legacy, strict=True):
                    verifier.verify_teacher(row, method)
                    self.assertEqual((row['compute_device'], row['upper_objective_mode']), ('cpu', 'true_dpp'))
                    search = row['search_record']
                    self.assertEqual(search['budget'], 16)
                    self.assertEqual(row['candidate_count'], len(search['candidate_path']))
                    self.assertEqual(row['online_updates'], 0)
                    self.assertTrue(m3.nonnegative(row['order_ms']))
                    self.assertTrue(all(row[key] is None for key in CLOCKS if key != 'order_ms'))
                    if method == C[0]:
                        observed = _science(row)
                        observed['search_record'].pop('teacher')
                        self.assertIsNone(first_difference(observed, _science(expected)), row['frame'])

                tampered = deepcopy(rows[0])
                tampered['search_record']['teacher']['attempts'][0]['remaining'] += 1
                with self.assertRaisesRegex(ValueError, 'wrong teacher attempt'):
                    verifier.verify_teacher(tampered, method)
                wrong_hash = dict(rows[0], exogenous_hash=rows[1]['exogenous_hash'])
                for misaligned in (rows[1:] + rows[:1], [wrong_hash, *rows[1:]]):
                    with self.assertRaisesRegex(ValueError, 'frame identity'):
                        verifier.verify(misaligned, case, method, None, formal=False)


class Phase3dNeuralTrajectoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        seed = SEEDS[0]
        cls.weight = policy.weights()[seed]
        cls.model = p0.bound_model(p0.M2, cls.weight).eval()
        cls.head = phase3b_train.load_head(seed)
        cls.head_sha = phase3b_train.checkpoints()[seed]['head_sha256']

    def _run(self, case, method, *, snapshots=None, profile=False):
        head, head_sha = (self.head, self.head_sha) if method in HEAD else (None, None)
        rows = policy.trajectory(deepcopy(case), method, self.model, CHANNEL_SEED,
                                 head=head, snapshots=snapshots, profile=profile)
        verifier.verify(rows, case, method, self.weight, formal=False, head_sha256=head_sha)
        if snapshots is not None:
            verifier.verify_snapshots(snapshots, rows, method, self.weight, head_sha256=head_sha)
        self.assertEqual(len(rows), len(case.workloads))
        for row in rows:
            self.assertEqual(row['compute_device'], 'cpu')
            self.assertEqual(row['search_record']['budget'], 16)
            self.assertNotIn('teacher', row['search_record'])
            self.assertIsNone(row['quota_update'])
            self.assertIsNone(row['anchor_sha256'])
            self.assertEqual((row['head_before'], row['head_after']), (head_sha, head_sha))
            self.assertEqual('quota' in row, method in N[3:])
            if head is not None:
                quota = row['quota']
                self.assertEqual(quota['head_sha256'], head_sha)
                self.assertTrue(m3.is_sha(quota['live_site_sha256']))
                self.assertEqual(quota['site_sha256'], quota['live_site_sha256'])
            used = set()
            if profile:
                if method in N[3:]:
                    used.add('quota_decode_ms')
                if method in PRESSURE:
                    used.add('pressure_ms')
                if method in HEAD:
                    used.update(('quota_head_ms', 'probability_ms'))
                if row['online_update_frame']:
                    used.add('backbone_train_ms')
            for key in CLOCKS:
                if key in used:
                    self.assertTrue(m3.nonnegative(row[key]), (method, row['frame'], key))
                else:
                    self.assertIsNone(row[key], (method, row['frame'], key))
        return rows

    def _assert_parity(self, method, rows, expected):
        for row, control in zip(rows, expected, strict=True):
            self.assertIsNone(first_difference(_science(row), _science(control)), (method, row['frame']))

    def test_four_quota_paths_match_3c_across_a_real_backbone_update(self):
        case = _cpu_case(65)
        record = hybrid.OnlineSelfDistiller.record
        for method in ('Station_K0', 'Station_K4', 'Uniform_K0', 'Global_K4'):
            with self.subTest(method=method):
                snapshots, labels = {}, {}

                def observe(learner, frame, state, b, eligible, *, corrected=False):
                    record(learner, frame, state, b, eligible, corrected=corrected)
                    saved_frame, _, target, mask, saved_corrected = learner.replay[-1]
                    labels[saved_frame] = target.tolist(), mask.tolist(), saved_corrected

                with patch.object(hybrid.OnlineSelfDistiller, 'record', observe):
                    rows = self._run(case, method, snapshots=snapshots, profile=True)
                head = self.head if method in HEAD else None
                control = previous.trajectory(deepcopy(case), method, self.model, CHANNEL_SEED, head=head)
                self._assert_parity(method, rows, control)
                self.assertEqual(set(snapshots), {0, 64})
                self.assertEqual([row['frame'] for row in rows if row['online_update_frame']], [63])
                self.assertNotEqual(rows[63]['parameter_sha256_before'], rows[63]['parameter_sha256_after'])
                for boundary in snapshots:
                    if head is None:
                        self.assertIsNone(snapshots[boundary]['head'])
                    else:
                        torch.testing.assert_close(snapshots[boundary]['head'], head.state_dict(), rtol=0, atol=0)
                committed = {}
                for row in rows:
                    eligible = row['eligible_sat_mask']
                    if any(map(any, eligible)):
                        self.assertTrue(row['true_dpp_accepted'])
                        committed[row['frame']] = (row['action']['b'], eligible,
                                                     row['search_record']['successful_moves'] > 0)
                self.assertEqual(labels, committed)
                update = rows[63]['online_update']
                batch = update['batch_frames']
                self.assertEqual(sorted(batch), list(range(64)))
                self.assertEqual(update['corrected_batch_count'], sum(labels[t][2] for t in batch))

                head_sha = self.head_sha if head is not None else None
                with self.assertRaises(ValueError):
                    verifier.verify_snapshots({0: snapshots[0], 63: snapshots[64]}, rows,
                                              method, self.weight, head_sha256=head_sha)

    def test_original_neural_records_and_pressure_from_pre_frame_queues(self):
        case = _cpu_case(4)
        for method in (*N[:3], *PRESSURE, 'Uniform_K4'):
            with self.subTest(method=method):
                rows = self._run(case, method, profile=True)
                if method in N[:3]:
                    control = previous.trajectory(deepcopy(case), method, self.model, CHANNEL_SEED)
                    self._assert_parity(method, rows, control)
                else:
                    self._assert_parity(method, rows, self._run(case, method))
                if method in PRESSURE:
                    before = np.zeros((3, 10))
                    for row in rows:
                        local = np.asarray(row['action']['l'])
                        work = np.asarray(row['workload_bits'])
                        expected = before.sum(axis=1) + np.where(local == 0, work, 0.).sum(axis=1)
                        np.testing.assert_array_equal(row['search_record']['phase1']['pressure_bits'], expected)
                        quota = row['quota']
                        k = (quota['k0'] if method == 'Pressure_K0' else min(4, sum(quota['n'])))
                        self.assertEqual(quota['k'], k)
                        mu = k * expected / expected.sum() if expected.sum() else [k / 3] * 3
                        np.testing.assert_allclose(quota['mu'], mu, rtol=0, atol=1e-12)
                        before = np.asarray(row['after']['Q_bs_bits'])


if __name__ == '__main__':
    unittest.main()
