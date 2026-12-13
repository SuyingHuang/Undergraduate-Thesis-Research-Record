"""Audit Phase 3D inputs, historical checkpoints, and resume validation."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import DEFAULT, patch

import numpy as np
import torch

from analysis import p0_experiment as p0
from analysis import phase3a_inputs as phase3a
from analysis import phase3b_inputs as phase3b
from analysis import phase3b_model as quota_model
from analysis import phase3b_train
from analysis import phase3c_inputs as phase3c
from analysis import phase3d_inputs as inputs
from analysis import phase3d_policy as policy
from analysis import phase3d_run as runner
from analysis import phase3d_verify as verifier
from analysis import run_v2_milestone3_realistic as m3
from analysis.run_search_ablation import build_exogenous_tape
from analysis.scale_3x10_trajectory import hash_inputs


SCENARIOS = ('A0', 'A1', 'A2', 'A3', 'A4', 'B0', 'B1', 'B2')
SEEDS = (42, 123, 456, 789, 1000)
C = ('C_trueDPP_b16', 'C_BlockRotate_b16', 'C_Interleave_b16',
     'C_InterleaveRotate_b16', 'C_InterleaveUserRotate_b16')
N = ('Baseline', 'Gated_DropDuplicate', 'MultiScale', 'Uniform_K0', 'Pressure_K0',
     'Station_K0', 'Global_K4', 'Uniform_K4', 'Pressure_K4', 'Station_K4')
HEAD = ('Station_K0', 'Station_K4')
CHANNELS = {'R_bs_bps': 'R_bs', 'R_sat_bps': 'R_sat', 'T_prop_s': 'T_prop'}


def frame_inputs(workload, tape_entry):
    return dict(workload_bits=workload, channels={
        name: tape_entry[field] for name, field in CHANNELS.items()})


class Phase3dInputsTest(unittest.TestCase):
    def test_jobs_paths_and_seed_bindings(self):
        self.assertEqual(inputs.ROOT, Path(__file__).resolve().parents[1])
        self.assertEqual(inputs.OUT, inputs.ROOT / 'results/v2_physical_scaling_20261205'
                         / 'phase3d_teacher_ranking_5seed')
        self.assertEqual(inputs.SCENARIOS, SCENARIOS)
        for module in (inputs, runner):
            self.assertEqual((module.C, module.N, module.METHODS, module.HEAD, module.FACTOR),
                             (C, N, C + N, HEAD, N[2:]))
        self.assertEqual((inputs.SD, inputs.ANCHOR), ((), ()))

        jobs = list(inputs.jobs())
        self.assertEqual(jobs, [(s, r, method) for s in SCENARIOS for r in range(10)
                                for method in C + N])
        self.assertEqual(len(jobs), len(set(jobs)))
        self.assertEqual(len(jobs), 1200)
        for s, r, method in jobs:
            self.assertEqual(inputs.chunk(s, r, method),
                             inputs.OUT / 'chunks' / s / f'rep{r}' / f'{method}.json')
            self.assertEqual(inputs.snapshot_path(s, r, method),
                             inputs.OUT / 'snapshots' / s / f'rep{r}' / f'{method}.pt')

        exogenous_seeds = set()
        for r in range(10):
            seed = SEEDS[r % len(SEEDS)]
            self.assertEqual(inputs.binding(r), dict(replicate_id=r, model_seed=seed,
                                                     policy_seed=seed, workload_seed=44000 + r,
                                                     channel_seed=34000 + r))
            for phase in (phase3a, phase3b, phase3c, inputs):
                binding = phase.binding(r)
                exogenous_seeds.update((binding['workload_seed'], binding['channel_seed']))
        self.assertEqual(len(exogenous_seeds), 80)

        case = inputs.case_for('A0', 0, frames=1)
        for method, expected_learning in ((p0.C, None), (p0.ONLINE, 'onlineSD')):
            name, cfg, learning = p0.configure(case, method)
            self.assertEqual((name, cfg.channel_backend, cfg.upper_objective_mode,
                              cfg.eval_budget, learning),
                             (method, 'legacy', 'true_dpp', 16, expected_learning))

    def test_all_paired_frames_match_real_legacy_inputs_and_are_new(self):
        identities, historical_hashes = {}, set()
        for r in range(10):
            rng = np.random.Generator(np.random.PCG64(44000 + r))
            noise = np.clip(3 * rng.standard_normal((512, 3, 10)), -5, 5)
            total = (360 + noise.sum(axis=(1, 2))) * 1e6
            tape = build_exogenous_tape(phase3a._case_config(512), 512, 34000 + r)
            rates = {field: np.stack([entry[field] for entry in tape])
                     for field in CHANNELS.values()}
            cases = {}
            for s in SCENARIOS:
                with self.subTest(scenario=s, replicate=r):
                    case = cases[s] = inputs.case_for(s, r)
                    nominal = phase3a.means(s, r)
                    expected = (nominal[:, :, None] + noise) * 1e6
                    self.assertEqual((case.scenario, case.seed, case.cfg.channel_backend,
                                      case.cfg.sim_frames, case.cfg.upper_objective_mode,
                                      case.cfg.eval_budget),
                                     ('S1', SEEDS[r % len(SEEDS)], 'legacy', 512, 'true_dpp', 16))
                    self.assertIsNone(case.pass_mask)
                    self.assertFalse(case.workloads.flags.writeable)
                    self.assertEqual(len(case.legacy_tape), 512)
                    np.testing.assert_array_equal(case.workloads, expected)
                    np.testing.assert_allclose(case.workloads.sum(axis=(1, 2)), total,
                                               rtol=0, atol=1e-6)
                    for field, values in rates.items():
                        np.testing.assert_array_equal(
                            np.stack([entry[field] for entry in case.legacy_tape]), values)
                    self.assertEqual(len(case.hashes), 512)
                    for frame, digest in enumerate(case.hashes):
                        reference = hash_inputs(frame_inputs(expected[frame], tape[frame]))
                        self.assertEqual(digest, reference, (s, r, frame))
                        identity = (r, frame, tuple(nominal[frame]))
                        self.assertEqual(identities.setdefault(digest, identity), identity,
                                         (s, r, frame))

                    for phase in (phase3a, phase3b, phase3c):
                        historical = phase.case_for(s, r)
                        historical_hashes.update(historical.hashes)
                        self.assertFalse(np.array_equal(case.workloads, historical.workloads),
                                         phase.__name__)
                        if s == 'A0':
                            self.assertTrue(any(not np.array_equal(current['R_bs'], old['R_bs'])
                                                for current, old in zip(tape, historical.legacy_tape,
                                                                        strict=True)), phase.__name__)

            # A1 and A4 share the same middle load level, and B2 starts at A0's load.
            middle = (1 + r) % 3
            np.testing.assert_array_equal(cases['A1'].workloads[:, middle],
                                          cases['A4'].workloads[:, middle])
            self.assertEqual(cases['A0'].hashes[0], cases['B2'].hashes[0])
        self.assertTrue(historical_hashes.isdisjoint(identities))

    def test_prefix_preserves_physical_inputs_and_rng(self):
        s, r, frames = 'B2', 5, 20
        full = inputs.case_for(s, r)
        prefix = inputs.case_for(s, r, frames=frames)
        reference = build_exogenous_tape(prefix.cfg, frames, 34000 + r)
        self.assertEqual(prefix.cfg.sim_frames, frames)
        self.assertEqual(len(prefix.legacy_tape), frames)
        self.assertEqual(prefix.hashes, full.hashes[:frames])
        np.testing.assert_array_equal(prefix.workloads, full.workloads[:frames])
        for actual, complete, expected in zip(prefix.legacy_tape, full.legacy_tape[:frames],
                                               reference, strict=True):
            np.testing.assert_equal(actual, complete)
            np.testing.assert_equal(actual, expected)

    def test_windows_all_staggered_samples_and_exact_frames(self):
        sampled, exact = set(), set()
        for index, s in enumerate(SCENARIOS):
            self.assertEqual(inputs.windows(s), phase3c.windows(s))
            coverage = set()
            for r in range(10):
                with self.subTest(scenario=s, replicate=r):
                    frames = inputs.sample_frames(s, r)
                    expected = [8 * b + (b + 3 * r + index) % 8 for b in range(64)]
                    self.assertEqual(frames, expected)
                    self.assertEqual(frames, phase3c.sample_frames(s, r))
                    coverage.update(frames)
                    sampled.update((s, r, frame) for frame in frames)
                    block = 16 + ((7 * r + 11 * index) % 48)
                    frame = inputs.exact_frame(s, r)
                    self.assertEqual(frame, expected[block])
                    exact.add((s, r, frame))
            self.assertEqual(coverage, set(range(512)))
        self.assertEqual(len(sampled), 5120)
        self.assertEqual(len(exact), 80)

    def test_frozen_case_rejects_a_rehashed_input_edit(self):
        s, r = 'A0', 0
        case = inputs.case_for(s, r)
        frozen = m3.checksum(list(case.hashes))
        workloads = case.workloads.copy()
        workloads[0, 0, 0] += 1.
        edited = hash_inputs(frame_inputs(workloads[0], case.legacy_tape[0]))
        changed = replace(case, workloads=workloads, hashes=(edited, *case.hashes[1:]))
        with patch.object(inputs, 'case_for', return_value=changed):
            with self.assertRaisesRegex(ValueError, 'frozen case differs'):
                runner._case(inputs, s, r, inputs.binding(r), frozen)

    def test_verifier_rejects_tampered_workload_or_channels(self):
        s, r, method = 'A0', 0, C[0]
        case = inputs.case_for(s, r, frames=1)
        fields = frame_inputs(case.workloads[0], case.legacy_tape[0])
        channels = {key: value.tolist() for key, value in fields['channels'].items()}
        row = dict(scenario='S1', seed=case.seed, method=method, frame=0, load_scenario=s,
                   arm='legacy', compute_device='cpu', exogenous_hash=case.hashes[0],
                   state_hash='0' * 64, after_state_hash='1' * 64,
                   workload_bits=case.workloads[0].tolist(), channels=channels, **inputs.binding(r))
        for field in ('workload_bits', *CHANNELS):
            bad = deepcopy(row)
            bad_field = bad[field] if field == 'workload_bits' else bad['channels'][field]
            bad_field[0][0] += 1.
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'input or state chain'):
                verifier.verify([bad], case, method, None, formal=False)


class Phase3dHistoricalCheckpointsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            cls.weights = policy.weights()
            cls.heads = phase3b_train.checkpoints()

    def test_checkpoints_are_bound_to_the_expected_methods_and_seeds(self):
        self.assertEqual(set(self.weights), set(SEEDS))
        self.assertEqual(set(self.heads), set(SEEDS))
        frozen = dict(bindings=[inputs.binding(r) for r in range(10)], identity='0' * 64,
                      weights=self.weights, heads=self.heads)
        for r in range(10):
            seed = SEEDS[r % len(SEEDS)]
            for method in C + N:
                with self.subTest(replicate=r, method=method):
                    metadata = runner._metadata(frozen, ('A0', r, method))
                    self.assertEqual(metadata['weight'], self.weights[seed] if method in N else None)
                    self.assertEqual(metadata['head'], self.heads[seed] if method in HEAD else None)
        for seed in SEEDS:
            with self.subTest(seed=seed):
                head = phase3b_train.load_head(seed)
                self.assertEqual(quota_model.head_hash(head), self.heads[seed]['head_sha256'])
                self.assertEqual(self.heads[seed]['backbone_sha256_before'],
                                 self.weights[seed]['tensor_sha256'])
                self.assertFalse(head.training)
                self.assertTrue(all(not p.requires_grad and p.device.type == 'cpu'
                                    for p in head.parameters()))

    def test_initial_snapshot_rejects_other_seed_head_and_backbone(self):
        seed, other = SEEDS[:2]
        method = HEAD[0]
        weight = self.weights[seed]
        actor_sha = weight['tensor_sha256']
        head_sha = self.heads[seed]['head_sha256']
        with torch.random.fork_rng(devices=[]):
            actor = p0.bound_model(p0.M2, weight)
            wrong_actor = p0.bound_model(p0.M2, self.weights[other])
        head, wrong_head = (phase3b_train.load_head(i) for i in (seed, other))
        snapshot = dict(actor=actor.state_dict(), head=head.state_dict())
        row = dict(method=method, seed=seed, frame=0, anchor_sha256=None, quota_update=None,
                   head_before=head_sha, head_after=head_sha, quota={'head_sha256': head_sha},
                   parameter_sha256_before=actor_sha, parameter_sha256_after=actor_sha,
                   initial_parameter_sha256=actor_sha, eligible_sat_mask=[[True] * 10] * 3,
                   replay_size=1, online_update_frame=False, online_updates=0, online_updates_shared=0)
        verifier.verify_snapshots({0: snapshot}, [row], method, weight, head_sha256=head_sha)
        for role, model in (('head', wrong_head), ('actor', wrong_actor)):
            error = 'wrong head tensors' if role == 'head' else 'wrong backbone tensors'
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, error):
                verifier.verify_snapshots({0: dict(snapshot, **{role: model.state_dict()})},
                                          [row], method, weight, head_sha256=head_sha)
        forged = dict(row, initial_parameter_sha256=self.weights[other]['tensor_sha256'])
        with self.assertRaisesRegex(ValueError, 'wrong snapshot endpoints'):
            verifier.verify_snapshots({0: snapshot}, [forged], method, weight, head_sha256=head_sha)
        case = inputs.case_for('A0', 0, frames=1)
        with self.assertRaisesRegex(ValueError, 'initial checkpoint binding differs'):
            verifier.verify([forged], case, method, weight, formal=False, head_sha256=head_sha)


class Phase3dResumeTest(unittest.TestCase):
    def test_sealed_incomplete_chunk_is_rejected_by_reader_and_resume(self):
        s, r, method = job = ('A0', 0, C[0])
        key = f'{s}/{r}/{method}'
        binding = inputs.binding(r)
        case = inputs.case_for(s, r)
        digest = m3.checksum(list(case.hashes))
        metadata = dict(job=list(job), binding=binding, identity='0' * 64, weight=None, head=None)
        frozen = dict(identity=metadata['identity'], jobs=[list(job)], bindings=[binding],
                      hashes={f'{s}/{r}': digest})
        rows = [dict(scenario='S1', arm='legacy', seed=case.seed, method=method, frame=frame,
                     load_scenario=s, compute_device='cpu', exogenous_hash=frame_hash,
                     state_hash=f'{frame:064x}', after_state_hash=f'{frame + 1:064x}', **binding)
                for frame, frame_hash in enumerate(case.hashes[:-1])]

        with TemporaryDirectory() as directory, patch.object(inputs, 'OUT', Path(directory).resolve()):
            out = inputs.OUT
            gate_path = out / 'invocations' / ('a' * 32) / 'formal_gpu_gate.log'
            m3.write_atomic(out, gate_path, (
                f'Formal GPU gate: PASS - {m3.GPU_UUID} is healthy and mapped exclusively as cuda:0\n'
            ).encode())
            gate = m3.receipt(out, gate_path)
            path = inputs.chunk(*job)
            receipt = m3.seal(out, path, dict(metadata, snapshot=None, gate=gate, records=rows))
            science = dict(identity=frozen['identity'], gate=gate, chunks={key: receipt})
            m3.seal(out, out / 'science.json', science)

            with patch.multiple(runner, _protocol=DEFAULT, _progress=DEFAULT,
                                _run_job=DEFAULT) as mocks:
                mocks['_protocol'].return_value = frozen
                with self.assertRaisesRegex(ValueError, 'horizon differs'):
                    runner.load_job(job, science, snapshots=True)
                with self.assertRaisesRegex(RuntimeError, key) as rejected:
                    runner._episode((s, r), frozen)
                self.assertIsInstance(rejected.exception.__cause__, ValueError)
                self.assertIn('horizon differs', str(rejected.exception.__cause__))
                mocks['_run_job'].assert_not_called()
            self.assertEqual(m3.receipt(out, path), receipt)


if __name__ == '__main__':
    unittest.main()
