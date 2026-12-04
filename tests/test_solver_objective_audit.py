"""Regression checks for the objective audit and live trajectories."""
import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np

from analysis.run_search_ablation import (
    build_config, build_exogenous_tape, exogenous_hash, load_profile, make_env,
    replay_channel, state_summary,
)
from analysis.run_solver_objective_audit import (
    atomic_jsonl, execute_trajectory, main, reference_values, trajectory_workloads,
    write_csv,
)
from analysis.search_ablation import canonical_b, local_decisions
from analysis.solver_objective_audit import (
    audit_state, compare_scientific, rank_summary, scientific_hash,
    select_oracle, select_oracle_from_table, transition,
)
from analysis.solver_search_diagnostics import exhaustive_scores
from core.agents.baselines import HeuristicAgent, MTDAgent
from tests.test_search_ablation import config, frame
from utils.lyapunov import lyapunov_drift_from_states
from utils.objective import objective_coefficients


METHODS = ('A', 'A0', 'B', 'C', 'Oracle_G1', 'Oracle_trueDPP')


class ObjectiveAuditTests(unittest.TestCase):
    def test_cli_writes_six_paired_checkpoints_and_resumes(self):
        with tempfile.TemporaryDirectory() as output:
            command = ['--output', output, '--seed', '101', '--train-seed',
                       '7101', '--load', 'high', '--frames', '2']
            main(command)
            root = Path(output)
            rows = [json.loads(line) for line in
                    (root / 'frames.jsonl').read_text().splitlines()]
            self.assertEqual({(r['method'], r['frame']) for r in rows},
                             {(method, t) for method in METHODS for t in range(2)})
            self.assertEqual(len(rows), 12)
            for t in range(2):
                self.assertEqual(len({r['exogenous_hash'] for r in rows
                                      if r['frame'] == t}), 1)
            for row in rows:
                self.assertEqual(set(row['action']), {'l', 'b', 'f_bs', 'f_sat'})
                self.assertTrue(all(np.asarray(v).size for v in row['action'].values()))
                self.assertIn('Q_bs_bits', row['after'])
                self.assertTrue(np.isfinite(row['cost_sum_seconds']))
                self.assertAlmostEqual(row['G1_sum_residual'], 0., places=9)
                self.assertAlmostEqual(row['cost_sum_residual'], 0., places=9)
                if row['method'].startswith('Oracle'):
                    self.assertEqual(row['candidate_count'], 64)
                else:
                    self.assertIn(row['candidate_count'], range(1, 9))
            self.assertEqual(json.loads((root / 'manifest.json').read_text())['status'],
                             'complete')
            self.assertTrue((root / 'complete.json').is_file())

            paths = sorted((root / 'chunks').glob('*.json'))
            self.assertEqual(len(paths), 6)
            missing = root / 'chunks' / '101-high-A0.json'
            partial = missing.with_name(missing.name + '.tmp.interrupted')
            partial.write_bytes(missing.read_bytes()[:20])
            missing.unlink()
            intact = {path: path.read_bytes() for path in paths if path != missing}
            main(command)
            self.assertTrue(missing.is_file())
            self.assertTrue((root / 'complete.json').is_file())
            for path, payload in intact.items():
                self.assertEqual(path.read_bytes(), payload)

            # Keep the saved inputs and their hashes internally consistent.
            # A resumed chunk must still match the independent shared tape.
            corrupt = json.loads(missing.read_text())
            corrupt.pop('checksum')
            row = corrupt['records'][1]
            channels = row['channels']
            row['workload_bits'][0][0] += 17
            changed_hash = exogenous_hash(row['workload_bits'], channels['R_bs_bps'],
                                          channels['R_sat_bps'], channels['T_prop_s'])
            row['exogenous_hash'] = row['tape_hash'] = changed_hash
            corrupt['prefix']['frames'][1].update({
                key: row[key] for key in ('workload_bits', 'exogenous_hash', 'tape_hash')
            })
            corrupt['prefix']['sha256'] = scientific_hash(corrupt['prefix']['frames'])
            corrupt['checksum'] = hashlib.sha256(json.dumps(
                corrupt, sort_keys=True, allow_nan=False).encode()).hexdigest()
            missing.write_text(json.dumps(corrupt))
            with self.assertRaisesRegex(ValueError, 'exogenous'):
                main(command)
            self.assertFalse((root / 'complete.json').exists())

    def test_true_dpp_oracle_chooses_independent_minimum_from_real_transitions(self):
        cfg = config(budget=8, channel_backend='legacy')
        seed, train_seed, load = 101, 7101, 'high'
        tape = build_exogenous_tape(cfg, 1, seed)
        workloads = trajectory_workloads(cfg, 1, seed + 7777, load)
        workload = workloads[0]
        env = make_env(cfg, seed)
        rates = replay_channel(env, tape[0])
        env.prepare_frame()
        table = exhaustive_scores(cfg, env, workload, *rates,
                                  local_decisions(cfg, workload))
        self.assertEqual(len(table), 64)
        weights = objective_coefficients(cfg)
        before = env.Q_bs.copy(), env.Q_sat.copy(), env.E_BS.copy()
        expected = []
        for mask, action in table.items():
            trial = copy.deepcopy(env)
            trial.step(copy.deepcopy(action), workload)
            after = trial.Q_bs, trial.Q_sat, trial.E_BS
            drift = lyapunov_drift_from_states(
                *before, *after, queue_weight=weights['queue'],
                energy_weight=weights['energy'])
            cost_sum = float(np.sum(action['details']['paoi']))
            expected.append((drift + weights['paoi'] * cost_sum, mask))
        expected_dpp, expected_true_mask = min(expected)
        expected_g1, expected_g1_mask = min((float(row['G1']), mask)
                                            for mask, row in table.items())

        for method, score, expected_mask, expected_score in (
                ('Oracle_trueDPP', 'true_dpp', expected_true_mask, expected_dpp),
                ('Oracle_G1', 'G1', expected_g1_mask, expected_g1)):
            with self.subTest(method=method):
                [row] = execute_trajectory(cfg, seed, train_seed, load, method, 1,
                                           None, 0, workloads=workloads, tape=tape)
                self.assertEqual(row['candidate_count'], 64)
                self.assertEqual(tuple(np.asarray(row['action']['b']).ravel()), expected_mask)
                self.assertAlmostEqual(row[score], expected_score, places=12)
                for frequency in ('f_bs', 'f_sat'):
                    np.testing.assert_array_equal(row['action'][frequency],
                                                  table[expected_mask][frequency])
        self.assertEqual(env.frame_count, 0)
        for actual, original in zip((env.Q_bs, env.Q_sat, env.E_BS), before):
            np.testing.assert_array_equal(actual, original)

    def test_oracle_ties_use_mask_and_keep_strict_improvements(self):
        first, last = (0, 1), (1, 0)
        for score in ('G1', 'true_dpp'):
            with self.subTest(score=score):
                table = {last: {score: 1.0}, first: {score: 1.0}}
                self.assertEqual(select_oracle_from_table(table, score)[0], first)
                rows = [{'mask': list(mask), **values} for mask, values in table.items()]
                self.assertEqual(tuple(select_oracle(rows, score)['mask']), first)
                table[last][score] -= 1e-12
                rows = [{'mask': list(mask), **values} for mask, values in table.items()]
                self.assertEqual(select_oracle_from_table(table, score)[0], last)
                self.assertEqual(tuple(select_oracle(rows, score)['mask']), last)

    def test_all_workloads_keep_64_legal_masks_and_freeze_the_step(self):
        cfg = config()
        floor = int(np.floor(cfg.tau * cfg.f_max_UE / cfg.phi)) + 1
        changes = []
        for seed in (101, 202, 303, 404, 505):
            for load in ('default', 'high', 'step'):
                with self.subTest(seed=seed, load=load):
                    mean = np.full(64, cfg.L_mean)
                    if load == 'high':
                        mean *= 1.5
                    elif load == 'step':
                        mean[8:] *= 1.5
                    noise = np.random.RandomState(seed + 7777).normal(
                        0.0, cfg.L_std, (64, cfg.I, cfg.J))
                    frozen = np.maximum(mean[:, None, None] + noise, 0)
                    records = []
                    full = trajectory_workloads(cfg, 64, seed + 7777, load,
                                                adjustments=records)
                    short = trajectory_workloads(cfg, 16, seed + 7777, load)
                    np.testing.assert_array_equal(full[:16], frozen[:16])
                    np.testing.assert_array_equal(full[:16], short)
                    self.assertTrue(all(not local_decisions(cfg, row).any() for row in full))
                    locations = np.argwhere(frozen != full)
                    self.assertEqual(len(records), len(locations))
                    for record, (t, bs, user) in zip(records, locations):
                        self.assertEqual(load, 'default')
                        self.assertGreaterEqual(t, 16)
                        self.assertEqual((record['frame'], record['bs'], record['user']),
                                         (t, bs, user))
                        self.assertEqual(record['original_bits'], frozen[t, bs, user])
                        self.assertEqual(record['adjusted_bits'], floor)
                        self.assertEqual(full[t, bs, user], floor)
                        changes.append((seed, int(t), int(bs), int(user)))
        self.assertEqual(changes, [
            (101, 22, 1, 2), (101, 38, 0, 2), (101, 46, 0, 0),
            (202, 29, 0, 0), (303, 37, 1, 0), (303, 38, 1, 1),
            (404, 17, 1, 0), (404, 41, 1, 0), (404, 45, 1, 0),
        ])

    def test_independent_16_frame_trajectory_matches_full_prefix(self):
        cfg = config(budget=8, channel_backend='legacy')
        args = (cfg, 101, 7101, 'step', 'C')
        long = execute_trajectory(*args, 64, None, 1)
        short = execute_trajectory(*args, 16, None, 1)
        self.assertEqual(len(long), 64)
        self.assertEqual(len(short), 16)
        self.assertEqual(compare_scientific(long[:16], short), [])
        altered = copy.deepcopy(short)
        altered[15]['G1'] += 1
        self.assertTrue(compare_scientific(long[:16], altered))

    def test_static_cli_reference_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            source = Path(__file__).resolve().parents[1]
            # Static mode reads relative reference paths and hashes its source files.
            # Run it in an isolated workspace with only source links to the checkout.
            for path in ('analysis', 'config.py', 'core', 'utils'):
                (workspace / path).symlink_to(source / path)
            archive = workspace / 'results/solver_objective_diagnostics_20261202/static'
            paired = workspace / 'tmp/solver-objective-followup-20261202/host-high-paired-transitions'
            archive.mkdir(parents=True)
            paired.mkdir(parents=True)

            seed, train_seed, load, selected_frame = 101, 7101, 'high', 2
            arguments = dict(i=2, j=3, hidden_dim=16, device='cpu', frames=16,
                             rounds=3, climb_passes=4, search_seed=42)
            manifest = archive / 'manifest.json'
            manifest.write_text(json.dumps({'status': 'complete', 'loads': [load],
                                            'seed_pairs': [[seed, train_seed]],
                                            'source_arguments': arguments}))

            # Generate current-solver references, including the noninitial
            # states reached by MTD with the current KKT allocations.
            cfg = build_config(argparse.Namespace(**arguments), 8)
            cfg.channel_backend = 'legacy'
            env, policy, scorer = make_env(cfg, seed), MTDAgent(cfg), HeuristicAgent(cfg)
            tape = build_exogenous_tape(cfg, arguments['frames'], seed)
            workloads = load_profile(cfg, arguments['frames'], seed + 7777, load)
            states, endpoints = [], []
            for index, (workload, channel) in enumerate(zip(workloads, tape, strict=True)):
                rates = replay_channel(env, channel)
                env.prepare_frame()
                state_hash = state_summary(env)['hash']
                ext_hash = exogenous_hash(workload, *rates)
                local = local_decisions(cfg, workload)
                send_to_bs = np.ones_like(local)
                try_satellite = send_to_bs.copy()
                try_satellite[:, 0] = 0
                masks = [canonical_b(mask, local) for mask in (send_to_bs, try_satellite)]
                cache = {}
                scorer._evaluate_joint_candidates(env, workload, *rates, local, masks,
                                                  solution_cache=cache)
                scored = {tuple(action['b'].ravel()): action for action in cache.values()}
                for method, mask in zip(('A', 'B'), masks, strict=True):
                    bits = mask.ravel().tolist()
                    action = scored[tuple(bits)]
                    states.append(dict(budget=8, environment_seed=seed, frame=index, load=load,
                                       method=method, state_hash=state_hash, exogenous_hash=ext_hash,
                                       final_G1=float(action['G1']), metrics={'final_mask': bits}))
                    if index == selected_frame:
                        metrics = reference_values(transition(env, workload, action))
                        endpoints.append(dict(seed=seed, frame=index, method=method,
                                              mask=''.join(map(str, bits)), state_hash=state_hash,
                                              **metrics))
                env.step(policy.select_action(env, workload, *rates, t=index), workload)

            atomic_jsonl(archive / 'states.jsonl', states)
            metrics = ('g1', 'queue', 'penalty', 'energy', 'true_dpp', 'delay_s', 'backlog_mbit')
            self.assertNotEqual(endpoints[0]['mask'], endpoints[1]['mask'])
            delta = {key: endpoints[1][key] - endpoints[0][key] for key in metrics}
            write_csv(paired / 'endpoints.csv', endpoints)
            write_csv(paired / 'differences.csv', [dict(seed=seed, frame=selected_frame, **delta)])

            root = workspace / 'output'
            command = [sys.executable, '-B', '-m', 'analysis.run_solver_objective_audit',
                       '--manifest', str(manifest), '--output', str(root),
                       '--mode', 'paired', '--frame', str(selected_frame)]
            subprocess.run(command, cwd=workspace, check=True, timeout=300)
            chunk = root / '101-high-02.json'
            before = {path.name: path.read_bytes() for path in root.iterdir()}
            self.assertEqual(set(before), {'identity.json', 'complete.json', chunk.name,
                                           'endpoints.json', 'differences.json', 'summary.json'})
            actual_endpoints = json.loads(before['endpoints.json'])
            self.assertEqual(len(actual_endpoints), 2)
            for actual, expected in zip(actual_endpoints, endpoints, strict=True):
                self.assertEqual(actual['method'], expected['method'])
                self.assertEqual(''.join(map(str, actual['mask'])), expected['mask'])
                for key, value in reference_values(actual).items():
                    self.assertAlmostEqual(value, expected[key], places=9)
            [actual_delta] = json.loads(before['differences.json'])
            for key, value in delta.items():
                self.assertAlmostEqual(actual_delta[key], value, places=9)
            self.assertTrue(json.loads(before['summary.json'])['reference_verified'])

            subprocess.run(command, cwd=workspace, check=True, timeout=300)
            self.assertEqual(before, {path.name: path.read_bytes() for path in root.iterdir()})
            data = json.loads(before[chunk.name])
            data['actions'][0]['G1'] += 1
            chunk.write_text(json.dumps(data))
            result = subprocess.run(command, cwd=workspace, capture_output=True,
                                    text=True, timeout=300)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('corrupt completed chunk', result.stderr)
            self.assertFalse((root / 'complete.json').exists())

    def test_cuda_unavailable_fails_before_writing(self):
        with tempfile.TemporaryDirectory() as output:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
            result = subprocess.run([sys.executable, '-B', '-m',
                'analysis.run_solver_objective_audit', '--output', output,
                '--device', 'cuda'], env=env, capture_output=True, text=True,
                timeout=60)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('CUDA is unavailable', result.stderr)
            self.assertEqual(list(Path(output).iterdir()), [])

    def test_ties_and_undefined_rank(self):
        result = rank_summary([{'G1': 1., 'true_dpp': 2.},
                               {'G1': 1., 'true_dpp': 1.}])
        self.assertIsNone(result['spearman'])
        self.assertIsNone(result['kendall_tau_b'])
        self.assertEqual(result['g1_best_indices'], [0, 1])
        self.assertTrue(result['top1_flip'])
        self.assertEqual(result['true_loss'], 1.)

    def test_real_64_actions_execute_on_copies_and_sum_cost(self):
        cfg, env, workload, bs, sat, prop = frame(
            workload=np.full((2, 3), 12e6))
        before = copy.deepcopy(env)
        result = audit_state(cfg, env, workload, bs, sat, prop)
        self.assertEqual(len(result['actions']), 64)
        self.assertEqual(env.frame_count, before.frame_count)
        np.testing.assert_array_equal(env.Q_bs, before.Q_bs)
        for row in result['actions']:
            self.assertAlmostEqual(row['G1_sum_residual'], 0., places=10)
            self.assertAlmostEqual(row['cost_sum_residual'], 0., places=10)
            self.assertAlmostEqual(row['cost_sum_seconds'],
                                   row['cost_mean_seconds'] * 6)
            self.assertAlmostEqual(row['true_dpp'], row['normalized_drift'] +
                                   row['weighted_task_cost'])
            b, a = row['before'], row['after']
            weights = row['weights']
            drift = lyapunov_drift_from_states(
                b['Q_bs_bits'], b['Q_sat_bits'], b['E_BS_j'],
                a['Q_bs_bits'], a['Q_sat_bits'], a['E_BS_j'],
                queue_weight=weights['queue'], energy_weight=weights['energy'])
            self.assertAlmostEqual(drift, row['normalized_drift'])


if __name__ == '__main__':
    unittest.main()
