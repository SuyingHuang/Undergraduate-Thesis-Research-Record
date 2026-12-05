"""Verify the Exp4 archive contracts, comparison gates and report shapes."""
import csv
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from analysis import run_exp4_kp_pareto_ablation as exp4


def reproduction_fixture():
    metrics = {key: float(value) for key, value in exp4.REPRO_ROUNDED.items()}
    match = {'status': 'exact', 'frames_compared': 512, 'discrepancies': 0,
             'candidate_metrics': metrics, 'archive_metrics': metrics}
    return {str(seed): deepcopy(match) for seed in exp4.SEEDS}


def reference_receipt_fixture():
    def receipts(jobs):
        return {exp4.sweep.job_id(job): {'exogenous_reference_sha256': exp4.sweep.checksum(job[:-1])}
                for job in jobs}

    archive_jobs = (('Exp4_K', value, seed, method) for value in exp4.POINTS
                    for seed in exp4.SEEDS for method in exp4.REFERENCES)
    return receipts(exp4.candidate_jobs(False)), receipts(archive_jobs)


class Exp4Tests(unittest.TestCase):
    def test_matrix_identities_and_topk_mode(self):
        jobs = exp4.candidate_jobs(False)
        self.assertEqual(len(jobs), 60)
        self.assertEqual(len(set(jobs)), 60)
        self.assertEqual(jobs[:5], tuple(('Exp4_K', 0.1, seed, 'LDA_trueDPP') for seed in exp4.SEEDS))
        self.assertEqual({job for job in jobs if job[-1] == 'A_equiv_pooled_topk_b16_G1'}, {
            ('Exp4_K', value, seed, 'A_equiv_pooled_topk_b16_G1')
            for value in exp4.POINTS for seed in exp4.SEEDS
        })
        linear_job = next(job for job in jobs if job[-1] == 'A_equiv_pooled_topk_b16_G1')
        expected_key = 'Exp4_K/K_p=0.001/seed42/A_equiv_pooled_topk_b16_G1'
        self.assertEqual(exp4.sweep.job_id(linear_job), expected_key)
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            self.assertEqual(exp4.path_for(root, linear_job), root / 'chunks' / f'{expected_key}.json')
        self.assertNotIn('LDA_trueDPP', exp4.REFERENCES)
        self.assertEqual(exp4.unified.TOPK[exp4.FROZEN], 'A_equiv_topk_b16')
        self.assertEqual(exp4.unified.TOPK[exp4.FROZEN], exp4.topk.TOPK_B16)
        self.assertEqual(exp4.archive_identity(0.1), (
            'c11641ac49ee9a084853ee844a8fc2e2c4510582d92b2d433074e9a8886ebea7', 'legacy'))
        self.assertEqual(exp4.archive_identity(100), (
            'b2165117b76605aa27ec5b7917cb6950e36d6bf47d272d8191061bf838336fb7', 'mixed'))
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'checkpoint.pt'
            checkpoint.touch()
            cfg = exp4.sweep.point_config('Exp4_K', 0.1)
            args = (cfg, exp4.topk.TOPK_B16, 3, checkpoint, False)
            default = exp4.topk._configured(*args)
            linear = exp4.topk._configured(*args, upper_objective_mode='linear')
            self.assertEqual(default.upper_objective_mode, 'true_dpp')
            self.assertEqual(vars(linear), {**vars(default), 'upper_objective_mode': 'linear'})

    def test_input_seal_and_path_checks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'input.json'
            exp4.unified.write_sealed(path, {'records': [1]})
            receipt = exp4.get_receipt(root, path)
            self.assertEqual(exp4.unified.read_sealed(path), {'records': [1]})
            path.write_text(path.read_text().replace('[1]', '[2]'))
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                exp4.unified.read_sealed(path)
            with self.assertRaisesRegex(ValueError, 'file changed'):
                exp4.check_receipt(root, receipt)
            link = root / 'link.json'
            link.symlink_to(path)
            with self.assertRaisesRegex(ValueError, 'symlink'):
                exp4.get_receipt(root, link)

    def test_first_reproduction_difference_and_rounded_means(self):
        row = dict.fromkeys(exp4.REPRO_FIELDS, 0)
        row.update(initial_parameter_sha256='fixture', action={'b': [[0]]}, decision_ms=1.0)
        archive = [row] * 512
        rows = [dict(row, decision_ms=99.0) for _ in range(3)]
        self.assertEqual(exp4.compare_reproduction(rows, archive, 3)['status'], 'exact')
        rows[1]['action'] = {'b': [[1]]}
        rows[2]['candidate_count'] = 8
        mismatch = exp4.compare_reproduction(rows, archive, 3)
        self.assertEqual((mismatch['status'], mismatch['frame'], mismatch['field']),
                         ('mismatch', 1, 'action'))
        self.assertEqual(mismatch['archive'], {'b': [[0]]})
        with self.assertRaisesRegex(ValueError, 'five exact'):
            exp4.reproduction_means({'42': mismatch})

        all_matches = reproduction_fixture()
        result = exp4.reproduction_means(all_matches)
        self.assertEqual(result['rounded'], exp4.REPRO_ROUNDED)
        self.assertEqual((result['seeds_compared'], result['frames_per_seed'], result['frames_compared']),
                         (5, 512, 2560))
        all_matches['42']['candidate_metrics']['delay_penalty_s'] = 3.0
        with self.assertRaisesRegex(ValueError, 'rounded five-seed'):
            exp4.reproduction_means(all_matches)

    def test_external_reference_counts_require_validated_matches(self):
        chunks, archive = reference_receipt_fixture()
        incomplete = dict(archive)
        incomplete.pop(next(iter(incomplete)))
        with self.assertRaisesRegex(ValueError, 'all 180 read-only'):
            exp4.reference_checks(chunks, incomplete)
        unmatched = dict(chunks)
        unmatched[next(iter(unmatched))] = {'exogenous_reference_sha256': '0' * 64}
        with self.assertRaisesRegex(ValueError, 'external reference SHA-256 mismatch'):
            exp4.reference_checks(unmatched, archive)
        self.assertEqual(exp4.reference_checks(chunks, archive), {
            'external_reference_sha256': {'compared': 60, 'matches': 60, 'mismatches': 0},
            'read_only_sweep_chunks_verified': 180,
        })

    def test_selected_archives_and_flat_ledger_gates(self):
        cfg = exp4.sweep.point_config('Exp4_K', 0.1)
        with self.assertRaisesRegex(ValueError, 'raw Top-k'), exp4.sweep.strict_topk():
            exp4.sweep.equivariant._nominal_cap_scale(
                np.array([np.nextafter(cfg.f_max_BS, np.inf)]), cfg.f_max_BS, 'bs_frequency', {}, {})
        job = ('Exp4_K', 0.1, 42, exp4.FROZEN)
        path = exp4.sweep.path_for(exp4.PROJECT / exp4.SWEEP_ARCHIVE, job)
        if not path.is_file():
            self.skipTest('approved archive sample absent')
        bindings, references, _, repro = exp4.prepare_archives(exp4.PROJECT, smoke=True)
        receipt = bindings['sweep_chunks'][exp4.sweep.job_id(job)]
        self.assertEqual(receipt['sha256'], exp4.digest(path))
        self.assertEqual(receipt['identity_sha256'], exp4.sweep.AUTHORIZED_PRIOR_IDENTITY_SHA256)
        rows = exp4.unified.read_sealed(path)['records']
        self.assertEqual(len(rows), 512)
        self.assertEqual(exp4.base.hash_inputs(rows[0]), references[0.1, 42][0])
        self.assertEqual(exp4.base.hash_inputs(repro[42][0]), references[0.1, 42][0])

        # Reuse a real flat routing ledger to test the linear validation gates.
        row = dict(rows[0], method=exp4.FROZEN_LINEAR, upper_objective_mode='linear',
                   active_score=rows[0]['G1'], final_parameter_sha256=rows[-1]['final_parameter_sha256'])
        workload = np.asarray(row['workload_bits'])
        local = np.asarray(row['action']['l'])
        leo = (local == 0) & (np.asarray(row['action']['b']) == 0)
        linear_job = (*job[:-1], exp4.FROZEN_LINEAR)
        hashes = references[0.1, 42][:1]
        parameter_sha = bindings['parameter_sha256_by_seed']['42']
        exp4.validate_candidate(linear_job, [row], hashes, parameter_sha)
        changed = deepcopy(row)
        changed['workload_bits'][0][0] += 1.0
        with self.assertRaisesRegex(ValueError, 'exogenous mismatch'):
            exp4.validate_candidate(linear_job, [changed], hashes, parameter_sha)
        with self.assertRaisesRegex(ValueError, 'fallback'):
            exp4.validate_linear_topk(dict(row, fallback_selected=True), workload, local, leo, job)
        invalid = dict(row, solver_rounding_max_raw_excess={
            **row['solver_rounding_max_raw_excess'], 'bs_frequency': 1e-10})
        with self.assertRaisesRegex(ValueError, 'raw Top-k'):
            exp4.validate_linear_topk(invalid, workload, local, leo, job)

    def test_sampled_frontier_minimizes_both_metrics_in_energy_order(self):
        self.assertEqual(exp4.pareto_frontier([4, 1, 3, 2, 2, 3], [1, 4, 3, 2, 2, 2]),
                         [(1, 4), (2, 2), (2, 2), (4, 1)])

    def test_statistics_publication_and_undefined_jain(self):
        observations = {}
        for value in exp4.POINTS:
            for i, seed in enumerate(exp4.SEEDS):
                for method in (*exp4.REFERENCES, *exp4.TREATMENTS):
                    metrics = {key: float(i + value) for key in exp4.METRICS}
                    metrics.update(workers_configured=12, leo_jain=None if method == 'COB' else 0.8)
                    if method == exp4.NATIVE:
                        metrics['delay_penalty_s'] -= 0.5
                        if i == 0:
                            metrics['leo_jain'] = None
                    observations['Exp4_K', value, seed, method] = dict.fromkeys(exp4.WINDOWS, metrics)
        summary, pairs = exp4.statistics(observations)
        self.assertEqual((len(summary), len(pairs)), (480, 120))
        native = {row['metric']: row for row in pairs if row['method_a'] == exp4.NATIVE
                  and row['param_val'] == 0.1 and row['window'] == 'full512'}
        self.assertAlmostEqual(native['delay_penalty_s']['mean'], -0.5)
        self.assertEqual(native['delay_penalty_s']['wins'], 5)
        self.assertEqual(native['leo_jain']['undefined_pairs'], 1)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            checks = exp4.reference_checks(*reference_receipt_fixture())
            repro = exp4.reproduction_means(reproduction_fixture())
            receipt = exp4.publish(output, observations, repro, checks)
            self.assertEqual(set(receipt['artifacts_sha256']), {path.name for path in output.iterdir()})
            self.assertEqual(set(receipt['artifacts_sha256']), set(exp4.ARTIFACTS))
            for filename, count, column in (('summary.csv', 480, 'method'),
                                            ('pair_differences.csv', 120, 'method_b')):
                with (output / filename).open(encoding='utf-8', newline='') as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), count)
                self.assertEqual(sum(row[column] == 'A_equiv_pooled_topk_b16_G1' for row in rows), 60)
            report = (output / 'report.md').read_text(encoding='utf-8')
            self.assertIn('`A_equiv_pooled_topk_b16_G1`', report)
            self.assertIn('60/60 external reference SHA-256 matches and 0 mismatches', report)
            self.assertIn('180 read-only sweep chunks', report)
            self.assertIn('512 frames per seed (2,560 total), with 0 discrepancies', report)
            self.assertIn('| Mean real delay penalty (s/task) | 6 | 0 | 0 | 0 |', report)
            self.assertIn('| Mean BS virtual energy queue (J) | 0 | 0 | 6 | 0 |', report)
            for name in exp4.FIGURES:
                self.assertTrue((output / f'{name}_full512.pdf').read_bytes().startswith(b'%PDF-'))
                self.assertTrue((output / f'{name}_full512.png').read_bytes().startswith(b'\x89PNG'))


if __name__ == '__main__':
    unittest.main()
