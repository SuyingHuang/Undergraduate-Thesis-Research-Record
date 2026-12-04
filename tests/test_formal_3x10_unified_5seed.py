"""Guard the integrity checks used by the unified formal driver."""
from copy import deepcopy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analysis.run_formal_3x10_unified_5seed import (
    PROFILE_FRAMES, SCHEMA, hash_inputs, jobs, load_chunk, path_for,
    validate_prefix, validate_rows, write_sealed,
)


def example_rows(method='COB', count=2):
    rows = []
    for frame in range(count):
        row = {
            'arm': 'legacy', 'seed': 42, 'method': method, 'frame': frame,
            'workload_bits': [[12e6 + frame]], 'channels': {
                'R_bs_bps': [[1e8]], 'R_sat_bps': [[1e8]], 'T_prop_s': [[0.01]]},
            'state_hash': f'state-{frame}', 'after_state_hash': f'state-{frame + 1}',
            'action': {'b': [[1]], 'l': [[0]], 'f_bs': [[4e9]], 'f_sat': [[0.0]]},
            'after': {'Q_bs_bits': [[0.0]], 'Q_sat_bits': [[0.0]], 'E_BS_j': [0.0]},
            'compute_device': 'cpu', 'sat_node_energy_j': [0.0],
            'sat_node_frequency_hz': [0.0], 'bs_node_frequency_hz': [4e9],
            'bs_old_node_frequency_hz': [0.0],
            'physical_raw_excess': {'bs_frequency': 0.0, 'sat_energy': 0.0, 'sat_frequency': 0.0},
            'physical_violations': {'bs_frequency': 0, 'sat_energy': 0, 'sat_frequency': 0},
            'candidate_count': 1, 'online_updates': 0, 'online_update_frame': False,
            'decision_ms': 10.0, 'cost_mean_seconds': 2.5, 'backlog_total_mbit': 0.0,
            'frame_elapsed_ms': 12.0, 'dnn_forward_ms': 0.0, 'bs_opt_ms': 5.0,
            'leo_opt_ms': 3.0, 'other_ms': 2.0,
        }
        row['exogenous_hash'] = hash_inputs(row)
        rows.append(row)
    return rows, [row['exogenous_hash'] for row in rows]


class UnifiedFormalIntegrityTests(unittest.TestCase):
    def test_schedule_is_the_complete_two_arm_nine_method_five_seed_product(self):
        matrix = jobs()
        self.assertEqual(len(set(matrix)), 90)
        self.assertEqual(len(matrix), 90)
        self.assertEqual({row[1] for row in matrix}, {42, 123, 456, 789, 1000})
        self.assertEqual({sum(row[0] == arm and row[1] == seed for row in matrix)
                          for arm, seed, _ in matrix}, {9})

    def test_chunk_resume_checks_content_identity_and_exogenous_reference(self):
        job = ('legacy', 42, 'COB')
        rows, hashes = example_rows()
        with TemporaryDirectory() as output:
            output = Path(output)
            path = path_for(output, job)
            path.parent.mkdir(parents=True)
            chunk = {'schema': SCHEMA, 'key': list(job), 'identity_sha256': 'fixture',
                     'elapsed_seconds': 0.12, 'records': rows}
            write_sealed(path, chunk)
            self.assertEqual(load_chunk(output, 'fixture', job, hashes, None), (chunk, 0.0))
            with self.assertRaisesRegex(ValueError, 'chunk identity'):
                load_chunk(output, 'wrong', job, hashes, None)
            with self.assertRaisesRegex(ValueError, 'exogenous mismatch'):
                load_chunk(output, 'fixture', job, hashes[::-1], None)
            path.write_text(path.read_text().replace('12000000.0', '12000001.0'))
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                load_chunk(output, 'fixture', job, hashes, None)

    def test_strict_single_ulp_overage_and_correction_are_both_rejected(self):
        job = ('legacy', 42, 'COB')
        rows, hashes = example_rows()
        rows[0]['bs_node_frequency_hz'][0] = math.nextafter(4e9, math.inf)
        with self.assertRaisesRegex(ValueError, 'without tolerance'):
            validate_rows(job, rows, hashes, None)
        rows[0]['bs_node_frequency_hz'][0] = 4e9
        rows[0]['solver_rounding_corrections'] = {'bs_frequency': 1}
        with self.assertRaisesRegex(ValueError, 'rounding correction used'):
            validate_rows(job, rows, hashes, None)

    def test_profile_requires_frequencies_after_state_and_additive_components(self):
        rows, _ = example_rows(count=PROFILE_FRAMES)
        reference = deepcopy(rows)
        validate_prefix(rows, reference)
        rows[0]['action']['f_bs'][0][0] -= 1
        with self.assertRaisesRegex(ValueError, 'prefix mismatch.*action'):
            validate_prefix(rows, reference)
        rows = deepcopy(reference)
        rows[2]['after']['E_BS_j'][0] = 1.0
        with self.assertRaisesRegex(ValueError, 'prefix mismatch.*after'):
            validate_prefix(rows, reference)
        rows = deepcopy(reference)
        rows[7]['other_ms'] = 0.0
        with self.assertRaisesRegex(ValueError, 'components are invalid'):
            validate_prefix(rows, reference)


if __name__ == '__main__':
    unittest.main()
