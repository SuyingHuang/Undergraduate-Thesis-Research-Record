"""Paired diagnostic of budgeted old-BS service on energy-debt trajectories.

The scientific code is imported from the completed task-relevance snapshot.
Only the existing old-BS policy and its 75% energy fraction are changed.
This is a mechanism pilot, not a continuation of the original experiment.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import sys
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'results/task_relevance/controlled_long_cuda_seedfix_driftfix_20260927'
SOURCE = PARENT / 'source_tree'
OUTPUT = ROOT / 'results/energy_debt/budgeted75_task_relevance_pilot_20260927'
CASES = (
    (30007, 42, 'full_with_mask'),
    (30007, 42, 'gated_with_mask'),
    (30012, 42, 'full_with_mask'),
    (30012, 42, 'gated_with_mask'),
)
FRAMES = 2048
DEVICE = 'cuda:0'
FRACTION = 0.75
# The main trace is written by the frozen study's online_worker.
TRACE_FIELDS = (
    'Cost', 'Q_total', 'Q_bs', 'Q_sat', 'energy_actual_by_bs', 'energy_queue_by_bs',
    'decision_counts_by_bs', 'delta_t', 'Loss', 'candidate_baseline_selected',
    'bs_residual_by_bs',
)
MECHANISM_FIELDS = (
    'energy_old_bs_by_bs', 'energy_new_bs_by_bs', 'old_bs_occupied_by_bs',
    'service_old_bs_by_bs', 'service_new_bs_by_bs',
)
REPORT_FIELDS = (
    'cost', 'queue_mbit', 'energy_j', 'queue_slope_mbit', 'max_energy_queue_slope',
    'max_bs_energy_j', 'terminal_queue_mbit', 'terminal_max_energy_queue_j',
)
SCIENTIFIC_FIELDS = (
    'parent_manifest_sha256', 'source_hashes', 'cases', 'frames', 'device',
    'old_bs_policy', 'old_bs_energy_budget_fraction',
)
# created_at, pilot_script_sha256, execution_workers and purpose document the
# run but do not define the scientific identity compared on resume.


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stem(case):
    environment, policy, arm = case
    return f'online_env{environment}_policy{policy}_{arm}'


def load_cached_case(case, frames, directory):
    """Return the completed case row, or None if the case needs to be rebuilt."""
    directory = Path(directory)
    name = stem(case)
    try:
        row = json.loads((directory / f'{name}.json').read_text())
        expected = {'frames': frames, 'environment_seed': case[0],
                    'policy_seed': case[1], 'arm': case[2], 'device': DEVICE}
        if not isinstance(row, dict) or any(row.get(key) != value
                                           for key, value in expected.items()):
            return None
        if not all(key in row for key in (*REPORT_FIELDS, 'workload_hash', 'channel_hash')):
            return None
        for key in REPORT_FIELDS:
            value = row[key]
            if type(value) not in (int, float) or not math.isfinite(value):
                return None
        updates = row.get('online_update_count')
        if type(updates) is not int or updates < 0:
            return None
        for suffix, fields in (('.npz', TRACE_FIELDS), ('.mechanism.npz', MECHANISM_FIELDS)):
            with np.load(directory / f'{name}{suffix}', allow_pickle=False) as data:
                if not set(fields).issubset(data.files):
                    return None
                for key in data.files:
                    length = updates if suffix == '.npz' and key == 'Loss' else frames
                    array = data[key]
                    shape = array.shape
                    if key in ('energy_actual_by_bs', 'energy_queue_by_bs',
                               'energy_old_bs_by_bs', 'energy_new_bs_by_bs'):
                        if array.dtype.kind not in 'iuf' or not np.isfinite(array).all():
                            return None
                    if shape[:1] != (length,):
                        return None
                    if key == 'Q_bs' and shape != (frames,):
                        return None
                    if key in (*MECHANISM_FIELDS, 'energy_actual_by_bs',
                               'energy_queue_by_bs', 'bs_residual_by_bs'):
                        if shape != (frames, 3):
                            return None
                    if key == 'decision_counts_by_bs' and shape != (frames, 3, 3):
                        return None
    except (OSError, ValueError, TypeError, AttributeError, OverflowError, EOFError,
            BadZipFile, ZlibError):
        return None
    return row


def run_case(case, frames, policy, directory):
    directory = Path(directory)
    cached = load_cached_case(case, frames, directory)
    if cached is not None:
        return cached

    sys.path.insert(0, str(SOURCE))
    from analysis import run_task_relevance as study

    directory.mkdir(parents=True, exist_ok=True)
    name = stem(case)
    mechanism = directory / f'{name}.mechanism.npz'
    # The frozen worker publishes the JSON after both traces have been written.
    (directory / f'{name}.json').unlink(missing_ok=True)

    original_config = study.config_for
    original_simulation = study.run_simulation

    def configured(load, bs_count, count, hidden_dim=640, device='cpu'):
        cfg = original_config(load, bs_count, count, hidden_dim, device)
        cfg.old_bs_policy = policy
        cfg.old_bs_energy_budget_fraction = FRACTION
        return cfg

    def captured(cfg, agent_type, algorithm_name, **kwargs):
        env, agent = original_simulation(cfg, agent_type, algorithm_name, **kwargs)
        np.savez_compressed(mechanism, **{
            key: np.asarray(env.history[key]) for key in MECHANISM_FIELDS})
        return env, agent

    study.config_for = configured
    study.run_simulation = captured
    environment, policy_seed, arm = case
    try:
        return study.online_worker((12.0, environment, policy_seed, arm, frames,
                                    str(directory), 640, DEVICE))
    finally:
        study.config_for = original_config
        study.run_simulation = original_simulation


def build_specification(manifest):
    return {
        'created_at': datetime.now().astimezone().isoformat(),
        'parent_manifest_sha256': digest(PARENT / 'manifest.json'),
        'source_hashes': manifest['source_hashes'],
        'pilot_script_sha256': digest(Path(__file__)),
        'cases': [list(case) for case in CASES],
        'frames': FRAMES, 'device': DEVICE,
        'old_bs_policy': 'budgeted', 'old_bs_energy_budget_fraction': FRACTION,
        'execution_workers': len(CASES),
        'purpose': ('diagnose energy-debt mechanism; exploratory known cases'
                    if FRAMES == 2048 else
                    'check full-horizon persistence; exploratory known cases'),
    }


def specification_identity(specification):
    missing = [key for key in SCIENTIFIC_FIELDS if key not in specification]
    if missing:
        raise ValueError(
            'specification missing scientific fields: ' + ', '.join(missing))
    return {key: specification[key] for key in SCIENTIFIC_FIELDS}


def validate_specification(existing, requested):
    actual = specification_identity(existing)
    expected = specification_identity(requested)
    differences = [key for key in SCIENTIFIC_FIELDS if actual[key] != expected[key]]
    if differences:
        raise ValueError('existing specification does not match requested '
                         'experiment: ' + ', '.join(differences))


def ensure_specification(path, requested):
    """Keep an identical specification byte-for-byte; reject a mismatch."""
    path = Path(path)
    if not path.exists():
        if path.parent.exists() and any(path.parent.iterdir()):
            raise ValueError(f'output directory {path.parent} contains files but has no '
                             'specification; use a new directory')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(requested, indent=2))
        return requested
    try:
        existing = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(
            f'existing specification {path} is unreadable: {error}') from error
    validate_specification(existing, requested)
    return existing


def preflight():
    case = CASES[0]
    run_case(case, 8, 'legacy', OUTPUT / 'preflight')
    name = stem(case)
    with np.load(OUTPUT / 'preflight' / f'{name}.npz') as replay, \
            np.load(PARENT / 'load12' / f'{name}.npz') as original:
        checks = {}
        for key in ('Cost', 'Q_total', 'energy_actual_by_bs',
                    'decision_counts_by_bs', 'bs_residual_by_bs'):
            current = replay[key]
            prior = original[key][:8]
            equal = (np.array_equal(current, prior) if current.dtype.kind in 'biu'
                     else np.allclose(current, prior, rtol=0, atol=1e-7))
            checks[key] = bool(equal)
        if not all(checks.values()):
            raise RuntimeError(f'legacy-prefix preflight mismatch: {checks}')
    return checks


def legacy_prefix(case):
    sys.path.insert(0, str(SOURCE))
    from analysis.run_task_input_closed_loop import summarize
    name = stem(case)
    with np.load(PARENT / 'load12' / f'{name}.npz') as data:
        history = {key: data[key][:FRAMES] for key in data.files
                   if key != 'Loss'}
    return summarize(history, FRAMES)


def audit_exogenous_inputs():
    """Prove the short pilot shares the original long run's input prefix."""
    sys.path.insert(0, str(SOURCE))
    from analysis.run_task_relevance import config_for
    from analysis.run_task_input_oracle import make_workloads
    from core.env import SAGINEnvironment

    result = {}
    for environment in sorted({case[0] for case in CASES}):
        cfg = config_for(12.0, 3, 8192, 640, DEVICE)
        workloads = make_workloads(cfg, 8192, environment)
        full_workload = hashlib.sha256(
            np.ascontiguousarray(workloads).view(np.uint8)).hexdigest()
        prefix_workload = hashlib.sha256(
            np.ascontiguousarray(workloads[:FRAMES]).view(np.uint8)).hexdigest()

        np.random.seed(environment)
        env = SAGINEnvironment(cfg)
        np.random.seed(environment)
        full_channel = hashlib.sha256()
        prefix_channel = hashlib.sha256()
        for frame in range(8192):
            for values in env.generate_channel_states():
                data = np.ascontiguousarray(values).view(np.uint8)
                full_channel.update(data)
                if frame < FRAMES:
                    prefix_channel.update(data)

        for case in CASES:
            if case[0] != environment:
                continue
            name = stem(case)
            original = json.loads((PARENT / 'load12' / f'{name}.json').read_text())
            pilot = json.loads((OUTPUT / 'budgeted' / f'{name}.json').read_text())
            if (original['workload_hash'] != full_workload or
                    pilot['workload_hash'] != prefix_workload or
                    original['channel_hash'] != full_channel.hexdigest() or
                    pilot['channel_hash'] != prefix_channel.hexdigest()):
                raise RuntimeError(f'exogenous input prefix mismatch: {name}')
            result[name] = {
                'full_workload_matches_original': True,
                'prefix_workload_matches_pilot': True,
                'full_channel_matches_original': True,
                'prefix_channel_matches_pilot': True,
            }
    return result


def energy_diagnostics(old, new, total, queue, name):
    with np.errstate(over='ignore', invalid='ignore'):
        discrepancy = float(np.max(np.abs(old + new - total)))
        max_old = float(np.max(old))
        if (not math.isfinite(discrepancy) or not math.isfinite(max_old) or
                discrepancy > 1e-7 or max_old > FRACTION * 180 * (1 + 1e-9)):
            raise RuntimeError(f'energy accounting/budget failed for {name}')
        prior = np.vstack((np.zeros((1, queue.shape[1])), queue[:-1]))
        recurrence = float(np.max(np.abs(
            queue - np.maximum(0, prior + total - 180))))
        if not math.isfinite(recurrence) or recurrence > 1e-7:
            raise RuntimeError(f'virtual energy queue recurrence failed for {name}')
    return discrepancy, max_old, recurrence


def main():
    manifest = json.loads((PARENT / 'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise RuntimeError('parent experiment is incomplete')
    for name, expected in manifest['source_hashes'].items():
        if digest(SOURCE / name) != expected:
            raise RuntimeError(f'parent frozen source changed: {name}')
    ensure_specification(OUTPUT / 'specification.json',
                         build_specification(manifest))
    checks = preflight()
    (OUTPUT / 'preflight.json').write_text(json.dumps(checks, indent=2))
    print(f'legacy prefix preflight passed: {checks}', flush=True)

    with ProcessPoolExecutor(max_workers=len(CASES),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {pool.submit(run_case, case, FRAMES, 'budgeted',
                               str(OUTPUT / 'budgeted')): case for case in CASES}
        for future in as_completed(futures):
            row = future.result()
            print('budgeted case complete', row['environment_seed'],
                  row['policy_seed'], row['arm'], flush=True)

    exogenous_audit = audit_exogenous_inputs()
    (OUTPUT / 'exogenous_audit.json').write_text(
        json.dumps(exogenous_audit, indent=2))
    print('exogenous input prefix audit passed', flush=True)

    report = []
    for case in CASES:
        name = stem(case)
        legacy = legacy_prefix(case)
        budgeted = json.loads((OUTPUT / 'budgeted' / f'{name}.json').read_text())
        with np.load(OUTPUT / 'budgeted' / f'{name}.npz') as trace, \
                np.load(OUTPUT / 'budgeted' / f'{name}.mechanism.npz') as extra:
            old = extra['energy_old_bs_by_bs']
            new = extra['energy_new_bs_by_bs']
            total = trace['energy_actual_by_bs']
            queue = trace['energy_queue_by_bs']
            discrepancy, max_old, recurrence = energy_diagnostics(
                old, new, total, queue, name)
        report.append({
            'case': name,
            'legacy': {key: legacy[key] for key in REPORT_FIELDS},
            'budgeted': {key: budgeted[key] for key in REPORT_FIELDS},
            'max_old_bs_energy_j': max_old,
            'max_energy_ledger_discrepancy_j': discrepancy,
            'max_energy_queue_recurrence_discrepancy_j': recurrence,
            'workload_hash': budgeted['workload_hash'],
            'channel_hash': budgeted['channel_hash'],
        })
    (OUTPUT / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, choices=(2048, 8192),
                        default=FRAMES)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    FRAMES = args.frames
    OUTPUT = args.output.resolve()
    main()
