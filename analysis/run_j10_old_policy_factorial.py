"""Run the preregistered J=10 algorithm-by-old-work-policy experiment."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import SystemConfig
from core.agents.baselines import COBAgent, MTDAgent
from core.agents.lda_agent import LDAAgent
from run_sweeps import run_experiment_sweep


RESULT_ROOT = ROOT / 'results' / 'j10_old_policy_factorial'
SWEEP_ROOT = ROOT / 'results' / 'sweep'
ALGORITHMS = [('LDA', LDAAgent), ('COB', COBAgent), ('MTD', MTDAgent)]
POLICIES = {
    'legacy': ('legacy', None),
    'budgeted_0p75': ('budgeted', 0.75),
}
SOURCES = [
    ROOT / 'config.py',
    ROOT / 'main.py',
    ROOT / 'run_sweeps.py',
    ROOT / 'analysis' / 'sweep_statistics.py',
    ROOT / 'analysis' / 'run_j10_old_policy_factorial.py',
]
SOURCES += sorted((ROOT / 'core').rglob('*.py'))
SOURCES += sorted((ROOT / 'utils').rglob('*.py'))


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit():
    return subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def _new_sweep_directory(before, sweep_name):
    after = set(SWEEP_ROOT.glob(f'*_{sweep_name}'))
    created = sorted(after - before)
    if len(created) != 1:
        raise RuntimeError(
            f'expected one result directory for {sweep_name}, found {created}')
    return created[0].resolve()


def _arm_complete(directory, expected_runs):
    path = directory / 'per_seed_metrics.csv'
    if not path.exists():
        return False, 'per_seed_metrics.csv is missing'
    with path.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    failures = [row for row in rows if row['failed'].lower() == 'true']
    if len(rows) != expected_runs:
        return False, f'expected {expected_runs} rows, found {len(rows)}'
    if failures:
        return False, f'{len(failures)} runs failed'
    return True, None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=4096)
    parser.add_argument('--seeds', nargs='+', type=int,
                        default=[42, 123, 456, 789, 1000, 2003, 3141, 6283])
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--task-retries', type=int, default=1)
    parser.add_argument('--label', default='formal')
    args = parser.parse_args(argv)
    if args.frames < 4 or args.workers < 1:
        parser.error('frames must be >= 4 and workers must be positive')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('seeds must be unique')
    if args.device != 'cpu':
        parser.error('this preregistered experiment is frozen to CPU')

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run_id = f'{timestamp}_{args.label}'
    control_dir = RESULT_ROOT / run_id
    control_dir.mkdir(parents=True, exist_ok=False)
    source_hashes = {
        str(path.relative_to(ROOT)): _sha256(path)
        for path in sorted(set(SOURCES))
    }
    manifest = {
        'run_id': run_id,
        'status': 'running',
        'preregistration': str(
            (ROOT / 'analysis' /
             'j10_old_policy_factorial_preregistration.md').resolve()),
        'arguments': vars(args),
        'algorithms': [name for name, _ in ALGORITHMS],
        'policies': POLICIES,
        'git_commit': _git_commit(),
        'source_hashes': source_hashes,
        'arms': {},
    }
    _write_json(control_dir / 'manifest.json', manifest)
    print(f'CONTROL_DIR={control_dir}', flush=True)

    expected_runs = len(ALGORITHMS) * len(args.seeds)
    errors = []
    for arm_name, (policy, fraction) in POLICIES.items():
        cfg = SystemConfig()
        cfg.I = 3
        cfg.J = 10
        cfg.L_mean = 12e6
        cfg.L_std = 3e6
        cfg.sim_frames = args.frames
        cfg.dnn_device = args.device
        cfg.old_bs_policy = policy
        if fraction is not None:
            cfg.old_bs_energy_budget_fraction = fraction
        cfg._update_bandwidth_params()

        sweep_name = f'J10OldPolicy_{run_id}_{arm_name}'
        before = set(SWEEP_ROOT.glob(f'*_{sweep_name}'))
        print(f'ARM_START={arm_name}', flush=True)
        run_experiment_sweep(
            sweep_name,
            'J',
            [10],
            ALGORITHMS,
            cfg,
            n_workers=args.workers,
            seeds=args.seeds,
            sim_frames=args.frames,
            metric_view='fixed_half',
            task_retries=args.task_retries,
        )
        directory = _new_sweep_directory(before, sweep_name)
        complete, error = _arm_complete(directory, expected_runs)
        manifest['arms'][arm_name] = {
            'old_bs_policy': policy,
            'budget_fraction': fraction,
            'results_dir': str(directory),
            'complete': complete,
            'error': error,
        }
        _write_json(control_dir / 'manifest.json', manifest)
        print(f'ARM_DONE={arm_name} RESULTS_DIR={directory}', flush=True)
        if not complete:
            errors.append(f'{arm_name}: {error}')

    manifest['status'] = 'failed' if errors else 'complete'
    manifest['errors'] = errors
    _write_json(control_dir / 'manifest.json', manifest)
    print(f'STATUS={manifest["status"]}', flush=True)
    if errors:
        raise SystemExit('; '.join(errors))
    return control_dir


if __name__ == '__main__':
    main()
