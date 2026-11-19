"""Long paired study of irrelevant local-task features with eligibility controlled."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/lda-task-relevance-mpl')

import numpy as np
import torch
from scipy.stats import t as student_t

from analysis.task_relevance import ARMS, EligibilityActor, EligibilityAgent, append_eligibility
from analysis.run_task_input_oracle import (
    action_code, audit_state, canonical_offload_action, configuration,
    decode_codes, enumerate_joint_actions, load_seed_bank, make_workloads,
    save_seed_bank, score_actions, source_files, write_csv,
)
from analysis.run_task_input_closed_loop import summarize
from core.agents.baselines import HeuristicAgent
from core.agents.heuristic_actions import baseline_actions
from core.env import SAGINEnvironment
from core.models.dnn_model import FocalLoss, get_input_vector
from core.models.tcopq import check_local_feasibility
from main import run_simulation
from utils.reproducibility import set_seed

TRAIN_SEEDS = list(range(10001, 10009))
EVAL_SEEDS = list(range(20001, 20009))
ONLINE_SEEDS = list(range(30001, 30013))
POLICY_SEEDS = [42, 123, 456, 789]
OFFLINE_METRICS = ('top16_hit', 'support_gap_abs', 'production_gap_abs',
                   'active_probability_cf_change', 'production_cf_score_change')
ONLINE_METRICS = ('cost', 'queue_mbit', 'energy_j', 'queue_slope_mbit',
                  'max_energy_queue_slope')


def json_write(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config_for(load, bs_count, frames, hidden_dim=640, device='cpu'):
    cfg = configuration(bs_count, 10, hidden_dim, device)
    cfg.L_mean = load * 1e6
    cfg.sim_frames = frames
    return cfg


def encode(env, workload, r_bs, r_sat, prop):
    return get_input_vector(workload, env.Q_bs, env.Q_sat, env.E_BS,
                            env.T_BS_left_prev, r_bs, r_sat, T_prop=prop,
                            tau=env.cfg.tau)[0].numpy()


def check_centered_scores(original, counterfactual):
    original = np.asarray(original, dtype=float)
    counterfactual = np.asarray(counterfactual, dtype=float)
    if not (np.all(np.isfinite(original)) and np.all(np.isfinite(counterfactual))):
        raise ValueError('non-finite oracle scores')
    original = original - original[0]
    counterfactual = counterfactual - counterfactual[0]
    tolerance = 1e-8 * max(1.0, float(np.max(np.abs(original))))
    error = float(np.max(np.abs(original - counterfactual)))
    original_optima = original <= np.min(original) + tolerance
    changed_optima = counterfactual <= np.min(counterfactual) + tolerance
    if error > tolerance or not np.array_equal(original_optima, changed_optima):
        raise RuntimeError(f'local-task invariance failed: error={error}, tol={tolerance}')
    return error


def collect_bank(task):
    seed, load, frames, sample_every, hidden_dim = task
    torch.set_num_threads(1)
    cfg = config_for(load, 1, frames, hidden_dim)
    workloads = make_workloads(cfg, frames, seed)
    np.random.seed(seed)
    env = SAGINEnvironment(cfg)
    evaluator = HeuristicAgent(cfg)
    nuisance_rng = np.random.RandomState(seed + 1000000)
    records = {key: [] for key in ('states', 'counterfactual_states', 'local',
               'labels', 'score_grid', 'frames', 'cob_codes', 'mtd_codes')}
    checks, maximum_error = 0, 0.0
    for frame, workload in enumerate(workloads):
        r_bs, r_sat, prop = env.generate_channel_states()
        local = check_local_feasibility(
            workload, np.full_like(workload, cfg.f_max_UE), cfg)
        cob, mtd = [canonical_offload_action(action, local)
                    for action in baseline_actions(local, workload, r_sat)]
        env.prepare_frame()
        if frame % sample_every == 0:
            actions, _ = enumerate_joint_actions(local, max_bits=10)
            codes, scores, solutions = score_actions(
                evaluator, env, workload, r_bs, r_sat, prop, local, actions)
            altered_workload, altered_bs, altered_sat = (
                workload.copy(), r_bs.copy(), r_sat.copy())
            if np.any(local):
                selected = local.astype(bool)
                threshold = cfg.tau * cfg.f_max_UE / cfg.phi
                altered_workload[selected] = nuisance_rng.uniform(
                    0.2, 0.8, size=int(selected.sum())) * threshold
                altered_bs[selected] *= nuisance_rng.uniform(
                    0.6, 1.4, size=int(selected.sum()))
                altered_sat[selected] *= nuisance_rng.uniform(
                    0.6, 1.4, size=int(selected.sum()))
                _, changed_scores, _ = score_actions(
                    evaluator, env, altered_workload, altered_bs, altered_sat,
                    prop, local, actions)
                error = check_centered_scores(scores, changed_scores)
                maximum_error = max(maximum_error, error)
                checks += int(np.any(local == 0))
            grid = np.full(1 << (cfg.I * cfg.J), np.nan)
            grid[codes.astype(int)] = scores
            best = float(np.min(scores))
            winners = codes[scores <= best + 1e-9 * max(1.0, abs(best))]
            records['states'].append(encode(env, workload, r_bs, r_sat, prop))
            records['counterfactual_states'].append(encode(
                env, altered_workload, altered_bs, altered_sat, prop))
            records['local'].append(local)
            records['labels'].append(decode_codes([int(np.min(winners))], local.shape)[0])
            records['score_grid'].append(grid)
            records['frames'].append(frame)
            records['cob_codes'].append(action_code(cob))
            records['mtd_codes'].append(action_code(mtd))
            solution = solutions[action_code(mtd)]
        else:
            _, _, solutions = score_actions(
                evaluator, env, workload, r_bs, r_sat, prop, local, [mtd])
            solution = solutions[action_code(mtd)]
        env.step(solution, workload)
    bank = {key: np.asarray(values) for key, values in records.items()}
    bank['environment_seed'] = np.asarray(seed)
    bank['invariance_checks'] = np.asarray(checks)
    bank['invariance_max_error'] = np.asarray(maximum_error)
    return seed, bank


def combine(banks):
    keys = ('states', 'counterfactual_states', 'local', 'labels', 'score_grid',
            'frames', 'cob_codes', 'mtd_codes')
    result = {key: np.concatenate([bank[key] for bank in banks]) for key in keys}
    result['environment_seeds'] = np.concatenate([
        np.full(len(bank['states']), int(bank['environment_seed'])) for bank in banks])
    return result


def infer(actor, inputs):
    actor.eval()
    device = next(actor.parameters()).device
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(actor(torch.from_numpy(batch).to(device))).cpu().numpy()
                               for batch in np.array_split(inputs, max(1, len(inputs) // 128))])


def offline_audit(actor, bank, arm, policy_seed, epoch):
    active = bank['local'] == 0
    predicted = infer(actor, append_eligibility(bank['states'], active))[:, None, :]
    changed = infer(actor, append_eligibility(bank['counterfactual_states'], active))[:, None, :]
    rows = []
    for index, probability in enumerate(predicted):
        arguments = (bank['local'][index], bank['score_grid'][index],
                     int(bank['cob_codes'][index]), int(bank['mtd_codes'][index]),
                     [16], 0.5, 3, 0.01)
        audit = audit_state(probability, *arguments)
        altered = (audit if np.array_equal(probability, changed[index]) else
                   audit_state(changed[index], *arguments))
        selected = active[index]
        rows.append({
            'arm': arm, 'policy_seed': policy_seed, 'epoch': epoch,
            'environment_seed': int(bank['environment_seeds'][index]),
            'frame': int(bank['frames'][index]),
            'has_local': int(np.any(bank['local'][index])),
            **{key: audit[key] for key in OFFLINE_METRICS[:3]},
            'active_probability_cf_change': float(np.mean(np.abs(
                probability[selected] - changed[index][selected]))) if np.any(selected) else 0.0,
            'production_cf_score_change': abs(
                audit['production_best_score'] - altered['production_best_score']),
        })
    return rows


def train_pair(task):
    load, policy_seed, directory_name, train_seeds, eval_seeds, epochs, hidden_dim, device = task
    torch.set_num_threads(1)
    directory = Path(directory_name)
    cfg = config_for(load, 1, 1, hidden_dim, device)
    train = combine([load_seed_bank(directory / f'bank_env{seed}.npz') for seed in train_seeds])
    evaluation = combine([load_seed_bank(directory / f'bank_env{seed}.npz') for seed in eval_seeds])
    inputs = torch.from_numpy(append_eligibility(train['states'], train['local'] == 0)).to(device)
    labels = torch.as_tensor(train['labels'][:, 0], dtype=torch.float32, device=device)
    masks = torch.as_tensor(train['local'][:, 0] == 0, dtype=torch.float32, device=device)
    criterion = FocalLoss(alpha=cfg.focal_alpha, gamma=cfg.focal_gamma)
    checkpoints = sorted(set([epoch for epoch in (25, 50, 100) if epoch < epochs] + [epochs]))
    rows, curves, hashes = [], [], {}
    for arm in ARMS:
        set_seed(policy_seed, use_cuda=device.startswith('cuda'))
        actor = EligibilityActor(cfg, arm).to(device)
        optimizer = torch.optim.Adam(actor.parameters(), lr=cfg.lr)
        for epoch in range(1, epochs + 1):
            order = np.random.RandomState(policy_seed + 7919 * (epoch - 1)).permutation(len(inputs))
            loss_total, eligible_total = 0.0, 0
            for start in range(0, len(order), 64):
                selected = torch.as_tensor(order[start:start + 64], device=device)
                count = int(masks[selected].sum().item())
                if not count:
                    continue
                actor.train()
                optimizer.zero_grad()
                loss = criterion(actor(inputs[selected]), labels[selected], mask=masks[selected])
                loss.backward()
                optimizer.step()
                loss_total += float(loss.item()) * count
                eligible_total += count
            curves.append({'arm': arm, 'policy_seed': policy_seed, 'epoch': epoch,
                           'training_loss': loss_total / max(1, eligible_total)})
            if epoch in checkpoints:
                rows.extend(offline_audit(actor, evaluation, arm, policy_seed, epoch))
        model_path = directory / f'model_{arm}_policy{policy_seed}.pt'
        temporary = model_path.with_suffix('.tmp')
        torch.save({'arm': arm, 'policy_seed': policy_seed,
                    'device': device, 'state_dict': actor.state_dict()}, temporary)
        temporary.replace(model_path)
        hashes[model_path.name] = digest(model_path)
    write_csv(directory / f'offline_policy{policy_seed}.csv', rows)
    write_csv(directory / f'learning_policy{policy_seed}.csv', curves)
    json_write(directory / f'trained_policy{policy_seed}.json', {
        'model_hashes': hashes, 'audit_rows': len(rows), 'device': device})
    return policy_seed


def online_worker(task):
    load, environment_seed, policy_seed, arm, frames, directory_name, hidden_dim, device = task
    torch.set_num_threads(1)
    cfg = config_for(load, 3, frames, hidden_dim, device)
    cfg.relevance_arm = arm
    cfg.progress_log_interval = cfg.agent_log_interval = 512
    cfg.objective_log_interval = cfg.anomaly_snapshot_interval = 1024
    directory = Path(directory_name)
    stem = f'online_env{environment_seed}_policy{policy_seed}_{arm}'
    workloads = make_workloads(cfg, frames, environment_seed)
    started = time.monotonic()
    set_seed(policy_seed, use_cuda=device.startswith('cuda'))
    with (directory / f'{stem}.log').open('w', buffering=1) as output, \
            redirect_stdout(output), redirect_stderr(output):
        env, agent = run_simulation(cfg, EligibilityAgent, stem,
                                    preset_L=workloads, seed=environment_seed)
    metrics = summarize(env.history, frames)
    trace_keys = ('Cost', 'Q_total', 'Q_bs', 'Q_sat', 'energy_actual_by_bs',
                  'energy_queue_by_bs', 'decision_counts_by_bs', 'delta_t', 'Loss',
                  'candidate_baseline_selected', 'bs_residual_by_bs')
    trace = {key: np.asarray(env.history[key]) for key in trace_keys}
    save_seed_bank(directory / f'{stem}.npz', trace)
    primary_energy = np.asarray(env.history['energy_actual_by_bs'])[frames // 2:]
    metrics['max_bs_tail_energy_j'] = float(np.max(np.mean(primary_energy, axis=0)))
    metrics['queue_nonzero_fraction'] = float(np.mean(np.asarray(env.history['Q_total']) > 1e-6))
    counts = np.asarray(env.history['decision_counts_by_bs'])
    metrics['local_fraction'] = float(np.sum(counts[..., 0]) / (frames * cfg.I * cfg.J))
    metrics['online_update_count'] = len(agent.loss_history)
    metrics['final_delta'] = float(agent.delta_t)
    for horizon in (2048, 4096):
        if horizon < frames:
            history = {key: values[:horizon] for key, values in env.history.items()}
            earlier = summarize(history, horizon)
            metrics.update({f'h{horizon}_{key}': earlier[key] for key in ONLINE_METRICS})
    row = {'arm': arm, 'environment_seed': environment_seed, 'policy_seed': policy_seed,
           'device': str(agent.device),
           'frames': frames, 'seconds': time.monotonic() - started,
           'workload_hash': hashlib.sha256(np.ascontiguousarray(workloads).view(np.uint8)).hexdigest(),
           'channel_hash': agent.channel_hash.hexdigest(), **metrics}
    json_write(directory / f'{stem}.json', row)
    return row


def validate_online_pairing(rows, environments, policies):
    expected = {(policy, arm) for policy in policies for arm in ARMS}
    for environment in environments:
        matched = [row for row in rows if row['environment_seed'] == environment]
        actual = {(row['policy_seed'], row['arm']) for row in matched}
        if len(matched) != len(expected) or actual != expected:
            raise RuntimeError(f'incomplete or duplicate online runs: env={environment}')
        for key in ('workload_hash', 'channel_hash'):
            if len({row[key] for row in matched}) != 1:
                raise RuntimeError(f'exogenous pairing failed: env={environment}, field={key}')


def run_pairing_preflight(args, load, scenario):
    """Check every policy seed and both arms before launching long trajectories."""
    directory = scenario / 'pairing_preflight'
    directory.mkdir(exist_ok=True)
    environment = args.online_seeds[0]
    tasks, rows = [], []
    for policy in args.policy_seeds:
        for arm in ARMS:
            path = directory / f'online_env{environment}_policy{policy}_{arm}.json'
            if path.exists():
                row = json.loads(path.read_text())
                if row.get('device') != args.device or row.get('frames') != 8:
                    raise ValueError('pairing preflight configuration mismatch')
                rows.append(row)
            else:
                tasks.append((load, environment, policy, arm, 8,
                              str(directory), args.hidden_dim, args.device))
    rows.extend(pool_results(online_worker, tasks, args.workers))
    validate_online_pairing(rows, [environment], args.policy_seeds)
    json_write(directory / 'validation.json', {
        'status': 'passed', 'environment_seed': environment,
        'policy_seeds': args.policy_seeds, 'arms': list(ARMS),
        'frames': 8, 'device': args.device,
        'channel_hash': rows[0]['channel_hash'],
    })
    print(f'load={load} pairing preflight passed for {len(rows)} runs', flush=True)


def paired_summary(rows, environments, policies, metrics):
    differences = []
    for environment in environments:
        for metric in metrics:
            paired = []
            for policy in policies:
                pair = {row['arm']: row for row in rows
                        if row['environment_seed'] == environment and row['policy_seed'] == policy}
                if set(pair) != set(ARMS):
                    raise ValueError('incomplete arm pairing')
                paired.append(pair[ARMS[1]][metric] - pair[ARMS[0]][metric])
            differences.append({'environment_seed': environment, 'metric': metric,
                                'difference': float(np.mean(paired))})
    summaries = []
    for metric in metrics:
        values = [row['difference'] for row in differences if row['metric'] == metric]
        mean = float(np.mean(values))
        margin = (float(student_t.ppf(0.975, len(values) - 1) *
                        np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None)
        summaries.append({'metric': metric, 'environment_count': len(values),
                          'mean_difference': mean,
                          'ci95_low': mean - margin if margin is not None else None,
                          'ci95_high': mean + margin if margin is not None else None})
    return differences, summaries


def pool_results(function, tasks, workers):
    if tasks:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks)),
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(function, task) for task in tasks]
            try:
                for future in as_completed(futures):
                    yield future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise


def summarize_offline(directory, args):
    import csv
    rows = []
    for policy in args.policy_seeds:
        with (directory / f'offline_policy{policy}.csv').open() as source:
            for row in csv.DictReader(source):
                for key in ('policy_seed', 'environment_seed', 'epoch', 'has_local', 'frame'):
                    row[key] = int(row[key])
                for key in OFFLINE_METRICS:
                    row[key] = float(row[key])
                rows.append(row)
    output = []
    for epoch in sorted({row['epoch'] for row in rows}):
        for scope in ('all', 'has_local'):
            averages = []
            for environment in args.eval_seeds:
                for policy in args.policy_seeds:
                    for arm in ARMS:
                        selected = [row for row in rows if row['epoch'] == epoch
                                    and row['environment_seed'] == environment
                                    and row['policy_seed'] == policy and row['arm'] == arm
                                    and (scope == 'all' or row['has_local'])]
                        if selected:
                            averages.append({'arm': arm, 'environment_seed': environment,
                                             'policy_seed': policy, **{key: float(np.mean(
                                                 [row[key] for row in selected])) for key in OFFLINE_METRICS}})
            if len(averages) == len(args.eval_seeds) * len(args.policy_seeds) * len(ARMS):
                _, summaries = paired_summary(averages, args.eval_seeds, args.policy_seeds,
                                               OFFLINE_METRICS)
                output.extend({'epoch': epoch, 'scope': scope, **row} for row in summaries)
    write_csv(directory / 'offline_paired_summary.csv', output)


def run(args):
    directory = args.results_dir.resolve()
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    try:
        for load in args.loads:
            scenario = directory / f'load{load:g}'
            scenario.mkdir(exist_ok=True)
            manifest.update(status='running', stage=f'load{load:g}: banks and invariance')
            json_write(manifest_path, manifest)
            tasks = [(seed, load, args.bank_frames, args.sample_every, args.hidden_dim)
                     for seed in args.train_seeds + args.eval_seeds
                     if not (scenario / f'bank_env{seed}.npz').exists()]
            print(f'load={load} bank tasks={len(tasks)}', flush=True)
            for seed, bank in pool_results(collect_bank, tasks, args.workers):
                save_seed_bank(scenario / f'bank_env{seed}.npz', bank)
                print(f'bank env={seed} invariance_checks={int(bank["invariance_checks"])}', flush=True)
            audit = {str(seed): {
                key: float(load_seed_bank(scenario / f'bank_env{seed}.npz')[key])
                for key in ('invariance_checks', 'invariance_max_error')}
                for seed in args.train_seeds + args.eval_seeds}
            if sum(row['invariance_checks'] for row in audit.values()) == 0:
                raise RuntimeError('no mixed local/offloading states were audited')
            json_write(scenario / 'invariance.json', audit)
            manifest['stage'] = f'load{load:g}: paired supervised learning'
            json_write(manifest_path, manifest)
            tasks = []
            for policy in args.policy_seeds:
                marker = scenario / f'trained_policy{policy}.json'
                if marker.exists():
                    saved = json.loads(marker.read_text())
                    if saved.get('device', 'cpu') != args.device:
                        raise ValueError('training checkpoint device mismatch')
                    models = saved['model_hashes']
                    if any(digest(scenario / name) != expected for name, expected in models.items()):
                        raise ValueError('model checkpoint hash mismatch')
                else:
                    tasks.append((load, policy, str(scenario), args.train_seeds,
                                  args.eval_seeds, args.epochs, args.hidden_dim, args.device))
            for policy in pool_results(train_pair, tasks, args.workers):
                print(f'trained and audited policy={policy}', flush=True)
            summarize_offline(scenario, args)
            manifest['stage'] = f'load{load:g}: online pairing preflight'
            json_write(manifest_path, manifest)
            run_pairing_preflight(args, load, scenario)
            manifest['stage'] = f'load{load:g}: online closed loop'
            json_write(manifest_path, manifest)
            tasks, rows = [], []
            for environment in args.online_seeds:
                for policy in args.policy_seeds:
                    for arm in ARMS:
                        path = scenario / f'online_env{environment}_policy{policy}_{arm}.json'
                        if path.exists():
                            saved = json.loads(path.read_text())
                            if saved.get('device', 'cpu') != args.device:
                                raise ValueError('online result device mismatch')
                            rows.append(saved)
                        else:
                            tasks.append((load, environment, policy, arm, args.online_frames,
                                          str(scenario), args.hidden_dim, args.device))
            print(f'online complete={len(rows)} pending={len(tasks)}', flush=True)
            for row in pool_results(online_worker, tasks, args.workers):
                rows.append(row)
                print(f'online env={row["environment_seed"]} policy={row["policy_seed"]} arm={row["arm"]}', flush=True)
            validate_online_pairing(rows, args.online_seeds, args.policy_seeds)
            rows.sort(key=lambda row: (row['environment_seed'], row['policy_seed'], row['arm']))
            write_csv(scenario / 'online_per_run.csv', rows)
            differences, summaries = paired_summary(rows, args.online_seeds,
                                                      args.policy_seeds, ONLINE_METRICS)
            write_csv(scenario / 'online_per_environment_differences.csv', differences)
            write_csv(scenario / 'online_paired_summary.csv', summaries)
        manifest.update(status='complete', stage='complete')
        json_write(manifest_path, manifest)
    except BaseException as error:
        manifest.update(status='failed', error=repr(error))
        json_write(manifest_path, manifest)
        raise


def freeze_and_execute(args):
    directory = args.results_dir.resolve()
    arguments = {key: value for key, value in vars(args).items()
                 if key not in ('results_dir', 'frozen_source')}
    manifest_path = directory / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        # Parallelism is an execution setting; scientific parameters stay frozen.
        recorded = {key: value for key, value in manifest['arguments'].items()
                    if key != 'workers'}
        requested = {key: value for key, value in arguments.items()
                     if key != 'workers'}
        if 'device' not in recorded and requested.get('device') == 'cpu':
            requested.pop('device')
            arguments.pop('device')  # Original CPU snapshot has no --device option.
        if recorded != requested:
            raise ValueError('resume arguments differ')
        for name, expected in manifest['source_hashes'].items():
            if digest(directory / 'source_tree' / name) != expected:
                raise ValueError(f'frozen source changed: {name}')
    else:
        directory.mkdir(parents=True, exist_ok=False)
        sources = sorted(set(source_files() + [Path(__file__).resolve(),
            ROOT / 'analysis/task_relevance.py',
            ROOT / 'analysis/run_task_input_closed_loop.py',
            ROOT / 'analysis/task_relevance_design.md',
            ROOT / 'tests/test_task_relevance.py',
            ROOT / 'tests/test_environment_policy_seeds.py',
            ROOT / 'scripts/run_task_relevance',
            ROOT / 'scripts/formal_gpu_gate',
            ROOT / 'systemd/formal-gpu.env',
            ROOT / 'systemd/lda-task-relevance.service']))
        hashes = {str(path.relative_to(ROOT)): digest(path) for path in sources}
        with zipfile.ZipFile(directory / 'source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for path in sources:
                archive.write(path, str(path.relative_to(ROOT)))
        with zipfile.ZipFile(directory / 'source.zip') as archive:
            archive.extractall(directory / 'source_tree')
        manifest = {'schema_version': 1, 'arguments': arguments, 'source_hashes': hashes,
                    'arms': list(ARMS), 'device': args.device, 'torch_threads': 1,
                    'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                    'cuda_version': torch.version.cuda,
                    'gpu_name': (torch.cuda.get_device_name(0)
                                 if args.device.startswith('cuda') else None),
                    'python': sys.version, 'torch': str(torch.__version__),
                    'numpy': np.__version__, 'status': 'starting',
                    'created_at': datetime.now().astimezone().isoformat()}
        json_write(manifest_path, manifest)
    manifest.setdefault('execution_history', []).append({
        'started_at': datetime.now().astimezone().isoformat(),
        'workers': args.workers,
        'original_workers': manifest['arguments']['workers'],
        'launcher_sha256': digest(Path(__file__).resolve()),
    })
    manifest['execution_workers'] = args.workers
    json_write(manifest_path, manifest)
    print(f'RUN_DIR={directory}', flush=True)
    print(f'Execution workers={args.workers}; original workers='
          f'{manifest["arguments"]["workers"]}', flush=True)
    frozen = directory / 'source_tree/analysis/run_task_relevance.py'
    command = [sys.executable, '-u', str(frozen)]
    for key, value in arguments.items():
        command.append('--' + key.replace('_', '-'))
        if isinstance(value, list):
            command.extend(str(item) for item in value)
        else:
            command.append(str(value))
    command.extend(['--results-dir', str(directory), '--frozen-source'])
    os.execv(sys.executable, command)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--loads', type=float, nargs='+', default=[12.0, 6.0])
    parser.add_argument('--bank-frames', type=int, default=2048)
    parser.add_argument('--sample-every', type=int, default=8)
    parser.add_argument('--online-frames', type=int, default=8192)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--hidden-dim', type=int, default=640)
    parser.add_argument('--train-seeds', type=int, nargs='+', default=TRAIN_SEEDS)
    parser.add_argument('--eval-seeds', type=int, nargs='+', default=EVAL_SEEDS)
    parser.add_argument('--online-seeds', type=int, nargs='+', default=ONLINE_SEEDS)
    parser.add_argument('--policy-seeds', type=int, nargs='+', default=POLICY_SEEDS)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    parser.add_argument('--results-dir', type=Path, required=True)
    parser.add_argument('--frozen-source', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    combined = args.train_seeds + args.eval_seeds + args.online_seeds
    if len(combined) != len(set(combined)) or len(args.policy_seeds) != len(set(args.policy_seeds)):
        parser.error('environment lists must be disjoint and policy seeds unique')
    if (min(args.bank_frames, args.online_frames) < 8 or
            min(args.sample_every, args.epochs, args.workers) < 1 or
            args.hidden_dim < 2 or any(load <= 0 for load in args.loads) or
            len(args.loads) != len(set(args.loads))):
        parser.error('invalid experiment dimensions')
    if args.frozen_source:
        run(args)
    else:
        freeze_and_execute(args)


if __name__ == '__main__':
    main()
