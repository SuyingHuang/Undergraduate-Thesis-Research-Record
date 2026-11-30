import os
import sys
import argparse
import json
import csv
import hashlib
import platform
import numpy as np
from utils.matplotlib_backend import configure_matplotlib

configure_matplotlib()

import matplotlib.pyplot as plt
import copy
import torch
import multiprocessing
import subprocess
import traceback
from datetime import datetime
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

plt.rcParams['font.sans-serif'] = [
    'Noto Sans CJK SC', 'WenQuanYi Micro Hei',
    'Microsoft YaHei', 'SimHei', 'DejaVu Sans'
]
plt.rcParams['axes.unicode_minus'] = False

from config import SystemConfig
from core.agents.lda_agent import LDAAgent
from core.agents.baselines import ACAgent, COBAgent, MTDAgent
from main import run_simulation
# Re-exported for existing callers and tests; keep the names importable from
# run_sweeps exactly as before the statistics extraction.
from analysis.sweep_statistics import (
    DISPLAY, METRICS, _aggregate_metric_rows, _ci95,
    _extract_metrics_from_start, _find_convergence_frame,
    _metric_tuple_to_dict, _paired_comparisons,
    _tail_stability_diagnostic, extract_metric_bundle,
)

E_MAX_BS = SystemConfig().E_max_BS
E_ANOMALY_THRESHOLD = E_MAX_BS * 10
DEFAULT_MAX_WORKERS = 8
LEARNING_ALGORITHMS = frozenset(('LDA', 'AC'))
# Pinned in _worker_sweep and recorded in the manifest; changing it changes the
# numerical environment of every learning run.
TORCH_THREADS_PER_WORKER = 2


from utils.reproducibility import set_seed


def _process_pool_context():
    """Never fork a process after PyTorch has inspected the CUDA runtime."""
    return multiprocessing.get_context('spawn')


def _host_uptime_seconds():
    """Host uptime in seconds, or None when unavailable.

    Recorded because the 2026-09-10 GPU fault appeared after roughly six days
    of uptime and cleared on reboot, while a formal sweep runs for 22-30 hours.
    Uptime is therefore part of the environment a result was produced in.
    """
    try:
        with open('/proc/uptime', 'r', encoding='ascii') as handle:
            return float(handle.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _cuda_health_check():
    """Probe every visible GPU before a pool starts and record what was observed.

    One unhealthy device previously failed 94/128 tasks in a single sweep and
    stalled the rest for hours, so the outcome belongs in the manifest rather
    than being inferred from per-task tracebacks after the fact.
    """
    info = {
        'available': False,
        'ok': None,
        'device_count': 0,
        'devices': [],
        'error': None,
    }
    try:
        if not torch.cuda.is_available():
            return info
        info['available'] = True
        info['device_count'] = torch.cuda.device_count()
    except Exception as exc:  # noqa: BLE001 - report, never abort the sweep
        info['ok'] = False
        info['error'] = f'{type(exc).__name__}: {exc}'
        return info

    failures = []
    for index in range(info['device_count']):
        device_name = f'cuda:{index}'
        device_info = {'index': index, 'device': device_name,
                       'ok': False, 'error': None}
        try:
            probe = torch.zeros(8, device=device_name)
            torch.cuda.synchronize(index)
            del probe
            device_info['ok'] = True
        except Exception as exc:  # noqa: BLE001 - retain every device result
            device_info['error'] = f'{type(exc).__name__}: {exc}'
            failures.append(f'{device_name}: {device_info["error"]}')
        info['devices'].append(device_info)

    info['ok'] = info['device_count'] > 0 and not failures
    if failures:
        info['error'] = '; '.join(failures)
    return info


def _failed_result(task, failure_reason):
    """Build a failure tuple with the exact shape the result parser expects."""
    _, _, val, name, _, _, seed, log, _, scenario_hash = task
    return (val, name, seed, np.nan, np.nan, np.nan, np.nan, True,
            np.nan, np.nan, -1, log, -1, failure_reason, scenario_hash,
            'unknown',
            np.nan, np.nan, np.nan, np.nan,
            np.nan, np.nan, np.nan, np.nan)


def _archive_failed_log(log_path, attempt):
    """Keep a superseded attempt's traceback instead of overwriting it."""
    if not log_path or not os.path.exists(log_path):
        return
    try:
        os.replace(log_path, f'{log_path}.attempt{attempt + 1}')
    except OSError:
        pass


def _run_serial_tasks(tasks, task_retries, param_name, printer=print):
    """Run tasks in-process, retrying a failed task up to ``task_retries`` times."""
    results = []
    for task in tasks:
        attempt = 0
        while True:
            try:
                result = _worker_sweep(task)
            except Exception as exc:  # noqa: BLE001 - match the pool path
                failure_reason = ''.join(
                    traceback.format_exception_only(type(exc), exc)).strip()
                printer(f"  [worker failed outside task wrapper] {failure_reason}")
                result = _failed_result(task, failure_reason)

            if not result[7] or attempt >= task_retries:
                break
            _archive_failed_log(task[7], attempt)
            attempt += 1
            printer(f"  ↻ 重试 {attempt}/{task_retries}: "
                    f"{task[3]} ({param_name}={task[2]}, s={task[6]})")
        results.append(result)
    return results


def _assign_worker_dnn_device(cfg, algo_name):
    """Spread learning workers across GPUs while leaving heuristics CPU-only."""
    if algo_name not in ('LDA', 'AC'):
        return
    # A long-running parent may have created its config before CUDA support was
    # deployed. Keep that whole run on CPU instead of changing devices between
    # sweep groups when a later spawn imports newer source files.
    if not hasattr(cfg, 'dnn_device'):
        cfg.dnn_device = 'cpu'
        return
    requested = str(cfg.dnn_device).strip().lower()
    if requested != 'auto' or not torch.cuda.is_available():
        return
    device_count = torch.cuda.device_count()
    if device_count < 1:
        return
    identity = multiprocessing.current_process()._identity
    worker_number = identity[0] - 1 if identity else 0
    cfg.dnn_device = f'cuda:{worker_number % device_count}'


def _apply_formal_candidate_window_policy(cfg, algo_name):
    """Apply the temporary J=4 stability policy used by formal sweeps.

    The policy is deliberately implemented at the sweep boundary instead of
    inside LDAAgent so diagnostic runners can still reproduce the original
    adaptive-delta behavior explicitly.
    """
    if algo_name not in LEARNING_ALGORITHMS:
        return 'not_applicable'
    if (cfg.J == 4
            and getattr(cfg, 'formal_j4_fixed_delta_enabled', False)):
        value = float(cfg.formal_j4_fixed_delta_value)
        if not 0.0 <= value <= 0.5:
            raise ValueError('formal_j4_fixed_delta_value must be in [0, 0.5]')
        cfg.delta_init = value
        cfg.delta_min = value
        cfg.delta_max = value
        return f'fixed_j4:{value:g}'
    return 'adaptive'


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, type):
        return obj.__name__
    return str(obj)


def _config_snapshot(cfg):
    snapshot = {}
    for key, val in vars(cfg).items():
        if key.startswith('_') or callable(val):
            continue
        try:
            json.dumps(val, default=_json_default)
            snapshot[key] = val
        except TypeError:
            snapshot[key] = str(val)
    return snapshot


def _git_commit():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def _scenario_hash(arr):
    arr = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode('ascii'))
    h.update(str(arr.dtype).encode('ascii'))
    h.update(arr.view(np.uint8).tobytes())
    return h.hexdigest()


def _git_worktree_dirty():
    """A commit hash alone cannot identify a run made with uncommitted edits."""
    try:
        status = subprocess.check_output(
            ['git', 'status', '--porcelain'],
            cwd=os.path.dirname(os.path.abspath(__file__)), text=True,
            stderr=subprocess.DEVNULL)
        return bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def _save_metrics_json(log_path, history, param_name, param_val,
                      algo_name, seed, sim_frames, metric_bundle,
                      candidate_window_policy, cfg):
    """保存每个 run 的详细指标 JSON，每 10 帧采样一次，供趋势分析使用。"""
    json_path = log_path.replace('.log', '_metrics.json')

    conv_frame = metric_bundle['conv_frame']
    start_idx = metric_bundle['adaptive_start']

    # 每 10 帧采样
    sample_step = 10
    scalar_keys_to_sample = [
        'Cost', 'Q_total', 'Q_bs', 'Q_sat',
        'E_virt_bs', 'E_virt_sat', 'E_queue_bs_max',
        'Drift', 'Reward', 'uavr_energy',
        'lyapunov_value', 'drift_bound_quadratic',
        'lyapunov_drift_upper_bound',
        'normalized_lyapunov_value', 'normalized_Drift',
        'normalized_drift_bound_quadratic',
        'normalized_lyapunov_drift_upper_bound',
        'E_sat_total', 'E_sat_node_max', 'active_sat_count',
        'R_bs_max', 'R_bs_min', 'R_sat_max', 'R_sat_min',
        'f_bs_mean', 'f_leo_mean', 'lambda_bs',
        # These expose whether the learned proposal wins the one-step G1
        # comparison while producing a worse long-run trajectory.
        'candidate_original_G1', 'candidate_COB_G1', 'candidate_MTD_G1',
        'candidate_baseline_improvement', 'candidate_baseline_selected',
    ]
    sampled = {}
    for key in scalar_keys_to_sample:
        if key in history:
            arr = history[key]
            sampled[key] = [float(arr[i]) for i in range(0, len(arr), sample_step)]

    # Preserve the structured diagnostics instead of flattening them into
    # opaque scalars.  They are needed to diagnose per-BS symmetry breaking.
    array_keys_to_sample = [
        'decision_counts_by_bs', 'bs_residual_by_bs',
        'energy_queue_by_bs', 'energy_actual_by_bs',
        'policy_prob_mean_by_bs',
    ]
    for key in array_keys_to_sample:
        if key in history:
            arr = history[key]
            sampled[key] = [
                np.asarray(arr[i], dtype=float).tolist()
                for i in range(0, len(arr), sample_step)
            ]

    # delta_t 轨迹单独存（全部帧，用于收敛分析）
    if 'delta_t' in history:
        sampled['delta_t'] = [float(x) for x in history['delta_t']]
    sampled['Loss'] = history.get('Loss', [])
    sampled['Loss_per_BS'] = history.get('Loss_per_BS', [])

    fixed_half_start = metric_bundle['fixed_half_start']

    def mean_from(key, start):
        values = np.asarray(history.get(key, []), dtype=float)
        if values.size == 0 or len(values) <= start:
            return None
        return np.mean(values[start:], axis=0).tolist()

    def max_from(key):
        values = np.asarray(history.get(key, []), dtype=float)
        if values.size == 0:
            return None
        return np.max(values, axis=0).tolist()

    def last_from(key):
        values = np.asarray(history.get(key, []), dtype=float)
        if values.size == 0:
            return None
        return values[-1].tolist()

    selected = np.asarray(
        history.get('candidate_baseline_selected', []), dtype=float)
    improvement = np.asarray(
        history.get('candidate_baseline_improvement', []), dtype=float)

    candidate_diagnostics = None
    if selected.size:
        candidate_diagnostics = {
            'baseline_selected_fraction_all': float(np.mean(selected)),
            'baseline_selected_fraction_fixed_half': float(
                np.mean(selected[fixed_half_start:])),
            'original_minus_best_baseline_G1_mean_all': float(
                np.mean(improvement)),
            'original_minus_best_baseline_G1_mean_fixed_half': float(
                np.mean(improvement[fixed_half_start:])),
        }

    payload = {
        'meta': {
            'algo': algo_name,
            'param_name': param_name,
            'param_val': param_val,
            'seed': seed,
            'sim_frames': sim_frames,
            'candidate_window_policy': candidate_window_policy,
            'delta_init': float(cfg.delta_init),
            'delta_min': float(cfg.delta_min),
            'delta_max': float(cfg.delta_max),
            'conv_frame': conv_frame,
            'start_idx': start_idx,
            'n_used_frames': sim_frames - start_idx,
            'fixed_half_start': metric_bundle['fixed_half_start'],
            'fixed_last_1000_start': metric_bundle['fixed_last_1000_start'],
            'tail_stability_diagnostic': metric_bundle['stability'],
            'sample_step': sample_step,
        },
        'summary': {
            'adaptive': metric_bundle['adaptive'],
            'fixed_half': metric_bundle['fixed_half'],
            'fixed_last_1000': metric_bundle['fixed_last_1000'],
            'max_e_queue': float(np.max(history.get('E_queue_bs_max', [0]))),
            'final_e_queue': float(history.get('E_queue_bs_max', [0])[-1]) if history.get('E_queue_bs_max') else 0.0,
            'candidate_diagnostics': candidate_diagnostics,
            'structured_diagnostics': {
                'fixed_half_mean_decision_counts_by_bs': mean_from(
                    'decision_counts_by_bs', fixed_half_start),
                'fixed_half_mean_bs_residual_by_bs': mean_from(
                    'bs_residual_by_bs', fixed_half_start),
                'fixed_half_mean_energy_actual_by_bs': mean_from(
                    'energy_actual_by_bs', fixed_half_start),
                'max_energy_queue_by_bs': max_from('energy_queue_by_bs'),
                'final_energy_queue_by_bs': last_from('energy_queue_by_bs'),
                'fixed_half_mean_policy_probability_by_bs': mean_from(
                    'policy_prob_mean_by_bs', fixed_half_start),
            },
        },
        'trajectory': sampled,
    }

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, separators=(',', ':'), default=_json_default)

    return json_path


def _worker_sweep(args):
    """
    每个任务独立运行，输出重定向到专属日志文件。
    返回: (param_val, algo_name, seed, paoi, e_bs, e_sat, q, failed,
            max_e_queue, final_e_queue, first_anomaly_frame, log_path)
    """
    cfg, param_name, param_val, algo_name, AgentClass, sim_frames, seed, log_path, preset_L, scenario_hash = args
    candidate_window_policy = 'unresolved'

    # 限制 PyTorch 内部线程数，避免多进程互相抢占 CPU
    torch.set_num_threads(TORCH_THREADS_PER_WORKER)

    # 确保日志目录存在
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    # Keep progress heartbeats visible while long-running workers are active.
    with open(log_path, 'w', encoding='utf-8', buffering=1) as log_f:
        log_f.write(f"任务: {algo_name}  {param_name}={param_val}  seed={seed}\n")
        log_f.write(f"启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_f.write(f"{'='*60}\n")
        log_f.flush()

        old_stdout = sys.stdout
        sys.stdout = log_f
        try:
            test_cfg = copy.deepcopy(cfg)
            test_cfg.sim_frames = sim_frames
            _assign_worker_dnn_device(test_cfg, algo_name)
            # CPU-only baselines must not create a CUDA context; doing so let a
            # single faulty GPU abort every worker in the pool, not just the
            # learning runs that actually use it.
            worker_uses_cuda = bool(getattr(AgentClass, 'uses_dnn', True))
            set_seed(seed, use_cuda=worker_uses_cuda)
            log_f.write(
                f"CUDA: {'enabled' if worker_uses_cuda else 'not used (CPU-only agent)'} "
                f"(device={getattr(test_cfg, 'dnn_device', 'n/a')})\n"
            )

            agent_kwargs = None
            if hasattr(test_cfg, param_name):
                setattr(test_cfg, param_name, param_val)
                # 带宽或用户/BS数量变化时需连带更新每用户带宽与噪声功率
                if param_name in ('B_c', 'B_sat', 'I', 'J'):
                    test_cfg._update_bandwidth_params()
            else:
                agent_kwargs = {param_name: param_val}

            candidate_window_policy = _apply_formal_candidate_window_policy(
                test_cfg, algo_name)
            log_f.write(
                f"候选窗口策略: {candidate_window_policy} "
                f"(init/min/max={test_cfg.delta_init:g}/"
                f"{test_cfg.delta_min:g}/{test_cfg.delta_max:g})\n"
            )

            anomaly_threshold = test_cfg.E_max_BS * 10

            env, _ = run_simulation(test_cfg, AgentClass,
                                    algorithm_name=f"{algo_name} ({param_name}={param_val}, seed={seed})",
                                    agent_kwargs=agent_kwargs,
                                    preset_L=preset_L,
                                    seed=seed)
        except Exception as e:
            sys.stdout = old_stdout
            failure_reason = ''.join(traceback.format_exception_only(type(e), e)).strip()
            log_f.write(f"\n[FAILED] {failure_reason}\n")
            log_f.write(traceback.format_exc())
            return (param_val, algo_name, seed, np.nan, np.nan, np.nan, np.nan, True,
                    np.nan, np.nan, -1, log_path, -1, failure_reason, scenario_hash,
                    candidate_window_policy,
                    np.nan, np.nan, np.nan, np.nan,
                    np.nan, np.nan, np.nan, np.nan)
        finally:
            sys.stdout = old_stdout

        # 恢复 stdout 后提取指标和能量数据
        metric_bundle = extract_metric_bundle(
            env.history, test_cfg.delta_min, test_cfg.delta_max)
        conv_frame = metric_bundle['conv_frame']
        adaptive = metric_bundle['adaptive']
        fixed_half = metric_bundle['fixed_half']
        fixed_last_1000 = metric_bundle['fixed_last_1000']
        paoi, e_bs, e_sat, q = adaptive['PAoI'], adaptive['E_BS'], adaptive['E_LEO'], adaptive['Q']

        e_queue_traj = np.array(env.history.get('E_queue_bs_max', [0.0]))
        max_e_queue = float(np.max(e_queue_traj)) if len(e_queue_traj) > 0 else 0.0
        final_e_queue = float(e_queue_traj[-1]) if len(e_queue_traj) > 0 else 0.0
        anomaly_frames = np.where(e_queue_traj > anomaly_threshold)[0]
        first_anomaly_frame = int(anomaly_frames[0]) if len(anomaly_frames) > 0 else -1

        # --- 保存详细指标 JSON (每 10 帧采样，用于趋势分析) ---
        _save_metrics_json(log_path, env.history, param_name, param_val,
                          algo_name, seed, sim_frames, metric_bundle,
                          candidate_window_policy, test_cfg)

        log_f.write(f"\n{'='*60}\n")
        log_f.write(f"探索窗口诊断帧 (不等于已证明收敛): {conv_frame}\n")
        log_f.write(f"Max E_queue_BS: {max_e_queue:.1f}\n")
        log_f.write(f"Final E_queue_BS: {final_e_queue:.1f}\n")
        if first_anomaly_frame >= 0:
            log_f.write(f"首次越界帧 (>{anomaly_threshold:.0f}): {first_anomaly_frame}\n")
        log_f.write(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        return (param_val, algo_name, seed, paoi, e_bs, e_sat, q, False,
                max_e_queue, final_e_queue, first_anomaly_frame, log_path, conv_frame,
                '', scenario_hash, candidate_window_policy,
                fixed_half['PAoI'], fixed_half['E_BS'], fixed_half['E_LEO'], fixed_half['Q'],
                fixed_last_1000['PAoI'], fixed_last_1000['E_BS'],
                fixed_last_1000['E_LEO'], fixed_last_1000['Q'])


def _print_anomaly_report(anomalies, sweep_name, param_name, anomaly_threshold=E_ANOMALY_THRESHOLD):
    if not anomalies:
        print(f"\n  [虚拟能量队列诊断] 未触发高积压提示 "
              f"(所有 Max E_BS_queue < {anomaly_threshold:.0f})")
        return

    print(f"\n{'!' * 70}")
    print(f"  ⚠️  BS 虚拟能量队列高积压诊断: {sweep_name}")
    print(f"  ⚠️  诊断阈值 = {anomaly_threshold:.0f}（不是单帧物理能耗上限）")
    print(f"  ⚠️  共 {len(anomalies)} 个运行触发提示:")
    print(f"{'!' * 70}")
    header = (f"  {'算法':<6s} | {param_name:<10s} | {'种子':>5s} | "
              f"{'Max E_q':>12s} | {'Final E_q':>12s} | {'首次越界':>10s} | 日志")
    print(header)
    print(f"  {'-'*6}-+-{'-'*10}-+-{'-'*5}-+-{'-'*12}-+-{'-'*12}-+-{'-'*10}-+-{'-'*20}")

    algo_counts = defaultdict(int)
    for a in anomalies:
        algo_counts[a['algo']] += 1

    for a in anomalies:
        first_str = f"{a['first_frame']}" if a['first_frame'] >= 0 else "N/A"
        log_name = os.path.basename(a['log_path'])
        print(f"  {a['algo']:<6s} | {str(a['param']):>10s} | {a['seed']:5d} | "
              f"{a['max_e']:12.1f} | {a['final_e']:12.1f} | {first_str:>10s} | {log_name}")

    print(f"\n  各算法触发次数: {dict(algo_counts)}")
    print(f"  日志目录: {os.path.dirname(anomalies[0]['log_path'])}")
    print(f"{'!' * 70}\n")


def _save_json(path, payload):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=_json_default)


def _write_csv(path, rows, fieldnames):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_experiment_sweep(sweep_name, param_name, param_values, algos, cfg,
                         n_workers=None, seeds=None, sim_frames=None,
                         metric_view='fixed_half', task_retries=1):
    """Run a sweep. Primary view: all successful seeds, common last-half window.

    raw/cleaned retain historical adaptive-window summaries for comparison only.

    ``task_retries`` re-runs a failed task up to that many extra times.  Retries
    are for environmental faults (a poisoned CUDA context, a transient device
    error); the per-task seed makes a retried run reproducible, and the
    superseded log is archived as ``<name>.attemptN`` instead of being
    overwritten.
    """
    if sim_frames is None:
        sim_frames = cfg.sim_frames
    if sim_frames < 1 or not param_values or not algos:
        raise ValueError('Positive frames and non-empty parameters/algorithms are required')
    if metric_view not in ('fixed_half', 'raw', 'cleaned'):
        raise ValueError('metric_view must be fixed_half, raw, or cleaned')
    if task_retries < 0:
        raise ValueError('task_retries must not be negative')
    if seeds is None:
        seeds = getattr(cfg, 'seeds', [42, 123, 456, 789, 1000,2003])
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be non-empty and unique')

    cuda_health = _cuda_health_check()
    if cuda_health['available'] and cuda_health['ok'] is False:
        print(f"  ⚠️  CUDA 预检失败: {cuda_health['error']}")
        print("     学习算法仍会启动；若整批任务失败，请先修复 GPU/driver 再重跑。")

    n_params = len(param_values)
    n_algos = len(algos)
    n_seeds = len(seeds)
    n_tasks = n_params * n_algos * n_seeds
    anomaly_threshold = cfg.E_max_BS * 10

    if n_workers is None:
        env_workers = os.environ.get('LDA_WORKERS')
        if env_workers:
            n_workers = int(env_workers)
        else:
            # Each worker imports PyTorch and builds an agent.  Capping the
            # automatic value avoids unexpectedly launching dozens of heavy
            # processes on large servers; callers can still override it with
            # --workers or LDA_WORKERS.
            n_workers = min(DEFAULT_MAX_WORKERS, n_tasks)

    # 为本次实验组创建日志目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_base = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', 'sweep')
    exp_slug = sweep_name.replace(' ', '_').replace(':', '').replace('(', '').replace(')', '')
    log_dir = os.path.join(log_base, f"{timestamp}_{exp_slug}")
    os.makedirs(log_dir, exist_ok=True)
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'results', 'sweep', f"{timestamp}_{exp_slug}")
    os.makedirs(results_dir, exist_ok=True)

    # --- 预生成任务数据：同一 (param_val, seed) 共享给所有算法 ---
    print(f"  预生成任务序列 (L_t) ...")
    scenarios = {}
    scenario_hashes = {}
    for val in param_values:
        # 构造临时 config 以获取正确的 L_mean 和 L_std
        tmp_cfg = copy.deepcopy(cfg)
        if hasattr(tmp_cfg, param_name):
            setattr(tmp_cfg, param_name, val)
        for seed in seeds:
            rng = np.random.RandomState(seed)
            eff_std = tmp_cfg.L_std
            L_data = np.zeros((sim_frames, tmp_cfg.I, tmp_cfg.J), dtype=np.float64)
            for t in range(sim_frames):
                noise = rng.normal(0, eff_std, (tmp_cfg.I, tmp_cfg.J))
                L_data[t] = np.maximum(0, tmp_cfg.L_mean + noise)
            scenarios[(val, seed)] = L_data
            scenario_hashes[(val, seed)] = _scenario_hash(L_data)
    print(f"  预生成完成: {len(scenarios)} 个场景")

    manifest = {
        'sweep_name': sweep_name,
        'metric_view': metric_view,
        'primary_window': 'last half of frames, shared by every algorithm',
        'ci_method': 'two-sided 95% Student-t interval: t_0.975,n-1 * sample_std / sqrt(n)',
        'paired_comparison': 'same-seed difference: algorithm minus LDA1',
        'energy_queue_diagnostic': (
            'E_BS_queue threshold is an advisory virtual-queue backlog diagnostic, '
            'not a per-frame physical-energy constraint'
        ),
        'convergence_note': 'delta_t shrinkage is a diagnostic, not convergence proof',
        'candidate_window_policy': {
            'learning_algorithms': sorted(LEARNING_ALGORITHMS),
            'J=4': (
                f"fixed delta={cfg.formal_j4_fixed_delta_value:g}"
                if cfg.formal_j4_fixed_delta_enabled else 'adaptive'
            ),
            'other_J': 'adaptive',
        },
        'param_name': param_name,
        'param_values': list(param_values),
        'algorithms': [name for name, _ in algos],
        'seeds': list(seeds),
        'sim_frames': sim_frames,
        'n_workers': n_workers,
        'task_retries': task_retries,
        'timestamp': timestamp,
        'log_dir': log_dir,
        'results_dir': results_dir,
        'anomaly_threshold': anomaly_threshold,
        'git_commit': _git_commit(),
        'git_worktree_dirty': _git_worktree_dirty(),
        'runtime': {
            'python': sys.version,
            'platform': platform.platform(),
            'numpy': np.__version__,
            'torch': torch.__version__,
            'cuda_available': cuda_health['available'],
            'cuda_device_count': cuda_health['device_count'],
            'cuda_health': cuda_health,
            'dnn_device_request': cfg.dnn_device,
            # Thread settings are part of the numerical environment: they change
            # BLAS reduction order, which is enough to move a decision-quantised
            # policy.  A device A/B is only interpretable when these match.
            'thread_env': {
                key: os.environ.get(key) for key in (
                    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS', 'MPLBACKEND', 'MPLCONFIGDIR')
            },
            'torch_num_threads_parent': torch.get_num_threads(),
            'torch_num_threads_worker': TORCH_THREADS_PER_WORKER,
            'host_uptime_s': _host_uptime_seconds(),
            # Device pinning must be auditable: after the 2026-09-10 Xid 79
            # the formal run is expected to pin a specific GPU by UUID, and a
            # run that silently lost that pin would look identical otherwise.
            'visible_devices_env': {
                key: os.environ.get(key)
                for key in ('CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES')
            },
        },
        'config': _config_snapshot(cfg),
        'scenario_hashes': [
            {'param_val': val, 'seed': seed, 'sha256': scenario_hashes[(val, seed)]}
            for val in param_values for seed in seeds
        ],
    }
    _save_json(os.path.join(results_dir, 'manifest.json'), manifest)

    print(f"\n{'=' * 50}")
    print(f"  实验组: {sweep_name}")
    print(f"  参数: {param_name} in {param_values}")
    print(f"  算法: {[name for name, _ in algos]}")
    print(f"  种子: {seeds}")
    print(f"  总任务数: {n_tasks} | 并行: {n_workers}")
    print(f"  日志目录: {log_dir}")
    print(f"{'=' * 50}")

    # 每个任务带独立日志路径
    tasks = []
    for val in param_values:
        for algo_name, AgentClass in algos:
            for seed in seeds:
                log_name = f"{algo_name}_{param_name}{val}_s{seed}.log"
                log_path = os.path.join(log_dir, log_name)
                preset = scenarios.get((val, seed))
                tasks.append((cfg, param_name, val, algo_name, AgentClass, sim_frames, seed,
                              log_path, preset, scenario_hashes[(val, seed)]))

    if n_workers <= 1:
        raw_results = _run_serial_tasks(tasks, task_retries, param_name)
    else:
        raw_results = []
        mp_context = _process_pool_context()
        with ProcessPoolExecutor(max_workers=n_workers,
                                 mp_context=mp_context) as executor:
            # A worker may be resubmitted after a failure, so completion is
            # driven by the pending map rather than a fixed future list.
            pending = {executor.submit(_worker_sweep, task): (task, 0)
                       for task in tasks}
            completed = 0
            anomaly_count = 0
            retry_count = 0
            while pending:
                for future in as_completed(list(pending)):
                    task, attempt = pending.pop(future)
                    try:
                        result = future.result()
                    except Exception as e:
                        failure_reason = ''.join(
                            traceback.format_exception_only(type(e), e)).strip()
                        print(f"  [worker failed outside task wrapper] {failure_reason}")
                        result = _failed_result(task, failure_reason)

                    if result[7] and attempt < task_retries:
                        _archive_failed_log(task[7], attempt)
                        retry_count += 1
                        pending[executor.submit(_worker_sweep, task)] = (task, attempt + 1)
                        print(f"  ↻ 重试 {attempt + 1}/{task_retries}: "
                              f"{task[3]} ({param_name}={task[2]}, s={task[6]})")
                        continue

                    raw_results.append(result)
                    completed += 1

                    param_val, algo_name, seed, _, _, _, _, failed, max_e_q, _, first_frame, _log, _conv = result[:13]
                    status = "❌" if failed else "✅"
                    flag = ""
                    if not failed and not np.isnan(max_e_q) and max_e_q > anomaly_threshold:
                        anomaly_count += 1
                        flag = f" ⚠️ E_QUEUE={max_e_q:.0f} @Fr{first_frame}"
                    print(f"  [{completed}/{n_tasks}] {algo_name} "
                          f"({param_name}={param_val}, s={seed}) {status}{flag}")

            if retry_count > 0:
                print(f"  ↻ 共触发 {retry_count} 次任务重试；失败尝试的日志保存为 "
                      "*.attemptN 以便追溯。")
            if anomaly_count > 0:
                print(f"  ⚠️  本组有 {anomaly_count} 个运行触发 BS 虚拟能量队列高积压提示 "
                      "(详见日志目录)")

    # 解析结果并收集异常；保留失败任务，不填补未观测的数值。
    anomalies = []
    run_rows = []
    for r in raw_results:
        (param_val, algo_name, seed, paoi, e_bs, e_sat, q, failed,
         max_e_queue, final_e_queue, first_frame, log_path, conv_frame,
         failure_reason, scenario_hash, candidate_window_policy,
         fixed_paoi, fixed_e_bs,
         fixed_e_sat, fixed_q, last1000_paoi, last1000_e_bs,
         last1000_e_sat, last1000_q) = r

        row = {
            'sweep_name': sweep_name, 'param_name': param_name, 'param_val': param_val,
            'algo': algo_name, 'algo_display': DISPLAY[algo_name], 'seed': seed,
            'sim_frames': sim_frames, 'scenario_hash': scenario_hash,
            'candidate_window_policy': candidate_window_policy,
            'failed': bool(failed), 'failure_reason': failure_reason,
            'conv_frame': conv_frame, 'log_path': log_path,
            'PAoI': paoi, 'E_BS': e_bs, 'E_LEO': e_sat, 'Q': q,
            'fixed_half_PAoI': fixed_paoi, 'fixed_half_E_BS': fixed_e_bs,
            'fixed_half_E_LEO': fixed_e_sat, 'fixed_half_Q': fixed_q,
            'last1000_PAoI': last1000_paoi, 'last1000_E_BS': last1000_e_bs,
            'last1000_E_LEO': last1000_e_sat, 'last1000_Q': last1000_q,
            'max_e_queue': max_e_queue, 'final_e_queue': final_e_queue,
            'first_anomaly_frame': first_frame,
            'cleaned_out': False, 'clean_reason': '',
        }
        if (algo_name in LEARNING_ALGORITHMS and (not failed)
                and candidate_window_policy == 'adaptive'
                and not (0 < conv_frame < sim_frames * 0.5)):
            row['cleaned_out'] = True
            row['clean_reason'] = 'conv_frame_outside_first_half'
        run_rows.append(row)

        if not failed and not np.isnan(max_e_queue) and max_e_queue > anomaly_threshold:
            anomalies.append({
                'algo': algo_name, 'param': param_val, 'seed': seed,
                'max_e': max_e_queue, 'final_e': final_e_queue,
                'first_frame': first_frame, 'log_path': log_path,
            })

    raw_results_plot, raw_summary = _aggregate_metric_rows(run_rows, algos, param_values, cleaned=False)
    cleaned_results_plot, cleaned_summary = _aggregate_metric_rows(run_rows, algos, param_values, cleaned=True)
    fixed_rows = [dict(row, **{m: row[f'fixed_half_{m}'] for m in METRICS}) for row in run_rows]
    fixed_results_plot, fixed_summary = _aggregate_metric_rows(fixed_rows, algos, param_values)
    paired_summary = _paired_comparisons(fixed_rows, param_values)
    for row in fixed_summary:
        row['view'] = 'fixed_half'
    detail_fields = [
        'sweep_name', 'param_name', 'param_val', 'algo', 'algo_display', 'seed',
        'sim_frames', 'scenario_hash', 'candidate_window_policy',
        'failed', 'failure_reason', 'conv_frame',
        'cleaned_out', 'clean_reason', 'PAoI', 'E_BS', 'E_LEO', 'Q',
        'fixed_half_PAoI', 'fixed_half_E_BS', 'fixed_half_E_LEO', 'fixed_half_Q',
        'last1000_PAoI', 'last1000_E_BS', 'last1000_E_LEO', 'last1000_Q',
        'max_e_queue', 'final_e_queue', 'first_anomaly_frame', 'log_path',
    ]
    summary_fields = list(raw_summary[0].keys()) if raw_summary else []
    _write_csv(os.path.join(results_dir, 'per_seed_metrics.csv'), run_rows, detail_fields)
    _write_csv(os.path.join(results_dir, 'summary_raw.csv'), raw_summary, summary_fields)
    _write_csv(os.path.join(results_dir, 'summary_cleaned.csv'), cleaned_summary, summary_fields)
    _save_json(os.path.join(results_dir, 'summary_raw.json'), raw_summary)
    _save_json(os.path.join(results_dir, 'summary_cleaned.json'), cleaned_summary)
    _write_csv(os.path.join(results_dir, 'summary_fixed_half.csv'), fixed_summary, summary_fields)
    _save_json(os.path.join(results_dir, 'summary_fixed_half.json'), fixed_summary)
    paired_fields = list(paired_summary[0].keys()) if paired_summary else []
    _write_csv(os.path.join(results_dir, 'paired_comparisons.csv'), paired_summary, paired_fields)
    _save_json(os.path.join(results_dir, 'paired_comparisons.json'), paired_summary)

    cleaned_removed = sum(1 for row in run_rows if row['cleaned_out'])
    if cleaned_removed:
        print(f"\n  [数据清洗] cleaned 视图标记剔除 {cleaned_removed} 个 LDA/AC 种子；raw 视图完整保留。")

    _print_anomaly_report(anomalies, sweep_name, param_name, anomaly_threshold)
    print(f"  结果明细: {results_dir}")
    selected = {'fixed_half': fixed_results_plot, 'raw': raw_results_plot,
                'cleaned': cleaned_results_plot}[metric_view]
    plot_sweep_results(param_values, selected, param_name,
                       f'{sweep_name} ({metric_view})', f'{sweep_name}_{metric_view}',
                       metrics_to_plot=['PAoI', 'Q', 'E_BS', 'E_LEO'],
                       output_dir=results_dir)
    return selected


def plot_sweep_results(param_values, results, x_label, title_prefix, filename,
                       metrics_to_plot=None, output_dir='results'):
    if metrics_to_plot is None:
        metrics_to_plot = ['PAoI', 'E_BS', 'E_LEO']
    num_metrics = len(metrics_to_plot)
    fig, axs = plt.subplots(1, num_metrics, figsize=(5 * num_metrics, 4))
    if num_metrics == 1: axs = [axs]

    ylabels = {
        'PAoI': 'Average PAoI [s]', 'E_BS': 'Average BS Energy [J]',
        'E_LEO': 'Average LEO Energy [J]', 'Q': 'Average Data Queue [Mbit]'
    }
    markers = {'LDA1': 'x', 'LDA2': '^', 'COB': 'o', 'MTD': 's'}

    for i, metric in enumerate(metrics_to_plot):
        ax = axs[i]
        for algo_disp, data in results.items():
            y_data = np.array(data[metric], dtype=float)
            unit_scale = 1e6 if metric == 'Q' else 1.0
            y_data = y_data / unit_scale
            failed = np.array(data['failed'])
            valid_mask = ~failed & ~np.isnan(y_data)
            failed_mask = failed | np.isnan(y_data)
            if np.any(valid_mask):
                yerr = np.array(data.get(f'{metric}_ci95', [0] * len(y_data)), dtype=float)
                yerr = yerr / unit_scale
                ax.errorbar(np.array(param_values)[valid_mask], y_data[valid_mask],
                            yerr=yerr[valid_mask],
                            marker=markers.get(algo_disp, 'o'), label=algo_disp,
                            linestyle='-', capsize=3, linewidth=1.6)
            if np.any(failed_mask):
                ax.scatter(np.array(param_values)[failed_mask], [0] * np.sum(failed_mask),
                           marker='X', color='red', s=150, label=f'{algo_disp} (Failed)', zorder=10)
        if "K" in x_label: ax.set_xscale('log')
        ax.set_xlabel(x_label)
        ax.set_ylabel(ylabels[metric])
        ax.grid(True, linestyle='--')
        ax.legend()

    fig.text(0.5, 0.02, '[X] = No usable observations; see failure details',
             ha='center', fontsize=10, style='italic', color='red')
    plt.suptitle(f"{title_prefix}")
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f'{filename}.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"\n  【生成成功】 {title_prefix} 实验组图表已保存至: {save_path}")
    plt.clf()
    plt.close(fig)


EXPERIMENTS = {
    'Exp1_J': ('J', [4, 6, 8, 10, 12, 14]),
    'Exp2_L': ('L_mean', [8e6, 10e6, 12e6, 14e6, 16e6]),
    'Exp3_fUE': ('f_max_UE', [1e8, 2e8, 4e8, 6e8, 8e8]),
    'Exp4_K': ('K_p', [0.001, 0.01, 0.1, 1, 10, 100]),
    'Exp5_UAV': ('use_uav_relay', [0, 1]),
    'Exp6_Bc': ('B_c', [400e6, 500e6, 600e6, 700e6]),
    'Exp7_Bsat': ('B_sat', [700e6, 800e6, 900e6, 1000e6]),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description='LDA parameter sweeps (fresh agents per run)')
    parser.add_argument('--experiments', nargs='+', choices=list(EXPERIMENTS),
                        default=['Exp1_J', 'Exp2_L'])
    parser.add_argument('--seeds', nargs='+', type=int,
                        default=[42, 123, 456, 789, 1000, 2003, 3141, 6283])
    parser.add_argument('--frames', type=int, default=SystemConfig().sim_frames)
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--task-retries', type=int,
                        default=int(os.environ.get('LDA_TASK_RETRIES', '1')),
                        help='extra attempts for a failed task (default 1); '
                             'covers transient GPU/device faults')
    parser.add_argument('--view', choices=['fixed_half', 'raw', 'cleaned'], default='fixed_half',
                        help='fixed_half: primary unfiltered view; others: legacy diagnostics')
    parser.add_argument('--smoke', action='store_true',
                        help='2 BS x 3 UEs, small DNN, 20 frames, 2 seeds, one worker; not thesis results')
    args = parser.parse_args(argv)
    if args.frames < 1 or (args.workers is not None and args.workers < 1):
        parser.error('frames and workers must be positive')
    if args.task_retries < 0:
        parser.error('task-retries must not be negative')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('seeds must be unique')
    cfg = SystemConfig()
    cfg.sim_frames = args.frames
    if args.smoke:
        cfg.I, cfg.J, cfg.hidden_dim = 2, 3, 32
        cfg.batch_size, cfg.memory_capacity, cfg.train_interval = 4, 16, 1
        cfg.sim_frames = 20
        cfg._update_bandwidth_params()
        args.seeds, args.workers = [42, 123], 1
        runs = [('Smoke_K', 'K_p', [cfg.K_p])]
    else:
        runs = [(name, *EXPERIMENTS[name]) for name in args.experiments]
    algorithms = [('LDA', LDAAgent), ('AC', ACAgent), ('COB', COBAgent), ('MTD', MTDAgent)]
    for name, parameter, values in runs:
        run_experiment_sweep(name, parameter, values, algorithms, cfg,
                             n_workers=args.workers, seeds=args.seeds, metric_view=args.view,
                             task_retries=args.task_retries)


# Opt-in frozen continuous platform baseline. Legacy sweep CLI remains unchanged.
_PLATFORM_PROTOCOL_SHA = 'c033dc2921903b62d6fbf17a62b403faa912a74b1ec94ea2fc11d326fea1247e'


def _file_sha(path):
    with open(path, 'rb') as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def platform_config(protocol_path):
    from dataclasses import asdict
    from pathlib import Path
    from core.channels.spaceagent_frame import LdaRadioConfig
    import spaceagentenv

    protocol_path = Path(protocol_path).resolve()
    if _file_sha(protocol_path) != _PLATFORM_PROTOCOL_SHA:
        raise ValueError('frozen protocol hash mismatch')
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    scene = protocol_path.parent / protocol['scene_file']
    root = (Path(__file__).resolve().parent / protocol['snapshot_project_path']).resolve()
    manifest = root / 'SHA256SUMS'
    if _file_sha(scene) != protocol['scene_sha256'] or _file_sha(manifest) != protocol['snapshot_manifest_sha256']:
        raise ValueError('scene or snapshot manifest hash mismatch')
    subprocess.run(['sha256sum', '--check', '--quiet', 'SHA256SUMS'], cwd=root, check=True)
    if not Path(spaceagentenv.__file__).resolve().is_relative_to(root):
        raise ValueError('imported SpaceAgentEnv does not belong to frozen snapshot')
    cfg = SystemConfig()
    cfg.channel_backend, cfg.spaceagent_root, cfg.spaceagent_scenario = 'spaceagent', str(root), str(scene)
    if (cfg.I, cfg.J, cfg.tau, cfg.L_mean, cfg.L_std, cfg.resource_solver, cfg.old_bs_policy) != (
            protocol['I'], protocol['J'], protocol['frame_seconds'], protocol['workload_mean_bits'],
            protocol['workload_std_bits'], protocol['resource_solver'], protocol['old_bs_policy']):
        raise ValueError('default configuration does not match frozen protocol')
    if asdict(LdaRadioConfig.from_system_config(cfg)) != protocol['radio']:
        raise ValueError('radio configuration does not match frozen protocol')
    binding = {'protocol_sha256': _PLATFORM_PROTOCOL_SHA, 'backend': cfg.channel_backend,
               'scene_sha256': protocol['scene_sha256'],
               'snapshot_manifest_sha256': protocol['snapshot_manifest_sha256'],
               'config': _config_snapshot(cfg),
               'source_sha256': {name: _file_sha(Path(__file__).resolve().parent / name)
                                 for name in ('config.py', 'core/env.py', 'main.py',
                                              'core/agents/baselines.py', 'core/agents/lda_agent.py',
                                              'core/channels/spaceagent_frame.py',
                                              'collect_calibration.py', 'run_sweeps.py')}}
    return protocol, cfg, binding


_CALIBRATION_METHOD = 'median of seed medians; active energy; log damping 0.5'


def write_platform_calibration(path, binding, scales, frames, seeds, smoke, protocol, protocol_path):
    expected_protocol, _, expected_binding = platform_config(protocol_path)
    if protocol != expected_protocol or binding != expected_binding:
        raise ValueError('calibration protocol or binding mismatch')
    payload = {'schema_version': 1, 'binding': binding, 'frames': frames, 'seeds': seeds,
               'training': False, 'smoke': smoke, 'method': _CALIBRATION_METHOD,
               'scales': dict(zip(('Q_ref', 'PAoI_ref', 'E_ref'), scales))}
    if len(scales) != 3:
        raise ValueError('invalid calibration scales')
    _validate_platform_calibration(payload, expected_binding, expected_protocol, True)
    with open(path, 'x', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, allow_nan=False, default=_json_default)


def _validate_platform_calibration(data, binding, protocol, allow_smoke):
    if type(data.get('schema_version')) is not int or data['schema_version'] != 1 or data.get('binding') != binding or data.get('training') is not False:
        raise ValueError('calibration binding or training mismatch')
    if data.get('method') != _CALIBRATION_METHOD:
        raise ValueError('calibration method mismatch')
    if type(data.get('smoke')) is not bool:
        raise ValueError('calibration smoke label missing')
    if data['smoke']:
        if not allow_smoke:
            raise ValueError('smoke calibration cannot be used for a non-smoke run')
    frames, seeds = data.get('frames'), data.get('seeds')
    if (type(frames) is not int or not 1 <= frames <= protocol['frames'] or
            not isinstance(seeds, list) or not seeds or
            any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds) or
            len(set(seeds)) != len(seeds) or
            any(seed not in protocol['calibration']['seeds'] for seed in seeds)):
        raise ValueError('invalid calibration sample definition')
    if not data['smoke'] and (frames != protocol['calibration']['frames'] or
          data.get('seeds') != protocol['calibration']['seeds']):
        raise ValueError('calibration sample definition mismatch')
    scales = data.get('scales')
    if not isinstance(scales, dict) or set(scales) != {'Q_ref', 'PAoI_ref', 'E_ref'} or not all(
            type(v) in (int, float) and np.isfinite(v) and v > 0 for v in scales.values()):
        raise ValueError('invalid calibration scales')


def load_platform_calibration(path, binding, protocol, allow_smoke=False):
    with open(path, encoding='utf-8') as handle:
        data = json.load(handle)
    _validate_platform_calibration(data, binding, protocol, allow_smoke)
    return data


def platform_workloads(protocol, seed, calibration=False):
    allowed = protocol['calibration']['seeds'] if calibration else protocol['seeds']
    if type(seed) is not int or seed not in allowed:
        raise ValueError('seed is not in frozen protocol')
    rng = np.random.RandomState(seed)
    shape = (protocol['frames'], protocol['I'], protocol['J'])
    workloads = np.maximum(0, protocol['workload_mean_bits'] +
                           rng.normal(0, protocol['workload_std_bits'], shape))
    expected = protocol['workload_hashes'].get(str(seed))
    if expected is not None and _scenario_hash(workloads) != expected:
        raise ValueError('full workload hash mismatch')
    if expected is None and (not calibration or seed in protocol['seeds']):
        raise ValueError('full workload hash missing')
    return workloads


def platform_pass_mask(cfg, protocol):
    from datetime import timedelta
    from core.env import SAGINEnvironment
    env = SAGINEnvironment(cfg)
    scenario = env._space_scenario
    power = protocol['pass_window']['reference_power_w']
    mask = np.array([env._space_adapter.evaluate_link(
        'uav_leo', scenario['relay_uav_id'], scenario['satellite_id'],
        env._space_start + timedelta(seconds=t * cfg.tau), relay_tx_power_w=power
    )['communication_available'] for t in range(protocol['frames'])], dtype=np.uint8)
    expected = np.zeros(protocol['frames'], dtype=np.uint8)
    for first, last in protocol['pass_window']['intervals_zero_based_inclusive']:
        expected[first:last + 1] = 1
    if (not np.array_equal(mask, expected) or int(mask.sum()) != protocol['pass_window']['count'] or
            hashlib.sha256(mask.tobytes()).hexdigest() != protocol['pass_window']['mask_sha256_uint8']):
        raise ValueError('reference pass mask mismatch')
    return mask


def platform_view(history, mask):
    mask = np.asarray(mask, dtype=bool)
    n = len(mask)
    keys = ('Cost', 'Q_total', 'energy_actual_by_bs', 'uavr_energy',
            'decision_counts_by_bs', 'platform_frames')
    if any(key not in history or len(history[key]) != n for key in keys):
        raise ValueError('incomplete full-resolution history')
    if not mask.any():
        return {'frames': 0, 'weighted_delay_penalty': None, 'queue_bits_per_user': None,
                'bs_energy_j_per_node': None, 'relay_tx_energy_j': None,
                'satellite_transmitting_users': None, 'relay_used_users': None}
    def mean(key):
        values = np.asarray(history[key], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f'non-finite history: {key}')
        return float(values[mask].mean())
    actual_sat = [np.asarray(frame['decision']['satellite_transmission_s'], float) > 0
                  for frame in history['platform_frames']]
    relay = [np.sum(np.asarray(frame['decision']['relay_used'], bool) & actual)
             for frame, actual in zip(history['platform_frames'], actual_sat)]
    return {'frames': int(mask.sum()), 'weighted_delay_penalty': mean('Cost'),
            'queue_bits_per_user': mean('Q_total'), 'bs_energy_j_per_node': mean('energy_actual_by_bs'),
            'relay_tx_energy_j': mean('uavr_energy'),
            'satellite_transmitting_users': float(np.asarray([a.sum() for a in actual_sat])[mask].mean()),
            'relay_used_users': float(np.asarray(relay)[mask].mean())}


def run_platform_baseline(protocol_path, calibration_path, output, frames, seeds, smoke=False):
    from pathlib import Path
    protocol, cfg, binding = platform_config(protocol_path)
    if not 1 <= frames <= protocol['frames'] or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('invalid frames or seeds')
    calibration = load_platform_calibration(calibration_path, binding, protocol, smoke)
    for key, value in calibration['scales'].items():
        setattr(cfg, key, value)
    cfg.calibration_id = 'platform_' + _file_sha(calibration_path)
    cfg.sim_frames = frames
    workloads = {seed: platform_workloads(protocol, seed) for seed in seeds}
    mask = platform_pass_mask(cfg, protocol)
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {'binding': binding, 'config': _config_snapshot(cfg), 'calibration': calibration,
                'calibration_sha256': _file_sha(calibration_path), 'frames': frames, 'seeds': seeds,
                'smoke': smoke, 'pass_mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest(),
                'runtime': {'cuda': _cuda_health_check(), 'git_commit': _git_commit(),
                            'git_worktree_dirty': _git_worktree_dirty()}, 'runs': []}
    algorithms = [('LDA', LDAAgent), ('COB', COBAgent), ('MTD', MTDAgent)]
    for seed in seeds:
        for name, agent in algorithms:
            row = {'seed': seed, 'policy_seed': seed, 'algorithm': name,
                   'workload_sha256': _scenario_hash(workloads[seed]),
                   'prefix_sha256': _scenario_hash(workloads[seed][:frames]), 'error': None}
            try:
                env, _ = run_simulation(copy.deepcopy(cfg), agent, name,
                                        preset_L=workloads[seed][:frames].copy(), seed=seed, policy_seed=seed)
                history = env.history
                from datetime import datetime, timedelta
                start = datetime.fromisoformat(json.loads(Path(cfg.spaceagent_scenario).read_text(encoding='utf-8'))['timestamp'].replace('Z', '+00:00'))
                references = [f['reference_relay_link'] for f in history['platform_frames']]
                if any(datetime.fromisoformat(ref['timestamp'].replace('Z', '+00:00')) != start + timedelta(seconds=t * cfg.tau)
                       or not np.isclose(ref['tx_power_w'], protocol['pass_window']['reference_power_w'])
                       for t, ref in enumerate(references)):
                    raise ValueError('simulation reference timestamp or power mismatch')
                observed = np.array([ref['communication_available'] for ref in references], dtype=np.uint8)
                if not np.array_equal(observed, mask[:frames]):
                    raise ValueError('simulation reference mask mismatch')
                windows = {'continuous_all': np.ones(frames, dtype=bool),
                           'fixed_last_half': np.arange(frames) >= frames // 2,
                           'pass_window': mask[:frames].astype(bool)}
                row['views'] = {key: platform_view(history, view) for key, view in windows.items()}
                row['history_file'] = f'{name}_{seed}.json'
                _save_json(str(directory / row['history_file']), {k: history[k] for k in
                    ('Cost', 'Q_total', 'energy_actual_by_bs', 'uavr_energy',
                     'decision_counts_by_bs', 'platform_frames')})
            except Exception as exc:
                row['error'] = f'{type(exc).__name__}: {exc}'
            manifest['runs'].append(row)
    manifest['paired_differences'] = []
    for seed in seeds:
        rows = {r['algorithm']: r for r in manifest['runs'] if r['seed'] == seed}
        if any(r['error'] for r in rows.values()):
            continue
        for other in ('COB', 'MTD'):
            for view in ('continuous_all', 'fixed_last_half', 'pass_window'):
                left, right = rows['LDA']['views'][view], rows[other]['views'][view]
                manifest['paired_differences'].append({'seed': seed, 'comparison': f'LDA-{other}',
                    'view': view, 'frames': left['frames'], 'differences': {
                        key: (None if left[key] is None else left[key] - right[key])
                        for key in left if key != 'frames'}})
    _save_json(str(directory / 'manifest.json'), manifest)
    if any(row['error'] for row in manifest['runs']):
        raise RuntimeError(f'one or more runs failed; see {directory / "manifest.json"}')
    return manifest


def platform_main(argv):
    parser = argparse.ArgumentParser(description='Frozen continuous platform paired baseline')
    parser.add_argument('--platform-protocol', required=True)
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--frames', type=int, default=4096)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456, 789, 1000, 2003, 3141, 6283])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    run_platform_baseline(args.platform_protocol, args.calibration, args.output, args.frames, args.seeds, args.smoke)


if __name__ == '__main__':
    if '--platform-protocol' in sys.argv[1:]:
        platform_main(sys.argv[1:])
    else:
        main()
