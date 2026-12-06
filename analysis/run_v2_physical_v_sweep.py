"""Path B physical-objective sweep. Run smoke and the formal matrix on the pinned host."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from statistics import fmean
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback
from uuid import uuid4

SOURCE = Path(__file__).resolve().parents[1]
OUTPUT_RELATIVE = Path('results/v2_physical_scaling_20261205/step1_v_pareto_sweep_5seed')
SCHEMA = 'v2-physical-v-sweep-step1-v1'
VALUES = (0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0)
SEEDS = (42, 123, 456, 789, 1000)
LINEAR, NATIVE, CLIMB = 'LDA_G1', 'LDA_trueDPP', 'C_trueDPP_b16'
METHODS = (LINEAR, NATIVE, CLIMB, 'MTD', 'COB')
FRAMES, SMOKE_FRAMES, FORMAL_WORKERS = 512, 3, 12
ENERGY_LIMIT = 180.0
WINDOWS = {'full512': (0, 512), 'second_half': (256, 512)}
DELAY, BACKLOG, ENERGY, VIRTUAL, JAIN = (
    'delay_penalty_s', 'mean_backlog_mbit', 'bs_energy_j_per_bs_frame',
    'bs_virtual_mean_j', 'leo_jain',
)
METRICS = {
    DELAY: 'Delay penalty (s/task)',
    BACKLOG: 'Total backlog (Mbit)',
    ENERGY: 'BS energy (J/station/frame)',
    VIRTUAL: 'Mean BS virtual-energy queue (J)',
    JAIN: 'LEO route-count Jain index (3 BSs)',
}
STYLE = {
    LINEAR: ('#135e92', '--', 'o'),
    NATIVE: ('#135e92', '-', 's'),
    CLIMB: ('#7c3c89', '-', '^'),
    'MTD': ('#007354', '-', 'D'),
    'COB': ('#76522e', '-', 'x'),
}
MATH_ENV = {
    'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
    'NUMEXPR_NUM_THREADS': '1', 'BLIS_NUM_THREADS': '1',
    'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
}
GATE_SCRIPT = Path('scripts/formal_gpu_gate')
GATE_ENV = Path('systemd/formal-gpu.env')


def jobs(stage):
    if stage == 'smoke':
        return tuple((0.1, 42, method) for method in METHODS)
    if stage == 'run':
        return tuple((value, seed, method) for value in VALUES for seed in SEEDS
                     for method in METHODS)
    raise ValueError(f'unknown stage: {stage!r}')


def case_id(value, seed):
    return f'V={value:g}/seed{seed}'


def case_config(value, frames):
    from analysis import scale_3x10_trajectory as base
    from config import SystemConfig

    cfg = SystemConfig()
    if (cfg.I, cfg.J, cfg.L_mean, cfg.L_std, cfg.tau, cfg.E_max_BS, cfg.Q_ref_phys,
            cfg.energy_weight_beta, cfg.channel_backend, cfg.resource_solver,
            cfg.old_bs_policy, cfg.paoi_ablation) != (
            3, 10, 12e6, 3e6, 5.0, ENERGY_LIMIT, 12e6, 1.0,
            'legacy', 'coupled', 'legacy', 'none'):
        raise ValueError('SystemConfig differs from the Path B reference configuration')
    cfg.sim_frames = frames
    cfg.objective_scaling_mode = 'physical'
    cfg.K_p = value
    cfg.dnn_device = 'cuda:0'
    cfg.coordinate_proposal_order = 'sequential'
    setattr(cfg, base.TRAJECTORY_AUDIT_FIELD, base.TRAJECTORY_AUDIT_MIXED)
    return cfg


def policy_config(cfg, method):
    """Bind the method-specific overrides passed to the accepted trajectory."""
    from copy import copy

    cfg = copy(cfg)
    cfg.online_training_enabled = method in (LINEAR, NATIVE)
    cfg.dnn_device = 'cuda:0' if cfg.online_training_enabled else 'cpu'
    cfg.upper_objective_mode = 'true_dpp' if method in (NATIVE, CLIMB) else 'linear'
    if method == CLIMB:
        cfg.eval_budget = 16
    return cfg


def stage_output(stage, project_root, output_root):
    """Keep both stages inside the new experiment tree, even from a candidate checkout."""
    if output_root is not None:
        output_root = Path(os.path.abspath(output_root))
        if output_root.parts[-3:] != OUTPUT_RELATIVE.parts:
            raise ValueError(f'--output-root must end with {OUTPUT_RELATIVE}')
    if project_root is None:
        project_root = output_root.parents[2] if output_root is not None else SOURCE
    project_root = Path(os.path.abspath(project_root))
    if not project_root.is_dir() or project_root.resolve() != project_root:
        raise ValueError(f'project root must be an existing canonical directory: {project_root}')
    if {'results', 'weights'} & set(project_root.parts):
        raise ValueError(f'project root is inside a results or weights tree: {project_root}')
    expected = project_root / OUTPUT_RELATIVE
    if output_root is not None and output_root != expected:
        raise ValueError(f'--output-root must be {expected} for this project root')
    output = expected / 'smoke' if stage == 'smoke' else expected
    if output.resolve() != output:
        raise ValueError(f'symlink in experiment output path: {output}')
    return project_root, output


def source_snapshot():
    from analysis.run_solver_objective_audit import digest

    paths = [SOURCE / name for name in
             ('config.py', 'main.py', 'run_sweeps.py', 'requirements.txt', GATE_SCRIPT, GATE_ENV,
              'tests/test_physical_objective_scaling.py')]
    paths.extend(path for folder in ('core', 'utils', 'analysis')
                 for path in sorted((SOURCE / folder).rglob('*.py')))
    return {str(path.relative_to(SOURCE)): digest(path) for path in paths}


def host_gate(path):
    from analysis.run_scale_3x10_true_dpp import GPU_UUID, require_gpu

    # This checked-in env file contains literal systemd assignments.
    config = dict(line.split('=', 1) for line in (SOURCE / GATE_ENV).read_text().splitlines()
                  if line.strip() and not line.lstrip().startswith('#'))
    if (config.get('LDA_EXPECTED_GPU_UUID'), config.get('CUDA_VISIBLE_DEVICES')) != (
            GPU_UUID, GPU_UUID):
        raise ValueError('formal-gpu.env does not pin the prescribed RTX 4090 UUID')
    os.environ.update(config)
    os.environ.pop('NVIDIA_SMI_BIN', None)
    with path.open('x', encoding='utf-8') as log:
        completed = subprocess.run([str(SOURCE / GATE_SCRIPT)], cwd=SOURCE, stdout=log,
                                   stderr=subprocess.STDOUT, check=False)
        log.flush()
        os.fsync(log.fileno())
    if completed.returncode != 0:
        raise RuntimeError(f'formal_gpu_gate exited {completed.returncode}; see {path}')
    if Path(sys.executable).resolve() != Path(config['PYTHON_BIN']).resolve():
        raise RuntimeError(f'run the sweep with PYTHON_BIN from {GATE_ENV}')
    hardware, gate = require_gpu(path)
    return hardware, gate


def prepare_case(cfg, seed, frames):
    from analysis import run_formal_parametric_sweeps as sweep
    from analysis.run_search_ablation import build_exogenous_tape, exogenous_hash

    canonical = sweep.reference(cfg, FRAMES, seed)
    if len(canonical) != FRAMES:
        raise ValueError(f'incomplete canonical input list for seed {seed}')
    hashes = canonical[:frames]
    workloads = sweep.legacy_workloads(cfg, frames, seed)
    tape = build_exogenous_tape(cfg, frames, seed)
    for frame, (work, entry, expected) in enumerate(zip(workloads, tape, hashes, strict=True)):
        if exogenous_hash(work, entry['R_bs'], entry['R_sat'], entry['T_prop']) != expected:
            raise ValueError(f'frozen replay differs from canonical input at seed {seed}, frame {frame}')
    return canonical, hashes, workloads, tape


def execute_job(output, attempt, identity, job, cfg, workloads, tape, reference_sha256):
    from analysis import run_formal_3x10_unified_5seed as unified
    from analysis import scale_3x10_trajectory as base
    from analysis.run_exp4_kp_pareto_ablation import get_receipt

    value, seed, method = job
    path = attempt / 'chunks' / case_id(value, seed) / f'{method}.json'
    begun = time.perf_counter()
    try:
        rows = base.execute_trajectory('legacy', seed, method, cfg, workloads,
                                       legacy_tape=tape, coordinate_proposal_order='sequential')
        unified.write_sealed(path, {
            'schema': SCHEMA, 'identity_sha256': identity, 'job': list(job),
            'reference_sha256': reference_sha256,
            'elapsed_seconds': time.perf_counter() - begun, 'records': rows,
        })
        return get_receipt(output, path)
    except Exception:
        path.with_suffix('.error.log').write_text(traceback.format_exc(), encoding='utf-8')
        raise


def validate_job(job, cfg, rows, hashes):
    import numpy as np

    from analysis import run_formal_parametric_sweeps as sweep
    from analysis.run_exp4_kp_pareto_ablation import nonnegative
    from utils.lyapunov import lyapunov_drift_from_states
    from utils.objective import objective_coefficients

    value, seed, method = job
    if (cfg.objective_scaling_mode, cfg.K_p) != ('physical', value):
        raise ValueError(f'incorrect audit coefficients for {job}')
    if method == NATIVE:
        sweep._validate_rows(('legacy', seed, method), rows, hashes, None, 'mixed')
    else:
        sweep.validate_frames(('physical_V', value, seed, method), cfg, rows, hashes, None,
                              audit='mixed')
    weights = objective_coefficients(cfg)
    shape = (cfg.I, cfg.J)
    before = (np.zeros(shape), np.zeros(shape), np.zeros(cfg.I))
    true_dpp = method in (NATIVE, CLIMB)
    native = method in (LINEAR, NATIVE)
    true_frames = []
    raw_inputs = []
    masks_seen = []
    threshold = max(4 * cfg.batch_size, cfg.memory_capacity // 4)
    for index, row in enumerate(rows):
        where = (*job, index)
        workload = nonnegative(row['workload_bits'], shape, where, 'workload')
        for name in ('R_bs_bps', 'R_sat_bps', 'T_prop_s'):
            nonnegative(row['channels'][name], shape, where, name)
        action = row['action']
        b = nonnegative(action['b'], shape, where, 'offload action')
        local = nonnegative(action['l'], shape, where, 'local action')
        leo = (local == 0) & (b == 0)
        if (np.any((b != 0) & (b != 1))
                or not np.array_equal(local, sweep.local_decisions(cfg, workload))
                or row['leo_users_by_bs'] != leo.sum(axis=1).tolist()
                or row['leo_users'] != int(leo.sum()) or row['local_users'] != int(local.sum())):
            raise ValueError(f'invalid action routes or counters: {where}')

        f_bs, f_sat = (nonnegative(action[name], shape, where, name) for name in ('f_bs', 'f_sat'))
        sat_hz = row['sat_node_frequency_hz']
        energy = nonnegative(row['bs_node_energy_j'], (cfg.I,), where, 'BS energy')
        nonnegative(row['bs_old_node_frequency_hz'], (cfg.I,), where, 'old BS frequency')
        nonnegative(row['sat_node_energy_j'], (len(sat_hz),), where, 'satellite energy')
        if (not sat_hz or f_sat.sum() != sat_hz[-1]
                or not np.array_equal(f_bs.sum(axis=1), row['bs_node_frequency_hz'])
                or np.any(f_bs[leo | (local == 1)]) or np.any(f_sat[~leo])):
            raise ValueError(f'allocation differs from physical ledger: {where}')
        for name in ('physical_raw_excess', 'physical_violations'):
            if set(row[name]) != {'bs_frequency', 'sat_frequency', 'sat_energy'} or any(
                    row[name].values()):
                raise ValueError(f'invalid {name}: {where}')
        if any(row.get('solver_rounding_corrections', {}).values()):
            raise ValueError(f'solver rounding correction used: {where}')
        after = tuple(nonnegative(row['after'][name], dims, where, name) for name, dims in
                      (('Q_bs_bits', shape), ('Q_sat_bits', shape), ('E_BS_j', (cfg.I,))))
        if (float(np.sum(after[0] + after[1]) / 1e6) != row['backlog_total_mbit']
                or row['bs_virtual_queue_j'] != row['after']['E_BS_j']
                or not np.array_equal(after[2], np.maximum(0., before[2] + energy - cfg.E_max_BS))):
            raise ValueError(f'committed backlog or energy queue differs from ledger: {where}')

        updates = row['online_updates_by_bs']
        count = row['candidate_count']
        if (row['policy_seed'] != seed or type(count) is not int or count < 1
                or len(updates) != cfg.I
                or any(type(n) is not int or n not in (0, 1) for n in updates)
                or sum(updates) != row['online_updates']):
            raise ValueError(f'invalid candidate or online training counters: {where}')
        scheduled = native and index + 1 >= threshold and index % cfg.train_interval == 0
        masks_seen.append(np.any(local == 0, axis=1))
        if not scheduled and any(updates):
            raise ValueError(f'update outside native online training schedule: {where}')
        if scheduled:
            # A step is mandatory when no full batch can consist of empty masks.
            empty_masks = np.count_nonzero(~np.asarray(masks_seen[-cfg.memory_capacity:]), axis=0)
            if np.any((empty_masks < cfg.batch_size) & (np.asarray(updates) != 1)):
                raise ValueError(f'missing scheduled native training update: {where}')
        if native and count > cfg.coordinate_search_rounds * (1 + 2 * int((local == 0).sum())) + 2:
            raise ValueError(f'native coordinate search bound exceeded: {where}')

        expected_mode = 'true_dpp' if true_dpp else 'linear'
        if row['upper_objective_mode'] != expected_mode or not math.isfinite(row['G1']):
            raise ValueError(f'objective mode or linear score mismatch: {where}')
        if true_dpp:
            drift = lyapunov_drift_from_states(
                *before, *after, queue_weight=weights['queue'], energy_weight=weights['energy'])
            penalty = weights['paoi'] * (row['cost_mean_seconds'] * (cfg.I * cfg.J))
            posterior = drift + penalty
            analytic = row['true_dpp_analytic']
            signed = analytic - posterior
            if (not math.isfinite(analytic) or row['active_score'] != analytic
                    or row['true_dpp_posterior'] != posterior
                    or row['true_dpp_signed_error'] != signed or row['true_dpp_abs_error'] != abs(signed)):
                raise ValueError(f'true DPP score differs from committed trajectory: {where}')
            error = sweep.validate_true_dpp_witness(row, analytic, posterior, where,
                                                   expected_replayed_drift=drift,
                                                   expected_replayed_penalty=penalty)
            witness = row['true_dpp_operation_roundoff']
            if witness['analytic_drift'] + witness['analytic_penalty'] != analytic:
                raise ValueError(f'true DPP analytic operands differ from active score: {where}')
            true_frames.append((error, max(d / n for d, n in
                                           zip(witness['state_drift'], witness['state_limits'])),
                                witness['bound'], witness['mixed_tolerance']))
        elif row['active_score'] != row['G1']:
            raise ValueError(f'active linear score mismatch: {where}')
        before = after
        raw_inputs.append(row['exogenous_hash'])

    from analysis.run_scale_3x10_true_dpp import checksum

    initial = rows[0].get('initial_parameter_sha256')
    if native and (not isinstance(initial, str) or len(initial) != 64
                   or any(ch not in '0123456789abcdef' for ch in initial)):
        raise ValueError(f'missing native cold-start parameter hash: {job}')
    return {
        'frames': len(rows),
        'compute_device': rows[0]['compute_device'],
        'initial_parameter_sha256': initial,
        'verified_input_list_sha256': checksum(raw_inputs),
        'max_raw_excess': {key: max(row['physical_raw_excess'][key] for row in rows)
                           for key in rows[0]['physical_raw_excess']},
        'correction_fields_logged': sum('solver_rounding_corrections' in row for row in rows),
        'online_updates': sum(row['online_updates'] for row in rows),
        'online_update_frames': sum(row['online_update_frame'] for row in rows),
        'min_candidate_count': min(row['candidate_count'] for row in rows),
        'max_candidate_count': max(row['candidate_count'] for row in rows),
        'true_dpp_frames': len(true_frames),
        'max_true_dpp_abs_error': max((err for err, _, _, _ in true_frames), default=None),
        'max_state_fraction_of_ulp_limit': max((fraction for _, fraction, _, _ in true_frames),
                                              default=None),
        'max_error_fraction_of_roundoff_bound': max(
            (err / bound if bound else 0. for err, _, bound, _ in true_frames), default=None),
        'max_error_fraction_of_mixed_limit': max(
            (err / limit for err, _, _, limit in true_frames), default=None),
    }


def measure_windows(rows, workers):
    from analysis.run_exp4_kp_pareto_ablation import measure

    result = measure(rows, workers)
    for window, (start, stop) in WINDOWS.items():
        opening = rows[start - 1]['after']['E_BS_j'] if start else [0.] * 3
        final = rows[stop - 1]['after']['E_BS_j']
        result[window]['virtual_queue_change_j'] = fmean(b - a for a, b in zip(opening, final))
        result[window]['virtual_queue_max_final_j'] = max(final)
    return result


def statistics(observations):
    from analysis.formal_parametric_sweep_report import paired_interval, seed_interval

    summary, pairs = [], []
    for value in VALUES:
        for window, (start, stop) in WINDOWS.items():
            for metric in METRICS:
                common = {'V': value, 'window': window, 'frame_start': start,
                          'frame_stop_exclusive': stop, 'metric': metric}
                samples = {
                    method: {seed: observations[value, seed, method][window][metric]
                             for seed in SEEDS}
                    for method in METHODS
                }
                for method, by_seed in samples.items():
                    summary.append(dict(common, method=method, **seed_interval(by_seed, SEEDS)))
                pairs.append(dict(
                    common, method_a=NATIVE, method_b=LINEAR,
                    **paired_interval(samples[NATIVE], samples[LINEAR], SEEDS,
                                      higher_better=metric == JAIN)))
    return summary, pairs


def native_options(summary, observations):
    lookup = {(r['window'], r['V'], r['metric']): r for r in summary if r['method'] == NATIVE}
    result = {}
    for window in WINDOWS:
        points = []
        for value in VALUES:
            delay, backlog, energy, virtual = (
                lookup[window, value, key] for key in (DELAY, BACKLOG, ENERGY, VIRTUAL))
            means = (delay['mean'], backlog['mean'], energy['mean'])
            changes = {str(seed): observations[value, seed, NATIVE][window]['virtual_queue_change_j']
                       for seed in SEEDS}
            end_max = {str(seed): observations[value, seed, NATIVE][window]['virtual_queue_max_final_j']
                       for seed in SEEDS}
            energy_by_seed = {str(seed): energy[f'seed_{seed}'] for seed in SEEDS}
            finite = all(v is not None and math.isfinite(v) for v in energy_by_seed.values())
            mean_energy = energy['mean']
            feasible = bool(finite and energy['n'] == len(SEEDS) and mean_energy is not None
                            and math.isfinite(mean_energy) and mean_energy <= ENERGY_LIMIT)
            if feasible and not all(v is not None and math.isfinite(v) for v in means):
                raise ValueError(f'feasible point has incomplete delay/backlog measurements: {window}, {value}')
            points.append({
                'V': value, DELAY: means[0], BACKLOG: means[1], ENERGY: means[2],
                'energy_ci95': [energy['ci95_low'], energy['ci95_high']],
                'energy_by_seed': energy_by_seed,
                'seeds_at_or_below_budget': sum(v is not None and math.isfinite(v) and v <= ENERGY_LIMIT
                                               for v in energy_by_seed.values()),
                'observed_feasible': feasible, VIRTUAL: virtual['mean'],
                'virtual_queue_change_j_by_seed': changes, 'virtual_queue_max_final_j_by_seed': end_max,
                'seeds_with_positive_queue_change': sum(change > 0 for change in changes.values()),
            })
        feasible_points = [p for p in points if p['observed_feasible']]
        for point in points:
            xyz = [point[name] for name in (DELAY, BACKLOG, ENERGY)]
            point['nondominated_among_feasible'] = point['observed_feasible'] and not any(
                all(other[name] <= target for name, target in zip((DELAY, BACKLOG, ENERGY), xyz))
                and any(other[name] < target for name, target in zip((DELAY, BACKLOG, ENERGY), xyz))
                for other in feasible_points)
        result[window] = points
    return result


def select_v(options):
    front = [point for point in options['second_half'] if point['nondominated_among_feasible']]
    selected = min(front, key=lambda p: (p[DELAY], p[BACKLOG], p[ENERGY], p['V']), default=None)
    if selected is None:
        return None
    full = next(p for p in options['full512'] if p['V'] == selected['V'])
    return {'V': selected['V'], 'second_half': selected, 'full512': full}


def plot_window(output, summary, window):
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    from analysis.run_exp4_kp_pareto_ablation import pareto_frontier, save_figure

    rows = {(r['method'], r['V'], r['metric']): r for r in summary if r['window'] == window}

    def means(method, metric):
        return [rows[method, value, metric]['mean'] for value in VALUES]

    def draw(ax, method, xs, ys, *, line=None):
        color, style, marker = STYLE[method]
        ax.plot(xs, ys, color=color, linestyle=line or style, marker=marker,
                markersize=5, linewidth=1.5, label=method)

    with rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42}):
        for metric, filename in ((DELAY, 'pareto_delay_vs_energy'),
                                 (BACKLOG, 'pareto_backlog_vs_energy')):
            fig = Figure(figsize=(13, 7), layout='constrained')
            FigureCanvasAgg(fig)
            ax = fig.subplots()
            ax.axvline(ENERGY_LIMIT, color='#bb2929', linestyle='--', label='180 J budget')
            labels = []
            for method in METHODS:
                xs, ys = means(method, ENERGY), means(method, metric)
                draw(ax, method, xs, ys, line='none')
                color, style, _ = STYLE[method]
                x_front, y_front = zip(*pareto_frontier(xs, ys))
                ax.plot(x_front, y_front, color=color, linestyle=style, marker='o',
                        markerfacecolor='none', markersize=9, linewidth=1.7)
                labels.extend((x, y, v, color) for x, y, v in zip(xs, ys, VALUES, strict=True))
            ax.margins(x=0.13, y=0.16)
            ax.set(xlabel=METRICS[ENERGY], ylabel=METRICS[metric],
                   title=f'Path B · {window} · Five-seed means (point labels show V)')
            ax.grid(alpha=0.2)
            handles = [ax.get_legend_handles_labels()[0][0]]
            handles.extend(Line2D([], [], color=color, linestyle=style, marker=marker, label=method)
                           for method, (color, style, marker) in STYLE.items())
            handles.append(Line2D([], [], color='#333333', marker='o', markerfacecolor='none',
                                  label='Sampled per-method frontier'))
            ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.02, 1), frameon=False)
            fig.draw_without_rendering()
            renderer = fig.canvas.get_renderer()
            occupied = []
            for x, y, value, color in labels:
                annotation = ax.annotate(f'{value:g}', (x, y), fontsize=8, color=color,
                                         ha='center', va='center', textcoords='offset points',
                                         xytext=(0, 0), zorder=5)
                for radius in (9, 18, 27, 36, 45, 54, 63):
                    for dx, dy in ((1, 1), (-1, -1), (-1, 1), (1, -1),
                                   (0, 1), (0, -1), (1, 0), (-1, 0)):
                        annotation.set_position((radius * dx, radius * dy))
                        box = annotation.get_window_extent(renderer).expanded(1.17, 1.22)
                        if not any(box.overlaps(other) for other in occupied):
                            break
                    else:
                        continue
                    break
                occupied.append(box)
                if radius > 9:
                    ax.annotate('', (x, y), xytext=annotation.get_position(),
                                textcoords='offset points', arrowprops={
                                    'arrowstyle': '-', 'color': color, 'alpha': .45,
                                    'linewidth': .55, 'shrinkA': 5, 'shrinkB': 2})
            save_figure(fig, output, f'{filename}_{window}')

        fig = Figure(figsize=(14, 8), layout='constrained')
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 3)
        for ax, (metric, label) in zip(axes.flat, METRICS.items()):
            ax.set_xscale('log')
            ax.set_xticks(VALUES, [f'{value:g}' for value in VALUES])
            ax.set(xlabel='V', ylabel=label)
            ax.grid(axis='y', alpha=0.2)
            if metric == ENERGY:
                ax.axhline(ENERGY_LIMIT, color='#bb2929', linestyle='--', linewidth=1)
            for method in METHODS:
                draw(ax, method, VALUES, means(method, metric))
                interval = [(value, r['mean'], r['half_width']) for value in VALUES
                            if (r := rows[method, value, metric])['half_width'] is not None]
                if interval:
                    xs, ys, errors = zip(*interval)
                    ax.errorbar(xs, ys, yerr=errors, fmt='none', color=STYLE[method][0],
                                capsize=2, linewidth=.8, alpha=.65)
        axes.flat[-1].set_axis_off()
        handles, labels = axes.flat[0].get_legend_handles_labels()
        axes.flat[-1].legend(handles, labels, loc='center', frameon=False, fontsize=11,
                             title='COB has no LEO routes (Jain undefined)')
        fig.suptitle(f'Path B · {window} · Pointwise 95% Student-t intervals across seeds')
        save_figure(fig, output, f'v_sweep_curves_{window}')


def render_report(summary, pairs, options, selected, manifest):
    def number(x):
        return 'undefined' if x is None else f'{x:.6g}'

    gate = manifest['gates']
    identity = manifest['identity']
    gpu = identity['hardware']
    software = identity['software']
    host_receipt = gate['host_gpu']['receipt']
    lines = [
        '# Path B physical objective V sweep', '',
        f"Verified {gate['sealed_chunks']} sealed chunks and {gate['validated_frames']} frames. "
        f"Maximum raw physical excess by bound was {gate['max_raw_excess']}. "
        f"Maximum true DPP absolute error was {gate['max_true_dpp_abs_error']:.6g}. "
        f"The largest fractions of the state ULP limit, operation envelope and mixed tolerance "
        f"were {gate['max_state_fraction_of_ulp_limit']:.6g}, "
        f"{gate['max_error_fraction_of_roundoff_bound']:.6g} and "
        f"{gate['max_error_fraction_of_mixed_limit']:.6g}, respectively.",
        '',
        f"Explicit rounding-correction ledgers were present in {gate['correction_fields_logged']} frames. "
        'All logged corrections were zero and raw limits were audited on every frame.',
        '',
        'Both native LDA methods use sequential coordinate proposals, cold-start actors and the '
        'same online update schedule. Only their upper score mode differs. The true DPP climb '
        'uses a 16-candidate budget. MTD uses the historical two-per-station route rule and COB '
        'uses no satellite routes. Native LDA actors ran on the pinned RTX 4090. The resource '
        'solvers and three actor-free policies ran on CPU.',
        '',
        'The canonical workload and channel hashes were independently derived in each V/seed '
        'case. Each trajectory used a frozen legacy tape and its raw inputs were checked against '
        'the canonical list. The reference lists also matched across V within each seed.',
        '',
        f"The host GPU gate returned {gate['host_gpu']['status']} for {gpu['name']} "
        f"(`{gpu['uuid']}`, CUDA {gpu['cuda_version']}). "
        f"The log is `{host_receipt['path']}` with SHA-256 `{host_receipt['sha256']}`.",
        '',
        f"The checkout was `{identity['source_root']}` at "
        f"`{identity['source_head'] or 'HEAD unavailable'}`. Results were written to "
        f"`{identity['output_root']}`. Python {software['python'].split()[0]}, NumPy "
        f"{software['numpy']}, SciPy {software['scipy']}, PyTorch {software['torch']} and "
        f"Matplotlib {software['matplotlib']} were used with {identity['workers']} workers.",
        '',
        f"All trajectories used {identity['frames_per_chunk']} legacy frames, 3 BSs, "
        '10 users per BS, a 5 s frame, coupled KKT and legacy old-BS service. The physical '
        'queue reference was 12 Mbit and beta was 1. The workload, channel and policy seeds '
        f"were {', '.join(map(str, SEEDS))}. Source hashes, per-V coefficients, exact configs, "
        'canonical input list seals and every trajectory receipt are in the completion manifest. '
        '[Manifest](manifest.json)',
        '', '| Source | SHA-256 |', '|:---|:---|',
    ]
    for path in ('config.py', 'utils/objective.py', 'analysis/run_v2_physical_v_sweep.py',
                 'analysis/scale_3x10_trajectory.py', 'scripts/formal_gpu_gate'):
        lines.append(f"| `{path}` | `{identity['source_sha256'][path]}` |")
    lines += [
        '', '| Method | Audited trajectories | Candidates per frame (min–max) | Online updates |',
        '|:---|---:|:---|---:|',
    ]
    for method in METHODS:
        measured = [entry for entry in manifest['chunks'] if entry['job'][2] == method]
        lo = min(entry['min_candidate_count'] for entry in measured)
        hi = max(entry['max_candidate_count'] for entry in measured)
        updates = sum(entry['online_updates'] for entry in measured)
        lines.append(f'| {method} | {len(measured)} | {lo}–{hi} | {updates} |')
    lines += [
        '',
        'Each window uses the logged delay penalty per task, total backlog after the frame, '
        'real BS energy per station per frame and the mean BS virtual-energy queue after the '
        'frame. Jain is calculated per seed from the three summed station LEO route counts. '
        'No LEO routes makes Jain undefined. The CSVs contain the individual seed data, sample '
        'SDs, pointwise 95% Student-t intervals, and paired native true DPP minus G1 differences.',
        '', '## Future native LDA true DPP baseline', '',
    ]
    if selected is None:
        lines.append('No measured V met the second-half five-seed mean energy budget of 180 J per station per frame.')
    else:
        late, full = selected['second_half'], selected['full512']
        lines.append(
            f"Recommend V = {selected['V']:g}. Its second-half mean delay was {number(late[DELAY])} s/task "
            f"with {number(late[BACKLOG])} Mbit backlog. It measured {number(late[ENERGY])} J in the "
            f"second half and {number(full[ENERGY])} J over all 512 frames per station per frame. "
            f"The counts of seeds at or below 180 J were {late['seeds_at_or_below_budget']}/5 and "
            f"{full['seeds_at_or_below_budget']}/5, respectively. The tables give the energy intervals "
            'and virtual-queue diagnostics for both windows.')
    lines += [
        '',
        'The rule uses the finite second-half five-seed mean energy at or below 180 J. It '
        'filters the measured feasible native true DPP points to the delay–backlog–energy '
        'nondominated set, then minimizes delay, backlog, energy and V in that order.',
        '',
        'The budget is assessed from window averages across seeds and stations. The sample '
        'covers five seeds, a discrete V grid and a 512-frame horizon. Finite-window observations '
        'provide empirical feasibility and theoretical steady-state feasibility requires longer '
        'or separate evidence. Positive late queue growth and large queue magnitudes can be '
        'seen in the per-seed diagnostics and are relevant even when the mean energy is feasible.',
    ]
    lookup = {(r['window'], r['V'], r['method'], r['metric']): r['mean'] for r in summary}
    for window, (start, stop) in WINDOWS.items():
        lines += [
            '', f'## {window} [{start}, {stop})', '',
            '| V | Method | Delay (s/task) | Backlog (Mbit) | Energy (J/station/frame) | Virtual queue (J) | Jain |',
            '|---:|:---|---:|---:|---:|---:|---:|',
        ]
        for value in VALUES:
            for method in METHODS:
                values = [number(lookup[window, value, method, metric]) for metric in METRICS]
                lines.append(f"| {value:g} | {method} | {' | '.join(values)} |")
        lines += [
            '', 'Native true DPP energy feasibility and sensitivity by V. Queue change uses the '
            'mean across stations at the final boundary minus the mean at the opening boundary. '
            'The final maximum is across stations and seeds.', '',
            '| V | Feasible | Feasible frontier | Energy 95% CI | Seeds ≤180 J | Mean queue (J) | '
            'Seeds with positive queue change | Mean queue change (J) | Max final queue (J) |',
            '|---:|:---|:---|:---|---:|---:|---:|---:|---:|',
        ]
        for point in options[window]:
            lo, hi = map(number, point['energy_ci95'])
            queue_change = fmean(point['virtual_queue_change_j_by_seed'].values())
            end = max(point['virtual_queue_max_final_j_by_seed'].values())
            lines.append(
                f"| {point['V']:g} | {'yes' if point['observed_feasible'] else 'no'} | "
                f"{'yes' if point['nondominated_among_feasible'] else 'no'} | [{lo}, {hi}] | "
                f"{point['seeds_at_or_below_budget']}/5 | {number(point[VIRTUAL])} | "
                f"{point['seeds_with_positive_queue_change']}/5 | {number(queue_change)} | {number(end)} |")
        lines += ['', 'Paired native true DPP delay differences (true DPP minus G1).', '',
                  '| V | Mean (s/task) | 95% CI | Wins / ties / losses / undefined |',
                  '|---:|---:|:---|:---|']
        for row in pairs:
            if row['window'] == window and row['metric'] == DELAY:
                lines.append(
                    f"| {row['V']:g} | {number(row['mean'])} | "
                    f"[{number(row['ci95_low'])}, {number(row['ci95_high'])}] | "
                    f"{row['wins']} / {row['ties']} / {row['losses']} / {row['undefined_pairs']} |")
    return '\n'.join(lines) + '\n'


def checked_chunk(output, attempt, job, receipt, identity_sha256, reference_sha256):
    from analysis import run_formal_3x10_unified_5seed as unified
    from analysis.run_exp4_kp_pareto_ablation import check_receipt

    value, seed, method = job
    expected = attempt / 'chunks' / case_id(value, seed) / f'{method}.json'
    if receipt['path'] != str(expected.relative_to(output)):
        raise ValueError(f'chunk receipt has the wrong path for {job}: {receipt}')
    payload = unified.read_sealed(check_receipt(output, receipt))
    if (payload['schema'], payload['identity_sha256'], payload['job'],
            payload['reference_sha256']) != (SCHEMA, identity_sha256, list(job), reference_sha256):
        raise ValueError(f'chunk identity or reference mismatch: {job}')
    elapsed = payload['elapsed_seconds']
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f'invalid elapsed time: {job}')
    return payload['records'], elapsed


def publish(output, attempt, manifest, observations):
    from analysis.run_exp4_kp_pareto_ablation import get_receipt, write_target
    from analysis.run_solver_objective_audit import atomic_bytes, atomic_json, write_csv

    stage = manifest['identity']['stage']
    staging = attempt / 'publication'
    staging.mkdir()
    files = ['report.md']
    if stage == 'run':
        summary, pairs = statistics(observations)
        if (len(summary), len(pairs)) != (350, 70):
            raise ValueError('formal statistics do not cover the exact windows and matrix')
        options = native_options(summary, observations)
        selected = select_v(options)
        manifest['teacher_baseline_V_selection'] = {'selected': selected, 'options': options}
        write_csv(staging / 'summary.csv', summary)
        write_csv(staging / 'pair_differences.csv', pairs)
        report = render_report(summary, pairs, options, selected, manifest)
        files += ['summary.csv', 'pair_differences.csv']
        for window in WINDOWS:
            plot_window(staging, summary, window)
            files.extend(f'{figure}_{window}.{ext}'
                         for figure in ('pareto_delay_vs_energy', 'pareto_backlog_vs_energy',
                                        'v_sweep_curves') for ext in ('png', 'pdf'))
    else:
        gates = manifest['gates']
        report = (
            '# Path B pinned-host smoke\n\n'
            f"Verified {gates['sealed_chunks']} methods at V = 0.1, seed 42, for "
            f"{SMOKE_FRAMES} frames each. Both native LDA agents used the sequential proposal "
            "order on the pinned RTX 4090. C, MTD and COB used CPU.\n\n"
            f"Maximum true DPP absolute error was {gates['max_true_dpp_abs_error']:.6g}. "
            f"Maximum raw physical excess by limit was {gates['max_raw_excess']}. "
            "The manifest records the gate receipt, input list seals and per-trajectory audits.\n")
    atomic_bytes(staging / 'report.md', report.encode('utf-8'))
    artifacts = []
    for name in files:
        target = write_target(output, output / name)
        atomic_bytes(target, (staging / name).read_bytes())
        published = get_receipt(output, target)
        staged = get_receipt(staging, staging / name)
        if (published['sha256'], published['bytes']) != (staged['sha256'], staged['bytes']):
            raise ValueError(f'publication differs from staged artifact: {name}')
        artifacts.append(published)
    manifest['artifacts'] = artifacts
    atomic_json(write_target(output, output / 'manifest.json'), manifest)


def run_attempt(stage, project_root, output, workers, matrix, attempt):
    import matplotlib

    from analysis import run_formal_3x10_unified_5seed as unified
    from analysis.run_exp4_kp_pareto_ablation import check_receipt, get_receipt
    from analysis.run_scale_3x10_pretrained_dnn import run_tasks
    from analysis.run_scale_3x10_true_dpp import checksum, physical_cores
    from analysis.run_solver_objective_audit import atomic_json, software_identity
    from utils.objective import objective_coefficients

    status_path = attempt / 'status.json'
    status = {'stage': stage, 'status': 'running', 'phase': 'host_gpu_gate',
              'expected_chunks': len(matrix), 'sealed_chunks': 0, 'validated_chunks': 0}
    atomic_json(status_path, status)
    try:
        frames = SMOKE_FRAMES if stage == 'smoke' else FRAMES
        gate_path = attempt / 'formal_gpu_gate.log'
        hardware, gate = host_gate(gate_path)
        gate_receipt = get_receipt(output, gate_path)
        if gate['sha256'] != gate_receipt['sha256']:
            raise ValueError('host gate receipt changed before binding')
        cores = physical_cores()
        if len(cores) < workers:
            raise ValueError(f'{workers} distinct physical CPU cores required, found {len(cores)}')
        software = {**software_identity(), 'matplotlib': matplotlib.__version__}
        sources = source_snapshot()
        commit = subprocess.run(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'],
                                capture_output=True, text=True, check=False)
        configs = {value: case_config(value, frames) for value in dict.fromkeys(job[0] for job in matrix)}
        identity = {
            'schema': SCHEMA, 'stage': stage, 'source_root': str(SOURCE),
            'project_root': str(project_root), 'output_root': str(output),
            'source_head': commit.stdout.strip() if commit.returncode == 0 else None,
            'source_sha256': sources, 'software': software, 'hardware': hardware,
            'gate_env': {key: os.environ[key] for key in
                         ('CUDA_VISIBLE_DEVICES', 'LDA_EXPECTED_GPU_UUID', 'PYTHON_BIN')},
            'math_env': {key: os.environ[key] for key in MATH_ENV},
            'frames_per_chunk': frames, 'workers': workers,
            'worker_core_affinity': cores[:workers] if workers > 1 else [],
            'seed_policy': 'Same seed for canonical workloads, legacy channels and native policy RNGs.',
            'jobs': [list(job) for job in matrix], 'windows': WINDOWS if stage == 'run' else {},
            'config_by_V': {f'{v:g}': vars(cfg) for v, cfg in configs.items()},
            'coefficients_by_V': {f'{v:g}': objective_coefficients(cfg) for v, cfg in configs.items()},
            'methods': {method: {
                'config': vars(policy_config(configs[matrix[0][0]], method)),
                'config_V_override': 'K_p is set to the job V.',
                'checkpoint': None,
                'optimizer_device': 'cpu',
                **({'k_sat_per_station': 2} if method == 'MTD' else {}),
                **({'k_sat_per_station': 0} if method == 'COB' else {}),
            } for method in METHODS},
            'reference_derivation': {
                'canonical': 'sweep.reference(cfg, 512, seed), generated independently per V/seed',
                'replay': 'legacy_workloads and build_exogenous_tape (first 3 frames in smoke)',
                'row_digest': 'hash_inputs over raw workload, BS/satellite rates and propagation time',
                'list_digest': 'checksum(list_of_ordered_frame_hashes)',
            },
            'true_dpp_audit': {'state': 'accepted component-wise ULP bounds',
                               'error': 'operation roundoff and max(1e-12, 1e-12 * scale)'},
        }
        identity_sha256 = checksum(identity)
        status.update(phase='prepare_references', identity_sha256=identity_sha256,
                      host_gate=gate_receipt)
        atomic_json(status_path, status)
        identity_path = attempt / 'identity.json'
        unified.write_sealed(identity_path, identity)
        identity_receipt = get_receipt(output, identity_path)
        references, same_seed, tasks = {}, {}, {}
        for value, seed in dict.fromkeys(job[:2] for job in matrix):
            cfg = configs[value]
            canonical, hashes, workloads, tape = prepare_case(cfg, seed, frames)
            if canonical != same_seed.setdefault(seed, canonical):
                raise ValueError(f'canonical inputs changed with V for seed {seed}, V={value:g}')
            key = case_id(value, seed)
            ref_path = attempt / 'references' / key / 'inputs.json'
            ref_path.parent.mkdir(parents=True)
            refs = {'V': value, 'seed': seed, 'canonical_list_sha256': checksum(canonical),
                    'used_list_sha256': checksum(hashes)}
            unified.write_sealed(ref_path, {**refs, 'canonical_frame_hashes': canonical})
            references[key] = dict(refs, receipt=get_receipt(output, ref_path))
            status['reference_cases_prepared'] = len(references)
            atomic_json(status_path, status)
            (attempt / 'chunks' / key).mkdir(parents=True)
            for method in METHODS:
                job = (value, seed, method)
                tasks[job] = (output, attempt, identity_sha256, job, policy_config(cfg, method),
                              workloads, tape, refs['used_list_sha256'])
        receipts = {}

        def record(job, receipt):
            receipts[job] = receipt
            status.update(sealed_chunks=len(receipts))
            atomic_json(status_path, status)
            print(f'Sealed {job} ({len(receipts)}/{len(matrix)})', flush=True)

        status.update(phase='execute')
        atomic_json(status_path, status)
        run_tasks(tasks, execute_job, workers, cores[:workers], record)
        if set(receipts) != set(matrix):
            raise ValueError('sealed receipt inventory differs from the planned matrix')

        status.update(phase='validate')
        atomic_json(status_path, status)
        observations, audited, actor_hashes = {}, [], {}
        for key, ref in references.items():
            canonical = same_seed[ref['seed']]
            sealed_ref = unified.read_sealed(check_receipt(output, ref['receipt']))
            expected_ref = {**{name: val for name, val in ref.items() if name != 'receipt'},
                            'canonical_frame_hashes': canonical}
            if (sealed_ref != expected_ref or ref['canonical_list_sha256'] != checksum(canonical)
                    or ref['used_list_sha256'] != checksum(canonical[:frames])):
                raise ValueError(f'reference seal does not match canonical input list: {key}')
        for job in matrix:
            value, seed, method = job
            ref = references[case_id(value, seed)]
            status['validating_job'] = list(job)
            rows, elapsed = checked_chunk(
                output, attempt, job, receipts[job], identity_sha256, ref['used_list_sha256'])
            audit = validate_job(job, configs[value], rows, same_seed[seed][:frames])
            if audit['verified_input_list_sha256'] != ref['used_list_sha256']:
                raise ValueError(f'raw input list seal differs for {job}')
            actor = audit['initial_parameter_sha256']
            if method in (NATIVE, LINEAR) and actor != actor_hashes.setdefault(seed, actor):
                raise ValueError(f'native cold-start parameters differ within seed for {job}')
            if stage == 'run':
                observations[job] = measure_windows(rows, workers)
            audited.append({'job': list(job), 'receipt': receipts[job],
                            'elapsed_seconds': elapsed, **audit})
            status['validated_chunks'] = len(audited)
        status.pop('validating_job')

        check_receipt(output, gate_receipt)
        if checksum(unified.read_sealed(check_receipt(output, identity_receipt))) != identity_sha256:
            raise ValueError('sealed runtime identity differs from the launch identity')
        if source_snapshot() != sources:
            raise ValueError('candidate source hashes changed during evaluation')
        dpp = [entry for entry in audited if entry['true_dpp_frames']]
        gates = {
            'host_gpu': {**gate, 'receipt': gate_receipt},
            'sealed_chunks': len(audited), 'validated_frames': sum(a['frames'] for a in audited),
            'true_dpp_frames': sum(a['true_dpp_frames'] for a in dpp),
            'canonical_v_invariance_cases_checked': len(references),
            'raw_inputs_verified': sum(a['frames'] for a in audited),
            'max_raw_excess': {key: max(a['max_raw_excess'][key] for a in audited)
                               for key in audited[0]['max_raw_excess']},
            'correction_fields_logged': sum(a['correction_fields_logged'] for a in audited),
            **{key: max(a[key] for a in dpp) for key in
               ('max_true_dpp_abs_error', 'max_state_fraction_of_ulp_limit',
                'max_error_fraction_of_roundoff_bound', 'max_error_fraction_of_mixed_limit')},
        }
        manifest = {
            'status': 'smoke_complete' if stage == 'smoke' else 'complete',
            'attempt': str(attempt.relative_to(output)), 'identity_sha256': identity_sha256,
            'identity': identity, 'identity_receipt': identity_receipt,
            'references': references, 'chunks': audited, 'gates': gates,
        }
        status.update(phase='publish', gates=gates)
        atomic_json(status_path, status)
        publish(output, attempt, manifest, observations)
    except BaseException as error:
        status.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        atomic_json(status_path, status)
        raise
    status.update(status=manifest['status'], phase='complete')
    atomic_json(status_path, status)
    print(f"{manifest['status']}: {output / 'manifest.json'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('smoke', 'run'))
    parser.add_argument('--workers', type=int, help='1 for smoke and 12 for the formal matrix')
    parser.add_argument('--project-root', type=Path,
                        help='existing live or scratch project root for outputs')
    parser.add_argument('--output-root', type=Path,
                        help=f'explicit path ending in {OUTPUT_RELATIVE} (smoke goes below smoke/)')
    args = parser.parse_args(argv)
    required = 1 if args.stage == 'smoke' else FORMAL_WORKERS
    if args.workers is not None and args.workers != required:
        parser.error(f'--stage {args.stage} requires --workers {required}')

    os.environ.update(MATH_ENV)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    with TemporaryDirectory(prefix='physical-v-matplotlib-', dir='/tmp') as mpl:
        os.environ['MPLCONFIGDIR'] = mpl
        from analysis.run_exp4_kp_pareto_ablation import path_under
        from analysis.run_solver_objective_audit import OutputLock

        project, output = stage_output(args.stage, args.project_root, args.output_root)
        experiment = output.parent if args.stage == 'smoke' else output
        experiment.mkdir(exist_ok=True, parents=True)
        lock = path_under(experiment, experiment / '.solver-objective-audit.lock')
        if lock.exists() and (not lock.is_file() or lock.stat().st_nlink != 1):
            raise ValueError(f'invalid experiment lock: {lock}')
        with OutputLock(experiment):
            output.mkdir(exist_ok=True)
            manifest = path_under(output, output / 'manifest.json')
            if manifest.exists():
                raise FileExistsError(f'stage already published: {manifest}')
            attempt = path_under(output, output / 'attempts' / uuid4().hex)
            attempt.mkdir(parents=True)
            print(f'Attempt evidence: {attempt}', flush=True)
            run_attempt(args.stage, project, output, required, jobs(args.stage), attempt)


if __name__ == '__main__':
    sys.path.insert(0, str(SOURCE))
    main()
