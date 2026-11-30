"""Pure statistics helpers for parameter-sweep analysis.

Extracted from :mod:`run_sweeps`.  The runner re-exports every name here so
existing callers and tests can keep importing them from ``run_sweeps``.  This
module deliberately does not import ``run_sweeps``, keeping the dependency
one-way.
"""

import numpy as np
from scipy.stats import t as student_t

from config import SystemConfig

# 论文显示名称映射
DISPLAY = {'LDA': 'LDA1', 'AC': 'LDA2', 'COB': 'COB', 'MTD': 'MTD'}

METRICS = ('PAoI', 'E_BS', 'E_LEO', 'Q')


def _ci95(values):
    vals = np.array([v for v in values if np.isfinite(v)], dtype=float)
    n = len(vals)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if n > 1 else np.nan
    ci = float(student_t.ppf(0.975, n - 1) * std / np.sqrt(n)) if n > 1 else np.nan
    return mean, std, ci, n


def _metric_tuple_to_dict(paoi, e_bs, e_sat, q):
    return {
        'PAoI': float(paoi) if not np.isnan(paoi) else np.nan,
        'E_BS': float(e_bs) if not np.isnan(e_bs) else np.nan,
        'E_LEO': float(e_sat) if not np.isnan(e_sat) else np.nan,
        'Q': float(q) if not np.isnan(q) else np.nan,
    }


def _extract_metrics_from_start(history, start_idx):
    avg_paoi = np.mean(history['Cost'][start_idx:])
    avg_q = np.mean(history['Q_total'][start_idx:])
    avg_e_bs = np.mean(history.get('E_actual_bs', history['E_virt_bs'])[start_idx:])
    avg_e_sat = np.mean(history['E_virt_sat'][start_idx:])
    return _metric_tuple_to_dict(avg_paoi, avg_e_bs, avg_e_sat, avg_q)


def _find_convergence_frame(history, delta_min=None, delta_max=None):
    """Legacy field name: window-shrink diagnostic, NOT proof of convergence.

    -1: no exploration window (heuristic); 0: no sustained low window;
    >0: first frame after the last above-threshold observation.
    """
    values = history.get('delta_t', [])
    if not values:
        return -1
    if (delta_min is not None and delta_max is not None
            and np.isclose(delta_min, delta_max)):
        return 0
    delta = np.asarray(values, dtype=float)
    threshold = (SystemConfig().delta_min if delta_min is None else delta_min) * 1.1
    if not np.all(np.isfinite(delta)) or delta[-1] > threshold:
        return 0
    above = np.flatnonzero(delta > threshold)
    return int(above[-1] + 1) if len(above) else 1


def extract_metric_bundle(history, delta_min=None, delta_max=None):
    conv_frame = _find_convergence_frame(history, delta_min, delta_max)
    if conv_frame > 0:
        adaptive_start = conv_frame
    elif conv_frame == -1:
        adaptive_start = 0
    else:
        adaptive_start = int(len(history['Cost']) * 0.2)

    n_used = len(history['Cost']) - adaptive_start
    if n_used < max(10, len(history['Cost']) * 0.1):
        adaptive_start = int(len(history['Cost']) * 0.2)

    fixed_half_start = int(len(history['Cost']) * 0.5)
    fixed_last_1000_start = max(0, len(history['Cost']) - 1000)
    return {
        'conv_frame': conv_frame,
        'adaptive_start': adaptive_start,
        'fixed_half_start': fixed_half_start,
        'fixed_last_1000_start': fixed_last_1000_start,
        'adaptive': _extract_metrics_from_start(history, adaptive_start),
        'fixed_half': _extract_metrics_from_start(history, fixed_half_start),
        'fixed_last_1000': _extract_metrics_from_start(history, fixed_last_1000_start),
        'stability': _tail_stability_diagnostic(history, fixed_half_start),
    }


def _tail_stability_diagnostic(history, start_idx, blocks=4, tolerance=0.10):
    """Advisory block-mean diagnostic; never filters seeds or proves convergence."""
    diagnostics = {}
    for key in ('Cost', 'Q_total', 'E_queue_bs_max'):
        values = np.asarray(history.get(key, [])[start_idx:], dtype=float)
        chunks = [x for x in np.array_split(values, blocks) if len(x)]
        means = np.array([np.mean(x) for x in chunks], dtype=float)
        if len(means) < blocks or not np.all(np.isfinite(means)):
            diagnostics[key] = {'stable': False, 'relative_range': np.nan,
                                'block_means': means.tolist()}
            continue
        denominator = max(abs(float(np.mean(means))), 1e-9)
        relative_range = float(np.ptp(means) / denominator)
        diagnostics[key] = {'stable': relative_range <= tolerance,
                            'relative_range': relative_range,
                            'block_means': means.tolist()}
    diagnostics['all_stable'] = all(item['stable'] for item in diagnostics.values()
                                    if isinstance(item, dict))
    diagnostics['tolerance'] = tolerance
    return diagnostics


def _aggregate_metric_rows(rows, algos, param_values, cleaned=False):
    results = {DISPLAY[algo_name]: {m: [] for m in METRICS} for algo_name, _ in algos}
    for data in results.values():
        for metric in METRICS:
            data[f'{metric}_std'] = []
            data[f'{metric}_ci95'] = []
        data['failed'] = []
        data['n_valid'] = []
        data['n_failed'] = []

    summary_rows = []
    for algo_name, _ in algos:
        algo_disp = DISPLAY[algo_name]
        for param_val in param_values:
            group = [r for r in rows if r['algo'] == algo_name and r['param_val'] == param_val]
            if cleaned and algo_name in ('LDA', 'AC') and len([r for r in group if not r['failed']]) > 2:
                keep = []
                for row in group:
                    row = dict(row)
                    adaptive_window = (
                        row.get('candidate_window_policy', 'adaptive')
                        == 'adaptive'
                    )
                    if ((not row['failed']) and adaptive_window
                            and not (0 < row['conv_frame']
                                    < row['sim_frames'] * 0.5)):
                        row['cleaned_out'] = True
                        row['clean_reason'] = 'conv_frame_outside_first_half'
                    keep.append(row)
                group = keep

            if cleaned:
                usable = [r for r in group if not r['failed'] and not r.get('cleaned_out')]
                n_cleaned = sum(1 for r in group if r.get('cleaned_out'))
            else:
                usable = [r for r in group if not r['failed']]
                n_cleaned = 0
            n_failed = sum(1 for r in group if r['failed'])
            failed_combo = len(usable) == 0

            stats_by_metric = {}
            for metric in METRICS:
                mean, std, ci, n = _ci95([r[metric] for r in usable])
                stats_by_metric[metric] = (mean, std, ci, n)
                results[algo_disp][metric].append(mean)
                results[algo_disp][f'{metric}_std'].append(std)
                results[algo_disp][f'{metric}_ci95'].append(ci)

            results[algo_disp]['failed'].append(failed_combo)
            results[algo_disp]['n_valid'].append(len(usable))
            results[algo_disp]['n_failed'].append(n_failed)

            base = {
                'view': 'cleaned' if cleaned else 'raw',
                'param_val': param_val,
                'algo': algo_name,
                'algo_display': algo_disp,
                'n_total': len(group),
                'n_valid': len(usable),
                'n_failed': n_failed,
                'n_cleaned': n_cleaned,
                'failed_combo': failed_combo,
            }
            for metric, (mean, std, ci, n) in stats_by_metric.items():
                base[f'{metric}_mean'] = mean
                base[f'{metric}_std'] = std
                base[f'{metric}_ci95'] = ci
                base[f'{metric}_n'] = n
            summary_rows.append(base)

    return results, summary_rows


def _paired_comparisons(rows, param_values, reference='LDA'):
    """Paired, same-seed differences (algorithm - reference) with t intervals."""
    output = []
    algorithms = sorted({row['algo'] for row in rows if row['algo'] != reference})
    for value in param_values:
        reference_rows = {row['seed']: row for row in rows
                          if row['param_val'] == value and row['algo'] == reference
                          and not row['failed']}
        for algorithm in algorithms:
            algorithm_rows = {row['seed']: row for row in rows
                              if row['param_val'] == value and row['algo'] == algorithm
                              and not row['failed']}
            seeds = sorted(set(reference_rows) & set(algorithm_rows))
            record = {'param_val': value, 'reference': reference,
                      'algorithm': algorithm, 'paired_seeds': seeds, 'n_pairs': len(seeds)}
            for metric in METRICS:
                differences = [algorithm_rows[s][metric] - reference_rows[s][metric]
                               for s in seeds]
                mean, std, ci, n = _ci95(differences)
                record[f'{metric}_difference_mean'] = mean
                record[f'{metric}_difference_std'] = std
                record[f'{metric}_difference_ci95'] = ci
                record[f'{metric}_n'] = n
            output.append(record)
    return output
