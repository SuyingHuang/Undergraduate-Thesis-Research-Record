"""Seed-level summaries and publication for the Path B algorithm upgrade."""
from __future__ import annotations

from collections import defaultdict
import csv
from io import BytesIO, StringIO
from itertools import combinations
from math import isfinite
from statistics import fmean

from analysis import run_v2_physical_step2_benchmark as step2
from analysis import run_v2_physical_v_sweep as step1

PROFILE_START, PROFILE_STOP, LATENCY_LIMIT = 64, 96, 150.0
FORWARD_LIMIT, JAIN_TARGET = 4.0, .98
PRIMARY_WINDOWS = (('legacy', 'full512'), ('rf', 'pass_window'))
TARGET_WINDOWS = (*PRIMARY_WINDOWS, ('legacy', 'second_half'))
RANK_METRICS = ('average_precision', 'roc_auc', 'top5_precision', 'top5_recall',
                'precision_at_k_true')
ARCHITECTURES = ('DeepSets', 'ResMLP', 'LocalEquiv', 'HierAttn')
PHYSICAL_METRICS = tuple(step1.METRICS)
FLAGSHIP_COMPARISON_METRICS = (step1.DELAY, step1.BACKLOG, step1.ENERGY, step1.JAIN)
BASELINE_GAP_METRICS = (step1.DELAY, step1.BACKLOG, step1.ENERGY)
UNIFIED_METRICS = (*PHYSICAL_METRICS, 'final_backlog_mbit', 'bs_virtual_final_j',
                   'bs_over_180_j_rate', 'mean_leo_users', 'mean_candidate_count',
                   'online_updates', 'online_update_frames', 'decision_mean_ms',
                   'decision_p95_ms', 'decision_le_150_ms_rate', 'frame_elapsed_mean_ms',
                   'frame_elapsed_p95_ms', 'frame_le_150_ms_rate')
FIGURES = ('offline_architecture_ablation', 'closed_loop_search_ablation',
           'pareto_upgrade_full512', 'pareto_upgrade_second_half')
TABLES = ('offline_arch_comparison.csv', 'unified_ablation_summary.csv',
          'unified_pair_differences.csv', 'latency_serial_profile.csv',
          'v_pareto_upgrade_summary.csv')
ARTIFACTS = ('report.md', *TABLES,
             *(f'{name}.{ext}' for name in FIGURES for ext in ('png', 'pdf')))


def windows(arm, frames):
    if arm == 'legacy':
        return step2.legacy_windows(frames)
    step2.require(arm == 'rf' and frames == 128, 'RF reports require all 128 frames')
    return {'continuous_all': (0, 128), 'pre_pass': (0, 34), 'pass_window': (34, 108),
            'post_pass': (108, 128)}


def latency(values):
    import numpy as np

    step2.require(len(values) > 0 and all(isfinite(value) and value >= 0 for value in values),
                  'nonfinite or negative measured timing')
    return {'mean_ms': fmean(values), 'p95_ms': float(np.percentile(values, 95)), 'max_ms': max(values),
            'lt_150_ms_rate': sum(value < LATENCY_LIMIT for value in values) / len(values),
            'le_150_ms_rate': sum(value <= LATENCY_LIMIT for value in values) / len(values)}


def measure(job, rows):
    from analysis.run_scale_3x10_true_dpp import summarize_window

    arm, seed, method = job
    observations = []
    for window, (start, stop) in windows(arm, len(rows)).items():
        selected = rows[start:stop]
        stats = summarize_window(selected)
        counts = [sum(row['leo_users_by_bs'][bs] for row in selected) for bs in range(3)]
        endpoint = latency([row['frame_elapsed_ms'] for row in selected])
        observations.append({
            'arm': arm, 'seed': seed, 'method': method, 'window': window,
            'frame_start': start, 'frame_stop_exclusive': stop,
            **stats, step1.JAIN: sum(counts) ** 2 / (3 * sum(n ** 2 for n in counts))
            if any(counts) else None,
            'frame_elapsed_mean_ms': endpoint['mean_ms'],
            'frame_elapsed_p95_ms': endpoint['p95_ms'],
            'frame_le_150_ms_rate': endpoint['le_150_ms_rate'],
        })
    return observations


def profile_rows(job, rows):
    step2.require(len(rows) == PROFILE_STOP and [row['frame'] for row in rows] == list(range(PROFILE_STOP)),
                  'the serial profile requires the full 96-frame audited prefix')
    arm, seed, method = job
    step2.require(arm == 'legacy', 'serial timing is reserved for legacy')
    selected = rows[PROFILE_START:PROFILE_STOP]
    result = {'arm': arm, 'seed': seed, 'method': method, 'warmup_frames': PROFILE_START,
              'frame_start': PROFILE_START, 'frame_stop_exclusive': PROFILE_STOP, 'frames': len(selected),
              'warmup_updates': sum(row['online_updates'] for row in rows[:PROFILE_START]),
              'online_updates': sum(row['online_updates'] for row in selected),
              'online_update_frames': sum(bool(row['online_updates']) for row in selected)}
    for label, field in (('decision', 'decision_ms'), ('frame', 'frame_elapsed_ms'),
                         ('training', 'training_ms'), ('raw_forward', 'dnn_forward_ms'),
                         ('bs_opt', 'bs_opt_ms'), ('leo_opt', 'leo_opt_ms'), ('other', 'other_ms')):
        result.update({f'{label}_{key}': value
                       for key, value in latency([row[field] for row in selected]).items()})
    result['online_update_frame_mean_ms'] = (
        fmean(row['frame_elapsed_ms'] for row in selected if row['online_updates'])
        if result['online_update_frames'] else None)
    return result


def intervals(observations, plan, methods):
    from analysis.formal_parametric_sweep_report import paired_interval, seed_interval

    horizons = {'legacy': plan.legacy_frames, 'rf': plan.rf_frames}
    jobs = [(arm, seed, method) for arm in horizons for seed in plan.seeds for method in methods]
    step2.require_product(observations, jobs, 'unified jobs')
    groups = defaultdict(dict)
    for job, rows in observations.items():
        arm, seed, method = job
        bounds = windows(arm, horizons[arm])
        step2.require_product((row['window'] for row in rows), bounds, f'windows for {job}')
        for row in rows:
            window = row['window']
            step2.require((row['arm'], row['seed'], row['method']) == job
                          and (row['frame_start'], row['frame_stop_exclusive']) == bounds[window],
                          f'unified observation differs from its job or official window: {job}/{window}')
            groups[arm, window][method, seed] = row
    summary, pairs = [], []
    for (arm, window), by_job in groups.items():
        start, stop = windows(arm, horizons[arm])[window]
        for metric in UNIFIED_METRICS:
            by_method = {method: {seed: by_job[method, seed].get(metric) for seed in plan.seeds}
                         for method in methods}
            common = dict(arm=arm, window=window, frame_start=start, frame_stop_exclusive=stop,
                          metric=metric)
            for method, values in by_method.items():
                step2.require(all(value is None and metric == step1.JAIN
                                  or value is not None and isfinite(value)
                                  for value in values.values()), f'invalid observation: {common}, {method}')
                summary.append(dict(common, method=method, **seed_interval(values, plan.seeds)))
            if metric not in PHYSICAL_METRICS:
                continue
            for left, right in combinations(methods, 2):
                result = paired_interval(by_method[left], by_method[right], plan.seeds,
                                         higher_better=metric == step1.JAIN)
                result.pop('wins_over_5')
                pairs.append(dict(common, method_a=left, method_b=right,
                                  direction=ci_direction(result), **result))
    return summary, pairs


def ci_direction(row):
    low, high = row['ci95_low'], row['ci95_high']
    if low is None or high is None:
        return 'undefined'
    if low > 0:
        return 'above_zero'
    if high < 0:
        return 'below_zero'
    return 'includes_zero'


def pareto_intervals(observations, plan, methods):
    from analysis.formal_parametric_sweep_report import paired_interval, seed_interval

    jobs = [(value, seed, method) for value in plan.values for seed in plan.seeds for method in methods]
    step2.require_product(observations, jobs, 'V sweep plot observations')
    rows = []
    for value in plan.values:
        for window in step1.WINDOWS:
            for metric in PHYSICAL_METRICS:
                group = {method: {seed: observations[value, seed, method][window][metric]
                                  for seed in plan.seeds} for method in methods}
                common = dict(V=value, window=window, metric=metric)
                for method, values in group.items():
                    rows.append(dict(common, kind='method', method=method,
                                     **seed_interval(values, plan.seeds)))
                for left, right in combinations(methods, 2):
                    result = paired_interval(group[left], group[right], plan.seeds,
                                             higher_better=metric == step1.JAIN)
                    result.pop('wins_over_5')
                    rows.append(dict(common, kind='paired_difference', method=left, reference=right,
                                     direction=ci_direction(result), **result))
    return rows


def hard_targets(plan, offline, profiles, unified, flagship):
    architecture_forward = {}
    for architecture in ARCHITECTURES:
        samples = {row['init_seed']: row for row in offline
                   if row['architecture'] == architecture and row['validation_teacher_seed'] is None}
        step2.require_product(samples, plan.seeds, f'{architecture} timed checkpoints')
        fields = ('mean_ms', 'p95_ms', 'max_ms')
        by_seed = {seed: {field: samples[seed][f'forward_{field}'] for field in fields}
                   for seed in plan.seeds}
        worst = {field: max(row[field] for row in by_seed.values()) for field in fields}
        architecture_forward[architecture] = {
            'limit_ms': FORWARD_LIMIT, 'comparison': '<', 'worst_checkpoint': worst, 'by_seed': by_seed,
            'met': all(value < FORWARD_LIMIT for value in worst.values()),
        }

    serial = next(row for row in profiles if row['method'] == flagship)
    decision = {**serial, 'limit_ms': LATENCY_LIMIT, 'comparison': '<',
                'target_metric': 'decision_mean_ms', 'met': serial['decision_mean_ms'] < LATENCY_LIMIT}
    jain = {}
    for arm, window in TARGET_WINDOWS:
        row = next(row for row in unified if (row['arm'], row['window'], row['method'], row['metric'])
                   == (arm, window, flagship, step1.JAIN))
        by_seed = {seed: row[f'seed_{seed}'] for seed in plan.seeds}
        primary = (arm, window) in PRIMARY_WINDOWS
        jain[f'{arm}/{window}'] = {
            'threshold': JAIN_TARGET, 'comparison': '>=', 'primary': primary,
            'target_metric': 'seed_mean', 'mean': row['mean'], 'ci95_low': row['ci95_low'],
            'ci95_high': row['ci95_high'], 'n': row['n'], 'by_seed': by_seed,
            'seeds_at_or_above': sum(value is not None and value >= JAIN_TARGET for value in by_seed.values()),
            'met': row['n'] == len(plan.seeds) and row['mean'] >= JAIN_TARGET,
        }
    unmet = [f'{architecture} GPU forward <4 ms'
             for architecture, timing in architecture_forward.items() if not timing['met']]
    if not decision['met']:
        unmet.append('flagship serial decision mean <150 ms')
    unmet.extend(f'{window} Jain mean >=0.98' for window, item in jain.items()
                 if item['primary'] and not item['met'])
    status = 'smoke_only' if plan.stage == 'smoke' else ('targets_unmet' if unmet else 'targets_met')
    return {'status': status, 'unmet': unmet, 'architecture_gpu_forward': architecture_forward,
            'flagship_serial_decision': decision, 'flagship_jain': jain}


def comparison_conclusion(direction, *, higher_better, treatment, reference):
    if direction == 'includes_zero':
        return '95% CI includes zero'
    if direction == 'undefined':
        return '95% CI undefined'
    favorable = 'above_zero' if higher_better else 'below_zero'
    return f'95% CI favors {treatment if direction == favorable else reference}'


def scientific_comparisons(plan, unified, pairs, flagship):
    from analysis.formal_parametric_sweep_report import paired_interval

    stats = {(r['arm'], r['window'], r['method'], r['metric']): r for r in unified}
    versus_c, gaps, judgments = [], [], {}
    for arm, window in TARGET_WINDOWS:
        arm_comparisons = {}
        for row in pairs:
            if (row['arm'], row['window'], row['method_a'], row['method_b']) != (
                    arm, window, flagship, step2.CLIMB):
                continue
            metric = row['metric']
            higher_better = metric == step1.JAIN
            flagship_mean = stats[arm, window, flagship, metric]['mean']
            c_mean = stats[arm, window, step2.CLIMB, metric]['mean']
            if flagship_mean is None or c_mean is None:
                observed = 'undefined'
            elif flagship_mean == c_mean:
                observed = 'tied'
            else:
                observed = 'flagship' if (flagship_mean > c_mean) == higher_better else 'C'
            comparison = dict(row, flagship_mean=flagship_mean, c_mean=c_mean, observed_mean_favors=observed,
                              conclusion=comparison_conclusion(row['direction'], higher_better=higher_better,
                                                               treatment='flagship', reference='C'))
            versus_c.append(comparison)
            arm_comparisons[metric] = comparison
        if (arm, window) in PRIMARY_WINDOWS:
            metrics = {metric: {name: arm_comparisons[metric][name] for name in
                                ('observed_mean_favors', 'direction', 'conclusion', 'n')}
                       for metric in FLAGSHIP_COMPARISON_METRICS}
            judgments[arm] = {
                'window': window, 'metrics': metrics,
                'flagship_observed_means_beat_c_on_all_four': all(
                    row['observed_mean_favors'] == 'flagship' for row in metrics.values()),
            }
        for metric in BASELINE_GAP_METRICS:
            latest = stats[arm, window, flagship, metric]
            baseline = stats[arm, window, step2.B16, metric]
            native = stats[arm, window, step2.NATIVE, metric]
            changes = {}
            for seed in plan.seeds:
                key = f'seed_{seed}'
                a_gap = baseline[key] - native[key]
                flagship_gap = latest[key] - native[key]
                changes[seed] = {'a_b16_minus_lda': a_gap, 'flagship_minus_lda': flagship_gap,
                                 'signed_gap_change': flagship_gap - a_gap,
                                 'absolute_gap_change': abs(flagship_gap) - abs(a_gap)}
            delta = paired_interval(
                {seed: abs(row['flagship_minus_lda']) for seed, row in changes.items()},
                {seed: abs(row['a_b16_minus_lda']) for seed, row in changes.items()}, plan.seeds)
            delta.pop('wins_over_5')
            direction = ci_direction(delta)
            conclusion = {'below_zero': '95% CI shows a narrower gap',
                          'above_zero': '95% CI shows a wider gap',
                          'includes_zero': '95% CI includes zero',
                          'undefined': '95% CI undefined'}[direction]
            gaps.append(dict(arm=arm, window=window, metric=metric, reference=step2.NATIVE,
                             baseline=step2.B16, method=flagship, direction=direction,
                             conclusion=conclusion, by_seed=changes, **delta))
    step2.require_product(((r['arm'], r['window'], r['metric']) for r in versus_c),
                          ((arm, window, metric) for arm, window in TARGET_WINDOWS
                           for metric in PHYSICAL_METRICS), 'flagship paired comparisons with C')
    legacy_gaps = {r['metric']: {name: r[name] for name in ('direction', 'conclusion', 'n')}
                   for r in gaps if (r['arm'], r['window']) == ('legacy', 'full512')}
    judgments['legacy']['baseline_absolute_gaps'] = legacy_gaps
    judgments['legacy']['ci_shows_all_three_baseline_gaps_narrowed'] = all(
        row['direction'] == 'below_zero' for row in legacy_gaps.values())
    return {'flagship_vs_c': versus_c, 'gap_change_to_lda_true_dpp': gaps,
            'primary_window_judgments': judgments}


def format_interval(row):
    if row['mean'] is None:
        return 'undefined'
    low, high = row['ci95_low'], row['ci95_high']
    return (f'{row["mean"]:.4g}' if low is None else
            f'{row["mean"]:.4g} [{low:.4g}, {high:.4g}]')


def render_report(plan, unified, pairs, profiles, pareto, offline, gates, methods, targets, comparisons,
                  archive_manifests, online_recipe):
    from analysis.run_scale_3x10_pretrained_dnn import table as table_rows

    def table(headers, rows):
        return '\n'.join(table_rows(headers, rows)).rstrip()

    shown_windows = (*TARGET_WINDOWS, ('rf', 'continuous_all'), ('rf', 'post_pass'))
    stats = {(r['arm'], r['window'], r['method'], r['metric']): r for r in unified}
    flagship = methods[-1]
    versus = (step2.CLIMB, step2.B16, methods[-2])
    outcomes = comparisons['primary_window_judgments']
    cache = gates['bs_cache']
    lines = [
        '# Path B Milestone 2 algorithm upgrade',
        '',
        f'**Stage** {plan.stage}. The plan schedules {len(plan.seeds)} seed pairs. Tables give actual paired '
        'n for each comparison. Differences use paired 95% Student t intervals. Method means use '
        'seed-level 95% Student t intervals.',
        f'The legacy windows are [0, {plan.legacy_frames}) and '
        f'[{plan.legacy_frames // 2}, {plan.legacy_frames}). The RF pass is [34, 108). '
        'RF uses frozen checkpoints across the entire [0, 128) episode.',
        f'The RF flagship trajectories passed exact frozen-hybrid parity checks for '
        f'{gates["rf_frozen_exact_seeds"]} seeds.',
        '',
        '## Frozen archive controls',
        '',
        *(f'- {name} manifest SHA-256 `{archive_manifests[key]["sha256"]}`'
          for key, name in (('step1', 'Step 1'), ('step2', 'Step 2'))),
        '',
        '## Engineering acceptance',
        '',
        table(('Check', 'Observed'), ((key.replace('_', ' '), str(value)) for key, value in gates.items()
                                     if key != 'bs_cache')),
        '',
        f'Audited new trajectory rows recorded {cache["requested"]:,} BS cache requests, with '
        f'{cache["hits"]:,} hits, {cache["misses"]:,} misses and {cache["coalesced"]:,} '
        f'coalesced requests. Hits plus coalescing accounted for {cache["reuse_fraction"]:.1%} of requests.',
        '',
        f'Legacy flagship adaptation retains the last {online_recipe["capacity"]} eligible committed frames '
        f'in one FIFO. After {online_recipe["warmup_labels"]} labels, it updates every '
        f'{online_recipe["update_every_completed_frames"]} completed frames using '
        f'{online_recipe["batch_size"]} unique replay slots. Up to half the batch is reserved for corrected '
        'examples, defined by a verified successful search move. Random fill may select more corrected '
        f'examples. RF executes {online_recipe["rf_updates"]} online updates.',
        '',
        '## Serial latency after 64 legacy warmup frames',
        '',
        f'The measured window is [64, 96) on legacy seed {profiles[0]["seed"]}. '
        'The 96-frame scientific prefix was compared with Phase 1. '
        'Pure decision wall time excludes training. Closed-loop wall time includes stepping, replay, '
        'and any training. Forward timing synchronizes CUDA. The CSV retains strict and inclusive fractions.',
        '',
        table(('Method', 'Decision mean / p95 ms', 'Decision <150 ms', 'Frame mean / p95 ms',
               'Frame <150 ms', 'Updates', 'Training mean ms', 'Raw forward mean ms'),
              ((r['method'], f'{r["decision_mean_ms"]:.2f} / {r["decision_p95_ms"]:.2f}',
                f'{r["decision_lt_150_ms_rate"]:.1%}',
                f'{r["frame_mean_ms"]:.2f} / {r["frame_p95_ms"]:.2f}',
                f'{r["frame_lt_150_ms_rate"]:.1%}', r['online_updates'],
                f'{r["training_mean_ms"]:.2f}', f'{r["raw_forward_mean_ms"]:.3f}') for r in profiles)),
        '',
        '## Offline architecture comparison',
        '',
        'The archived 36k DeepSets checkpoints use their archived validation rankings. The three '
        'new architectures use the fixed 448/64 per-teacher split. Selection uses pooled average '
        'precision, Top-5 precision, and earliest epoch. Reported forward latency includes synchronized '
        'warmed single-state inference on the pinned GPU.',
        '',
        table(('Architecture', 'Pooled AP', 'Top-5 precision', 'Forward mean ms'),
              ((architecture,
                f'{fmean(r["average_precision"] for r in offline if r["architecture"] == architecture and r["validation_teacher_seed"] is None):.4f}',
                f'{fmean(r["top5_precision"] for r in offline if r["architecture"] == architecture and r["validation_teacher_seed"] is None):.4f}',
                f'{fmean(r["forward_mean_ms"] for r in offline if r["architecture"] == architecture and r["validation_teacher_seed"] is None):.4f}')
               for architecture in ARCHITECTURES)),
        '',
        '## Measured latency and Jain thresholds',
        '',
        {'targets_met': 'The formal measurements met the latency and Jain thresholds listed below.',
         'targets_unmet': 'The formal measurements missed at least one latency or Jain threshold.',
         'smoke_only': 'These smoke measurements check the workflow with one seed.'}[targets['status']],
        '',
        *(f'- Unmet on the measured windows or samples · {name}' for name in targets['unmet']),
        '',
        'The forward target applies to the mean, p95 and observed maximum for every timed checkpoint. '
        'The table shows the worst checkpoint for each statistic.',
        '',
        table(('Architecture', 'Mean ms', 'p95 ms', 'Observed max ms', 'All <4 ms'),
              ((architecture, *(f'{item["worst_checkpoint"][key]:.4f}'
                                for key in ('mean_ms', 'p95_ms', 'max_ms')),
                'met' if item['met'] else 'unmet')
               for architecture, item in targets['architecture_gpu_forward'].items())),
        '',
        f'Flagship pure decision mean {targets["flagship_serial_decision"]["decision_mean_ms"]:.4f} ms. '
        f'The strict mean <150 ms target was {"met" if targets["flagship_serial_decision"]["met"] else "unmet"}.',
        '',
        'The Jain criterion is applied to the mean across all scheduled seeds for each primary window.',
        '',
        table(('Window', 'Mean and 95% CI', *(f'Seed {seed}' for seed in plan.seeds), 'Jain ≥0.98'),
              ((window, format_interval(item),
                *('undefined' if item['by_seed'][seed] is None else f'{item["by_seed"][seed]:.6f}'
                  for seed in plan.seeds),
                ('met' if item['met'] else 'unmet') if item['primary'] else 'secondary window')
               for window, item in targets['flagship_jain'].items())),
        '',
        '## Measured comparisons',
        '',
        'Paired differences use capped C true DPP b16 for the C comparison. A negative delta '
        'favors the flagship for delay, backlog, energy and virtual queue. A positive delta favors it for Jain.',
        '',
        *(f'- **{arm} / {item["window"]}**. Did the flagship observed means beat C on all four metrics '
          f'(delay, backlog, BS energy and Jain)? '
          f'{"Yes." if item["flagship_observed_means_beat_c_on_all_four"] else "No."}'
          for arm, item in outcomes.items()),
        f'- **Legacy / full512 baseline gaps**. Did the 95% CIs show narrowing of all three gaps? '
        f'{"Yes." if outcomes["legacy"]["ci_shows_all_three_baseline_gaps_narrowed"] else "No."}',
        '',
        table(('Arm / window', 'Metric', 'Observed mean favors', 'Flagship minus C and 95% CI',
               '95% CI direction', 'Wins / paired n'),
              ((f'{r["arm"]} / {r["window"]}', step1.METRICS[r['metric']], r['observed_mean_favors'],
                format_interval(r), r['conclusion'], f'{r["wins"]}/{r["n"]}')
               for r in comparisons['flagship_vs_c'])),
        '',
        'Gap change compares the absolute flagship-to-LDA_trueDPP difference with the absolute '
        'archived A b16-to-LDA_trueDPP difference for the same seed. Negative values indicate a narrower gap. '
        'The manifest also records the signed source gaps and the change for each seed.',
        '',
        table(('Arm / window', 'Metric', 'Absolute gap change and 95% CI', 'Conclusion', 'Narrower / paired n'),
              ((f'{r["arm"]} / {r["window"]}', step1.METRICS[r['metric']], format_interval(r),
                r['conclusion'], f'{r["wins"]}/{r["n"]}')
               for r in comparisons['gap_change_to_lda_true_dpp'])),
    ]
    for arm, window in shown_windows:
        lines.extend(('', f'### {arm} / {window}', '',
                      table(('Method', 'Delay s/task', 'Backlog Mbit', 'BS J/station/frame', 'Jain'),
                            ((method, *(format_interval(stats[arm, window, method, metric])
                                        for metric in (step1.DELAY, step1.BACKLOG, step1.ENERGY, step1.JAIN)))
                             for method in (step2.CLIMB, step2.B16, *methods))),
                      '',
                      table(('Flagship minus', 'Metric', 'Delta and 95% CI', 'Direction', 'Wins / pairs'),
                            ((reference, step1.METRICS[metric], format_interval(row), row['direction'],
                              f'{row["wins"]}/{row["n"]}')
                             for reference in versus for metric in PHYSICAL_METRICS
                             for row in pairs if (row['arm'], row['window'], row['method_a'],
                                                  row['method_b'], row['metric'])
                             == (arm, window, flagship, reference, metric)))))
    pareto_energy = [r for r in pareto if r['kind'] == 'method'
                     and r['method'] == flagship and r['metric'] == step1.ENERGY]
    lines.extend(('', '## V sweep', '',
                  'All V cases start from the corresponding fresh offline checkpoint. The V = 0.3 '
                  f'trajectories matched Phase 1 exactly for {gates["V=.3_exact_seeds"]} seeds. '
                  'The 180 J/station/frame '
                  'line is the average BS budget. Per-seed observations and paired deltas are in the CSVs.', '',
                  table(('Window', 'V', 'BS energy and 95% CI', 'Observed mean ≤180 J'),
                        ((r['window'], f'{r["V"]:g}', format_interval(r),
                          'yes' if r['mean'] <= step1.ENERGY_LIMIT else 'no') for r in pareto_energy))))
    return '\n'.join(lines) + '\n'


def _figure_bytes(figure, extension):
    with BytesIO() as buffer:
        figure.savefig(buffer, format=extension, dpi=180, bbox_inches='tight')
        return buffer.getvalue()


def render_figures(plan, offline, unified, pareto, new_methods, pareto_methods, labels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from analysis.formal_parametric_sweep_report import seed_interval

    figures = {}
    colors = ('#006b75', '#8c4b19', '#6b468f', '#2a638d', '#8c3745', '#416741', '#596369')
    markers = ('o', 's', '^', 'D', 'P', 'v', 'X')

    def save(name, fig):
        for ext in ('png', 'pdf'):
            figures[f'{name}.{ext}'] = _figure_bytes(fig, ext)
        plt.close(fig)

    def errors(row):
        if row['ci95_low'] is None:
            return 0., 0.
        return max(0., row['mean'] - row['ci95_low']), max(0., row['ci95_high'] - row['mean'])

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout='constrained')
    for ax, metric, title in zip(axes, ('average_precision', 'top5_precision', 'forward_mean_ms'),
                                 ('Pooled average precision', 'Pooled Top-5 precision',
                                  'Warmed raw forward (ms)'), strict=True):
        for i, architecture in enumerate(ARCHITECTURES):
            values = {r['init_seed']: r[metric] for r in offline
                      if r['architecture'] == architecture and r['validation_teacher_seed'] is None}
            rec = seed_interval(values, plan.seeds)
            low, high = errors(rec)
            ax.bar(i, rec['mean'], width=.65, color=colors[i], alpha=.18, zorder=0)
            ax.scatter([i] * len(values), list(values.values()), s=12, alpha=.32, color=colors[i])
            ax.errorbar(i, rec['mean'], yerr=[[low], [high]], fmt=markers[i],
                        capsize=3, color=colors[i])
        ax.set(xticks=range(len(ARCHITECTURES)), xticklabels=ARCHITECTURES, ylabel=title)
        ax.tick_params(axis='x', rotation=25)
        ax.grid(axis='y', alpha=.2)
    save(FIGURES[0], fig)

    by_method = {(r['arm'], r['window'], r['method'], r['metric']): r for r in unified}
    methods = (step2.B16, step2.CLIMB, *new_methods)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for row_axes, (arm, window) in zip(axes, (('legacy', 'full512'), ('rf', 'pass_window')), strict=True):
        for ax, metric in zip(row_axes, (step1.DELAY, step1.BACKLOG, step1.JAIN), strict=True):
            for i, method in enumerate(methods):
                rec = by_method[arm, window, method, metric]
                if rec['mean'] is not None:
                    low, high = errors(rec)
                    ax.errorbar(i, rec['mean'], yerr=[[low], [high]], fmt=markers[i],
                                color=colors[i], capsize=3)
            ax.set(ylabel=step1.METRICS[metric], title=f'{arm} / {window.replace("_", " ")}',
                   xticks=range(len(methods)), xticklabels=[labels.get(m, m) for m in methods])
            ax.tick_params(axis='x', rotation=38, labelsize=8)
            ax.grid(axis='y', alpha=.2)
    save(FIGURES[1], fig)

    for figure_name, window in zip(FIGURES[2:], step1.WINDOWS, strict=True):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
        data = {(r['V'], r['method'], r['metric']): r for r in pareto
                if r['kind'] == 'method' and r['window'] == window}
        for ax, metric in zip(axes, (step1.DELAY, step1.BACKLOG), strict=True):
            ax.axvline(step1.ENERGY_LIMIT, color='#333333', ls='--', lw=1.2, label='180 J budget')
            for index, method in enumerate(pareto_methods):
                x, y = ([data[value, method, field] for value in plan.values]
                        for field in (step1.ENERGY, metric))
                ax.errorbar([r['mean'] for r in x], [r['mean'] for r in y],
                            xerr=list(zip(*(errors(r) for r in x))),
                            yerr=list(zip(*(errors(r) for r in y))),
                            color=colors[index], marker=markers[index], lw=1.2, ms=4,
                            capsize=2, label=labels.get(method, method))
                if method == new_methods[-1]:
                    for i, value in enumerate(plan.values):
                        ax.annotate(f'{value:g}', (x[i]['mean'], y[i]['mean']),
                                    xytext=(5, 6 if i % 2 else -10), textcoords='offset points',
                                    fontsize=8, color=colors[index])
            ax.set(xlabel=step1.METRICS[step1.ENERGY], ylabel=step1.METRICS[metric])
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=8)
        fig.suptitle(f'V sweep · {window.replace("_", " ")} · seed-level 95% intervals')
        save(figure_name, fig)
    return figures


def publish_files(root, tables, report, figures):
    from analysis.run_solver_objective_audit import atomic_bytes

    step2.require_product(tables, TABLES, 'publication CSVs')
    step2.require_product(figures, (f'{name}.{ext}' for name in FIGURES for ext in ('png', 'pdf')),
                          'publication figures')
    payloads = {'report.md': report.encode(), **figures}
    for name, rows in tables.items():
        step2.require(bool(rows), f'empty publication CSV: {name}')
        with StringIO(newline='') as buffer:
            writer = csv.DictWriter(buffer, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)
            payloads[name] = buffer.getvalue().encode()
    receipts = {}
    for name, data in payloads.items():
        path = step2.target(root, root / name)
        atomic_bytes(path, data)
        receipts[name] = step2.file_receipt(root, path)
    return receipts



def verify_artifacts(root, receipts):
    step2.require_product(receipts, ARTIFACTS, 'top-level Milestone 2 artifacts')
    for name, receipt in receipts.items():
        step2.check_receipt(root, receipt, root / name)
