"""Analyze a completed J=10 old-policy factorial run at the paired-seed level."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parents[1]
METRICS = ('PAoI', 'Q_Mbit_per_user', 'E_BS_J_per_node')
SOURCE_COLUMNS = {
    'PAoI': 'fixed_half_PAoI',
    'Q_Mbit_per_user': 'fixed_half_Q',
    'E_BS_J_per_node': 'fixed_half_E_BS',
}


def _ci(values):
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, None, None
    half = float(student_t.ppf(0.975, len(values) - 1)
                 * np.std(values, ddof=1) / np.sqrt(len(values)))
    return mean, mean - half, mean + half


def _format_interval(interval):
    low, high = interval
    if low is None or high is None:
        return 'N/A（n<2）'
    return f'[{low:+.6f}, {high:+.6f}]'


def _read_arm(directory, arm):
    path = Path(directory) / 'per_seed_metrics.csv'
    rows = []
    with path.open(newline='', encoding='utf-8') as handle:
        for raw in csv.DictReader(handle):
            row = {
                'arm': arm,
                'algorithm': raw['algo'],
                'seed': int(raw['seed']),
                'failed': raw['failed'].lower() == 'true',
                'scenario_hash': raw['scenario_hash'],
            }
            for metric, column in SOURCE_COLUMNS.items():
                value = float(raw[column])
                row[metric] = value / 1e6 if metric.startswith('Q_') else value
            rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control_dir', type=Path)
    args = parser.parse_args(argv)
    control = args.control_dir.resolve()
    manifest = json.loads((control / 'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise SystemExit(f'run is not complete: {manifest["status"]}')

    rows = []
    for arm, item in manifest['arms'].items():
        rows.extend(_read_arm(item['results_dir'], arm))
    if any(row['failed'] for row in rows):
        raise SystemExit('cannot analyze failed runs')

    by_key = {(row['arm'], row['algorithm'], row['seed']): row for row in rows}
    seeds = sorted({row['seed'] for row in rows})
    algorithms = ['LDA', 'COB', 'MTD']
    expected = 2 * len(algorithms) * len(seeds)
    if len(by_key) != expected:
        raise SystemExit(f'expected {expected} unique cells, found {len(by_key)}')
    mismatches = []
    for seed in seeds:
        hashes = {by_key[(arm, algorithm, seed)]['scenario_hash']
                  for arm in ('legacy', 'budgeted_0p75')
                  for algorithm in algorithms}
        if len(hashes) != 1:
            mismatches.append(seed)
    if mismatches:
        raise SystemExit(f'scenario hash mismatch for seeds {mismatches}')

    arm_summary = []
    effects = defaultdict(dict)
    for arm in ('legacy', 'budgeted_0p75'):
        for algorithm in algorithms:
            record = {'arm': arm, 'algorithm': algorithm}
            for metric in METRICS:
                values = [by_key[(arm, algorithm, seed)][metric] for seed in seeds]
                mean, low, high = _ci(values)
                record[metric] = {'mean': mean, 'ci95': [low, high]}
            arm_summary.append(record)

    for algorithm in algorithms:
        for metric in METRICS:
            values = [
                by_key[('budgeted_0p75', algorithm, seed)][metric]
                - by_key[('legacy', algorithm, seed)][metric]
                for seed in seeds
            ]
            mean, low, high = _ci(values)
            effects[algorithm][metric] = {
                'values': values, 'mean': mean, 'ci95': [low, high]}

    interactions = defaultdict(dict)
    budgeted_rank = defaultdict(dict)
    for baseline in ('COB', 'MTD'):
        for metric in METRICS:
            values = [effects['LDA'][metric]['values'][index]
                      - effects[baseline][metric]['values'][index]
                      for index in range(len(seeds))]
            mean, low, high = _ci(values)
            interactions[baseline][metric] = {
                'values': values, 'mean': mean, 'ci95': [low, high]}
            rank_values = [
                by_key[('budgeted_0p75', 'LDA', seed)][metric]
                - by_key[('budgeted_0p75', baseline, seed)][metric]
                for seed in seeds
            ]
            rank_mean, rank_low, rank_high = _ci(rank_values)
            budgeted_rank[baseline][metric] = {
                'values': rank_values,
                'mean': rank_mean,
                'ci95': [rank_low, rank_high],
            }

    result = {
        'control_dir': str(control),
        'n_seeds': len(seeds),
        'seeds': seeds,
        'complete_cells': len(by_key),
        'scenario_hash_mismatches': mismatches,
        'arm_summary': arm_summary,
        'budget_effect_budgeted_minus_legacy': effects,
        'interaction_lda_effect_minus_baseline_effect': interactions,
        'budgeted_rank_lda_minus_baseline': budgeted_rank,
    }
    (control / 'analysis.json').write_text(
        json.dumps(result, indent=2), encoding='utf-8')

    lines = [
        '# J=10 旧任务规则 × 算法双因素结果', '',
        f'- 完整单元：{len(by_key)}/{expected}',
        f'- 配对种子：{", ".join(map(str, seeds))}',
        '- 工作负载哈希：全部六臂配对一致', '',
        '## 各臂均值', '',
        '| 旧任务规则 | 算法 | 时延惩罚 | Q（Mbit/用户） | BS 能耗（J/节点） |',
        '|---|---:|---:|---:|---:|',
    ]
    for record in arm_summary:
        lines.append(
            f"| {record['arm']} | {record['algorithm']} | "
            f"{record['PAoI']['mean']:.6f} | "
            f"{record['Q_Mbit_per_user']['mean']:.6f} | "
            f"{record['E_BS_J_per_node']['mean']:.3f} |")
    lines += ['', '## 预算效应（budgeted − legacy）', '',
              '| 算法 | 指标 | 均值 | 95% t 区间 |',
              '|---|---|---:|---:|']
    for algorithm in algorithms:
        for metric in METRICS:
            item = effects[algorithm][metric]
            lines.append(
                f"| {algorithm} | {metric} | {item['mean']:+.6f} | "
                f"{_format_interval(item['ci95'])} |")
    lines += ['', '## 交互效应（LDA 的预算效应 − 基线的预算效应）', '',
              '| 基线 | 指标 | 均值 | 95% t 区间 |',
              '|---|---|---:|---:|']
    for baseline in ('COB', 'MTD'):
        for metric in METRICS:
            item = interactions[baseline][metric]
            lines.append(
                f"| {baseline} | {metric} | {item['mean']:+.6f} | "
                f"{_format_interval(item['ci95'])} |")
    lines += ['', '## 预算规则下的算法差（LDA − 基线）', '',
              '| 基线 | 指标 | 均值 | 95% t 区间 |',
              '|---|---|---:|---:|']
    for baseline in ('COB', 'MTD'):
        for metric in METRICS:
            item = budgeted_rank[baseline][metric]
            lines.append(
                f"| {baseline} | {metric} | {item['mean']:+.6f} | "
                f"{_format_interval(item['ci95'])} |")
    (control / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(control / 'report.md')


if __name__ == '__main__':
    main()
