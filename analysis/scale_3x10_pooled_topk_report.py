"""Paired summary tables for the three-teacher Top-k evaluation."""
from __future__ import annotations

from collections import Counter, defaultdict

from analysis.run_scale_3x10_equivariant_topk import NEW_METRICS, additional_summary, queue_component
from analysis.run_scale_3x10_pretrained_dnn import EXTRA_METRICS, number, percent, summarize_rows, table
from analysis.run_scale_3x10_true_dpp import HORIZONS, METRIC_KEYS, SEEDS, describe, read_json, window_bounds
from analysis.run_solver_objective_audit import atomic_bytes

METHODS = ('A_equiv_pooled_topk_b1', 'A_equiv_pooled_topk_b8', 'A_equiv_pooled_topk_b16')
PREVIOUS_METHODS = ('A_equiv_topk_b1', 'A_equiv_topk_b8', 'A_equiv_topk_b16')
PRIMARY_BASELINES = ('C_trueDPP_b16', 'Heuristic_satdelay_topk_b8', 'MTD')
BASELINES = (*PREVIOUS_METHODS, *PRIMARY_BASELINES, 'COB', 'LDA_trueDPP', 'LDA_G1')
PRIMARY_WINDOWS = {'legacy': 'full512', 'rf': 'pass_window'}
WIN_METRICS = ('delay_penalty_s', 'mean_backlog_mbit', 'bs_energy_j_per_bs_frame')
RANK_METRICS = ('average_precision', 'roc_auc', 'top5_precision', 'top5_recall', 'precision_at_k_true')
RANK_HEADERS = ('PR-AUC', 'ROC-AUC', 'Top-5 Precision', 'Top-5 Recall', 'Precision@k_true')


def _queue_rows(frames):
    names = tuple(f'{node}_backlog_mbit' for node in ('bs', 'sat'))
    if all(all(name in row for name in names) for row in frames):
        return frames
    return [
        dict(row, **{name: queue_component(row, node) for node, name in zip(('bs', 'sat'), names, strict=True)
                     if name not in row})
        for row in frames
    ]


def summarize(chunks, baselines):
    """Return one seed/window row per method, plus method and paired intervals."""
    pooled = {tuple(chunk['key']): chunk['records'] for chunk in chunks}
    if len(pooled) != len(chunks):
        raise ValueError('duplicate pooled evaluation chunk')
    observations = []
    groups = defaultdict(lambda: defaultdict(dict))
    for cases, methods, source in ((pooled, METHODS, 'topk'), (baselines, BASELINES, 'archive')):
        expected = {(arm, seed, method) for arm in HORIZONS for seed in SEEDS for method in methods}
        if set(cases) != expected:
            missing, extra = sorted(expected - set(cases)), sorted(set(cases) - expected)
            raise ValueError(f'incomplete {source} pairing, missing {missing}, extra {extra}')
        for key in sorted(expected):
            frames = _queue_rows(cases[key])
            if len(frames) != HORIZONS[key[0]]:
                raise ValueError(f'incomplete frames for {key}')
            for stats in summarize_rows(key, frames, source):
                selected = frames[stats['frame_start']:stats['frame_stop_exclusive']]
                additional_summary(stats, selected, source)
                observations.append(stats)
                groups[stats['arm'], stats['window']][stats['method']][stats['seed']] = stats

    intervals, pairs = [], []
    for (arm, window), methods in sorted(groups.items()):
        for metric in (*METRIC_KEYS, *EXTRA_METRICS, *NEW_METRICS):
            values = {method: {seed: row[metric] for seed, row in seeds.items()
                               if row.get(metric) is not None} for method, seeds in methods.items()}
            for method, by_seed in values.items():
                if by_seed:
                    intervals.append(dict(arm=arm, window=window, method=method, metric=metric,
                                          **describe(by_seed)))
            for treatment in METHODS:
                for baseline in BASELINES:
                    by_seed = {seed: value - values[baseline][seed] for seed, value in values[treatment].items()
                               if seed in values[baseline]}
                    if by_seed:
                        pairs.append(dict(arm=arm, window=window, first=treatment, second=baseline,
                                          metric=metric, **describe(by_seed)))
    return observations, intervals, pairs


def _count_wins(stats, windows, treatment, opponents, metric_keys):
    """Count seeds that beat every listed opponent on each selected metric and window."""
    return sum(
        all(stats[arm, window, treatment, seed][metric] < stats[arm, window, baseline, seed][metric]
            for arm, window in windows for baseline in opponents for metric in metric_keys)
        for seed in SEEDS
    )


def _ranking_tables(offline):
    def rank_values(row):
        return [number(row[key], 5) for key in RANK_METRICS]

    def subset_label(row):
        return row['validation_teacher_seed'] if row['validation_teacher_seed'] is not None else '合并 192 帧'

    reference_label = {
        'equivariant': '归档单老师等变 α=0.25，跨老师',
        'mlp': '归档单老师 MLP，跨老师',
        'satdelay': '归档纯信道 satdelay，跨老师',
    }
    lines = [
        '## Phase 0 · 验证排序', '',
        '三个初始化分别在同一份联合数据上训练。每位老师的前 448 帧用于训练，后 64 帧用于验证。'
        'PR-AUC 采用 Average Precision。Top-5 与 Precision@k_true 使用上一轮的定义。'
        '每个联合模型的总体 AUROC 和 AP 在合并的 192 帧上计算，再对初始化等权平均。'
        '归档跨老师值是六个有方向的配对等权平均，训练域和汇总方式各异。', '',
    ]
    lines += table(('联合训练验证子集', *RANK_HEADERS), (
        [subset_label(row), *rank_values(row)] for row in offline['validation_macro']))
    lines += table(('归档参照', *RANK_HEADERS), (
        [reference_label[row['model_family']], *rank_values(row)] for row in offline['reference_validation_macro']))
    lines += table(('初始化种子', '最佳轮次', '验证子集', *RANK_HEADERS), (
        [row['init_seed'], offline['models'][str(row['init_seed'])]['best_epoch'],
         subset_label(row), *rank_values(row)] for row in offline['validation_matrix']))
    lines += [
        '### 老师状态覆盖', '',
        '各比例基于归档标签中的决策前状态。非零队列指任一对应用户队列为正，'
        '非零虚拟能量指任一站虚拟队列为正。', '',
    ]
    lines += table(('老师', '切分', '帧数', '非零 BS 队列', '非零 SAT 队列',
                    '非零虚拟能量', '平均 BS 积压 Mbit', '平均 SAT 积压 Mbit', '最大虚拟队列 J'), (
        [row['teacher_seed'], row['split'], row['frames'],
         percent(row['frames_with_nonzero_bs_queue'] / row['frames']),
         percent(row['frames_with_nonzero_sat_queue'] / row['frames']),
         percent(row['frames_with_nonzero_virtual_energy'] / row['frames']),
         number(row['mean_total_bs_queue_mbit']), number(row['mean_total_sat_queue_mbit']),
         number(row['max_virtual_energy_j'])]
        for row in offline['teacher_state_coverage']))
    return lines


def make_report(output, manifest):
    offline = read_json(output / 'offline_summary.json')
    summary = read_json(output / 'summary.json')
    stats = {(r['arm'], r['window'], r['method'], r['seed']): r for r in summary['rows']}
    means = {(r['arm'], r['window'], r['method'], r['metric']): r['mean']
             for r in summary['method_intervals']}
    pairs = {(r['arm'], r['window'], r['first'], r['second'], r['metric']): r
             for r in read_json(output / 'pair_differences.json')['rows']}
    lines = [
        '# 3 BS × 10 UE 三老师联合训练与 Top‑k 闭环', '',
        '三位老师 7042、7123、7456 共提供 1,344 个训练帧和 192 个验证帧。'
        '联合训练采用 α=0.25、γ=0、50 轮及三个独立初始化。'
        '闭环采用与归档单老师方案相同的模型结构、损失超参、Top‑k 解码、候选预算和 true_dpp 资源评分。'
        '联合训练按合并验证的 AP 和 Top-5 Precision 选择 checkpoint，并使用指定的匹配初始化种子。'
        '归档单老师方案采用各自老师的初始化种子和分类指标选择 checkpoint。两方案每轮的更新步数也随数据量改变。'
        '跨轮差值因此反映联合训练方案的整体效果。', '',
    ]
    lines += _ranking_tables(offline)
    lines += [
        '## Phase 1 · 闭环', '',
        '聚合值对相同环境种子等权平均。配对差为联合训练处理减基线。'
        '95% 区间是三个种子的描述性 t 区间。'
        '胜场以较低的平均时延惩罚、平均总积压或 BS 每站每帧能耗判定。'
        '三项同胜要求同一环境种子三项都严格低于对应基线，平局不计胜。'
        '三站 Jain 按窗口内各站累计上星数计算，窗口无上星任务时显示空值。', '',
    ]
    performance = (
        ('delay_penalty_s', '时延 s'), ('mean_backlog_mbit', '总积压 Mbit'),
        ('bs_backlog_mean_mbit', 'BS 积压 Mbit'), ('sat_backlog_mean_mbit', 'SAT 积压 Mbit'),
        ('final_backlog_mbit', '末帧总积压 Mbit'), ('bs_energy_j_per_bs_frame', 'BS 能耗 J/BS/帧'),
        ('bs_virtual_mean_j', 'BS 虚拟队列均值 J'), ('leo_jain', 'Jain'),
        ('mean_candidate_count', '候选/帧'), ('decision_mean_ms', '决策均值 ms'),
    )
    detailed = (
        ('delay_penalty_s', '时延 s'), ('mean_backlog_mbit', '总积压 Mbit'),
        ('bs_backlog_mean_mbit', 'BS 积压 Mbit'), ('sat_backlog_mean_mbit', 'SAT 积压 Mbit'),
        ('final_backlog_mbit', '末帧总积压 Mbit'), ('bs_energy_j_per_bs_frame', 'BS 能耗 J/BS/帧'),
        ('mean_leo_bs0', 'BS0 上星/帧'), ('mean_leo_bs1', 'BS1 上星/帧'), ('mean_leo_bs2', 'BS2 上星/帧'),
        ('leo_jain', 'Jain'),
    )
    all_methods = (*METHODS, *BASELINES)
    pair_baselines = (*PREVIOUS_METHODS, *PRIMARY_BASELINES, 'LDA_trueDPP')
    win_opponents = [(name, (name,)) for name in PRIMARY_BASELINES]
    win_opponents.append(('同时领先 C、纯信道和 MTD', PRIMARY_BASELINES))
    k_counts = defaultdict(Counter)
    for row in summary['rows']:
        key = row['arm'], row['window'], row['method']
        k_counts[key].update({int(k): count for k, count in row['selected_k_histogram'].items()})

    def displayed_delta(arm, window, treatment, baseline, metric):
        row = pairs[arm, window, treatment, baseline, metric]
        return f'{row["mean"]:+.3f} [{row["ci95_low"]:+.3f}, {row["ci95_high"]:+.3f}]'

    for arm, focus in PRIMARY_WINDOWS.items():
        for window in (focus, *(w for w in window_bounds(arm, HORIZONS[arm]) if w != focus)):
            lines += [f'### {arm} · {window}', '']
            lines += table(('方法', *(name for _, name in performance)), (
                [method, *(number(means.get((arm, window, method, metric))) for metric, _ in performance)]
                for method in all_methods))
            if window != focus:
                continue
            lines += table(('方法', 'k 对应帧数'), (
                [method, ' / '.join(f'{k}={count}' for k, count in sorted(k_counts[arm, window, method].items()))]
                for method in all_methods))

            old = stats[arm, window, PREVIOUS_METHODS[2], 42]['mean_backlog_mbit']
            new = stats[arm, window, METHODS[2], 42]['mean_backlog_mbit']
            lines += [f'种子 42 的 b=16 平均总积压由 {old:.2f} Mbit 变为 {new:.2f} Mbit，'
                      f'配对差为 {new - old:+.2f} Mbit。', '']
            for seed in SEEDS:
                lines += [f'#### 种子 {seed}', '']
                lines += table(('方法', *(name for _, name in detailed)), (
                    [method, *(number(stats[arm, window, method, seed].get(metric))
                               for metric, _ in detailed)]
                    for method in all_methods))

            lines += [f'#### {arm} · {window} 配对差与胜场', '']
            measures = (*WIN_METRICS, 'bs_backlog_mean_mbit', 'sat_backlog_mean_mbit')
            lines += table(('联合训练处理', '基线', 'Δ时延 s', 'Δ总积压 Mbit', 'Δ能耗 J/BS/帧',
                            'ΔBS 积压 Mbit', 'ΔSAT 积压 Mbit'), (
                [treatment, baseline, *(displayed_delta(arm, window, treatment, baseline, metric)
                                        for metric in measures)]
                for treatment in METHODS for baseline in pair_baselines))
            lines += table(('联合训练处理', '对手', '时延胜场', '总积压胜场', '能耗胜场', '三项同胜'), (
                [treatment, label,
                 *(f'{_count_wins(stats, ((arm, window),), treatment, opponents, (metric,))}/3'
                   for metric in WIN_METRICS),
                 f'{_count_wins(stats, ((arm, window),), treatment, opponents, WIN_METRICS)}/3']
                for treatment in METHODS for label, opponents in win_opponents))
    lines += ['两个主窗口均对 C、纯信道与 MTD 三项同胜的种子数。', '']
    windows = tuple(PRIMARY_WINDOWS.items())
    lines += table(('联合训练处理', '两臂三项同胜'), (
        [treatment, f'{_count_wins(stats, windows, treatment, PRIMARY_BASELINES, WIN_METRICS)}/3']
        for treatment in METHODS))
    lines += ['其余窗口的逐种子统计和配对差见 `summary.json` 与 `pair_differences.json`。', '']

    stage = manifest['stages']['evaluate']
    max_error = stage['max_true_dpp_abs_error']
    corrections = stage['solver_rounding_corrections']
    excess = stage['solver_rounding_max_raw_excess']
    lines += [
        '## 完整性', '',
        f'共核对 {stage["frames"]} 个闭环帧，外生哈希错配 {stage["exogenous_mismatches"]} 帧，'
        f'RF 掩码错配 {stage["rf_mask_mismatches"]} 帧，'
        f'COB/MTD 兜底 {stage["fallback_frames"]} 帧，物理越界 {stage["physical_violations"]} 帧。'
        f'最大 true_dpp 解析与后验差为 {max_error:.3e}。'
        f'候选阶段触发资源舍入校正的帧数为 {stage["frames_with_solver_rounding_corrections"]}。', '',
        '资源求解沿用相对容差为 1e-10 的数值保护。评分前将容差内的正残差收回标称上限，'
        '选中动作按 1e-12 相对容差核验。下表记录候选阶段原始边界余量。', '',
    ]
    quantities = {'bs_frequency': 'BS 频率 Hz', 'sat_frequency': '卫星频率 Hz', 'sat_energy': '卫星能耗 J'}
    lines += table(('量', '修正次数', '最大正残差'), (
        [label, corrections[key], f'{excess[key]:.3e}'] for key, label in quantities.items()))
    atomic_bytes(output / 'report.md', '\n'.join(lines).encode('utf-8'))
