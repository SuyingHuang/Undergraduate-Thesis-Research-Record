"""Five-seed closed-loop, paired, and isolated timing tables for the unified run."""
from __future__ import annotations

from math import isfinite
from pathlib import Path
from statistics import fmean

from analysis.run_scale_3x10_equivariant_topk import NEW_METRICS, additional_summary
from analysis.run_scale_3x10_pretrained_dnn import EXTRA_METRICS, summarize_rows, table
from analysis.run_scale_3x10_true_dpp import HORIZONS, METRIC_KEYS, describe, window_bounds
from analysis.run_solver_objective_audit import atomic_bytes, atomic_json, write_csv
from analysis.scale_3x10_pooled_topk_report import RANK_HEADERS, RANK_METRICS, _queue_rows

SEEDS = (42, 123, 456, 789, 1000)
B1, B8, B16 = (f'A_equiv_pooled_topk_b{budget}' for budget in (1, 8, 16))
HEURISTIC = 'Heuristic_satdelay_topk_b8'
CLIMB = 'C_trueDPP_b16'
METHODS = ('LDA_G1', 'COB', 'MTD', HEURISTIC, CLIMB, B1, B8, B16, 'LDA_trueDPP')
TOPK_METHODS = frozenset((HEURISTIC, B1, B8, B16))
EXPECTED_CHUNKS = tuple((arm, seed, method) for arm in HORIZONS for seed in SEEDS for method in METHODS)
PRIMARY_WINDOWS = {'legacy': 'full512', 'rf': 'pass_window'}
PAIRINGS = tuple((method, baseline) for method, baselines in (
    (B16, (CLIMB, 'MTD', HEURISTIC, 'LDA_G1')),
    (B8, (HEURISTIC, 'MTD', CLIMB)),
    (B1, ('MTD',)),
) for baseline in baselines)
WIN_METRICS = ('delay_penalty_s', 'mean_backlog_mbit', 'bs_energy_j_per_bs_frame')
PROFILE_FIELDS = ('decision_mean_ms', 'decision_p95_ms', 'decision_le_150_ms_rate',
                  'dnn_forward_ms', 'bs_opt_ms', 'leo_opt_ms', 'other_ms')
REPORT_FILES = ('summary.csv', 'summary.json', 'method_summary.csv', 'pair_differences.csv',
                'pair_differences.json', 'report.md')

SYSTEM_COLUMNS = (
    ('delay_penalty_s', '时延惩罚 s', 3),
    ('mean_backlog_mbit', '总积压 Mbit', 2),
    ('bs_backlog_mean_mbit', 'BS 积压 Mbit', 2),
    ('sat_backlog_mean_mbit', 'SAT 积压 Mbit', 2),
    ('final_backlog_mbit', '末帧总积压 Mbit', 2),
    ('bs_energy_j_per_bs_frame', 'BS 能耗 J/站/帧', 2),
    ('bs_over_180_j_rate', '>180 J 站帧 %', 2),
    ('bs_virtual_mean_j', 'BS 虚拟队列均值 J', 2),
    ('bs_virtual_final_j', 'BS 虚拟队列末帧 J', 2),
)
RUNTIME_COLUMNS = (
    ('leo_jain', '三站 Jain', 4),
    ('mean_leo_users', '上星人数/帧', 2),
    ('mean_candidate_count', '候选数/帧', 2),
    ('decision_mean_ms', '决策均值 ms', 2),
    ('decision_p95_ms', '决策 P95 ms', 2),
    ('frame_elapsed_mean_ms', '闭环每帧墙钟 ms', 2),
    ('decision_le_150_ms_rate', '≤150 ms 帧 %', 2),
)
PERCENT_METRICS = frozenset(('bs_over_180_j_rate', 'decision_le_150_ms_rate'))
INTERVAL_METRICS = (*METRIC_KEYS, *EXTRA_METRICS, *NEW_METRICS, 'frame_elapsed_mean_ms',
                    'frame_elapsed_total_s', 'backlog_gt_1_bit_rate')


def summarize(chunks):
    """Validate the complete pairing and compute one independent observation per seed and window."""
    expected = set(EXPECTED_CHUNKS)
    if set(chunks) != expected:
        raise ValueError(f'incomplete unified pairing, missing {sorted(expected - chunks.keys())}, '
                         f'extra {sorted(chunks.keys() - expected)}')
    seed_rows = []
    windows = {}
    for key in EXPECTED_CHUNKS:
        arm, seed, method = key
        frames = chunks[key]
        if len(frames) != HORIZONS[arm]:
            raise ValueError(f'incomplete closed-loop frames for {key}')
        frames = _queue_rows(frames)
        for row in summarize_rows(key, frames, 'unified_fast_kkt'):
            selected = frames[row['frame_start']:row['frame_stop_exclusive']]
            additional_summary(row, selected, 'topk' if method in TOPK_METHODS else 'unified_fast_kkt')
            elapsed = [frame['frame_elapsed_ms'] for frame in selected]
            row['frame_elapsed_mean_ms'] = fmean(elapsed)
            row['frame_elapsed_total_s'] = sum(elapsed) / 1000
            seed_rows.append(row)
            windows.setdefault((arm, row['window']), {}).setdefault(method, {})[seed] = row

    grouped, pairs = [], []
    for (arm, window), methods in windows.items():
        for method, seeds in methods.items():
            for metric in INTERVAL_METRICS:
                values = {seed: row[metric] for seed, row in seeds.items() if row.get(metric) is not None}
                if values:
                    grouped.append(dict(arm=arm, window=window, method=method, metric=metric,
                                        **describe(values)))
        for first, second in PAIRINGS:
            differences = {
                metric: {seed: methods[first][seed][metric] - methods[second][seed][metric]
                         for seed in SEEDS}
                for metric in WIN_METRICS
            }
            joint = [seed for seed in SEEDS if all(differences[key][seed] < 0 for key in WIN_METRICS)]
            for metric, values in differences.items():
                if any(not isfinite(value) for value in values.values()):
                    raise ValueError(f'nonfinite paired {arm}/{window} {first} - {second} {metric}')
                wins = [seed for seed, value in values.items() if value < 0]
                ties = [seed for seed, value in values.items() if value == 0]
                losses = [seed for seed, value in values.items() if value > 0]
                stats = describe(values)
                ci = ('below_zero' if stats['ci95_high'] < 0 else
                      'above_zero' if stats['ci95_low'] > 0 else 'includes_zero')
                pairs.append(dict(arm=arm, window=window, first=first, second=second, metric=metric,
                                  **stats, ci95_direction=ci, wins=len(wins), ties=len(ties),
                                  losses=len(losses), win_seeds=wins, tie_seeds=ties,
                                  loss_seeds=losses, joint_wins=len(joint), joint_win_seeds=joint,
                                  **{f'delta_seed_{seed}': values[seed] for seed in SEEDS}))
    return seed_rows, grouped, pairs


def _mean_sd(row, digits, scale=1):
    if row is None:
        return '—'
    mean, std, n = row['mean'], row['std'], row['n']
    polled = f'{mean * scale:.{digits}f}'
    if std is not None:
        polled += f' ± {std * scale:.{digits}f}'
    return polled if n == len(SEEDS) else f'{polled} (n={n})'


def _metric_table(stats, arm, window, columns):
    def value(method, key, digits):
        return _mean_sd(stats.get((arm, window, method, key)), digits,
                        100 if key in PERCENT_METRICS else 1)

    return table(('方法', *(label for _, label, _ in columns)),
                 ([method, *(value(method, key, digits) for key, _, digits in columns)]
                  for method in METHODS))


def _paired_table(pairs, arm, window):
    def interval(row):
        return f'{row["mean"]:+.4f} [{row["ci95_low"]:+.4f}, {row["ci95_high"]:+.4f}]'

    displays = []
    for first, second in PAIRINGS:
        rows = [pairs[arm, window, first, second, metric] for metric in WIN_METRICS]
        displays.append((first, second, *(interval(row) for row in rows),
                         *(f'{row["wins"]}/5' for row in rows), f'{rows[0]["joint_wins"]}/5'))
    return table(('方法 A', '基线 B', 'Δ时延 s [95% CI]', 'Δ平均总积压 Mbit [95% CI]',
                  'Δ能耗 J/站/帧 [95% CI]', '时延胜场', '积压胜场', '能耗胜场', '三项同胜'),
                 displays)


def _profile_lines(profile):
    methods = profile['methods']
    if set(methods) != set(METHODS):
        raise ValueError('unified isolated timing requires all nine methods')
    return table(('方法', '均值 ms', 'P95 ms', '≤150 ms', 'DNN ms', 'BS 求解 ms',
                  'LEO 求解 ms', '其余 ms'), (
                      [method, *(f'{methods[method][key]:.2%}' if key in PERCENT_METRICS
                                 else f'{methods[method][key]:.2f}' for key in PROFILE_FIELDS)]
                      for method in METHODS))


def render_report(grouped, paired, offline, profile, manifest):
    stats = {(row['arm'], row['window'], row['method'], row['metric']): row for row in grouped}
    pairs = {(row['arm'], row['window'], row['first'], row['second'], row['metric']): row
             for row in paired}
    metrics = offline['metrics_by_seed']
    if {str(seed) for seed in SEEDS} != set(metrics):
        raise ValueError('offline validation requires all five initializations')
    lines = [
        '# 3 BS × 10 UE 五种子统一正式实验', '',
        '九种方法均使用同一版 KKT 资源求解器，以环境种子 42、123、456、789、1000 配对。'
        'Legacy 工作量为每用户 12 ± 3 Mbit。RF 使用冻结 SpaceAgentEnv 协议，过顶窗口为第 34 至 107 帧，'
        '均按从零开始的帧号计。LDA_G1 和 LDA_trueDPP 允许闭环在线学习。'
        'Pooled Top-k 冻结离线权重，RF 直接迁移。', '',
        '## Phase 0 · 联合模型离线排序', '',
        '三条独立 legacy 老师轨迹 7042、7123、7456 各贡献 448 帧训练和 64 帧验证。'
        '五个初始化共用这 1,344 帧训练集和 192 帧验证集。'
        '模型为 36,353 参数的等变网络，使用 α=0.25、γ=0、Adam（学习率 0.001），训练 50 轮。'
        '最佳 checkpoint 依次比较验证 PR-AUC、Top-5 Precision 和最早轮次。'
        'PR-AUC 使用 Average Precision。', '',
    ]
    lines += table(('初始化种子', '最佳轮次', *RANK_HEADERS), (
        [seed, metrics[str(seed)].get('best_epoch', '—'),
         *(f'{metrics[str(seed)][key]:.5f}' for key in RANK_METRICS)]
        for seed in SEEDS))
    lines += [
        '## Phase 1 · 闭环主表', '',
        '每个数值为五个种子的等权均值 ± 样本标准差。时延为每帧加权完成时延惩罚再取窗口均值。'
        '积压为全网窗口平均或窗口末帧总值。BS 能耗以站帧为单位，>180 J 为严格超过阈值的站帧比例。'
        '虚拟能量队列为三站均值。Jain 从窗口内三站累计上星用户数计算，无上星时显示 —。'
        '闭环每帧墙钟包含环境步骤、在线学习及审计开销，决策耗时单独列示。', '',
    ]
    for arm, primary in PRIMARY_WINDOWS.items():
        lines += [f'### {arm} · {primary}', '']
        lines += _metric_table(stats, arm, primary, SYSTEM_COLUMNS)
        lines += _metric_table(stats, arm, primary, RUNTIME_COLUMNS)
    lines += [
        '## 五种子配对差与胜场', '',
        'Δ 定义为同一环境种子下 A 减 B。均值与未作多重比较调整的双侧 95% Student-t 区间'
        '基于五个种子差值（自由度 4）。负值表示时延、积压或能耗下降。'
        '区间跨零时保留差异方向的不确定性。三项同胜要求同一个种子三项均严格更低，零差计为平局。'
        'CSV 中的五个 delta_seed 列给出所有未舍入配对值。', '',
    ]
    for arm, primary in PRIMARY_WINDOWS.items():
        lines += [f'### {arm} · {primary}', '']
        lines += _paired_table(pairs, arm, primary)
    lines += [
        '## Phase 2 · 九种方法的独占实时延迟', '',
        'Legacy 种子 42 的前 32 帧，在通过宿主 GPU gate 的指定 RTX 4090 和同一物理核心上单进程串行测量。'
        '分项为每帧平均值，DNN 含特征组装与前向推理。'
        '32 帧的外生输入、动作和后状态按 Phase 1 同方法逐帧复核。', '',
    ]
    lines += _profile_lines(profile)
    lines += [
        '## 补充窗口', '',
        'Legacy 为前半（0–255）和后半（256–511）。RF 为全段（0–127）和过顶后（108–127）。'
        '所有窗口的完整均值、样本标准差与配对结果见随附 CSV 和 JSON。', '',
    ]
    condensed = tuple(col for col in (*SYSTEM_COLUMNS, *RUNTIME_COLUMNS)
                      if col[0] in (*WIN_METRICS, 'leo_jain', 'decision_mean_ms', 'decision_le_150_ms_rate'))
    for arm, primary in PRIMARY_WINDOWS.items():
        for window in window_bounds(arm, HORIZONS[arm]):
            if window != primary:
                lines += [f'### {arm} · {window}', '']
                lines += _metric_table(stats, arm, window, condensed)
    lines += ['## 完整性', '']
    scalar = ((key, value) for key, value in manifest.get('validation', {}).items()
              if isinstance(value, (int, float, bool, str)))
    lines += table(('校验项', '值'), scalar)
    lines += [
        '[逐种子汇总](summary.csv) · [按方法和窗口汇总](method_summary.csv) · '
        '[逐种子配对差和区间](pair_differences.csv) · [校验清单](manifest.json)', '',
    ]
    return '\n'.join(lines)


def publish_statistics(output, chunks, offline, profile, manifest):
    """Atomically publish five-seed tables. The orchestrator publishes the final manifest."""
    output = Path(output)
    seed_rows, grouped, paired = summarize(chunks)
    report = render_report(grouped, paired, offline, profile, manifest)
    summary = {'rows': seed_rows, 'method_intervals': grouped, 'seeds': list(SEEDS),
               'methods': list(METHODS)}
    pairs = {'rows': paired, 'difference': 'first - second', 'seeds': list(SEEDS),
             'confidence_level': 0.95, 'interval': 'two-sided paired Student-t',
             'multiplicity_adjustment': 'none'}
    write_csv(output / 'summary.csv', seed_rows)
    atomic_json(output / 'summary.json', summary)
    write_csv(output / 'method_summary.csv', grouped)
    write_csv(output / 'pair_differences.csv', paired)
    atomic_json(output / 'pair_differences.json', pairs)
    atomic_bytes(output / 'report.md', report.encode('utf-8'))
    return seed_rows, grouped, paired
