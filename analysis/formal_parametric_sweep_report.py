"""Stream formal sweep frames into paired seed summaries, plots, and a report."""
from __future__ import annotations

from collections import defaultdict
from io import BytesIO
from itertools import combinations
from pathlib import Path
from statistics import fmean

from analysis.run_scale_3x10_true_dpp import describe, window_bounds
from analysis.run_solver_objective_audit import atomic_bytes, digest, write_csv

WINDOWS = ('full512', 'second_half')
METRICS = {
    'delay_penalty_s': 'Mean real delay penalty (s/task)',
    'mean_backlog_mbit': 'Total backlog (Mbit)',
    'bs_energy_j_per_bs_frame': 'BS energy (J/station/frame)',
    'leo_jain': 'Jain index across 3 BSs',
    'decision_ms': 'Decision wall time (ms)',
}
AUXILIARY = {
    'network_delay_penalty_sum_s': 'Network delay penalty sum (s/frame)',
    'frame_elapsed_ms': 'Closed-loop frame wall time (ms)',
}
AXES = {
    'Exp1_J': ('UEs per BS', 1), 'Exp2_L': ('Mean task size (Mbit)', 1e6),
    'Exp3_fUE': ('UE frequency cap (GHz)', 1e9), 'Exp4_K': ('Delay weight Kp', 1),
    'Exp5_UAV': ('UAV relay', 1), 'Exp6_Bc': ('BS bandwidth (MHz)', 1e6),
    'Exp7_Bsat': ('Satellite bandwidth (MHz)', 1e6),
}
QUESTIONS = {
    'Exp1_J': '用户规模', 'Exp2_L': '任务负载', 'Exp3_fUE': 'UE 计算能力',
    'Exp4_K': '时延罚权重', 'Exp5_UAV': 'UAV 中继开关',
    'Exp6_Bc': 'C 波段带宽', 'Exp7_Bsat': '卫星带宽',
}


def seed_metrics(records, workers):
    if len(records) != 512:
        raise ValueError('formal seed statistics require 512 frames')
    bounds = window_bounds('legacy', len(records))
    windows = {}
    for name in WINDOWS:
        start, stop = bounds[name]
        rows = records[start:stop]
        counts = [sum(row['leo_users_by_bs'][bs] for row in rows) for bs in range(3)]
        delay = fmean(row['cost_mean_seconds'] for row in rows)
        windows[name] = {
            'delay_penalty_s': delay,
            'network_delay_penalty_sum_s': delay * sum(map(len, rows[0]['workload_bits'])),
            'mean_backlog_mbit': fmean(row['backlog_total_mbit'] for row in rows),
            'bs_energy_j_per_bs_frame': fmean(e for row in rows for e in row['bs_node_energy_j']),
            'leo_jain': sum(counts) ** 2 / (3 * sum(n ** 2 for n in counts)) if any(counts) else None,
            'decision_ms': fmean(row['decision_ms'] for row in rows),
            'frame_elapsed_ms': fmean(row['frame_elapsed_ms'] for row in rows),
            'workers_configured': workers,
        }
    return windows


def seed_interval(values, seeds):
    kept = {seed: values[seed] for seed in seeds if values.get(seed) is not None}
    interval = describe(kept)
    interval.pop('values_by_seed')
    return {**interval, **{f'seed_{seed}': kept.get(seed) for seed in seeds}}


def paired_interval(left, right, seeds, *, higher_better=False):
    differences = {seed: left[seed] - right[seed] for seed in seeds
                   if left.get(seed) is not None and right.get(seed) is not None}
    interval = seed_interval(differences, seeds)
    sign = 1 if higher_better else -1
    wins = sum(sign * delta > 0 for delta in differences.values())
    ties = sum(delta == 0 for delta in differences.values())
    return {**interval, 'wins': wins, 'ties': ties, 'losses': len(differences) - wins - ties,
            'wins_over_5': f'{wins}/5', 'undefined_pairs': len(seeds) - len(differences)}


def group_statistics(exp, values, methods, seeds, observations):
    summary, pairs = [], []
    for value in values:
        for window in WINDOWS:
            for metric in (*METRICS, *AUXILIARY):
                by_method = {method: {seed: observations[exp, value, seed, method][window][metric]
                                      for seed in seeds} for method in methods}
                common = {'exp': exp, 'param_val': value, 'window': window, 'metric': metric}
                for method, by_seed in by_method.items():
                    stats = seed_interval(by_seed, seeds)
                    summary.append({**common, 'method': method, **stats,
                                    'mean_plus_minus_sample_sd': None if stats['std'] is None else
                                    f'{stats["mean"]:.10g} ± {stats["std"]:.10g}',
                                    **{f'workers_seed_{seed}':
                                       observations[exp, value, seed, method][window]['workers_configured']
                                       for seed in seeds}})
                for left, right in combinations(methods, 2):
                    paired = paired_interval(by_method[left], by_method[right], seeds,
                                             higher_better=(metric == 'leo_jain'))
                    pairs.append({**common, 'method_a': left, 'method_b': right, **paired})
    return summary, pairs


def figure(output, exp, values, methods, window, summary):
    import matplotlib.pyplot as plt

    axis_label, divisor = AXES[exp]
    x = [value / divisor for value in values]
    rows = {(r['method'], r['param_val'], r['metric']): r for r in summary if r['window'] == window}
    colors = ('#1b4e7b', '#666666', '#85542c', '#007d65', '#893573', '#b84a16', '#406321')
    markers = ('o', 's', '^', 'D', 'v', 'P', 'X')
    fig, panels = plt.subplots(2, 3, figsize=(13, 7.8))
    try:
        for ax, (metric, label) in zip(panels.flat, METRICS.items()):
            if exp == 'Exp4_K':
                ax.set_xscale('log')
            ax.set_xticks(x, ['Off', 'On'] if exp == 'Exp5_UAV' else [f'{v:g}' for v in x])
            ax.set_xlabel(axis_label)
            ax.set_ylabel(label)
            ax.grid(axis='y', alpha=0.25)
            for method, color, marker in zip(methods, colors, markers, strict=True):
                stats = [rows[method, value, metric] for value in values]
                means = [r['mean'] if r['mean'] is not None else float('nan') for r in stats]
                ax.plot(x, means, label=method, color=color, marker=marker, markersize=4, linewidth=1.25)
                with_ci = [(val, r['mean'], r['half_width']) for val, r in zip(x, stats, strict=True)
                           if r['half_width'] is not None]
                if with_ci:
                    xs, ys, errors = zip(*with_ci)
                    ax.errorbar(xs, ys, yerr=errors, color=color, fmt='none', capsize=2, linewidth=0.8)
        panels.flat[-1].set_axis_off()
        handles, labels = panels.flat[0].get_legend_handles_labels()
        panels.flat[-1].legend(handles, labels, loc='center left', frameon=False, fontsize=9)
        fig.suptitle(f'{exp} · {window} · Pointwise 95% Student-t intervals')
        fig.tight_layout()
        paths = []
        for extension in ('png', 'pdf'):
            path = output / f'{window}.{extension}'
            with BytesIO() as buf, plt.rc_context({'pdf.fonttype': 42}):
                fig.savefig(buf, format=extension, dpi=320, bbox_inches='tight')
                atomic_bytes(path, buf.getvalue())
            paths.append(path)
        return paths
    finally:
        plt.close(fig)


def adjacent_events(rows, *, left_better_sign=-1):
    """Describe observed sign reversals and the loss of a preceding advantage."""
    reversals, loss_points = [], []
    for previous, current in zip(rows, rows[1:]):
        old, new = previous['mean'], current['mean']
        if old is None or new is None:
            continue
        if old * new < 0:
            reversals.append((previous, current))
        if old * left_better_sign > 0 and new * left_better_sign <= 0:
            loss_points.append((previous, current))
    return reversals, loss_points


def stat_text(row):
    if row['mean'] is None:
        return '未定义（n=0）'
    if row['std'] is None:
        return f'{row["mean"]:.5g}（n={row["n"]}）'
    return (f'{row["mean"]:.5g} ± {row["std"]:.5g} '
            f'[{row["ci95_low"]:.5g}, {row["ci95_high"]:.5g}]')


def event_text(events):
    def excludes_zero(row):
        return row['ci95_low'] > 0 or row['ci95_high'] < 0

    return '；'.join(
        f'{a["param_val"]:g} → {b["param_val"]:g} '
        f'（差值 {stat_text(a)} → {stat_text(b)}，'
        f'{"两端点区间均排除零" if excludes_zero(a) and excludes_zero(b) else "至少一端区间含零"}）'
        for a, b in events) or '无'


def render_report(summaries, pair_rows, manifest):
    design = manifest['identity']['design']
    methods = design['methods']
    lines = [
        '# Legacy 七组五种子正式扫参', '',
        f'已验证 {len(manifest["chunks"])} 个完整闭环 chunk，共 '
        f'{sum(group["frames"] for group in manifest["groups"].values()):,} 帧。'
        '每个参数点按环境种子 42、123、456、789、1000 配对。所有方法使用同一外生工作量和信道轨迹。'
        'LDA_G1 使用原生在线更新。两种 A_equiv_pooled 方法使用固定归档权重。',
        '',
        '表格报告每种子的窗口值、跨种子均值 ± 样本标准差及点位双侧 Student-t 95% 区间。'
        '配对区间以每个种子的 A−B 为样本。时延、积压、能耗和耗时越低越好，Jain 越高越好。'
        '胜场按五个计划种子报告，未定义的 Jain 只减少有效 n。'
        '零上星的种子窗口 Jain 未定义，其余窗口按三站累计上星任务数计算。',
        '',
        '时延包括所有用户实际提交给环境的时延罚。平均值按任务计，另列每帧全网加总。'
        '积压是网络中 BS 和卫星队列的总 Mbit，能耗是 BS 新旧任务真实能耗的站帧均值。',
        '',
        '决策耗时来自闭环动作选择的墙钟时间，GPU 路径包含同步。'
        '闭环每帧耗时还包括信道、环境提交及适用的在线更新。'
        '多 worker 批次内，共享 GPU 的竞争与 CPU 调度都会影响实测。'
        'CSV 保留各种子对应批次的 worker 上限，所列墙钟时间包含当时的并发条件。',
        '',
        '各参数点、指标、方法配对及窗口的区间均未做多重比较校正。'
        '以下反转指相邻实测点的配对均值由正变负或由负变正。优势失效指先前负差变为零或正，'
        '只定位到相邻采样点。区间用于评估各点估计的不确定性。',
        '',
    ]
    for exp in design['group_order']:
        values = design['groups'][exp]['values']
        entry = manifest['groups'][exp]
        stats = {(row['window'], row['method'], row['param_val'], row['metric']): row
                 for row in summaries[exp]}
        comparisons = defaultdict(list)
        for row in pair_rows[exp]:
            comparisons[row['window'], row['method_a'], row['method_b'], row['metric']].append(row)
        lines.extend((f'## {exp} · {QUESTIONS[exp]}', '',
                      f'{entry["committed_chunks"]}/{entry["expected_chunks"]} chunk，'
                      f'{entry["frames"]:,} 帧。'
                      f' [汇总表]({exp}/summary.csv) · [种子配对]({exp}/pair_differences.csv) · '
                      f'[全 512 帧]({exp}/full512.pdf) · [后半窗口]({exp}/second_half.pdf)', ''))
        for window in WINDOWS:
            lines.extend((f'### {window}', '',
                          f'表中首末参数原值为 {values[0]:g} 和 {values[-1]:g}。'
                          '每个值括号内为点位 95% 区间。', '',
                          '| 方法 | 时延罚，首点 → 末点（s/任务） | 积压，首点 → 末点（Mbit） | '
                          '积压最高点（参数原值，Mbit） |',
                          '|---|---|---|---|'))
            for method in methods:
                delay = [stats[window, method, val, 'delay_penalty_s'] for val in values]
                backlog = [stats[window, method, val, 'mean_backlog_mbit'] for val in values]
                peak = max(backlog, key=lambda row: row['mean'])
                lines.append(f'| {method} | {stat_text(delay[0])} → {stat_text(delay[-1])} | '
                             f'{stat_text(backlog[0])} → {stat_text(backlog[-1])} | '
                             f'{peak["param_val"]:g}，{stat_text(peak)} |')
            lines.append('')
            if exp == 'Exp1_J':
                lines.extend(('| 方法 | 全网时延罚和，J 最小点 → J 最大点（s/帧） |', '|---|---|'))
                for method in methods:
                    endpoints = [stats[window, method, val, 'network_delay_penalty_sum_s']
                                 for val in (values[0], values[-1])]
                    lines.append(f'| {method} | {stat_text(endpoints[0])} → {stat_text(endpoints[1])} |')
                lines.append('')
            for pooled, baseline in (('A_equiv_pooled_topk_b8', 'Heuristic_satdelay_topk_b8'),
                                     ('A_equiv_pooled_topk_b16', 'C_trueDPP_b16'),
                                     ('A_equiv_pooled_topk_b16', 'LDA_G1'),
                                     ('A_equiv_pooled_topk_b16', 'MTD')):
                for metric, name in (('delay_penalty_s', '时延罚'), ('mean_backlog_mbit', '总积压')):
                    # CSV uses stable method order. Describe the contrast with the treatment first.
                    rows = comparisons[window, baseline, pooled, metric]
                    oriented = [dict(r, mean=-r['mean'], ci95_low=-r['ci95_high'],
                                     ci95_high=-r['ci95_low']) for r in rows]
                    reversals, losses = adjacent_events(oriented)
                    lines.append(f'- {pooled} − {baseline}，{name}。'
                                 f'首点 {stat_text(oriented[0])}，末点 {stat_text(oriented[-1])}。'
                                 f'反转 {event_text(reversals)}，优势失效 {event_text(losses)}。')
            lines.append('')
    transition = manifest.get('audit_transition')
    if transition:
        backup = transition.get('backup', {})
        preflight = transition.get('preflight', {})
        lines.extend((
            '## 数值审计迁移', '',
            '旧版绝对 1e-12 门禁把已消除的队列差分误差与最终分数残差混在一起，'
            '在 Kp=10 frame 411 和 Kp=100 frame 247 分别记录了 '
            '1.4210854715202004e-14 与 2.3874235921539366e-12 的解析/回放差；'
            '后者包含一个 3.637978807091713e-12 J 的 E_BS ULP。'
            '审计改为保留原三个预测状态 ULP 检查、解析与实际 Lyapunov/加权 PAoI 操作量级包络，'
            '以及 max(1e-12, 1e-12×scale) 混合容差，不改变解析或后验分数、奖励、训练、路由、搜索、资源、'
            '严格物理或 fallback。', '',
            f'旧身份 {transition["prior_identity_sha256"]} 下的 {preflight.get("preserved_chunks", 700)} '
            f'个已封存 chunk（{preflight.get("preserved_frames", 358400):,} 帧）保持原字节、原封印和原严格门禁，'
            f'只按旧固定阈值读回；新身份 {manifest["identity_sha256"]} 下的 '
            f'{transition.get("preflight", {}).get("current_chunks", 420)} 个 chunk 使用完整新见证。'
            '迁移前对每个已封存 (实验, 参数, 种子) 用例从未变输入独立重生成 512 帧，'
            '复核封印、内容、外生参考以及逐帧原始输入哈希和跨方法一致性。', '',
            f'旧 manifest 的不可变内容寻址备份为 [{backup.get("path", "")}]({backup.get("path", "")}) '
            f'（SHA-256 `{backup.get("sha256", transition["prior_manifest_sha256"])}`）；'
            '旧→新身份、保留清单和预检收据记录于 [manifest.json](manifest.json) 的 '
            '`audit_transition`。', ''))
    lines.extend(('## 可追溯性', '',
                  '权重、参数、代码 SHA-256、各批 RTX 4090 gate 凭据及逐组完成度见 [manifest.json](manifest.json)。',
                  ''))
    return '\n'.join(lines)


def publish(output, observations, manifest):
    output = Path(output)
    design = manifest['identity']['design']
    expected = {(exp, value, seed, method) for exp, spec in design['groups'].items()
                for value in spec['values'] for seed in design['seeds'] for method in design['methods']}
    if (design['mode'] != 'formal' or len(expected) != 1120 or set(observations) != expected
            or len(manifest['chunks']) != len(expected)):
        raise ValueError('cannot publish without the complete formal matrix')

    paths, summaries, pair_rows = [], {}, {}
    for exp in design['group_order']:
        group = output / exp
        if group.resolve() != group:
            raise ValueError(f'report group path is symlinked: {group}')
        group.mkdir(exist_ok=True)
        values = design['groups'][exp]['values']
        summary, pairs = group_statistics(exp, values, design['methods'], design['seeds'], observations)
        for name, rows in (('summary.csv', summary), ('pair_differences.csv', pairs)):
            path = group / name
            write_csv(path, rows)
            paths.append(path)
        for window in WINDOWS:
            paths.extend(figure(group, exp, values, design['methods'], window, summary))
        summaries[exp], pair_rows[exp] = summary, pairs
    path = output / 'report.md'
    atomic_bytes(path, render_report(summaries, pair_rows, manifest).encode('utf-8'))
    paths.append(path)
    return {str(path.relative_to(output)): digest(path) for path in paths}
