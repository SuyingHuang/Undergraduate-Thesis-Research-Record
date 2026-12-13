"""Render Phase 3C learning figures from the formal CSVs.

Run with python3 -B -m analysis.phase3c_figures_learning from the project root.
The exported tables use zero-based, half-open frame intervals.
"""

import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analysis.phase3a_figures import _caption, _figure, _legend, _number, _save
from analysis.phase3b_figures import COLORS
from analysis.phase3c_inputs import ANCHOR, FACTOR, METHODS, OUT, SCENARIOS, SD, binding
from analysis.phase11_metrics import _stats


FRAMES, WIDTH = 512, 64
STARTS = np.arange(0, FRAMES, WIDTH)
CENTERS = STARTS + (WIDTH - 1) / 2
BINDINGS = tuple(binding(r) for r in range(10))
SEEDS = tuple(dict.fromkeys(row['model_seed'] for row in BINDINGS))
PAIRS = tuple(tuple(row['replicate_id'] for row in BINDINGS if row['model_seed'] == seed)
              for seed in SEEDS)
CODE = {method: f'M{i}' for i, method in enumerate(METHODS)}
REFERENCES = tuple(METHODS[i] for i in (7, 3, 4))
STEMS = (
    '01_learning_online_quota_architecture', '02_learning_factorial_design',
    '03_learning_self_commit', '04_learning_quota_head_sd',
    '05_learning_feature_and_quota_drift', '06_learning_count_trajectories',
)
MATRIX, FEATURE, QUOTA, HISTORY = (
    'algorithm_matrix.csv', 'feature_drift.csv', 'quota_drift.csv', 'quota_update_history.csv',
)
MATRIX_FIELDS = ('code', 'method', 'total', 'allocation', 'features', 'quota',
                 'backbone_updates', 'quota_updates', 'primary', 'factorial')
KEYS = ('scenario', 'method', 'replicate_id', 'frame')
SCOPE = 'Block means give equal weight to 8 scenarios and 2 paired environments per model.'
CI = ('Shading shows pointwise two-sided 95% Student t intervals across 5 model means '
      '(df = 4). Smaller n is marked.')
FRAME_SAMPLE = 'Complete frame series contribute 5,120 observations per method and 64-frame block.'


def _rows(out, name, fields):
    with (out / name).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        missing = set(fields).difference(header)
        if missing or len(set(header)) != len(header) or '' in header:
            raise ValueError(f'{name}: invalid header, missing columns {sorted(missing)}')
        for row in reader:
            where = f'{name}:{reader.line_num}'
            if None in row or None in row.values():
                raise ValueError(f'{where}: row width differs from header')
            yield where, row


def _matrix(out):
    cells = {}
    for where, row in _rows(out, MATRIX, MATRIX_FIELDS):
        method = row['method']
        if (method not in CODE or method in cells
                or row['code'].strip().upper() not in (CODE[method], CODE[method][1:])):
            raise ValueError(f'{where}: invalid or duplicate method code for {method!r}')
        cells[method] = {field: row[field] for field in MATRIX_FIELDS}
    if set(cells) != set(METHODS):
        raise ValueError(f'{MATRIX}: expected the full 16-method inventory')
    return cells


def _blocks(out, name, methods, fields, *, events=False):
    """Read the plotted treatments, with one observation per matched job and frame."""
    shape = (len(methods), len(SCENARIOS), len(BINDINGS), FRAMES)
    seen = np.zeros(shape, dtype=bool)
    values = np.full((*shape, len(fields)), np.nan)
    order = {method: i for i, method in enumerate(methods)}
    required = KEYS if events else (*KEYS, 'model_seed')
    for where, row in _rows(out, name, (*required, *fields)):
        method = row['method']
        if method not in CODE:
            raise ValueError(f'{where}: unknown method {method!r}')
        if method not in order:
            continue
        r, frame = int(row['replicate_id']), int(row['frame'])
        scenario = row['scenario']
        if not (scenario in SCENARIOS and 0 <= r < len(BINDINGS) and 0 <= frame < FRAMES):
            raise ValueError(f'{where}: invalid source key')
        key = (order[method], SCENARIOS.index(scenario), r, frame)
        identity = BINDINGS[r]
        if seen[key] or any(int(row[field]) != expected
                            for field, expected in identity.items() if field in row):
            raise ValueError(f'{where}: duplicate frame or inconsistent seed binding')
        seen[key] = True
        values[key] = [_number(row[field]) for field in fields]
    if not events and not seen.all():
        raise ValueError(f'{name}: expected {seen.size} frame rows for the plotted methods, '
                         f'found {seen.sum()}')
    return (values.reshape(*shape[:-1], len(STARTS), WIDTH, len(fields)),
            seen.reshape(*shape[:-1], len(STARTS), WIDTH))


def _summaries(source, methods, metrics, values, seen):
    """Average observations within each block, then scenarios, environments and models."""
    counts = np.isfinite(values).sum(axis=4)
    complete = (counts > 0) & (counts == seen.sum(axis=4)[..., None])
    blocks = np.divide(np.nansum(values, axis=4), counts,
                       out=np.full_like(counts, np.nan, dtype=float), where=complete)
    for m, method in enumerate(methods):
        for b, start in enumerate(STARTS):
            for j, (metric, _, unit, fields) in enumerate(metrics):
                observations = counts[m, :, :, b, j]
                scenario_rep = blocks[m, :, :, b, j]
                scopes = [(s, scenario_rep[i:i + 1], observations[i:i + 1])
                          for i, s in enumerate(SCENARIOS)]
                scopes.append(('all', scenario_rep, observations))
                for scenario, data, samples in scopes:
                    rep = data.mean(axis=0)
                    model = tuple(rep[list(pair)].mean() for pair in PAIRS)
                    stats = _stats(model)
                    yield dict(
                        source_csv=source, source_columns=fields, scenario=scenario,
                        case_count=len(data), method=method, code=CODE[method],
                        start_frame=int(start), stop_frame=int(start) + WIDTH,
                        metric=metric, unit=unit, n_observations=int(samples.sum()),
                        n_scenario_replicates=int(np.isfinite(data).sum()),
                        n_replicates=int(np.isfinite(rep).sum()),
                        **{k: stats[k] for k in ('n', 'mean', 'std', 'ci95_low', 'ci95_high')},
                        **{f'rep_{r}': float(v) if np.isfinite(v) else None for r, v in enumerate(rep)},
                        **{f'model_{s}': float(v) if np.isfinite(v) else None for s, v in zip(SEEDS, model)},
                    )


ERROR = (
    ('mae', 'Mean absolute error', 'users per frame', 'target_k,selected_k'),
    ('bias', 'Signed bias', 'users per frame', 'target_k,selected_k'),
)
UPDATE = (
    ('loss', 'Quota cross-entropy loss', 'nats per station label', 'loss'),
    ('grad_norm', 'Gradient L2 norm before clipping', 'parameter-space gradient norm', 'grad_norm'),
    ('delta_norm', 'Parameter L2 change per update', 'parameter-space norm', 'delta_norm'),
)
HEAD_CHANGE = ('head_l2_relative', 'Relative parameter L2 distance from initialization', 'dimensionless', 'head_l2')
DRIFT = (
    ('cos_sites', 'Station-feature cosine similarity', 'dimensionless', 'cos_sites'),
    ('prob_tv', 'Quota probability total variation', 'dimensionless', 'prob_tv'),
)
COUNTS = (
    ('k0', 'Original count (K0)', 'optional users per frame', 'k0'),
    ('kq', 'Quota expectation sum (KQ)', 'optional users per frame', 'kq'),
    ('k4', 'Capacity-clipped fixed count (K4)', 'optional users per frame', 'k4'),
    ('selected_k', 'Committed count', 'optional users per frame', 'selected_k'),
)


def _architecture():
    fig, axes = _figure('Online actor and independent station-quota head', size=(13.6, 7.9),
                        top=.92, bottom=1.4 / 7.9, left=.04, right=.96)
    ax = axes[0, 0]
    ax.set(xlim=(0, 14), ylim=(0, 7.35))
    ax.set_axis_off()
    _box(ax, 4.65, 6.83, 'Decision state', 'Same input to both feature sources')
    _box(ax, 2.3, 5.50, 'Live features', 'Online site encoder and cross-site attention')
    _box(ax, 7, 5.50, 'Anchor features', 'Frozen copy of the initial feature modules')
    _box(ax, 2.3, 4.02, 'Actor outputs', 'User logits and original count (K0)')
    _box(ax, 7, 4.02, 'Independent quota head', 'Live or Anchor tokens → masked station probabilities')
    _box(ax, 4.65, 2.55, 'Allocate and search', 'K0 or KQ target, station quotas and user ranking')
    _box(ax, 4.65, 1.08, 'Verify and commit', 'Record optional selections by station')
    _box(ax, 11.65, 2.55, 'Shared replay batch', '64 frames with states and committed labels')
    _box(ax, 11.65, 4.02, 'Quota self-distillation (SD)', 'Masked cross-entropy and separate Adam step')
    _box(ax, 11.65, 1.08, 'Backbone self-distillation', 'Update the Live actor after commit')
    arrows = (
        ((4.10, 6.41), (2.3, 5.92)), ((5.20, 6.41), (7, 5.92)),
        ((2.3, 5.08), (2.3, 4.44)), ((4.04, 5.08), (6.30, 4.44)),
        ((7, 5.08), (7, 4.44)), ((2.3, 3.60), (4.10, 2.97)),
        ((7, 3.60), (5.20, 2.97)), ((4.65, 2.13), (4.65, 1.50)),
        ((6.60, 1.08), (8.36, 1.08), (8.36, 2.55), (9.70, 2.55)),
        ((11.65, 2.97), (11.65, 3.60)), ((11.65, 2.13), (11.65, 1.50)),
    )
    for path in arrows:
        _arrow(ax, *path)
    _arrow(ax, (9.70, 4.02), (8.95, 4.02), update=True)
    _arrow(ax, (11.65, .66), (11.65, .17), (.08, .17), (.08, 5.50), (.35, 5.50), update=True)
    _caption(fig, 'Dashed arrows show parameter updates. Quota SD recomputes detached features '
                  'after the backbone step, then updates only the quota head.',
             'KQ is the rounded sum of expected optional counts. Treatment settings are recorded in algorithm_matrix.csv.')
    return fig


def _box(ax, x, y, title, detail, *, edge='#8ba7b9'):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x - 1.95, y - .42), 3.90, .84, boxstyle='round,pad=0',
                                facecolor='#edf4f8', edgecolor=edge, linewidth=1))
    ax.text(x, y + .12, title, ha='center', va='center', fontsize=10, weight='semibold')
    ax.text(x, y - .15, detail, ha='center', va='center', fontsize=8)


def _arrow(ax, *path, update=False):
    color = '#8653a3' if update else '#526978'
    style = '--' if update else '-'
    if len(path) > 2:
        ax.plot(*zip(*path[:-1]), color=color, linestyle=style, linewidth=1)
    ax.annotate('', path[-1], path[-2], arrowprops=dict(
        arrowstyle='-|>', color=color, linestyle=style, linewidth=1, shrinkA=0, shrinkB=0,
    ))


def _cell(method):
    return dict(total_level='KQ' if method in FACTOR[4:] else 'K0',
                feature_level='Anchor' if method in ANCHOR else 'Live',
                quota_sd_level='On' if method in SD else 'Off')


def _factorial(matrix):
    fig, axes = _figure('Three-factor design for station quota allocation', size=(13.4, 5.8),
                        top=.87, bottom=1.4 / 5.8, left=.04, right=.96)
    ax = axes[0, 0]
    ax.set(xlim=(0, 19), ylim=(0, 4.5))
    ax.set_axis_off()
    for x, title in ((6.4, 'Original count (K0)'), (14.8, 'Quota expectation sum (KQ)')):
        ax.text(x, 4.14, title, ha='center', va='center', fontsize=12, weight='semibold')
        for dx, sd in ((-2, 'Off'), (2, 'On')):
            ax.text(x + dx, 3.40, f'Quota self-distillation {sd.lower()}', ha='center', fontsize=9)
    for y, feature in ((2.55, 'Live'), (1.30, 'Anchor')):
        ax.text(2.28, y, feature, ha='right', va='center', fontsize=10, weight='semibold')
    for method in FACTOR:
        cell = _cell(method)
        x = (6.4 if cell['total_level'] == 'K0' else 14.8) + (2 if method in SD else -2)
        y = 1.30 if method in ANCHOR else 2.55
        code = CODE[method]
        _box(ax, x, y, code, matrix[method]['method'],
             edge='#0072b2' if method in SD else '#8ba7b9')
    ax.text(9.5, .30, 'Reference methods    ' + '     ·     '.join(f'{CODE[m]} {m}' for m in REFERENCES),
            ha='center', va='center', fontsize=9)
    _caption(fig, 'Factors are target-count rule, quota feature source and online quota-head training.',
             'All eight cells use station allocation and share the Phase 3C scenario and replicate design.')
    return fig


PALETTE = tuple(COLORS[m] for m in ('Station_K0', 'Station_QSum', 'Global_QSum', 'Gated_DropDuplicate'))
MARKERS = ('o', 's', 'D', '^')
STYLES = ('-', '--', '-.', ':')


def _line(ax, index, table, metric, method, label):
    rows = [table[metric, method, int(start)] for start in STARTS]
    mean, lo, hi = (np.array([row[key] if row[key] is not None else np.nan for row in rows])
                    for key in ('mean', 'ci95_low', 'ci95_high'))
    color = PALETTE[index]
    handle, = ax.plot(CENTERS, mean, label=label, color=color, linestyle=STYLES[index],
                      marker=MARKERS[index], markersize=3.4, linewidth=1.2)
    ax.fill_between(CENTERS, lo, hi, color=color, alpha=.13, linewidth=0)
    for x, y, row in zip(CENTERS, mean, rows):
        if 0 < row['n'] < len(SEEDS):
            ax.annotate(f"n={row['n']}", (x, y), xytext=(2, 4), textcoords='offset points',
                        fontsize=7, color=color)
    return handle


def _curve_layout(title, rows, cols, size):
    fig, axes = _figure(title, rows, cols, size, top=.82, bottom=1.48 / size[1],
                        left=.085, right=.975, wspace=.32, hspace=.45)
    for ax in axes.flat:
        ax.set(xlim=(0, FRAMES), xticks=[0, 128, 256, 384, 511])
    for ax in axes[-1]:
        ax.set_xlabel('Frame index (64-frame block centers)')
    return fig, axes


def _pooled(rows):
    return {(row['metric'], row['method'], row['start_frame']): row
            for row in rows if row['scenario'] == 'all'}


def _factor_curves(rows, metrics, title, detail):
    table = _pooled(rows)
    fig, axes = _curve_layout(title, 2, 2, (13.6, 7.6))
    handles = []
    for col, methods in enumerate((FACTOR[:4], FACTOR[4:])):
        axes[0, col].set_title(('Original count (K0)', 'Quota expectation sum (KQ)')[col])
        for i, (metric, label, unit, _) in enumerate(metrics):
            ax = axes[i, col]
            ax.set_ylabel(f'{label}\n({unit})')
            if metric == 'bias':
                ax.axhline(0, linewidth=.8, color='#717782')
            for j, method in enumerate(methods):
                handle = _line(ax, j, table, metric, method, f'{CODE[method]} {method}')
                if i == 0:
                    handles.append(handle)
    _legend(fig, handles, [h.get_label() for h in handles], 4, y=.938)
    _caption(fig, detail, f'{FRAME_SAMPLE} {SCOPE}', CI)
    return fig


def _training(rows):
    table = _pooled(rows)
    fig, axes = _curve_layout('Online quota-head self-distillation', 2, 2, (13.5, 7.6))
    for ax, (metric, label, unit, _) in zip(axes.flat, (*UPDATE, HEAD_CHANGE)):
        ax.set_title(label)
        ax.set_ylabel(unit.capitalize())
        for i, method in enumerate(SD):
            _line(ax, i, table, metric, method, f'{CODE[method]} {method}')
    _legend(fig, *axes[0, 0].get_legend_handles_labels(), 4, y=.932)
    counts = [row['n_observations'] for row in table.values() if row['metric'] == 'loss']
    _caption(fig, f'Each method/block has {min(counts):,}–{max(counts):,} post-commit update records '
                  'and 5,120 decision frames. The decision-frame L2 distance is divided by the '
                  'initial parameter L2 norm.',
             SCOPE, CI)
    return fig


def _counts(rows):
    table = _pooled(rows)
    fig, axes = _curve_layout('Optional-user count forecasts and committed counts', 4, 2, (13.6, 11.6))
    for i, (ax, method) in enumerate(zip(axes.flat, FACTOR)):
        ax.set_title(f'{CODE[method]} {method}')
        if i % 2 == 0:
            ax.set_ylabel('Optional users per frame')
        for j, (metric, label, _, _) in enumerate(COUNTS):
            _line(ax, j, table, metric, method, label)
    limits = [ax.get_ylim() for ax in axes.flat]
    for ax in axes.flat:
        ax.set_ylim(min(lo for lo, _ in limits), max(hi for _, hi in limits))
    _legend(fig, *axes[0, 0].get_legend_handles_labels(), 4, y=.928)
    _caption(fig, 'K0, KQ and K4 use pre-commit counts where recorded. The committed count is the '
                  'realized optional satellite selection. Unavailable series have gaps.',
             f'{FRAME_SAMPLE} {SCOPE}', CI)
    return fig


def _write(directory, stem, rows):
    with (directory / f'{stem}.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(out=None):
    out = OUT if out is None else Path(out)
    matrix = _matrix(out)
    architecture = [dict(source_csv=MATRIX, **matrix[m],
                         implementation='analysis/phase3c_policy.py,analysis/phase3c_online.py,'
                                        'analysis/phase3b_model.py')
                    for m in FACTOR]
    design = [dict(source_csv=MATRIX, **matrix[m], **_cell(m)) for m in FACTOR]
    design.extend(dict(source_csv=MATRIX, **matrix[m]) for m in REFERENCES)

    fields = ('target_k', 'selected_k', 'k0', 'kq', 'k4', 'head_l2')
    quota, seen = _blocks(out, QUOTA, FACTOR, fields)
    error = quota[..., 0] - quota[..., 1]
    errors = list(_summaries(QUOTA, FACTOR, ERROR, np.stack((abs(error), error), axis=-1), seen))
    counts = list(_summaries(QUOTA, FACTOR, COUNTS, quota[..., [2, 3, 4, 1]], seen))
    heads = [FACTOR.index(m) for m in SD]
    training = list(_summaries(QUOTA, SD, (HEAD_CHANGE,), quota[heads, ..., 5:6], seen[heads]))
    updates, present = _blocks(out, HISTORY, SD, tuple(m[0] for m in UPDATE), events=True)
    training.extend(_summaries(HISTORY, SD, UPDATE, updates, present))
    features, present = _blocks(out, FEATURE, FACTOR, tuple(m[0] for m in DRIFT))
    drift = list(_summaries(FEATURE, FACTOR, DRIFT, features, present))

    figures = (
        (_architecture, (), architecture),
        (_factorial, (matrix,), design),
        (_factor_curves, (errors, ERROR, 'Agreement with each method’s own committed count',
                         'Error is the applied target count minus the optional count committed by '
                         'that method on the same frame. Positive bias means overprediction.'), errors),
        (_training, (training,), training),
        (_factor_curves, (drift, DRIFT, 'Station-feature and quota-distribution drift',
                         'Cosine and total variation are the logged same-state measures. '
                         'Total variation is half the L1 distance between quota distributions.'), drift),
        (_counts, (counts,), counts),
    )
    directory = out / 'figures'
    if directory.is_symlink():
        raise ValueError(f'Figure directory is a symlink: {directory}')
    directory.mkdir(exist_ok=True)
    names = [stem + suffix for stem in STEMS for suffix in ('.pdf', '.png', '.csv')]
    for name in names:
        if (directory / name).is_symlink():
            raise ValueError(f'Figure destination is a symlink: {directory / name}')
    previous = os.environ.get('MPLCONFIGDIR')
    with TemporaryDirectory(prefix='.phase3c_learning-', dir=directory) as temporary:
        stage = Path(temporary)
        os.environ['MPLCONFIGDIR'] = temporary
        try:
            import matplotlib

            matplotlib.use('Agg')
            with matplotlib.rc_context({'pdf.fonttype': 42, 'font.size': 9}):
                for stem, (draw, args, rows) in zip(STEMS, figures, strict=True):
                    _save(draw(*args), stage, stem)
                    _write(stage, stem, rows)
            for name in names:
                (stage / name).replace(directory / name)
        finally:
            if previous is None:
                os.environ.pop('MPLCONFIGDIR', None)
            else:
                os.environ['MPLCONFIGDIR'] = previous
    return directory


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    print(f'Wrote {len(STEMS)} PDF, 300 dpi PNG and CSV sets to {run()}')


if __name__ == '__main__':
    main()
