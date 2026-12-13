"""Read-only eight-figure renderer for the Phase-1.1 paper.

Run from the project root with::

    python -B -m analysis.phase11_figures

The module reads the formal ``summary.csv``, ``effects.csv`` and
``latency_profile.csv`` tables plus the sealed science inventory and chunks.
It never computes, rewrites or repairs a table: the only runtime writes are the
eight PDF/PNG figure pairs under ``OUT/figures``.  S2 hotspot migration is the
one figure that needs frame-level data and is still aggregated from the raw S2
trajectory in 16-frame bins.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path
import statistics
import sys

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / 'results/v2_physical_scaling_20261205/phase1_candidate_ablation_v2_5seed'
OLD = OUT.with_name('phase1_candidate_ablation_5seed')
SCIENCE = OUT / 'science.json'
FIGURES = OUT / 'figures'
OLD_SHA = 'cd9298372eda0303facb156679cfb37c31df80446993d1d9f151aecb8ba82477'

METHODS = (
    'Baseline',
    'MultiScale',
    'LoadAware',
    'MultiScale_LoadAware',
    'LoadAware_DropDuplicate',
    'MultiScale_LoadAware_DropDuplicate',
)
FORMAL_METHODS = METHODS[:4]
SEEDS = (42, 123, 456, 789, 1000)
SCENARIOS = ('legacy', 'S1', 'S2', 'S3')
FRAMES = {'legacy': 512, 'S1': 512, 'S2': 512, 'S3': 128}
T4_975 = 2.7764451051977934

MAIN_WINDOWS = (('legacy', 'full512'), ('S1', 'full512'),
                ('S2', 'full512'), ('S3', 'pass_window'))

PHASES = ((0, 128, (0,)), (128, 256, (1,)), (256, 384, (2,)),
          (384, 512, (0, 1)))
S2_BIN = 16

MAIN_METRICS = ('delay_s', 'backlog_mbit', 'bs_energy_j')
METRIC_LABELS = {
    'delay_s': ('Delay penalty', 's per task'),
    'backlog_mbit': ('Backlog', 'Mbit'),
    'bs_energy_j': ('BS energy', 'J per BS per frame'),
    'predicted_optional_k': ('Predicted optional LEO users', 'users per frame'),
    'submitted_optional_k': ('Submitted optional LEO users', 'users per frame'),
    'first_round_has_3to5_rate': (
        'First round has a 3–5-user action', 'fraction of frames'),
    'all_candidates_have_3to5_rate': (
        'Search path has ≥1 3–5-user action', 'fraction of frames'),
    'first_batch_unique_mean': ('Unique first-batch candidates', 'candidates per frame'),
    'neighborhood_evaluations_mean': ('Neighbourhood evaluations', 'evaluations per frame'),
}
EFFECTS = ('MultiScale', 'LoadAware', 'interaction')

METHOD_COLORS = {
    'Baseline': '#3B6EA5',
    'MultiScale': '#D17A22',
    'LoadAware': '#2E8B57',
    'MultiScale_LoadAware': '#B23A48',
    'LoadAware_DropDuplicate': '#7B5AA6',
    'MultiScale_LoadAware_DropDuplicate': '#8C6D31',
}
SCENARIO_MARKERS = {'legacy': 'o', 'S1': 's', 'S2': '^', 'S3': 'D'}
SCENARIO_LABELS = {'legacy': 'legacy', 'S1': 'S1', 'S2': 'S2', 'S3': 'S3'}
# Independent serial latency profile.  These are measured one component at a
# time by the dedicated latency runner, never reconstructed from a concurrent
# trajectory.  ``decision_ms``, ``training_ms`` and ``frame_elapsed_ms`` are
# totals; the remaining fields are their separately measured subcomponents.
LATENCY_FIELDS = ('method', 'component', 'n', 'mean_ms', 'p50_ms', 'p95_ms',
                  'max_ms', 'le_150_rate')
LATENCY_COMPONENTS = (
    'dnn_forward_ms',
    'candidate_generation_ms',
    'score_batch_ms',
    'decision_ms',
    'training_ms',
    'commit_ms',
    'frame_elapsed_ms',
)
LATENCY_TOTALS = frozenset(('decision_ms', 'training_ms', 'frame_elapsed_ms'))
LATENCY_LABELS = {
    'dnn_forward_ms': 'DNN forward',
    'candidate_generation_ms': 'Candidate generation',
    'score_batch_ms': 'Batch scoring',
    'decision_ms': 'Decision',
    'training_ms': 'Training',
    'commit_ms': 'Commit',
    'frame_elapsed_ms': 'Frame elapsed',
}

OLD_METHODS = frozenset(('Baseline', 'MultiScale',
                         'LoadAware_DropDuplicate',
                         'MultiScale_LoadAware_DropDuplicate'))
SOURCE_METHOD = {
    'Baseline': ('phase1', 'Baseline'),
    'MultiScale': ('phase1', 'MultiScale'),
    'LoadAware': ('phase11', 'LoadAware'),
    'MultiScale_LoadAware': ('phase11', 'MultiScale_LoadAware'),
    'LoadAware_DropDuplicate': ('phase1', 'LoadAware'),
    'MultiScale_LoadAware_DropDuplicate': ('phase1', 'MultiScale_LoadAware'),
}
# The two legacy groups are aliases of the old LoadAware/MultiScale_LoadAware
# treatments.  A runner may publish either the original method name or the
# audit label as ``source_method``; both are read-only and both are checked
# against the frozen OLD inventory.
SOURCE_ALTERNATES = {
    'LoadAware_DropDuplicate': (('phase1', 'LoadAware_DropDuplicate'),),
    'MultiScale_LoadAware_DropDuplicate': (
        ('phase1', 'MultiScale_LoadAware_DropDuplicate'),),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value):
    return (isinstance(value, str) and len(value) == 64
            and all(ch in '0123456789abcdef' for ch in value))


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _m3():
    from analysis import run_v2_milestone3_realistic as module
    return module


def _num(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _stats(values):
    """Mean, sample SD and two-sided 95% Student-t CI for paired seeds."""
    ordered = [_num(value) for value in values]
    finite = [value for value in ordered if value is not None]
    n = len(finite)
    if not n:
        return {'n': 0, 'mean': None, 'std': None,
                'ci95_low': None, 'ci95_high': None}
    mean = statistics.fmean(finite)
    if n < 2:
        return {'n': n, 'mean': mean, 'std': None,
                'ci95_low': None, 'ci95_high': None}
    std = statistics.stdev(finite)
    if n == 5:
        half = T4_975 * std / math.sqrt(n)
        return {'n': n, 'mean': mean, 'std': std,
                'ci95_low': mean - half, 'ci95_high': mean + half}
    return {'n': n, 'mean': mean, 'std': std,
            'ci95_low': None, 'ci95_high': None}


# ---------------------------------------------------------------------------
# Unified inventory loading and verification
# ---------------------------------------------------------------------------

_SCIENCE_CACHE = None
_OLD_CACHE = None


def _expected_key(scenario, seed, method):
    return f'{scenario}/{seed}/{method}'


def _load_old_science():
    global _OLD_CACHE
    if _OLD_CACHE is not None:
        return _OLD_CACHE
    path = OLD / 'science.json'
    require(path.is_file(), f'missing read-only Phase-1 inventory: {path}')
    require(_file_sha256(path) == OLD_SHA,
            'read-only Phase-1 science.json SHA-256 changed')
    document = _m3().read_sealed(path)
    require(isinstance(document.get('chunks'), dict),
            'read-only Phase-1 science has no chunks mapping')
    require(_sha(document.get('identity')),
            'read-only Phase-1 science identity is not a sha256')
    _OLD_CACHE = document
    return document


def load_science():
    global _SCIENCE_CACHE
    if _SCIENCE_CACHE is not None:
        return _SCIENCE_CACHE
    require(SCIENCE.is_file(), f'missing Phase-1.1 sealed inventory: {SCIENCE}')
    document = _m3().read_sealed(SCIENCE)
    chunks = document.get('chunks')
    require(isinstance(chunks, dict), 'science.json has no chunks mapping')
    require(_sha(document.get('identity')),
            'science.json identity is not a sha256')
    expected = {_expected_key(scenario, seed, method)
                for scenario in SCENARIOS for seed in SEEDS
                for method in METHODS}
    require(set(chunks) == expected,
            'unified chunk product differs: missing=%r extra=%r' % (
                sorted(expected - set(chunks))[:6],
                sorted(set(chunks) - expected)[:6]))
    _SCIENCE_CACHE = document
    return document


def _verify_receipt(root, binding, path):
    require(isinstance(binding, dict), f'chunk receipt is not a mapping: {path}')
    require(set(('path', 'bytes', 'sha256')) <= set(binding),
            f'chunk receipt misses fields: {path}')
    _m3().check_receipt(root, binding, path)


def read_chunk(scenario, seed, method):
    """Return verified rows for one unified chunk without writing anything."""
    require(scenario in SCENARIOS and seed in SEEDS and method in METHODS,
            f'unknown chunk: {scenario}/{seed}/{method}')
    science = load_science()
    key = _expected_key(scenario, seed, method)
    binding = science['chunks'][key]
    require(isinstance(binding, dict), f'chunk binding is not a mapping: {key}')
    source = binding.get('source')
    source_method = binding.get('source_method')
    require(source in ('phase1', 'phase11'),
            f'chunk source differs: {key}')
    require(isinstance(source_method, str) and source_method,
            f'chunk source_method differs: {key}')
    allowed = {SOURCE_METHOD[method], *SOURCE_ALTERNATES.get(method, ())}
    require((source, source_method) in allowed,
            f'chunk source binding differs: {key}')
    identity = binding.get('identity')
    require(_sha(identity), f'chunk identity is not a sha256: {key}')

    root = OLD if source == 'phase1' else OUT
    receipt = binding.get('chunk')
    require(isinstance(receipt, dict) and isinstance(receipt.get('path'), str),
            f'chunk receipt has no relative path: {key}')
    path = root / receipt['path']
    _verify_receipt(root, receipt, path)
    document = _m3().read_sealed(path)
    for field in ('job', 'records', 'identity', 'gate'):
        require(field in document, f'chunk misses {field}: {key}')
    require(document['job'] == [scenario, seed, source_method],
            f'chunk job differs: {key}')
    require(document['identity'] == identity,
            f'chunk identity differs: {key}')
    require(len(document['records']) == FRAMES[scenario],
            f'chunk frame count differs: {key}')
    require(document['gate'] not in (None, '', {}, []),
            f'chunk gate is missing: {key}')
    _m3().verify_gate(root, root, document['gate'])

    if source == 'phase1':
        old = _load_old_science()
        require(identity == old['identity'],
                f'Phase-1 chunk identity differs from OLD science: {key}')
        old_key = f'{scenario}/{seed}/{source_method}'
        if old_key not in old['chunks'] and source_method.endswith('_DropDuplicate'):
            old_key = f'{scenario}/{seed}/{source_method[:-len("_DropDuplicate")]}'
        require(old_key in old['chunks'],
                f'Phase-1 source chunk is absent from OLD science: {old_key}')
        require(receipt == old['chunks'][old_key],
                f'Phase-1 receipt differs from OLD science: {key}')
    else:
        require(identity == science['identity'],
                f'Phase-1.1 chunk identity differs from OUT science: {key}')

    rows = document['records']
    for frame, row in enumerate(rows):
        require(isinstance(row, dict), f'row is not a mapping: {key}/{frame}')
        require(row.get('scenario') == scenario and row.get('seed') == seed
                and row.get('frame') == frame,
                f'row identity differs: {key}/{frame}')
        require(row.get('method') in (source_method, method),
                f'row method differs: {key}/{frame}')
    return rows


# ---------------------------------------------------------------------------
# Formal tables (read-only)
# ---------------------------------------------------------------------------

SEED_FIELDS = tuple(f'seed_{seed}' for seed in SEEDS)
SUMMARY_FIELDS = ('scenario', 'window', 'method', 'metric', 'n',
                  *SEED_FIELDS, 'mean', 'std', 'ci95_low', 'ci95_high')
EFFECT_FIELDS = ('scenario', 'window', 'effect', 'metric', 'n',
                 *SEED_FIELDS, 'mean', 'std', 'ci95_low', 'ci95_high')
EFFECT_EXTRA = ('sign',)


def read_csv(path, required, extra=()):
    """Read a formal CSV, requiring only that the declared columns are present.

    The official tables carry extra metadata (notably ``sign`` on
    ``effects.csv``), so the header is checked as a superset rather than with
    exact equality.  This function never writes.
    """
    with Path(path).open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        fields = tuple(reader.fieldnames or ())
        missing = sorted(set(required) - set(fields))
        require(not missing, f'CSV misses required columns: {path}: {missing}')
        missing_extra = sorted(set(extra) - set(fields))
        require(not missing_extra,
                f'CSV misses expected extra columns: {path}: {missing_extra}')
        return list(reader)


def _table_number(row, field):
    return _num(row.get(field))


def _summary_index(rows):
    index = {}
    for row in rows:
        key = (row['scenario'], row['window'], row['method'], row['metric'])
        index[key] = row
    return index


def _effect_index(rows):
    index = {}
    for row in rows:
        key = (row['scenario'], row['window'], row['effect'], row['metric'])
        index[key] = row
    return index


def _latency_index(rows):
    return {(row['method'], row['component']): row for row in rows}


def _record_ci(record):
    mean = _table_number(record, 'mean')
    low = _table_number(record, 'ci95_low')
    high = _table_number(record, 'ci95_high')
    return mean, low, high


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ('.pdf', '.png'):
        path = FIGURES / (name + suffix)
        fig.savefig(path, dpi=300 if suffix == '.png' else None,
                    bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)


def _horizontal_bars(ax, methods, means, lows, highs, colors, height=0.7):
    positions = np.arange(len(methods))
    means = np.asarray(means, dtype=float)
    lows = np.asarray(lows, dtype=float)
    highs = np.asarray(highs, dtype=float)
    left = means - lows
    right = highs - means
    errors = np.vstack([np.nan_to_num(left, nan=0.0),
                        np.nan_to_num(right, nan=0.0)])
    ax.barh(positions, means, height=height, color=colors,
            xerr=errors, capsize=2.2, error_kw={'lw': 0.9})
    ax.set_yticks(positions)
    ax.set_yticklabels(methods)
    ax.axvline(0.0, color='0.35', lw=0.8)


def _vertical_bars(ax, positions, widths, means, lows, highs, colors, **kwargs):
    means = np.asarray(means, dtype=float)
    lows = np.asarray(lows, dtype=float)
    highs = np.asarray(highs, dtype=float)
    errors = np.vstack([np.nan_to_num(means - lows, nan=0.0),
                        np.nan_to_num(highs - means, nan=0.0)])
    ax.bar(positions, means, width=widths, color=colors,
           yerr=errors, capsize=2.0, error_kw={'lw': 0.8}, **kwargs)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def figure_main(summary_rows):
    summary = _summary_index(summary_rows)
    fig, axes = plt.subplots(3, 4, figsize=(14.2, 9.0))
    for row_index, metric in enumerate(MAIN_METRICS):
        label, unit = METRIC_LABELS[metric]
        for column, (scenario, window) in enumerate(MAIN_WINDOWS):
            ax = axes[row_index, column]
            means, lows, highs = [], [], []
            for method in FORMAL_METHODS:
                record = summary[(scenario, window, method, metric)]
                mean, low, high = _record_ci(record)
                means.append(mean)
                lows.append(low)
                highs.append(high)
            _horizontal_bars(ax, FORMAL_METHODS, means, lows, highs,
                             [METHOD_COLORS[m] for m in FORMAL_METHODS])
            if column == 0:
                ax.set_ylabel(f'{label}\n({unit})')
            else:
                ax.set_yticklabels([])
            ax.set_title(f'{SCENARIO_LABELS[scenario]} · {window}', loc='left',
                         fontsize=9.5)
            ax.grid(axis='x', color='0.9', lw=0.6)
            ax.set_axisbelow(True)
            if row_index == 2:
                ax.set_xlabel(f'{label} ({unit})')
    fig.suptitle('Formal four-group candidate search: direct metrics', fontsize=13)
    fig.text(0.5, 0.012,
             'Means and two-sided 95% Student-t intervals across five seeds '
             '(n=5).\nWindows are frame intervals [start, stop). '
             'Lower is better for all three metrics.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.045, 1, 0.965))
    _save(fig, 'fig01_main_metrics')


def figure_s1_cold(summary_rows):
    summary = _summary_index(summary_rows)
    scenario, window = 'S1', 'cold64'

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6))
    positions = np.arange(len(METHODS))
    height = 0.36

    ax = axes[0]
    predicted, submitted = [], []
    pred_err, sub_err = [], []
    for method in METHODS:
        for metric, means, errors in (
                ('predicted_optional_k', predicted, pred_err),
                ('submitted_optional_k', submitted, sub_err)):
            record = summary[(scenario, window, method, metric)]
            mean, low, high = _record_ci(record)
            means.append(mean)
            errors.append((mean - low, high - mean))
    pred_err = np.asarray(pred_err, dtype=float).T
    sub_err = np.asarray(sub_err, dtype=float).T
    ax.barh(positions + height / 2, predicted, height=height,
            color='#6B8EAD', label='Predicted optional users',
            xerr=pred_err, capsize=2.2, error_kw={'lw': 0.9})
    ax.barh(positions - height / 2, submitted, height=height,
            color='#D99A5B', label='Submitted optional users',
            xerr=sub_err, capsize=2.2, error_kw={'lw': 0.9})
    ax.set_yticks(positions)
    ax.set_yticklabels(METHODS)
    ax.set_xlabel('Optional LEO users (users per frame)')
    ax.set_title('(a) Forecast and committed optional cardinality', loc='left')
    ax.grid(axis='x', color='0.9', lw=0.6)
    ax.set_axisbelow(True)

    ax = axes[1]
    first, all_candidates = [], []
    first_err, all_err = [], []
    for method in METHODS:
        for metric, means, errors in (
                ('first_round_has_3to5_rate', first, first_err),
                ('all_candidates_have_3to5_rate', all_candidates, all_err)):
            record = summary[(scenario, window, method, metric)]
            mean, low, high = _record_ci(record)
            means.append(mean)
            errors.append((mean - low, high - mean))
    first_err = np.asarray(first_err, dtype=float).T
    all_err = np.asarray(all_err, dtype=float).T
    ax.barh(positions + height / 2, first, height=height,
            color='#4E8B64', label='First round has a 3–5-user action',
            xerr=first_err, capsize=2.2, error_kw={'lw': 0.9})
    ax.barh(positions - height / 2, all_candidates, height=height,
            color='#A65C63', label='Search path has a 3–5-user action',
            xerr=all_err, capsize=2.2, error_kw={'lw': 0.9})
    ax.set_yticks(positions)
    ax.set_yticklabels([])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel('Fraction of frames (%)')
    ax.set_title('(b) 3–5 search-path coverage', loc='left')
    ax.grid(axis='x', color='0.9', lw=0.6)
    ax.set_axisbelow(True)

    handles = (axes[0].get_legend_handles_labels()[0]
               + axes[1].get_legend_handles_labels()[0])
    labels = (axes[0].get_legend_handles_labels()[1]
              + axes[1].get_legend_handles_labels()[1])
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False,
               fontsize=7.2, bbox_to_anchor=(0.5, 0.085))
    fig.suptitle('S1 cold-start window [0, 64): predicted and submitted counts '
                 'and coverage', fontsize=12)
    fig.text(0.5, 0.012,
             'Means and two-sided 95% Student-t intervals across five seeds '
             '(n=5).\nA path counts when it contains at least one 3–5-user '
             'action, not when every candidate has 3–5 users.',
             ha='center', fontsize=7.6)
    fig.tight_layout(rect=(0, 0.17, 1, 0.95))
    _save(fig, 'fig02_s1_cold64_candidate_budget')


def _s2_shares():
    bins = np.arange(0, FRAMES['S2'], S2_BIN)
    result = {}
    for method in FORMAL_METHODS:
        per_seed = []
        for seed in SEEDS:
            rows = read_chunk('S2', seed, method)
            shares = np.full((len(bins), 3), np.nan, dtype=float)
            for index, start in enumerate(bins):
                counts = np.zeros(3, dtype=float)
                for row in rows[start:start + S2_BIN]:
                    values = np.asarray(row.get('leo_users_by_bs'), dtype=float)
                    if values.shape == (3, 10):
                        counts += values.sum(axis=1)
                    elif values.shape == (3,):
                        counts += values
                    else:
                        raise ValueError('S2 leo_users_by_bs is not (3, 10)')
                total = counts.sum()
                if total > 0:
                    shares[index] = counts / total
            per_seed.append(shares)
        result[method] = np.nanmean(np.stack(per_seed, axis=0), axis=0)
    return bins, result


def figure_s2_migration():
    bins, shares = _s2_shares()
    centers = bins + S2_BIN / 2.0
    fig, axes = plt.subplots(3, 1, figsize=(10.2, 8.4), sharex=True)
    for station, ax in enumerate(axes):
        for method in FORMAL_METHODS:
            ax.plot(centers, shares[method][:, station] * 100.0,
                    color=METHOD_COLORS[method], lw=1.6, label=method)
        for index, (start, stop, hotspots) in enumerate(PHASES):
            if index % 2 == 0:
                ax.axvspan(start, stop, color='0.92', zorder=0)
            ax.axvline(start, color='0.45', lw=0.8, ls='--')
        ax.axvline(FRAMES['S2'], color='0.45', lw=0.8, ls='--')
        ax.set_ylabel(f'BS{station} LEO share (%)')
        ax.set_ylim(0, 100)
        ax.grid(axis='y', color='0.9', lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(f'BS{station}', loc='left', fontsize=9.5)
    for start, stop, hotspots in PHASES:
        label = 'Hotspot ' + ' + '.join(f'BS{station}' for station in hotspots)
        axes[0].text((start + stop) / 2.0, 0.965, label,
                     transform=axes[0].get_xaxis_transform(),
                     ha='center', va='top', fontsize=7.2, color='0.25',
                     bbox={'facecolor': 'white', 'edgecolor': 'none',
                           'alpha': 0.72, 'pad': 1.0})
    axes[-1].set_xlabel('Frame (S2, 512 frames)')
    axes[-1].set_xlim(0, FRAMES['S2'])
    handles = [Line2D([0], [0], color=METHOD_COLORS[method], lw=2.0,
                      label=method) for method in FORMAL_METHODS]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
               fontsize=8.2, bbox_to_anchor=(0.5, 0.015))
    fig.suptitle('S2 hotspot migration: per-BS LEO share in 16-frame bins',
                 fontsize=12)
    fig.text(0.5, 0.065,
             'Shares are computed within each seed per 16-frame bin and '
             'averaged across five seeds (n=5).\nDashed lines mark hotspot '
             'migration at frames 128, 256 and 384.',
             ha='center', fontsize=7.8)
    fig.tight_layout(rect=(0, 0.085, 1, 0.96))
    _save(fig, 'fig03_s2_hotspot_migration')


def figure_s3_early_late(summary_rows):
    summary = _summary_index(summary_rows)
    windows = (('pass_early', 'pass_early [34, 50)'),
               ('pass_late', 'pass_late [50, 108)'))
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.8))
    width = 0.8 / len(FORMAL_METHODS)
    base = np.arange(len(windows))
    for metric_index, metric in enumerate(MAIN_METRICS):
        label, unit = METRIC_LABELS[metric]
        ax = axes[metric_index]
        for method_index, method in enumerate(FORMAL_METHODS):
            means, lows, highs = [], [], []
            for window, _ in windows:
                record = summary[('S3', window, method, metric)]
                mean, low, high = _record_ci(record)
                means.append(mean)
                lows.append(low)
                highs.append(high)
            positions = base + (method_index - (len(FORMAL_METHODS) - 1) / 2.0) * width
            _vertical_bars(ax, positions, width, means, lows, highs,
                           METHOD_COLORS[method], label=method)
        ax.set_xticks(base)
        ax.set_xticklabels([label for _, label in windows], fontsize=8)
        ax.set_ylabel(f'{label} ({unit})')
        ax.grid(axis='y', color='0.9', lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(f'({chr(97 + metric_index)}) {label}', loc='left')
    handles = [Line2D([0], [0], color=METHOD_COLORS[method], lw=6,
                      label=method) for method in FORMAL_METHODS]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
               fontsize=8.2, bbox_to_anchor=(0.5, 0.015))
    fig.suptitle('S3 transit: early versus late pass-window performance', fontsize=12)
    fig.text(0.5, 0.075,
             'Pass window [34, 108) is split at frame 50: pass_early '
             '[34, 50), pass_late [50, 108).\nMeans and two-sided 95% '
             'Student-t intervals across five seeds (n=5).',
             ha='center', fontsize=7.9)
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    _save(fig, 'fig04_s3_pass_early_late')


def figure_effects_forest(effect_rows):
    effects = _effect_index(effect_rows)
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 8.6), sharey=True)
    rows = []
    for scenario, window in MAIN_WINDOWS:
        for effect in EFFECTS:
            rows.append((scenario, window, effect))
    positions = np.arange(len(rows))[::-1]
    effect_colors = {'MultiScale': '#D17A22', 'LoadAware': '#2E8B57',
                     'interaction': '#6A4C93'}
    for index, metric in enumerate(MAIN_METRICS):
        ax = axes[index]
        label, unit = METRIC_LABELS[metric]
        for position, (scenario, window, effect) in zip(positions, rows):
            record = effects[(scenario, window, effect, metric)]
            mean, low, high = _record_ci(record)
            ax.errorbar(mean, position,
                        xerr=[[mean - low], [high - mean]],
                        fmt=SCENARIO_MARKERS[scenario], ms=5.2,
                        color=effect_colors[effect], ecolor='0.25',
                        elinewidth=0.9, capsize=2.2, zorder=3)
        ax.axvline(0.0, color='0.35', lw=0.9)
        ax.set_xlabel(f'{label} effect ({unit})')
        ax.set_title(f'({chr(97 + index)}) {label}', loc='left')
        ax.grid(axis='x', color='0.9', lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels([f'{SCENARIO_LABELS[scenario]} {window} · {effect}'
                             for scenario, window, effect in rows], fontsize=7.8)
    effect_handles = [Line2D([0], [0], marker='o', color='none',
                             markerfacecolor=effect_colors[effect],
                             markeredgecolor=effect_colors[effect],
                             markersize=7, label=effect)
                      for effect in EFFECTS]
    scenario_handles = [Line2D([0], [0], marker=SCENARIO_MARKERS[scenario],
                               color='none', markeredgecolor='0.25',
                               markerfacecolor='0.75', markersize=7,
                               label=SCENARIO_LABELS[scenario])
                        for scenario, _ in MAIN_WINDOWS]
    fig.legend(handles=effect_handles + scenario_handles, loc='lower center',
               ncol=7, fontsize=7.4, frameon=False,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle('Factorial main effects and interaction (formal four groups)',
                 fontsize=12)
    fig.text(0.5, 0.043,
             'MultiScale main = ((b−a)+(d−c))/2; LoadAware main = '
             '((c−a)+(d−b))/2; interaction = (d−c)−(b−a),\n'
             'with a=Baseline, b=MultiScale, c=LoadAware, '
             'd=MultiScale_LoadAware. Positive means an increase.\n'
             'Means and two-sided 95% Student-t intervals across five seeds '
             '(n=5).',
             ha='center', fontsize=7.5)
    fig.tight_layout(rect=(0, 0.075, 1, 0.95))
    _save(fig, 'fig05_effects_forest')


def _paired_difference(summary, scenario, window, fixed, legacy, metric):
    values = []
    for seed in SEEDS:
        a = _table_number(summary[(scenario, window, fixed, metric)],
                          f'seed_{seed}')
        b = _table_number(summary[(scenario, window, legacy, metric)],
                          f'seed_{seed}')
        values.append(None if a is None or b is None else a - b)
    return _stats(values)


def figure_fixed_vs_legacy(summary_rows):
    summary = _summary_index(summary_rows)
    fig = plt.figure(figsize=(13.2, 10.0))
    grid = fig.add_gridspec(2, 6, height_ratios=(1.0, 1.05),
                            hspace=0.55, wspace=1.0)
    ax_first = fig.add_subplot(grid[0, :3])
    ax_neighbor = fig.add_subplot(grid[0, 3:])
    ax_delay = fig.add_subplot(grid[1, 0:2])
    ax_backlog = fig.add_subplot(grid[1, 2:4])
    ax_energy = fig.add_subplot(grid[1, 4:6])

    pairs = (('LoadAware', 'LoadAware_DropDuplicate'),
             ('MultiScale_LoadAware', 'MultiScale_LoadAware_DropDuplicate'))
    pair_labels = ('LoadAware\nvs\nLoadAware_DropDuplicate',
                   'MultiScale_LoadAware\nvs\nMultiScale_LoadAware_DropDuplicate')
    x = np.arange(len(pairs))
    width = 0.34

    for ax, metric, title, ylabel in (
            (ax_first, 'first_batch_unique_mean',
             '(a) First-round unique candidates', 'Unique candidates per frame'),
            (ax_neighbor, 'neighborhood_evaluations_mean',
             '(b) Neighbourhood evaluations', 'Evaluations per frame')):
        for offset, method_key, label, color in (
                (-width / 2, 0, 'Repaired', '#315A7D'),
                (width / 2, 1, 'DropDuplicate (old method)', '#B8B8B8')):
            means, lows, highs = [], [], []
            for fixed, legacy in pairs:
                method = fixed if method_key == 0 else legacy
                mean, low, high = _record_ci(
                    summary[('S1', 'full512', method, metric)])
                means.append(mean)
                lows.append(low)
                highs.append(high)
            _vertical_bars(ax, x + offset, width, means, lows, highs, color,
                           label=label, edgecolor='0.25', linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(pair_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc='left')
        ax.grid(axis='y', color='0.9', lw=0.6)
        ax.set_axisbelow(True)
        if metric == 'first_batch_unique_mean':
            ax.set_ylim(0, 5.4)

    for panel_label, ax, metric in (
            ('(c)', ax_delay, 'delay_s'),
            ('(d)', ax_backlog, 'backlog_mbit'),
            ('(e)', ax_energy, 'bs_energy_j')):
        label, unit = METRIC_LABELS[metric]
        scenarios = [scenario for scenario, _ in MAIN_WINDOWS]
        positions = np.arange(len(scenarios))
        for offset, pair_index, color, hatch in (
                (-width / 2, 0, '#315A7D', None),
                (width / 2, 1, '#B23A48', '//')):
            fixed, legacy = pairs[pair_index]
            means, lows, highs = [], [], []
            for scenario, window in MAIN_WINDOWS:
                record = _paired_difference(summary, scenario, window, fixed,
                                            legacy, metric)
                means.append(record['mean'])
                lows.append(record['ci95_low'])
                highs.append(record['ci95_high'])
            _vertical_bars(ax, positions + offset, width, means, lows, highs,
                           color, label=pair_labels[pair_index], hatch=hatch,
                           edgecolor='0.25', linewidth=0.4)
        ax.axhline(0.0, color='0.3', lw=0.9)
        ax.set_xticks(positions)
        ax.set_xticklabels(scenarios)
        ax.set_ylabel(f'Repaired − DropDuplicate ({unit})')
        ax.set_title(f'{panel_label} {label}: paired effect',
                     loc='left', fontsize=9)
        ax.grid(axis='y', color='0.9', lw=0.6)
        ax.set_axisbelow(True)

    top_handles, top_labels = ax_first.get_legend_handles_labels()
    bottom_handles, bottom_labels = ax_energy.get_legend_handles_labels()
    fig.legend(top_handles + bottom_handles, top_labels + bottom_labels,
               loc='lower center', ncol=2, frameon=False, fontsize=7.4,
               bbox_to_anchor=(0.5, 0.075))

    fig.suptitle('Repaired first-batch fill versus drop-duplicate methods',
                 fontsize=12)
    fig.text(0.5, 0.012,
             'Top row: S1 full512 [0, 512), five-seed means and 95% '
             'Student-t intervals.\nBottom row: paired repaired-minus-'
             'DropDuplicate effect per seed in each main window; negative '
             'means repaired is lower.\nAll intervals are two-sided 95% '
             'Student-t (n=5).',
             ha='center', fontsize=7.8)
    fig.subplots_adjust(left=0.09, right=0.975, top=0.91, bottom=0.25)
    _save(fig, 'fig06_fixed_vs_dropduplicate')


def figure_tradeoff(summary_rows):
    summary = _summary_index(summary_rows)
    pairs = (('delay_s', 'backlog_mbit'),
             ('delay_s', 'bs_energy_j'),
             ('backlog_mbit', 'bs_energy_j'))
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.2))
    for ax, (x_metric, y_metric) in zip(axes, pairs):
        for scenario, window in MAIN_WINDOWS:
            for method in METHODS:
                x_record = summary[(scenario, window, method, x_metric)]
                y_record = summary[(scenario, window, method, y_metric)]
                x_mean, x_low, x_high = _record_ci(x_record)
                y_mean, y_low, y_high = _record_ci(y_record)
                ax.errorbar(x_mean, y_mean,
                            xerr=[[x_mean - x_low], [x_high - x_mean]],
                            yerr=[[y_mean - y_low], [y_high - y_mean]],
                            fmt=SCENARIO_MARKERS[scenario], ms=5.0,
                            color=METHOD_COLORS[method], ecolor='0.55',
                            elinewidth=0.6, capsize=1.5, alpha=0.9, zorder=3)
        x_label, x_unit = METRIC_LABELS[x_metric]
        y_label, y_unit = METRIC_LABELS[y_metric]
        ax.set_xlabel(f'{x_label} ({x_unit})')
        ax.set_ylabel(f'{y_label} ({y_unit})')
        ax.grid(color='0.9', lw=0.6)
        ax.set_axisbelow(True)
    method_handles = [Line2D([0], [0], marker='o', color='none',
                             markerfacecolor=METHOD_COLORS[method],
                             markeredgecolor=METHOD_COLORS[method],
                             markersize=7, label=method)
                      for method in METHODS]
    scenario_handles = [Line2D([0], [0], marker=SCENARIO_MARKERS[scenario],
                               color='none', markeredgecolor='0.25',
                               markerfacecolor='0.75', markersize=7,
                               label=SCENARIO_LABELS[scenario])
                        for scenario, _ in MAIN_WINDOWS]
    fig.legend(handles=method_handles + scenario_handles, loc='lower center',
               ncol=5, frameon=False, fontsize=7.2,
               bbox_to_anchor=(0.5, 0.004))
    fig.suptitle('Delay–backlog–energy trade-off across main windows', fontsize=12)
    fig.text(0.5, 0.075,
             'Means and two-sided 95% Student-t intervals across five seeds '
             '(n=5).\nMain windows: legacy/S1/S2 full512 [0,512), '
             'S3 pass_window [34,108).',
             ha='center', fontsize=7.8)
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    _save(fig, 'fig07_tradeoff')


def figure_latency(latency_rows):
    index = _latency_index(latency_rows)
    components = [component for component in LATENCY_COMPONENTS
                  if any((method, component) in index for method in METHODS)]
    require(components, 'latency_profile.csv has no expected components')
    methods = [method for method in METHODS
               if any((method, component) in index for component in components)]
    require(methods, 'latency_profile.csv has no expected methods')
    fig, ax = plt.subplots(figsize=(14.2, 6.4))
    x = np.arange(len(components))
    width = 0.8 / max(1, len(methods))
    for component_index, component in enumerate(components):
        for method_index, method in enumerate(methods):
            record = index.get((method, component))
            if record is None:
                continue
            mean = _table_number(record, 'mean_ms')
            require(mean is not None,
                    f'latency mean is missing: {method}/{component}')
            position = (x[component_index]
                        + (method_index - (len(methods) - 1) / 2.0) * width)
            ax.bar(position, mean, width=width, color=METHOD_COLORS[method],
                   label=method if component_index == 0 else None,
                   hatch='//' if component in LATENCY_TOTALS else None,
                   edgecolor='0.25', linewidth=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [LATENCY_LABELS[component]
         + ('\n(total)' if component in LATENCY_TOTALS else '')
         for component in components], fontsize=8.2)
    ax.set_ylabel('Mean time (ms)')
    ax.set_xlabel('Decision component (measured independently, one at a time)')
    ax.grid(axis='y', color='0.9', lw=0.6)
    ax.set_axisbelow(True)
    handles = [Line2D([0], [0], color=METHOD_COLORS[method], lw=6,
                      label=method) for method in methods]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False,
               fontsize=8.0, bbox_to_anchor=(0.5, 0.012))
    fig.suptitle('Independent serial latency profile (formal methods)', fontsize=12)
    fig.text(0.5, 0.095,
             'Bars: CSV mean_ms from the independent serial measurement on '
             'S1 seed42 [64,96) 32 frames, i.e. frame interval [64, 96), '
             'not a concurrent trajectory.\n'
             'Components are drawn side by side and never stacked; hatched '
             'bars are totals (decision, training, frame elapsed).',
             ha='center', fontsize=7.8)
    fig.tight_layout(rect=(0, 0.17, 1, 0.94))
    _save(fig, 'fig08_latency_components')


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(no_latency=False):
    require(OUT.is_dir(), f'missing Phase-1.1 output root: {OUT}')
    science = load_science()
    _load_old_science()
    print(f'verified {len(science["chunks"])} sealed chunks '
          f'({len(OLD_METHODS)} read-only groups + 2 repaired groups)')

    require((OUT / 'summary.csv').is_file(),
            f'missing formal summary table: {OUT / "summary.csv"}')
    require((OUT / 'effects.csv').is_file(),
            f'missing formal effect table: {OUT / "effects.csv"}')
    summary_rows = read_csv(OUT / 'summary.csv', SUMMARY_FIELDS)
    effect_rows = read_csv(OUT / 'effects.csv', EFFECT_FIELDS, EFFECT_EXTRA)
    print(f'read {len(summary_rows)} summary rows and '
          f'{len(effect_rows)} effect rows')

    latency_rows = None
    if not no_latency:
        require((OUT / 'latency_profile.csv').is_file(),
                f'missing formal latency table: {OUT / "latency_profile.csv"}')
        latency_rows = read_csv(OUT / 'latency_profile.csv', LATENCY_FIELDS)
        print(f'read {len(latency_rows)} independent latency rows')

    figure_main(summary_rows)
    figure_s1_cold(summary_rows)
    figure_s2_migration()
    figure_s3_early_late(summary_rows)
    figure_effects_forest(effect_rows)
    figure_fixed_vs_legacy(summary_rows)
    figure_tradeoff(summary_rows)
    if not no_latency:
        figure_latency(latency_rows)
    count = 7 if no_latency else 8
    print(f'wrote {count} PDF and {count} 300 dpi PNG figures to {FIGURES}')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-latency', action='store_true',
                        help='skip latency_profile.csv and figure 8')
    args = parser.parse_args(argv)
    return run(no_latency=args.no_latency)


if __name__ == '__main__':
    sys.exit(main())
