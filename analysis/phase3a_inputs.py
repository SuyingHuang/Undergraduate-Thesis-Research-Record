"""Paired workload inputs and analysis windows for Phase 3A."""

from functools import lru_cache
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'v2_physical_scaling_20261205' / 'phase3a_load_generalization'
SCENARIOS = ('A0', 'A1', 'A2', 'A3', 'A4', 'B0', 'B1', 'B2')
METHODS = (
    'Baseline', 'MultiScale', 'Always_DropDuplicate', 'Gated_DropDuplicate',
    'Gated_AdaptiveBudget', 'C_trueDPP_b16',
)

_FRAMES = 512
_MODEL_SEEDS = (42, 123, 456, 789, 1000)
_A_RATIOS = dict(zip(SCENARIOS[:5], (1, 1.35, 1.5, 1.65, 3)))
_MIGRATION_CENTERS = (128, 256, 384)
_BURSTS = tuple(
    (64 * cycle + 16, 64 * cycle + 16 + duration)
    for cycle, duration in enumerate((4, 8, 16, 32, 32, 16, 8, 4))
)
_COMMON_WINDOWS = (
    ('full512', 0, 512), ('cold64', 0, 64), ('transition64', 64, 128),
    ('warm', 128, 512), ('second_half', 256, 512),
)


def binding(r):
    """Return the replicate identifier and four separately named seeds."""
    if not isinstance(r, (int, np.integer)) or r not in range(10):
        raise ValueError(f'Invalid replicate ID: {r!r}')
    r = int(r)
    seed = _MODEL_SEEDS[r % len(_MODEL_SEEDS)]
    return dict(
        replicate_id=r, model_seed=seed, policy_seed=seed,
        workload_seed=41000 + r, channel_seed=31000 + r,
    )


def _station_means(ratio, shift):
    offset = 12 * (ratio - 1) / (ratio + 1)
    values = np.stack((12 + offset, np.full_like(offset, 12), 12 - offset), axis=-1)
    return np.roll(values, shift, axis=-1)


def _check_scenario(s):
    if s not in SCENARIOS:
        raise ValueError(f'Unknown Phase 3A scenario: {s!r}')


def means(s, r):
    """Return the nominal per-user workload in Mbit by frame and station."""
    _check_scenario(s)
    r = binding(r)['replicate_id']
    values = np.full((_FRAMES, 3), 12.0)
    if s in _A_RATIOS:
        values[:] = _station_means(_A_RATIOS[s], r % 3)
    elif s == 'B0':
        ratio = 2 - np.abs(np.arange(_FRAMES) % 128 - 64) / 64
        values[:] = _station_means(ratio, r % 3)
    elif s == 'B1':
        start = 0
        stable = np.roll([16.0, 12.0, 8.0], r)
        alpha = np.arange(32)[:, None] / 32
        for center in _MIGRATION_CENTERS:
            left, right = center - 16, center + 16
            following = np.roll(stable, 1)
            values[start:left] = stable
            values[left:right] = stable + alpha * (following - stable)
            start, stable = right, following
        values[start:] = stable
    elif s == 'B2':
        for cycle, (start, stop) in enumerate(_BURSTS):
            values[start:stop] = _station_means(3, r + cycle)
    values.setflags(write=False)
    return values


@lru_cache(maxsize=10)
def _perturbation(r):
    rng = np.random.default_rng(binding(r)['workload_seed'])
    perturbation = np.clip(3 * rng.standard_normal((_FRAMES, 3, 10)), -5, 5)
    perturbation.setflags(write=False)
    return perturbation


def workloads(s, r):
    """Return user workloads in bits by frame, station, and user."""
    values = means(s, r)[:, :, None] + _perturbation(r)
    assert np.all((1 <= values) & (values <= 28)), (s, r)
    values *= 1e6
    values.setflags(write=False)
    return values


def _case_config(frames):
    from analysis.v2_milestone3_scenarios import _legacy_config

    cfg = _legacy_config(frames)
    cfg.completion_accounting_mode = 'unified'
    cfg.completion_tolerance_bits = 1e-6
    cfg.sat_resource_model = 'multi_sat_ledger'
    return cfg


@lru_cache(maxsize=10)
def _legacy_tape(channel_seed):
    from analysis.run_search_ablation import build_exogenous_tape
    from analysis.v2_milestone3_scenarios import TASK_SHAPE, _readonly

    tape = tuple(build_exogenous_tape(_case_config(_FRAMES), _FRAMES, channel_seed))
    names = ('R_bs', 'R_sat', 'T_prop')
    if len(tape) != _FRAMES or any(entry[name].shape != TASK_SHAPE
                                   for entry in tape for name in names):
        raise ValueError(f'Malformed radio tape for channel seed {channel_seed}')
    for entry in tape:
        for name in names:
            _readonly(entry[name])
        _readonly(entry['rng_state'][1])
    return tape


def case_for(s, r, frames=512):
    """Return the M3 policy case; callers record s and binding(r) as its identity."""
    from analysis.scale_3x10_trajectory import hash_inputs
    from analysis.v2_milestone3_scenarios import S1, ScenarioCase, _route_audit

    _check_scenario(s)
    seeds = binding(r)
    if type(frames) is not int or not 1 <= frames <= _FRAMES:
        raise ValueError(f'Phase 3A frame count must be in [1, {_FRAMES}]: {frames!r}')

    cfg = _case_config(frames)
    work = workloads(s, r)[:frames]
    tape = tuple(entry.copy() for entry in _legacy_tape(seeds['channel_seed'])[:frames])
    _route_audit(cfg, work, tape)
    hashes = tuple(hash_inputs({'workload_bits': frame_work, 'channels': {
        'R_bs_bps': entry['R_bs'], 'R_sat_bps': entry['R_sat'], 'T_prop_s': entry['T_prop'],
    }}) for frame_work, entry in zip(work, tape, strict=True))
    return ScenarioCase(S1, seeds['policy_seed'], cfg, work, hashes, legacy_tape=tape)


def windows(s):
    """Return named, half-open frame intervals for a Phase 3A scenario."""
    _check_scenario(s)
    result = list(_COMMON_WINDOWS)
    if s == 'B0':
        for index, start in enumerate(range(0, _FRAMES, 128)):
            result.extend((
                (f'cycle{index}', start, start + 128),
                (f'cycle{index}_rise', start, start + 64),
                (f'cycle{index}_fall', start + 64, start + 128),
            ))
    elif s == 'B1':
        for index, center in enumerate(_MIGRATION_CENTERS):
            start, stop = center - 16, center + 16
            name = f'migration{index}'
            result.extend((
                (f'{name}_pre16', start - 16, start), (name, start, stop),
                (f'{name}_post16', stop, stop + 16), (f'{name}_post32', stop, stop + 32),
            ))
    elif s == 'B2':
        for index, (start, stop) in enumerate(_BURSTS):
            name = f'burst{index}'
            result.extend((
                (f'{name}_pre8', start - 8, start), (name, start, stop),
                (f'{name}_post8', stop, stop + 8), (f'{name}_post16', stop, stop + 16),
            ))
    return result


def jobs():
    for s in SCENARIOS:
        for r in range(10):
            for method in METHODS:
                yield s, r, method


def chunk(s, r, method):
    return OUT / 'chunks' / s / f'rep{r}' / (method + '.json')
