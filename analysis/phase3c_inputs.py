"""Paired legacy S1 inputs for Phase 3C online-quota analysis."""

import numpy as np

from analysis.phase3a_inputs import (
    ROOT, SCENARIOS, _FRAMES, _MODEL_SEEDS, _case_config, _legacy_tape, means,
)
from analysis.phase3b_inputs import _perturbation, windows as _previous_windows


OUT = ROOT / 'results/v2_physical_scaling_20261205/phase3c_online_quota_5seed'
METHODS = (
    'Baseline', 'MultiScale', 'Global_QSum', 'Gated_DropDuplicate',
    'C_trueDPP_b16', 'Global_K4', 'Station_K4', 'Uniform_K0',
    'Station_K0', 'Station_K0_SD', 'Station_K0_Anchor', 'Station_K0_AnchorSD',
    'Station_QSum', 'Station_QSum_SD', 'Station_QSum_Anchor', 'Station_QSum_AnchorSD',
)
FACTOR = METHODS[8:]
HEAD = (METHODS[2], METHODS[6], *FACTOR)
SD = FACTOR[1::2]
ANCHOR = FACTOR[2:4] + FACTOR[6:]
_REPLICATES = range(10)


def binding(r):
    """Return the replicate ID and its model, policy, workload, and channel seeds."""
    if not isinstance(r, (int, np.integer)) or r not in _REPLICATES:
        raise ValueError(f'Invalid replicate ID: {r!r}')
    r = int(r)
    seed = _MODEL_SEEDS[r % len(_MODEL_SEEDS)]
    return dict(
        replicate_id=r, model_seed=seed, policy_seed=seed,
        workload_seed=43000 + r, channel_seed=33000 + r,
    )


def workloads(s, r):
    """Return user workloads in bits by frame, station, and user."""
    seeds = binding(r)
    values = means(s, seeds['replicate_id'])[:, :, None] + _perturbation(seeds['workload_seed'])
    assert np.all((1 <= values) & (values <= 28)), (s, r)
    values *= 1e6
    values.setflags(write=False)
    return values


def case_for(s, r, frames=512):
    """Return an audited legacy S1 case or its exact prefix."""
    from analysis.scale_3x10_trajectory import hash_inputs
    from analysis.v2_milestone3_scenarios import S1, ScenarioCase, _route_audit

    seeds = binding(r)
    if type(frames) is not int or not 1 <= frames <= _FRAMES:
        raise ValueError(f'Phase 3C frame count must be in [1, {_FRAMES}]: {frames!r}')

    cfg = _case_config(frames)
    work = workloads(s, r)[:frames]
    tape = tuple(entry.copy() for entry in _legacy_tape(seeds['channel_seed'])[:frames])
    _route_audit(cfg, work, tape)
    hashes = tuple(hash_inputs({'workload_bits': frame_work, 'channels': {
        'R_bs_bps': entry['R_bs'], 'R_sat_bps': entry['R_sat'], 'T_prop_s': entry['T_prop'],
    }}) for frame_work, entry in zip(work, tape, strict=True))
    return ScenarioCase(S1, seeds['policy_seed'], cfg, work, hashes, legacy_tape=tape)


def sample_frames(s, r):
    """Return one zero-based sample frame for each consecutive block of eight."""
    phase = 3 * binding(r)['replicate_id'] + SCENARIOS.index(s)
    return [8 * block + (block + phase) % 8 for block in range(_FRAMES // 8)]


def windows(s):
    """Return named, half-open frame intervals for a Phase 3C scenario."""
    result = _previous_windows(s)
    result.extend((f'block{start}_{start + 128}', start, start + 128)
                  for start in range(128, _FRAMES, 128))
    result.extend((f'curve{index}', start, start + 64)
                  for index, start in enumerate(range(0, _FRAMES, 64)))
    return result


def jobs():
    for s in SCENARIOS:
        for r in _REPLICATES:
            for method in METHODS:
                yield s, r, method


def chunk(s, r, method):
    return OUT / 'chunks' / s / f'rep{r}' / (method + '.json')


def snapshot_path(s, r, method):
    return OUT / 'snapshots' / s / f'rep{r}' / (method + '.pt')
