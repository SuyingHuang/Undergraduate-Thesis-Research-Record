"""Paired legacy S1 inputs for Phase 3D teacher ranking."""

import numpy as np

from analysis.phase3a_inputs import ROOT, SCENARIOS, _FRAMES, _case_config, _legacy_tape, means
from analysis.phase3b_inputs import _perturbation
from analysis.phase3c_inputs import _REPLICATES, binding as _previous_binding, sample_frames, windows


OUT = ROOT / 'results/v2_physical_scaling_20261205/phase3d_teacher_ranking_5seed'
C = (
    'C_trueDPP_b16', 'C_BlockRotate_b16', 'C_Interleave_b16',
    'C_InterleaveRotate_b16', 'C_InterleaveUserRotate_b16',
)
N = (
    'Baseline', 'Gated_DropDuplicate', 'MultiScale',
    'Uniform_K0', 'Pressure_K0', 'Station_K0',
    'Global_K4', 'Uniform_K4', 'Pressure_K4', 'Station_K4',
)
METHODS = C + N
HEAD = (N[5], N[9])
FACTOR = N[2:]
# Phase 3C uses these groups for online head updates and anchored heads.
SD = ANCHOR = ()


def binding(r):
    """Return the replicate ID and its model, policy, workload, and channel seeds."""
    seeds = _previous_binding(r)
    replicate = seeds['replicate_id']
    seeds.update(workload_seed=44000 + replicate, channel_seed=34000 + replicate)
    return seeds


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
        raise ValueError(f'Phase 3D frame count must be in [1, {_FRAMES}]: {frames!r}')

    cfg = _case_config(frames)
    cfg.upper_objective_mode = 'true_dpp'
    cfg.eval_budget = 16
    work = workloads(s, r)[:frames]
    tape = tuple(entry.copy() for entry in _legacy_tape(seeds['channel_seed'])[:frames])
    _route_audit(cfg, work, tape)
    hashes = tuple(hash_inputs({'workload_bits': frame_work, 'channels': {
        'R_bs_bps': entry['R_bs'], 'R_sat_bps': entry['R_sat'], 'T_prop_s': entry['T_prop'],
    }}) for frame_work, entry in zip(work, tape, strict=True))
    return ScenarioCase(S1, seeds['policy_seed'], cfg, work, hashes, legacy_tape=tape)


def exact_frame(s, r):
    """Return the sampled frame selected for exact evaluation."""
    samples = sample_frames(s, r)
    block = 16 + (7 * int(r) + 11 * SCENARIOS.index(s)) % 48
    return samples[block]


def jobs():
    for s in SCENARIOS:
        for r in _REPLICATES:
            for method in METHODS:
                yield s, r, method


def chunk(s, r, method):
    return OUT / 'chunks' / s / f'rep{r}' / (method + '.json')


def snapshot_path(s, r, method):
    return OUT / 'snapshots' / s / f'rep{r}' / (method + '.pt')
