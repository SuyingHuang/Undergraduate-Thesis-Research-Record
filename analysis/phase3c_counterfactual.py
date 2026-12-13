"""Replay CF1 and CF2 on sampled, verified Phase 3C mother states on CPU.

CF1 holds K0 fixed and compares the Live current head, Live initial head,
Anchor initial head and Uniform_K0 in that order.
CF2 holds the initial head fixed. A and B use Live total count, C and D use
Anchor total count, and A and C use Live allocation while B and D use Anchor.
Pairwise deltas are the second branch's score minus the first branch's score.
In CF2, a positive count or allocation effect favors Live. A positive
interaction means Live allocation increases the gain from Live total count.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
from math import fsum
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from analysis import run_v2_milestone3_realistic as m3
from analysis.phase3a_replay import FRAMES, TOL, _csv_value, _require


MOTHERS = {'CF1': 'Station_K0_SD', 'CF2': 'Station_QSum'}
FORMULAS = {f'delta_{pair}': f'{pair[1]} - {pair[0]}'
            for pair in ('AB', 'BC', 'AD', 'AC', 'BD', 'CD')}
CF2_FORMULAS = {
    'total_count_effect': '((C - A) + (D - B)) / 2',
    'station_allocation_effect': '((B - A) + (D - C)) / 2',
    'interaction_did': '(C - A) - (D - B)',
}
BRANCH_FIELDS = {'k', 'mu', 'q', 'first_masks', 'first_score', 'score', 'action',
                 'path', 'used', 'target_selected', 'solve_count', 'seconds'}
SAMPLES_PER_GROUP = 5120


def _json_array(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    raise TypeError(f'Cannot encode counterfactual value of type {type(value).__name__}')


def _contrasts(group, sample):
    scores = {branch: float(sample[branch]['score']) for branch in 'ABCD'}
    values = {name: scores[name[-1]] - scores[name[-2]] for name in FORMULAS}
    if group == 'CF2':
        ac, bd = values['delta_AC'], values['delta_BD']
        values.update(total_count_effect=(ac + bd) / 2,
                      station_allocation_effect=(values['delta_AB'] + values['delta_CD']) / 2,
                      interaction_did=ac - bd)
    return values


def _replay_job(job, extras, *, group, science, alternatives_receipt):
    from analysis import phase3c_inputs as inputs, phase3c_replay as replay
    from analysis import phase3c_run as runner, phase3c_states as states_api

    s, r, method = job
    key = f'{s}/{r}/{method}'
    _require(method == MOTHERS[group], 'wrong counterfactual mother', key)
    doc, states = runner.load_job(job, science, snapshots=True)
    rows, binding = doc['records'], inputs.binding(r)
    _require(len(rows) == FRAMES and states is not None, 'incomplete mother trajectory', key)
    case = inputs.case_for(s, r)
    frames = tuple(inputs.sample_frames(s, r))
    selected = set(frames)
    _require(len(frames) == len(selected) == FRAMES // 8, 'invalid sample schedule', key)
    metadata = dict(
        group=group, scenario=s, **binding, method=method, science_identity=science['identity'],
        mother_receipt=science['chunks'][key], snapshot_receipt=doc['snapshot'],
        alternatives_receipt=alternatives_receipt,
        initial_parameter_sha256=rows[0]['parameter_sha256_before'],
        initial_head_sha256=rows[0]['head_before'],
    )

    samples = []
    timeline = states_api.iter_states(job, rows, case, binding['channel_seed'])
    for t, (row, frame_state) in enumerate(zip(rows, timeline, strict=True)):
        where = (key, t)
        _require(row['frame'] == frame_state['frame'] == t, 'mother frame differs', where)
        if t not in selected:
            continue
        states_api.snapshot_at(states, rows, t)
        alternative = extras.get(str(t))
        _require(isinstance(alternative, dict)
                 and {'live_initial_mu', 'anchor_initial_mu', 'live_current_mu',
                      'parameter_sha256_before', 'head_before'} <= alternative.keys(),
                 'missing sealed quota alternatives', where)
        quota = row['quota']
        _require(alternative['parameter_sha256_before'] == row['parameter_sha256_before']
                 and alternative['head_before'] == row['head_before'],
                 'quota alternative checkpoint differs from mother frame', where)
        _require(alternative['live_current_mu'] == quota['mu'],
                 'live current quota differs from mother frame', where)
        evidence = dict(
            frame=t, state_hash=row['state_hash'], exogenous_hash=row['exogenous_hash'],
            actor_state=frame_state['state'].tolist(), optional_mask=frame_state['optional'].tolist(),
            rolling_station_demand_bits=frame_state['rolling'].tolist(),
            committed_leo_by_bs=frame_state['committed_leo'].tolist(),
            snapshot_boundary=states_api.boundary(t),
            parameter_sha256_before=row['parameter_sha256_before'], head_before=row['head_before'],
            anchor_sha256=row['anchor_sha256'], site_sha256=quota['site_sha256'],
            live_site_sha256=quota['live_site_sha256'], mother_quota=quota,
        )
        sample = replay.sample(group, row, frame_state, alternative)
        branches = {name: sample[name] for name in 'ABCD'}
        _require(all(isinstance(branch, dict) and BRANCH_FIELDS <= branch.keys()
                     for branch in branches.values()), 'incomplete counterfactual branches', where)
        _require(sample['mother_exact'] == 1 and branches['A']['score'] == row['active_score'],
                 'mother branch differs', where)
        encoded = {name: json.dumps(branch, separators=(',', ':'), allow_nan=False,
                                    default=_json_array) for name, branch in branches.items()}
        samples.append(dict(
            **metadata, **evidence, threshold_crossed=sample['threshold_crossed'],
            **_contrasts(group, sample), mother_exact=sample['mother_exact'],
            analysis_evaluations=sample['analysis_evaluations'],
            analysis_solve_count=sum(branch['solve_count'] for branch in branches.values()),
            analysis_seconds=sample['analysis_seconds'], **encoded,
        ))

    _require(tuple(row['frame'] for row in samples) == frames, 'sample frames differ', key)
    return samples, doc['snapshot']


def _stats(values):
    values = sorted(values)
    count = len(values)
    wins = sum(value > TOL for value in values)
    losses = sum(value < -TOL for value in values)
    position = (count - 1) * 0.95
    lo = int(position)
    p95 = (values[lo] + (position - lo) * (values[min(lo + 1, count - 1)] - values[lo])
           if count else None)
    return dict(count=count, mean=fsum(values) / count if count else None,
                median=median(values) if count else None, p95=p95,
                wins=wins, ties=count - wins - losses, losses=losses,
                non_tie_win_rate=wins / (wins + losses) if wins + losses else None)


def _summary(group, records, windows):
    formulas = FORMULAS | CF2_FORMULAS if group == 'CF2' else FORMULAS
    common = [window for window in next(iter(windows.values()))
              if all(window in scenario_windows for scenario_windows in windows.values())]
    sources = [('all', records, common)]
    sources.extend((s, [row for row in records if row['scenario'] == s], periods)
                   for s, periods in windows.items())
    for s, rows, periods in sources:
        for name, start, stop in periods:
            selected = [row for row in rows if start <= row['frame'] < stop]
            for contrast, formula in formulas.items():
                yield dict(group=group, contrast=contrast, scenario=s, time_window=name,
                           start_frame=start, stop_frame=stop, formula=formula,
                           **_stats(row[contrast] for row in selected))


def _write_group(path, group, jobs, batches, windows):
    measures = FORMULAS | CF2_FORMULAS if group == 'CF2' else FORMULAS
    summary_fields = ('scenario', 'frame', *measures)
    reduced, snapshots = [], {}
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = None
        for job, (samples, snapshot) in zip(jobs, batches, strict=True):
            snapshots[job] = snapshot
            for row in samples:
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator='\n')
                    writer.writeheader()
                writer.writerow({key: _csv_value(value) for key, value in row.items()})
                reduced.append({key: row[key] for key in summary_fields})
    _require(len(reduced) == SAMPLES_PER_GROUP, 'wrong counterfactual sample total', group)
    return list(_summary(group, reduced, windows)), snapshots


def run(workers=16):
    _require(type(workers) is int and workers > 0, 'worker count must be positive', workers)
    os.environ.update(CUDA_VISIBLE_DEVICES='', LDA_DEVICE='cpu', OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    from analysis import phase3c_inputs as inputs, phase3c_run as runner

    out = inputs.OUT
    science_path, alternatives_path = out / 'science.json', out / 'provenance/alternatives.json'
    science_receipt = m3.receipt(out, science_path)
    science = runner.load_science()
    alternatives_receipt = m3.receipt(out, alternatives_path)
    alternatives = m3.read_sealed(alternatives_path)
    extras = alternatives['extras']
    _require(alternatives['identity'] == science['identity'] and isinstance(extras, dict),
             'quota alternatives differ from published science', alternatives_path)
    m3.verify_gate(out, out, alternatives['gate'])

    jobs = list(inputs.jobs())
    windows = {s: inputs.windows(s) for s in inputs.SCENARIOS}
    paths = tuple(m3.target(out, out / name) for name in (
        'counterfactual_cf1.csv', 'counterfactual_cf2.csv', 'counterfactual_summary.csv',
    ))
    with TemporaryDirectory(dir=out, prefix='.counterfactual-') as directory:
        staged = [Path(directory) / path.name for path in paths]
        summary, snapshots = [], {}
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
            for (group, mother), path in zip(MOTHERS.items(), staged[:2], strict=True):
                mothers = [job for job in jobs if job[-1] == mother]
                keys = [f'{s}/{r}/{method}' for s, r, method in mothers]
                _require(all(isinstance(extras.get(key), dict) for key in keys),
                         'missing sealed alternatives for mother jobs', group)
                replay = partial(_replay_job, group=group, science=science,
                                 alternatives_receipt=alternatives_receipt)
                batches = pool.map(replay, mothers, (extras[key] for key in keys))
                rows, receipts = _write_group(path, group, mothers, batches, windows)
                summary.extend(rows)
                snapshots.update(receipts)
        with staged[2].open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(summary)

        m3.check_receipt(out, science_receipt, science_path)
        m3.check_receipt(out, alternatives_receipt, alternatives_path)
        m3.verify_gate(out, out, alternatives['gate'])
        for job, snapshot in snapshots.items():
            s, r, method = job
            m3.check_receipt(out, science['chunks'][f'{s}/{r}/{method}'], inputs.chunk(*job))
            m3.check_receipt(out, snapshot, inputs.snapshot_path(*job))
        for temporary, path in zip(staged, paths, strict=True):
            temporary.replace(path)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=16)
    for path in run(parser.parse_args(argv).workers):
        print(path)


if __name__ == '__main__':
    main()
