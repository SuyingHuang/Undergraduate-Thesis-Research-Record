"""Publish Phase 3C drift diagnostics and agreement with committed optional LEO counts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import csv
import fcntl
from math import sqrt
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import traceback
from uuid import uuid4

from analysis import run_v2_milestone3_realistic as m3
from analysis.phase3a_run import _progress, _read_protocol


FRAMES = 512
LABELS = ('scenario', 'method', 'replicate_id', 'model_seed', 'frame')
FEATURES = ('cos_sites', 'rel_l2_sites', 'actor_l2', 'logits_mae', 'k0',
            'frozen_k0', 'prob_tv', 'kq_match', 'q_match')
QUOTAS = ('k0', 'kq', 'k4', 'anchor_kq', 'live_kq', 'selected_k', 'target_k',
          'entropy', 'head_l2', 'mu0', 'mu1', 'mu2')
PREDICTIONS = ('k0', 'kq', 'k4', 'anchor_kq', 'live_kq', 'target_k')
ALTERNATIVES = ('live_initial_mu', 'anchor_initial_mu', 'live_current_mu')
TABLES = ('feature_drift.csv', 'quota_drift.csv', 'drift_summary.csv')


def agreement(predictions, reference):
    """Score available pairs, with exact and within-one agreement as fractions."""
    errors = [float(prediction) - float(actual)
              for prediction, actual in zip(predictions, reference, strict=True)
              if prediction is not None and actual is not None]
    if not errors:
        return dict(mae=None, rmse=None, bias=None, exact=None, within1=None)
    return dict(mae=fmean(map(abs, errors)), rmse=sqrt(fmean(error ** 2 for error in errors)),
                bias=fmean(errors), exact=fmean(error == 0 for error in errors),
                within1=fmean(abs(error) <= 1 for error in errors))


def _key(job):
    return '/'.join(map(str, job))


def _context(inputs):
    root, out = inputs.ROOT, inputs.OUT
    sources = {
        name: m3.receipt(root, root / 'analysis' / f'phase3c_{name}.py')
        for name in ('diagnostics', 'drift', 'states')
    }
    return dict(protocol_sha256=_read_protocol(out)[1], sources=sources,
                science=m3.receipt(out, out / 'science.json'))


def _stage_path(out, job):
    s, r, method = job
    return m3.contained(out, out / 'diagnostics' / 'chunks' / s / f'rep{r}' / f'{method}.json')


def _binding(job, science, context):
    return dict(job=list(job), identity=science['identity'], context=context,
                raw_chunk=science['chunks'][_key(job)])


def _labels(inputs, job):
    s, r, method = job
    return dict(scenario=s, method=method, replicate_id=r,
                model_seed=inputs.binding(r)['model_seed'])


def _schemas(inputs, job, feature_rows, quota_rows, extras):
    labels = tuple(_labels(inputs, job).values())
    schemas = []
    for rows, metrics in ((feature_rows, FEATURES), (quota_rows, QUOTAS)):
        required = set(LABELS + metrics)
        m3.require(isinstance(rows, list) and len(rows) == FRAMES, f'drift horizon differs: {job}')
        fields = set()
        for frame, row in enumerate(rows):
            m3.require(isinstance(row, dict) and required <= row.keys()
                       and tuple(row[key] for key in LABELS) == (*labels, frame)
                       and all(isinstance(value, (str, int, float, type(None)))
                               for value in row.values()),
                       f'invalid drift row: {job} frame {frame}')
            fields.update(row)
        schemas.append(fields)
    if extras:
        s, r, _ = job
        m3.product(extras, map(str, inputs.sample_frames(s, r)), f'{job} alternative frames')
        m3.require(len(extras) == 64 and all(
            isinstance(row, dict) and all(isinstance(row.get(key), list) and len(row[key]) == 3
                                          for key in ALTERNATIVES)
            for row in extras.values()), f'invalid alternative quota values: {job}')
    return schemas


def _read_stage(inputs, job, science, context):
    out = inputs.OUT
    path = _stage_path(out, job)
    receipt = m3.receipt(out, path)
    doc = m3.read_sealed(path)
    m3.require(all(doc.get(key) == value for key, value in _binding(job, science, context).items()),
               f'staged drift binding differs: {path}')
    m3.verify_gate(out, out, doc['gate'])
    schemas = _schemas(inputs, job, doc['feature_rows'], doc['quota_rows'], doc['extras'])
    return receipt, schemas


def _run_one(job, science, context, gate):
    inputs = m3.module('phase3c_inputs')
    drift = m3.module('phase3c_drift')
    feature_rows, quota_rows, extras = drift.one(job, science, device='cuda:0')
    extras = {str(frame): values for frame, values in extras.items()}
    schemas = _schemas(inputs, job, feature_rows, quota_rows, extras)
    out = inputs.OUT
    receipt = m3.seal(out, _stage_path(out, job), dict(
        _binding(job, science, context), gate=gate, feature_rows=feature_rows,
        quota_rows=quota_rows, extras=extras))
    return receipt, schemas


def _summaries(inputs, job, feature_rows, quota_rows):
    labels = _labels(inputs, job)
    feature_metrics = tuple(field for field in FEATURES if field not in QUOTAS)
    for window, start, stop in inputs.windows(job[0]):
        summary = dict(labels, window=window, window_start=start, window_stop=stop,
                       frame_count=stop - start)
        quota = quota_rows[start:stop]
        for rows, metrics in ((feature_rows[start:stop], feature_metrics), (quota, QUOTAS)):
            for field in metrics:
                values = [row[field] for row in rows if row[field] is not None]
                summary[field] = fmean(values) if values else None
        selected = [row['selected_k'] for row in quota]
        for field in PREDICTIONS:
            scores = agreement((row[field] for row in quota), selected)
            summary.update({f'{field}_{name}': score for name, score in scores.items()})
        yield summary


def _publish(inputs, jobs, staged, science, context, gate):
    out = inputs.OUT
    paths = tuple(m3.target(out, out / name) for name in TABLES)
    alternative_path = m3.contained(out, out / 'provenance' / 'alternatives.json')
    prior = m3.read_sealed(alternative_path) if alternative_path.exists() else None
    if prior is not None:
        gate = prior['gate']
    extras, mothers = {}, {}
    fieldnames = []
    for index, metrics in enumerate((FEATURES, QUOTAS)):
        fields = set().union(*(schemas[index] for _, schemas in staged.values()))
        fieldnames.append((*LABELS, *metrics, *sorted(fields.difference(LABELS, metrics))))

    with TemporaryDirectory(prefix='.diagnostics-', dir=out) as directory:
        temporary = tuple(Path(directory) / path.name for path in paths)
        with ExitStack() as stack:
            streams = [stack.enter_context(path.open('w', newline='', encoding='utf-8'))
                       for path in temporary]
            feature, quota = (csv.DictWriter(stream, fields, lineterminator='\n')
                              for stream, fields in zip(streams[:2], fieldnames, strict=True))
            feature.writeheader()
            quota.writeheader()
            summary = None
            for job in jobs:
                path = m3.check_receipt(out, staged[job][0], _stage_path(out, job))
                doc = m3.read_sealed(path)
                if gate is None:
                    gate = doc['gate']
                feature.writerows(doc['feature_rows'])
                quota.writerows(doc['quota_rows'])
                for row in _summaries(inputs, job, doc['feature_rows'], doc['quota_rows']):
                    if summary is None:
                        summary = csv.DictWriter(streams[2], tuple(row), lineterminator='\n')
                        summary.writeheader()
                    summary.writerow(row)
                if doc['extras']:
                    s, r, method = job
                    extras[_key(job)] = doc['extras']
                    mothers.setdefault((s, r), set()).add(method)
            for stream in streams:
                stream.flush()
                os.fsync(stream.fileno())

        pairs = {(s, r) for s, r, _ in jobs}
        m3.require(set(mothers) == pairs and len(extras) == 160
                   and all(methods == {'Station_K0_SD', 'Station_QSum'}
                           for methods in mothers.values()),
                   'expected exactly Station_K0_SD and Station_QSum for every episode')
        m3.require(_context(inputs) == context, 'drift protocol, source or science changed during execution')
        m3.verify_gate(out, out, gate)
        alternatives = dict(identity=science['identity'], gate=gate, extras=extras)
        m3.require(prior is None or prior == alternatives, 'published alternatives differ from staged drift')
        for source, destination in zip(temporary, paths, strict=True):
            os.replace(source, destination)
        fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        m3.seal(out, alternative_path, alternatives)
    return (*paths, alternative_path)


def _run(inputs, workers):
    out = inputs.OUT
    context = _context(inputs)
    science = m3.module('phase3c_run').load_science()
    m3.require(_context(inputs) == context, 'drift inputs changed while loading science')
    jobs = tuple(job for job in inputs.jobs() if job[2] in inputs.FACTOR)
    m3.require(len(jobs) == len(set(jobs)) == 640
               and sum(len(inputs.windows(s)) for s in inputs.SCENARIOS) == 184,
               'drift job or window product differs')
    staged = {job: _read_stage(inputs, job, science, context)
              for job in jobs if _stage_path(out, job).exists()}
    pending = [job for job in jobs if job not in staged]
    gate = None
    if pending:
        invocation = out / 'invocations' / uuid4().hex
        gate = m3.run_gate(inputs.ROOT, out, invocation)
        gate_log = m3.verify_gate(out, out, gate)
        progress = m3.target(out, invocation / 'progress.log')
        _progress(f'GATE {gate_log}', progress)
        _progress(f'PHASE 3C drift {len(staged)} resumed, {len(pending)} pending', progress)
        p0 = m3.module('p0_experiment')
        failures = []
        with ProcessPoolExecutor(workers, mp_context=get_context('spawn'),
                                 initializer=p0.init_worker, initargs=(str(gate_log),)) as pool:
            futures = {pool.submit(_run_one, job, science, context, gate): job for job in pending}
            try:
                for future in as_completed(futures):
                    job = futures[future]
                    try:
                        staged[job] = future.result()
                        _progress(f'DONE {len(staged)}/{len(jobs)} {_key(job)}', progress)
                    except Exception:
                        failures.append(_key(job))
                        _progress(f'FAILED {_key(job)}\n{traceback.format_exc().rstrip()}', progress)
            finally:
                for future in futures:
                    future.cancel()
        m3.require(not failures, f'failed Phase 3C drift jobs {failures}, see {progress}')
    m3.require(set(staged) == set(jobs), 'incomplete drift matrix')
    return _publish(inputs, jobs, staged, science, context, gate)


def run(workers=12):
    m3.gpu_environment()
    inputs = m3.module('phase3c_inputs')
    root, out = inputs.ROOT, inputs.OUT
    m3.require(Path.cwd() == root == m3.SOURCE and out.is_dir() and out.resolve() == out
               and root in out.parents and type(workers) is int and 1 <= workers <= 20,
               'invalid project root, frozen output directory or worker count')
    with m3.target(out, out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(inputs, workers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    for path in run(parser.parse_args(argv).workers):
        print(path)


if __name__ == '__main__':
    main()
