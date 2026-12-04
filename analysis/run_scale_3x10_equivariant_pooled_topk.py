"""Evaluate pooled equivariant checkpoints with the archived Top-k trajectory code."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from analysis.run_scale_3x10_equivariant_dnn import stage_evidence, validate_stage, verify_teacher_isolation
from analysis.run_scale_3x10_equivariant_topk import (
    ARCHIVE_ROOT, OUTPUT_ROOT as TOPK_ROOT, SEEDS, TOPK_B1, TOPK_B8, TOPK_B16,
    archived_stage, queue_component, receipts, validate_rows as validate_topk_rows,
)
from analysis.run_scale_3x10_pretrained_dnn import (
    OUTPUT_ROOT as MLP_ROOT, archive_manifest, checkpoint_path, file_receipt, phase_inputs, run_tasks,
    validate_receipt,
)
from analysis.run_scale_3x10_true_dpp import (
    EXACT_DPP_ATOL, HORIZONS, checksum, physical_cores, protected_sources, read_json,
    require_gpu, window_bounds,
)
from analysis.run_solver_objective_audit import (
    OutputLock, atomic_json, atomic_jsonl, digest, git_identity, software_identity, write_csv,
)
from analysis.scale_3x10_trajectory import hash_inputs

OUTPUT_ROOT = ARCHIVE_ROOT.with_name('scale_3x10_equivariant_pooled_topk')
SCHEMA = 'scale-3x10-equivariant-pooled-topk-v1'
METHOD_MAP = dict(zip(
    ('A_equiv_pooled_topk_b1', 'A_equiv_pooled_topk_b8', 'A_equiv_pooled_topk_b16'),
    (TOPK_B1, TOPK_B8, TOPK_B16), strict=True))
METHODS = tuple(METHOD_MAP)
TRUE_DPP_BASELINES = ('LDA_trueDPP', 'C_trueDPP_b16', 'MTD', 'COB', 'LDA_G1')
TOPK_BASELINES = (TOPK_B1, TOPK_B8, TOPK_B16, 'Heuristic_satdelay_topk_b8')


def build_identity(output, gpu):
    offline = read_json(output / 'offline_summary.json')
    prior = archive_manifest()
    prior_topk = archived_stage(TOPK_ROOT)
    rf = prior['identity']['rf_binding']
    if rf != prior_topk['rf_binding']:
        raise ValueError('prior true_dpp and Top-k use different RF data')
    sources = protected_sources()
    for name in (
        'analysis/run_scale_3x10_pretrained_dnn.py',
        'analysis/run_scale_3x10_equivariant_dnn.py',
        'analysis/run_scale_3x10_equivariant_topk.py',
        'analysis/scale_3x10_equivariant_offline.py',
        'analysis/scale_3x10_equivariant_trajectory.py',
        'analysis/scale_3x10_topk_trajectory.py',
        'analysis/scale_3x10_topk_decoder.py',
        'analysis/scale_3x10_topk_offline.py',
        'analysis/run_scale_3x10_equivariant_pooled_topk.py',
        'analysis/scale_3x10_pooled_topk_training.py',
        'analysis/scale_3x10_pooled_topk_report.py',
        'tests/test_scale_3x10_pooled_topk_training.py',
    ):
        path = Path(name)
        if path.is_file():
            sources[name] = digest(path)

    weights = offline['checkpoints_by_seed']
    if offline['selected_alpha'] != .25 or offline['k_fixed'] != 5 or set(weights) != set(map(str, SEEDS)):
        raise ValueError('offline spec is incompatible with the requested pooled experiment')
    for receipt in (*receipts(offline['input_receipts']), *weights.values()):
        path = Path(receipt['path'])
        if not path.is_absolute() or digest(path) != receipt['sha256']:
            raise ValueError(f'offline input changed: {path}')
    source_teachers = read_json(MLP_ROOT / 'pretrain_summary.json')['checkpoints']
    teachers = {}
    for row in source_teachers:
        label = row['capture']['labels']
        validate_receipt(MLP_ROOT, MLP_ROOT / label['path'], label)
        teachers[str(row['eval_seed'])] = {
            'seed': row['train_seed'],
            'labels': dict(label, path=str((MLP_ROOT / label['path']).resolve())),
        }
    return {
        'schema': SCHEMA, 'gpu': gpu, 'evaluation_seeds': list(SEEDS), 'frozen_rf_binding': rf,
        'selected_alpha': offline['selected_alpha'], 'k_fixed': offline['k_fixed'],
        'checkpoint_by_seed': weights, 'teachers': teachers, 'offline_inputs': offline['input_receipts'],
        'offline_summary': file_receipt(output, output / 'offline_summary.json'),
        'archive_sha256': {
            str(ARCHIVE_ROOT.resolve()): {'manifest_sha256': digest(ARCHIVE_ROOT / 'manifest.json'),
                                         'frames_sha256': prior['checksums']['aggregates']['frames.jsonl']},
            str(TOPK_ROOT.resolve()): {'manifest_sha256': prior_topk['manifest_sha256'],
                                      'frames_sha256': prior_topk['frames_sha256']},
        },
        'evaluations': {arm: {'frames': count, 'windows': window_bounds(arm, count),
                              'methods': list(METHODS)} for arm, count in HORIZONS.items()},
        'original_method_for_each_pooled_treatment': METHOD_MAP,
        'topk_solver_and_roundoff_guard_reused_without_changes': True,
        'fallback': 'disabled', 'sources_sha256': sources, 'git': git_identity(),
        'software': software_identity(),
        'threads': {name: os.environ.get(name) for name in (
            'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
            'CUBLAS_WORKSPACE_CONFIG', 'PYTHONHASHSEED')},
    }


def read_baselines(identity, exogenous):
    baselines = defaultdict(list)
    fields = ('cost_mean_seconds', 'backlog_total_mbit', 'backlog_per_user_mbit', 'bs_node_energy_j',
              'bs_virtual_queue_j', 'decision_ms', 'leo_users', 'leo_users_by_bs', 'fallback_winner',
              'online_updates', 'online_update_frame', 'delta_t_before', 'delta_t_after',
              'fallback_selected', 'candidate_count')
    for root, methods in ((ARCHIVE_ROOT, TRUE_DPP_BASELINES), (TOPK_ROOT, TOPK_BASELINES)):
        sha = hashlib.sha256()
        with (root / 'frames.jsonl').open('rb') as stream:
            for line in stream:
                sha.update(line)
                row = json.loads(line)
                arm, seed, method, frame = (row[k] for k in ('arm', 'seed', 'method', 'frame'))
                if method not in methods:
                    continue
                values = baselines[arm, seed, method]
                if (frame != len(values) or row['exogenous_hash'] != exogenous[arm, seed][frame]
                        or hash_inputs(row) != row['exogenous_hash']):
                    raise ValueError(f'baseline no longer matches paired input at {(arm, seed, method, frame)}')
                values.append({**{k: row[k] for k in fields}, 'bs_backlog_mbit': queue_component(row, 'bs'),
                               'sat_backlog_mbit': queue_component(row, 'sat')})
        if sha.hexdigest() != identity['archive_sha256'][str(root.resolve())]['frames_sha256']:
            raise ValueError(f'baseline frame checksum differs in {root}')
    if {key: len(value) for key, value in baselines.items()} != {
            (arm, seed, method): count for arm, count in HORIZONS.items()
            for seed in SEEDS for method in (*TRUE_DPP_BASELINES, *TOPK_BASELINES)}:
        raise ValueError('archived baseline coverage is incomplete')
    return baselines


def validate_rows(rows, key, hashes, mask):
    arm, seed, method = key
    original = METHOD_MAP[method]
    if any(row['method'] != method or row['decoder_method'] != original
           or row['candidate_audit']['evaluated'] for row in rows):
        raise ValueError(f'original decoder or fallback supervision changed at {key}')
    return validate_topk_rows([dict(row, method=original) for row in rows],
                              (arm, seed, original), hashes, mask, profile=False)


def trajectory_job(key, inputs, checkpoint):
    from analysis.scale_3x10_topk_trajectory import run_trajectory

    arm, seed, method = key
    original = METHOD_MAP[method]
    cfg, work, mask, tape, hashes = inputs
    began = time.perf_counter()
    rows = run_trajectory(arm, seed, original, cfg, work, mask, legacy_tape=tape,
                          checkpoint=checkpoint, k_fixed=5, expected_hashes=hashes)
    for row in rows:
        row.update(method=method, decoder_method=original)
    return rows, time.perf_counter() - began


def execute_chunks(output, manifest, inputs, workers, cores):
    folder = output / 'chunks'
    folder.mkdir(exist_ok=True)
    completed, pending = {}, {}
    keys = [(arm, seed, method) for (arm, seed) in inputs for method in METHODS]
    if set(folder.glob('*.json')) - {checkpoint_path(folder, key) for key in keys}:
        raise ValueError('unexpected file in pooled trajectory chunk directory')

    def receipt(seed):
        return manifest['identity']['checkpoint_by_seed'][str(seed)]

    def progress(key):
        manifest['stages']['evaluate'].update(
            complete_chunks=len(completed), expected_chunks=len(keys), last_key=key)
        atomic_json(output / 'manifest.json', manifest)
        print(f'pooled evaluate {len(completed)}/{len(keys)} verified {key}', flush=True)

    def verify(chunk, key):
        _, _, mask, _, hashes = inputs[key[:2]]
        if (chunk['key'] != list(key) or chunk['identity_sha256'] != manifest['identity_sha256']
                or chunk['checkpoint_sha256'] != receipt(key[1])['sha256']
                or not np.isfinite(chunk['elapsed_seconds']) or chunk['elapsed_seconds'] < 0):
            raise ValueError(f'chunk identity mismatch at {key}')
        if chunk['max_true_dpp_abs_error'] != validate_rows(chunk['records'], key, hashes, mask):
            raise ValueError(f'chunk true_dpp summary differs at {key}')

    def persist(key, result):
        rows, seconds = result
        chunk = {'key': list(key), 'identity_sha256': manifest['identity_sha256'],
                 'checkpoint_sha256': receipt(key[1])['sha256'], 'elapsed_seconds': seconds,
                 'records': rows, 'max_true_dpp_abs_error': max(row['true_dpp_abs_error'] for row in rows)}
        verify(chunk, key)
        atomic_json(checkpoint_path(folder, key), dict(chunk, checksum=checksum(chunk)))
        completed[key] = chunk
        progress(list(key))

    for key in keys:
        path = checkpoint_path(folder, key)
        if path.exists():
            chunk = read_json(path)
            if chunk.pop('checksum') != checksum(chunk):
                raise ValueError(f'chunk integrity check failed at {path}')
            verify(chunk, key)
            completed[key] = chunk
        else:
            pending[key] = (key, inputs[key[:2]], Path(receipt(key[1])['path']))
    progress(None)
    run_tasks(pending, trajectory_job, workers, cores, persist)
    return [completed[key] for key in keys], [file_receipt(output, checkpoint_path(folder, key)) for key in keys]


def evaluate(output, manifest, workers, cores):
    from analysis.scale_3x10_pooled_topk_report import summarize

    identity = manifest['identity']
    inputs, _, archive = phase_inputs(identity, with_archive_summary=False)
    isolation = verify_teacher_isolation(identity, archive)
    baselines = read_baselines(identity, archive)
    chunks, proofs = execute_chunks(output, manifest, inputs, workers, cores)
    rows, means, pairs = summarize(chunks, baselines)
    atomic_jsonl(output / 'frames.jsonl', (row for chunk in chunks for row in chunk['records']))
    atomic_json(output / 'summary.json', {'rows': rows, 'method_intervals': means,
                                         'paired_unit': 'environment seed'})
    write_csv(output / 'summary.csv', rows)
    atomic_json(output / 'pair_differences.json', {'rows': pairs, 'difference': 'first - second'})
    write_csv(output / 'pair_differences.csv', pairs)
    return stage_evidence(output, chunks, proofs, 'frames.jsonl', 'summary.json', 'summary.csv',
                          'pair_differences.json', 'pair_differences.csv', rf_mask_mismatches=0,
                          fallback_frames=0, teacher_evaluation_isolation=isolation)


def run(args):
    from analysis.scale_3x10_pooled_topk_report import make_report

    output = OUTPUT_ROOT.resolve()
    cores = physical_cores()
    if not 1 <= args.workers <= len(cores):
        raise ValueError('worker count exceeds the number of distinct physical cores')
    affinity = os.sched_getaffinity(0)
    if args.workers == 1:
        os.sched_setaffinity(0, {cores[0]})
    try:
        gpu, receipt = require_gpu(args.gate_log)
        identity = json.loads(json.dumps(build_identity(output, gpu), allow_nan=False))
        sha = checksum(identity)
        path = output / 'manifest.json'
        with OutputLock(output):
            if path.exists():
                manifest = read_json(path)
                if manifest['identity_sha256'] != sha or manifest['identity'] != identity:
                    raise ValueError('refusing to resume with a different pooled experiment identity')
                if not args.resume:
                    raise FileExistsError('pooled evaluation already started, use --resume')
                if manifest['status'] == 'complete':
                    validate_stage(output, manifest['stages']['evaluate'])
                    validate_receipt(output, output / 'report.md', manifest['report'])
                    print('pooled evaluation already complete and verified', flush=True)
                    return
            else:
                manifest = {'schema': SCHEMA, 'identity': identity, 'identity_sha256': sha, 'stages': {}}
            stage = {'status': 'running', 'gpu_gate': receipt, 'workers': args.workers,
                     'cpu_affinity': cores[:args.workers]}
            manifest['stages']['evaluate'] = stage
            manifest['status'] = 'running'
            atomic_json(path, manifest)
            began = time.perf_counter()
            try:
                result = evaluate(output, manifest, args.workers, cores)
                stage.update(result, status='complete', wall_seconds=time.perf_counter() - began)
                manifest.update(status='complete', true_dpp_atol=EXACT_DPP_ATOL,
                                max_true_dpp_abs_error=stage['max_true_dpp_abs_error'],
                                physical_violations=0, exogenous_mismatches=0, fallback_frames=0)
                make_report(output, manifest)
                manifest['report'] = file_receipt(output, output / 'report.md')
            except Exception as error:
                stage.update(status='failed', error=repr(error), wall_seconds=time.perf_counter() - began)
                manifest['status'] = 'failed'
                atomic_json(path, manifest)
                raise
            atomic_json(path, manifest)
    finally:
        os.sched_setaffinity(0, affinity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate-log', type=Path, default=os.environ.get('LDA_GPU_GATE_LOG'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.gate_log is None:
        parser.error('set LDA_GPU_GATE_LOG or provide a host PASS receipt with --gate-log')
    run(args)


if __name__ == '__main__':
    main()
