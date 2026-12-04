"""Paired Top-k offloading evaluation and single-core decision profiling."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from analysis.run_scale_3x10_equivariant_dnn import (
    OUTPUT_ROOT as EQUIVARIANT_ROOT, stage_evidence, validate_stage,
)
from analysis.run_scale_3x10_pretrained_dnn import (
    ARCHIVE_ROOT, COMPONENTS, EXTRA_METRICS, OUTPUT_ROOT as MLP_ROOT, SEEDS,
    archive_manifest, checkpoint_path, file_receipt, number, paper_legacy_config,
    percent, phase_inputs, profile_summary, run_tasks, summarize_rows, table,
    validate_receipt, verify_serial_gpu,
)
from analysis.run_scale_3x10_equivariant_dnn import verify_teacher_isolation
from analysis.run_scale_3x10_true_dpp import (
    EXACT_DPP_ATOL, HORIZONS, METRIC_KEYS, checksum, describe, legacy_workloads,
    physical_cores, protected_sources, read_json, require_gpu, window_bounds,
)
from analysis.run_search_ablation import build_exogenous_tape
from analysis.run_solver_objective_audit import (
    OutputLock, atomic_bytes, atomic_json, atomic_jsonl, digest, git_identity,
    software_identity, write_csv,
)
from analysis.scale_3x10_trajectory import hash_inputs

OUTPUT_ROOT = ARCHIVE_ROOT.with_name('scale_3x10_equivariant_topk')
SCHEMA = 'scale-3x10-equivariant-topk-v1'
TOPK_B1 = 'A_equiv_topk_b1'
TOPK_B8 = 'A_equiv_topk_b8'
TOPK_B16 = 'A_equiv_topk_b16'
HEURISTIC_B8 = 'Heuristic_satdelay_topk_b8'
METHODS = (TOPK_B1, TOPK_B8, TOPK_B16, HEURISTIC_B8)
BUDGETS = dict(zip(METHODS, (1, 8, 16, 8), strict=True))
PRETRAINED = 'A_trueDPP_pre_frozen_b16'
EQUIVARIANT = 'A_equiv_frozen_b16'
BASELINES = ('C_trueDPP_b16', 'MTD', 'LDA_trueDPP', PRETRAINED, EQUIVARIANT, 'COB', 'LDA_G1')
PAIR_BASELINES = ('C_trueDPP_b16', HEURISTIC_B8, 'MTD', 'LDA_trueDPP', PRETRAINED, EQUIVARIANT)
NEW_METRICS = ('bs_backlog_mean_mbit', 'sat_backlog_mean_mbit',
               'bs_backlog_final_mbit', 'sat_backlog_final_mbit',
               'leo_jain', 'leo_count_zero_rate', 'leo_count_ge_six_rate',
               'mean_eligible_sat_users', 'mean_forced_sat_users')
LIMITS = {'bs_frequency', 'sat_frequency', 'sat_energy'}


def receipts(tree):
    if isinstance(tree, dict):
        if 'path' in tree and 'sha256' in tree:
            yield tree
        for value in tree.values():
            yield from receipts(value)
    elif isinstance(tree, list):
        for value in tree:
            yield from receipts(value)


def archived_stage(root):
    path = root / 'manifest.json'
    published = read_json(path)
    if published['status'] != 'complete':
        raise ValueError(f'archived results are incomplete at {root}')
    frame_receipt = published['stages']['evaluate']['artifacts']['frames.jsonl']
    return {'manifest_sha256': digest(path), 'frames_sha256': frame_receipt['sha256'],
            'status': published['status'], 'rf_binding': published['identity']['frozen_rf_binding']}


def build_identity(output, hardware):
    offline = read_json(output / 'offline_summary.json')
    archive = archive_manifest()
    first = {'manifest_sha256': digest(ARCHIVE_ROOT / 'manifest.json'),
             'frames_sha256': archive['checksums']['aggregates']['frames.jsonl'],
             'rf_binding': archive['identity']['rf_binding']}
    archives = {str(root.resolve()): spec for root, spec in (
        (ARCHIVE_ROOT, first), (MLP_ROOT, archived_stage(MLP_ROOT)),
        (EQUIVARIANT_ROOT, archived_stage(EQUIVARIANT_ROOT)),
    )}
    if any(spec['rf_binding'] != first['rf_binding'] for spec in archives.values()):
        raise ValueError('previous arms use different frozen RF bindings')

    source = protected_sources()
    for name in (
        'analysis/run_scale_3x10_equivariant_dnn.py',
        'analysis/scale_3x10_equivariant_trajectory.py',
        'analysis/scale_3x10_equivariant_offline.py',
        'analysis/run_scale_3x10_pretrained_dnn.py',
        'analysis/scale_3x10_pretrained_trajectory.py',
        'analysis/run_scale_3x10_equivariant_topk.py', 'analysis/scale_3x10_topk_offline.py',
        'analysis/scale_3x10_topk_decoder.py', 'analysis/scale_3x10_topk_trajectory.py',
        'tests/test_scale_3x10_topk.py',
    ):
        source[name] = digest(name)
    weights = offline['checkpoints_by_seed']
    if set(weights) != set(map(str, SEEDS)) or not 0 <= offline['k_fixed'] <= 30:
        raise ValueError('offline result is missing the required policy-seed checkpoints or k')
    for receipt in (*receipts(offline['input_receipts']), *weights.values()):
        path = Path(receipt['path'])
        if not path.is_absolute() or digest(path) != receipt['sha256']:
            raise ValueError(f'input data changed after offline auditing: {path}')

    capture = read_json(MLP_ROOT / 'pretrain_summary.json')['checkpoints']
    teachers = {}
    for row in capture:
        label = row['capture']['labels']
        validate_receipt(MLP_ROOT, MLP_ROOT / label['path'], label)
        seed = row['eval_seed']
        teachers[str(seed)] = {'seed': row['train_seed'],
                               'labels': dict(label, path=str((MLP_ROOT / label['path']).resolve()))}
    return {
        'schema': SCHEMA, 'gpu': hardware, 'evaluation_seeds': list(SEEDS),
        'selected_alpha': offline['selected_alpha'], 'k_fixed': offline['k_fixed'],
        'teachers': teachers, 'checkpoints_by_seed': weights, 'offline_inputs': offline['input_receipts'],
        'offline_summary': file_receipt(output, output / 'offline_summary.json'),
        'evaluation_archives': archives, 'frozen_rf_binding': first['rf_binding'],
        'evaluations': {arm: {'frames': count, 'windows': window_bounds(arm, count), 'methods': list(METHODS)}
                        for arm, count in HORIZONS.items()},
        'profile': {'seed': 42, 'frames': 32, 'methods': list(METHODS)},
        'budgets': BUDGETS, 'fallback': 'disabled', 'guard': {
            'audit_relative_tolerance': 1e-12, 'optimizer_relative_tolerance': 1e-10,
            'same_roundoff_guard_as_equivariant_archive': True,
        },
        'sources_sha256': source, 'git': git_identity(), 'software': software_identity(),
        'threads': {name: os.environ.get(name) for name in
                    ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
                     'NUMEXPR_NUM_THREADS', 'CUBLAS_WORKSPACE_CONFIG', 'PYTHONHASHSEED')},
    }


def queue_component(row, name):
    return float(np.sum(row['after'][f'Q_{name}_bits']) / 1e6)


def read_baselines(identity, exogenous):
    archived = defaultdict(list)
    allowed = (
        (ARCHIVE_ROOT, ('LDA_trueDPP', 'C_trueDPP_b16', 'MTD', 'COB', 'LDA_G1')),
        (MLP_ROOT, (PRETRAINED,)), (EQUIVARIANT_ROOT, (EQUIVARIANT,)),
    )
    raw_keys = (
        'cost_mean_seconds', 'backlog_total_mbit', 'backlog_per_user_mbit', 'bs_node_energy_j',
        'bs_virtual_queue_j', 'decision_ms', 'leo_users', 'leo_users_by_bs', 'fallback_winner',
        'online_updates', 'online_update_frame', 'delta_t_before', 'delta_t_after',
        'fallback_selected', 'candidate_count',
    )
    raw_dnn_keys = ('dnn_base_leo_users', 'dnn_base_leo_by_bs', 'dnn_base_bit_agreement',
                    'dnn_base_eligible_bit_agreement', 'dnn_base_action_selected')
    for root, methods in allowed:
        contract = identity['evaluation_archives'][str(root.resolve())]
        sha = hashlib.sha256()
        with (root / 'frames.jsonl').open('rb') as stream:
            for line in stream:
                sha.update(line)
                row = json.loads(line)
                arm, seed, method, frame = (row[k] for k in ('arm', 'seed', 'method', 'frame'))
                if method not in methods:
                    continue
                group = archived[arm, seed, method]
                if (frame != len(group) or row['exogenous_hash'] != exogenous[arm, seed][frame]
                        or hash_inputs(row) != row['exogenous_hash']):
                    raise ValueError(f'archived frame differs from the paired reference: {(arm, seed, method, frame)}')
                keys = (*raw_keys, *raw_dnn_keys) if 'dnn_base_leo_users' in row else raw_keys
                group.append({**{k: row[k] for k in keys}, 'bs_backlog_mbit': queue_component(row, 'bs'),
                              'sat_backlog_mbit': queue_component(row, 'sat')})
        if sha.hexdigest() != contract['frames_sha256']:
            raise ValueError(f'archived frame file failed its bound SHA-256 at {root}')
    if {key: len(value) for key, value in archived.items()} != {
            (arm, seed, method): frames for arm, frames in HORIZONS.items()
            for seed in SEEDS for method in BASELINES}:
        raise ValueError('archived baselines are missing expected treatments or frames')
    return archived


def validate_rows(rows, key, hashes, mask, *, profile):
    if not rows or len(rows) != len(hashes):
        raise ValueError(f'wrong frame count for {key}')
    arm, _, method = key
    budget = BUDGETS[method]
    errors = []
    for frame, (row, expected) in enumerate(zip(rows, hashes, strict=True)):
        where = (*key, frame)
        if tuple(row[col] for col in ('arm', 'seed', 'method', 'frame')) != where:
            raise ValueError(f'wrong frame identity at {where}')
        if row['exogenous_hash'] != expected or hash_inputs(row) != expected:
            raise ValueError(f'exogenous mismatch at {where}')
        if mask is not None and row['pass_available'] != bool(mask[frame]):
            raise ValueError(f'RF mask mismatch at {where}')
        if (set(row['physical_violations']) != LIMITS or any(row['physical_violations'].values())
                or set(row['solver_rounding_corrections']) != LIMITS):
            raise ValueError(f'physical legality audit failed at {where}')
        active = row['true_dpp_analytic']
        err = abs(active - row['true_dpp_posterior'])
        if (row['upper_objective_mode'] != 'true_dpp' or not np.isfinite(err)
                or err != row['true_dpp_abs_error'] or err > EXACT_DPP_ATOL):
            raise ValueError(f'true_dpp replay failure at {where}')
        errors.append(err)
        if row['compute_device'] != ('cpu' if method == HEURISTIC_B8 else 'cuda:0') or row['online_updates']:
            raise ValueError(f'device or frozen policy check failed at {where}')
        search = row['search_record']
        if (search['budget'] != budget or not 1 <= row['candidate_count'] == search['used'] <= budget
                or search['fallback_used'] or search['reserved_fallback'] or search['search_limit'] != budget
                or row['fallback_selected'] or row['fallback_winner'] is not None):
            raise ValueError(f'budget or fallback audit failed at {where}')
        if method == TOPK_B1 and (search['used'] != 1 or search['direct_used'] != 1 or search['rounds'] != 0):
            raise ValueError(f'budget-one action entered search at {where}')
        if (row['selected_k'] != row['leo_users'] or sum(row['leo_users_by_bs']) != row['selected_k']
                or row['selected_optional_k'] + row['forced_sat_users_count'] != row['selected_k']
                or not 0 <= row['selected_k'] <= row['eligible_sat_users'] <= 30
                or row['selected_optional_k'] > row['eligible_optional_users']):
            raise ValueError(f'cardinality audit failed at {where}')
        if not np.isclose(row['bs_backlog_mbit'] + row['sat_backlog_mbit'],
                          row['backlog_total_mbit'], rtol=1e-12, atol=1e-12):
            raise ValueError(f'queue decomposition disagrees at {where}')
        if profile:
            components = [row[name] for name in COMPONENTS]
            if (not all(np.isfinite(v) and v >= 0 for v in components)
                    or abs(sum(components) - row['decision_ms']) > 1e-6
                    or (method == HEURISTIC_B8 and row['dnn_forward_ms'] != 0)):
                raise ValueError(f'nonadditive timing components at {where}')
    if method != HEURISTIC_B8 and rows[0]['initial_parameter_sha256'] != rows[-1]['final_parameter_sha256']:
        raise ValueError(f'frozen weights changed in {key}')
    return max(errors)


def trajectory_job(key, inputs, checkpoint, k_fixed, profile):
    from analysis.scale_3x10_topk_trajectory import run_trajectory

    cfg, work, mask, tape, hashes = inputs
    began = time.perf_counter()
    rows = run_trajectory(*key, cfg, work, mask, legacy_tape=tape, checkpoint=checkpoint,
                          k_fixed=k_fixed, profile=profile, expected_hashes=hashes)
    return rows, time.perf_counter() - began


def execute_chunks(output, manifest, inputs, workers, cores, *, profile=False):
    phase = 'profile' if profile else 'evaluate'
    folder = output / ('profile' if profile else 'chunks')
    folder.mkdir(exist_ok=True)
    keys = [(arm, seed, method) for (arm, seed) in inputs for method in METHODS]
    pending, complete = {}, {}

    def checkpoint(seed, method):
        return None if method == HEURISTIC_B8 else manifest['identity']['checkpoints_by_seed'][str(seed)]

    def progress(key):
        manifest['stages'][phase].update(complete_chunks=len(complete), expected_chunks=len(keys), last_key=key)
        atomic_json(output / 'manifest.json', manifest)
        print(f'{phase} {len(complete)}/{len(keys)} verified {key}', flush=True)

    def validate(chunk, key, ckpt):
        _, _, mask, _, hashes = inputs[key[:2]]
        if (chunk['key'] != list(key) or chunk['identity_sha256'] != manifest['identity_sha256']
                or chunk['checkpoint_sha256'] != (ckpt['sha256'] if ckpt else None) or chunk['profile'] != profile
                or not np.isfinite(chunk['elapsed_seconds']) or chunk['elapsed_seconds'] < 0):
            raise ValueError(f'chunk identity mismatch at {key}')
        if chunk['max_true_dpp_abs_error'] != validate_rows(chunk['records'], key, hashes, mask, profile=profile):
            raise ValueError(f'chunk score error summary differs at {key}')

    def persist(key, result):
        rows, seconds = result
        ckpt = checkpoint(*key[1:])
        chunk = {'key': list(key), 'identity_sha256': manifest['identity_sha256'],
                 'checkpoint_sha256': ckpt['sha256'] if ckpt else None, 'profile': profile,
                 'elapsed_seconds': seconds, 'records': rows,
                 'max_true_dpp_abs_error': max(row['true_dpp_abs_error'] for row in rows)}
        validate(chunk, key, ckpt)
        atomic_json(checkpoint_path(folder, key), dict(chunk, checksum=checksum(chunk)))
        complete[key] = chunk
        progress(list(key))

    if set(folder.glob('*.json')) - {checkpoint_path(folder, key) for key in keys}:
        raise ValueError(f'unexpected chunks in {folder}')
    for key in keys:
        path = checkpoint_path(folder, key)
        ckpt = checkpoint(*key[1:])
        if path.exists():
            chunk = read_json(path)
            if chunk.pop('checksum') != checksum(chunk):
                raise ValueError(f'chunk checksum mismatch at {path}')
            validate(chunk, key, ckpt)
            complete[key] = chunk
        else:
            pending[key] = (key, inputs[key[:2]], Path(ckpt['path']) if ckpt else None,
                            manifest['identity']['k_fixed'], profile)
    progress(None)
    if profile:
        for key, arguments in pending.items():
            verify_serial_gpu()
            persist(key, trajectory_job(*arguments))
            verify_serial_gpu()
    else:
        run_tasks(pending, trajectory_job, workers, cores, persist)
    return [complete[key] for key in keys], [file_receipt(output, checkpoint_path(folder, key)) for key in keys]


def additional_summary(stats, frames, source):
    stats['bs_backlog_mean_mbit'] = float(np.mean([r['bs_backlog_mbit'] for r in frames]))
    stats['sat_backlog_mean_mbit'] = float(np.mean([r['sat_backlog_mbit'] for r in frames]))
    stats['bs_backlog_final_mbit'] = frames[-1]['bs_backlog_mbit']
    stats['sat_backlog_final_mbit'] = frames[-1]['sat_backlog_mbit']
    counts = np.sum([r['leo_users_by_bs'] for r in frames], axis=0)
    stats['leo_jain'] = float(np.sum(counts) ** 2 / (len(counts) * np.dot(counts, counts))) if np.any(counts) else None
    k = [r['leo_users'] for r in frames]
    stats['selected_k_histogram'] = dict(sorted(Counter(k).items()))
    stats['leo_count_zero_rate'] = k.count(0) / len(k)
    stats['leo_count_ge_six_rate'] = sum(value >= 6 for value in k) / len(k)
    if source == 'topk':
        stats['mean_eligible_sat_users'] = float(np.mean([r['eligible_sat_users'] for r in frames]))
        stats['mean_forced_sat_users'] = float(np.mean([r['forced_sat_users_count'] for r in frames]))
        stats['selected_optional_k_histogram'] = dict(sorted(Counter(
            r['selected_optional_k'] for r in frames).items()))
        stats['first_batch_k_histogram'] = dict(sorted(Counter(r['first_batch_k'] for r in frames).items()))


def aggregate(chunks, archived):
    observations = []
    by_case = {tuple(chunk['key']): chunk['records'] for chunk in chunks}
    for datasets, source in ((by_case, 'topk'), (archived, 'archive')):
        for key, frames in datasets.items():
            for stats in summarize_rows(key, frames, source):
                window = frames[stats['frame_start']:stats['frame_stop_exclusive']]
                additional_summary(stats, window, source)
                observations.append(stats)
    groups = defaultdict(lambda: defaultdict(dict))
    for row in observations:
        groups[row['arm'], row['window']][row['method']][row['seed']] = row
    intervals, pairs = [], []
    for (arm, window), methods in groups.items():
        if set(methods) != set(METHODS + BASELINES) or any(set(seeds) != set(SEEDS) for seeds in methods.values()):
            raise ValueError(f'incomplete pairing at {arm}/{window}')
        for metric in (*METRIC_KEYS, *EXTRA_METRICS, *NEW_METRICS):
            values = {method: {seed: row[metric] for seed, row in seeds.items()
                               if row.get(metric) is not None} for method, seeds in methods.items()}
            for method, by_seed in values.items():
                if by_seed:
                    intervals.append(dict(arm=arm, window=window, method=method, metric=metric, **describe(by_seed)))
            for treatment in METHODS:
                for baseline in (*BASELINES, *METHODS):
                    if treatment == baseline:
                        continue
                    by_seed = {seed: value - values[baseline][seed] for seed, value in values[treatment].items()
                               if seed in values[baseline]}
                    if by_seed:
                        pairs.append(dict(arm=arm, window=window, first=treatment, second=baseline,
                                          metric=metric, **describe(by_seed)))
    return observations, intervals, pairs


def run_evaluation(output, manifest, workers, cores):
    identity = manifest['identity']
    inputs, _, references = phase_inputs(identity, with_archive_summary=False)
    isolation = verify_teacher_isolation(identity, references)
    prior = read_baselines(identity, references)
    chunks, proof = execute_chunks(output, manifest, inputs, workers, cores)
    observations, intervals, pairs = aggregate(chunks, prior)
    atomic_jsonl(output / 'frames.jsonl', (row for chunk in chunks for row in chunk['records']))
    atomic_json(output / 'summary.json', {'rows': observations, 'method_intervals': intervals,
                                         'paired_unit': 'environment seed'})
    write_csv(output / 'summary.csv', observations)
    atomic_json(output / 'pair_differences.json', {'rows': pairs, 'difference': 'first - second'})
    write_csv(output / 'pair_differences.csv', pairs)
    return stage_evidence(output, chunks, proof, 'frames.jsonl', 'summary.json', 'summary.csv',
                          'pair_differences.json', 'pair_differences.csv', rf_mask_mismatches=0,
                          fallback_frames=0, teacher_evaluation_isolation=isolation)


def run_profile(output, manifest, workers, cores):
    before = verify_serial_gpu()
    reference = {}
    for method in METHODS:
        path = checkpoint_path(output / 'chunks', ('legacy', 42, method))
        chunk = read_json(path)
        if chunk.pop('checksum') != checksum(chunk):
            raise ValueError('archived evaluation chunk differs from its checksum')
        reference[method] = chunk['records'][:32]
    hashes = [row['exogenous_hash'] for row in reference[TOPK_B16]]
    cfg = paper_legacy_config(32)
    inputs = {('legacy', 42): (cfg, legacy_workloads(cfg, 32, 42), None,
                               build_exogenous_tape(cfg, 32, 42), hashes)}
    chunks, proof = execute_chunks(output, manifest, inputs, workers, cores, profile=True)
    for chunk in chunks:
        for a, b in zip(chunk['records'], reference[chunk['key'][2]], strict=True):
            if any(a[field] != b[field] for field in ('exogenous_hash', 'action', 'after_state_hash')):
                raise ValueError('profiling differs from closed-loop policy output')
    after = verify_serial_gpu()
    cpu, = os.sched_getaffinity(0)
    topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
    info = {'pid': os.getpid(), 'logical_cpu': cpu,
            'topology': {field: (topology / field).read_text().strip() for field in (
                'physical_package_id', 'core_id', 'thread_siblings_list')},
            'compute_processes_before': before, 'compute_processes_after': after,
            'methods': profile_summary(chunks)}
    atomic_json(output / 'profile_summary.json', info)
    atomic_jsonl(output / 'profile_frames.jsonl', (row for chunk in chunks for row in chunk['records']))
    return stage_evidence(output, chunks, proof, 'profile_summary.json', 'profile_frames.jsonl',
                          identical_evaluation_prefix_actions_and_states=True)


def make_report(output, manifest):
    offline = read_json(output / 'offline_summary.json')
    summary = read_json(output / 'summary.json')
    profile = read_json(output / 'profile_summary.json')
    means = {(r['arm'], r['window'], r['method'], r['metric']): r['mean']
             for r in summary['method_intervals']}
    pairs = {(r['arm'], r['window'], r['first'], r['second'], r['metric']): r
             for r in read_json(output / 'pair_differences.json')['rows']}
    lines = [
        '# 3 BS × 10 UE 全局卫星基数解码', '',
        f'沿用冻结等变权重，离线选择 α={offline["selected_alpha"]:.2f}，直出固定 k={offline["k_fixed"]}。'
        '评估匹配三位独立老师与三个环境种子。所有新处理均关闭 COB 与 MTD 兜底。'
        'DNN 与纯信道两个 b=8 使用相同基数候选、物理投影、资源求解和 true_dpp 评分。', '',
        '## Phase 0 · 排序质量', '',
        'PR-AUC 使用 Average Precision。Top-5 和 Precision@k_true 按帧计算。'
        '同老师均值使用三个同老师配对，跨老师均值使用六个有方向的配对。'
        '超参按同老师 PR-AUC、Top-5 Precision 顺序选择。跨老师结果用于审计。', '',
    ]
    metric_names = ('average_precision', 'roc_auc', 'top5_precision', 'top5_recall', 'precision_at_k_true')

    def rank_columns(row):
        label = row['model_family']
        if row.get('alpha') is not None:
            label += f' α={row["alpha"]:.2f}'
        relation = '同老师' if row['relation'] == 'same' else '跨老师'
        return label, relation, *(number(row[key], 4) for key in metric_names)

    rank_headers = ('排序', '验证', 'PR-AUC', 'ROC-AUC', 'Top-5 Precision', 'Top-5 Recall', 'Precision@k_true')
    lines += table(rank_headers, (rank_columns(row) for row in offline['validation_macro']))
    lines += table((*rank_headers, '训练老师', '验证老师'), (
        [*rank_columns(row), row.get('train_teacher_seed'), row.get('validation_teacher_seed')]
        for row in offline['validation_matrix']))
    lines += ['## Phase 1 · 闭环指标', '',
              '各窗口按环境种子等权平均。配对差为同种子内处理减基线，区间为描述性 t 区间。'
              '选中基数统计实际执行的上星用户数。RF 若有仅可走卫星的任务，优先保留这些必选项，'
              '基数扫描针对其余同时可走 BS 和卫星的任务。站间均衡度是三站窗口上星总量的 Jain 指数。', '']
    metrics = (
        ('delay_penalty_s', '时延 s'), ('mean_backlog_mbit', '平均总积压 Mbit'),
        ('bs_backlog_mean_mbit', 'BS 平均 Mbit'), ('sat_backlog_mean_mbit', 'SAT 平均 Mbit'),
        ('final_backlog_mbit', '末帧总积压 Mbit'), ('bs_backlog_final_mbit', 'BS 末帧 Mbit'),
        ('sat_backlog_final_mbit', 'SAT 末帧 Mbit'), ('backlog_positive_rate', '积压>0'),
        ('bs_energy_j_per_bs_frame', '能耗 J/BS/帧'), ('bs_over_180_j_rate', 'BS>180 J'),
        ('bs_virtual_mean_j', '虚拟队列均值 J'), ('bs_virtual_final_j', '虚拟队列末值 J'),
    )
    ratios = {'backlog_positive_rate', 'bs_over_180_j_rate', 'fallback_mtd_rate',
              'decision_le_150_ms_rate'}
    diagnostics = (
        ('mean_leo_users', 'LEO/帧'), ('mean_leo_bs0', 'BS0'), ('mean_leo_bs1', 'BS1'),
        ('mean_leo_bs2', 'BS2'), ('leo_jain', '站间 Jain'), ('mean_forced_sat_users', '必选 LEO/帧'),
        ('fallback_mtd_rate', 'MTD 兜底'), ('mean_candidate_count', '候选/帧'),
        ('decision_mean_ms', '决策均值 ms'), ('decision_p95_ms', '决策 P95 ms'),
        ('decision_le_150_ms_rate', '≤150 ms'),
    )
    groups = defaultdict(Counter)
    for row in summary['rows']:
        key = row['arm'], row['window'], row['method']
        groups[key].update({int(k): count for k, count in row['selected_k_histogram'].items()})

    def values(arm, window, method, columns):
        return [(percent if key in ratios else number)(means.get((arm, window, method, key)))
                for key, _ in columns]

    for arm, focus in (('legacy', 'full512'), ('rf', 'pass_window')):
        for window in (focus, *(name for name in window_bounds(arm, HORIZONS[arm]) if name != focus)):
            lines += [f'### {arm} · {window}', '']
            for columns in (metrics, diagnostics):
                lines += table(('方法', *(name for _, name in columns)), (
                    [method, *values(arm, window, method, columns)] for method in (*METHODS, *BASELINES)))
            lines += table(('方法', '实际选中 k 与对应帧数'), (
                [method, ' / '.join(f'{k}={count}' for k, count in sorted(groups[arm, window, method].items()))]
                for method in (*METHODS, *BASELINES)))
            if window != focus:
                continue
            measures = ('delay_penalty_s', 'mean_backlog_mbit', 'bs_backlog_mean_mbit',
                        'sat_backlog_mean_mbit', 'bs_energy_j_per_bs_frame')

            def display(treatment, baseline, metric):
                row = pairs[arm, window, treatment, baseline, metric]
                return f'{row["mean"]:+.3f} [{row["ci95_low"]:+.3f}, {row["ci95_high"]:+.3f}]'

            lines += table(('处理', '基线', 'Δ时延 s', 'Δ总积压 Mbit', 'ΔBS Mbit', 'ΔSAT Mbit',
                            'Δ能耗 J/BS/帧'), (
                [treatment, baseline, *(display(treatment, baseline, metric) for metric in measures)]
                for treatment in METHODS for baseline in PAIR_BASELINES if treatment != baseline))
    lines += ['逐种子值、各 k 直方图和全部差值见 `summary.json` 与 `pair_differences.json`。', '',
              '## Phase 2 · 单进程单核耗时', '',
              f'使用种子 42 的 legacy 前 32 帧，绑定逻辑 CPU {profile["logical_cpu"]}。'
              '剖析前缀的外生输入、离散与连续动作以及后状态均与正式闭环逐帧核对。', '']
    lines += table(('方法', '均值 ms', 'P95 ms', '≤150 ms', 'DNN 含特征 ms',
                    'BS 求解 ms', 'LEO 求解 ms', '其他 ms'), (
        [row['method'], number(row['decision_mean_ms']), number(row['decision_p95_ms']),
         percent(row['decision_le_150_ms_rate']), *(number(row[key]) for key in COMPONENTS)]
        for row in profile['methods']))
    stage = manifest['stages']['evaluate']
    lines += [
        '## 完整性', '',
        f'- 核对 {stage["frames"]} 个闭环帧和 {manifest["stages"]["profile"]["frames"]} 个剖析帧，'
        f'外生哈希零错配，RF 掩码一致，最大 true_dpp 误差 {manifest["max_true_dpp_abs_error"]:.3e}。',
        '- 采用与上轮等变评测相同的数值保护。其将原求解器相对容差 1e-10 内的正残差缩回标称上限，'
        '随后以 1e-12 相对容差审计选中动作。物理约束零越界。原值和数值调整次数已记录。',
        '- 老师数据只用于离线验证与训练集基数计算。训练与评估的外生输入交集为空。'
        '所有评估使用归档权重，样本选择与权重哈希可追溯。', '',
    ]
    atomic_bytes(output / 'report.md', '\n'.join(lines).encode())


def run(args):
    phase = args.phase
    output = OUTPUT_ROOT.resolve()
    cores = physical_cores()
    if not 1 <= args.workers <= len(cores) or (phase == 'profile' and args.workers != 1):
        raise ValueError('use available distinct physical cores; profile requires one core')
    affinity = os.sched_getaffinity(0)
    if args.workers == 1:
        os.sched_setaffinity(0, {cores[0]})
    try:
        gpu, gate = require_gpu(args.gate_log)
        identity = json.loads(json.dumps(build_identity(output, gpu), allow_nan=False))
        sha = checksum(identity)
        path = output / 'manifest.json'
        with OutputLock(output):
            if path.exists():
                manifest = read_json(path)
                if manifest['identity_sha256'] != sha or manifest['identity'] != identity:
                    raise ValueError('refusing to resume with a changed experiment identity')
            else:
                manifest = {'schema': SCHEMA, 'identity': identity, 'identity_sha256': sha, 'stages': {}}
            stages = manifest['stages']
            if phase == 'profile':
                if stages.get('evaluate', {}).get('status') != 'complete':
                    raise RuntimeError('complete closed-loop evaluation before serial profiling')
                validate_stage(output, stages['evaluate'])
            if phase in stages and not args.resume:
                raise FileExistsError(f'{phase} already started, use --resume')
            if stages.get(phase, {}).get('status') == 'complete':
                validate_stage(output, stages[phase])
                if phase == 'profile':
                    validate_receipt(output, output / 'report.md', manifest['report'])
                print(f'{phase} already complete and verified', flush=True)
                return
            stages[phase] = {'status': 'running', 'gpu_gate': gate, 'workers': args.workers,
                             'cpu_affinity': cores[:args.workers]}
            manifest['status'] = 'running'
            atomic_json(path, manifest)
            started = time.perf_counter()
            try:
                result = (run_profile if phase == 'profile' else run_evaluation)(
                    output, manifest, args.workers, cores)
                stages[phase].update(result, status='complete', wall_seconds=time.perf_counter() - started)
                if phase == 'profile':
                    manifest.update(status='complete', true_dpp_atol=EXACT_DPP_ATOL, physical_violations=0,
                                    exogenous_mismatches=0, fallback_frames=0, max_true_dpp_abs_error=max(
                                        stage['max_true_dpp_abs_error'] for stage in stages.values()))
                    make_report(output, manifest)
                    manifest['report'] = file_receipt(output, output / 'report.md')
            except Exception as error:
                stages[phase].update(status='failed', error=repr(error),
                                     wall_seconds=time.perf_counter() - started)
                manifest['status'] = 'failed'
                atomic_json(path, manifest)
                raise
            atomic_json(path, manifest)
    finally:
        os.sched_setaffinity(0, affinity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('evaluate', 'profile'), required=True)
    parser.add_argument('--gate-log', type=Path, default=os.environ.get('LDA_GPU_GATE_LOG'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.gate_log is None:
        parser.error('set LDA_GPU_GATE_LOG or provide a host PASS receipt with --gate-log')
    run(args)


if __name__ == '__main__':
    main()
