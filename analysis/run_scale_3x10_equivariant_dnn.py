"""Run the paired, frozen equivariant-policy evaluation after offline training."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from analysis.run_scale_3x10_pretrained_dnn import (
    ARCHIVE_ROOT, COMPONENTS, EXTRA_METRICS, OUTPUT_ROOT as MLP_ROOT, SEEDS,
    archive_manifest, checkpoint_path, file_receipt, number, paper_legacy_config,
    percent, phase_inputs, profile_summary, run_tasks, summarize_rows, table,
    validate_receipt, verify_serial_gpu,
)
from analysis.run_scale_3x10_true_dpp import (
    EXACT_DPP_ATOL, HORIZONS, METRIC_KEYS, checksum, describe, physical_cores,
    protected_sources, read_json, require_gpu, window_bounds,
)
from analysis.run_search_ablation import build_exogenous_tape
from analysis.run_solver_objective_audit import (
    OutputLock, atomic_bytes, atomic_json, atomic_jsonl, digest, git_identity,
    software_identity, write_csv,
)
from analysis.scale_3x10_trajectory import hash_inputs

OUTPUT_ROOT = ARCHIVE_ROOT.with_name('scale_3x10_equivariant_dnn')
SCHEMA = 'scale-3x10-equivariant-dnn-v1'
LIMIT_NAMES = ('bs_frequency', 'sat_frequency', 'sat_energy')
DNN_ONLY_B1 = 'A_equiv_dnn_only_b1'
FROZEN_B8 = 'A_equiv_frozen_b8'
FROZEN_B16 = 'A_equiv_frozen_b16'
FROZEN_B16_NOFB = 'A_equiv_frozen_b16_nofb'
METHODS = (DNN_ONLY_B1, FROZEN_B8, FROZEN_B16, FROZEN_B16_NOFB)
PROFILE_METHODS = METHODS[:3]
BUDGETS = dict(zip(METHODS, (1, 8, 16, 16), strict=True))
MLP = 'A_trueDPP_pre_frozen_b16'
BASELINES = (MLP, 'C_trueDPP_b16', 'MTD', 'LDA_trueDPP', 'COB', 'LDA_G1')
PROJECTED_METRIC = 'dnn_projected_base_action_selected_rate'
OFFLINE_MODELS = ('mlp_alpha_0p50', 'equiv_alpha_0p50', 'equiv_balanced')


def build_identity(output, hardware):
    previous = archive_manifest()
    equiv = read_json(output / 'offline_summary.json')
    archived_mlp = read_json(MLP_ROOT / 'manifest.json')
    if archived_mlp['status'] != 'complete' or archived_mlp['identity']['frozen_rf_binding'] != previous['identity']['rf_binding']:
        raise ValueError('MLP archive is incomplete or has a different frozen RF binding')
    source_hashes = protected_sources()
    for name in (
        'analysis/run_scale_3x10_equivariant_dnn.py',
        'analysis/run_scale_3x10_pretrained_dnn.py',
        'analysis/scale_3x10_equivariant_offline.py',
        'analysis/scale_3x10_equivariant_trajectory.py',
        'analysis/scale_3x10_pretrained_trajectory.py',
        'analysis/scale_3x10_pretrain_teacher.py',
        'tests/test_equivariant_actor.py',
    ):
        source_hashes[name] = digest(name)
    checkpoints = equiv['checkpoint_by_seed']
    if set(checkpoints) != set(map(str, SEEDS)):
        raise ValueError('expected one distinct checkpoint for each evaluation seed')
    for receipt in checkpoints.values():
        validate_receipt(output, output / receipt['path'], receipt)

    teacher = read_json(MLP_ROOT / 'pretrain_summary.json')
    teachers = {}
    for entry in teacher['checkpoints']:
        seed = entry['eval_seed']
        labels = entry['capture']['labels']
        weight = entry['training']['checkpoint']
        validate_receipt(MLP_ROOT, MLP_ROOT / labels['path'], labels)
        validate_receipt(MLP_ROOT, MLP_ROOT / weight['path'], weight)
        teachers[str(seed)] = {
            'seed': entry['train_seed'],
            'labels': dict(labels, path=str((MLP_ROOT / labels['path']).resolve())),
            'archived_mlp': dict(weight, path=str((MLP_ROOT / weight['path']).resolve())),
        }
    if {int(seed): spec['seed'] for seed, spec in teachers.items()} != {seed: 7000 + seed for seed in SEEDS}:
        raise ValueError('teacher and evaluation seed binding is invalid')
    return {
        'schema': SCHEMA, 'evaluation_seeds': list(SEEDS), 'gpu': hardware,
        'git': git_identity(), 'software': software_identity(), 'sources_sha256': source_hashes,
        'frozen_rf_binding': previous['identity']['rf_binding'],
        'evaluations': {arm: {'frames': frames, 'windows': window_bounds(arm, frames),
                              'methods': list(METHODS)} for arm, frames in HORIZONS.items()},
        'budgets': BUDGETS, 'frozen': True, 'teachers': teachers,
        'candidate_resource_guard': {
            'solver_feasibility_rtol': 1e-10,
            'projection': 'cap candidate frequencies and LEO energy before scoring',
            'projection_scope': 'only positive residual within the original solver tolerance',
            'audit_rtol': 1e-12,
            'strict_unmodified_solver_witness': file_receipt(
                output, output / 'provenance' / 'strict-resource-witness.json'),
        },
        'offline_summary': file_receipt(output, output / 'offline_summary.json'),
        'equivariant_checkpoints': checkpoints,
        'true_dpp_archive': {
            'manifest_sha256': digest(ARCHIVE_ROOT / 'manifest.json'),
            'frames_sha256': previous['checksums']['aggregates']['frames.jsonl'],
        },
        'mlp_archive': {
            'manifest_sha256': digest(MLP_ROOT / 'manifest.json'),
            'frames': archived_mlp['stages']['evaluate']['artifacts']['frames.jsonl'],
        },
        'profile': {'seed': 42, 'frames': 32, 'methods': list(PROFILE_METHODS)},
        'threads': {key: os.environ.get(key) for key in (
            'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
            'PYTHONHASHSEED', 'CUBLAS_WORKSPACE_CONFIG')},
    }


def archived_mlp_rows(archive, receipt):
    path = MLP_ROOT / receipt['path']
    wanted = defaultdict(list)
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for line in stream:
            sha.update(line)
            row = json.loads(line)
            arm, seed, method, frame = (row[key] for key in ('arm', 'seed', 'method', 'frame'))
            if hash_inputs(row) != row['exogenous_hash'] or row['exogenous_hash'] != archive[arm, seed][frame]:
                raise ValueError(f'archived MLP run is not paired at {(arm, seed, method, frame)}')
            if method == MLP:
                group = wanted[arm, seed, method]
                if frame != len(group):
                    raise ValueError(f'archived MLP frame order differs at {(arm, seed, frame)}')
                group.append(row)
    if sha.hexdigest() != receipt['sha256'] or path.stat().st_size != receipt['bytes']:
        raise ValueError('archived MLP frame file differs from its receipt')
    if {key: len(rows) for key, rows in wanted.items()} != {
            (arm, seed, MLP): frames for arm, frames in HORIZONS.items() for seed in SEEDS}:
        raise ValueError('archived MLP horizon or seed coverage differs')
    return wanted


def verify_teacher_isolation(identity, archive):
    training_hashes = set()
    expected = {value for sequence in archive.values() for value in sequence}
    for seed, info in identity['teachers'].items():
        with np.load(info['labels']['path'], allow_pickle=False) as data:
            if (data['train_seed'].item() != 7000 + int(seed) or data['eval_seed'].item() != int(seed)
                    or data['channel_backend'].item() != 'legacy'):
                raise ValueError(f'teacher NPZ contains a mismatched training seed for {seed}')
            training_hashes.update(data['exogenous_hashes'].tolist())
    if len(training_hashes) != 1536 or len(expected) != 1920 or training_hashes & expected:
        raise ValueError('teacher inputs intersect evaluation inputs or frame coverage differs')
    return {'teacher_unique_frames': len(training_hashes), 'evaluation_unique_frames': len(expected),
            'shared_frames': len(training_hashes & expected)}


def validate_rows(rows, key, hashes, mask, *, profile):
    if len(rows) != len(hashes):
        raise ValueError(f'wrong horizon for {key}')
    errors = []
    for i, (row, expected) in enumerate(zip(rows, hashes, strict=True)):
        where = (*key, i)
        if tuple(row[name] for name in ('arm', 'seed', 'method', 'frame')) != where:
            raise ValueError(f'wrong frame identity at {where}')
        if row['exogenous_hash'] != expected or hash_inputs(row) != expected:
            raise ValueError(f'exogenous mismatch at {where}')
        if mask is not None and bool(mask[i]) != row['pass_available']:
            raise ValueError(f'RF mask mismatch at {where}')
        if set(row['physical_violations']) != set(LIMIT_NAMES) or any(
                row['physical_violations'].values()):
            raise ValueError(f'physical violation at {where}')
        counts = row['solver_rounding_corrections']
        excess = row['solver_rounding_max_raw_excess']
        if (set(counts) != set(LIMIT_NAMES) or set(excess) != set(counts)
                or any(counts[name] < 0 or not np.isfinite(excess[name]) or excess[name] < 0
                       or bool(counts[name]) != bool(excess[name]) for name in LIMIT_NAMES)):
            raise ValueError(f'physical roundoff accounting is inconsistent at {where}')
        err = abs(row['true_dpp_analytic'] - row['true_dpp_posterior'])
        if (row['upper_objective_mode'] != 'true_dpp' or not np.isfinite(err)
                or err != row['true_dpp_abs_error'] or err > EXACT_DPP_ATOL):
            raise ValueError(f'true_dpp replay failure at {where}')
        errors.append(err)
        if (row['delta_t_before'] != .5 or row['delta_t_after'] != .5
                or row['online_updates'] != 0 or row['compute_device'] != 'cuda:0'):
            raise ValueError(f'policy not frozen on the designated GPU at {where}')
        search = row['search_record']
        budget = BUDGETS[key[2]]
        if search['budget'] != budget or not 1 <= row['candidate_count'] == search['used'] <= budget:
            raise ValueError(f'incorrect budget accounting at {where}')
        disabled = key[2] in (DNN_ONLY_B1, FROZEN_B16_NOFB)
        if disabled and (search['fallback_used'] or search['reserved_fallback']
                         or search['search_limit'] != budget or row['fallback_selected']
                         or row['fallback_winner'] is not None):
            raise ValueError(f'fallback used in a disabled treatment at {where}')
        if key[2] == DNN_ONLY_B1 and (
                not row['dnn_projected_base_action_selected'] or search['direct_used'] != 1
                or search['search_used'] != 0):
            raise ValueError(f'budget-one action differs from feasible actor base at {where}')
        if not (sum(row['dnn_base_leo_by_bs']) == row['dnn_base_leo_users']
                and 0 <= row['dnn_base_bit_agreement'] <= 1
                and row['dnn_base_action_selected'] == (row['dnn_base_bit_agreement'] == 1.0)):
            raise ValueError(f'invalid raw-actor diagnostics at {where}')
        if profile:
            components = [row[name] for name in COMPONENTS]
            if (not all(np.isfinite(value) and value >= 0 for value in components)
                    or abs(sum(components) - row['decision_ms']) > 1e-6):
                raise ValueError(f'inconsistent timing components at {where}')
    if rows[0]['initial_parameter_sha256'] != rows[-1]['final_parameter_sha256']:
        raise ValueError(f'frozen parameters changed in {key}')
    return max(errors)


def trajectory_job(key, spec, checkpoint, profile):
    from analysis.scale_3x10_equivariant_trajectory import run_trajectory

    cfg, work, mask, tape, hashes = spec
    started = time.perf_counter()
    rows = run_trajectory(*key, cfg, work, mask, legacy_tape=tape, checkpoint=checkpoint,
                          profile=profile, expected_hashes=hashes)
    return rows, time.perf_counter() - started


def execute_chunks(output, manifest, inputs, workers, cores, *, profile=False):
    phase = 'profile' if profile else 'evaluate'
    methods = PROFILE_METHODS if profile else METHODS
    folder = output / ('profile' if profile else 'chunks')
    folder.mkdir(exist_ok=True)
    keys = [(arm, seed, method) for (arm, seed) in inputs for method in methods]
    pending, completed = {}, {}

    def progress(key):
        stage = manifest['stages'][phase]
        stage.update(complete_chunks=len(completed), expected_chunks=len(keys), last_key=key)
        atomic_json(output / 'manifest.json', manifest)
        print(f'{phase} {len(completed)}/{len(keys)} verified {key}', flush=True)

    def receipt_for(key):
        return manifest['identity']['equivariant_checkpoints'][str(key[1])]

    def validate(chunk, key):
        _, _, mask, _, hashes = inputs[key[:2]]
        if (chunk['key'] != list(key) or chunk['identity_sha256'] != manifest['identity_sha256']
                or chunk['checkpoint_sha256'] != receipt_for(key)['sha256'] or chunk['profile'] != profile
                or not np.isfinite(chunk['elapsed_seconds']) or chunk['elapsed_seconds'] < 0):
            raise ValueError(f'chunk identity mismatch for {key}')
        maximum = validate_rows(chunk['records'], key, hashes, mask, profile=profile)
        if chunk['max_true_dpp_abs_error'] != maximum:
            raise ValueError(f'chunk error summary disagrees for {key}')

    def persist(key, result):
        rows, elapsed = result
        chunk = {'key': list(key), 'identity_sha256': manifest['identity_sha256'],
                 'checkpoint_sha256': receipt_for(key)['sha256'], 'profile': profile,
                 'records': rows, 'elapsed_seconds': elapsed,
                 'max_true_dpp_abs_error': max(row['true_dpp_abs_error'] for row in rows)}
        validate(chunk, key)
        atomic_json(checkpoint_path(folder, key), dict(chunk, checksum=checksum(chunk)))
        completed[key] = chunk
        progress(list(key))

    if set(folder.glob('*.json')) - {checkpoint_path(folder, key) for key in keys}:
        raise ValueError(f'unexpected chunks in {folder}')
    for key in keys:
        path = checkpoint_path(folder, key)
        if path.exists():
            chunk = read_json(path)
            if chunk.pop('checksum') != checksum(chunk):
                raise ValueError(f'chunk checksum mismatch at {path}')
            validate(chunk, key)
            completed[key] = chunk
        else:
            pending[key] = (key, inputs[key[:2]], output / receipt_for(key)['path'], profile)

    progress(None)
    if profile:
        for key, args in pending.items():
            verify_serial_gpu()
            persist(key, trajectory_job(*args))
            verify_serial_gpu()
    else:
        run_tasks(pending, trajectory_job, workers, cores, persist)
    return [completed[key] for key in keys], [file_receipt(output, checkpoint_path(folder, key))
                                              for key in keys]


def aggregate(chunks, archived):
    observations = []
    for key, frames, source in (
        *((tuple(chunk['key']), chunk['records'], 'equivariant') for chunk in chunks),
        *((key, frames, 'archive') for key, frames in archived.items()),
    ):
        for stats in summarize_rows(key, frames, source):
            if source == 'equivariant':
                group = frames[stats['frame_start']:stats['frame_stop_exclusive']]
                stats[PROJECTED_METRIC] = float(np.mean(
                    [row['dnn_projected_base_action_selected'] for row in group]))
            observations.append(stats)

    groups = defaultdict(lambda: defaultdict(dict))
    for row in observations:
        groups[row['arm'], row['window']][row['method']][row['seed']] = row
    intervals, pairs = [], []
    for (arm, window), methods in groups.items():
        if (set(methods) != set(METHODS + BASELINES)
                or any(set(seeds) != set(SEEDS) for seeds in methods.values())):
            raise ValueError(f'incomplete method or pairing coverage in {arm}/{window}')
        for metric in (*METRIC_KEYS, *EXTRA_METRICS, PROJECTED_METRIC):
            values = {method: {seed: row[metric] for seed, row in seeds.items()
                               if row.get(metric) is not None}
                      for method, seeds in methods.items()}
            for method, by_seed in values.items():
                if by_seed:
                    intervals.append(dict(arm=arm, window=window, method=method, metric=metric,
                                          **describe(by_seed)))
            for left in METHODS:
                for right in (*BASELINES, *METHODS):
                    if left == right:
                        continue
                    by_seed = {seed: value - values[right][seed] for seed, value in values[left].items()
                               if seed in values[right]}
                    if by_seed:
                        pairs.append(dict(arm=arm, window=window, first=left, second=right, metric=metric,
                                          **describe(by_seed)))
    return observations, intervals, pairs


def run_evaluation(output, manifest, workers, cores):
    identity = manifest['identity']
    inputs, older, archive = phase_inputs(identity, with_archive_summary=True)
    isolation = verify_teacher_isolation(identity, archive)
    baselines = {key: rows for key, rows in older.items() if key[2] in BASELINES}
    baselines.update(archived_mlp_rows(archive, identity['mlp_archive']['frames']))
    chunks, receipts = execute_chunks(output, manifest, inputs, workers, cores)
    summaries, means, pairs = aggregate(chunks, baselines)
    atomic_jsonl(output / 'frames.jsonl', (row for chunk in chunks for row in chunk['records']))
    atomic_json(output / 'summary.json', {'rows': summaries, 'method_intervals': means,
                                         'paired_unit': 'environment seed'})
    write_csv(output / 'summary.csv', summaries)
    atomic_json(output / 'pair_differences.json', {'rows': pairs, 'difference': 'first - second'})
    write_csv(output / 'pair_differences.csv', pairs)
    return stage_evidence(output, chunks, receipts, 'frames.jsonl', 'summary.json', 'summary.csv',
                          'pair_differences.json', 'pair_differences.csv',
                          teacher_evaluation_isolation=isolation, rf_mask_mismatches=0)


def stage_evidence(output, chunks, receipts, *names, **extra):
    excess, corrected, before_guard = Counter(), Counter(), Counter()
    affected_frames = 0
    for chunk in chunks:
        for row in chunk['records']:
            corrected.update(row['solver_rounding_corrections'])
            affected_frames += any(row['solver_rounding_corrections'].values())
            for name, value in row['solver_rounding_max_raw_excess'].items():
                before_guard[name] = max(before_guard[name], value)
            for name, value in row['physical_raw_excess'].items():
                excess[name] = max(excess[name], value)
    return {'chunks': len(chunks), 'frames': sum(len(chunk['records']) for chunk in chunks),
            'exogenous_mismatches': 0, 'physical_violations': 0, 'physical_max_raw_excess': dict(excess),
            'solver_rounding_corrections': dict(corrected),
            'frames_with_solver_rounding_corrections': affected_frames,
            'solver_rounding_max_raw_excess': dict(before_guard),
            'max_true_dpp_abs_error': max(chunk['max_true_dpp_abs_error'] for chunk in chunks),
            'chunk_receipts': receipts, 'artifacts': {name: file_receipt(output, output / name) for name in names},
            **extra}


def run_profile(output, manifest, workers, cores):
    before = verify_serial_gpu()
    reference = {}
    for method in PROFILE_METHODS:
        path = checkpoint_path(output / 'chunks', ('legacy', 42, method))
        chunk = read_json(path)
        if chunk.pop('checksum') != checksum(chunk):
            raise ValueError('archived evaluation chunk differs from its checksum')
        reference[method] = chunk['records'][:32]
    hashes = [row['exogenous_hash'] for row in reference[FROZEN_B16]]
    cfg = paper_legacy_config(32)
    from analysis.run_scale_3x10_true_dpp import legacy_workloads

    inputs = {('legacy', 42): (cfg, legacy_workloads(cfg, 32, 42), None,
                               build_exogenous_tape(cfg, 32, 42), hashes)}
    chunks, receipts = execute_chunks(output, manifest, inputs, workers, cores, profile=True)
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
    return stage_evidence(output, chunks, receipts, 'profile_summary.json', 'profile_frames.jsonl',
                          identical_evaluation_prefix_actions_and_states=True)


def make_report(output, manifest):
    offline = read_json(output / 'offline_summary.json')
    data = read_json(output / 'summary.json')
    profile = read_json(output / 'profile_summary.json')
    means = {(r['arm'], r['window'], r['method'], r['metric']): r['mean']
             for r in data['method_intervals']}
    pairs = {(r['arm'], r['window'], r['first'], r['second'], r['metric']): r
             for r in read_json(output / 'pair_differences.json')['rows']}
    model_labels = dict(zip(OFFLINE_MODELS, ('原版 MLP', '等变 α=0.50', '等变类别平衡'), strict=True))
    lines = [
        '# 3 BS × 10 UE 等变 DNN 与上星类别平衡实验', '',
        f'类别平衡选择 α={offline["selected_alpha"]}。逐站原版 MLP 共 3,458,910 个参数，'
        '共享等变模型共 36,353 个参数。离线超参只用老师各自的后 64 帧验证集选择。'
        '跨老师验证结果在选择完成后计算。冻结评估的输入来自外生哈希逐帧配对的归档轨迹。', '',
        '## Phase 0 · 监督学习', '',
        '上星为正类，分类指标只统计需要卸载的用户。跨老师一共六个有方向的训练与验证配对。'
        '训练标签来自原生宽搜索老师，保留该老师按 true_dpp 选中的兜底动作。', '',
    ]
    classification = ('bit_accuracy', 'leo_precision', 'leo_recall', 'leo_f1',
                      'b_base_mean_leo_users', 'teacher_mean_leo_users', 'action_exact_rate')

    def offline_metrics(row):
        return [(number if 'mean_leo' in metric else percent)(row[metric])
                for metric in classification]

    classification_titles = ('逐位准确率', 'Precision', 'Recall', 'F1',
                             '预测 LEO/帧', '老师 LEO/帧', '原始动作整帧命中')
    lines += table(('模型', '验证', *classification_titles), (
        [model_labels[row['model']], '同老师' if row['relation'] == 'same' else '跨老师',
         *offline_metrics(row)] for row in offline['validation_macro']))
    lines += table(('模型', '训练老师', '验证老师', *classification_titles), (
        [model_labels[row['model']], row['train_teacher_seed'], row['validation_teacher_seed'],
         *offline_metrics(row)] for row in offline['validation_matrix']))
    lines += ['各 α 和逐种子 checkpoint 选择记录见 `offline_summary.json`。', '']

    main = (
        ('delay_penalty_s', '时延 s'), ('mean_backlog_mbit', '平均积压 Mbit'),
        ('final_backlog_mbit', '末帧积压 Mbit'), ('mean_backlog_mbit_per_ue', '积压/UE Mbit'),
        ('final_backlog_mbit_per_ue', '末帧积压/UE Mbit'), ('backlog_positive_rate', '积压>0'),
        ('bs_energy_j_per_bs_frame', '能耗 J/BS/帧'), ('bs_over_180_j_rate', '单站>180 J'),
        ('bs_virtual_mean_j', '虚拟队列均值 J'), ('bs_virtual_final_j', '虚拟队列末值 J'),
        ('decision_mean_ms', '决策均值 ms'), ('decision_p95_ms', '决策 P95 ms'),
        ('decision_le_150_ms_rate', '≤150 ms'),
    )
    diagnostic = (
        ('mean_leo_users', '执行 LEO/帧'), ('mean_leo_bs0', 'BS0'), ('mean_leo_bs1', 'BS1'),
        ('mean_leo_bs2', 'BS2'), ('dnn_base_leo_users', 'DNN 原始 LEO/帧'),
        ('dnn_base_bit_agreement', '30 位重合'), ('dnn_base_action_selected_rate', '原始动作命中'),
        (PROJECTED_METRIC, '投影后动作命中'), ('fallback_rate', '兜底比例'),
        ('fallback_cob_rate', 'COB 兜底'), ('fallback_mtd_rate', 'MTD 兜底'),
        ('mean_candidate_count', '候选/帧'),
    )
    ratios = {'backlog_positive_rate', 'bs_over_180_j_rate', 'decision_le_150_ms_rate',
              'dnn_base_bit_agreement', 'dnn_base_action_selected_rate', PROJECTED_METRIC,
              'fallback_rate', 'fallback_cob_rate', 'fallback_mtd_rate'}
    pair_metrics = ('delay_penalty_s', 'mean_backlog_mbit', 'final_backlog_mbit',
                    'bs_energy_j_per_bs_frame')
    windows = {'legacy': ('full512', 'first_half', 'second_half'),
               'rf': ('pass_window', 'continuous_all', 'post_pass')}
    lines += [
        '## Phase 1 · 闭环对照', '',
        '每个值是三个环境种子的等权平均。区间使用种子间的描述性 t 区间。'
        '配对差为同种子处理减基线。原始动作以 0.5 量化，重合统计将无意义的本地位规范为 0。'
        'RF 的实际动作还要投影到可用链路，b=1 每帧只评估一次投影后的动作。', '',
    ]
    for arm, labels in windows.items():
        for window in labels:
            lines += [f'### {arm} · {window}', '']
            for columns in (main, diagnostic):
                lines += table(('方法', *(title for _, title in columns)), (
                    [method, *((percent if metric in ratios else number)(
                        means.get((arm, window, method, metric))) for metric, _ in columns)]
                    for method in (*METHODS, *BASELINES)))
            if window not in ('full512', 'pass_window'):
                continue

            def display_pair(method, baseline, metric):
                row = pairs[arm, window, method, baseline, metric]
                return f'{row["mean"]:+.3f} [{row["ci95_low"]:+.3f}, {row["ci95_high"]:+.3f}]'

            lines += table(('处理', '基线', 'Δ时延 s', 'Δ平均积压 Mbit', 'Δ末帧积压 Mbit',
                            'Δ能耗 J/BS/帧'), (
                [method, baseline, *(display_pair(method, baseline, metric) for metric in pair_metrics)]
                for method in METHODS for baseline in BASELINES[:4]))
    lines += ['逐种子记录和全部配对差见 `summary.json` 与 `pair_differences.json`。', '',
              '## Phase 2 · 单进程单核耗时', '',
              f'种子 42 的 legacy 前 32 帧，绑定逻辑 CPU {profile["logical_cpu"]}。'
              '与对应闭环前缀逐帧核对外生输入、动作和队列后状态。', '']
    lines += table(('方法', '均值 ms', 'P95 ms', '≤150 ms', 'DNN 含特征 ms',
                    'BS 求解 ms', 'LEO 求解 ms', '其他 ms'), (
        [row['method'], number(row['decision_mean_ms']), number(row['decision_p95_ms']),
         percent(row['decision_le_150_ms_rate']), *(number(row[name]) for name in COMPONENTS)]
        for row in profile['methods']))
    e, p = (manifest['stages'][phase] for phase in ('evaluate', 'profile'))
    lines += [
        '## 完整性', '',
        f'- {e["frames"]} 个闭环帧和 {p["frames"]} 个剖析帧的外生哈希均已校验。'
        '无错配，RF 掩码与归档一致，老师与评估的外生帧交集为空。',
        f'- 最大 true_dpp 解析与后验误差为 {manifest["max_true_dpp_abs_error"]:.3e}。'
        '物理限制沿用归档的 1e-12 相对容差，无越界。',
        '- 首次严格审计有超限帧，复现了原求解器容差内的资源边界余量。正式重跑统一在候选评分前'
        '将这类数值余量缩回标称上限，同时记录原值与调整次数。现有求解器源码未变。'
        '未调整的失败证据见 `provenance/strict-resource-witness.json`。',
        '- 模型 GPU 单测覆盖全部基站置换、独立的站内用户置换及 RF 零速率。'
        '门禁回执与源码、老师标签、权重哈希见 `manifest.json`。', '',
    ]
    atomic_bytes(output / 'report.md', '\n'.join(lines).encode())


def validate_stage(output, stage):
    for receipt in (*stage['artifacts'].values(), *stage['chunk_receipts']):
        validate_receipt(output, output / receipt['path'], receipt)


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
                    manifest.update(status='complete', true_dpp_atol=EXACT_DPP_ATOL,
                                    max_true_dpp_abs_error=max(
                                        stage['max_true_dpp_abs_error'] for stage in stages.values()),
                                    physical_violations=0, exogenous_mismatches=0)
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
