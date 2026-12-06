"""Path B physical-objective benchmark, fresh teacher fit, serial profile and V ablation."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass
import hashlib
from io import BytesIO
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import resource
from statistics import fmean
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

SOURCE = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(SOURCE))

from analysis import run_v2_physical_v_sweep as step1

OUTPUT_RELATIVE = step1.OUTPUT_RELATIVE.with_name('step2_unified_and_pareto_5seed')
STEP1_SHA = 'b02e83ce45b85377f8c79ab2cdb914e001c6482143f39ab022afe81cdfa4534a'
SCHEMA = 'v2-physical-step2-v1'
BASE_V = 0.3
HORIZONS = {'legacy': 512, 'rf': 128}
TEACHER_BASE_SEEDS = (42, 123, 456)
TEACHER_SEEDS = (7042, 7123, 7456)
TEACHER = 'LDA_trueDPP_teacher'
LINEAR, NATIVE, CLIMB = step1.LINEAR, step1.NATIVE, step1.CLIMB
B1, B8, B16 = tuple(f'A_equiv_pooled_topk_b{b}' for b in (1, 8, 16))
B16_LINEAR = B16 + '_G1'
HEURISTIC = 'Heuristic_satdelay_topk_b8'
METHODS = (LINEAR, 'COB', 'MTD', HEURISTIC, CLIMB, B1, B8, B16, NATIVE)
DPP_PAIRS = ((NATIVE, LINEAR), (B16, B16_LINEAR))
PARETO_METHODS = (*step1.METHODS, B16, B16_LINEAR)
TOPK = {B1: 1, B8: 8, B16: 16, B16_LINEAR: 16, HEURISTIC: 8}
ACTOR_METHODS = frozenset((B1, B8, B16, B16_LINEAR))
PROFILE_FRAMES = 32
PROFILE_QUIET_THRESHOLD = 0.05
PROFILE_POLL_SECONDS = 20
CPU_TICK_QUANTIZATION = 2
FIGURES = ('pareto_delay_vs_energy', 'pareto_backlog_vs_energy', 'v_ablation_curves')
TIMING_FIELDS = frozenset(('decision_ms', 'scoring_ms', 'training_ms', 'frame_elapsed_ms',
                           'dnn_forward_ms', 'bs_opt_ms', 'leo_opt_ms', 'other_ms',
                           'elapsed_seconds', 'elapsed_ms', 'timing_seconds'))
SHA_PATTERN = re.compile(r'[0-9a-f]{64}\Z')
ATTEMPT_PATTERN = re.compile(r'[0-9a-f]{32}\Z')
RECOVERY_SOURCE_FILES = frozenset(('analysis/run_v2_physical_step2_benchmark.py',
                                   'tests/test_v2_physical_step2.py'))
PHASE1_RECOVERY_PAIR = ('e9dd4948acf948798a16df7988e6743b', '721a0aa60afc4266a5fc3f525304fbc2')
PHASE1_ARCHIVE_SHA256 = {
    'identity.json': '19f196a6a526a732030397cc77659062d9c4d377e8fd8477fc86eeed5f062980',
    'status.json': '1ae0f06864f2a8545c3c8226aa81d192d14581b41b40c5b59725596a58b12428',
    'profile_core_before.json': 'ef111cb3a631ba8d578044fa9f1fd599a1082417dbabb761f6f3b9c4ed0a5255',
    'gate.response.json': '408fa23e16ff2ab513a26addf67759775e59ca32db2dba739e949c9ad1f69a8b',
    'phase1/V=0.3/legacy/seed42/LDA_trueDPP.audit.json':
        'f7ca5142d89943abd8612a68c18795c68ad343a1e99037bceaed86bb8878232b',
}


@dataclass(frozen=True)
class Plan:
    stage: str
    seeds: tuple
    values: tuple
    legacy_frames: int
    rf_frames: int
    teacher_frames: int
    teacher_split: int
    epochs: int
    batch: int
    workers: int

    @property
    def unified_jobs(self):
        return tuple((arm, seed, method) for arm in HORIZONS
                     for seed in self.seeds for method in METHODS)

    @property
    def ablation_jobs(self):
        return tuple((value, seed, method) for value in self.values
                     for seed in self.seeds for method in (B16, B16_LINEAR))


def plan_for(stage):
    if stage == 'run':
        return Plan(stage, step1.SEEDS, step1.VALUES, 512, 128, 512, 448, 50, 64, 12)
    if stage == 'smoke':
        return Plan(stage, (42,), (0.1, BASE_V), 32, 109, 16, 12, 1, 12, 3)
    raise ValueError(f'unknown stage: {stage}')


def json_bytes(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def checksum(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_sha(value):
    return isinstance(value, str) and SHA_PATTERN.fullmatch(value) is not None


def file_receipt(root, path):
    require(path != root and path.is_relative_to(root) and path.resolve() == path,
            f'noncanonical or uncontained receipt path: {path}')
    require(path.is_file(), f'missing regular receipt file: {path}')
    with path.open('rb') as stream:
        sha = hashlib.sha256()
        size = 0
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            size += len(block)
            sha.update(block)
    return {'path': str(path.relative_to(root)), 'bytes': size, 'sha256': sha.hexdigest()}


def check_receipt(root, receipt, expected=None):
    path = root / receipt['path']
    require(expected is None or path == expected, f'unexpected receipt path: {path}; expected {expected}')
    require(file_receipt(root, path) == receipt, f'file receipt changed: {path}')
    return path


def read_sealed(path):
    document = read_json(path)
    require(document.pop('checksum', None) == checksum(document), f'seal failed: {path}')
    return document


def stage_output(stage, project_root):
    plan_for(stage)
    project = Path(os.path.abspath(project_root))
    require(project.is_dir() and project.resolve() == project
            and not {'results', 'weights'} & set(project.parts),
            f'invalid canonical project root: {project}')
    root = project / OUTPUT_RELATIVE
    output = root / 'smoke' if stage == 'smoke' else root
    require(output.resolve() == output, f'symlink in output path: {output}')
    return project, root, output


def attempt_directory(root, identifier):
    require(isinstance(identifier, str) and ATTEMPT_PATTERN.fullmatch(identifier),
            'expected a canonical attempt UUID (32 lowercase hex digits)')
    attempt = root / 'attempts' / identifier
    require(attempt.resolve() == attempt and attempt.is_dir(),
            f'missing or noncanonical attempt directory: {attempt}')
    return attempt


def target(root, path):
    from analysis.run_exp4_kp_pareto_ablation import write_target

    path = write_target(root, path)
    require(not path.exists() or path.stat().st_nlink == 1, f'hard-linked output: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_sealed(root, path, value):
    from analysis.run_formal_3x10_unified_5seed import write_sealed as write

    write(target(root, path), value)
    return file_receipt(root, path)


def require_product(actual, expected, label):
    keys = list(actual)
    actual_set, expected_set = set(keys), set(expected)
    require(len(keys) == len(actual_set) and actual_set == expected_set,
            f'{label} product mismatch: missing={expected_set - actual_set}, '
            f'extra={actual_set - expected_set}, duplicate_count={len(keys) - len(actual_set)}')


def scientific_projection(value, path=()):
    """Remove known clock measurements recursively; keep physical seconds and all other evidence."""
    if isinstance(value, dict):
        return {key: scientific_projection(item, (*path, key))
                for key, item in value.items()
                if key not in TIMING_FIELDS
                and not (key == 'seconds' and path[-2:-1] == ('events',))}
    if isinstance(value, list):
        return [scientific_projection(item, (*path, i)) for i, item in enumerate(value)]
    return value


def first_difference(observed, expected, field=''):
    if type(observed) is not type(expected):
        return field, observed, expected
    if isinstance(observed, dict):
        for name in sorted(observed.keys() | expected.keys()):
            child = f'{field}.{name}' if field else name
            if name not in observed or name not in expected:
                return child, observed.get(name, '<missing>'), expected.get(name, '<missing>')
            difference = first_difference(observed[name], expected[name], child)
            if difference is not None:
                return difference
    elif isinstance(observed, list):
        if len(observed) != len(expected):
            return f'{field}.length', len(observed), len(expected)
        for index, (left, right) in enumerate(zip(observed, expected, strict=True)):
            difference = first_difference(left, right, f'{field}[{index}]')
            if difference is not None:
                return difference
    elif isinstance(observed, float):
        if observed.hex() != expected.hex() or not math.isfinite(observed):
            return field, observed, expected
    elif observed != expected:
        return field, observed, expected
    return None


class ParityError(ValueError):
    def __init__(self, job, frame, difference):
        field, observed, expected = difference
        self.evidence = dict(job=list(job), seed=job[1], frame=frame,
                             field=field, observed=observed, expected=expected)
        super().__init__(f'exact scientific mismatch: {self.evidence}')


def compare_frames(job, observed, expected, *, frames, profile_prefix=False):
    if len(observed) != frames:
        raise ParityError(job, min(len(observed), frames), ('frame_count', len(observed), frames))
    if len(expected) < frames or (not profile_prefix and len(expected) != frames):
        raise ParityError(job, min(len(expected), frames), ('reference.frame_count', len(expected), frames))
    for frame, (left, right) in enumerate(zip(observed, expected[:frames], strict=True)):
        left, right = scientific_projection(left), scientific_projection(right)
        if profile_prefix and frame == frames - 1 and len(expected) > frames:
            # These fields attest trajectory endpoints. Both full and prefix endpoints
            # independently passed the same bound checkpoint check.
            left.pop('final_parameter_sha256', None)
        difference = first_difference(left, right)
        if difference is not None:
            raise ParityError(job, frame, difference)
    return frames


def protected_sources(sources):
    return {key: value for key, value in sources.items()
            if key in ('config.py', 'main.py', 'run_sweeps.py') or key.startswith(('core/', 'utils/'))}


def archive_index(manifest):
    identity = manifest['identity']
    jobs = step1.jobs('run')
    cases = {step1.case_id(*job[:2]) for job in jobs}
    require(manifest['status'] == 'complete' and identity['schema'] == step1.SCHEMA
            and identity['stage'] == 'run' and identity['frames_per_chunk'] == 512
            and manifest['identity_sha256'] == checksum(identity)
            and identity['jobs'] == [list(job) for job in jobs]
            and manifest['teacher_baseline_V_selection']['selected']['V'] == BASE_V,
            'Step1 manifest is not the accepted completed physical sweep')
    require(manifest['gates']['sealed_chunks'] == 175
            and manifest['gates']['canonical_v_invariance_cases_checked'] == 35
            and manifest['gates']['validated_frames'] == 175 * 512,
            'Step1 manifest has incomplete acceptance counts')
    require_product((tuple(item['job']) for item in manifest['chunks']), jobs, 'Step1 chunks')
    require_product(manifest['references'], cases, 'Step1 references')
    return {tuple(item['job']): item for item in manifest['chunks']}


def verify_reference(binding, actual, case):
    require(is_sha(actual) and actual == binding['canonical_list_sha256']
            and actual == binding['used_list_sha256'],
            f'canonical reference mismatch for {case}: observed={actual}, archive={binding}')


def archive_chunk(root, attempt, identity, job, item, reference):
    path = attempt / 'chunks' / step1.case_id(*job[:2]) / f'{job[2]}.json'
    chunk = read_sealed(check_receipt(root, item['receipt'], path))
    require((chunk['schema'], chunk['identity_sha256'], chunk['job'], chunk['reference_sha256'])
            == (step1.SCHEMA, identity, list(job), reference)
            and item['verified_input_list_sha256'] == reference and item['frames'] == 512
            and len(chunk['records']) == 512 and math.isfinite(chunk['elapsed_seconds'])
            and chunk['elapsed_seconds'] == item['elapsed_seconds'] >= 0,
            f'Step1 chunk, identity or input seal mismatch: {job}')
    return chunk['records']


def audit_step1(project, plan, sources):
    root = project / step1.OUTPUT_RELATIVE
    require(root.resolve() == root, f'symlink in Step1 archive: {root}')
    manifest_path = root / 'manifest.json'
    manifest_receipt = file_receipt(root, manifest_path)
    require(manifest_receipt['sha256'] == STEP1_SHA, 'Step1 manifest SHA-256 differs from acceptance')
    manifest = read_json(manifest_path)
    index = archive_index(manifest)
    attempt = root / manifest['attempt']
    require(attempt.parent == root / 'attempts' and re.fullmatch(r'[a-f0-9]{32}', attempt.name),
            'invalid Step1 attempt path')
    identity = manifest['identity']
    identity_receipt = manifest['identity_receipt']
    require(read_sealed(check_receipt(root, identity_receipt, attempt / 'identity.json')) == identity,
            'Step1 sealed identity differs from manifest')
    require(protected_sources(sources) == protected_sources(identity['source_sha256']),
            'protected core, KKT, utility or configuration sources differ from Step1')
    archive_refs, observations, replay = {}, {}, {}
    for value, seed in dict.fromkeys(job[:2] for job in step1.jobs('run')):
        case = step1.case_id(value, seed)
        ref = manifest['references'][case]
        relative = attempt / 'references' / case / 'inputs.json'
        payload = read_sealed(check_receipt(root, ref['receipt'], relative))
        hashes = payload.pop('canonical_frame_hashes')
        require(payload == {k: v for k, v in ref.items() if k != 'receipt'}
                and (ref['V'], ref['seed']) == (value, seed)
                and len(hashes) == 512 and all(map(is_sha, hashes)),
                f'Step1 reference metadata mismatch: {case}')
        canonical = checksum(hashes)
        verify_reference(ref, canonical, case)
        archive_refs[case] = ref
        for method in step1.METHODS:
            job = value, seed, method
            rows = archive_chunk(root, attempt, manifest['identity_sha256'], job, index[job], canonical)
            require([row['exogenous_hash'] for row in rows] == hashes
                    and all((row['arm'], row['seed'], row['method'], row['frame'])
                            == ('legacy', seed, method, i) for i, row in enumerate(rows)),
                    f'Step1 committed records differ from sealed metadata: {job}')
            if value == BASE_V and seed in plan.seeds:
                # Keep receipt and load only the one chunk being compared.
                replay[seed, method] = index[job]
            if value in plan.values and seed in plan.seeds:
                observations[job] = pareto_measure(
                    rows[:plan.legacy_frames], identity['workers'])
    bindings = {'manifest': manifest_receipt, 'identity': identity_receipt,
                'identity_sha256': manifest['identity_sha256'], 'attempt': manifest['attempt'],
                'references': archive_refs, 'chunks': [dict(job=list(job), **index[job]['receipt'])
                                                       for job in index],
                'protected_sources_sha256': protected_sources(sources)}
    recheck_archive(root, bindings)
    return root, bindings, observations, replay


def recheck_archive(root, bindings):
    for receipt in (bindings['manifest'], bindings['identity'],
                    *(entry['receipt'] for entry in bindings['references'].values()),
                    *({k: v for k, v in entry.items() if k != 'job'} for entry in bindings['chunks'])):
        check_receipt(root, receipt)


def apply_physical(cfg, value):
    from analysis import scale_3x10_trajectory as base

    cfg = copy(cfg)
    cfg.K_p, cfg.objective_scaling_mode = value, 'physical'
    cfg.Q_ref_phys, cfg.energy_weight_beta = 12e6, 1.0
    setattr(cfg, base.TRAJECTORY_AUDIT_FIELD, base.TRAJECTORY_AUDIT_MIXED)
    return cfg


def native_policy(cfg, method, arm):
    policy = step1.policy_config(cfg, method)
    policy.search_pretrain_path = None
    order = 'sequential'
    if arm == 'rf':
        policy.online_training_enabled = False
        if method == NATIVE:
            order = 'interleaved'
    return policy, order


def prepare_specs(project, sources, plan):
    from analysis.formal_3x10_unified_inputs import expected_hashes, prepare_inputs
    from analysis import run_formal_3x10_unified_5seed as unified
    import run_sweeps

    require(unified.METHODS == METHODS and tuple(unified.jobs())
            == plan_for('run').unified_jobs and unified.PROFILE_FRAMES == PROFILE_FRAMES,
            'unified method, profile or official seed product drifted')
    # platform_config resolves its frozen snapshot relative to run_sweeps.__file__.
    # Preserve the checked candidate implementation while binding that lookup to the live project.
    live = project / 'run_sweeps.py'
    require(file_receipt(project, live)['sha256'] == sources['run_sweeps.py'],
            'live RF protocol loader differs from the checked candidate')
    with patch.object(run_sweeps, '__file__', str(live)):
        original, rf_receipt = prepare_inputs()
    specs = {}
    for seed in plan.seeds:
        legacy = original['legacy', seed]
        rf = original['rf', seed]
        specs['legacy', seed] = {**legacy, 'cfg': step1.case_config(BASE_V, HORIZONS['legacy'])}
        rf_cfg = apply_physical(rf['cfg'], BASE_V)
        rf_cfg.online_training_enabled = False
        specs['rf', seed] = {**rf, 'cfg': rf_cfg}
    fingerprints = expected_hashes(specs)
    return specs, fingerprints, rf_receipt


def recheck_rf(binding):
    for path, expected in (
            (Path(binding['protocol_path']), binding['protocol_sha256']),
            (Path(binding['scene_path']), binding['scene_sha256']),
            (Path(binding['calibration_archive_path']), binding['calibration_archive_sha256']),
            (Path(binding['snapshot_root']) / 'SHA256SUMS', binding['snapshot_manifest_sha256'])):
        require(file_receipt(path.parent, path)['sha256'] == expected, f'frozen RF receipt changed: {path}')
    subprocess.run(['sha256sum', '--check', '--quiet', 'SHA256SUMS'],
                   cwd=binding['snapshot_root'], check=True)


def prefix_spec(spec, frames):
    return {key: value if value is None or key == 'cfg' else value[:frames]
            for key, value in spec.items()}


def teacher_isolation(teacher, evaluation, teacher_frames, evaluation_frames):
    expected_teachers = set(TEACHER_SEEDS)
    require_product(teacher, expected_teachers, 'teacher seed')
    require(not expected_teachers.intersection(seed for _, seed in evaluation),
            'teacher and evaluation seeds overlap')
    labels = [value for episode in teacher.values() for value in episode]
    exogenous = [value for episode in evaluation.values() for value in episode]
    require(all(len(hashes) == teacher_frames for hashes in teacher.values())
            and len(labels) == len(set(labels)) == teacher_frames * len(TEACHER_SEEDS)
            and len(exogenous) == len(set(exogenous)) == evaluation_frames
            and all(map(is_sha, (*labels, *exogenous))),
            'duplicate, missing or malformed teacher/evaluation frame hashes')
    overlap = set(labels) & set(exogenous)
    require(not overlap, f'teacher/evaluation frame hash overlap: {sorted(overlap)[:5]}')
    return dict(teacher_unique_frames=len(labels), evaluation_unique_frames=len(exogenous),
                shared_frames=0, shared_seeds=0)


def configure_threads():
    import torch
    from analysis.run_scale_3x10_true_dpp import configure_torch

    configure_torch()
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1,
            'PyTorch did not select one intra-op and inter-op thread')


def tensor_summary(state):
    from analysis.search_ablation import parameter_summary
    from core.models.equivariant_actor import EquivariantOffloadingActor
    import torch

    require(all(torch.isfinite(tensor).all().item() for tensor in state.values()),
            'checkpoint contains nonfinite tensors')
    model = EquivariantOffloadingActor(num_bs=3, num_users=10, hidden_dim=64)
    model.load_state_dict(state, strict=True)
    summary = parameter_summary(SimpleNamespace(actors=model))
    require(summary['parameter_count'] == 36353 and is_sha(summary['hash']),
            'checkpoint architecture or tensor SHA-256 invalid')
    return summary['hash']


def checkpoint_name(stage, seed):
    tag = 'v2_physical_v03' if stage == 'run' else 'v2_physical_smoke_v03'
    return f'{tag}_pooled_equivariant_seed{seed}.pt'


def bound_weight(root, attempt, stage, seed, binding):
    import torch

    require(attempt == attempt_directory(root, attempt.name),
            f'checkpoint attempt is outside the stage attempts directory: {attempt}')
    require(seed in plan_for(stage).seeds and binding['seed'] == seed and is_sha(binding['tensor_sha256']),
            f'checkpoint seed or tensor binding invalid for {seed}')
    path = attempt / 'checkpoints' / checkpoint_name(stage, seed)
    check_receipt(root, binding['file'], path)
    require(tensor_summary(torch.load(path, map_location='cpu', weights_only=True))
            == binding['tensor_sha256'], f'checkpoint tensor SHA-256 differs for seed {seed}')
    return path


def verify_weight_use(rows, binding, job):
    expected = binding['tensor_sha256']
    require(is_sha(expected) and job[1] == binding['seed']
            and rows[0].get('initial_parameter_sha256') == expected
            and rows[-1].get('final_parameter_sha256') == expected,
            f'initial/final actor tensors differ from the bound seed checkpoint: {job}')


@contextmanager
def training_dimensions(plan, trainer):
    if plan.stage == 'run':
        require((trainer.FRAMES, trainer.TRAIN_FRAMES, trainer.EPOCHS, trainer.BATCH_SIZE)
                == (plan.teacher_frames, plan.teacher_split, plan.epochs, plan.batch),
                'formal training dimensions differ from accepted helpers')
        yield
    else:
        # The existing split and optimizer are used unchanged on a smaller smoke sample.
        with patch.multiple(trainer, FRAMES=plan.teacher_frames, TRAIN_FRAMES=plan.teacher_split,
                            EPOCHS=plan.epochs, BATCH_SIZE=plan.batch):
            yield


def validate_ranking(seed, matrix, details, plan):
    from analysis.scale_3x10_topk_offline import METRICS
    from analysis.scale_3x10_pooled_topk_training import selection_key

    require_product((row['validation_teacher_seed'] for row in matrix), (None, *TEACHER_SEEDS),
                    f'validation matrix for {seed}')
    holdout = plan.teacher_frames - plan.teacher_split
    def metrics_valid(row, pooled):
        for key in METRICS:
            score = row[key]
            if score is None:
                if plan.stage != 'smoke' or (key != 'roc_auc' and (key != 'average_precision' or pooled)):
                    return False
            elif not math.isfinite(score) or not 0 <= score <= 1:
                return False
        return True

    for row in matrix:
        pooled = row['validation_teacher_seed'] is None
        require(row['init_seed'] == seed and row['frames']
                == holdout * (3 if pooled else 1) and metrics_valid(row, pooled),
                f'invalid validation subset for seed {seed}: {row}')
    history = details['history']
    require([row['epoch'] for row in history] == list(range(plan.epochs + 1))
            and all(row['frames'] == 3 * holdout and metrics_valid(row, True) for row in history),
            f'invalid epoch history for seed {seed}')
    best = max(history[1:], key=lambda row: selection_key(row, row['epoch']))
    pooled = next(row for row in matrix if row['validation_teacher_seed'] is None)
    require(details['init_seed'] == details['shuffle_seed'] == seed
            and details['optimizer_steps'] == plan.epochs * (3 * plan.teacher_split // plan.batch)
            and best['epoch'] == details['best_epoch']
            and all(best[key] == pooled[key] for key in METRICS),
            f'epoch selection or optimizer provenance mismatch for seed {seed}')


def validate_score(cfg, row, before, after, mode, where):
    from analysis.run_formal_parametric_sweeps import validate_true_dpp_witness
    from utils.lyapunov import lyapunov_drift_from_states
    from utils.objective import objective_coefficients

    require(row['upper_objective_mode'] == mode and math.isfinite(row['G1']),
            f'wrong upper objective or linear score: {where}')
    if mode == 'linear':
        require(row['active_score'] == row['G1'] and row['true_dpp_abs_error'] is None,
                f'active linear score differs from G1: {where}')
        return None
    weights = objective_coefficients(cfg)
    drift = lyapunov_drift_from_states(*before, *after, queue_weight=weights['queue'],
                                      energy_weight=weights['energy'])
    penalty = weights['paoi'] * (row['cost_mean_seconds'] * (cfg.I * cfg.J))
    posterior = drift + penalty
    analytic = row['true_dpp_analytic']
    require(math.isfinite(analytic) and row['active_score'] == analytic
            and row['true_dpp_posterior'] == posterior
            and row['true_dpp_abs_error'] == abs(analytic - posterior)
            and row['true_dpp_signed_error'] == analytic - posterior,
            f'true DPP score differs from committed posterior: {where}')
    error = validate_true_dpp_witness(row, analytic, posterior, where,
                                      expected_replayed_drift=drift,
                                      expected_replayed_penalty=penalty)
    witness = row['true_dpp_operation_roundoff']
    require(witness['analytic_drift'] + witness['analytic_penalty'] == analytic,
            f'true DPP analytic operands differ from active score: {where}')
    return error


def validate_topk(row, method, workload, local, b, sat_ok, bs_ok, where):
    import numpy as np
    from analysis.scale_3x10_topk_decoder import TopKDecoder
    from analysis.run_formal_3x10_unified_5seed import LIMITS

    budget = TOPK[method]
    ledger = row['search_record']
    ranking = ledger['ranked_optional_flat_indices']
    require(all(type(i) is int for i in ranking)
            and sorted(ranking) == np.flatnonzero((local == 0) & (workload > 0)
                                                  & sat_ok & bs_ok).tolist(),
            f'Top-k ranking does not contain exactly the optional users: {where}')
    scores = np.zeros_like(workload)
    if method == HEURISTIC:
        scores = -workload / (np.asarray(row['channels']['R_sat_bps']) + 1e-9)
    else:
        scores.ravel()[ranking] = -np.arange(len(ranking))
    decoder = TopKDecoder(scores, local, workload, sat_ok=sat_ok, bs_ok=bs_ok)
    mandatory = int(decoder.forced_leo.sum())
    first = decoder.first_batch(budget, k_fixed=max(0, 5 - mandatory))
    first_k = row['first_batch_optional_k']
    if budget == 1:
        require(first_k == decoder.optional_count(first[0]), f'incorrect b1 cardinality: {where}')
        first_winner = first[0]
    else:
        require(type(first_k) is int and 0 <= first_k < len(first),
                f'incorrect Top-k first winner: {where}')
        first_winner = first[first_k]
    second = decoder.second_batch(first, first_winner) if budget == 16 else []
    proposed = first + second
    batches = [len(first)] + ([len(second)] if second else [])
    counts = [decoder.optional_count(mask) for mask in proposed]
    count = row['candidate_count']
    require(decoder.ranking == tuple(ranking)
            and row['eligible_sat_mask'] == decoder.eligible.tolist()
            and row['forced_sat_mask'] == decoder.forced_leo.tolist()
            and row['eligible_sat_users'] == int(decoder.eligible.sum())
            and row['eligible_optional_users'] == len(ranking)
            and row['forced_sat_users_count'] == mandatory
            and row['first_batch_k'] == first_k + mandatory
            and not row['fallback_selected'] and row['fallback_winner'] is None
            and not row['fallback_score_tie']
            and not row['candidate_audit']['evaluated'] and not row['candidate_audit']['baseline_selected']
            and ledger['fallback'] == row['candidate_audit']
            and ledger['budget'] == ledger['search_limit'] == budget
            and ledger['used'] == count == len(proposed) <= budget
            and ledger['search_used'] == (count if budget > 1 else 0)
            and ledger['direct_used'] == (1 if budget == 1 else 0)
            and ledger['rounds'] == (len(batches) if budget > 1 else 0)
            and not any(ledger[key] for key in ('reserved_fallback', 'fallback_used', 'climb_used',
                                                'truncated', 'duplicate_inputs', 'cache_hits'))
            and ledger['evaluated_batches'] == batches
            and ledger['candidate_optional_cardinalities'] == counts
            and ledger['candidate_cardinalities'] == [k + mandatory for k in counts]
            and any(np.array_equal(b, mask) for mask in proposed),
            f'Top-k route masks, budget, fallback or scored candidates differ: {where}')
    chosen = decoder.optional_count(b)
    require(row['selected_optional_k'] == chosen and row['selected_k'] == chosen + mandatory
            and ledger['selected_kind'] == ('fixed_prefix' if budget == 1 else
                                            'scored_prefix' if np.array_equal(b, first_winner) else
                                            'boundary_neighbor'),
            f'Top-k selected cardinality or candidate classification differs: {where}')
    for field in ('solver_rounding_corrections', 'solver_rounding_max_raw_excess'):
        require(set(row[field]) == set(LIMITS) and not any(row[field].values()),
                f'Top-k required zero raw excess/corrections: {where} {field}')


def validate_trajectory(job, value, spec, rows, hashes, weight=None):
    import numpy as np
    from analysis import run_formal_parametric_sweeps as sweep
    from analysis.run_exp4_kp_pareto_ablation import nonnegative
    from analysis.run_formal_3x10_unified_5seed import LIMITS
    from analysis.search_ablation import local_decisions
    from core.agents.heuristic_actions import baseline_actions
    from core.env import SAGINEnvironment

    arm, seed, method = job
    cfg, mask = spec['cfg'], spec['pass_mask']
    require((cfg.K_p, cfg.objective_scaling_mode, cfg.Q_ref_phys, cfg.energy_weight_beta)
            == (value, 'physical', 12e6, 1.0) and cfg.paoi_ablation == 'none',
            f'wrong physical config: {job}')
    require((weight is not None) == (method in ACTOR_METHODS)
            and (arm == 'rf') == (mask is not None), f'wrong weight or pass binding: {job}')
    if arm == 'legacy' and method in step1.METHODS:
        return step1.validate_job((value, seed, method), cfg, rows, hashes)
    # Match the accepted common row audit's method-specific device and score checks.
    # The G1 b16 alias uses linear common checks and the real b16 ledger below.
    alias = {TEACHER: NATIVE, B16_LINEAR: LINEAR}.get(method, method)
    require(all(row['method'] == method for row in rows), f'record method mismatch: {job}')
    common_rows = rows if method == alias else [dict(row, method=alias) for row in rows]
    sweep._validate_rows((arm, seed, alias), common_rows, hashes, mask, 'mixed')
    if weight is not None:
        verify_weight_use(rows, weight, job)
    if arm == 'rf' and method in (LINEAR, NATIVE):
        initial = rows[0].get('initial_parameter_sha256')
        require(is_sha(initial) and initial == rows[-1].get('final_parameter_sha256'),
                f'frozen RF native weights changed: {job}')
    shape = (cfg.I, cfg.J)
    before = np.zeros(shape), np.zeros(shape), np.zeros(cfg.I)
    mode = 'linear' if method in (LINEAR, B16_LINEAR, 'MTD', 'COB') else 'true_dpp'
    errors, state_fractions, operation_fractions, mixed_fractions = [], [], [], []
    fit = SAGINEnvironment._platform_task_fits
    for frame, row in enumerate(rows):
        where = (*job, frame)
        workload = nonnegative(row['workload_bits'], shape, where, 'workload')
        channels = row['channels']
        bs, sat, prop = (nonnegative(channels[key], shape, where, key)
                         for key in ('R_bs_bps', 'R_sat_bps', 'T_prop_s'))
        action = row['action']
        b, local, f_bs, f_sat = (nonnegative(action[key], shape, where, key)
                                 for key in ('b', 'l', 'f_bs', 'f_sat'))
        leo = (local == 0) & (b == 0)
        sat_ok = bs_ok = np.ones(shape, dtype=bool)
        if arm == 'rf':
            bs_delay = nonnegative(channels['T_bs_prop_s'], shape, where, 'T_bs_prop_s')
            bs_ok = fit(SimpleNamespace(cfg=cfg), workload, bs, bs_delay)
            sat_ok = fit(SimpleNamespace(cfg=cfg), workload, sat, prop)
            require(not np.any((local == 0) & (workload > 0)
                               & np.where(b == 0, ~sat_ok, ~bs_ok)),
                    f'RF committed route violates a forced or unavailable bit: {where}')
        require(np.isin(b, (0, 1)).all()
                and np.array_equal(local, local_decisions(cfg, workload))
                and row['local_users'] == int(local.sum())
                and row['leo_users'] == int(leo.sum())
                and row['leo_users_by_bs'] == leo.sum(axis=1).tolist(),
                f'route or counts invalid: {where}')
        sat_frequency = row['sat_node_frequency_hz']
        energy = nonnegative(row['bs_node_energy_j'], (cfg.I,), where, 'BS energy')
        require(bool(sat_frequency) and f_sat.sum() == sat_frequency[-1]
                and np.array_equal(f_bs.sum(axis=1), row['bs_node_frequency_hz'])
                and not np.any(f_bs[leo | (local == 1)]) and not np.any(f_sat[~leo]),
                f'action and physical ledger disagree: {where}')
        for field in ('physical_violations', 'physical_raw_excess'):
            require(set(row[field]) == set(LIMITS) and not any(row[field].values()),
                    f'missing or nonzero physical ledger {field}: {where}')
        require(not any(row.get('solver_rounding_corrections', {}).values()),
                f'rounding correction: {where}')

        after = tuple(nonnegative(row['after'][name], dims, where, name) for name, dims in
                      (('Q_bs_bits', shape), ('Q_sat_bits', shape), ('E_BS_j', (cfg.I,))))
        require(row['backlog_total_mbit'] == float(np.sum(after[0] + after[1]) / 1e6)
                and row['bs_virtual_queue_j'] == row['after']['E_BS_j']
                and np.array_equal(after[2], np.maximum(0., before[2] + energy - cfg.E_max_BS)),
                f'committed state and backlog/energy ledger disagree: {where}')
        require(row['policy_seed'] == seed and type(row['candidate_count']) is int
                and row['online_updates'] == 0 and row['online_updates_by_bs'] == [0] * cfg.I
                and not row['online_update_frame'] and is_sha(row['state_hash'])
                and is_sha(row['after_state_hash']), f'invalid training or state evidence: {where}')
        if method in (LINEAR, NATIVE, TEACHER):
            expected_delta = 0.5 if method == TEACHER else cfg.delta_init
            require(row['candidate_count'] <= cfg.coordinate_search_rounds *
                    (1 + 2 * int((local == 0).sum())) + 2
                    and (row['delta_t_before'], row['delta_t_after']) == (expected_delta, expected_delta),
                    f'native coordinate budget or frozen exploration changed: {where}')
        elif method in TOPK:
            validate_topk(row, method, workload, local, b, sat_ok, bs_ok, where)
        elif method == CLIMB:
            ledger = row['search_record']
            require(ledger['used'] == row['candidate_count'] <= ledger['budget'] == 16,
                    f'C climb budget ledger mismatch: {where}')
        else:
            require(row['candidate_count'] == 1, f'fixed baseline scored more than once: {where}')
            ranking_local = np.where(sat_ok, local, 1)
            _, requested = baseline_actions(ranking_local, workload, sat, 2 if method == 'MTD' else 0)
            if arm == 'rf':
                requested = np.where(~sat_ok, 1, np.where(~bs_ok, 0, requested))
            require(np.array_equal(b[local == 0], requested[local == 0]),
                    f'fixed baseline departed from its accepted projected routes: {where}')
        error = validate_score(cfg, row, before, after, mode, where)
        if error is not None:
            errors.append(error)
            witness = row['true_dpp_operation_roundoff']
            state_fractions.append(max(d / limit for d, limit in
                                       zip(witness['state_drift'], witness['state_limits'], strict=True)))
            operation_fractions.append(error / witness['bound'] if witness['bound'] else 0.)
            mixed_fractions.append(error / witness['mixed_tolerance'])
        before = after
    return {'frames': len(rows), 'verified_input_list_sha256': checksum(list(hashes)),
            'compute_device': rows[0]['compute_device'],
            'online_updates': 0, 'max_raw_excess': dict.fromkeys(LIMITS, 0.0),
            'min_candidate_count': min(row['candidate_count'] for row in rows),
            'max_candidate_count': max(row['candidate_count'] for row in rows),
            'true_dpp_frames': len(errors), 'max_true_dpp_abs_error': max(errors, default=None),
            'max_state_fraction_of_ulp_limit': max(state_fractions, default=None),
            'max_error_fraction_of_roundoff_bound': max(operation_fractions, default=None),
            'max_error_fraction_of_mixed_limit': max(mixed_fractions, default=None),
            'initial_parameter_sha256': rows[0].get('initial_parameter_sha256'),
            'final_parameter_sha256': rows[-1].get('final_parameter_sha256')}


def teacher_recipe(plan, seed):
    from analysis import scale_3x10_pretrain_teacher as teacher
    from analysis.run_scale_3x10_pretrained_dnn import paper_legacy_config
    from analysis.scale_3x10_pretrained_trajectory import _make_policy_config

    cfg = apply_physical(paper_legacy_config(plan.teacher_frames), BASE_V)
    cfg.search_pretrain_path = None
    effective = _make_policy_config(cfg, TEACHER, plan.teacher_frames, None, False, teacher.TeacherCapture)
    require((effective.coordinate_proposal_order, effective.delta_init, effective.upper_objective_mode,
             effective.search_pretrain_path, effective.online_training_enabled)
            == ('interleaved', 0.5, 'true_dpp', None, True),
            'accepted teacher capture configuration drifted')
    return cfg, {
        'config_before_collection': vars(cfg), 'effective_capture_config': vars(effective),
        'proposal_order': 'interleaved', 'delta': 0.5, 'optimizer_updates': 0, 'checkpoint': None,
        'train_range': [0, plan.teacher_split], 'validation_range': [plan.teacher_split, plan.teacher_frames],
        'policy_seed': seed, 'legacy_cold_tape': True,
    }


def capture_teacher(root, attempt, plan, base_seed):
    import numpy as np
    from analysis import scale_3x10_pretrain_teacher as teacher
    from analysis.run_scale_3x10_true_dpp import legacy_workloads
    from analysis.run_search_ablation import build_exogenous_tape
    from analysis.run_solver_objective_audit import atomic_bytes
    from analysis.scale_3x10_trajectory import exogenous_reference

    seed = 7000 + base_seed
    cfg, recipe = teacher_recipe(plan, seed)
    workload = legacy_workloads(cfg, plan.teacher_frames, seed)
    tape = build_exogenous_tape(cfg, plan.teacher_frames, seed)
    hashes = [row['exogenous_hash'] for row in exogenous_reference(cfg, workload, seed, legacy_tape=tape)]
    begun = time.perf_counter()
    rows, labels = teacher.collect_teacher(
        base_seed, cfg, workload, legacy_tape=tape,
        progress=lambda n: print(f'teacher {seed}: {n}/{plan.teacher_frames} labels', flush=True))
    seal = write_sealed(root, attempt / 'teachers' / f'seed{seed}' / 'trajectory.json',
                        {'schema': SCHEMA, 'job': ['legacy', seed, TEACHER], 'records': rows,
                         'reference_sha256': checksum(hashes), 'elapsed_seconds': time.perf_counter() - begun})
    path = target(root, attempt / 'teachers' / f'seed{seed}' / 'labels.npz')
    with BytesIO() as buffer:
        np.savez_compressed(buffer, **labels)
        atomic_bytes(path, buffer.getvalue())
    with np.load(check_receipt(root, file_receipt(root, path)), allow_pickle=False) as persisted:
        arrays = teacher.validate_labels(base_seed, cfg, persisted, plan.teacher_split)
        require(persisted['exogenous_hashes'].tolist() == hashes
                and np.array_equal(arrays[1], [row['action']['b'] for row in rows])
                and np.array_equal(arrays[2], np.asarray([row['action']['l'] for row in rows]) == 0),
                f'teacher labels or exogenous evidence differ from executed frames: {seed}')
    spec = {'cfg': cfg, 'pass_mask': None}
    audit = validate_trajectory(('legacy', seed, TEACHER), BASE_V, spec, rows, hashes)
    require(is_sha(audit['initial_parameter_sha256']), f'teacher missing cold initialization: {seed}')
    return arrays, hashes, {
        'teacher_seed': seed, 'base_eval_seed': base_seed, 'trajectory': seal,
        'labels': file_receipt(root, path), 'audit': audit, 'reference_sha256': checksum(hashes),
        'recipe': recipe,
    }


def split_counts(dataset):
    states, targets, mask = dataset
    return {'frames': len(states), 'user_rows': int(targets.size), 'eligible_bits': int(mask.sum()),
            'leo_positive_bits': int(((targets == 0) & mask).sum())}


def training_recipe(plan):
    from analysis import scale_3x10_pooled_topk_training as training

    require((training.ALPHA, training.K_FIXED, training.PARAMETERS, training.LEARNING_RATE)
            == (0.25, 5, 36353, 0.001), 'training architecture/optimizer protocol drift')
    selection = ['pooled eligible-bit PR-AUC (average precision)', 'pooled Top-5 precision',
                 'earliest epoch within epochs 1 through the configured final epoch']
    spec = {'architecture': [3, 10, 64], 'parameters': 36353, 'alpha': .25,
            'gamma': 0.0, 'optimizer': 'Adam', 'learning_rate': .001,
            'epochs': plan.epochs, 'batch_size': plan.batch,
            'init_and_shuffle_seeds': list(plan.seeds), 'k_fixed': 5,
            'evaluation_and_rf_training_frames': 0}
    return selection, spec


def offline_child(root, attempt, plan, evaluation):
    import torch
    from analysis import scale_3x10_pooled_topk_training as training
    from analysis.scale_3x10_equivariant_offline import _gpu_dataset, _save_weights

    datasets, teachers, hashes = {}, {}, {}
    for base, seed in zip(TEACHER_BASE_SEEDS, TEACHER_SEEDS, strict=True):
        datasets[base], hashes[seed], teachers[str(seed)] = capture_teacher(root, attempt, plan, base)
    fingerprints = {(row['arm'], row['seed']): row['frame_hashes'] for row in evaluation}
    isolation = teacher_isolation(hashes, fingerprints, plan.teacher_frames,
                                  len(plan.seeds) * sum(HORIZONS.values()))
    selection, training_spec = training_recipe(plan)
    models, rankings = {}, []
    snapshots = {str(seed): {part: split_counts(tuple(array[sl] for array in dataset))
                            for part, sl in (('train', slice(None, plan.teacher_split)),
                                             ('validation', slice(plan.teacher_split, None)))}
                 for seed, dataset in datasets.items()}
    with training_dimensions(plan, training):
        train, valid = training.pooled_split(datasets)
        counts = {'train': split_counts(train), 'validation': split_counts(valid)}
        require((counts['train']['frames'], counts['validation']['frames'])
                == (3 * plan.teacher_split, 3 * (plan.teacher_frames - plan.teacher_split))
                and len(train[0]) % plan.batch == 0, 'pooled split or batch product mismatch')
        gpu_train = _gpu_dataset((train[0][:, 0, :], *train[1:]))
        gpu_valid = (_gpu_dataset((valid[0][:, 0, :],))[0], *valid[1:])
        lineage = checksum({'teachers': teachers, 'pooled_counts': counts, 'selection': selection,
                            'epochs': plan.epochs, 'batch_size': plan.batch,
                            'init_and_shuffle_seeds': list(plan.seeds)})
        for seed in plan.seeds:
            weights, matrix, details = training.fit_seed(seed, gpu_train, gpu_valid)
            validate_ranking(seed, matrix, details, plan)
            path = target(root, attempt / 'checkpoints' / checkpoint_name(plan.stage, seed))
            expected_tensor = tensor_summary(weights)
            _save_weights(path, weights)
            binding = {'seed': seed, 'tensor_sha256': expected_tensor, 'file': file_receipt(root, path),
                       'training_lineage_sha256': lineage}
            bound_weight(root, attempt, plan.stage, seed, binding)
            history = write_sealed(root, path.with_suffix('.json'),
                                   {'schema': SCHEMA, 'binding': binding, 'details': details,
                                    'ranking': matrix})
            models[str(seed)] = {'weight': binding, 'history': history,
                                 'best_epoch': details['best_epoch']}
            rankings.extend({**row, 'best_epoch': details['best_epoch'],
                             'checkpoint_tensor_sha256': expected_tensor,
                             'history_sha256': history['sha256']} for row in matrix)
            print(f'fresh actor seed {seed}: selected epoch {details["best_epoch"]}', flush=True)
    torch.cuda.synchronize()
    return {'teachers': teachers, 'data_isolation': isolation, 'pooled_counts': counts,
            'split_counts_by_base_seed': snapshots, 'models': models, 'ranking': rankings,
            'training_lineage_sha256': lineage, 'selection': selection, 'training_spec': training_spec}


@contextmanager
def observe_frozen_native(method, enabled):
    if not enabled:
        yield []
        return
    from analysis import scale_3x10_trajectory as base
    from analysis.search_ablation import parameter_summary

    agents = []

    class Observed(base._AGENT_CLASSES[method]):
        def __init__(self, config):
            require(not config.online_training_enabled and config.search_pretrain_path is None,
                    'RF native agent must be frozen and cold')
            super().__init__(config)
            agents.append(self)

    with patch.dict(base._AGENT_CLASSES, {method: Observed}):
        hashes = []
        yield hashes
        agent, = agents
        hashes.append(parameter_summary(agent)['hash'])


def run_trajectory(job, spec, hashes, checkpoint, *, profile=False):
    from analysis import run_formal_3x10_unified_5seed as unified
    from analysis import scale_3x10_topk_trajectory as topk
    from analysis.run_formal_parametric_sweeps import strict_topk
    from analysis.scale_3x10_trajectory import execute_trajectory

    arm, seed, method = job
    cfg, loads, mask, tape = (spec[key] for key in ('cfg', 'workloads', 'pass_mask', 'legacy_tape'))
    if method in TOPK:
        alias = B16 if method == B16_LINEAR else method
        with strict_topk():
            rows = topk.run_trajectory(
                arm, seed, unified.TOPK[alias], cfg, loads, mask, legacy_tape=tape,
                checkpoint=checkpoint, expected_hashes=hashes, k_fixed=5, profile=profile,
                upper_objective_mode='linear' if method == B16_LINEAR else 'true_dpp')
        for row in rows:
            row['method'] = method
        return rows

    require(checkpoint is None, f'native, fixed baseline or C input includes weights: {job}')
    policy, order = native_policy(cfg, method, arm)
    with (unified.profile_native(method) if profile else nullcontext([])) as samples:
        with observe_frozen_native(method, arm == 'rf' and method in (LINEAR, NATIVE)) as final:
            rows = execute_trajectory(arm, seed, method, policy, loads, mask,
                                      legacy_tape=tape, coordinate_proposal_order=order)
        if final:
            rows[-1]['final_parameter_sha256'], = final
    if profile:
        for row, sample in zip(rows, samples, strict=True):
            row.update(sample, other_ms=row['decision_ms'] - sum(sample.values()))
    return rows


def chunk_path(attempt, phase, job, value):
    arm, seed, method = job
    return attempt / phase / f'V={value:g}' / arm / f'seed{seed}' / f'{method}.json'


def execute_chunk(root, attempt, stage, identity, phase, job, value, spec, hashes, reference, weight,
                  offline_attempt=None):
    from analysis.run_solver_objective_audit import atomic_bytes

    configure_threads()
    offline_attempt = offline_attempt or attempt
    path = chunk_path(attempt, phase, job, value)
    begun = time.perf_counter()
    try:
        checkpoint = bound_weight(root, offline_attempt, stage, job[1], weight) if weight else None
        rows = run_trajectory(job, spec, hashes, checkpoint, profile=phase == 'phase2')
        # Persist the raw trajectory before auditing, including data from a failing gate.
        receipt = write_sealed(root, path, {
            'schema': SCHEMA, 'identity_sha256': identity, 'phase': phase,
            'job': list(job), 'V': value, 'reference_sha256': reference,
            'prefix_sha256': checksum(list(hashes)), 'weight': weight, 'records': rows,
            'elapsed_seconds': time.perf_counter() - begun})
        if weight:
            bound_weight(root, offline_attempt, stage, job[1], weight)
            verify_weight_use(rows, weight, job)
        audit = validate_trajectory(job, value, spec, rows, hashes, weight)
        audit_receipt = write_sealed(root, path.with_suffix('.audit.json'),
                                     {'chunk': receipt, 'checks': audit})
        return {'chunk': receipt, 'audit': audit_receipt}
    except Exception:
        failure = target(root, path.with_suffix('.error.log'))
        atomic_bytes(failure, traceback.format_exc().encode())
        raise


def load_chunk(root, attempt, identity, phase, job, value, reference, hashes, weight, receipts):
    path = chunk_path(attempt, phase, job, value)
    payload = read_sealed(check_receipt(root, receipts['chunk'], path))
    require((payload['schema'], payload['identity_sha256'], payload['phase'], payload['job'],
             payload['V'], payload['reference_sha256'], payload['prefix_sha256'], payload['weight'])
            == (SCHEMA, identity, phase, list(job), value, reference, checksum(list(hashes)), weight)
            and math.isfinite(payload['elapsed_seconds']) and payload['elapsed_seconds'] >= 0
            and len(payload['records']) == len(hashes), f'chunk seal metadata mismatch: {job}, {phase}')
    audit = read_sealed(check_receipt(root, receipts['audit'], path.with_suffix('.audit.json')))
    require(audit['chunk'] == receipts['chunk'] and audit['checks']['frames'] == len(hashes)
            and audit['checks']['verified_input_list_sha256'] == checksum(list(hashes)),
            f'chunk audit seal metadata mismatch: {job}, {phase}')
    return payload['records'], payload['elapsed_seconds'], audit['checks']


def run_pool(tasks, cores, plan, phase):
    from analysis.run_scale_3x10_pretrained_dnn import run_tasks

    receipts = {}

    def record(key, result):
        receipts[key] = result
        print(f'{phase} sealed {key} ({len(receipts)}/{len(tasks)})', flush=True)

    run_tasks(tasks, execute_chunk, plan.workers, cores[:plan.workers], record)
    require_product(receipts, tasks, phase)
    return receipts


def cpu_list(spec):
    cpus = set()
    for item in spec.strip().split(','):
        a, _, b = item.partition('-')
        cpus.update(range(int(a), int(b or a) + 1))
    return sorted(cpus)


def core_topology(cpu):
    directory = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
    return {'cpu': cpu, 'package': int((directory / 'physical_package_id').read_text()),
            'core': int((directory / 'core_id').read_text()),
            'siblings': cpu_list((directory / 'thread_siblings_list').read_text())}


def cpu_ticks():
    ticks = {}
    for line in Path('/proc/stat').read_text().splitlines():
        word, *rest = line.split()
        if word.startswith('cpu') and word[3:].isdigit():
            # guest and guest_nice are already included in user and nice.
            ticks[int(word[3:])] = list(map(int, rest[:8]))
    return ticks


def occupancy(before, after, cpus):
    result = {}
    for cpu in cpus:
        require(cpu in before and cpu in after, f'missing /proc/stat CPU sample: {cpu}')
        delta = [y - x for x, y in zip(before[cpu], after[cpu], strict=True)]
        result[str(cpu)] = cpu_occupancy(delta, cpu)
    return result


def cpu_occupancy(ticks, cpu):
    # Linux iowait can decrease. Treat that as a failed observation.
    require(isinstance(ticks, list) and len(ticks) == 8
            and all(type(value) is int and value >= 0 for value in ticks)
            and sum(ticks) > 0, f'invalid /proc/stat CPU sample: {cpu}')
    total = sum(ticks)
    return {'ticks': ticks, 'busy_fraction': (total - ticks[3] - ticks[4]) / total,
            'iowait_fraction': ticks[4] / total}


class CoreContention(ValueError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def busy_with_iowait(details):
    total = sum(details['ticks'])
    return (total - details['ticks'][3]) / total


def choose_quiet_core():
    allowed = sorted(os.sched_getaffinity(0))
    online = set(cpu_list(Path('/sys/devices/system/cpu/online').read_text()))
    # Require real package/core and SMT sibling topology for the profiling selection.
    physical = {}
    for cpu in allowed:
        spec = core_topology(cpu)
        spec['online_siblings'] = sorted(online & set(spec['siblings']))
        require(cpu in spec['online_siblings'], f'profile CPU {cpu} is missing from its online siblings')
        physical.setdefault((spec['package'], spec['core']), spec)
    require(len(physical) > 1, 'profiling needs a distinct physical core for the orchestrator')
    before = cpu_ticks()
    time.sleep(0.5)
    after = cpu_ticks()
    samples = []
    for spec in physical.values():
        sibling_load = occupancy(before, after, spec['online_siblings'])
        worst = max(map(busy_with_iowait, sibling_load.values()))
        samples.append((worst, spec, sibling_load))
    worst, core, measured = min(samples, key=lambda item: (item[0], item[1]['cpu']))
    if worst > PROFILE_QUIET_THRESHOLD:
        raise CoreContention(
            f'no physical core observed quiet across SMT siblings; best busy+iowait={worst:.3f}',
            {'allowed_cpus': allowed, 'quiet_threshold': PROFILE_QUIET_THRESHOLD,
             'samples': [{**spec, 'occupancy': measured} for _, spec, measured in samples]})
    parent_cpu = next((cpu for cpu in allowed if cpu not in core['siblings']), None)
    require(parent_cpu is not None, 'profiling needs a distinct physical core for the orchestrator')
    return {**core, 'selection_occupancy': measured, 'parent_cpu': parent_cpu,
            'allowed_cpus_before': allowed, 'quiet_threshold': PROFILE_QUIET_THRESHOLD,
            'tick_order': ['user', 'nice', 'system', 'idle', 'iowait', 'irq', 'softirq', 'steal'],
            'sample_seconds': 0.5, 'cpu_model': next(
                (line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                 if line.startswith('model name')), None)}


def sample_core(core):
    before = cpu_ticks()
    time.sleep(core['sample_seconds'])
    return occupancy(before, cpu_ticks(), core['online_siblings'])


def check_quiet(sample, core):
    if any(busy_with_iowait(details) > core['quiet_threshold'] for details in sample.values()):
        raise CoreContention(f'profile physical core was busy: {core["cpu"]}: {sample}', sample)


def validate_cpu_sample(sample, core):
    require(isinstance(sample, dict), 'missing profile CPU occupancy')
    require_product(sample, map(str, core['online_siblings']), 'profile SMT observations')
    require(str(core['cpu']) in sample, 'missing profile pinned CPU observation')
    for cpu, details in sample.items():
        require(isinstance(details, dict) and details == cpu_occupancy(details.get('ticks'), cpu),
                f'inconsistent profile CPU occupancy: {cpu}')


@contextmanager
def acquire_profile_core(root, attempt, progress):
    initial_affinity = os.sched_getaffinity(0)
    rejected = []

    def wait(phase, error, evidence):
        path = attempt / 'profile_acquisition' / f'{len(rejected) + 1:06d}.json'
        rejected.append(write_sealed(root, path, {'phase': phase, 'reason': str(error), **evidence}))
        progress('phase2_waiting_for_quiet_core', reason=str(error), retry_seconds=PROFILE_POLL_SECONDS,
                 rejected_profile_samples=list(rejected))
        time.sleep(PROFILE_POLL_SECONDS)

    while True:
        try:
            core = choose_quiet_core()
        except CoreContention as error:
            wait('selection', error, error.evidence)
            continue
        require(core['cpu'] in initial_affinity and core['parent_cpu'] in initial_affinity
                and core['parent_cpu'] not in core['siblings']
                and core['quiet_threshold'] == PROFILE_QUIET_THRESHOLD,
                'selected profile CPU, orchestrator CPU or quiet threshold differs from the profile recipe')
        try:
            # taskset can widen the child's inherited affinity within the cgroup.
            os.sched_setaffinity(0, {core['parent_cpu']})
            pinned = os.sched_getaffinity(0)
            require(pinned == {core['parent_cpu']} and pinned.isdisjoint(core['siblings']),
                    'orchestrator affinity still includes the profile physical core')
            before = sample_core(core)
            evidence = {'core': core, 'before_child': before, 'parent_affinity': sorted(pinned)}
            validate_cpu_sample(before, core)
            try:
                check_quiet(before, core)
            except CoreContention as error:
                contention = error
            else:
                receipt = write_sealed(root, attempt / 'profile_core_before.json', evidence)
                yield core, before, receipt, rejected
                return
        finally:
            os.sched_setaffinity(0, initial_affinity)
        wait('before_child', contention, evidence)


def cpu_usage(who):
    usage = resource.getrusage(who)
    return [usage.ru_utime, usage.ru_stime]


def valid_cpu_seconds(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def cpu_usage_seconds(before, after):
    require(all(isinstance(sample, list) and len(sample) == 2
                and all(map(valid_cpu_seconds, sample)) for sample in (before, after)),
            'missing or invalid getrusage CPU sample')
    require(all(end >= start for start, end in zip(before, after, strict=True)),
            'getrusage CPU counters moved backwards')
    return math.fsum(end - start for start, end in zip(before, after, strict=True))


def profile_cpu_estimate(during, core, accounting):
    require(isinstance(accounting, dict), 'missing profile CPU accounting')
    hz = accounting.get('clock_ticks_per_second')
    require(type(hz) is int and hz > 0, 'missing or invalid host CPU tick rate')
    self_seconds = cpu_usage_seconds(accounting.get('self_before'), accounting.get('self_after'))
    probes = accounting.get('nvidia_smi_seconds')
    require(isinstance(probes, dict), 'missing nvidia-smi CPU accounting')
    require_product(probes, METHODS, 'nvidia-smi CPU accounting')
    for samples in probes.values():
        require(isinstance(samples, dict), 'invalid nvidia-smi CPU sample')
        require_product(samples, ('before', 'after'), 'nvidia-smi CPU samples')
        require(all(map(valid_cpu_seconds, samples.values())), 'invalid nvidia-smi CPU seconds')
    probe_seconds = math.fsum(value for samples in probes.values() for value in samples.values())

    ticks = during[str(core['cpu'])]['ticks']
    total = sum(ticks)
    iowait = ticks[4]
    busy = total - ticks[3] - iowait
    accounted = math.fsum((self_seconds, probe_seconds)) * hz
    # Credit at most two ticks for quantization and sampling boundaries.
    residual = busy - accounted
    require(math.isfinite(residual) and residual >= -CPU_TICK_QUANTIZATION,
            f'profile CPU time exceeds pinned CPU busy ticks: {accounted} > {busy}')
    # Process CPU time can explain running time only. Count every observed iowait tick.
    return {'busy_plus_iowait_ticks': busy + iowait, 'total_ticks': total, 'self_seconds': self_seconds,
            'nvidia_smi_seconds': probe_seconds, 'accounted_ticks': accounted,
            'quantization_allowance_ticks': CPU_TICK_QUANTIZATION,
            'estimated_unattributed_busy_fraction': (max(0., residual) + iowait) / total,
            'adjusted_unattributed_busy_fraction': (max(0., residual - CPU_TICK_QUANTIZATION) + iowait) / total}


def check_profile_cpu(core, before, after, during, accounting):
    pinned = str(core['cpu'])
    for sample in (before, after, during):
        validate_cpu_sample(sample, core)
    check_quiet(before, core)
    check_quiet({cpu: details for cpu, details in during.items() if cpu != pinned}, core)
    estimate = profile_cpu_estimate(during, core, accounting)
    require(estimate['adjusted_unattributed_busy_fraction'] <= core['quiet_threshold'],
            f'profile pinned CPU had unattributed busy time: {estimate}')
    return estimate


def profile_child(root, attempt, plan, request):
    from analysis.run_scale_3x10_pretrained_dnn import verify_serial_gpu

    identity = read_sealed(attempt / 'identity.json')
    require(checksum(identity) == request['identity_sha256'] and identity['attempt'] == attempt.name
            and identity['weights']['42'] == request['weight'],
            'profile request differs from the sealed identity or seed checkpoint')
    recovery = identity.get('offline_recovery')
    offline_attempt = attempt_directory(root, recovery['attempt']) if recovery else attempt
    core, hashes = request['core'], request['hashes']
    cpu = core['cpu']
    require(os.sched_getaffinity(0) == {cpu}
            and all(core[key] == value for key, value in core_topology(cpu).items()),
            'taskset child does not have the requested single logical CPU or topology')
    require(os.sched_getaffinity(os.getppid()).isdisjoint(set(core['siblings'])),
            'orchestrator affinity still includes the profile physical core')
    before_gpu = verify_serial_gpu()
    cfg = step1.case_config(BASE_V, step1.FRAMES)
    canonical, fresh_hashes, workload, tape = step1.prepare_case(cfg, 42, PROFILE_FRAMES)
    require(fresh_hashes == hashes and checksum(canonical) == request['reference_sha256'],
            'serial profile inputs differ from Phase1')
    spec = {'cfg': cfg, 'workloads': workload, 'legacy_tape': tape, 'pass_mask': None}

    def measured_gpu_check():
        # The serial PID helper launches and reaps one synchronous nvidia-smi command.
        # Credit only children reaped by these checks, outside the trajectory calls.
        started = cpu_usage(resource.RUSAGE_CHILDREN)
        pids = verify_serial_gpu()
        return pids, cpu_usage_seconds(started, cpu_usage(resource.RUSAGE_CHILDREN))

    pid_checks, receipts, probe_cpu = {}, {}, {}
    tick_rate = os.sysconf('SC_CLK_TCK')
    # Keep the self-time samples just inside the /proc/stat window.
    before_ticks = cpu_ticks()
    self_before = cpu_usage(resource.RUSAGE_SELF)
    for method in METHODS:
        job = ('legacy', 42, method)
        before_pids, before_probe_cpu = measured_gpu_check()
        weight = request['weight'] if method in ACTOR_METHODS else None
        receipts[method] = execute_chunk(
            root, attempt, plan.stage, request['identity_sha256'], 'phase2', job, BASE_V,
            spec, hashes, request['reference_sha256'], weight, offline_attempt)
        after_pids, after_probe_cpu = measured_gpu_check()
        pid_checks[method] = {'before': before_pids, 'after': after_pids}
        probe_cpu[method] = {'before': before_probe_cpu, 'after': after_probe_cpu}
        require(os.sched_getaffinity(0) == {cpu}, f'profile CPU affinity drifted after {method}')
        print(f'phase2 sealed {job}', flush=True)
    self_after = cpu_usage(resource.RUSAGE_SELF)
    during = occupancy(before_ticks, cpu_ticks(), core['online_siblings'])
    accounting = {'clock_ticks_per_second': tick_rate, 'self_before': self_before,
                  'self_after': self_after, 'nvidia_smi_seconds': probe_cpu}
    after_gpu = verify_serial_gpu()
    return {'pid': os.getpid(), 'affinity': sorted(os.sched_getaffinity(0)), 'core': core,
            'gpu_before': before_gpu, 'gpu_after': after_gpu, 'gpu_by_method': pid_checks,
            'occupancy_during': during, 'cpu_accounting_during': accounting,
            'cpu_competition_during': profile_cpu_estimate(during, core, accounting),
            'receipts': receipts}


def launch_child(root, attempt, plan, phase, details, *, cpu=None):
    request = attempt / f'{phase}.request.json'
    request_receipt = write_sealed(root, request, {'phase': phase, 'stage': plan.stage, **details})
    command = [sys.executable, '-B', '-m', 'analysis.run_v2_physical_step2_benchmark',
               '--child', phase, '--stage', plan.stage, '--project-root', str(
                   root.parents[3] if plan.stage == 'smoke' else root.parents[2]),
               '--attempt', attempt.name]
    if cpu is not None:
        command = ['taskset', '--cpu-list', str(cpu), *command]
    result = subprocess.run(command, check=False)
    if result.returncode:
        raise RuntimeError(f'{phase} child exited {result.returncode}; attempt evidence: {attempt}')
    check_receipt(root, request_receipt, request)
    response_path = attempt / f'{phase}.response.json'
    response = read_sealed(response_path)
    require(response['request'] == request_receipt, f'{phase} child response has wrong request binding')
    return response['data'], file_receipt(root, response_path), request_receipt


def enter_child(root, attempt, plan, phase):
    from analysis.run_scale_3x10_true_dpp import require_gpu
    from analysis.run_solver_objective_audit import atomic_bytes

    request_path = attempt / f'{phase}.request.json'
    receipt = file_receipt(root, request_path)
    request = read_sealed(request_path)
    require((request['phase'], request['stage']) == (phase, plan.stage), 'wrong child request scope')
    try:
        configure_threads()
        if phase == 'gate':
            path = target(root, attempt / 'formal_gpu_gate.log')
            hardware, gate = step1.host_gate(path)
            data = {'hardware': hardware, 'gate': gate, 'gate_receipt': file_receipt(root, path),
                    'pin_environment': {key: os.environ[key] for key in
                                        ('LDA_EXPECTED_GPU_UUID', 'CUDA_VISIBLE_DEVICES', 'PYTHON_BIN')}}
        elif phase == 'offline':
            require_gpu(check_receipt(root, request['gate'], attempt / 'formal_gpu_gate.log'))
            data = offline_child(root, attempt, plan, request['evaluation'])
        else:
            # Stay out of the CUDA process list until the child's first isolation sample.
            data = profile_child(root, attempt, plan, request)
        check_receipt(root, receipt, request_path)
        write_sealed(root, attempt / f'{phase}.response.json', {'request': receipt, 'data': data})
    except BaseException:
        atomic_bytes(target(root, attempt / f'{phase}.error.log'), traceback.format_exc().encode())
        raise


def legacy_windows(frames):
    return {'full512': (0, frames), 'second_half': (frames // 2, frames)}


def pareto_measure(rows, workers):
    from analysis.run_v2_physical_v_sweep import measure_windows

    if len(rows) == HORIZONS['legacy']:
        return measure_windows(rows, workers)
    # The smoke uses identical units and an explicitly shortened pair of windows.
    windows = {}
    for name, (start, stop) in legacy_windows(len(rows)).items():
        selected = rows[start:stop]
        counts = [sum(row['leo_users_by_bs'][bs] for row in selected) for bs in range(3)]
        windows[name] = {
            step1.DELAY: fmean(row['cost_mean_seconds'] for row in selected),
            step1.BACKLOG: fmean(row['backlog_total_mbit'] for row in selected),
            step1.ENERGY: fmean(e for row in selected for e in row['bs_node_energy_j']),
            step1.VIRTUAL: fmean(e for row in selected for e in row['after']['E_BS_j']),
            step1.JAIN: sum(counts) ** 2 / (3 * sum(n ** 2 for n in counts)) if any(counts) else None,
        }
    return windows


def pareto_statistics(observations, plan):
    from analysis.formal_parametric_sweep_report import paired_interval, seed_interval

    require_product(observations, ((v, s, m) for v in plan.values for s in plan.seeds
                                   for m in PARETO_METHODS), 'merged Pareto')
    summary, pairs = [], []
    for value in plan.values:
        for window, (start, stop) in legacy_windows(plan.legacy_frames).items():
            for metric in step1.METRICS:
                common = {'V': value, 'window': window, 'metric': metric,
                          'frame_start': start, 'frame_stop_exclusive': stop}
                by_method = {method: {seed: observations[value, seed, method][window][metric]
                                      for seed in plan.seeds} for method in PARETO_METHODS}
                for method, values in by_method.items():
                    require(all((item is None and metric == step1.JAIN)
                                or (item is not None and math.isfinite(item)) for item in values.values()),
                            f'nonfinite or undefined observation: {common}, {method}')
                    summary.append({**common, 'method': method,
                                    'undefined_seeds': sum(item is None for item in values.values()),
                                    **seed_interval(values, plan.seeds)})
                for left, right in DPP_PAIRS:
                    stats = paired_interval(by_method[left], by_method[right], plan.seeds,
                                            higher_better=metric == step1.JAIN)
                    stats.pop('wins_over_5')
                    pairs.append({**common, 'method_a': left, 'method_b': right, **stats,
                                  'wins_over_n': f'{stats["wins"]}/{len(plan.seeds)}'})
    require((len(summary), len(pairs)) == (len(plan.values) * 2 * 5 * 7, len(plan.values) * 2 * 5 * 2),
            'Pareto CSV products differ from the scientific protocol')
    return summary, pairs


def unified_measure(job, rows):
    from analysis.run_scale_3x10_equivariant_topk import additional_summary
    from analysis.run_scale_3x10_pretrained_dnn import summarize_rows
    from analysis.scale_3x10_pooled_topk_report import _queue_rows

    arm, seed, method = job
    frames = _queue_rows(rows)
    measured = {row['window']: row for row in summarize_rows(job, frames, 'physical_v03')}
    if arm == 'rf':
        # Use the same metrics on the pre-pass segment, beginning at frame zero.
        pre = next(summarize_rows(job, frames[:34], 'physical_v03'))
        measured['pre_pass'] = dict(pre, window='pre_pass')
    else:
        # The legacy helper has fixed 512-frame bounds. Shift the smoke second
        # half to the equivalent window while retaining actual bounds.
        if len(frames) < 512:
            start = len(frames) // 2
            half = next(summarize_rows(job, frames[start:], 'physical_v03'))
            measured['second_half'] = dict(half, window='second_half', frame_start=start,
                                           frame_stop_exclusive=len(frames))
        measured.pop('first_half', None)
    for row in measured.values():
        selected = frames[row['frame_start']:row['frame_stop_exclusive']]
        additional_summary(row, selected, 'topk' if method in TOPK else 'physical_v03')
        elapsed = [entry['frame_elapsed_ms'] for entry in selected]
        row['frame_elapsed_mean_ms'] = fmean(elapsed)
        row['frame_elapsed_total_s'] = sum(elapsed) / 1000
    return list(measured.values())


def unified_statistics(observations, plan):
    from analysis.formal_3x10_unified_report import INTERVAL_METRICS, PAIRINGS
    from analysis.formal_parametric_sweep_report import paired_interval, seed_interval

    require_product(observations, plan.unified_jobs, 'unified observations')
    groups = defaultdict(lambda: defaultdict(dict))
    metrics = tuple(dict.fromkeys(INTERVAL_METRICS))
    for job, rows in observations.items():
        arm, seed, method = job
        require_product((row['window'] for row in rows),
                        ('full512', 'second_half') if arm == 'legacy' else
                        ('continuous_all', 'pass_window', 'pre_pass', 'post_pass'),
                        f'unified windows for {job}')
        for row in rows:
            groups[arm, row['window']][method][seed] = row
    paired = {frozenset(pair): pair for pair in ((*PAIRINGS, (NATIVE, LINEAR)))}
    for pair in combinations(METHODS, 2):
        paired.setdefault(frozenset(pair), pair)
    summary, pairs = [], []
    for (arm, window), by_method in groups.items():
        require_product(by_method, METHODS, f'unified methods {arm}/{window}')
        for method, by_seed in by_method.items():
            require_product(by_seed, plan.seeds, f'unified seeds {arm}/{window}/{method}')
        example = by_method[METHODS[0]][plan.seeds[0]]
        common = dict(arm=arm, window=window, frame_start=example['frame_start'],
                      frame_stop_exclusive=example['frame_stop_exclusive'])
        for metric in metrics:
            by_metric = {method: {seed: by_method[method][seed].get(metric) for seed in plan.seeds}
                         for method in METHODS}
            for values in by_metric.values():
                require(all(value is None or math.isfinite(value) for value in values.values()),
                        f'nonfinite unified statistic: {common}, {metric}')
            core = dict(common, metric=metric)
            summary.extend(dict(core, method=method, **seed_interval(values, plan.seeds))
                           for method, values in by_metric.items())
            if metric in step1.METRICS:
                for left, right in paired.values():
                    stats = paired_interval(by_metric[left], by_metric[right], plan.seeds,
                                            higher_better=(metric == step1.JAIN))
                    stats.pop('wins_over_5')
                    pairs.append(dict(core, method_a=left, method_b=right, **stats))
    return summary, pairs


def figure_names(window):
    return tuple(f'{name}_{window}.{ext}' for name in FIGURES for ext in ('png', 'pdf'))


def plot_pareto(output, summary, window, plan):
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from analysis.run_exp4_kp_pareto_ablation import pareto_frontier, save_figure

    styles = {**step1.STYLE, B16: ('#ac531a', '-', 's'), B16_LINEAR: ('#ac531a', '--', 'o')}
    paired = (LINEAR, NATIVE, B16_LINEAR, B16)
    rows = {(row['method'], row['V'], row['metric']): row for row in summary if row['window'] == window}
    values = plan.values

    def means(method, metric):
        return [rows[method, value, metric]['mean'] for value in values]

    def draw(ax, method, xs, ys):
        color, line, marker = styles[method]
        ax.plot(xs, ys, color=color, linestyle=line, marker=marker, markersize=5,
                linewidth=1.5, label=method)

    count_text = f'{len(plan.seeds)} seed' + ('s' if len(plan.seeds) > 1 else '')
    with rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42}):
        for metric, name in zip((step1.DELAY, step1.BACKLOG), FIGURES[:2], strict=True):
            figure = Figure(figsize=(13.5, 7.8), layout='constrained')
            FigureCanvasAgg(figure)
            ax = figure.subplots()
            ax.axvline(step1.ENERGY_LIMIT, color='#a43036', linestyle=':', label='180 J threshold')
            labels = []
            for method in paired:
                xs, ys = means(method, step1.ENERGY), means(method, metric)
                draw(ax, method, xs, ys)
                color = styles[method][0]
                front = pareto_frontier(xs, ys)
                ax.scatter(*zip(*front), facecolors='none', edgecolors=color, s=94, zorder=3)
                labels.extend(zip(xs, ys, values, [color] * len(values), strict=True))
            for method in (CLIMB, 'MTD'):
                draw(ax, method, means(method, step1.ENERGY), means(method, metric))
            ax.margins(x=.16, y=.19)
            ax.set(xlabel=step1.METRICS[step1.ENERGY], ylabel=step1.METRICS[metric],
                   title=f'{window} · Means across {count_text} · V labels on ablation curves')
            ax.grid(alpha=.2)
            handles, _ = ax.get_legend_handles_labels()
            handles.append(Line2D([], [], linestyle='none', marker='o', markerfacecolor='none',
                                  color='#333333', label='Sampled per-method frontier'))
            ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)

            figure.draw_without_rendering()
            renderer = figure.canvas.get_renderer()
            occupied = []
            offsets = [(r * x, r * y) for r in range(9, 91, 9)
                       for x, y in ((1, 1), (-1, -1), (-1, 1), (1, -1), (0, 1), (0, -1), (1, 0), (-1, 0))]
            for x, y, value, color in labels:
                annotation = ax.annotate(f'{value:g}', (x, y), fontsize=8, color=color,
                                         textcoords='offset points', xytext=(0, 0),
                                         ha='center', va='center', zorder=4)
                for offset in offsets:
                    annotation.set_position(offset)
                    bbox = annotation.get_window_extent(renderer).expanded(1.14, 1.2)
                    if ax.bbox.contains(bbox.x0, bbox.y0) and ax.bbox.contains(bbox.x1, bbox.y1) and not any(
                            bbox.overlaps(previous) for previous in occupied):
                        break
                occupied.append(bbox)
                ax.annotate('', (x, y), xytext=annotation.get_position(), textcoords='offset points',
                            arrowprops={'arrowstyle': '-', 'color': color, 'alpha': .4,
                                        'linewidth': .6, 'shrinkA': 3, 'shrinkB': 3})
            save_figure(figure, output, f'{name}_{window}')

        figure = Figure(figsize=(14, 8), layout='constrained')
        FigureCanvasAgg(figure)
        axes = figure.subplots(2, 3)
        for ax, (metric, label) in zip(axes.flat, step1.METRICS.items()):
            ax.set_xscale('log')
            ax.set_xticks(values, [f'{value:g}' for value in values])
            ax.set(xlabel='V', ylabel=label)
            ax.grid(axis='y', alpha=.25)
            if metric == step1.ENERGY:
                ax.axhline(step1.ENERGY_LIMIT, color='#a43036', linestyle=':', linewidth=1)
            for method in PARETO_METHODS:
                draw(ax, method, values, means(method, metric))
                intervals = [(value, row['mean'], row['half_width']) for value in values
                             if (row := rows[method, value, metric])['half_width'] is not None]
                if intervals:
                    xs, ys, errors = zip(*intervals)
                    ax.errorbar(xs, ys, yerr=errors, fmt='none', color=styles[method][0],
                                capsize=2, linewidth=.8, alpha=.6)
        axes.flat[-1].set_axis_off()
        handles, labels = axes.flat[0].get_legend_handles_labels()
        axes.flat[-1].legend(handles, labels, loc='center', frameon=False, fontsize=10)
        figure.suptitle(f'{window} · V ablation · {count_text} · Pointwise 95% Student-t intervals')
        save_figure(figure, output, f'{FIGURES[2]}_{window}')
    return figure_names(window)


def validate_profile(root, attempt, plan, identity, request, details, phase1_receipts,
                     before_core, after_core, *, phase1_attempt, phase1_identity):
    import numpy as np
    from analysis.run_formal_3x10_unified_5seed import COMPONENTS, validate_prefix

    core = details['core']
    require(core == request['core'] and details['affinity'] == [core['cpu']],
            'profile affinity evidence differs from taskset request')
    require_product(details['receipts'], METHODS, 'profile methods')
    require_product(details['gpu_by_method'], METHODS, 'profile GPU PID observations')
    for method, samples in details['gpu_by_method'].items():
        require_product(samples, ('before', 'after'), f'GPU PID observations for {method}')
    require(not details['gpu_before'], f'pinned GPU had compute occupants before profile: {details}')
    require(all(line.split(',', 1)[0].strip() == str(details['pid'])
                for stage in [details['gpu_after'], *(sample for method in details['gpu_by_method'].values()
                                                     for sample in method.values())]
                for line in stage), 'unexpected pinned GPU compute PID in profile samples')
    cpu_competition = check_profile_cpu(core, before_core, after_core, details.get('occupancy_during'),
                                        details.get('cpu_accounting_during'))
    require(details.get('cpu_competition_during') == cpu_competition,
            'profile CPU competition estimate differs from sealed evidence')
    hashes = request['hashes']
    statistics = []
    for method in METHODS:
        job = ('legacy', 42, method)
        weight = request['weight'] if method in ACTOR_METHODS else None
        rows, elapsed, checks = load_chunk(
            root, attempt, identity, 'phase2', job, BASE_V, request['reference_sha256'],
            hashes, weight, details['receipts'][method])
        published = phase1_receipts[job]
        prior, _, _ = load_chunk(
            root, phase1_attempt, phase1_identity, 'phase1', job, BASE_V, request['reference_sha256'],
            request['phase1_hashes'], weight, published)
        matched = compare_frames(job, rows, prior, frames=PROFILE_FRAMES, profile_prefix=True)
        validate_prefix(rows, prior[:PROFILE_FRAMES])
        if weight:
            verify_weight_use(rows, weight, job)
        ms = np.asarray([row['decision_ms'] for row in rows])
        statistics.append(dict(
            method=method, seed=42, frames=matched, elapsed_seconds=elapsed,
            decision_mean_ms=float(ms.mean()), decision_p95_ms=float(np.percentile(ms, 95)),
            decision_le_150_ms_count=int((ms <= 150).sum()),
            decision_le_150_ms_rate=float((ms <= 150).mean()),
            **{key: fmean(row[key] for row in rows) for key in COMPONENTS},
            affinity=details['affinity'], physical_core=core['core'], cpu_package=core['package'],
            cpu_model=core['cpu_model'], online_siblings=core['online_siblings'],
            occupancy_before=before_core, occupancy_after=after_core,
            occupancy_during=details['occupancy_during'], cpu_competition_during=cpu_competition,
            profile_pid=details['pid'],
            gpu_compute_before=details['gpu_by_method'][method]['before'],
            gpu_compute_after=details['gpu_by_method'][method]['after'],
            exact_prefix_frames=matched, phase1_identity_sha256=phase1_identity,
            phase1_chunk=published['chunk']['path'],
            max_true_dpp_abs_error=checks['max_true_dpp_abs_error']))
    return statistics


def validate_offline(root, attempt, plan, data, fingerprints):
    import numpy as np
    from analysis.scale_3x10_pretrain_teacher import validate_labels
    from analysis import scale_3x10_pooled_topk_training as training

    with training_dimensions(plan, training):
        selection, training_spec = training_recipe(plan)
    require(json_bytes([data['selection'], data['training_spec']]) == json_bytes([selection, training_spec]),
            'offline formal training recipe or selection differs')
    require_product(data['teachers'], map(str, TEACHER_SEEDS), 'sealed teachers')
    require_product(data['models'], map(str, plan.seeds), 'fresh training seeds')
    require_product(((row['init_seed'], row['validation_teacher_seed']) for row in data['ranking']),
                    ((seed, teacher) for seed in plan.seeds for teacher in (None, *TEACHER_SEEDS)),
                    'offline ranking CSV')
    receipts, hashes, observed_counts = [], {}, {}
    for base, seed in zip(TEACHER_BASE_SEEDS, TEACHER_SEEDS, strict=True):
        entry = data['teachers'][str(seed)]
        cfg, recipe = teacher_recipe(plan, seed)
        require((entry['teacher_seed'], entry['base_eval_seed']) == (seed, base)
                and json_bytes(entry['recipe']) == json_bytes(recipe),
                f'teacher recipe or seed binding differs for {seed}')
        paths = attempt / 'teachers' / f'seed{seed}'
        payload = read_sealed(check_receipt(root, entry['trajectory'], paths / 'trajectory.json'))
        with np.load(check_receipt(root, entry['labels'], paths / 'labels.npz'), allow_pickle=False) as labels:
            hashes[seed] = labels['exogenous_hashes'].tolist()
            arrays = validate_labels(base, cfg, labels, plan.teacher_split)
            require(np.array_equal(arrays[1], [row['action']['b'] for row in payload['records']])
                    and np.array_equal(arrays[2],
                                       np.asarray([row['action']['l'] for row in payload['records']]) == 0),
                    f'sealed labels differ from executed actions for teacher {seed}')
            observed_counts[str(base)] = {
                'train': split_counts(tuple(array[:plan.teacher_split] for array in arrays)),
                'validation': split_counts(tuple(array[plan.teacher_split:] for array in arrays))}
        require(payload['schema'] == SCHEMA and payload['job'] == ['legacy', seed, TEACHER]
                and payload['reference_sha256'] == entry['reference_sha256'] == checksum(hashes[seed])
                and [row['exogenous_hash'] for row in payload['records']] == hashes[seed]
                and entry['audit']['true_dpp_frames'] == plan.teacher_frames
                and entry['audit']['online_updates'] == 0,
                f'teacher trajectory or label seals differ for {seed}')
        receipts.extend((entry['labels'], entry['trajectory']))
    require(teacher_isolation(hashes, fingerprints, plan.teacher_frames,
                              len(plan.seeds) * sum(HORIZONS.values())) == data['data_isolation'],
            'teacher overlap audit differs from sealed evidence')
    require(observed_counts == data['split_counts_by_base_seed']
            and data['pooled_counts'] == {
                split: {name: sum(counts[split][name] for counts in observed_counts.values())
                        for name in observed_counts[str(TEACHER_BASE_SEEDS[0])][split]}
                for split in ('train', 'validation')}, 'pooled split counts differ from sealed labels')
    require(data['training_lineage_sha256'] == checksum({
        'teachers': data['teachers'], 'pooled_counts': data['pooled_counts'], 'selection': data['selection'],
        'epochs': plan.epochs, 'batch_size': plan.batch, 'init_and_shuffle_seeds': list(plan.seeds)}),
        'offline training lineage differs from its data and hyperparameter binding')
    tensor_hashes = set()
    for seed in plan.seeds:
        model = data['models'][str(seed)]
        weight = model['weight']
        path = bound_weight(root, attempt, plan.stage, seed, weight)
        tensor_hashes.add(weight['tensor_sha256'])
        history = read_sealed(check_receipt(root, model['history'], path.with_suffix('.json')))
        require(history['schema'] == SCHEMA and history['binding'] == weight
                and model['best_epoch'] == history['details']['best_epoch']
                and weight['training_lineage_sha256'] == data['training_lineage_sha256'],
                f'checkpoint history lineage differs for seed {seed}')
        validate_ranking(seed, history['ranking'], history['details'], plan)
        expected = [{**row, 'best_epoch': history['details']['best_epoch'],
                     'history_sha256': model['history']['sha256'],
                     'checkpoint_tensor_sha256': weight['tensor_sha256']} for row in history['ranking']]
        require(expected == [row for row in data['ranking'] if row['init_seed'] == seed],
                f'ranking differs from checkpoint history for seed {seed}')
        receipts.extend((weight['file'], model['history']))
    require(len(tensor_hashes) == len(plan.seeds), 'fresh initialization seeds yielded duplicate checkpoints')
    return receipts


def case_reference(root, attempt, cases, value, seed, canonical, archive):
    key = step1.case_id(value, seed)
    actual = checksum(list(canonical))
    verify_reference(archive['references'][key], actual, key)
    require(key not in cases, f'duplicate reference case: {key}')
    seal = write_sealed(root, attempt / 'references' / 'legacy' / key / 'inputs.json',
                        {'V': value, 'seed': seed, 'reference_sha256': actual,
                         'frame_hashes': list(canonical), 'step1_receipt': archive['references'][key]['receipt']})
    cases[key] = {'reference_sha256': actual, 'receipt': seal,
                  'step1_reference_receipt': archive['references'][key]['receipt']}
    return actual


def quality_summary(checks):
    return {field: max((item[field] for item in checks if item.get(field) is not None), default=None)
            for field in ('max_true_dpp_abs_error', 'max_state_fraction_of_ulp_limit',
                          'max_error_fraction_of_roundoff_bound', 'max_error_fraction_of_mixed_limit')}


def report_text(plan, manifest, unified_stats, unified_pairs, profile, pareto, pareto_pairs):
    from analysis.run_scale_3x10_pretrained_dnn import table

    def num(value):
        return 'undefined' if value is None else f'{value:.5g}'

    def interval(row):
        return (f'{num(row["mean"])} [{num(row["ci95_low"])}, {num(row["ci95_high"])}]'
                if row['ci95_low'] is not None else num(row['mean']))

    def differences(rows, metrics, *, window=None, arm=None, value=None, pairs=None):
        return [(row['method_a'], row['method_b'], row['metric'], interval(row),
                 row['wins'], row['ties'], row['losses'], row['undefined_pairs'])
                for row in rows if row['metric'] in metrics and (window is None or row['window'] == window)
                and (arm is None or row['arm'] == arm) and (value is None or row['V'] == value)
                and (pairs is None or (row['method_a'], row['method_b']) in pairs)]

    offline = manifest['offline']
    audits = manifest['gates']
    profile_core = manifest['profile']['core']
    offline_recovery = manifest.get('offline_recovery')
    phase1_recovery = manifest.get('phase1', {}).get('recovery')
    phase1_count = audits['phase1_chunks']
    phase1_description = (f'Revalidated {phase1_count} sealed trajectories from formal attempt '
                          f'`{phase1_recovery["attempt"]}` with their original timing.'
                          if phase1_recovery else f'Sealed {phase1_count} fresh trajectories.')
    lines = [
        f'# Path B · Physical benchmark · {plan.stage}',
        '',
        f'Physical objective with Q_ref_phys = 12 Mbit, beta = 1 and baseline V = {BASE_V:g}. '
        f'The paired unit is the seed ({len(plan.seeds)} seed(s)). '
        'Intervals are pointwise 95% Student-t intervals from seed-level observations where defined.',
        '',
        '## Recovered legacy teacher fit' if offline_recovery else '## Fresh legacy teacher fit',
        '',
        *([f'The teacher and weights came from formal attempt `{offline_recovery["attempt"]}`.', '']
          if offline_recovery else []),
        f'Collected {offline["data_isolation"]["teacher_unique_frames"]} independent teacher frames '
        f'and compared their individual exogenous hashes with '
        f'{offline["data_isolation"]["evaluation_unique_frames"]} legacy and RF evaluation frames. '
        'The seed and frame intersections were empty. The cold LDA_trueDPP teacher used the original '
        'legacy preset, its collection pipeline’s interleaved coordinate proposals and fixed delta 0.5. '
        'The capture hook recorded the predecision input, committed action and offload mask. '
        'The collector performed zero optimizer updates.',
        '',
        f'The pooled split contained {offline["pooled_counts"]["train"]["frames"]} training frames '
        f'and {offline["pooled_counts"]["validation"]["frames"]} held-out frames. '
        f'Each seed fit used {plan.epochs} Adam epoch(s) with batch size {plan.batch}. '
        'Selection used pooled validation PR-AUC, then Top-5 precision, then earliest trained epoch.',
        '',
        *table(('Init seed', 'Held-out teacher', 'Best epoch', 'PR-AUC', 'ROC-AUC', 'Top-5 precision',
                'Top-5 recall'), [(row['init_seed'], row['validation_teacher_seed'] or 'Pooled',
                                   row['best_epoch'], num(row['average_precision']), num(row['roc_auc']),
                                   num(row['top5_precision']), num(row['top5_recall']))
                                  for row in offline['ranking']]),
        '## Phase 1 · Closed-loop benchmark at V = 0.3',
        '',
        f'{phase1_description} {audits["step1_exact_chunks"]} legacy trajectories matched Step1 over '
        f'{audits["step1_exact_frames"]} frames. Both legacy native agents started cold '
        'with sequential proposals and the Step1 online schedule. RF replay used the frozen '
        'SpaceAgent inputs and pass frames 34–107, inclusive, with native training disabled '
        'and the original interleaved native true-DPP proposals. Virtual-energy queues are averaged '
        'across the three BSs. Jain uses each BS’s total LEO route count in the window.',
        '',
    ]
    metrics = (step1.DELAY, step1.BACKLOG, step1.ENERGY)
    final_queue = 'bs_virtual_final_j'
    main_metrics = (*metrics, step1.VIRTUAL, final_queue, step1.JAIN)
    metric_titles = {**step1.METRICS, final_queue: 'Final mean BS virtual-energy queue (J)'}
    pair_headers = ('Method A', 'Method B', 'Metric', 'Mean A−B [95% CI]', 'Wins', 'Ties', 'Losses', 'Undefined')
    for arm, window in (('legacy', 'full512'), ('rf', 'pass_window')):
        by_metric = {(row['method'], row['metric']): row for row in unified_stats
                     if row['arm'] == arm and row['window'] == window and row['metric'] in main_metrics}
        lines.extend([
            f'### {arm} · {window}', '',
            *table(('Method', *(metric_titles[metric] for metric in main_metrics)),
                   [(method, *(interval(by_metric[method, metric]) for metric in main_metrics))
                    for method in METHODS]),
            *table(pair_headers, differences(unified_pairs, metrics, arm=arm, window=window,
                                             pairs=((B16, CLIMB), (B16, 'MTD'), (NATIVE, LINEAR)))),
        ])
    lines.extend([
        '## Phase 2 · Serial decision latency',
        '',
        f'The taskset child used CPU {profile_core["cpu"]} on package {profile_core["package"]}, '
        f'core {profile_core["core"]}, with online siblings {profile_core["online_siblings"]}. '
        f'All {len(profile)} methods matched their first {PROFILE_FRAMES} legacy frames from Phase 1. '
        'Affinity, sampled sibling occupancy, and before/after pinned GPU compute PID queries '
        'describe the observed conditions. The operating system can still schedule other work on the core. '
        'Timing covers synchronized decisions and excludes online training. '
        f'Each method contributes {PROFILE_FRAMES} serial frames at seed 42.',
        '',
        *table(('Method', 'Mean ms', 'P95 ms', 'At most 150 ms', 'Rate'),
               [(row['method'], num(row['decision_mean_ms']), num(row['decision_p95_ms']),
                 f'{row["decision_le_150_ms_count"]}/{row["frames"]}',
                 f'{row["decision_le_150_ms_rate"]:.1%}') for row in profile]),
        '## Phase 3 · Legacy V ablation',
        '',
        f'Sealed {audits["phase3_chunks"]} fresh b16 chunks across {audits["canonical_cases"]} '
        f'V/seed cases. The {audits["b16_exact_chunks"]} V = 0.3 b16 true-DPP reruns matched '
        f'Phase 1 over {audits["b16_exact_frames"]} frames. '
        'The two b16 variants use the same seed-matched actor, candidate budget and decoder. '
        'The seven-method CSVs include the five sealed Step1 baselines. '
        'A zero total LEO count leaves Jain undefined. Undefined pairs are counted separately. '
        'The tradeoff plots mark the sampled per-method frontiers and the 180 J threshold.',
        '',
        'The tables give mean paired differences (A−B) at each V. The '
        '[five-metric paired CSV](v_pareto_pair_differences.csv) includes per-seed differences, '
        'pointwise intervals, and win, tie, loss and undefined counts for both windows.',
        '',
    ])
    for window in legacy_windows(plan.legacy_frames):
        means = {(row['V'], row['method_a'], row['method_b'], row['metric']): row['mean']
                 for row in pareto_pairs if row['window'] == window}
        lines.extend([
            f'### {window}', '',
            *table(('V', 'Contrast (A−B)', 'Delay (s/task)', 'Backlog (Mbit)', 'Energy (J/station/frame)',
                    'Virtual queue (J)', 'Jain'),
                   [(f'{value:g}', f'{left} − {right}', *(num(means[value, left, right, metric])
                                                         for metric in step1.METRICS))
                    for value in plan.values for left, right in DPP_PAIRS]),
            f'#### Paired differences at V = {BASE_V:g}', '',
            *table(pair_headers, differences(pareto_pairs, step1.METRICS, window=window, value=BASE_V)),
            *table(('Method', 'V with lowest sampled mean delay', 'Delay (s/task)', 'Energy (J/station/frame)'),
                   [(method, best['V'], num(best['mean']), num(next(
                       row['mean'] for row in pareto if row['window'] == window
                       and row['method'] == method and row['V'] == best['V'] and row['metric'] == step1.ENERGY)))
                    for method in (LINEAR, NATIVE, B16_LINEAR, B16)
                    for best in [min((row for row in pareto if row['window'] == window
                                      and row['method'] == method and row['metric'] == step1.DELAY),
                                     key=lambda row: (row['mean'], row['V']))]]),
        ])
    lines.extend([
        '## Integrity',
        '',
        f'Verified the accepted Step1 manifest, {len(manifest["step1"]["chunks"])} chunk receipts '
        f'and {len(manifest["step1"]["references"])} canonical reference receipts. '
        f'The largest replayed true-DPP absolute error was {num(audits["max_true_dpp_abs_error"])}. '
        'Accepted trajectories passed the state ULP and operation roundoff checks. '
        'Physical excess and rounding correction were zero. Frozen evaluated actors were '
        'bound to the exact fresh per-seed file and initial and final tensor SHA-256.',
        '',
    ])
    if plan.stage == 'smoke':
        lines.extend(['Smoke used shortened legacy and RF trajectories and a one-epoch fresh actor fit. '
                      'Its artifacts and checkpoint names are isolated under the smoke stage.', ''])
    return '\n'.join(lines)


def publish(root, attempt, plan, manifest, unified, unified_pairs, profile, pareto, pareto_pairs, verify,
            *, offline_attempt=None):
    from analysis.run_solver_objective_audit import atomic_bytes, atomic_json, write_csv

    staging = attempt / 'publication'
    tables = {'offline_ranking.csv': manifest['offline']['ranking'], 'unified_summary.csv': unified,
              'unified_pair_differences.csv': unified_pairs, 'latency_serial_profile.csv': profile,
              'v_pareto_summary.csv': pareto, 'v_pareto_pair_differences.csv': pareto_pairs}
    for name, rows in tables.items():
        write_csv(target(root, staging / name), rows)
    report = report_text(plan, manifest, unified, unified_pairs, profile, pareto, pareto_pairs)
    atomic_bytes(target(root, staging / 'report.md'), report.encode('utf-8'))
    figures = []
    for window in legacy_windows(plan.legacy_frames):
        for name in figure_names(window):
            target(root, staging / name)
        figures.extend(plot_pareto(staging, pareto, window, plan))
    sources = {name: file_receipt(root, staging / name) for name in (*tables, 'report.md', *figures)}
    for seed in plan.seeds:
        model = manifest['offline']['models'][str(seed)]['weight']
        path = bound_weight(root, offline_attempt or attempt, plan.stage, seed, model)
        sources[f'checkpoints/{path.name}'] = model['file']

    verify()
    artifacts = {}
    for name, source in sources.items():
        path = target(root, root / name)
        candidate = check_receipt(root, source)
        atomic_bytes(path, candidate.read_bytes())
        receipt = file_receipt(root, path)
        require((receipt['sha256'], receipt['bytes']) == (source['sha256'], source['bytes']),
                f'published artifact differs from its staged source: {name}')
        artifacts[name] = receipt
    for receipt in artifacts.values():
        check_receipt(root, receipt)
    manifest['artifacts'] = artifacts
    manifest['status'] = 'complete' if plan.stage == 'run' else 'smoke_complete'
    atomic_json(target(root, root / 'manifest.json'), manifest)


def source_snapshot():
    paths = step1.source_snapshot()
    for path in (SOURCE / 'tests' / 'test_v2_physical_step2.py', SOURCE / 'collect_calibration.py'):
        if path.is_file():
            receipt = file_receipt(SOURCE, path)
            paths[receipt['path']] = receipt['sha256']
    return paths


def identity_fields(project, root, plan, specs, archive, software):
    from utils.objective import objective_coefficients

    methods = {}
    for arm in HORIZONS:
        cfg = specs[arm, plan.seeds[0]]['cfg']
        methods[arm] = {}
        for method in (*METHODS, *((B16_LINEAR,) if arm == 'legacy' else ())):
            if method in TOPK:
                methods[arm][method] = {
                    'budget': TOPK[method], 'k_fixed': 5, 'strict_raw_caps': True,
                    'objective': 'linear' if method == B16_LINEAR else 'true_dpp',
                    'fallback': False, 'online_training': False,
                    'seed_matched_new_weights': method in ACTOR_METHODS,
                    'device': 'cuda:0' if method in ACTOR_METHODS else 'cpu',
                }
            else:
                policy, order = native_policy(cfg, method, arm)
                methods[arm][method] = {'config': vars(policy), 'coordinate_proposal_order': order}
    return {
        'schema': SCHEMA, 'stage': plan.stage, 'source_root': str(SOURCE),
        'project_root': str(project), 'output_root': str(root), 'software': software,
        'math_env': {name: os.environ[name] for name in step1.MATH_ENV},
        'torch_intraop_threads': 1, 'torch_interop_threads': 1, 'workers': plan.workers,
        'plan': vars(plan), 'phase1_jobs': plan.unified_jobs, 'phase3_jobs': plan.ablation_jobs,
        'step1_identity': archive['identity_sha256'], 'step1_manifest': archive['manifest'],
        'coefficients_by_V': {f'{v:g}': objective_coefficients(step1.case_config(v, 512))
                              for v in plan.values},
        'legacy_config': vars(specs['legacy', plan.seeds[0]]['cfg']),
        'rf_config': vars(specs['rf', plan.seeds[0]]['cfg']),
        'methods': methods,
        'rf_pass': {'mask_inclusive_bounds': [34, 107], 'reference_relay_power_W': 10.0,
                    'timestamp_rule': 'frozen SpaceAgent epoch plus frame times tau'},
        'profile_recipe': {'seed': 42, 'frames': PROFILE_FRAMES, 'phases_concurrent': False,
                           'taskset_logical_cpus': 1, 'decision_threshold_ms': 150},
    }


def evaluation_document(fingerprints, rf_binding):
    return {'references': [{'arm': arm, 'seed': seed, 'frame_hashes': list(hashes),
                            'reference_sha256': checksum(list(hashes))}
                           for (arm, seed), hashes in fingerprints.items()],
            'frozen_rf': rf_binding}


def write_identity(root, path, fields, weights):
    identity = {**fields, 'weights': {str(seed): binding for seed, binding in weights.items()}}
    receipt = write_sealed(root, path, identity)
    return receipt, checksum(read_sealed(path))


def read_prior_identity(path, plan):
    identity = read_json(path)
    stored = identity.pop('checksum', None)
    weights = identity['weights']
    require_product(weights, map(str, plan.seeds), 'prior identity checkpoint seeds')
    # The former writer hashed seed keys in numeric order before emitting them as JSON strings.
    legacy = {**identity, 'weights': {seed: weights[str(seed)] for seed in plan.seeds}}
    require(is_sha(stored) and checksum(legacy) == stored and checksum(identity) != stored,
            f'prior identity legacy seal failed: {path}')
    return identity, stored


def prior_child_response(root, attempt, phase, details):
    request_path = attempt / f'{phase}.request.json'
    request = file_receipt(root, request_path)
    require(json_bytes(read_sealed(request_path)) == json_bytes({'phase': phase, 'stage': 'run', **details}),
            f'prior {phase} request differs from expected inputs')
    response_path = attempt / f'{phase}.response.json'
    response = file_receipt(root, response_path)
    payload = read_sealed(response_path)
    require(payload['request'] == request, f'prior {phase} response has wrong request binding')
    return payload['data'], request, response


def check_prior_science(identity, fields, sources):
    for name, value in fields.items():
        require(json_bytes(identity.get(name)) == json_bytes(value), f'prior identity differs at {name}')
    previous_sources = identity['source_sha256']
    require(RECOVERY_SOURCE_FILES <= previous_sources.keys() and RECOVERY_SOURCE_FILES <= sources.keys()
            and all(map(is_sha, (*previous_sources.values(), *sources.values())))
            and {k: v for k, v in previous_sources.items() if k not in RECOVERY_SOURCE_FILES}
            == {k: v for k, v in sources.items() if k not in RECOVERY_SOURCE_FILES},
            'prior source hashes differ outside the Step2 orchestrator and test')


def check_prior_evaluation(root, prior, identity, status, expected):
    evaluation = identity['evaluation_references']
    require(evaluation == status['evaluation_reference'], 'prior evaluation receipt differs from status')
    eval_path = check_receipt(root, evaluation, prior / 'evaluation_references.json')
    require(json_bytes(read_sealed(eval_path)) == json_bytes(expected),
            'prior independent evaluation references or frozen RF inputs differ')
    return evaluation


def prior_gate_receipts(root, prior, identity, gate):
    from analysis.run_scale_3x10_true_dpp import GPU_UUID

    old_gate, request, response = prior_child_response(root, prior, 'gate', {})
    log = old_gate['gate_receipt']
    gate_path = check_receipt(root, log, prior / 'formal_gpu_gate.log')
    require(old_gate == identity['host_gpu']
            and old_gate['gate'] == {'path': str(gate_path), 'sha256': log['sha256'], 'status': 'PASS'}
            and f'Formal GPU gate: PASS - {GPU_UUID} is healthy and mapped exclusively as cuda:0'
            in gate_path.read_text(encoding='utf-8').splitlines()
            and old_gate['hardware'] == gate['hardware']
            and old_gate['pin_environment'] == gate['pin_environment']
            and old_gate['pin_environment']['LDA_EXPECTED_GPU_UUID']
            == old_gate['pin_environment']['CUDA_VISIBLE_DEVICES'] == GPU_UUID
            and old_gate['hardware']['name'] == 'NVIDIA GeForce RTX 4090'
            and old_gate['hardware']['uuid'].removeprefix('GPU-') == GPU_UUID.removeprefix('GPU-'),
            'prior GPU gate or RTX 4090 provenance differs')
    return {'gate_request': request, 'gate_response': response, 'gate_log': log}


def recover_offline(root, identifier, plan, fields, sources, gate, fingerprints, rf_binding):
    require(plan == plan_for('run') and root == Path(fields['project_root']) / OUTPUT_RELATIVE
            and fields['output_root'] == str(root), 'offline recovery requires the formal Step2 attempts root')
    prior = attempt_directory(root, identifier)
    status_path, identity_path = prior / 'status.json', prior / 'identity.json'
    receipts = {'status': file_receipt(root, status_path), 'identity': file_receipt(root, identity_path)}
    status = read_json(status_path)
    require((status['attempt'], status['stage'], status['status'], status['phase'], status['error'])
            == (identifier, 'run', 'failed', 'offline_teacher_and_fit',
                repr(ValueError(f'seal failed: {identity_path}')))
            and not any((prior / phase).exists() or (prior / phase).is_symlink()
                        for phase in ('phase1', 'phase2', 'phase3')),
            'prior attempt did not stop at the offline identity seal before Phase 1')
    identity, stored = read_prior_identity(identity_path, plan)
    require(identity['attempt'] == identifier, 'prior identity has wrong attempt binding')
    check_prior_science(identity, fields, sources)

    require_product(fingerprints, ((arm, seed) for arm in HORIZONS for seed in plan.seeds),
                    'formal recovery evaluation episodes')
    require(all(len(hashes) == HORIZONS[arm] for (arm, _), hashes in fingerprints.items()),
            'formal recovery evaluation frame count differs')
    expected = evaluation_document(fingerprints, rf_binding)
    receipts['evaluation_references'] = check_prior_evaluation(root, prior, identity, status, expected)
    receipts.update(prior_gate_receipts(root, prior, identity, gate))

    offline, receipts['offline_request'], receipts['offline_response'] = prior_child_response(
        root, prior, 'offline', {'gate': receipts['gate_log'], 'evaluation': expected['references']})
    require(identity['offline_result'] == receipts['offline_response']
            and identity['training_lineage_sha256'] == offline['training_lineage_sha256']
            and identity['weights'] == {key: model['weight'] for key, model in offline['models'].items()},
            'prior offline response, lineage or weights differ from the sealed identity')
    artifacts = validate_offline(root, prior, plan, offline, fingerprints)
    for receipt in receipts.values():
        check_receipt(root, receipt)
    recovery = {'attempt': identifier, 'identity_sha256': stored, 'receipts': receipts,
                'reason': 'Phase 0 completed before the legacy numeric weight keys broke the identity seal',
                'weights': identity['weights']}
    return offline, recovery, artifacts


def check_phase1_inventory(prior, plan):
    for path in prior.iterdir():
        later = (path.name.startswith(('phase2', 'phase3', 'profile'))
                 or path.name in ('references', 'publication', 'manifest.json'))
        require(not later or path.name == 'profile_core_before.json',
                f'prior attempt has Phase 2 or later evidence: {path}')
    paths = {job: chunk_path(prior, 'phase1', job, BASE_V) for job in plan.unified_jobs}
    expected = {path for chunk in paths.values() for path in (chunk, chunk.with_suffix('.audit.json'))}
    require_product((path for path in (prior / 'phase1').rglob('*')
                     if path.is_symlink() or not path.is_dir()), expected, 'archived Phase 1 receipt files')
    return paths


def recover_phase1(root, identifier, plan, fields, current, weights, evaluation):
    offline = current['offline_recovery']
    require(plan == plan_for('run') and (identifier, offline['attempt']) == PHASE1_RECOVERY_PAIR
            and root == Path(fields['project_root']) / OUTPUT_RELATIVE
            and fields['output_root'] == str(root), 'Phase 1 recovery requires the approved formal attempt pair')
    prior = attempt_directory(root, identifier)
    require(prior.name != current['attempt'], 'Phase 1 recovery must use a new attempt')
    pinned = {name: file_receipt(root, prior / name) for name in PHASE1_ARCHIVE_SHA256}
    for name, receipt in pinned.items():
        require(receipt['sha256'] == PHASE1_ARCHIVE_SHA256[name], f'archived Phase 1 receipt changed: {name}')
    status = read_json(prior / 'status.json')
    require((status['attempt'], status['stage'], status['status'], status['phase'], status['prior_attempt'])
            == (identifier, 'run', 'failed', 'phase2_serial_profile', offline['attempt'])
            and (status['expected'], status['sealed'], status['sealed_phase1']) == (90, 90, 90)
            and status['error'].startswith('ValueError("profile physical core was busy:'),
            'prior Phase 1 attempt did not stop at the pre-profile quiet-core gate after all 90 seals')
    before = read_sealed(prior / 'profile_core_before.json')
    core = before['core']
    require(core['quiet_threshold'] == PROFILE_QUIET_THRESHOLD, 'prior quiet-core threshold differs')
    validate_cpu_sample(core['selection_occupancy'], core)
    check_quiet(core['selection_occupancy'], core)
    validate_cpu_sample(before['before_child'], core)
    # Reconstruct the telemetry dict as it appeared before JSON sorted its keys.
    sample = {str(cpu): cpu_occupancy(before['before_child'][str(cpu)]['ticks'], cpu)
              for cpu in core['online_siblings']}
    try:
        check_quiet(sample, core)
    except CoreContention as error:
        require(status['error'] == repr(ValueError(str(error))), 'prior busy-core status differs from its sample')
    else:
        raise ValueError('prior profile sample does not show CPU contention')

    identity = read_sealed(prior / 'identity.json')
    require(identity['attempt'] == identifier, 'prior Phase 1 identity has wrong attempt binding')
    check_prior_science(identity, fields, current['source_sha256'])
    require(identity['offline_recovery'] == offline
            and identity['offline_result'] == current['offline_result']
            and identity['training_lineage_sha256'] == current['training_lineage_sha256']
            and identity['weights'] == offline['weights'] == {str(seed): weight for seed, weight in weights.items()},
            'prior Phase 1 offline lineage or weight bindings differ')
    require(identity['worker_affinity'] == current['worker_affinity'], 'prior Phase 1 worker affinity differs')
    receipts = {'identity': pinned['identity.json'], 'status': pinned['status.json'],
                'profile_core_before': pinned['profile_core_before.json'],
                'evaluation_references': check_prior_evaluation(root, prior, identity, status, evaluation),
                **prior_gate_receipts(root, prior, identity, current['host_gpu'])}
    require(receipts['gate_response'] == pinned['gate.response.json'], 'archived Phase 1 gate response changed')
    paths = check_phase1_inventory(prior, plan)
    bundles = {}
    for job, path in paths.items():
        audit_path = path.with_suffix('.audit.json')
        audit = file_receipt(root, audit_path)
        relative = str(audit_path.relative_to(prior))
        require(relative not in pinned or audit == pinned[relative], f'archived Phase 1 audit changed: {job}')
        chunk = read_sealed(audit_path)['chunk']
        bundles[job] = {'chunk': chunk, 'audit': audit}
    provenance = {'attempt': identifier, 'identity_sha256': checksum(identity), 'receipts': receipts,
                  'source_head': identity['source_head'], 'source_root': identity['source_root'],
                  'source_sha256': identity['source_sha256'], 'worker_affinity': identity['worker_affinity'],
                  'weights': identity['weights'], 'training_lineage_sha256': identity['training_lineage_sha256'],
                  'chunk_receipts_sha256': checksum([{'job': job, **bundle} for job, bundle in bundles.items()]),
                  'stopped_at': status['phase'], 'failure': status['error']}
    return prior, bundles, provenance


def run_attempt(project, root, attempt, plan, *, resume_offline=None, resume_phase1=None):
    import matplotlib
    from analysis.run_scale_3x10_true_dpp import physical_cores
    from analysis.run_solver_objective_audit import atomic_json, software_identity

    status = {'stage': plan.stage, 'status': 'running', 'attempt': attempt.name}
    status_path = attempt / 'status.json'

    def progress(phase, **fields):
        status.update(phase=phase, **fields)
        atomic_json(target(root, status_path), status)
        print(f'{phase}: {fields or "started"}', flush=True)

    try:
        progress('host_gpu_gate')
        gate, gate_seal, gate_request = launch_child(root, attempt, plan, 'gate', {})
        file_gate = check_receipt(root, gate['gate_receipt'], attempt / 'formal_gpu_gate.log')
        require(gate['gate_receipt']['sha256'] == gate['gate']['sha256']
                and gate['gate']['status'] == 'PASS', 'host GPU gate receipt mismatch')
        os.environ.update(gate['pin_environment'])
        os.environ['LDA_GPU_GATE_LOG'] = str(file_gate)
        configure_threads()
        sources = source_snapshot()
        cores = physical_cores()
        require(len(cores) >= plan.workers, f'{plan.workers} distinct physical worker cores required')
        progress('step1_archive_and_frozen_inputs')
        archive_root, archive, pareto_obs, replay = audit_step1(project, plan, sources)
        specs, fingerprints, rf_binding = prepare_specs(project, sources, plan)
        evaluation = evaluation_document(fingerprints, rf_binding)
        refs_path = attempt / 'evaluation_references.json'
        eval_receipt = write_sealed(root, refs_path, evaluation)
        fields = identity_fields(project, root, plan, specs, archive,
                                 {**software_identity(), 'matplotlib': matplotlib.__version__})
        offline_attempt, recovery = attempt, None
        if resume_offline is None:
            progress('offline_teacher_and_fit', evaluation_reference=eval_receipt)
            offline, offline_seal, offline_request = launch_child(root, attempt, plan, 'offline', {
                'gate': gate['gate_receipt'], 'evaluation': evaluation['references']})
            offline_receipts = validate_offline(root, attempt, plan, offline, fingerprints)
        else:
            progress('offline_recovery', evaluation_reference=eval_receipt, prior_attempt=resume_offline)
            offline, recovery, offline_receipts = recover_offline(
                root, resume_offline, plan, fields, sources, gate, fingerprints, rf_binding)
            offline_attempt = root / 'attempts' / recovery['attempt']
            offline_seal = recovery['receipts']['offline_response']
            offline_request = recovery['receipts']['offline_request']
            offline_receipts.extend(receipt for key, receipt in recovery['receipts'].items()
                                    if key not in ('offline_response', 'offline_request'))
        weights = {seed: offline['models'][str(seed)]['weight'] for seed in plan.seeds}
        identity = {
            **fields, 'attempt': attempt.name, 'source_sha256': sources,
            'source_head': subprocess.run(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'],
                                          capture_output=True, text=True, check=False).stdout.strip() or None,
            'host_gpu': gate, 'worker_affinity': cores[:plan.workers],
            'evaluation_references': eval_receipt, 'offline_result': offline_seal,
            'training_lineage_sha256': offline['training_lineage_sha256'],
        }
        if recovery is not None:
            identity['offline_recovery'] = recovery
        phase1_attempt, phase1_recovery = attempt, None
        if resume_phase1 is not None:
            progress('phase1_recovery', phase1_prior_attempt=resume_phase1)
            phase1_attempt, phase1, phase1_recovery = recover_phase1(
                root, resume_phase1, plan, fields, identity, weights, evaluation)
            identity['phase1_recovery'] = phase1_recovery
        identity_path = attempt / 'identity.json'
        identity_receipt, identifier = write_identity(root, identity_path, identity, weights)
        phase1_identity = phase1_recovery['identity_sha256'] if phase1_recovery else identifier
        phase1_tasks = {}
        for job in plan.unified_jobs:
            arm, seed, method = job
            full = fingerprints[arm, seed]
            reference = checksum(list(full))
            if arm == 'legacy':
                verify_reference(archive['references'][step1.case_id(BASE_V, seed)],
                                 reference, step1.case_id(BASE_V, seed))
            frames = plan.legacy_frames if arm == 'legacy' else plan.rf_frames
            phase1_tasks[job] = (
                root, attempt, plan.stage, identifier, 'phase1', job, BASE_V,
                prefix_spec(specs[arm, seed], frames), full[:frames], reference,
                weights[seed] if method in ACTOR_METHODS else None, offline_attempt)
        if phase1_recovery is None:
            progress('phase1_trajectories', expected=len(phase1_tasks))
            phase1 = run_pool(phase1_tasks, cores, plan, 'phase1')
        require_product(phase1, phase1_tasks, 'Phase 1 chunk receipts')
        progress('phase1_scientific_parity', expected=len(phase1_tasks), sealed=len(phase1))
        phase1_audits, exact1, unified_obs, cold_by_seed = [], [], {}, {}
        for job, receipt in phase1.items():
            arm, seed, method = job
            spec, hashes, reference, weight = phase1_tasks[job][-5:-1]
            rows, elapsed, checks = load_chunk(root, phase1_attempt, phase1_identity, 'phase1', job, BASE_V,
                                               reference, hashes, weight, receipt)
            if phase1_recovery is not None:
                accepted = validate_trajectory(job, BASE_V, spec, rows, hashes, weight)
                require(json_bytes(accepted) == json_bytes(checks), f'archived Phase 1 audit differs: {job}')
            if arm == 'legacy' and method in step1.METHODS:
                archive_job = BASE_V, seed, method
                item = replay[seed, method]
                prior = archive_chunk(archive_root, archive_root / archive['attempt'],
                                      archive['identity_sha256'], archive_job, item, reference)
                frames = compare_frames(job, rows, prior[:len(hashes)], frames=len(hashes))
                exact1.append({'job': job, 'frames': frames, 'step1_receipt': item['receipt']})
            if method in (LINEAR, NATIVE):
                initial = checks['initial_parameter_sha256']
                require(initial == cold_by_seed.setdefault(seed, initial),
                        f'native cold seed parameter hash differs across methods or arms: {job}')
            unified_obs[job] = unified_measure(job, rows)
            phase1_audits.append({'job': job, **receipt, 'checks': checks, 'reference_sha256': reference,
                                  'elapsed_seconds': elapsed, 'metrics': unified_obs[job]})
        require_product((item['job'] for item in exact1),
                        (('legacy', seed, method) for seed in plan.seeds for method in step1.METHODS),
                        'Step1 scientific parity')
        unified, unified_pairs = unified_statistics(unified_obs, plan)

        progress('phase2_serial_profile', sealed_phase1=len(phase1))
        with acquire_profile_core(root, attempt, progress) as (core, before_core, profile_before, rejected):
            progress('phase2_serial_profile', profile_cpu=core['cpu'])
            request = {'identity_sha256': identifier, 'core': core, 'weight': weights[42],
                       'reference_sha256': checksum(list(fingerprints['legacy', 42])),
                       'hashes': list(fingerprints['legacy', 42][:PROFILE_FRAMES]),
                       'phase1_hashes': list(fingerprints['legacy', 42][:plan.legacy_frames])}
            profile_data, profile_seal, profile_request = launch_child(
                root, attempt, plan, 'profile', request, cpu=core['cpu'])
            after_core = sample_core(core)
        check_receipt(root, profile_before, attempt / 'profile_core_before.json')
        profile_evidence = write_sealed(root, attempt / 'profile_core_occupancy.json',
                                        {'core': core, 'before_child': before_core, 'after_child': after_core})
        profile = validate_profile(root, attempt, plan, identifier, request, profile_data,
                                   phase1, before_core, after_core, phase1_attempt=phase1_attempt,
                                   phase1_identity=phase1_identity)

        progress('phase3_v_ablation', expected=len(plan.ablation_jobs))
        phase3_tasks, cases = {}, {}
        for value, seed in dict.fromkeys(job[:2] for job in plan.ablation_jobs):
            cfg = step1.case_config(value, plan.legacy_frames)
            canonical, hashes, workload, tape = step1.prepare_case(cfg, seed, plan.legacy_frames)
            require(canonical == list(fingerprints['legacy', seed]),
                    f'exogenous reference differs by V: {step1.case_id(value, seed)}')
            reference = case_reference(root, attempt, cases, value, seed, canonical, archive)
            spec = {'cfg': cfg, 'workloads': workload, 'legacy_tape': tape, 'pass_mask': None}
            for method in (B16, B16_LINEAR):
                phase3_tasks[value, seed, method] = (
                    root, attempt, plan.stage, identifier, 'phase3', ('legacy', seed, method), value,
                    spec, hashes, reference, weights[seed], offline_attempt)
        require_product(cases, (step1.case_id(value, seed) for value in plan.values for seed in plan.seeds),
                        'canonical reference cases')
        require_product(phase3_tasks, plan.ablation_jobs, 'fresh Phase3 jobs')
        phase3 = run_pool(phase3_tasks, cores, plan, 'phase3')
        progress('phase3_scientific_parity', sealed=len(phase3))
        phase3_audits, exact3 = [], []
        for key, receipt in phase3.items():
            value, seed, method = key
            _, _, _, _, _, job, _, _, hashes, reference, weight, _ = phase3_tasks[key]
            rows, _, checks = load_chunk(root, attempt, identifier, 'phase3', job, value,
                                         reference, hashes, weight, receipt)
            phase3_audits.append({'job': key, **receipt, 'checks': checks})
            require(key not in pareto_obs, f'fresh method would overwrite a Step1 observation: {key}')
            pareto_obs[key] = pareto_measure(rows, plan.workers)
            if value == BASE_V and method == B16:
                prior, _, _ = load_chunk(root, phase1_attempt, phase1_identity, 'phase1', job, value,
                                         reference, hashes, weight, phase1[job])
                exact3.append({'job': key, 'frames': compare_frames(job, rows, prior, frames=len(hashes)),
                               'phase1_receipt': phase1[job]['chunk'], 'phase1_identity_sha256': phase1_identity})
        require_product((tuple(row['job']) for row in exact3),
                        ((BASE_V, seed, B16) for seed in plan.seeds), 'fresh b16 exact parity')
        pareto, pareto_pairs = pareto_statistics(pareto_obs, plan)
        if plan.stage == 'run':
            require((len(phase1), len(phase3), len(exact1), len(exact3), len(cases),
                     len(profile), len(pareto), len(pareto_pairs))
                    == (90, 70, 25, 5, 35, 9, 490, 140), 'formal product count mismatch')
        audits = [entry['checks'] for entry in (*phase1_audits, *phase3_audits)]
        audits.extend(entry['audit'] for entry in offline['teachers'].values())
        # Include the serial witness checks in the same integrity summary.
        for method in METHODS:
            bundle = profile_data['receipts'][method]
            audits.append(read_sealed(check_receipt(root, bundle['audit']))['checks'])
        bound_receipts = (
            gate_seal, gate_request, gate['gate_receipt'], eval_receipt, identity_receipt,
            offline_seal, offline_request, profile_seal, profile_request, profile_before, profile_evidence,
            *offline_receipts, *rejected,
            *(phase1_recovery['receipts'].values() if phase1_recovery else ()),
            *(row['receipt'] for row in cases.values()),
            *(item for bundle in (*phase1.values(), *phase3.values(), *profile_data['receipts'].values())
              for item in bundle.values()))
        manifest = {
            'schema': SCHEMA, 'attempt': str(attempt.relative_to(root)), 'identity_sha256': identifier,
            'identity': read_sealed(identity_path), 'identity_receipt': identity_receipt,
            'step1': archive, 'rf_frozen_protocol': rf_binding, 'offline': offline,
            'phase1': {'attempt': str(phase1_attempt.relative_to(root)), 'identity_sha256': phase1_identity,
                       'chunks': phase1_audits, 'exact_step1_matches': exact1},
            'profile': {**profile_data, 'core_observations': profile_evidence, 'rows': profile,
                        'before_profile_receipt': profile_before, 'rejected_acquisition_samples': rejected},
            'phase3': {'chunks': phase3_audits, 'references': cases, 'exact_v03_matches': exact3},
            'bound_receipts': bound_receipts,
            'gates': {
                'phase1_chunks': len(phase1), 'phase3_chunks': len(phase3), 'canonical_cases': len(cases),
                'step1_exact_chunks': len(exact1), 'step1_exact_frames': sum(entry['frames'] for entry in exact1),
                'b16_exact_chunks': len(exact3), 'b16_exact_frames': sum(entry['frames'] for entry in exact3),
                'true_dpp_frames': sum(entry['true_dpp_frames'] for entry in audits),
                'validated_frames': sum(entry['frames'] for entry in audits),
                'zero_physical_excess': all(not any(entry['max_raw_excess'].values()) for entry in audits),
                **quality_summary(audits),
            },
        }
        if recovery is not None:
            manifest['offline_recovery'] = recovery
        if phase1_recovery is not None:
            manifest['phase1']['recovery'] = phase1_recovery
        require(manifest['gates']['zero_physical_excess'], 'nonzero raw physical excess')

        def verify_before_publish():
            for receipt in bound_receipts:
                check_receipt(root, receipt)
            if phase1_recovery is not None:
                check_phase1_inventory(phase1_attempt, plan)
            recheck_archive(archive_root, archive)
            recheck_rf(rf_binding)
            require(source_snapshot() == sources, 'candidate or protected sources changed during run')

        progress('publication', gates=manifest['gates'])
        publish(root, attempt, plan, manifest, unified, unified_pairs, profile, pareto, pareto_pairs,
                verify_before_publish, offline_attempt=offline_attempt)
    except BaseException as error:
        status.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        if isinstance(error, ParityError):
            status['parity_failure'] = error.evidence
        atomic_json(target(root, status_path), status)
        raise
    status.update(status=manifest['status'], phase='complete')
    atomic_json(target(root, status_path), status)
    print(f'{manifest["status"]}: {root / "manifest.json"}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('smoke', 'run'), required=True)
    parser.add_argument('--project-root', type=Path, required=True,
                        help='canonical live project directory with frozen RF assets and Step1 archive')
    parser.add_argument('--resume-offline', metavar='PRIOR_ATTEMPT',
                        help='recover Phase 0 from a prior formal attempt UUID after the legacy identity seal failure')
    parser.add_argument('--resume-phase1', metavar='PRIOR_ATTEMPT',
                        help='reuse all 90 Phase 1 chunks from the approved formal attempt with --resume-offline')
    parser.add_argument('--child', choices=('gate', 'offline', 'profile'), help=argparse.SUPPRESS)
    parser.add_argument('--attempt', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    project, experiment, root = stage_output(args.stage, args.project_root)
    plan = plan_for(args.stage)
    require(Path.cwd().resolve() == project, f'run with the live project as cwd: {project}')
    if args.resume_phase1 is not None:
        require(args.stage == 'run' and not args.child and args.attempt is None,
                '--resume-phase1 is only valid for a top-level formal run')
        require((args.resume_phase1, args.resume_offline) == PHASE1_RECOVERY_PAIR,
                '--resume-phase1 requires the approved formal attempt pair with --resume-offline')
        attempt_directory(root, args.resume_phase1)
    if args.resume_offline is not None:
        require(args.stage == 'run' and not args.child and args.attempt is None,
                '--resume-offline is only valid for a top-level formal run')
        attempt_directory(root, args.resume_offline)
    # Set these before importing NumPy, Torch, or any of the benchmark helpers.
    os.environ.update(step1.MATH_ENV)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    if args.child:
        attempt = attempt_directory(root, args.attempt)
        require((attempt / 'status.json').is_file(), 'internal child requires an initialized attempt')
        enter_child(root, attempt, plan, args.child)
        return
    require(args.attempt is None, '--attempt is internal to the benchmark')
    from analysis.run_solver_objective_audit import OutputLock

    experiment.mkdir(exist_ok=True, parents=True)
    target(experiment, experiment / '.solver-objective-audit.lock')
    with OutputLock(experiment):
        root.mkdir(exist_ok=True)
        require(not target(root, root / 'manifest.json').exists(),
                f'stage has already been published: {root / "manifest.json"}')
        attempt = target(root, root / 'attempts' / uuid4().hex)
        attempt.mkdir()
        target(root, attempt / 'status.json')
        # Keep the Matplotlib font cache inside this attempt.
        mpl = target(root, attempt / 'mpl_cache' / '.cache')
        os.environ['MPLCONFIGDIR'] = str(mpl.parent)
        print(f'Attempt evidence: {attempt}', flush=True)
        run_attempt(project, root, attempt, plan, resume_offline=args.resume_offline, resume_phase1=args.resume_phase1)


if __name__ == '__main__':
    main()
