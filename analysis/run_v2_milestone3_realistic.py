"""Path B M3 orchestration. Run from the live data root with the isolated source on PYTHONPATH."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
import fcntl
import hashlib
from importlib import import_module
from itertools import count
import json
import math
import os
from pathlib import Path
import re
import resource
from statistics import fmean
import subprocess
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4


SOURCE = Path(__file__).resolve().parents[1]
SCHEMA = 'v2-physical-milestone3-v1'
BASELINE = '140ba9a66beda0b4317ea76279f6a0c13b4bdac6'
ORIGIN = '01a24508-1968-7953-898b-876762a507b0'
GPU_UUID = 'GPU-9bd37703-4d1f-1565-6e12-6630229223e5'
STEP2_SHA = '5748f2a96e9f213cf281e31dd4baf8f3e6a9ba60dc09d8a0fd83090ee0ad88b0'
M2_SHA = 'a5cf748d42e0dfbad7264620261ada4b191de93393241b038a3e1f0499fe9edf'
OUTPUT_RELATIVE = Path('results/v2_physical_scaling_20261205/milestone3_realistic_5seed')
SEEDS = (42, 123, 456, 789, 1000)
HORIZONS = {'S1': 512, 'S2': 512, 'S3': 128}
PASS_WINDOW = (34, 108)
PHASES = ((0, 128, (0,)), (128, 256, (1,)), (256, 384, (2,)), (384, 512, (0, 1)))
PROFILE_RANGE = (64, 96)
LATENCY_LIMIT_MS = 150.0
ARCHITECTURES = ('ResMLP', 'LocalEquiv', 'HierAttn')
NATIVE_NEURAL = frozenset(('LDA_G1', 'LDA_trueDPP'))
NATIVE_METHODS = ('LDA_G1', 'MTD', 'C_trueDPP_b16', 'LDA_trueDPP')
FROZEN_HYBRIDS = ('ResMLP_hybrid_b16', 'LocalEquiv_hybrid_b16', 'HierAttn_hybrid_b16')
ONLINE_METHODS = ('LocalEquiv_hybrid_b16_onlineSD', 'HierAttn_hybrid_b16_onlineSD')
FAST_METHODS = ('ResMLP_hybrid_b16_fastSD', 'LocalEquiv_hybrid_b16_fastSD', 'HierAttn_hybrid_b16_fastSD')
FAST_BATCH_SIZE = 32
FAST_WARMUP_LABELS = 16
FAST_UPDATE_INTERVAL = 4
LEGACY_METHODS = (*NATIVE_METHODS, *FROZEN_HYBRIDS, *ONLINE_METHODS)
RF_METHODS = (*FROZEN_HYBRIDS[:2], *FAST_METHODS)
RF_ARCHIVED_METHODS = (*NATIVE_METHODS, 'HierAttn_hybrid_b16')
ARCHIVED_HYBRID = 'Arch4_HierAttn_hybrid_b16'
PROFILE_METHODS = (*ONLINE_METHODS, 'ResMLP_hybrid_b16', 'C_trueDPP_b16', 'LDA_trueDPP')
COMPONENT_PROFILE_METHODS = frozenset((*NATIVE_NEURAL, 'C_trueDPP_b16', *FROZEN_HYBRIDS,
                                       *ONLINE_METHODS, *FAST_METHODS))
CSV_ARTIFACTS = frozenset(('s1_asymmetric_summary.csv', 's1_pair_differences.csv',
                           's2_tidal_summary.csv', 's2_tidal_phases.csv',
                           's3_rf_fastsd_summary.csv', 's1_serial_latency.csv'))
TASK_COMPONENTS = ('task_delay_penalty_s', 'task_transmission_s', 'task_computation_s')
COMPONENT_TIMINGS = ('dnn_forward_ms', 'bs_opt_ms', 'leo_opt_ms', 'other_ms')
REPLAY_FIELDS = ('online_adaptation_enabled', 'replay_size', 'online_update', 'online_updates',
                 'online_updates_shared', 'online_updates_by_bs', 'online_update_frame',
                 'parameter_sha256_before', 'parameter_sha256_after')
STEM = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]*\Z')
IDENTIFIER = re.compile(r'[0-9a-f]{32}\Z')
SHA = re.compile(r'[0-9a-f]{64}\Z')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def module(name):
    """Resolve every integration entry point inside the isolated code checkout."""
    imported = import_module(f'analysis.{name}')
    path = SOURCE / 'analysis' / f'{name}.py'
    require(path.is_file() and path.resolve() == path and imported.__file__ == str(path)
            and imported.__spec__.origin == str(path), f'unexpected source for {name}: {imported.__file__}')
    return imported


def canonical(value):
    return json.loads(json.dumps(value, allow_nan=False))


def checksum(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def is_sha(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def product(actual, expected, label):
    actual = list(actual)
    expected = set(expected)
    require(len(actual) == len(expected) and set(actual) == expected, f'{label} product differs')


@dataclass(frozen=True)
class Plan:
    stage: str
    seeds: tuple
    horizons: dict
    jobs: tuple
    archived: tuple
    profile_methods: tuple


def plan_for(stage, scenarios):
    """Bind the scenario module's exact names, order and Cartesian products."""
    require(stage in ('smoke', 'run'), f'unknown stage: {stage}')
    require((scenarios.S1, scenarios.S2, scenarios.S3) == tuple(HORIZONS)
            and tuple(scenarios.SEEDS) == SEEDS and scenarios.HORIZONS == HORIZONS
            and tuple(scenarios.PASS_WINDOW) == PASS_WINDOW
            and scenarios.OUTPUT_RELATIVE == OUTPUT_RELATIVE, 'scenario constants differ')
    legacy = tuple(scenarios.LEGACY_METHODS)
    rf = tuple(scenarios.RF_METHODS)
    archived = tuple(scenarios.RF_ARCHIVED_METHODS)
    profile = tuple(scenarios.PROFILE_METHODS)
    product(legacy, LEGACY_METHODS, 'S1/S2 method')
    product(rf, RF_METHODS, 'S3 new method')
    product(archived, RF_ARCHIVED_METHODS, 'S3 archived method')
    require(profile == PROFILE_METHODS, 'serial profile method order differs')
    seeds = SEEDS if stage == 'run' else SEEDS[:1]
    horizons = dict(HORIZONS) if stage == 'run' else {'S1': 96, 'S2': 8, 'S3': 128}
    jobs = tuple((scenario, seed, method) for scenario, methods in
                 (('S1', legacy), ('S2', legacy), ('S3', rf)) for seed in seeds for method in methods)
    historical = tuple(('S3', seed, method) for seed in seeds for method in archived)
    require(len(jobs) == 23 * len(seeds) and len(historical) == 5 * len(seeds), 'invalid execution plan')
    return Plan(stage, seeds, horizons, jobs, historical, profile)


def archive_method(method):
    require(method in RF_ARCHIVED_METHODS, f'unknown RF archive method: {method}')
    return ARCHIVED_HYBRID if method == 'HierAttn_hybrid_b16' else method


def architecture(method):
    if method in NATIVE_METHODS:
        return None
    require(method in (*FROZEN_HYBRIDS, *ONLINE_METHODS, *FAST_METHODS), f'unknown M3 method: {method}')
    return method.split('_', 1)[0]


def adaptive_actor(scenario, method):
    return (scenario in ('S1', 'S2') and method in ONLINE_METHODS
            or scenario == 'S3' and method in FAST_METHODS)


def stage_output(stage, project_root):
    project = Path(project_root)
    require(stage in ('run', 'smoke') and project.is_absolute() and project.resolve() == project
            and project.is_dir() and not {'results', 'weights'}.intersection(project.parts),
            f'invalid canonical live data project: {project}')
    experiment = project / OUTPUT_RELATIVE
    root = experiment / 'smoke' if stage == 'smoke' else experiment
    require(root.resolve() == root, f'noncanonical stage namespace: {root}')
    return project, root


def contained(root, path):
    require(root in path.parents and path.resolve() == path, f'noncanonical or escaped path: {path}')
    return path


def target(root, path):
    contained(root, path)
    require(not path.exists() or (path.is_file() and path.stat().st_nlink == 1),
            f'nonregular or hard-linked output: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_atomic(root, path, payload):
    target(root, path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
            directory = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if temporary.exists():
                temporary.unlink()


def read_sealed(path):
    payload = json.loads(path.read_bytes())
    seal = payload.pop('checksum', None)
    require(seal == checksum(payload), f'invalid document seal: {path}')
    return payload


def receipt(root, path):
    contained(root, path)
    require(path.is_file(), f'missing receipt file: {path}')
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            size += len(block)
            digest.update(block)
    return {'path': path.relative_to(root).as_posix(), 'bytes': size, 'sha256': digest.hexdigest()}


def check_receipt(root, binding, expected):
    require(type(binding['bytes']) is int and binding['path'] == expected.relative_to(root).as_posix()
            and receipt(root, expected) == binding, f'receipt path or content differs: {expected}')
    return expected


def seal(root, path, value):
    """Publish a seal once, or verify an existing seal byte identity and content."""
    value = canonical(value)
    contained(root, path)
    if path.exists():
        require(path.stat().st_nlink == 1 and checksum(read_sealed(path)) == checksum(value),
                f'prior sealed document differs: {path}')
    else:
        write_atomic(root, path, json.dumps(dict(value, checksum=checksum(value)), sort_keys=True,
                                           allow_nan=False).encode() + b'\n')
    return receipt(root, path)


def source_snapshot():
    fixed = ['config.py', 'main.py', 'run_sweeps.py', 'requirements.txt',
             'scripts/formal_gpu_gate', 'systemd/formal-gpu.env']
    files = [SOURCE / name for name in fixed]
    files.extend(path for name in ('core', 'utils', 'analysis', 'tests')
                 for path in (SOURCE / name).rglob('*.py'))
    sources = {path.relative_to(SOURCE).as_posix(): receipt(SOURCE, path)['sha256']
               for path in sorted(files)}
    return sources


def verify_baseline(sources):
    """Check the exact reviewed base for pre-existing source, including worktree changes."""
    tracked = subprocess.check_output(['git', 'ls-tree', '-rz', '--name-only', BASELINE], cwd=SOURCE)
    tracked = {os.fsdecode(name) for name in tracked.split(b'\0') if name}
    new = set(sources) - tracked
    allow = {'analysis/run_v2_milestone3_realistic.py', 'analysis/v2_milestone3_scenarios.py',
             'analysis/v2_milestone3_policy.py', 'analysis/v2_milestone3_report.py'}
    require(all(path in allow or re.fullmatch(r'tests/test_v2_milestone3[A-Za-z0-9_]*\.py', path)
                for path in new), f'unreviewed source additions: {sorted(new - allow)}')
    protected = sorted(path for path in tracked if path in sources or (
        path.endswith('.py') and path.split('/')[0] in ('core', 'utils', 'analysis', 'tests')))
    changed = subprocess.check_output(['git', 'diff', '--no-ext-diff', '--name-only', '-z',
                                       BASELINE, '--', *protected], cwd=SOURCE)
    require(not changed, f'pre-existing source differs from exact baseline: {os.fsdecode(changed)!r}')


class Archives:
    """Bind both published RF references, recovered Step 2 Phase 1 and M2's fifteen fits."""

    def __init__(self, project, sources):
        self.step2 = module('run_v2_physical_step2_benchmark')
        self.m2 = module('run_v2_milestone2_upgrade')
        self.offline = module('v2_milestone2_offline')
        self.roots = {'step2': project / self.step2.OUTPUT_RELATIVE, 'm2': project / self.m2.OUTPUT_RELATIVE}
        self.receipts = {name: {} for name in self.roots}
        self.two, two_published = self.manifest(project, 'step2', self.step2, STEP2_SHA)
        self.two_m2, self.m2_attempt = self.manifest(project, 'm2', self.m2, M2_SHA)
        two, m2 = self.two, self.two_m2
        require(m2['identity']['archive_manifests']['step2'] == self.receipts['step2']['manifest.json']
                and m2['gates']['accepted_pinned_gpu'] == GPU_UUID
                and m2['gates']['rf_frozen_exact_seeds'] == 5
                and m2['gates']['physical_violations'] == 0
                and two['gates']['zero_physical_excess'] is True
                and two['gates']['phase1_chunks'] == 90, 'archives failed accepted formal gates')
        for manifest in (two, m2):
            protected = self.step2.protected_sources(manifest['identity']['source_sha256'])
            require(all(sources.get(name) == sha for name, sha in protected.items()),
                    'protected analysis inputs or core source differ from the archive')
        for name in ('analysis/v2_hybrid_search.py', 'core/models/v2_actors.py'):
            require(sources[name] == m2['identity']['source_sha256'][name], f'M2 source differs: {name}')
        phase = two['phase1']
        recovery = phase['recovery']
        self.two_attempt = self.step2.attempt_directory(self.roots['step2'], recovery['attempt'])
        old = self.read('step2', recovery['receipts']['identity'], self.two_attempt / 'identity.json')
        self.two_id = checksum(old)
        require(phase['attempt'] == str(self.two_attempt.relative_to(self.roots['step2']))
                and self.two_id == phase['identity_sha256'] == recovery['identity_sha256']
                and old['attempt'] == recovery['attempt'] and old['stage'] == 'run'
                and old['weights'] == two['identity']['weights'], 'recovered Step 2 identity differs')
        self.two_phase = {tuple(item['job']): item for item in phase['chunks']}
        product((tuple(item['job']) for item in phase['chunks']), self.step2.plan_for('run').unified_jobs,
                'Step 2 recovered Phase 1')
        m2_phase1 = self.m2_phase('phase1')
        product(m2_phase1['chunks'], (self.m2.key_for_chunk(arm, seed, method, self.step2.BASE_V)
                for arm in ('legacy', 'rf') for seed in SEEDS for method in self.m2.NEW_METHODS), 'M2 Phase 1')
        self.protocol = two['rf_frozen_protocol']
        require(self.protocol == m2['rf_frozen_protocol']
                and list(map(bool, self.protocol['pass_mask_first_128'])) == pass_mask(), 'frozen RF protocol differs')
        one_ref = self.read('step2', two['identity']['evaluation_references'],
                            two_published / 'evaluation_references.json')
        old_ref = self.read('step2', recovery['receipts']['evaluation_references'],
                            self.two_attempt / 'evaluation_references.json')
        two_ref = self.read('m2', m2['identity']['inputs_receipt'], self.m2_attempt / 'inputs.json')
        require(one_ref == old_ref == two_ref and one_ref['frozen_rf'] == self.protocol
                and checksum(two_ref) == m2['identity']['inputs_sha256'], 'sealed RF references disagree')
        self.references = {entry['seed']: entry['frame_hashes'] for entry in one_ref['references']
                           if entry['arm'] == 'rf'}
        product((entry['seed'] for entry in one_ref['references'] if entry['arm'] == 'rf'), SEEDS, 'RF references')
        for entry in one_ref['references']:
            require(checksum(entry['frame_hashes']) == entry['reference_sha256'], 'invalid archived frame hash list')
        self.models = self.checkpoints()

    def bind(self, name, binding, expected):
        path = check_receipt(self.roots[name], binding, expected)
        self.receipts[name][binding['path']] = binding
        return path

    def read(self, name, binding, expected):
        return read_sealed(self.bind(name, binding, expected))

    def manifest(self, project, name, archive, digest):
        root, doc, binding = self.m2.checked_archive(project, archive.OUTPUT_RELATIVE, digest)
        path = root / 'manifest.json'
        self.bind(name, binding, path)
        if name == 'm2':
            doc = read_sealed(path)
        attempt = self.step2.attempt_directory(root, doc['identity']['attempt'])
        expected = attempt.relative_to(root).as_posix() if name == 'step2' else attempt.name
        require(doc['schema'] == archive.SCHEMA and doc['attempt'] == expected,
                f'archive schema or published attempt differs: {path}')
        self.bind(name, doc['identity_receipt'], attempt / 'identity.json')
        return doc, attempt

    def m2_phase(self, phase):
        manifest = self.two_m2
        binding = manifest[f'{phase}_receipt']
        wrapper = self.read('m2', binding, self.m2_attempt / f'{phase}.json')
        require(manifest['bound_receipts'][binding['path']] == binding
                and set(wrapper) == {'identity_sha256', 'launch', 'result'}
                and wrapper['identity_sha256'] == manifest['identity_sha256']
                and checksum(wrapper['result']) == checksum(manifest[phase]),
                f'M2 {phase} identity or sealed result differs')
        return wrapper['result']

    def checkpoints(self):
        m2 = self.two_m2
        offline = self.m2_phase('offline')
        models = offline['models']
        product(models, (f'{arch}/seed{seed}' for arch in (*ARCHITECTURES, 'DeepSets') for seed in SEEDS),
                'M2 offline model inventory')
        bindings = {}
        for arch in ARCHITECTURES:
            for seed in SEEDS:
                path = self.m2_attempt / 'checkpoints' / f'{arch}_seed{seed}.json'
                binding = models[f'{arch}/seed{seed}']
                evidence = self.read('m2', binding, path)
                fit_path = path.with_suffix('.fit.json')
                fit = self.read('m2', m2['checkpoints'][fit_path.relative_to(self.roots['m2']).as_posix()], fit_path)
                weight = evidence['binding']
                require(m2['checkpoints'][binding['path']] == binding
                        and m2['checkpoints'][weight['file']['path']] == weight['file']
                        and evidence['identity_sha256'] == m2['identity_sha256']
                        and evidence['lineage_sha256'] == checksum(offline['lineage'])
                        and fit == {key: val for key, val in evidence.items() if key not in ('forward', 'timing_gate')}
                        and (weight['architecture'], weight['seed']) == (arch, seed),
                        f'M2 checkpoint evidence differs: {path}')
                self.offline.validate_snapshot(evidence, arch, seed, self.offline.EPOCHS)
                self.bind('m2', weight['file'], path.with_suffix('.pt'))
                for name in ('fit_gate', 'timing_gate'):
                    gate = evidence[name]
                    gate_path = self.roots['m2'] / gate['path']
                    require(self.m2_attempt in gate_path.parents and m2['bound_receipts'][gate['path']] == gate,
                            f'M2 checkpoint gate receipt differs: {path}/{name}')
                    self.bind('m2', gate, gate_path)
                self.offline.bound_model(self.roots['m2'], weight)
                bindings[f'{arch}/seed{seed}'] = weight
        return bindings

    def weight(self, method, seed):
        arch = architecture(method)
        return self.models[f'{arch}/seed{seed}'] if arch else None

    def rows(self, job, case):
        _, seed, method = job
        original = archive_method(method)
        rf_job = ('rf', seed, original)
        value = self.step2.BASE_V
        is_m2 = original == ARCHIVED_HYBRID
        name, attempt = ('m2', self.m2_attempt) if is_m2 else ('step2', self.two_attempt)
        root = self.roots[name]
        identity = self.two_m2['identity_sha256'] if is_m2 else self.two_id
        key = self.m2.key_for_chunk(*rf_job, value)
        item = self.two_m2['phase1']['chunks'][key] if is_m2 else self.two_phase[rf_job]
        path = self.step2.chunk_path(attempt, 'phase1', rf_job, value)
        payload = self.read(name, item['chunk'], path)
        audit = self.read(name, item['audit'], path.with_suffix('.audit.json'))
        hashes = list(case.hashes)
        reference = checksum(hashes)
        require(audit == {'chunk': item['chunk'], 'checks': item['checks']}
                and audit['checks']['verified_input_list_sha256'] == reference
                and audit['checks']['frames'] == len(hashes)
                and (payload['job'], payload['identity_sha256'], payload['phase'], payload['V'])
                == (list(rf_job), identity, 'phase1', value) and payload['prefix_sha256'] == reference
                and nonnegative(payload['elapsed_seconds']), f'archived Phase 1 audit or path differs: {job}')
        if is_m2:
            weight = self.models[f'HierAttn/seed{seed}']
            require(payload['schema'] == self.m2.SCHEMA and payload['full_reference_sha256'] == reference
                    and payload['weight'] == weight and audit['checks']['online_updates'] == 0,
                    f'M2 archived hybrid binding differs: {job}')
            self.step2.verify_weight_use(payload['records'], weight, rf_job)
            gate = payload['gate']
            require(self.two_m2['bound_receipts'][gate['path']] == gate, f'M2 archived gate differs: {job}')
            self.bind(name, gate, root / gate['path'])
        else:
            require(payload['schema'] == self.step2.SCHEMA and payload['reference_sha256'] == reference
                    and item['reference_sha256'] == reference and payload['elapsed_seconds'] == item['elapsed_seconds']
                    and payload['weight'] is None, f'Step 2 recovered anchor binding differs: {job}')
        rows = payload['records']
        require([row['exogenous_hash'] for row in rows] == hashes == self.references[seed]
                and all(row['method'] == original for row in rows),
                f'archived RF inputs changed: {job}')
        if original in NATIVE_NEURAL:
            initial = rows[0]['initial_parameter_sha256']
            require(is_sha(initial) and initial == rows[-1]['final_parameter_sha256']
                    == audit['checks']['initial_parameter_sha256'] == audit['checks']['final_parameter_sha256'],
                    f'archived native freeze evidence differs: {job}')
        historical = ({'method': original, 'budget': 16, 'fallback': False, 'online_training': False}
                      if is_m2 else self.two['identity']['methods']['rf'][original])
        return rows, {'archive': name, 'job': list(rf_job), 'identity_sha256': identity,
                      'chunk': item['chunk'], 'audit': item['audit'], 'historical_policy': historical}

    def recheck(self):
        for name, files in self.receipts.items():
            root = self.roots[name]
            for path, binding in files.items():
                check_receipt(root, binding, root / path)
        self.step2.recheck_rf(self.protocol)


def pass_mask():
    start, stop = PASS_WINDOW
    return [start <= frame < stop for frame in range(HORIZONS['S3'])]


def normalize_phases(phases):
    entries = phases.items() if isinstance(phases, dict) else phases
    result = []
    for entry in entries:
        if len(entry) == 3:
            start, stop, hotspots = entry
        else:
            bounds, hotspots = entry
            start, stop = (bounds.start, bounds.stop) if isinstance(bounds, (range, slice)) else bounds
        result.append((start, stop, tuple(hotspots)))
    return tuple(result)


def prefix_case(case, frames):
    """Slice the existing tape and mask without regenerating the full reference."""
    require(0 < frames <= len(case.hashes) == len(case.workloads), 'invalid case prefix')
    cfg = deepcopy(case.cfg)
    cfg.sim_frames = frames
    return replace(case, cfg=cfg, workloads=case.workloads[:frames], hashes=case.hashes[:frames],
                   legacy_tape=None if case.legacy_tape is None else case.legacy_tape[:frames],
                   pass_mask=None if case.pass_mask is None else case.pass_mask[:frames])


def case_evidence(case):
    from analysis.scale_3x10_trajectory import hash_inputs

    scenario, seed = case.scenario, case.seed
    hashes = list(case.hashes)
    require(len(hashes) == len(case.workloads) == HORIZONS[scenario] and all(map(is_sha, hashes)),
            f'incomplete full input case: {scenario}/{seed}')
    if scenario == 'S3':
        require(case.legacy_tape is None and list(map(bool, case.pass_mask)) == pass_mask(),
                f'RF pass or tape differs: {seed}')
    else:
        require(case.pass_mask is None and len(case.legacy_tape) == len(hashes), 'incomplete legacy tape')
        for frame, (work, tape, digest) in enumerate(zip(case.workloads, case.legacy_tape, hashes, strict=True)):
            row = {'workload_bits': work, 'channels': dict(zip(('R_bs_bps', 'R_sat_bps', 'T_prop_s'),
                   (tape['R_bs'], tape['R_sat'], tape['T_prop']), strict=True))}
            require(hash_inputs(row) == digest, f'legacy tape input hash differs: {scenario}/{seed}/{frame}')
    return {'config': canonical(vars(case.cfg)), 'frame_hashes': hashes,
            'reference_sha256': checksum(hashes)}


def prepare(project, plan, scenarios, sources):
    archives = Archives(project, sources)
    require(normalize_phases(scenarios.PHASES) == PHASES, 'S2 hotspot phase identity differs')
    rf, protocol, referenced = scenarios.rf_cases(project, sources)
    product(rf, SEEDS, 'S3 reference cases')
    require(protocol == archives.protocol, 'scenario RF protocol differs from the accepted archives')
    for seed, case in rf.items():
        require((case.scenario, case.seed) == ('S3', seed) and list(case.hashes) == archives.references[seed],
                f'RF case differs from both sealed inputs: {seed}')
    cases = {(scenario, seed): (rf[seed] if scenario == 'S3' else scenarios.legacy_case(scenario, seed))
             for scenario in HORIZONS for seed in plan.seeds}
    references = {}
    for (scenario, seed), case in cases.items():
        require((scenario, seed) == (case.scenario, case.seed), 'scenario builder returned the wrong case')
        references[f'{scenario}/seed{seed}'] = case_evidence(case)
    phases = [{'start': start, 'stop': stop, 'hotspot_bs': list(hotspots),
               'seed42_input_sha256': checksum(list(cases['S2', 42].hashes[start:stop]))}
              for start, stop, hotspots in PHASES]
    return archives, cases, {'cases': references, 'rf_frozen_protocol': protocol,
                             'scenario_rf_evidence': canonical(referenced), 's2_phase_inputs': phases}


def nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def validate_profile_components(method, row, where):
    forward, *solvers_and_residual = COMPONENT_TIMINGS
    # The native LDA forward is included in other_ms when it has no separate timer.
    fields = (solvers_and_residual if method in NATIVE_NEURAL and forward in row and row[forward] is None
              else COMPONENT_TIMINGS)
    require(all(nonnegative(row.get(key)) for key in fields)
            and math.isclose(math.fsum(row[key] for key in fields), row['decision_ms'],
                             rel_tol=1e-12, abs_tol=1e-12),
            f'profile decision breakdown differs: {where}')


def validate_fallback(row, where):
    search = row.get('search_record') or {}
    candidate_audit = row.get('candidate_audit') or {}
    fallbacks = [search.get('fallback') or {}, candidate_audit]
    require(row.get('fallback_selected') is False and row.get('fallback_winner') is None
            and row.get('fallback_score_tie', False) is False
            and not any(search.get(key) for key in ('fallback_used', 'reserved_fallback', 'heuristic_used'))
            and not row.get('heuristic_used')
            and not any(audit.get(key) for audit in fallbacks for key in ('evaluated', 'baseline_selected'))
            and all(audit.get(key) is None for audit in fallbacks for key in ('COB_G1', 'MTD_G1')),
            f'heuristic or fallback evidence: {where}')
    if 'used' in search:
        require(type(search['used']) is int and search['used'] == row['candidate_count']
                and type(search['budget']) is int and search['used'] <= search['budget'] <= 16,
                f'candidate ledger or cap differs: {where}')
    if 'candidate_path' in search:
        path = search['candidate_path']
        selected = row['action']['b']
        active = row['active_score']
        require(len(path) == row['candidate_count'] == len({checksum(entry['b']) for entry in path})
                and min(entry['active_score'] for entry in path) == active
                and any(entry['b'] == selected and entry['active_score'] == active for entry in path),
                f'committed action differs from scored candidate ledger: {where}')


def validate_tensors(rows, weight, job, *, frozen):
    if weight is None:
        return
    expected = weight['tensor_sha256']
    require(weight['seed'] == job[1] and is_sha(expected)
            and rows[0]['initial_parameter_sha256'] == expected, f'wrong frame-zero tensor: {job}')
    previous = expected
    for index, row in enumerate(rows):
        before = row['parameter_sha256_before']
        after = row['parameter_sha256_after']
        updates = row['online_updates']
        require(before == previous and is_sha(after) and (after != before) is bool(updates)
                and (not frozen or (updates == 0 and after == expected)) and (index != 0 or updates == 0),
                f'untied tensor transition or unauthorized update: {job}/{index}')
        previous = after
    require(rows[-1]['final_parameter_sha256'] == previous, f'wrong final tensor: {job}')


def replay_evidence(rows, *, fast=False):
    evidence = [{**{key: row[key] for key in REPLAY_FIELDS}, 'frame': row['frame'],
                 'exogenous_hash': row['exogenous_hash'], 'label_mask': row['action']['b']} for row in rows]
    if fast:
        for item, row in zip(evidence, rows, strict=True):
            item.update(eligible_sat_mask=row['eligible_sat_mask'],
                        successful_moves=row['search_record']['successful_moves'],
                        fastsd_available_labels=row['fastsd_available_labels'],
                        fastsd_label_sha256=row['fastsd_label_sha256'])
    return evidence


def validate_actor_replay(job, rows, replay):
    fast = job[2] in FAST_METHODS
    require(not fast or replay is not None, f'missing exact actor replay: {job}')
    observed_rows = replay_evidence(rows, fast=fast)
    if replay is not None:
        require(isinstance(replay, list) and len(replay) == len(rows), f'incomplete exact actor replay: {job}')
    for frame, observed in enumerate(observed_rows):
        where = (*job, frame)
        update, size = observed['online_updates'], observed['replay_size']
        require(replay is None or checksum(observed) == checksum(replay[frame]),
                f'exact actor replay differs: {where}')
        require(observed['online_adaptation_enabled'] is True and type(size) is int and 0 <= size <= frame + 1
                and type(update) is int and update in (0, 1)
                and type(observed['online_updates_shared']) is int and observed['online_updates_shared'] == update
                and checksum(observed['online_updates_by_bs']) == checksum([0, 0, 0]),
                f'shared actor replay accounting differs: {where}')
        batch = observed['online_update']
        if update and not fast:
            frames, corrected = batch['batch_frames'], batch['corrected_batch_count']
            require(isinstance(frames, list) and 0 < len(frames) <= size
                    and all(type(label) is int and 0 <= label <= frame for label in frames)
                    and len(set(frames)) == len(frames)
                    and type(corrected) is int and 0 <= corrected <= len(frames) and nonnegative(batch['loss']),
                    f'invalid actor replay batch or loss: {where}')
        elif not update:
            require(batch is None, f'actor replay batch without an update: {where}')


def validate_fast_replay_frame(row, labels, eligible, where):
    # Derive the labels from the verified RF route inputs and the scored search path.
    frame = where[-1]
    start, stop = PASS_WINDOW
    in_pass = start <= frame < stop
    eligible_mask = eligible.tolist()
    require(row['pass_available'] is in_pass
            and checksum(row['eligible_sat_mask']) == checksum(eligible_mask),
            f'fastSD label eligibility differs: {where}')
    accepted_label = in_pass and bool(eligible.any())
    label_sha256 = None
    if accepted_label:
        search = row['search_record']
        moves = [entry['accepted_move'] for entry in search['candidate_path']]
        corrected = search['successful_moves']
        require(type(corrected) is int and all(type(move) is bool for move in moves)
                and corrected == sum(moves), f'fastSD corrected label differs: {where}')
        labels[frame] = corrected > 0
        label_sha256 = checksum({'frame': frame, 'state_hash': row['state_hash'], 'b': row['action']['b'],
                                 'eligible': eligible_mask, 'corrected': corrected > 0,
                                 'exogenous_hash': row['exogenous_hash']})

    size = len(labels)
    available_labels = row['fastsd_available_labels']
    require(type(available_labels) is int and available_labels == size,
            f'fastSD available label count differs: {where}')
    require(row['fastsd_label_sha256'] == label_sha256, f'fastSD label checksum differs: {where}')
    scheduled = (accepted_label and size >= FAST_WARMUP_LABELS
                 and (size - FAST_WARMUP_LABELS) % FAST_UPDATE_INTERVAL == 0)
    require(row['replay_size'] == size and row['online_updates'] == int(scheduled)
            and row['online_update_frame'] is scheduled, f'fastSD label count or update schedule differs: {where}')
    if not scheduled:
        return

    batch = row['online_update']
    require(isinstance(batch, dict), f'missing fastSD replay batch: {where}')
    frames = batch.get('batch_frames')
    prefix_length = min(FAST_BATCH_SIZE, size)
    # Exact parity with the fresh, sealed trajectory also checks RNG order in both parts of the draw.
    require(isinstance(frames, list) and len(frames) == FAST_BATCH_SIZE
            and all(type(label) is int and label in labels for label in frames)
            and len(set(frames[:prefix_length])) == prefix_length,
            f'invalid fastSD replay batch membership: {where}')
    available = batch.get('available_labels')
    corrected = batch.get('corrected_batch_count')
    distinct = batch.get('distinct_batch_count')
    repeats = batch.get('repeated_frames')
    indices = batch.get('batch_indices')
    index_by_frame = {label: index for index, label in enumerate(labels)}
    distinct_frames = len(set(frames))
    require(type(available) is int and available == size
            and type(corrected) is int and corrected == sum(labels[label] for label in frames)
            and type(distinct) is int and distinct == distinct_frames
            and isinstance(repeats, list) and all(type(label) is int for label in repeats)
            and repeats == frames[distinct:]
            and isinstance(indices, list) and all(type(index) is int for index in indices)
            and indices == [index_by_frame[label] for label in frames]
            and nonnegative(batch.get('loss')), f'fastSD replay batch metadata differs: {where}')


def validate_rows(job, case, rows, weight=None, *, profile=False, historical=None, replay=None):
    """Verify realized resources, route, input identity and score independently of policy execution."""
    import numpy as np
    from analysis.run_exp4_kp_pareto_ablation import nonnegative as array
    from analysis.run_formal_3x10_unified_5seed import LIMITS
    from analysis.scale_3x10_trajectory import hash_inputs
    from analysis.search_ablation import local_decisions
    from core.env import SAGINEnvironment
    from utils.lyapunov import lyapunov_drift_from_states
    from utils.objective import objective_coefficients

    step2 = module('run_v2_physical_step2_benchmark')
    scenario, seed, method = job
    cfg = case.cfg
    require((scenario, seed) == (case.scenario, case.seed) and len(rows) == len(case.hashes) > 0
            and (cfg.I, cfg.J) == (3, 10) and cfg.objective_scaling_mode == 'physical'
            and cfg.resource_solver == 'coupled' and cfg.paoi_ablation == 'none',
            f'incomplete trajectory or wrong physical protocol: {job}')
    shape = cfg.I, cfg.J
    before = (np.zeros(shape), np.zeros(shape), np.zeros(cfg.I))
    mode = 'linear' if method in ('LDA_G1', 'MTD') else 'true_dpp'
    actor_updates = adaptive_actor(scenario, method)
    adaptive = actor_updates or (scenario in ('S1', 'S2') and method in NATIVE_NEURAL)
    frozen = historical is not None or not adaptive
    fast = not frozen and method in FAST_METHODS
    fast_labels = {}
    if actor_updates and not frozen:
        require(weight is not None, f'missing matched-seed adaptive actor weights: {job}')
        # The independent verifier compares every profile frame with the audited science prefix.
        require(profile or replay is not None, f'missing exact actor replay: {job}')
        validate_actor_replay(job, rows, replay)
    original_method = historical['job'][2] if historical else method
    expected_device = 'cuda:0' if weight or original_method in (*NATIVE_NEURAL, ARCHIVED_HYBRID) else 'cpu'
    caps = {'sat_energy': cfg.E_max_Sat, 'sat_frequency': cfg.f_max_Sat, 'bs_frequency': cfg.f_max_BS}
    weights = objective_coefficients(cfg)
    errors, counts, links, updates, masks_seen = [], [], [], [], []
    previous = None
    for frame, (row, digest) in enumerate(zip(rows, case.hashes, strict=True)):
        where = (*job, frame)
        require((row['seed'], row['method'], row['frame'], row['policy_seed'], row['compute_device'])
                == (seed, method, frame, seed, expected_device)
                and all(type(row[key]) is int for key in ('frame', 'seed', 'policy_seed'))
                and row['scenario'] == scenario
                and (historical is None or row['arm'] == 'rf')
                and row['exogenous_hash'] == hash_inputs(row) == digest and is_sha(digest)
                and is_sha(row['state_hash']) and is_sha(row['after_state_hash'])
                and (previous is None or row['state_hash'] == previous), f'row, device, input or state identity: {where}')
        previous = row['after_state_hash']
        if scenario == 'S3':
            require(row['pass_available'] is bool(case.pass_mask[frame])
                    and row['reference_relay_tx_power_w'] == 10.0
                    and 'T_bs_prop_s' in row['channels'], f'RF pass, relay or source channel changed: {where}')
        work = array(row['workload_bits'], shape, where, 'workload')
        require(np.array_equal(work, case.workloads[frame]), f'played workload differs: {where}')
        action = row['action']
        b, local, f_bs, f_sat = (array(action[key], shape, where, key) for key in ('b', 'l', 'f_bs', 'f_sat'))
        leo = (local == 0) & (b == 0)
        terrestrial = (local == 0) & (b == 1)
        require(np.isin(b, (0, 1)).all() and np.array_equal(local, local_decisions(cfg, work))
                and row['leo_users_by_bs'] == leo.sum(axis=1).tolist()
                and row['leo_users'] == int(leo.sum()) and row['local_users'] == int(local.sum())
                and not f_bs[~terrestrial].any() and not f_sat[~leo].any(), f'invalid realized routes: {where}')
        n_leo = int(leo.sum())
        count_scored = row['candidate_count']
        require(type(count_scored) is int and count_scored >= 1, f'invalid candidate count: {where}')
        if historical is None:
            require(count_scored <= 16, f'b16 candidate cap exceeded: {where}')
            validate_fallback(row, where)
        for field in ('physical_violations', 'physical_raw_excess'):
            require(set(row[field]) == set(LIMITS) and all(nonnegative(v) and v == 0 for v in row[field].values()),
                    f'invalid physical violation ledger {field}: {where}')
        for field in ('solver_rounding_corrections', 'solver_rounding_max_raw_excess'):
            require(not any(row.get(field, {}).values()), f'physical correction in {field}: {where}')
        physical = {'sat_energy': row['sat_node_energy_j'], 'sat_frequency': row['sat_node_frequency_hz'],
                    'bs_frequency': [*row['bs_node_frequency_hz'], *row['bs_old_node_frequency_hz']]}
        require(all(values and all(nonnegative(v) and v <= caps[key] for v in values)
                    for key, values in physical.items()) and f_sat.sum() == physical['sat_frequency'][-1]
                and np.array_equal(f_bs.sum(axis=1), row['bs_node_frequency_hz']), f'raw resource caps differ: {where}')
        energy = array(row['bs_node_energy_j'], (cfg.I,), where, 'BS frame energy')
        after = tuple(array(row['after'][name], dims, where, name) for name, dims in
                      (('Q_bs_bits', shape), ('Q_sat_bits', shape), ('E_BS_j', (cfg.I,))))
        require(row['bs_virtual_queue_j'] == row['after']['E_BS_j']
                and row['backlog_total_mbit'] == float((after[0] + after[1]).sum() / 1e6)
                and np.array_equal(after[2], np.maximum(0., before[2] + energy - cfg.E_max_BS)),
                f'backlog or virtual-energy transition differs: {where}')
        drift = lyapunov_drift_from_states(*before, *after, queue_weight=weights['queue'],
                                          energy_weight=weights['energy'])
        posterior = drift + weights['paoi'] * (row['cost_mean_seconds'] * (cfg.I * cfg.J))
        require(row['true_dpp_posterior'] == posterior, f'physical posterior score differs: {where}')
        error = step2.validate_score(cfg, row, before, after, mode, where)
        if error is not None:
            errors.append(error)
        before = after

        penalty, tx, comp = (array(row[key], shape, where, key) for key in TASK_COMPONENTS)
        require(all(isinstance(row[key], list) and len(row[key]) == cfg.I
                    and all(isinstance(station, list) and len(station) == cfg.J
                            and all(map(nonnegative, station)) for station in row[key]) for key in TASK_COMPONENTS),
                f'non-numeric or non-nested per-task evidence: {where}')
        channels = row['channels']
        rate_bs, rate_sat, prop_sat = (array(channels[key], shape, where, key)
                                      for key in ('R_bs_bps', 'R_sat_bps', 'T_prop_s'))
        bs_delay = channels['T_bs_prop_s'] if scenario == 'S3' else channels.get('T_bs_prop_s', np.zeros(shape))
        prop_bs = array(bs_delay, shape, where, 'T_bs_prop_s')
        fit = SAGINEnvironment._platform_task_fits
        limits = SimpleNamespace(cfg=SimpleNamespace(tau=cfg.tau if scenario == 'S3' else 5.0))
        sat_ok = fit(limits, work, rate_sat, prop_sat)
        require(not np.any((leo & ~sat_ok)
                           | (terrestrial & ~fit(limits, work, rate_bs, prop_bs))),
                f'raw route unavailable or transmission exceeds the frame: {where}')
        tx_bs = np.divide(work, rate_bs, out=np.zeros(shape), where=rate_bs > 0) + prop_bs
        tx_sat = np.divide(work, rate_sat, out=np.zeros(shape), where=rate_sat > 0) + prop_sat
        expected_tx = np.where(work > 0, np.where(leo, tx_sat, np.where(terrestrial, tx_bs, 0.)), 0.)
        local_comp = cfg.phi * work / cfg.f_max_UE
        freq = np.where(local == 1, cfg.f_max_UE, f_bs + f_sat)
        require(math.isclose(float(penalty.mean()), row['cost_mean_seconds'], rel_tol=1e-12, abs_tol=1e-12)
                and np.allclose(tx, expected_tx, rtol=1e-12, atol=1e-12)
                and np.allclose(comp[local == 1], local_comp[local == 1], rtol=1e-12, atol=1e-12)
                and not comp[freq == 0].any() and np.all(comp * freq / cfg.phi <= work * (1 + 1e-12) + 1e-8),
                f'per-task penalty, transmission or current service evidence differs: {where}')
        online = row['online_updates']
        require(type(online) is int and online >= 0 and (not frozen or online == 0)
                and row['online_update_frame'] is bool(online)
                and (online == 0 or weight is not None or method in NATIVE_NEURAL),
                f'unauthorized online training: {where}')
        if method in NATIVE_NEURAL and scenario != 'S3':
            masks_seen.append(np.any(local == 0, axis=1))
            native_updates = row['online_updates_by_bs']
            require(len(native_updates) == cfg.I and all(type(n) is int and n in (0, 1) for n in native_updates)
                    and sum(native_updates) == online, f'invalid native online update counts: {where}')
            threshold = max(4 * cfg.batch_size, cfg.memory_capacity // 4)
            scheduled = frame + 1 >= threshold and frame % cfg.train_interval == 0
            require(scheduled or online == 0, f'native update outside its production schedule: {where}')
            if scheduled:
                empty = np.count_nonzero(~np.asarray(masks_seen[-cfg.memory_capacity:]), axis=0)
                require(not np.any((empty < cfg.batch_size) & (np.asarray(native_updates) != 1)),
                        f'missing authorized native online update: {where}')
        clocks = ('decision_ms', 'scoring_ms', 'training_ms', 'frame_elapsed_ms')
        # Accepted native rows time the train() call and CUDA sync, even on frames with no optimizer step.
        require(all(nonnegative(row[key]) for key in clocks)
                and row['frame_elapsed_ms'] >= row['decision_ms'] + row['training_ms']
                and row['scoring_ms'] <= row['decision_ms']
                and (original_method in NATIVE_NEURAL or online or row['training_ms'] == 0),
                f'invalid or overlapping timings: {where}')
        if profile and (weight is not None or method in COMPONENT_PROFILE_METHODS
                        or any(key in row for key in COMPONENT_TIMINGS)):
            validate_profile_components(method, row, where)
        if fast:
            validate_fast_replay_frame(row, fast_labels, (local == 0) & (work > 0) & sat_ok, where)
        counts.append(count_scored)
        links.append(n_leo)
        updates.append(online)
    validate_tensors(rows, weight, job, frozen=frozen)
    return {'frames': len(rows), 'inputs_sha256': checksum(list(case.hashes)), 'max_candidates': max(counts),
            'max_realized_leo_links': max(links), 'score_replays': len(rows), 'true_dpp_witnesses': len(errors),
            'max_true_dpp_abs_error': max(errors, default=None), 'online_updates': sum(updates),
            'physical_violations': 0, 'exogenous_mismatches': 0,
            'fallback_selected_frames': sum(row.get('fallback_selected') is True for row in rows)}


def gpu_environment():
    from analysis import run_v2_physical_v_sweep as step1

    env = dict(line.split('=', 1) for line in (SOURCE / step1.GATE_ENV).read_text().splitlines()
               if line.strip() and not line.lstrip().startswith('#'))
    require(env['CUDA_VISIBLE_DEVICES'] == env['LDA_EXPECTED_GPU_UUID'] == GPU_UUID
            and Path(env['PYTHON_BIN']).resolve() == Path(sys.executable).resolve(),
            'use the pinned formal interpreter and GPU environment')
    os.environ.update({**step1.MATH_ENV, **env, 'PYTHONDONTWRITEBYTECODE': '1'})
    os.environ.pop('NVIDIA_SMI_BIN', None)
    sys.dont_write_bytecode = True


def run_gate(project, root, invocation):
    """Gate in a separate process so the orchestrator remains CUDA-context free."""
    path = target(root, invocation / 'formal_gpu_gate.log')
    with path.open('xb') as log:
        result = subprocess.run([str(SOURCE / 'scripts' / 'formal_gpu_gate')], cwd=project,
                                stdout=log, stderr=subprocess.STDOUT, check=False)
        log.flush()
        os.fsync(log.fileno())
    require(result.returncode == 0, f'formal_gpu_gate failed; evidence: {path}')
    return receipt(root, path)


def verify_gate(root, attempt, binding):
    path = root / binding['path']
    require(path.parent.parent == attempt / 'invocations' and IDENTIFIER.fullmatch(path.parent.name)
            and path.name == 'formal_gpu_gate.log', f'gate is outside its attempt invocation: {path}')
    check_receipt(root, binding, path)
    success = f'Formal GPU gate: PASS - {GPU_UUID} is healthy and mapped exclusively as cuda:0'
    require(success in path.read_text().splitlines(), f'passing pinned GPU gate absent: {path}')
    return path


def initialize_cuda(root, attempt, gate):
    from analysis.run_scale_3x10_true_dpp import require_gpu

    hardware, _ = require_gpu(verify_gate(root, attempt, gate))
    module('run_v2_physical_step2_benchmark').configure_threads()
    return hardware


def child_env(project):
    env = os.environ.copy()
    inherited = ((project / entry).resolve() for entry in env.get('PYTHONPATH', '').split(os.pathsep) if entry)
    dependencies = (str(path) for path in inherited if path not in (SOURCE, project))
    env['PYTHONPATH'] = os.pathsep.join((str(SOURCE), *dict.fromkeys(dependencies)))
    env['PYTHONSAFEPATH'] = '1'
    return env


def configure_scratch(root, directory):
    paths = {'MPLCONFIGDIR': 'mpl', 'XDG_CACHE_HOME': 'xdg', 'TMPDIR': 'tmp',
             'TMP': 'tmp', 'TEMP': 'tmp', 'CUDA_CACHE_PATH': 'cuda',
             'TORCHINDUCTOR_CACHE_DIR': 'torch', 'TRITON_CACHE_DIR': 'triton'}
    for key, name in paths.items():
        os.environ[key] = str(target(root, directory / 'scratch' / name / '.boundary').parent)
    tempfile.tempdir = os.environ['TMPDIR']


def chunk_path(directory, job):
    scenario, seed, method = job
    require(scenario in HORIZONS and type(seed) is int and seed in SEEDS and STEM.fullmatch(method),
            f'invalid chunk key: {job}')
    return directory / 'chunks' / scenario / f'seed{seed}' / f'{method}.json'


def job_key(job):
    scenario, seed, method = job
    return f'{scenario}/seed{seed}/{method}'


def chunk(root, attempt, directory, identity_sha, case, method, reference, weight, *,
          profile=False, execute=None, gate=None, expected=None, auditor=validate_rows):
    """Execute or verify one raw plus audit pair; the audit receipt commits the pair."""
    job = case.scenario, case.seed, method
    path = chunk_path(directory, job)
    audit_path = path.with_suffix('.audit.json')
    verify_replay = not profile and adaptive_actor(job[0], method)
    replay_path = path.with_suffix('.replay.json')
    fixed = {'schema': SCHEMA, 'identity_sha256': identity_sha, 'scenario': job[0], 'seed': job[1],
             'method': method, 'profile': profile, 'full_reference_sha256': reference['reference_sha256'],
             'reference_prefix_sha256': checksum(list(case.hashes)), 'config_sha256': checksum(canonical(vars(case.cfg))),
             'weight': weight}
    contained(root, path)
    contained(root, audit_path)
    if verify_replay:
        contained(root, replay_path)
    if expected is not None:
        check_receipt(root, expected['chunk'], path)
        check_receipt(root, expected['audit'], audit_path)
        if verify_replay:
            check_receipt(root, expected['replay'], replay_path)
    if not path.exists():
        require(execute is not None and gate is not None and not audit_path.exists(), f'missing valid chunk: {path}')
        verify_gate(root, attempt, gate)
        started = time.perf_counter()
        rows = execute()
        seal(root, path, dict(fixed, gate=gate, elapsed_seconds=time.perf_counter() - started, records=rows))
    doc = read_sealed(path)
    require(checksum({name: doc[name] for name in fixed}) == checksum(fixed)
            and nonnegative(doc['elapsed_seconds']), f'chunk execution identity differs: {path}')
    verify_gate(root, attempt, doc['gate'])
    if profile and gate is not None:
        require(doc['gate'] == gate, f'profile chunk gate does not match its exclusive request: {path}')
    raw = receipt(root, path)
    evidence = {}
    audit_args = {'profile': profile}
    if verify_replay:
        # Reload the bound checkpoint and play the same checked policy afresh.
        # The replay recomputes the recipe's eligibility, schedule and RNG draws
        # from the case, independent of the saved trajectory or optimizer state.
        if not replay_path.exists():
            require(execute is not None and gate is not None and not audit_path.exists(),
                    f'missing committed actor replay: {replay_path}')
            verify_gate(root, attempt, gate)
            repeated = execute()
            validate_tensors(repeated, weight, job, frozen=False)
            seal(root, replay_path, {'chunk': raw, 'gate': gate,
                                     'frames': replay_evidence(repeated, fast=method in FAST_METHODS)})
        replay = read_sealed(replay_path)
        require(replay['chunk'] == raw, f'actor replay binding differs: {replay_path}')
        verify_gate(root, attempt, replay['gate'])
        evidence['replay'] = receipt(root, replay_path)
        audit_args['replay'] = replay['frames']
    checks = auditor(job, case, doc['records'], weight, **audit_args)
    require(audit_path.exists() or execute is not None, f'missing committed science audit: {audit_path}')
    audit = seal(root, audit_path, {'chunk': raw, 'checks': checks, **evidence})
    result = {'chunk': raw, 'audit': audit, 'checks': checks, **evidence}
    require(expected is None or checksum(expected) == checksum(result), f'chunk manifest receipt differs: {job}')
    return doc['records'], result


def execute_trajectory(archives, case, method, weight, profile):
    from analysis.scale_3x10_trajectory import assert_pinned_cuda

    if weight or method in NATIVE_NEURAL:
        assert_pinned_cuda(SimpleNamespace(dnn_device='cuda:0'))
    model = archives.offline.bound_model(archives.roots['m2'], weight) if weight else None
    rows = module('v2_milestone3_policy').run_trajectory(case, method, model=model, profile=profile)
    if weight:
        path = archives.m2_attempt / 'checkpoints' / f'{weight["architecture"]}_seed{case.seed}.pt'
        archives.bind('m2', weight['file'], path)
    return rows


def managed_chunk(root, attempt, directory, identity_sha, archives, cases, refs, job, frames, *,
                  profile=False, gate=None, execute=False, expected=None):
    scenario, seed, method = job
    case = prefix_case(cases[scenario, seed], frames)
    reference = refs['cases'][f'{scenario}/seed{seed}']
    weight = archives.weight(method, seed)
    runner = (lambda: execute_trajectory(archives, case, method, weight, profile)) if execute else None
    try:
        return chunk(root, attempt, directory, identity_sha, case, method, reference, weight,
                     profile=profile, execute=runner, gate=gate, expected=expected)
    except Exception:
        if execute:
            path = chunk_path(directory, job).with_suffix(f'.error.{uuid4().hex}.log')
            write_atomic(root, path, traceback.format_exc().encode())
        raise


def archived_trajectory(archives, case, job):
    original, provenance = archives.rows(job, case)
    original_method = archive_method(job[2])
    fingerprints = [checksum(row) for row in original]
    keys = [tuple(row) for row in original]
    rows = module('v2_milestone3_policy').replay_archive(case, job[2], original)
    require(len(rows) == len(fingerprints), f'archive enrichment changed row count: {job}')
    for row, fields, digest in zip(rows, keys, fingerprints, strict=True):
        require(row['scenario'] == job[0] and row['method'] == job[2]
                and provenance['job'] == ['rf', job[1], original_method]
                and (original_method == job[2] or row.get('archive_method') == original_method),
                f'archive enrichment changed release or source identity: {job}')
        restored = {key: original_method if key == 'method' else row[key] for key in fields}
        require(checksum(restored) == digest, f'archive enrichment altered original evidence: {job}')
    audit = validate_rows(job, case, rows, historical=provenance)
    return rows, {**provenance, 'checks': audit, 'enriched_rows_sha256': checksum(rows)}


def profile_projection(row, *, terminal_difference=False):
    """Keep chronological task evidence in exact profile prefix parity."""
    step2 = module('run_v2_physical_step2_benchmark')
    projected = step2.scientific_projection(row)
    if terminal_difference:
        projected.pop('final_parameter_sha256', None)
    return projected


def compare_profile(job, profile_rows, formal_rows):
    step2 = module('run_v2_physical_step2_benchmark')
    frames = PROFILE_RANGE[1]
    require(len(profile_rows) == frames <= len(formal_rows), f'invalid profile prefix length: {job}')
    for frame in range(frames):
        options = {'terminal_difference': frame == frames - 1 and len(formal_rows) > frames}
        observed = profile_projection(profile_rows[frame], **options)
        expected = profile_projection(formal_rows[frame])
        difference = step2.first_difference(observed, expected)
        if difference is not None:
            raise step2.ParityError(job, frame, difference)
    return frames


def gpu_occupants():
    return module('run_v2_milestone2_upgrade').gpu_occupants()


class ProfileContention(ValueError):
    """A resource-only rejection of an otherwise valid profile trial."""


def profile_worker(root, attempt, directory, request, plan, inputs):
    archives, cases, refs = inputs
    step2 = archives.step2
    core = request['core']
    cpu = core['cpu']
    require(os.sched_getaffinity(0) == {cpu} and os.sched_getaffinity(os.getppid()).isdisjoint(core['siblings'])
            and all(core[key] == value for key, value in step2.core_topology(cpu).items()),
            'child is outside the exclusive physical profile core')
    initial = gpu_occupants()
    if initial:
        return {'contention': 'pinned GPU occupied before profiling', 'gpu_initial': initial}
    hardware = initialize_cuda(root, attempt, request['gate'])
    pid = os.getpid()
    chunks, probes, gpu, method_cpu = {}, {}, {}, {}
    ticks0, usage0 = step2.cpu_ticks(), step2.cpu_usage(resource.RUSAGE_SELF)

    def snapshot(method, point):
        before = step2.cpu_usage(resource.RUSAGE_CHILDREN)
        entries = gpu_occupants()
        probes.setdefault(method, {})[point] = step2.cpu_usage_seconds(
            before, step2.cpu_usage(resource.RUSAGE_CHILDREN))
        gpu.setdefault(method, {})[point] = entries
        if archives.m2.other_gpu_process(entries, pid):
            raise ProfileContention(f'unexpected compute PID on the pinned GPU: {entries}')

    try:
        for method in plan.profile_methods:
            ticks, usage = step2.cpu_ticks(), step2.cpu_usage(resource.RUSAGE_SELF)
            snapshot(method, 'before')
            job = ('S1', 42, method)
            _, chunks[job_key(job)] = managed_chunk(
                root, attempt, directory, request['identity_sha256'], archives, cases, refs, job,
                PROFILE_RANGE[1], profile=True, gate=request['gate'], execute=True)
            snapshot(method, 'after')
            method_cpu[method] = {'occupancy': step2.occupancy(ticks, step2.cpu_ticks(), core['online_siblings']),
                                  'self_before': usage, 'self_after': step2.cpu_usage(resource.RUSAGE_SELF)}
            require(os.sched_getaffinity(0) == {cpu}, f'profile affinity drift: {method}')
    except ProfileContention as error:
        return {'contention': str(error), 'gpu_initial': initial, 'gpu_by_method': gpu}
    return {'hardware': hardware, 'core': core, 'pid': pid, 'affinity': [cpu], 'gpu_initial': initial,
            'gpu_by_method': gpu, 'chunks': chunks, 'method_cpu': method_cpu,
            'occupancy_during': step2.occupancy(ticks0, step2.cpu_ticks(), core['online_siblings']),
            'accounting': {'clock_ticks_per_second': os.sysconf('SC_CLK_TCK'), 'self_before': usage0,
                           'self_after': step2.cpu_usage(resource.RUSAGE_SELF), 'nvidia_smi_seconds': probes}}


def verify_hardware(data):
    require(data['cuda_available'] is True and data['name'] == 'NVIDIA GeForce RTX 4090'
            and data['uuid'] in (GPU_UUID, GPU_UUID[4:]) and data['expected_uuid'] == GPU_UUID
            and data['visible_devices'] == GPU_UUID and data['requested_device'] == 'cuda:0',
            'child did not report the pinned 4090 CUDA device')


def profile_acceptance(plan, data, core, before, after, samples):
    m2 = module('run_v2_milestone2_upgrade')
    try:
        with patch.object(m2, 'NEW_METHODS', plan.profile_methods):
            estimates = m2.profile_acceptance(data, core, before, after, samples)
    except m2.ProfileContention as error:
        raise ProfileContention(str(error)) from error
    verify_hardware(data['hardware'])
    if any(estimate['estimated_unattributed_busy_fraction'] >= .05 for estimate in estimates.values()):
        raise ProfileContention(f'profile residual reached the strict 5% occupancy limit: {estimates}')
    return estimates


def read_response(root, directory, request_ref, response_ref):
    request_path, response_path = directory / 'request.json', directory / 'response.json'
    request = read_sealed(check_receipt(root, request_ref, request_path))
    response = read_sealed(check_receipt(root, response_ref, response_path))
    require(response['request'] == request_ref, f'child response request differs: {directory}')
    return request, response['data']


def launch_child(project, root, attempt, directory, stage, phase, details, lock_fd, *, cpu=None):
    request_path = directory / 'request.json'
    request_ref = seal(root, request_path, {'stage': stage, 'phase': phase, **details})
    command = [sys.executable, '-B', '-P', '-m', 'analysis.run_v2_milestone3_realistic',
               '--stage', stage, '--project-root', str(project), '--attempt', attempt.name,
               '--child', str(request_path.relative_to(attempt))]
    samples = []
    # Keep the shared stage lock held even if the orchestrator exits before this child.
    process_options = {'cwd': project, 'env': child_env(project), 'pass_fds': (lock_fd,)}
    if cpu is None:
        subprocess.run(command, check=True, **process_options)
    else:
        command[:0] = ['taskset', '--cpu-list', str(cpu)]
        with subprocess.Popen(command, **process_options) as process:
            try:
                while True:
                    try:
                        process.wait(timeout=2)
                        break
                    except subprocess.TimeoutExpired:
                        entries = gpu_occupants()
                        samples.append({'monotonic_seconds': time.monotonic(), 'entries': entries})
                        if module('run_v2_milestone2_upgrade').other_gpu_process(entries, process.pid):
                            seal(root, directory / 'gpu_interference.json', {'pid': process.pid, 'samples': samples})
                            raise ProfileContention(f'pinned GPU compute PID interference: {entries}')
                require(process.returncode == 0, f'profile child exit status: {process.returncode}')
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    response_ref = receipt(root, directory / 'response.json')
    _, data = read_response(root, directory, request_ref, response_ref)
    return data, {'request': request_ref, 'response': response_ref}, samples


def child(project, root, attempt, stage, relative):
    path = contained(root, attempt / relative)
    directory = path.parent
    binding = receipt(root, path)
    request = read_sealed(path)
    phase = request['phase']
    require(request['stage'] == stage and path.name == 'request.json' and phase in ('science', 'profile'),
            'invalid internal child request')
    gate = verify_gate(root, attempt, request['gate'])
    invocation = gate.parent
    require((phase == 'science' and directory == invocation / 'science')
            or (phase == 'profile' and directory.parent == invocation / 'profiles' and directory.name.isdigit()),
            f'child request is outside the expected namespace: {path}')
    configure_scratch(root, directory)
    try:
        scenarios = module('v2_milestone3_scenarios')
        plan = plan_for(stage, scenarios)
        sources = source_snapshot()
        identity = read_sealed(attempt / 'identity.json')
        require(checksum(identity) == request['identity_sha256'] and identity['source_sha256'] == sources
                and identity['stage'] == plan.stage and identity['attempt'] == attempt.name,
                'child identity, stage or source differs')
        archives, cases, refs = prepare(project, plan, scenarios, sources)
        require(identity['references_sha256'] == checksum(refs) and identity['weights'] == archives.models,
                'child input or weight identity differs')
        if phase == 'profile':
            data = profile_worker(root, attempt, directory, request, plan, (archives, cases, refs))
        else:
            hardware = initialize_cuda(root, attempt, request['gate'])
            data = {'hardware': hardware, 'chunks': {}}
            for job in plan.jobs:
                _, data['chunks'][job_key(job)] = managed_chunk(
                    root, attempt, attempt, request['identity_sha256'], archives, cases, refs,
                    job, plan.horizons[job[0]], gate=request['gate'], execute=True)
                print(f'{plan.stage} sealed {job_key(job)}', flush=True)
        require(source_snapshot() == sources, 'source changed during child execution')
        check_receipt(root, binding, path)
        seal(root, directory / 'response.json', {'request': binding, 'data': data})
    except BaseException:
        write_atomic(root, directory / f'failure.{uuid4().hex}.log', traceback.format_exc().encode())
        raise


def serial_profile(project, root, attempt, invocation, plan, details, lock_fd):
    step2 = module('run_v2_physical_step2_benchmark')
    accepted = attempt / 'profile.json'
    if accepted.exists():
        return read_sealed(accepted), receipt(root, accepted)
    rejected = []

    def progress(phase, **evidence):
        print(f'{phase} {evidence["reason"]}', flush=True)

    for index in count(1):
        directory = invocation / 'profiles' / f'{index:04}'
        try:
            with step2.acquire_profile_core(root, directory, progress) as (core, before, before_ref, failures):
                data, launch, samples = launch_child(
                    project, root, attempt, directory, plan.stage, 'profile', dict(details, core=core),
                    lock_fd, cpu=core['cpu'])
                after = step2.sample_core(core)
            estimates = profile_acceptance(plan, data, core, before, after, samples)
            evidence = seal(root, directory / 'occupancy.json', {'before': before, 'after': after, 'gpu': samples})
            result = {'directory': directory.relative_to(attempt).as_posix(), 'launch': launch,
                      'before': before_ref, 'occupancy': evidence, 'estimates': estimates,
                      'rejected': rejected, 'acquisition_failures': failures}
            return result, seal(root, accepted, result)
        except ProfileContention as error:
            rejected.append(seal(root, directory / 'contention.json', {'reason': str(error)}))
            print(f'Profile trial {index} rejected due to contention. Resume ID {attempt.name}. {error}', flush=True)
            time.sleep(step2.PROFILE_POLL_SECONDS)


def read_profile(root, attempt, identity_sha, plan, result, inputs, science):
    archives, cases, refs = inputs
    directory = contained(root, attempt / result['directory'])
    require(directory.parent.name == 'profiles' and directory.name.isdigit()
            and directory.parent.parent.parent == attempt / 'invocations', 'invalid accepted profile path')
    request, data = read_response(root, directory, result['launch']['request'], result['launch']['response'])
    verify_gate(root, attempt, request['gate'])
    require((request['stage'], request['phase'], request['identity_sha256']) == (plan.stage, 'profile', identity_sha)
            and (root / request['gate']['path']).parent == directory.parent.parent,
            'accepted profile launch identity differs')
    before = read_sealed(check_receipt(root, result['before'], directory / 'profile_core_before.json'))
    telemetry = read_sealed(check_receipt(root, result['occupancy'], directory / 'occupancy.json'))
    require(before['core'] == request['core'] and before['before_child'] == telemetry['before']
            and before['parent_affinity'] == [request['core']['parent_cpu']], 'profile core acquisition differs')
    for binding in (*result['rejected'], *result['acquisition_failures']):
        path = root / binding['path']
        require(directory.parent in path.parents, f'profile rejection receipt outside its phase: {path}')
        read_sealed(check_receipt(root, binding, path))
    estimate = profile_acceptance(plan, data, request['core'], telemetry['before'], telemetry['after'], telemetry['gpu'])
    require(checksum(estimate) == checksum(result['estimates']), 'profile CPU/GPU evidence changed')
    product(data['chunks'], (job_key(('S1', 42, method)) for method in plan.profile_methods), 'exclusive profile')
    rows_by_method, summary = {}, {}
    for method in plan.profile_methods:
        job = ('S1', 42, method)
        rows, audit = managed_chunk(root, attempt, directory, identity_sha, archives, cases, refs, job,
                                    PROFILE_RANGE[1], profile=True, gate=request['gate'],
                                    expected=data['chunks'][job_key(job)])
        matched = compare_profile(job, rows, science[job])
        start, stop = PROFILE_RANGE
        mean = fmean(row['decision_ms'] for row in rows[start:stop])
        rows_by_method[method] = rows
        summary[method] = {'audit': audit, 'exact_prefix_frames': matched, 'decision_range': list(PROFILE_RANGE),
                           'mean_decision_ms': mean, 'threshold_ms': LATENCY_LIMIT_MS,
                           'mean_below_threshold': mean < LATENCY_LIMIT_MS}
    return rows_by_method, summary


def read_science(root, attempt, identity_sha, plan, launch, inputs):
    archives, cases, refs = inputs
    directory = contained(root, root / launch['request']['path']).parent
    request, data = read_response(root, directory, launch['request'], launch['response'])
    gate = verify_gate(root, attempt, request['gate'])
    require(directory == gate.parent / 'science' and request['identity_sha256'] == identity_sha
            and request['stage'] == plan.stage and request['phase'] == 'science', 'science response identity differs')
    verify_hardware(data['hardware'])
    product(data['chunks'], (job_key(job) for job in plan.jobs), 'sealed science chunks')
    expected_paths = {part for job in plan.jobs for part in
                      (chunk_path(attempt, job), chunk_path(attempt, job).with_suffix('.audit.json'))}
    expected_paths.update(chunk_path(attempt, job).with_suffix('.replay.json') for job in plan.jobs
                          if adaptive_actor(job[0], job[2]))
    product((attempt / 'chunks').rglob('*.json'), expected_paths, 'on-disk science seals')
    checked = {}
    for job in plan.jobs:
        _, checked[job_key(job)] = managed_chunk(
            root, attempt, attempt, identity_sha, archives, cases, refs, job,
            plan.horizons[job[0]], expected=data['chunks'][job_key(job)])
    return checked


def verify_artifacts(root, artifacts, expected):
    require(isinstance(artifacts, dict) and bool(expected), 'empty publication artifact inventory')
    product(artifacts, expected, 'publication filenames')
    product((name for name in artifacts if Path(name).suffix == '.csv'), CSV_ARTIFACTS, 'publication CSVs')
    for name, binding in artifacts.items():
        require(isinstance(name, str) and Path(name).name == name and name != 'manifest.json'
                and not name.startswith('.'), f'invalid publication filename: {name}')
        path = root / name
        check_receipt(root, binding, path)
        require(binding['bytes'] > 0, f'empty publication artifact: {path}')


def gate_totals(plan, science, historical, profiles):
    result = {}
    for scenario, frames in plan.horizons.items():
        new = [science[job_key(job)]['checks'] for job in plan.jobs if job[0] == scenario]
        old = [historical[job_key(job)]['checks'] for job in plan.archived if job[0] == scenario]
        require(len(new) == (5 if scenario == 'S3' else 9) * len(plan.seeds)
                and len(old) == (5 * len(plan.seeds) if scenario == 'S3' else 0)
                and all(audit['frames'] == audit['score_replays'] == frames for audit in new + old),
                f'final independent frame/product gate failed: {scenario}')
        require(all(audit['physical_violations'] == audit['exogenous_mismatches'] == 0 for audit in new + old)
                and all(audit['max_candidates'] <= 16 and audit['fallback_selected_frames'] == 0 for audit in new),
                f'final science gate totals differ: {scenario}')
        result[scenario] = {'new_chunks': len(new), 'archived_controls': len(old), 'frames_per_trajectory': frames,
                            'new_frames': len(new) * frames, 'archived_frames': len(old) * frames,
                            'physical_violations': 0, 'exogenous_mismatches': 0, 'new_fallback_frames': 0,
                            'new_max_candidates': max(a['max_candidates'] for a in new),
                            'new_max_realized_leo_links': max(a['max_realized_leo_links'] for a in new),
                            'true_dpp_witnesses': sum(a['true_dpp_witnesses'] for a in new + old),
                            'online_updates': sum(a['online_updates'] for a in new),
                            'archived_max_candidates': max((a['max_candidates'] for a in old), default=None),
                            'archived_fallback_selected_frames': sum(a['fallback_selected_frames'] for a in old)}
    product(profiles, plan.profile_methods, 'final profile methods')
    require(all(result['exact_prefix_frames'] == PROFILE_RANGE[1]
                and result['decision_range'] == list(PROFILE_RANGE) for result in profiles.values()),
            'final profile prefix gate failed')
    return {'scenarios': result, 'new_chunks': sum(r['new_chunks'] for r in result.values()),
            'archived_controls': sum(r['archived_controls'] for r in result.values()),
            'exclusive_profiles': len(profiles), 'profile_frames_each': PROFILE_RANGE[1],
            'profile_timed_frames_each': PROFILE_RANGE[1] - PROFILE_RANGE[0], 'pinned_gpu': GPU_UUID,
            'latency_threshold_ms': LATENCY_LIMIT_MS,
            'all_profile_means_below_threshold': all(p['mean_below_threshold'] for p in profiles.values())}


def checked_attempt(root, attempt_id):
    require(isinstance(attempt_id, str) and IDENTIFIER.fullmatch(attempt_id), 'invalid M3 attempt ID')
    attempt = contained(root, root / 'attempts' / attempt_id)
    require(attempt.is_dir(), f'unknown attempt in this stage: {attempt}')
    return attempt


def make_identity(project, root, attempt, plan, sources, refs, archives):
    from analysis.run_solver_objective_audit import software_identity
    from analysis.run_v2_physical_v_sweep import MATH_ENV

    # The orchestrator never selects or probes a CUDA device. Child evidence records the hardware.
    software = software_identity()
    software.pop('deterministic_algorithms')
    software.pop('cudnn_deterministic')
    software.pop('cudnn_benchmark')
    return {'schema': SCHEMA, 'stage': plan.stage, 'attempt': attempt.name,
            'origin_session': ORIGIN, 'origin_thread': ORIGIN, 'baseline': BASELINE,
            'project_root': str(project), 'output_root': str(root), 'source_root': str(SOURCE),
            'source_sha256': sources, 'software': software, 'math_env': {k: os.environ[k] for k in MATH_ENV},
            'new_jobs': [list(job) for job in plan.jobs], 'archived_jobs': [list(job) for job in plan.archived],
            'seeds': list(plan.seeds), 'horizons': plan.horizons, 'expected_gpu_uuid': GPU_UUID,
            'profile': {'methods': list(plan.profile_methods), 'seed': 42, 'range': list(PROFILE_RANGE),
                        'latency_threshold_ms': LATENCY_LIMIT_MS, 'cpu_residual_strictly_below': .05},
            'reference_receipt': seal(root, attempt / 'references.json', refs), 'references_sha256': checksum(refs),
            'archive_inputs': deepcopy(archives.receipts), 'weights': archives.models, 'offline_training_steps': 0}


def publish(root, plan, manifest, refs, profile_rows, read_rows):
    class PublicationRows(Mapping):
        def __iter__(self):
            return iter((*plan.jobs, *plan.archived))

        def __len__(self):
            return len(plan.jobs) + len(plan.archived)

        def __getitem__(self, job):
            if job not in plan.jobs and job not in plan.archived:
                raise KeyError(job)
            rows = read_rows(job)
            require(len(rows) == plan.horizons[job[0]], f'publication trajectory horizon differs: {job}')
            return rows

    report = module('v2_milestone3_report')
    metadata = {**manifest, 'references': refs, 'pass_window': list(PASS_WINDOW),
                'task_component_accounting': 'Current task only. Transmission includes propagation and is zero '
                'for local execution. Computation is phi times processed bits divided by assigned frequency '
                '(UE f_max_UE for local execution). Both exclude waiting and future portions.'}
    artifacts = report.publish(root, PublicationRows(), profile_rows, metadata)
    expected = sorted(getattr(report, 'ARTIFACTS', tuple(artifacts)))
    verify_artifacts(root, artifacts, expected)
    return expected, artifacts


def run_attempt(project, root, attempt, plan, scenarios, invocation, published, lock_fd):
    sources = source_snapshot()
    verify_baseline(sources)
    inputs = prepare(project, plan, scenarios, sources)
    archives, cases, refs = inputs
    identity = make_identity(project, root, attempt, plan, sources, refs, archives)
    identity_ref = seal(root, attempt / 'identity.json', identity)
    identity_sha = checksum(identity)
    if published is not None:
        require(published['identity'] == identity and published['identity_receipt'] == identity_ref
                and published['identity_sha256'] == identity_sha, 'published identity differs from current bindings')
    science_path = attempt / 'science.json'
    profile_path = attempt / 'profile.json'
    details = {'identity_sha256': identity_sha}
    if published is None and (not science_path.exists() or not profile_path.exists()):
        details['gate'] = run_gate(project, root, invocation)
    if science_path.exists():
        science_launch = read_sealed(contained(root, science_path))
    else:
        require(published is None, 'published science response is missing')
        _, science_launch, _ = launch_child(project, root, attempt, invocation / 'science', plan.stage,
                                             'science', details, lock_fd)
    science = read_science(root, attempt, identity_sha, plan, science_launch, inputs)
    science_ref = seal(root, science_path, science_launch)

    def raw_science(job):
        binding = science[job_key(job)]['chunk']
        path = chunk_path(attempt, job)
        return read_sealed(check_receipt(root, binding, path))['records']

    # Profile launches only after the complete science subprocess has returned and all receipts were audited.
    if published is None:
        profile_evidence, profile_ref = serial_profile(project, root, attempt, invocation, plan, details, lock_fd)
    else:
        profile_ref = published['profile_receipt']
        profile_evidence = read_sealed(check_receipt(root, profile_ref, profile_path))
    profile_formal = {job: raw_science(job) for job in (('S1', 42, method) for method in plan.profile_methods)}
    profile_rows, profile_summary = read_profile(
        root, attempt, identity_sha, plan, profile_evidence, inputs, profile_formal)
    del profile_formal
    historical = {}
    for job in plan.archived:
        _, historical[job_key(job)] = archived_trajectory(archives, cases[job[:2]], job)
    gates = gate_totals(plan, science, historical, profile_summary)
    archives.recheck()
    require(source_snapshot() == sources, 'source changed during orchestration')
    manifest = {'schema': SCHEMA, 'status': 'complete', 'stage': plan.stage,
                'formal_publication': plan.stage == 'run', 'attempt': attempt.name,
                'identity': identity, 'identity_receipt': identity_ref, 'identity_sha256': identity_sha,
                'science_receipt': science_ref, 'chunks': science, 'archive_receipts': archives.receipts,
                'archived_controls': historical, 'profile_receipt': profile_ref, 'profile': profile_summary,
                'gates': gates, 'expected_artifacts': [], 'artifacts': {}}
    if published is not None:
        verify_artifacts(root, published['artifacts'], published['expected_artifacts'])
        manifest.update(expected_artifacts=published['expected_artifacts'], artifacts=published['artifacts'])
        require(checksum(manifest) == checksum(published), 'published M3 manifest differs from independently audited data')
        print(f'Complete {plan.stage} attempt and receipts verified at {root / "manifest.json"}', flush=True)
        return manifest
    def release_rows(job):
        if job in plan.jobs:
            return raw_science(job)
        rows, observed = archived_trajectory(archives, cases[job[:2]], job)
        require(observed == historical[job_key(job)], f'archived enrichment drift: {job}')
        return rows

    expected, artifacts = publish(root, plan, manifest, refs, profile_rows, release_rows)
    manifest.update(expected_artifacts=expected, artifacts=artifacts)
    archives.recheck()
    require(source_snapshot() == sources, 'source changed during publication')
    seal(root, root / 'manifest.json', manifest)
    print(f'Complete {plan.stage} attempt at {root / "manifest.json"}', flush=True)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('smoke', 'run'), required=True)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--resume', metavar='ID')
    parser.add_argument('--child', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--attempt', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    project, root = stage_output(args.stage, args.project_root)
    require(Path.cwd() == project and SOURCE != project and str(SOURCE) == sys.path[0]
            and all(Path(entry or '.').resolve() != project for entry in sys.path),
            'launch from the live project using -B -P -m and the isolated source first on PYTHONPATH')
    gpu_environment()
    if args.child is not None:
        require(args.attempt and not args.resume and not args.child.is_absolute(), 'invalid child invocation')
        attempt = checked_attempt(root, args.attempt)
        child(project, root, attempt, args.stage, args.child)
        return
    require(args.attempt is None, '--attempt is reserved for an internal child')
    experiment = project / OUTPUT_RELATIVE
    lock_path = target(experiment, experiment / '.milestone3.lock')
    with lock_path.open('a+b') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f'Milestone 3 output already locked: {experiment}') from error
        path = contained(root, root / 'manifest.json')
        published = read_sealed(path) if path.exists() else None
        if published is not None:
            require(args.resume is not None and published['attempt'] == args.resume
                    and (published['schema'], published['stage'], published['status']) == (SCHEMA, args.stage, 'complete')
                    and published['formal_publication'] is (args.stage == 'run'), f'stage already published: {path}')
        if args.resume is None:
            attempt = contained(root, root / 'attempts' / uuid4().hex)
            attempt.mkdir(parents=True)
        else:
            attempt = checked_attempt(root, args.resume)
        invocation = contained(root, attempt / 'invocations' / uuid4().hex)
        configure_scratch(root, invocation)
        print(f'{args.stage} attempt {attempt.name} at {attempt}', flush=True)
        try:
            scenarios = module('v2_milestone3_scenarios')
            plan = plan_for(args.stage, scenarios)
            run_attempt(project, root, attempt, plan, scenarios, invocation, published, lock.fileno())
        except BaseException:
            write_atomic(root, invocation / 'failure.log', traceback.format_exc().encode())
            raise


if __name__ == '__main__':
    main()
