"""Phase-2 adaptive-candidate runner on the unchanged P0 closed-loop stack.

Formal entry point::

    python -B -u -m analysis.phase2_run --workers 16

Offline read-only verification of the reused evidence::

    python -B -u -m analysis.phase2_run --verify-reuse

Only the four new ``NEW`` treatments are executed here.  Their eighty chunks
are written under this experiment's ``OUT``; the other one hundred blocks of
the nine-method science product are read-only bindings copied from the sealed
Phase-1.1 science document.  No old chunk is rewritten or re-sealed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import multiprocessing
from pathlib import Path
import traceback
from unittest.mock import patch
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'results/v2_physical_scaling_20261205'
P11 = BUNDLE / 'phase1_candidate_ablation_v2_5seed'
OLD = BUNDLE / 'phase1_candidate_ablation_5seed'
OUT = BUNDLE / 'phase2_adaptive_candidate_5seed'
P11_SCIENCE = P11 / 'science.json'
P11_MANIFEST = P11 / 'manifest.json'
OLD_SCIENCE = OLD / 'science.json'
SCIENCE = OUT / 'science.json'
PROTOCOL = OUT / 'protocol.json'
PROTOCOL_SHA = OUT / 'protocol.sha256'

P11_SCIENCE_SHA = ('5b2d65880617340ea8136c8786180a0704abb4bcef03f0b39f8ace'
                   '6dc2eee0a1')
P11_MANIFEST_SHA = ('76a59d79503aa322e07516303481f9f0592f847e75659136b7ac'
                    '2982926bc15f')

METHODS = (
    'Always_Restore',
    'Always_DropDuplicate',
    'Always_AdaptiveBudget',
    'Gated_Restore',
    'Gated_DropDuplicate',
    'Gated_AdaptiveBudget',
)
NEW = METHODS[2:]
# display alias -> sealed Phase-1.1 method name
ALIASES = {
    'Always_Restore': 'MultiScale_LoadAware',
    'Always_DropDuplicate': 'MultiScale_LoadAware_DropDuplicate',
}
REUSE = dict(ALIASES, Baseline='Baseline', MultiScale='MultiScale',
             LoadAware='LoadAware')
REUSE_METHODS = tuple(REUSE)
ALL_METHODS = METHODS + ('Baseline', 'MultiScale', 'LoadAware')

SEEDS = (42, 123, 456, 789, 1000)
SCENARIOS = ('legacy', 'S1', 'S2', 'S3')
HORIZONS = {'legacy': 512, 'S1': 512, 'S2': 512, 'S3': 128}
PASS_WINDOW = (34, 108)
ONLINE = 'HierAttn_hybrid_b16_onlineSD'
FAST = 'HierAttn_hybrid_b16_fastSD'
EXPECTED_UPDATES = {'legacy': 57, 'S1': 57, 'S2': 57, 'S3': 15}

JOB_COUNT = len(NEW) * len(SEEDS) * len(SCENARIOS)
FRAME_COUNT = sum(HORIZONS[s] for s in SCENARIOS) * len(NEW) * len(SEEDS)
REUSE_JOB_COUNT = len(REUSE_METHODS) * len(SEEDS) * len(SCENARIOS)
REUSE_FRAME_COUNT = (sum(HORIZONS[s] for s in SCENARIOS)
                     * len(REUSE_METHODS) * len(SEEDS))
CHUNK_COUNT = len(ALL_METHODS) * len(SEEDS) * len(SCENARIOS)

SCHEMA = 'phase2-adaptive-candidate-v1'
NON_RUNTIME_PHASE2 = frozenset((
    'analysis/phase2_report.py',
    'analysis/phase2_figures.py',
    'analysis/phase2_latency.py',
    'analysis/phase2_metrics.py',
    'analysis/phase2_replay.py',
    'analysis/phase2_timing.py',
    'analysis/phase2_diagnostics.py',
))
PHASE2_SOURCES = ('analysis/phase2_run.py', 'analysis/phase2_search.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _r():
    from analysis import run_phase1_candidate_ablation as module
    return module


def _p0():
    from analysis import p0_experiment as module
    return module


def _m3():
    from analysis import run_v2_milestone3_realistic as module
    return module


def _prev():
    from analysis import phase11_run as module
    return module


def _advisor():
    from analysis import run_v2_advisor_followup as module
    return module


def _phase2_module():
    from analysis import phase2_search as module
    require(callable(getattr(module, 'treatment', None)),
            'phase2 search module has no treatment context manager')
    names = tuple(getattr(module, 'METHODS', ()))
    require(all(name in names for name in NEW),
            'phase2 search module lacks a new treatment: {!r}'.format(names))
    return module


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _runtime_sources(snapshot):
    sources = {
        key: value for key, value in snapshot.items()
        if not key.startswith('tests/') and key not in NON_RUNTIME_PHASE2
    }
    for key in PHASE2_SOURCES:
        require(key in sources, 'runtime source is missing: ' + key)
    for key in ('analysis/run_phase1_candidate_ablation.py',
                'analysis/phase11_run.py'):
        require(key in sources, 'old runner source is missing: ' + key)
    return sources


def _weights_by_seed(bindings, prev):
    weights = prev._weights_by_seed(bindings)
    require(set(bindings) == {'HierAttn/seed{}'.format(seed) for seed in SEEDS},
            'weight keys are not the HierAttn per-seed bindings')
    return weights


def _read_inputs(root, science, schema, m3):
    binding = science.get('inputs')
    require(isinstance(binding, dict), 'inputs receipt is missing')
    path = root / binding['path']
    m3.check_receipt(root, binding, path)
    inputs = m3.read_sealed(path)
    require(inputs.get('schema') == schema, 'inputs schema differs')
    require(m3.checksum(inputs) == science.get('identity'),
            'science identity is not checksum(inputs)')
    return inputs


def _load_old(r, m3, prev):
    require(OLD.is_dir(), 'old Phase-1 directory is missing')
    require(OLD_SCIENCE.is_file(), 'old Phase-1 science.json is missing')
    require(_file_sha256(OLD_SCIENCE) == prev.OLD_SCIENCE_SHA,
            'old Phase-1 science.json SHA-256 changed')
    science = m3.read_sealed(OLD_SCIENCE)
    require(science.get('schema') == r.SCHEMA, 'old Phase-1 science schema differs')
    require(isinstance(science.get('chunks'), dict)
            and len(science['chunks']) == prev.OLD_JOB_COUNT,
            'old Phase-1 chunk product is incomplete')
    m3.verify_gate(OLD, OLD, science['gate'])
    inputs = _read_inputs(OLD, science, r.SCHEMA, m3)
    require(tuple(inputs.get('methods', ())) == prev.OLD_METHODS,
            'old Phase-1 method matrix differs')
    return science, inputs


def _check_episode_inputs(inputs, m3):
    require(isinstance(inputs, dict), 'old input episode mapping is missing')
    require(set(inputs) == {'{}/{}'.format(s, seed)
                            for s in SCENARIOS for seed in SEEDS},
            'old input episode product differs')
    for scenario in SCENARIOS:
        for seed in SEEDS:
            key = '{}/{}'.format(scenario, seed)
            episode = inputs[key]
            hashes = episode.get('hashes')
            require(episode.get('frames') == HORIZONS[scenario],
                    'old episode frame count differs: ' + key)
            require(isinstance(hashes, list) and len(hashes) == HORIZONS[scenario]
                    and all(m3.is_sha(value) for value in hashes),
                    'old per-frame input hash product differs: ' + key)
            require(episode.get('reference_sha256') == m3.checksum(hashes),
                    'old episode input reference differs: ' + key)
            if scenario == 'S3':
                require(episode.get('pass_window') == list(PASS_WINDOW),
                        'old S3 pass window differs: ' + key)


def _reference_sources(inputs, p0, m3, prev):
    require(isinstance(inputs, dict), 'old reference mapping is missing')
    require(set(inputs) == {'{}/{}'.format(s, seed)
                            for s in SCENARIOS for seed in SEEDS},
            'old reference manifest is incomplete')
    sources = {}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            key = '{}/{}'.format(scenario, seed)
            binding = inputs[key]
            require(binding.get('method') == reference_method(scenario),
                    'old reference method differs: ' + key)
            require(binding.get('kind') in ('archive', 'p0'),
                    'old reference kind differs: ' + key)
            prev._verify_reference_source(binding['kind'], binding['source'], p0, m3)
            sources[scenario, seed] = binding['source']
    return sources


def _load_p11(p0, m3, r, prev):
    require(P11.is_dir(), 'Phase-1.1 directory is missing')
    for path, digest in ((P11_SCIENCE, P11_SCIENCE_SHA),
                         (P11_MANIFEST, P11_MANIFEST_SHA)):
        require(path.is_file(), 'missing sealed Phase-1.1 file: {}'.format(path))
        require(_file_sha256(path) == digest,
                'sealed Phase-1.1 SHA-256 changed: {}'.format(path))
    manifest = json.loads(P11_MANIFEST.read_bytes())
    require(isinstance(manifest, dict), 'Phase-1.1 manifest is not an object')
    science_binding = manifest.get('science')
    if isinstance(science_binding, dict) and 'sha256' in science_binding:
        require(science_binding['sha256'] == P11_SCIENCE_SHA,
                'Phase-1.1 manifest science receipt differs')

    science = m3.read_sealed(P11_SCIENCE)
    require(science.get('schema') == prev.SCHEMA,
            'Phase-1.1 science schema differs')
    require(tuple(science.get('methods', ())) == prev.METHODS,
            'Phase-1.1 science method matrix differs')
    require(isinstance(science.get('chunks'), dict)
            and len(science['chunks']) == len(prev.METHODS) * len(SEEDS) * len(SCENARIOS),
            'Phase-1.1 chunk product is incomplete')
    m3.verify_gate(P11, P11, science['gate'])

    inputs = _read_inputs(P11, science, prev.SCHEMA, m3)
    require(tuple(inputs.get('methods', ())) == prev.METHODS,
            'Phase-1.1 input method matrix differs')
    require(tuple(inputs.get('new_methods', ())) == prev.NEW_METHODS,
            'Phase-1.1 new method matrix differs')
    require({tuple(job) for job in inputs.get('jobs', ())} ==
            {tuple(job) for job in prev.jobs()},
            'Phase-1.1 input job product differs')
    require(inputs.get('aliases') == prev.ALIASES,
            'Phase-1.1 aliases differ')
    require(inputs.get('updates') == prev.EXPECTED_UPDATES,
            'Phase-1.1 update expectations differ')
    require(isinstance(inputs.get('sources'), dict) and inputs['sources'],
            'Phase-1.1 source snapshot is missing')
    prev._check_source_hashes(inputs['sources'])

    weights = _weights_by_seed(inputs.get('weights'), prev)
    require(r._same(weights, r.build_weights(p0)),
            'Phase-1.1 weights differ from the current P0 manifest')
    for seed in SEEDS:
        prev._check_weight_file(p0, m3, weights[seed], seed)

    require(isinstance(inputs.get('p0'), dict)
            and inputs['p0'].get('science_sha256') == r.P0_SCIENCE_SHA,
            'Phase-1.1 P0 science binding differs')
    _check_episode_inputs(inputs.get('inputs'), m3)
    reference_sources = _reference_sources(inputs.get('references'), p0, m3, prev)

    old_science, old_inputs = _load_old(r, m3, prev)
    phase1 = science.get('phase1')
    require(isinstance(phase1, dict)
            and phase1.get('science_sha256') == prev.OLD_SCIENCE_SHA
            and phase1.get('identity') == old_science['identity'],
            'Phase-1.1 Phase-1 provenance differs')
    return {
        'science': science,
        'inputs': inputs,
        'weights': weights,
        'reference_sources': reference_sources,
        'old_science': old_science,
        'old_inputs': old_inputs,
    }


def jobs():
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for method in NEW:
                yield scenario, seed, method


def reuse_jobs():
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for method in REUSE_METHODS:
                yield scenario, seed, method


def all_jobs():
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for method in ALL_METHODS:
                yield scenario, seed, method


def chunk_key(job):
    scenario, seed, method = job
    require(scenario in HORIZONS and seed in SEEDS and method in NEW,
            'invalid Phase-2 job: {!r}'.format(job))
    return '{}/{}/{}'.format(*job)


def chunk_path(job):
    scenario, seed, method = job
    return OUT / 'chunks' / scenario / 'seed{}'.format(seed) / (method + '.json')


def reference_method(scenario):
    require(scenario in SCENARIOS, 'unknown scenario {!r}'.format(scenario))
    return FAST if scenario == 'S3' else ONLINE


def _p11_method(method):
    if method in NEW:
        return method
    require(method in REUSE, 'unknown reused method {!r}'.format(method))
    return REUSE[method]


def _reuse_material(p0, m3, r, prev, context):
    p0_science, p0_configs = prev._load_p0_configs(
        p0, m3, context['inputs'], r)
    configs = {(scenario, seed): dict(p0_configs[scenario, seed],
                                      K_p=p0.sc.BASE_V)
               for scenario in ('S1', 'S2', 'S3') for seed in SEEDS}
    advisor = _advisor()
    for seed in SEEDS:
        rows, _ = advisor.archived('legacy', seed)
        case = advisor.case_for('legacy', seed, rows, HORIZONS['legacy'])
        configs['legacy', seed] = r.config_for(
            ('legacy', seed, reference_method('legacy')), case, p0)
    hashes = {}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            hashes[scenario, seed] = list(
                context['inputs']['inputs']['{}/{}'.format(scenario, seed)]['hashes'])
    return {
        'p0_science': p0_science,
        'configs': configs,
        'hashes': hashes,
        'reference_sources': context['reference_sources'],
    }


def _audit_reused(context, material, p0, m3, r, prev):
    science = context['science']
    old_science = context['old_science']
    weights = context['weights']
    seen = set()
    count = 0
    for scenario, seed, method in reuse_jobs():
        pkey = _p11_method(method)
        key = '{}/{}/{}'.format(scenario, seed, pkey)
        require(key in science['chunks'], 'Phase-1.1 chunk is missing: ' + key)
        entry = science['chunks'][key]
        require(isinstance(entry, dict), 'Phase-1.1 chunk binding is malformed: ' + key)
        source = entry.get('source')
        source_method = entry.get('source_method')
        require(source in ('phase11', 'phase1'),
                'Phase-1.1 chunk source differs: ' + key)
        require(source_method in prev.OLD_METHODS,
                'Phase-1.1 source method differs: ' + key)
        root = P11 if source == 'phase11' else OLD
        expected_identity = (science['identity'] if source == 'phase11'
                             else old_science['identity'])
        require(entry.get('identity') == expected_identity,
                'Phase-1.1 chunk identity differs: ' + key)

        receipt = entry.get('chunk')
        require(isinstance(receipt, dict), 'Phase-1.1 receipt is missing: ' + key)
        path = root / receipt['path']
        m3.check_receipt(root, receipt, path)
        document = m3.read_sealed(path)
        m3.verify_gate(root, root, document['gate'])
        require(document.get('job') == [scenario, seed, source_method],
                'Phase-1.1 chunk job differs: ' + key)
        require(document.get('identity') == expected_identity,
                'Phase-1.1 chunk sealed identity differs: ' + key)
        require(r._same(document.get('weight'), weights[seed]),
                'Phase-1.1 chunk weight differs: ' + key)
        require(r._same(document.get('config'), material['configs'][scenario, seed]),
                'Phase-1.1 chunk config differs: ' + key)
        hashes = material['hashes'][scenario, seed]
        expected_reference = r.checksum({
            'inputs': r.checksum(hashes),
            'source': material['reference_sources'][scenario, seed],
        })
        require(document.get('reference') == expected_reference,
                'Phase-1.1 chunk reference differs: ' + key)
        rows = document.get('records')
        require(isinstance(rows, list) and len(rows) == HORIZONS[scenario],
                'Phase-1.1 chunk horizon differs: ' + key)
        original_job = ('S1' if scenario == 'legacy' else scenario,
                        seed, reference_method(scenario))
        original = r.restore(rows, original_job)
        r.verify_original(
            original, original_job, hashes, weights[seed], source_method,
            p0_module=p0, m3_module=m3)
        prev._check_updates(original, scenario, key)
        seen.add((source, receipt['sha256']))
        count += 1
    require(count == REUSE_JOB_COUNT and len(seen) == REUSE_JOB_COUNT,
            'Phase-1.1 reuse audit is incomplete or aliased')
    return material


def _check_against_p11(context, cases, weights, references, p0_science,
                       protocol, evidence, configs, r):
    require(r._same(weights, context['weights']),
            'P0 weights changed while checking Phase-1.1')
    require(r._same(p0_science.get('identity'),
                    context['inputs']['p0'].get('identity')),
            'P0 identity differs from the Phase-1.1 binding')
    require(context['inputs'].get('rf_protocol_sha256') == r.checksum(protocol),
            'RF protocol differs from Phase-1.1')
    require(context['inputs'].get('rf_evidence_sha256') == r.checksum(evidence),
            'RF evidence differs from Phase-1.1')
    for scenario in SCENARIOS:
        for seed in SEEDS:
            key = '{}/{}'.format(scenario, seed)
            episode = context['inputs']['inputs'][key]
            case = cases[scenario, seed]
            require(episode.get('frames') == len(case.workloads) == HORIZONS[scenario],
                    'case horizon differs from Phase-1.1: ' + key)
            require(episode.get('hashes') == list(case.hashes),
                    'case inputs differ from Phase-1.1: ' + key)
            binding = references[scenario, seed]
            previous = context['inputs']['references'][key]
            require(binding.get('kind') == previous.get('kind'),
                    'reference kind differs from Phase-1.1: ' + key)
            source = (binding['receipt'] if binding['kind'] == 'p0'
                      else binding['source'])
            require(r._same(source, previous.get('source')),
                    'reference source differs from Phase-1.1: ' + key)
            require(r._same(binding.get('weight'), weights[seed]),
                    'reference weight differs from Phase-1.1: ' + key)
            require(r._reference_signature(case, binding) ==
                    r.checksum({'inputs': r.checksum(list(case.hashes)),
                                'source': previous.get('source')}),
                    'reference signature differs from Phase-1.1: ' + key)
    return configs


def build_identity(sources, cases, weights, references, p0_science,
                   protocol, evidence, context, protocol_sha, protocol_receipt,
                   r, prev):
    document = dict(r.build_identity(
        sources, cases, weights, references, p0_science, protocol, evidence))
    document['schema'] = SCHEMA
    document['methods'] = list(METHODS)
    document['new_methods'] = list(NEW)
    document['chunk_methods'] = list(ALL_METHODS)
    document['reuse_methods'] = list(REUSE_METHODS)
    document['jobs'] = [list(job) for job in jobs()]
    document['aliases'] = dict(ALIASES)
    document['reuse'] = dict(REUSE)
    document['updates'] = dict(EXPECTED_UPDATES)
    document['phase11'] = {
        'science_sha256': P11_SCIENCE_SHA,
        'manifest_sha256': P11_MANIFEST_SHA,
        'identity': context['science']['identity'],
    }
    document['phase1'] = {
        'science_sha256': prev.OLD_SCIENCE_SHA,
        'identity': context['old_science']['identity'],
    }
    document['protocol_sha256'] = protocol_sha
    document['protocol'] = protocol_receipt
    return r._clean(document)


def execute(case, job, weight, identity, gate, reference_binding, config):
    r = _r()
    require(job[2] in NEW, 'invalid Phase-2 treatment: {!r}'.format(job))
    phase2 = _phase2_module()
    with patch.object(r, 'OUT', OUT), \
            patch.object(r, 'METHODS', METHODS), \
            patch.object(r, '_phase1_module', return_value=phase2):
        return r.execute(case, job, weight, identity, gate,
                         reference_binding, config)


def verify_new_chunk(receipt, job, identity, config, cases, weight,
                     reference_binding, p0, m3, prev, r):
    scenario, seed, method = job
    key = chunk_key(job)
    path = OUT / receipt['path']
    m3.check_receipt(OUT, receipt, path)
    document = m3.read_sealed(path)
    require(document.get('job') == list(job), 'new chunk job differs: ' + key)
    require(document.get('identity') == identity,
            'new chunk identity differs: ' + key)
    require(r._same(document.get('weight'), weight),
            'new chunk weight differs: ' + key)
    require(r._same(document.get('config'), config),
            'new chunk config differs: ' + key)
    require(document.get('reference') ==
            r._reference_signature(cases[scenario, seed], reference_binding),
            'new chunk reference differs: ' + key)
    m3.verify_gate(OUT, OUT, document['gate'])
    rows = document.get('records')
    require(isinstance(rows, list) and len(rows) == HORIZONS[scenario],
            'new chunk horizon differs: ' + key)
    original_job = ('S1' if scenario == 'legacy' else scenario,
                    seed, reference_method(scenario))
    with patch.object(r, 'METHODS', METHODS):
        r.verify_candidate(rows, job)
        original = r.restore(rows, original_job)
        r.verify_original(
            original, original_job, cases[scenario, seed].hashes, weight, method,
            p0_module=p0, m3_module=m3)
    prev._check_updates(original, scenario, key)
    return document


def assemble_chunks(context, new_identity, new_receipts):
    science = context['science']
    chunks = {}
    for scenario, seed, method in all_jobs():
        key = '{}/{}/{}'.format(scenario, seed, method)
        if method in NEW:
            require(key in new_receipts, 'new receipt is missing: ' + key)
            chunks[key] = {
                'source': 'phase2',
                'source_method': method,
                'chunk': new_receipts[key],
                'identity': new_identity,
            }
            continue
        pkey = _p11_method(method)
        old_key = '{}/{}/{}'.format(scenario, seed, pkey)
        require(old_key in science['chunks'],
                'Phase-1.1 reused chunk is missing: ' + old_key)
        entry = science['chunks'][old_key]
        chunks[key] = {
            'source': entry['source'],
            'source_method': entry['source_method'],
            'chunk': entry['chunk'],
            'identity': entry['identity'],
        }
    require(len(chunks) == CHUNK_COUNT, 'science chunk product is incomplete')
    require(set(chunks) == {'{}/{}/{}'.format(*job) for job in all_jobs()},
            'science chunk keys differ')
    return chunks


def _audit_assembled(chunks, context, new_identity, m3):
    roots = {'phase2': OUT, 'phase11': P11, 'phase1': OLD}
    identities = {
        'phase2': new_identity,
        'phase11': context['science']['identity'],
        'phase1': context['old_science']['identity'],
    }
    for scenario, seed, method in all_jobs():
        key = '{}/{}/{}'.format(scenario, seed, method)
        entry = chunks[key]
        source = entry.get('source')
        require(source in roots and entry.get('identity') == identities[source],
                'assembled chunk identity differs: ' + key)
        require(entry.get('source_method') in
                (NEW + tuple(context['inputs']['methods'])),
                'assembled source method differs: ' + key)
        root = roots[source]
        m3.check_receipt(root, entry['chunk'], root / entry['chunk']['path'])


def _protocol_sha(m3):
    require(PROTOCOL.is_file(), 'frozen Phase-2 protocol.json is missing')
    require(PROTOCOL_SHA.is_file(), 'frozen Phase-2 protocol.sha256 is missing')
    actual = _file_sha256(PROTOCOL)
    fields = PROTOCOL_SHA.read_text().split()
    require(bool(fields), 'frozen Phase-2 protocol.sha256 is empty')
    token = fields[0].lstrip('*')
    require(m3.is_sha(token), 'protocol.sha256 first column is not a SHA-256')
    require(token == actual,
            'protocol.json SHA-256 differs from protocol.sha256')
    return actual


def _load_protocol(m3):
    digest = _protocol_sha(m3)
    return digest, m3.receipt(OUT, PROTOCOL)


def verify_reuse(p0_module=None, m3_module=None, r_module=None, prev_module=None):
    """Verify the sealed Phase-1.1 reuse bindings offline; no CUDA and no writes."""
    p0 = p0_module or _p0()
    m3 = m3_module or _m3()
    r = r_module or _r()
    prev = prev_module or _prev()
    context = _load_p11(p0, m3, r, prev)
    material = _reuse_material(p0, m3, r, prev, context)
    _audit_reused(context, material, p0, m3, r, prev)
    return {
        'status': 'verified-reuse',
        'p11_science_sha256': P11_SCIENCE_SHA,
        'p11_manifest_sha256': P11_MANIFEST_SHA,
        'p11_identity': context['science']['identity'],
        'old_science_sha256': prev.OLD_SCIENCE_SHA,
        'old_identity': context['old_science']['identity'],
        'p0_identity': material['p0_science']['identity'],
        'chunks': REUSE_JOB_COUNT,
        'frames': REUSE_FRAME_COUNT,
        'methods': list(REUSE_METHODS),
        'reuse': dict(REUSE),
        'new_chunks': JOB_COUNT,
        'new_frames': FRAME_COUNT,
        'update_expectations': dict(EXPECTED_UPDATES),
    }


def init_worker(log):
    _r().init_worker(log)


def run(workers):
    p0, m3, r, prev = _p0(), _m3(), _r(), _prev()
    m3.gpu_environment()
    require(Path.cwd() == p0.ROOT and OUT.resolve() == OUT
            and 1 <= workers <= 20, 'invalid project root or worker count')
    require(p0.ONLINE == ONLINE and p0.FAST == FAST,
            'P0 online/fastSD method names changed')
    require(tuple(r.METHODS) == prev.OLD_METHODS,
            'accepted Phase-1 method matrix changed')

    context = _load_p11(p0, m3, r, prev)
    material = _reuse_material(p0, m3, r, prev, context)
    _audit_reused(context, material, p0, m3, r, prev)
    print('sealed Phase-1.1 reuse verified: {} chunks, {} frames'.format(
        REUSE_JOB_COUNT, REUSE_FRAME_COUNT), flush=True)

    protocol_sha, protocol_receipt = _load_protocol(m3)
    invocation = OUT / 'invocations' / uuid4().hex
    gate = m3.run_gate(p0.ROOT, OUT, invocation)
    log = m3.verify_gate(OUT, OUT, gate)
    print(log.read_text(), flush=True)

    snapshot = m3.source_snapshot()
    sources = _runtime_sources(snapshot)
    cases, protocol, evidence, m2_sources = r.build_cases(
        p0, _advisor(), snapshot)
    weights = r.build_weights(p0)
    references, p0_science = r.build_references(
        p0, m3, cases, m2_sources, weights)
    configs = {}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            configs[scenario, seed] = r.config_for(
                (scenario, seed, reference_method(scenario)),
                cases[scenario, seed], p0)
    _check_against_p11(context, cases, weights, references, p0_science,
                       protocol, evidence, configs, r)
    require(r._same(configs, material['configs']),
            'P0 configs changed while checking Phase-1.1')

    identity_doc = build_identity(
        sources, cases, weights, references, p0_science, protocol, evidence,
        context, protocol_sha, protocol_receipt, r, prev)
    signature = r.checksum(identity_doc)
    m3.seal(OUT, invocation / 'inputs.json', identity_doc)
    print('Phase-2 inputs sealed for 80 jobs / {} frames'.format(FRAME_COUNT),
          flush=True)

    receipts, failures = {}, []
    with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context('spawn'),
            initializer=init_worker, initargs=(str(log),)) as pool:
        futures = {}
        for job in jobs():
            scenario, seed, _ = job
            future = pool.submit(
                execute, cases[scenario, seed], job, weights[seed], signature,
                gate, references[scenario, seed], configs[scenario, seed])
            futures[future] = job
        for future in as_completed(futures):
            job = futures[future]
            key = chunk_key(job)
            try:
                receipts[key] = future.result()
                print('DONE', len(receipts), key, flush=True)
            except Exception as exc:
                traceback.print_exc()
                failures.append((key, str(exc)))
                print('FAILED', key, exc, flush=True)
    require(not failures and len(receipts) == JOB_COUNT,
            'incomplete Phase-2 matrix: {}'.format(failures))
    require(set(receipts) == {chunk_key(job) for job in jobs()},
            'Phase-2 receipt product differs')

    new_frames = 0
    for job in jobs():
        scenario, seed, _ = job
        key = chunk_key(job)
        document = verify_new_chunk(
            receipts[key], job, signature, configs[scenario, seed], cases,
            weights[seed], references[scenario, seed], p0, m3, prev, r)
        new_frames += len(document['records'])
    require(new_frames == FRAME_COUNT, 'Phase-2 frame count differs')

    p0.sc.step2.recheck_rf(protocol)
    require(_runtime_sources(m3.source_snapshot()) == sources,
            'experiment or protected runtime sources changed during the run')
    require(_protocol_sha(m3) == protocol_sha,
            'frozen Phase-2 protocol changed during the run')

    chunks = assemble_chunks(context, signature, receipts)
    _audit_assembled(chunks, context, signature, m3)
    science = {
        'schema': SCHEMA,
        'identity': signature,
        'gate': gate,
        'chunks': chunks,
        'inputs': m3.receipt(OUT, invocation / 'inputs.json'),
        'p0_science': {
            'sha256': r.P0_SCIENCE_SHA,
            'identity': p0_science['identity'],
        },
        'phase11': {
            'science_sha256': P11_SCIENCE_SHA,
            'manifest_sha256': P11_MANIFEST_SHA,
            'identity': context['science']['identity'],
        },
        'phase1': {
            'science_sha256': prev.OLD_SCIENCE_SHA,
            'identity': context['old_science']['identity'],
        },
        'protocol': protocol_receipt,
        'protocol_sha256': protocol_sha,
        'methods': list(METHODS),
        'new_methods': list(NEW),
        'chunk_methods': list(ALL_METHODS),
        'reuse_methods': list(REUSE_METHODS),
        'aliases': dict(ALIASES),
        'reuse': dict(REUSE),
        'updates': dict(EXPECTED_UPDATES),
    }
    m3.seal(OUT, SCIENCE, science)
    print('sealed', SCIENCE.relative_to(p0.ROOT), flush=True)
    return science


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--verify-reuse', action='store_true',
                        help='verify sealed Phase-1.1 reuse offline; no CUDA')
    args = parser.parse_args(argv)
    if args.verify_reuse:
        summary = verify_reuse()
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        return summary
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.workers)


if __name__ == '__main__':
    main()
