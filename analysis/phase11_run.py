"""Phase-1.1 candidate-ablation runner (isolated five-seed experiment).

Formal entry point::

    python -B -u -m analysis.phase11_run --workers 16

Offline read-only acceptance of the sealed Phase-1 artefacts::

    python -B -u -m analysis.phase11_run --verify-reuse

The formal run has exactly two new treatment arms, ``LoadAware`` and
``MultiScale_LoadAware``.  The other four arms are read from the sealed Phase-1
experiment: ``Baseline`` and ``MultiScale`` keep their original names, while
the old ``LoadAware`` and ``MultiScale_LoadAware`` blocks are exposed only as
``LoadAware_DropDuplicate`` and ``MultiScale_LoadAware_DropDuplicate``.  No old
chunk is rewritten or re-sealed.

The module deliberately imports the accepted Phase-1 runner at run time.  Every
new write goes through that runner only after its ``OUT`` global is patched to
this experiment's directory.  ``r.run()`` is never called.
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
OLD = BUNDLE / 'phase1_candidate_ablation_5seed'
OUT = BUNDLE / 'phase1_candidate_ablation_v2_5seed'
OLD_SCIENCE = OLD / 'science.json'
SCIENCE = OUT / 'science.json'

OLD_SCIENCE_SHA = ('cd9298372eda0303facb156679cfb37c31df80446993d1d9f1'
                   '51aecb8ba82477')
OLD_SHA = OLD_SCIENCE_SHA

METHODS = (
    'Baseline',
    'MultiScale',
    'LoadAware',
    'MultiScale_LoadAware',
    'LoadAware_DropDuplicate',
    'MultiScale_LoadAware_DropDuplicate',
)
OLD_METHODS = ('Baseline', 'MultiScale', 'LoadAware', 'MultiScale_LoadAware')
NEW_METHODS = ('LoadAware', 'MultiScale_LoadAware')
# alias -> original sealed method name
ALIASES = {
    'LoadAware_DropDuplicate': 'LoadAware',
    'MultiScale_LoadAware_DropDuplicate': 'MultiScale_LoadAware',
}
SEEDS = (42, 123, 456, 789, 1000)
SCENARIOS = ('legacy', 'S1', 'S2', 'S3')
HORIZONS = {'legacy': 512, 'S1': 512, 'S2': 512, 'S3': 128}
PASS_WINDOW = (34, 108)
ONLINE = 'HierAttn_hybrid_b16_onlineSD'
FAST = 'HierAttn_hybrid_b16_fastSD'
EXPECTED_UPDATES = {'legacy': 57, 'S1': 57, 'S2': 57, 'S3': 15}
JOB_COUNT = len(NEW_METHODS) * len(SEEDS) * len(SCENARIOS)
FRAME_COUNT = sum(HORIZONS[s] for s in SCENARIOS) * len(NEW_METHODS) * len(SEEDS)
OLD_JOB_COUNT = len(OLD_METHODS) * len(SEEDS) * len(SCENARIOS)
OLD_FRAME_COUNT = sum(HORIZONS[s] for s in SCENARIOS) * len(OLD_METHODS) * len(SEEDS)
CHUNK_COUNT = len(METHODS) * len(SEEDS) * len(SCENARIOS)
SCHEMA = 'phase1-candidate-ablation-v2'
EXPERIMENT_SCHEMA = 'phase1-candidate-ablation-v1'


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


def _advisor():
    from analysis import run_v2_advisor_followup as module
    return module


def _phase11_module():
    from analysis import phase11_search as module
    require(tuple(module.METHODS) == tuple(_r().METHODS),
            'phase1.1 methods differ from the accepted four-group matrix')
    require(callable(getattr(module, 'treatment', None)),
            'phase1.1 module has no treatment context manager')
    require(getattr(module, 'Phase1HybridSearchDecoder', None) is not None,
            'phase1.1 module has no repaired decoder')
    return module


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def job_frames(job):
    require(job[0] in HORIZONS, 'unknown scenario {!r}'.format(job))
    return HORIZONS[job[0]]


def jobs():
    """The forty formal Phase-1.1 jobs (two repaired arms only)."""
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for method in NEW_METHODS:
                yield scenario, seed, method


def all_jobs():
    """The 120-block science product, in the requested six-method order."""
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for method in METHODS:
                yield scenario, seed, method


def old_jobs():
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for method in OLD_METHODS:
                yield scenario, seed, method


def chunk_key(job):
    scenario, seed, method = job
    require(scenario in HORIZONS and seed in SEEDS and method in METHODS,
            'invalid candidate job: {!r}'.format(job))
    return '{}/{}/{}'.format(scenario, seed, method)


def chunk_path(job):
    scenario, seed, method = job
    require(scenario in HORIZONS and seed in SEEDS and method in METHODS,
            'invalid candidate job: {!r}'.format(job))
    return OUT / 'chunks' / scenario / 'seed{}'.format(seed) / (method + '.json')


def reference_method(scenario):
    require(scenario in SCENARIOS, 'unknown scenario {!r}'.format(scenario))
    return FAST if scenario == 'S3' else ONLINE


def source_method(method):
    """Return the sealed Phase-1 method backing a Phase-1.1 method name."""
    require(method in METHODS, 'unknown candidate method {!r}'.format(method))
    return ALIASES.get(method, method)


# ---------------------------------------------------------------------------
# Thin, mockable wrappers around the accepted Phase-1 runner.


def build_cases(p0_module, advisor_module, sources):
    return _r().build_cases(p0_module, advisor_module, sources)


def build_weights(p0_module):
    return _r().build_weights(p0_module)


def build_references(p0_module, m3_module, cases, m2_sources, weights):
    return _r().build_references(p0_module, m3_module, cases, m2_sources, weights)


def config_for(job, case, p0_module):
    return _r().config_for(job, case, p0_module)


def restore(rows, original_job):
    return _r().restore(rows, original_job)


def relabel(rows, job):
    return _r().relabel(rows, job)


def checksum(value):
    return _r().checksum(value)


def clean(value):
    return _r()._clean(value)


NON_RUNTIME_PHASE11 = frozenset((
    'analysis/phase11_metrics.py',
    'analysis/phase11_figures.py',
    'analysis/phase11_latency.py',
    'analysis/phase11_replay.py',
))


def _source_snapshot_for_identity(snapshot):
    """Bind the Phase-1.1 runtime, except its non-runtime presentation helpers.

    ``analysis/phase11_run.py`` and ``analysis/phase11_search.py`` are part of
    the executable experiment and therefore must stay in the identity.  Only
    the metrics/figures/latency/replay helpers are presentation-only and may be
    regenerated without changing the resumable formal signature.
    """
    return {
        key: value for key, value in snapshot.items()
        if key not in NON_RUNTIME_PHASE11
    }


def _check_source_hashes(sources):
    require(isinstance(sources, dict) and bool(sources),
            'old inputs have no source snapshot')
    for relative, expected in sources.items():
        path = Path(relative)
        require(not path.is_absolute() and '..' not in path.parts,
                'old source path is not project-relative: {!r}'.format(relative))
        actual = ROOT / path
        require(actual.is_file(), 'old source file is missing: {}'.format(relative))
        require(_file_sha256(actual) == expected,
                'old source file changed: {}'.format(relative))
    require('analysis/phase1_candidate_search.py' in sources,
            'old source snapshot does not bind phase1_candidate_search.py')


def _weights_by_seed(bindings):
    """Convert the sealed ``{'HierAttn/seed42': binding}`` map to seed keys."""
    require(isinstance(bindings, dict) and bool(bindings),
            'old input weights receipt is missing')
    weights = {}
    for name, binding in bindings.items():
        require(isinstance(name, str) and '/' in name,
                'old weight key is malformed: {!r}'.format(name))
        method, seed_text = name.rsplit('/', 1)
        require(bool(method) and seed_text.startswith('seed'),
                'old weight key is malformed: {!r}'.format(name))
        try:
            seed = int(seed_text[len('seed'):])
        except ValueError:
            raise ValueError('old weight seed is malformed: {!r}'.format(name))
        require(seed in SEEDS and seed not in weights,
                'old weight seed differs: {!r}'.format(name))
        require(isinstance(binding, dict) and binding.get('seed') == seed,
                'old weight binding differs: {!r}'.format(name))
        weights[seed] = binding
    require(set(weights) == set(SEEDS), 'old weight product differs')
    return weights


def _check_weight_file(p0, m3, weight, seed):
    """Verify one M2 checkpoint receipt against the real M2 file."""
    require(isinstance(weight, dict) and isinstance(weight.get('file'), dict),
            'M2 checkpoint file receipt is missing for seed {}'.format(seed))
    binding = weight['file']
    require(isinstance(binding.get('path'), str)
            and type(binding.get('bytes')) is int
            and isinstance(binding.get('sha256'), str),
            'M2 checkpoint file receipt is malformed for seed {}'.format(seed))
    expected = Path(p0.M2) / binding['path']
    m3.check_receipt(p0.M2, binding, expected)


def _load_old_metadata(p0, m3, r):
    require(OLD.is_dir(), 'old Phase-1 directory is missing: {}'.format(OLD))
    require(OLD_SCIENCE.is_file(), 'old Phase-1 science.json is missing')
    require(_file_sha256(OLD_SCIENCE) == OLD_SCIENCE_SHA,
            'old Phase-1 science.json SHA-256 changed')
    science = m3.read_sealed(OLD_SCIENCE)
    require(science.get('schema') == EXPERIMENT_SCHEMA,
            'old Phase-1 science schema differs')
    require(isinstance(science.get('chunks'), dict)
            and len(science['chunks']) == OLD_JOB_COUNT,
            'old Phase-1 chunk product is incomplete')
    m3.verify_gate(OLD, OLD, science['gate'])

    inputs_binding = science.get('inputs')
    require(isinstance(inputs_binding, dict), 'old inputs receipt is missing')
    inputs_path = OLD / inputs_binding['path']
    m3.check_receipt(OLD, inputs_binding, inputs_path)
    inputs = m3.read_sealed(inputs_path)
    require(inputs.get('schema') == EXPERIMENT_SCHEMA,
            'old inputs schema differs')
    require(science['identity'] == m3.checksum(inputs),
            'old global identity differs from checksum(inputs)')
    require(isinstance(inputs.get('sources'), dict)
            and bool(inputs['sources']),
            'old inputs source snapshot is missing')
    _check_source_hashes(inputs['sources'])

    require(tuple(inputs.get('methods', ())) == OLD_METHODS,
            'old inputs method matrix differs')
    require(tuple(inputs.get('seeds', ())) == SEEDS,
            'old inputs seed matrix differs')
    require({tuple(job) for job in inputs.get('jobs', ())} ==
            {tuple(job) for job in old_jobs()},
            'old inputs job product differs')
    require(set(inputs.get('inputs', {})) ==
            {'{}/{}'.format(s, seed) for s in SCENARIOS for seed in SEEDS},
            'old inputs episode product differs')
    require(set(science['chunks']) ==
            {'{}/{}/{}'.format(*job) for job in old_jobs()},
            'old chunk keys differ')
    require(isinstance(inputs.get('references'), dict)
            and len(inputs['references']) == len(SCENARIOS) * len(SEEDS),
            'old reference manifest is incomplete')
    require(isinstance(inputs.get('p0'), dict)
            and isinstance(inputs['p0'].get('chunks'), dict),
            'old P0 reference binding is missing')
    require(inputs['p0'].get('science_sha256') == r.P0_SCIENCE_SHA,
            'old P0 science SHA differs')
    return science, inputs


def _load_p0_configs(p0, m3, old_inputs, r):
    """Read and verify the current P0 reference chunks and their configs."""
    p0_science_path = p0.OUT / 'science.json'
    require(p0_science_path.is_file(), 'P0 science.json is missing')
    require(_file_sha256(p0_science_path) == r.P0_SCIENCE_SHA,
            'P0 science.json SHA-256 changed')
    p0_science = m3.read_sealed(p0_science_path)
    require(p0_science.get('identity') == old_inputs['p0'].get('identity'),
            'P0 identity differs from the old Phase-1 binding')
    m3.verify_gate(p0.OUT, p0.OUT, p0_science['gate'])
    require(isinstance(p0_science.get('chunks'), dict),
            'P0 science chunks are missing')

    configs = {}
    for key, binding in old_inputs['p0']['chunks'].items():
        parts = key.split('/')
        require(len(parts) == 3, 'malformed P0 chunk key: {!r}'.format(key))
        scenario, seed_text, method = parts
        seed = int(seed_text)
        require(scenario in ('S1', 'S2', 'S3') and seed in SEEDS,
                'malformed P0 chunk key: {!r}'.format(key))
        expected = p0.OUT / binding['path']
        m3.check_receipt(p0.OUT, binding, expected)
        document = m3.read_sealed(expected)
        require(document.get('job') == [scenario, seed, method],
                'P0 reference job differs: ' + key)
        require(document.get('identity') == p0_science['identity'],
                'P0 reference identity differs: ' + key)
        require(p0_science['chunks'].get(key) == binding,
                'P0 science receipt differs: ' + key)
        configs[scenario, seed] = document['config']
    require(len(configs) == len(SEEDS) * 3,
            'P0 reference config product is incomplete')
    return p0_science, configs


def _verify_reference_source(kind, source, p0, m3):
    require(kind in ('archive', 'p0'), 'unknown reference kind: {!r}'.format(kind))
    if kind == 'archive':
        require(isinstance(source, dict)
                and isinstance(source.get('path'), str)
                and isinstance(source.get('sha256'), str),
                'archive reference binding is malformed')
        path = Path(source['path'])
        require(not path.is_absolute() and '..' not in path.parts,
                'archive reference path is not project-relative')
        actual = ROOT / path
        require(actual.is_file(), 'archive reference file is missing: {}'.format(path))
        require(_file_sha256(actual) == source['sha256'],
                'archive reference SHA-256 changed: {}'.format(path))
    else:
        require(isinstance(source, dict)
                and isinstance(source.get('path'), str)
                and type(source.get('bytes')) is int
                and isinstance(source.get('sha256'), str),
                'P0 reference receipt is malformed')
        expected = p0.OUT / source['path']
        m3.check_receipt(p0.OUT, source, expected)


def _check_config(document, expected, p0, where):
    config = document.get('config')
    require(isinstance(config, dict), 'chunk config is missing: ' + where)
    require(config.get('K_p') == p0.sc.BASE_V,
            'chunk K_p differs from P0: ' + where)
    actual_keys = set(config) - {'K_p'}
    expected_keys = set(expected) - {'K_p'}
    require(actual_keys == expected_keys,
            'chunk config keys differ from P0: ' + where)
    for key in sorted(expected_keys):
        require(_r()._same(config[key], expected[key]),
                'chunk config differs from P0 at {}: {}'.format(where, key))


def _check_updates(rows, scenario, where):
    require(scenario in EXPECTED_UPDATES, 'unknown scenario in update audit')
    total = 0
    for index, row in enumerate(rows):
        updates = row.get('online_updates')
        require(_r()._is_int(updates) and updates >= 0,
                'invalid online update count at {} frame {}'.format(where, index))
        total += int(updates)
        if updates and scenario == 'S3':
            require(PASS_WINDOW[0] <= index < PASS_WINDOW[1],
                    'fastSD updated outside the pass window at {} frame {}'.format(
                        where, index))
        if scenario == 'S3':
            require(row.get('satellite_id') == 'ISS_25544',
                    'S3 frame is not on the single satellite at {} frame {}'.format(
                        where, index))
    require(total == EXPECTED_UPDATES[scenario],
            'online update total differs at {}: {} != {}'.format(
                where, total, EXPECTED_UPDATES[scenario]))


def verify_old(p0_module=None, m3_module=None, r_module=None):
    """Verify the complete sealed 80-job Phase-1 matrix without writing."""
    p0 = p0_module or _p0()
    m3 = m3_module or _m3()
    r = r_module or _r()
    old_science, old_inputs = _load_old_metadata(p0, m3, r)
    weights = r.build_weights(p0)
    old_weights = _weights_by_seed(old_inputs.get('weights'))
    require(r._same(old_weights, weights),
            'old input weights differ from the current P0 manifest')
    require(set(weights) == set(SEEDS),
            'P0 weight product differs')
    for seed in SEEDS:
        _check_weight_file(p0, m3, old_weights[seed], seed)
    p0_science, p0_configs = _load_p0_configs(p0, m3, old_inputs, r)

    legacy_configs = {}
    advisor = r._advisor()
    for seed in SEEDS:
        rows, _ = advisor.archived('legacy', seed)
        case = advisor.case_for('legacy', seed, rows, HORIZONS['legacy'])
        legacy_configs[seed] = r.config_for(
            ('legacy', seed, reference_method('legacy')), case, p0)

    hashes_by_case = {}
    reference_sources = {}
    reference_signatures = {}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            key = '{}/{}'.format(scenario, seed)
            episode = old_inputs['inputs'][key]
            hashes = episode.get('hashes')
            require(isinstance(hashes, list)
                    and len(hashes) == HORIZONS[scenario],
                    'old per-frame input hash product differs: ' + key)
            require(all(isinstance(value, str) and len(value) == 64
                        for value in hashes),
                    'old per-frame input hash is malformed: ' + key)
            require(episode.get('frames') == HORIZONS[scenario],
                    'old episode frame count differs: ' + key)
            require(episode.get('reference_sha256') == r.checksum(hashes),
                    'old episode input reference differs: ' + key)
            if scenario == 'S3':
                require(episode.get('pass_window') == list(PASS_WINDOW),
                        'old S3 pass window differs: ' + key)
                require(episode.get('reference_sha256') ==
                        r.checksum(list(hashes)),
                        'old S3 reference hash differs: ' + key)

            binding = old_inputs['references'][key]
            require(binding.get('method') == reference_method(scenario),
                    'old reference method differs: ' + key)
            require(binding.get('kind') in ('archive', 'p0'),
                    'old reference kind differs: ' + key)
            source = binding.get('source')
            _verify_reference_source(binding['kind'], source, p0, m3)

            binding_weight = weights[seed]
            reference_sources[scenario, seed] = source
            reference_signatures[scenario, seed] = r.checksum({
                'inputs': r.checksum(list(hashes)),
                'source': source,
            })
            hashes_by_case[scenario, seed] = list(hashes)
            require(isinstance(binding_weight, dict)
                    and binding_weight.get('seed') == seed,
                    'old weight seed differs: ' + key)

    for job in old_jobs():
        scenario, seed, method = job
        key = '{}/{}/{}'.format(*job)
        receipt = old_science['chunks'][key]
        path = OLD / receipt['path']
        m3.check_receipt(OLD, receipt, path)
        document = m3.read_sealed(path)
        m3.verify_gate(OLD, OLD, document['gate'])
        require(document.get('job') == list(job),
                'old chunk job differs: ' + key)
        require(document.get('identity') == old_science['identity'],
                'old chunk identity differs: ' + key)
        weight = weights[seed]
        require(r._same(document.get('weight'), weight),
                'old chunk weight binding differs: ' + key)
        require(document.get('reference') ==
                reference_signatures[scenario, seed],
                'old chunk reference differs: ' + key)
        _check_config(document, (p0_configs[scenario, seed]
                                 if scenario != 'legacy'
                                 else legacy_configs[seed]), p0, key)
        require(document.get('config', {}).get('sat_resource_model') ==
                ('single_sat_shared' if scenario == 'S3'
                 else 'multi_sat_ledger'),
                'old chunk resource model differs: ' + key)
        rows = document.get('records')
        require(isinstance(rows, list) and len(rows) == HORIZONS[scenario],
                'old chunk horizon differs: ' + key)
        r.verify_candidate(rows, job)
        original_job = ('S1' if scenario == 'legacy' else scenario, seed,
                        reference_method(scenario))
        original = restore(rows, original_job)
        r.verify_original(
            original, original_job, hashes_by_case[scenario, seed], weight,
            method, p0_module=p0, m3_module=m3)
        _check_updates(original, scenario, key)

    summary = {
        'status': 'verified-reuse',
        'old_science_sha256': OLD_SCIENCE_SHA,
        'identity': old_science['identity'],
        'p0_identity': p0_science['identity'],
        'chunks': OLD_JOB_COUNT,
        'frames': OLD_FRAME_COUNT,
        'methods': list(OLD_METHODS),
        'alias_only': list(ALIASES),
        'aliases': dict(ALIASES),
        'new_methods': list(NEW_METHODS),
        'update_expectations': dict(EXPECTED_UPDATES),
        'new_chunks': JOB_COUNT,
        'new_frames': FRAME_COUNT,
    }
    return {
        'science': old_science,
        'inputs': old_inputs,
        'weights': weights,
        'p0_science': p0_science,
        'p0_configs': p0_configs,
        'hashes': hashes_by_case,
        'reference_sources': reference_sources,
        'reference_signatures': reference_signatures,
        'summary': summary,
    }


def verify_reuse(p0_module=None, m3_module=None, r_module=None):
    """Offline entry point: verify old references and launch no CUDA work."""
    return verify_old(p0_module, m3_module, r_module)['summary']


def build_identity(sources, cases, weights, references, p0_science,
                   protocol, evidence, old_science=None, old_inputs=None):
    """Build the resumable Phase-1.1 identity document.

    The accepted Phase-1 identity builder supplies the case, weight, reference
    and P0 credential structure.  Phase-1.1 overrides the method/job product
    and records the sealed Phase-1 source identity and receipts, so aliases can
    always be traced to their real provenance.
    """
    r = _r()
    document = dict(r.build_identity(
        _source_snapshot_for_identity(sources), cases, weights, references,
        p0_science, protocol, evidence))
    document['schema'] = SCHEMA
    document['methods'] = list(METHODS)
    document['new_methods'] = list(NEW_METHODS)
    document['jobs'] = [list(job) for job in jobs()]
    document['aliases'] = dict(ALIASES)
    document['updates'] = dict(EXPECTED_UPDATES)
    if old_science is not None and old_inputs is not None:
        document['phase1'] = {
            'science_sha256': OLD_SCIENCE_SHA,
            'identity': old_science['identity'],
            'chunks': old_science['chunks'],
        }
    return r._clean(document)


def _check_reference_against_old(case, scenario, seed, binding, old):
    r = _r()
    require(binding.get('method') == reference_method(scenario),
            'new reference method differs: {}/{}'.format(scenario, seed))
    require(r._same(binding.get('weight'), old['weights'][seed]),
            'new reference weight differs: {}/{}'.format(scenario, seed))
    expected = old['reference_signatures'][scenario, seed]
    actual = r._reference_signature(case, binding)
    require(actual == expected,
            'new case/reference differs from sealed Phase-1: {}/{}'.format(
                scenario, seed))
    hashes = old['hashes'][scenario, seed]
    require(list(case.hashes) == hashes,
            'new case input hashes differ from sealed Phase-1: {}/{}'.format(
                scenario, seed))
    require(r.checksum(list(case.hashes)) == r.checksum(hashes),
            'new case input reference differs: {}/{}'.format(scenario, seed))


def execute(case, job, weight, identity, gate, reference_binding, config):
    """Execute or resume one Phase-1.1 chunk inside the new output namespace.

    ``r.execute`` consults module globals for every write.  Both ``r.OUT`` and
    the sibling phase1 module are patched for the whole call; the accepted
    runner's ``run()`` is never entered.
    """
    r = _r()
    scenario, seed, method = job
    require(scenario in HORIZONS and seed in SEEDS and method in NEW_METHODS,
            'invalid Phase-1.1 job: {!r}'.format(job))
    phase11 = _phase11_module()
    with patch.object(r, 'OUT', OUT), \
            patch.object(r, '_phase1_module', return_value=phase11):
        return r.execute(case, job, weight, identity, gate,
                         reference_binding, config)


def verify_new_chunk(receipt, job, identity, config, cases, weight,
                     reference_binding, p0_module=None, m3_module=None):
    """Re-verify one sealed Phase-1.1 chunk after execution or resume."""
    p0 = p0_module or _p0()
    m3 = m3_module or _m3()
    r = _r()
    scenario, seed, method = job
    path = OUT / receipt['path']
    m3.check_receipt(OUT, receipt, path)
    document = m3.read_sealed(path)
    require(document.get('job') == list(job),
            'new chunk job differs: ' + chunk_key(job))
    require(document.get('identity') == identity,
            'new chunk identity differs: ' + chunk_key(job))
    require(r._same(document.get('weight'), weight),
            'new chunk weight differs: ' + chunk_key(job))
    require(r._same(document.get('config'), config),
            'new chunk config differs: ' + chunk_key(job))
    require(document.get('reference') ==
            r._reference_signature(cases[scenario, seed], reference_binding),
            'new chunk reference differs: ' + chunk_key(job))
    m3.verify_gate(OUT, OUT, document['gate'])
    rows = document.get('records')
    r.verify_candidate(rows, job)
    original_job = ('S1' if scenario == 'legacy' else scenario, seed,
                    reference_method(scenario))
    original = restore(rows, original_job)
    r.verify_original(
        original, original_job, cases[scenario, seed].hashes, weight, method,
        p0_module=p0, m3_module=m3)
    _check_updates(original, scenario, chunk_key(job))
    return document


def assemble_chunks(old, new_identity, new_receipts):
    """Build the six-method/120-block science chunk map.

    Old blocks retain their original receipt and identity.  The two
    ``*_DropDuplicate`` groups are aliases of the sealed old Phase-1 methods;
    no old chunk is rewritten or re-sealed.
    """
    chunks = {}
    old_science = old['science']
    old_identity = old_science['identity']
    for scenario, seed, method in all_jobs():
        key = '{}/{}/{}'.format(scenario, seed, method)
        if method in NEW_METHODS:
            require(key in new_receipts, 'new receipt is missing: ' + key)
            chunks[key] = {
                'source': 'phase11',
                'chunk': new_receipts[key],
                'identity': new_identity,
                'source_method': method,
            }
            continue
        original = source_method(method)
        old_key = '{}/{}/{}'.format(scenario, seed, original)
        require(old_key in old_science['chunks'],
                'old chunk is missing: ' + old_key)
        chunks[key] = {
            'source': 'phase1',
            'chunk': old_science['chunks'][old_key],
            'identity': old_identity,
            'source_method': original,
        }
    require(len(chunks) == CHUNK_COUNT, 'science chunk product is incomplete')
    require(set(chunks) == {'{}/{}/{}'.format(*job) for job in all_jobs()},
            'science chunk keys differ')
    return chunks


def init_worker(log):
    _r().init_worker(log)


def run(workers):
    p0, m3, r = _p0(), _m3(), _r()
    m3.gpu_environment()
    require(Path.cwd() == p0.ROOT and OUT.resolve() == OUT
            and 1 <= workers <= 20, 'invalid project root or worker count')
    require(p0.ONLINE == ONLINE and p0.FAST == FAST,
            'P0 online/fastSD method names changed')
    require(tuple(r.METHODS) == OLD_METHODS,
            'accepted Phase-1 method matrix changed')

    # Read-only acceptance of the sealed old 80-job matrix.
    old = verify_old(p0, m3, r)
    print('sealed Phase-1 verified: 80 chunks, {} frames'.format(OLD_FRAME_COUNT),
          flush=True)

    invocation = OUT / 'invocations' / uuid4().hex
    gate = m3.run_gate(p0.ROOT, OUT, invocation)
    log = m3.verify_gate(OUT, OUT, gate)
    print(log.read_text(), flush=True)

    snapshot = m3.source_snapshot()
    cases, protocol, evidence, m2_sources = build_cases(
        p0, _advisor(), snapshot)
    weights = build_weights(p0)
    require(r._same(weights, old['weights']),
            'P0 weight manifest changed during Phase-1 verification')
    references, p0_science = build_references(
        p0, m3, cases, m2_sources, weights)
    require(p0_science.get('identity') == old['p0_science'].get('identity'),
            'P0 science identity changed')
    require(p0_science.get('identity') == old['inputs']['p0'].get('identity'),
            'P0 identity differs from the old Phase-1 inputs')

    # Formal cases must reproduce the sealed old per-frame inputs and bindings.
    for scenario in SCENARIOS:
        for seed in SEEDS:
            case = cases[scenario, seed]
            require(len(case.hashes) == HORIZONS[scenario],
                    'new case horizon differs: {}/{}'.format(scenario, seed))
            binding = references[scenario, seed]
            _check_reference_against_old(case, scenario, seed, binding, old)

    identity_doc = build_identity(
        _source_snapshot_for_identity(snapshot), cases, weights, references,
        p0_science, protocol, evidence, old['science'], old['inputs'])
    signature = r.checksum(identity_doc)
    m3.seal(OUT, invocation / 'inputs.json', identity_doc)
    print('Phase-1.1 inputs sealed for 40 jobs / {} frames'.format(FRAME_COUNT),
          flush=True)

    receipts, failures = {}, []
    with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context('spawn'),
            initializer=init_worker, initargs=(str(log),)) as pool:
        futures = {}
        for job in jobs():
            scenario, seed, method = job
            case = cases[scenario, seed]
            config = config_for(job, case, p0)
            future = pool.submit(
                execute, case, job, weights[seed], signature, gate,
                references[scenario, seed], config)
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
            'incomplete Phase-1.1 matrix: {}'.format(failures))
    require(set(receipts) ==
            {chunk_key(job) for job in jobs()},
            'Phase-1.1 receipt product differs')

    # Post-run seal, identity, config, input, weight and physical re-verification.
    for job in jobs():
        key = chunk_key(job)
        scenario, seed, _ = job
        verify_new_chunk(
            receipts[key], job, signature,
            config_for(job, cases[scenario, seed], p0), cases,
            weights[seed], references[scenario, seed], p0, m3)

    p0.sc.step2.recheck_rf(protocol)
    require(m3.source_snapshot() == snapshot,
            'experiment or protected sources changed during the run')

    chunks = assemble_chunks(old, signature, receipts)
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
        'phase1': {
            'science_sha256': OLD_SCIENCE_SHA,
            'identity': old['science']['identity'],
        },
        'methods': list(METHODS),
        'new_methods': list(NEW_METHODS),
        'aliases': dict(ALIASES),
        'updates': dict(EXPECTED_UPDATES),
    }
    m3.seal(OUT, SCIENCE, science)
    print('sealed', SCIENCE.relative_to(p0.ROOT), flush=True)
    return science


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--verify-reuse', action='store_true',
                        help='verify the sealed Phase-1 references offline; no CUDA')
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
