"""Phase 1 candidate-search ablation on the unchanged P0 closed-loop stack.

Formal entry point::

    python -B -u -m analysis.run_phase1_candidate_ablation --workers 16

The host must provide the pinned ``systemd/formal-gpu.env`` and the frozen RF
``PYTHONPATH``.  This module only orchestrates: every candidate treatment is a
real P0 trajectory rerun, wrapped in ``analysis.phase1_candidate_search``'s
``treatment`` context manager.  No network, loss, replay, physics, scoring or
solver code is replaced here.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import fcntl
import hashlib
import json
import math
import multiprocessing
import numbers
from pathlib import Path
import traceback
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ('results/v2_physical_scaling_20261205/'
              'phase1_candidate_ablation_5seed')
SCIENCE = OUT / 'science.json'
P0_SCIENCE_SHA = ('a822bfa7faf872e37c2d7d679e413fe438849e8c009b28e7333208'
                  'f1981681d6')

METHODS = ('Baseline', 'MultiScale', 'LoadAware', 'MultiScale_LoadAware')
SEEDS = (42, 123, 456, 789, 1000)
SCENARIOS = ('legacy', 'S1', 'S2', 'S3')
HORIZONS = {'legacy': 512, 'S1': 512, 'S2': 512, 'S3': 128}
PASS_WINDOW = (34, 108)
ONLINE = 'HierAttn_hybrid_b16_onlineSD'
FAST = 'HierAttn_hybrid_b16_fastSD'
JOB_COUNT = len(METHODS) * len(SEEDS) * len(SCENARIOS)
FRAME_COUNT = sum(HORIZONS[s] for s in SCENARIOS) * len(METHODS) * len(SEEDS)
SCHEMA = 'phase1-candidate-ablation-v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _p0():
    from analysis import p0_experiment as module
    return module


def _m3():
    from analysis import run_v2_milestone3_realistic as module
    return module


def _advisor():
    from analysis import run_v2_advisor_followup as module
    return module


def _phase1_module():
    """Delay the sibling work order so this module and its tests import alone."""
    from analysis import phase1_candidate_search as module
    require(tuple(module.METHODS) == METHODS,
            'phase1 candidate methods differ from the accepted matrix')
    require(callable(getattr(module, 'treatment', None)),
            'phase1 candidate module has no treatment context manager')
    return module


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    item = getattr(value, 'item', None)
    if callable(item):
        return _clean(item())
    if isinstance(value, float):
        require(math.isfinite(value), 'non-finite value in a sealed payload')
        return value
    raise ValueError('non-JSON value in a sealed payload: {!r}'.format(value))


def checksum(value):
    text = json.dumps(_clean(value), sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _is_bool(value):
    return isinstance(value, bool) or type(value).__name__ == 'bool_'


def _is_int(value):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_number(value):
    return (not isinstance(value, bool) and isinstance(value, numbers.Real)
            and math.isfinite(float(value)))


def _same(left, right):
    return _clean(left) == _clean(right)


def _leaves(value, where):
    if isinstance(value, list):
        require(bool(value), 'empty matrix in {}'.format(where))
        leaves = []
        for item in value:
            leaves.extend(_leaves(item, where))
        return leaves
    require(_is_number(value), 'non-numeric or non-list matrix in {}'.format(where))
    return [value]


def job_frames(job):
    require(job[0] in HORIZONS, 'unknown scenario {!r}'.format(job[0]))
    return HORIZONS[job[0]]


def jobs():
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for method in METHODS:
                yield scenario, seed, method


def chunk_path(job):
    scenario, seed, method = job
    require(scenario in HORIZONS and _is_int(seed) and seed in SEEDS
            and method in METHODS, 'invalid candidate job: {!r}'.format(job))
    return OUT / 'chunks' / scenario / 'seed{}'.format(seed) / (method + '.json')


def reference_method(scenario):
    require(scenario in SCENARIOS, 'unknown scenario {!r}'.format(scenario))
    return FAST if scenario == 'S3' else ONLINE


def validate_phase1(record, method):
    """Bind one frame's candidate instrumentation to its full treatment name."""
    require(method in METHODS, 'unknown candidate method: {!r}'.format(method))
    require(isinstance(record, dict), 'missing phase1 search record')
    required = ('method', 'pressure_bits', 'priority_station',
                'multiscale_triggered', 'load_proposed', 'load_unique',
                'load_index', 'first_kinds')
    missing = [key for key in required if key not in record]
    require(not missing, 'phase1 record is missing {}'.format(missing))
    require(record['method'] == method,
            'phase1 method {!r} differs from {!r}'.format(record['method'], method))
    require(isinstance(record['pressure_bits'], list)
            and all(_is_number(value) or isinstance(value, bool)
                    for value in record['pressure_bits']),
            'phase1 pressure_bits must be a numeric list')
    require(_is_int(record['priority_station']),
            'phase1 priority_station must be an int')
    for key in ('multiscale_triggered', 'load_proposed', 'load_unique'):
        require(_is_bool(record[key]), 'phase1 {} must be bool'.format(key))
    index = record['load_index']
    require(index is None or (_is_int(index) and index >= 0),
            'phase1 load_index must be a nonnegative int or None')
    require(record['load_unique'] == (index is not None),
            'phase1 load_unique and load_index disagree')
    if record['load_unique']:
        require(record['load_proposed'], 'unique load action was never proposed')
    kinds = record['first_kinds']
    require(isinstance(kinds, list)
            and all(kind in ('prefix', 'load') for kind in kinds),
            'phase1 first_kinds must contain only prefix/load')
    if 'first_counts' in record and record['first_counts'] is not None:
        counts = record['first_counts']
        require(isinstance(counts, list)
                and all(_is_int(count) and count >= 0 for count in counts),
                'phase1 first_counts must be a nonnegative int list')
        require(len(counts) == len(kinds),
                'phase1 first_counts and first_kinds lengths differ')
    return record


def candidate_view(row):
    """Validate and normalize the charged candidate masks and scores."""
    search = row.get('search_record')
    require(isinstance(search, dict), 'frame has no search record')
    count = row.get('candidate_count')
    require(_is_int(count) and 1 <= count <= 16,
            'candidate_count must be in [1, 16]')
    require(_is_int(search.get('used')) and search['used'] == count,
            'candidate ledger used differs from candidate_count')
    budget = search.get('budget')
    require(_is_int(budget) and 1 <= budget <= 16 and count <= budget,
            'candidate budget is invalid')
    if 'search_limit' in search:
        limit = search['search_limit']
        require(_is_int(limit) and count <= limit <= 16,
                'candidate search limit is invalid')
    path = search.get('candidate_path')
    require(isinstance(path, list) and len(path) == count,
            'candidate path length differs from candidate_count')
    masks, scores = [], []
    for entry in path:
        require(isinstance(entry, dict) and 'b' in entry and 'active_score' in entry,
                'candidate entry lacks a mask or score')
        mask = _clean(entry['b'])
        score = entry['active_score']
        require(_is_number(score), 'candidate score is not finite')
        masks.append(mask)
        scores.append(float(score))
    require(len({checksum(mask) for mask in masks}) == count,
            'duplicate candidate masks in one frame')
    selected = _clean(row['action']['b'])
    active = row.get('active_score')
    require(_is_number(active), 'selected active_score is not finite')
    require(any(_same(mask, selected) and score == float(active)
                for mask, score in zip(masks, scores)),
            'selected action is absent from the scored candidate ledger')
    require(min(scores) == float(active),
            'selected candidate is not the minimum true-DPP score')
    return {'count': count, 'masks': masks, 'scores': scores}


def _check_action(row):
    action = row.get('action')
    require(isinstance(action, dict)
            and all(key in action for key in ('b', 'l', 'f_bs', 'f_sat')),
            'frame lacks the committed action')
    for key in ('b', 'l'):
        leaves = _leaves(action[key], 'action.' + key)
        require(all(_is_int(value) and value in (0, 1) for value in leaves),
                'action.{} is not a binary mask'.format(key))
    for key in ('f_bs', 'f_sat'):
        leaves = _leaves(action[key], 'action.' + key)
        require(all(_is_number(value) and value >= 0 for value in leaves),
                'action.{} has a negative frequency'.format(key))


def verify_original(rows, original_job, hashes, weight, candidate_method, *,
                    p0_module=None, m3_module=None):
    """Audit the untouched P0 rows before they are relabelled for this matrix."""
    require(candidate_method in METHODS, 'unknown candidate method')
    require(original_job[0] in ('S1', 'S2', 'S3'), 'invalid P0 arm')
    require(len(rows) == len(hashes), 'row/input length differs')
    if p0_module is not None:
        p0_module.verify(rows, original_job, hashes, weight)
    for index, (row, digest) in enumerate(zip(rows, hashes)):
        where = '{} frame {}'.format(original_job, index)
        require(row.get('frame') == index
                and row.get('scenario') == original_job[0]
                and row.get('seed') == original_job[1]
                and row.get('method') == original_job[2],
                'row identity differs at ' + where)
        require(row.get('exogenous_hash') == digest,
                'exogenous input hash differs at ' + where)
        require(row.get('upper_objective_mode') == 'true_dpp'
                and bool(row.get('true_dpp_accepted')) is True,
                'true-DPP acceptance differs at ' + where)
        require(not any(_clean(row.get('physical_violations') or {}).values())
                and not any(_clean(row.get('physical_raw_excess') or {}).values()),
                'physical violation at ' + where)
        require(bool(row.get('online_adaptation_enabled')) is True,
                'candidate treatment did not keep online adaptation enabled at ' + where)
        _check_action(row)
        validate_phase1(row.get('search_record', {}).get('phase1'), candidate_method)
        candidate_view(row)
        updates = row.get('online_updates')
        require(_is_int(updates) and updates >= 0,
                'invalid online update count at ' + where)
        if original_job[0] == 'S3' and updates:
            require(PASS_WINDOW[0] <= index < PASS_WINDOW[1],
                    'fastSD updated outside the pass window at ' + where)
        if index:
            require(rows[index - 1].get('after_state_hash') == row.get('state_hash'),
                    'broken committed state chain at ' + where)
    if weight is not None:
        require(all(key in weight for key in ('tensor_sha256', 'seed')),
                'invalid checkpoint binding')
        require(rows[0].get('initial_parameter_sha256') == weight['tensor_sha256'],
                'initial tensor does not match the P0 binding')
        if m3_module is not None:
            m3_module.validate_tensors(rows, weight, original_job, frozen=False)


def relabel(rows, job):
    scenario, seed, method = job
    return [dict(row, scenario=scenario, seed=seed, method=method) for row in rows]


def restore(rows, original_job):
    scenario, seed, method = original_job
    return [dict(row, scenario=scenario, seed=seed, method=method) for row in rows]


def verify_candidate(rows, job):
    scenario, seed, method = job
    require(scenario in HORIZONS and seed in SEEDS and method in METHODS,
            'invalid candidate job')
    require(len(rows) == HORIZONS[scenario], 'candidate horizon differs')
    for index, row in enumerate(rows):
        where = '{} frame {}'.format(job, index)
        require(row.get('scenario') == scenario and row.get('seed') == seed
                and row.get('method') == method and row.get('frame') == index,
                'candidate row identity differs at ' + where)
        validate_phase1(row.get('search_record', {}).get('phase1'), method)
        _check_action(row)
        candidate_view(row)


def compare_reference(rows, reference, job):
    """Require byte-for-byte decision parity with the accepted P0 arm."""
    require(len(rows) == len(reference), 'reference length differs: {}'.format(job))
    fields = ('exogenous_hash', 'action', 'active_score', 'after_state_hash',
              'parameter_sha256_after', 'online_updates')
    for index, (row, expected) in enumerate(zip(rows, reference)):
        where = '{} frame {}'.format(job, index)
        for field in fields:
            require(_same(row.get(field), expected.get(field)),
                    'P0 baseline mismatch at {}: {}'.format(where, field))
        left, right = candidate_view(row), candidate_view(expected)
        require(left['count'] == right['count'],
                'P0 candidate count differs at ' + where)
        require(_same(left['masks'], right['masks']),
                'P0 candidate masks differ at ' + where)
        require(_same(left['scores'], right['scores']),
                'P0 candidate scores differ at ' + where)
    return True


def checkpoint_key(job, identity, config, weight, reference):
    return {
        'job': [job[0], job[1], job[2]],
        'identity': identity,
        'config': _clean(config),
        'weight': _clean(weight),
        'reference': _clean(reference),
    }


def validate_checkpoint(doc, key):
    require(isinstance(doc, dict), 'checkpoint is not an object')
    require(_clean(doc.get('job')) == key['job'], 'checkpoint job differs')
    for field in ('identity', 'config', 'weight', 'reference'):
        require(_same(doc.get(field), key[field]),
                'checkpoint {} differs'.format(field))
    require(isinstance(doc.get('gate'), dict), 'checkpoint gate credential is missing')
    require(isinstance(doc.get('records'), list), 'checkpoint records are missing')
    return doc


def _reference_signature(case, binding):
    source = binding['receipt'] if binding['kind'] == 'p0' else binding['source']
    return checksum({'inputs': checksum(list(case.hashes)), 'source': source})


def load_p0_reference(binding, hashes, p0_module, m3_module):
    require(binding['kind'] == 'p0', 'not a P0 reference binding')
    original = (binding['scenario'], binding['seed'], binding['method'])
    path = m3_module.check_receipt(p0_module.OUT, binding['receipt'],
                                   p0_module.chunk(original))
    doc = m3_module.read_sealed(path)
    require(doc.get('job') == list(original), 'P0 reference job differs')
    require(doc.get('identity') == binding['p0_identity'],
            'P0 reference identity differs')
    require(doc.get('reference') == checksum(list(hashes)),
            'P0 reference inputs differ')
    require(len(doc.get('records', ())) == len(hashes),
            'P0 reference length differs')
    return doc['records']


def build_cases(p0_module, advisor_module, sources):
    cases, m2_sources = {}, {}
    for seed in SEEDS:
        rows, source = advisor_module.archived('legacy', seed)
        require(len(rows) >= HORIZONS['legacy'],
                'legacy archive is shorter than 512 frames')
        case = advisor_module.case_for('legacy', seed, rows, HORIZONS['legacy'])
        require(case.scenario == 'legacy' and case.seed == seed
                and len(case.workloads) == HORIZONS['legacy'],
                'legacy case identity differs')
        cases['legacy', seed] = case
        m2_sources[seed] = source
    for scenario in ('S1', 'S2'):
        for seed in SEEDS:
            case = p0_module.sc.legacy_case(scenario, seed, HORIZONS[scenario])
            require(case.scenario == scenario and case.seed == seed,
                    'legacy scenario case identity differs')
            cases[scenario, seed] = case
    rf, protocol, evidence = p0_module.sc.rf_cases(p0_module.ROOT, sources)
    require(set(rf) == set(SEEDS), 'RF cases do not cover the five seeds')
    for seed in SEEDS:
        case = rf[seed]
        require(case.scenario == 'S3' and case.seed == seed
                and len(case.workloads) == HORIZONS['S3'],
                'RF case identity differs')
        cases['S3', seed] = case
    return cases, protocol, evidence, m2_sources


def build_weights(p0_module):
    manifest = p0_module.manifest()
    return {seed: manifest['identity']['weights']['HierAttn/seed{}'.format(seed)]
            for seed in SEEDS}


def build_references(p0_module, m3_module, cases, m2_sources, weights):
    path = p0_module.OUT / 'science.json'
    require(_file_sha256(path) == P0_SCIENCE_SHA, 'P0 science.json SHA-256 changed')
    science = m3_module.read_sealed(path)
    require(len(science.get('chunks', {})) == 90, 'P0 chunk product is incomplete')
    m3_module.verify_gate(p0_module.OUT, p0_module.OUT, science['gate'])
    references = {}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            method = reference_method(scenario)
            case = cases[scenario, seed]
            if scenario == 'legacy':
                binding = {
                    'kind': 'archive',
                    'scenario': scenario,
                    'seed': seed,
                    'method': method,
                    'source': m2_sources[seed],
                    'weight': weights[seed],
                }
            else:
                original = (scenario, seed, method)
                key = '{}/{}/{}'.format(scenario, seed, method)
                require(key in science['chunks'],
                        'P0 reference chunk is absent: ' + key)
                receipt = science['chunks'][key]
                expected = p0_module.chunk(original)
                m3_module.check_receipt(p0_module.OUT, receipt, expected)
                doc = m3_module.read_sealed(expected)
                require(doc.get('job') == list(original),
                        'P0 reference job differs: ' + key)
                require(doc.get('identity') == science['identity'],
                        'P0 reference identity differs: ' + key)
                require(doc.get('reference') == checksum(list(case.hashes)),
                        'P0 reference inputs differ: ' + key)
                require(len(doc.get('records', ())) == HORIZONS[scenario],
                        'P0 reference length differs: ' + key)
                binding = {
                    'kind': 'p0',
                    'scenario': scenario,
                    'seed': seed,
                    'method': method,
                    'receipt': receipt,
                    'p0_identity': science['identity'],
                    'weight': doc['weight'],
                }
            require(binding['weight'] == weights[seed],
                    'P0 reference weight differs: {}/{}'.format(scenario, seed))
            references[scenario, seed] = binding
    return references, science


def _run_case(case, scenario):
    return replace(case, scenario='S1') if scenario == 'legacy' else case


def config_for(job, case, p0_module):
    scenario = job[0]
    method = reference_method(scenario)
    name, cfg, _ = p0_module.configure(_run_case(case, scenario), method)
    require(name == method, 'P0 configuration changed the source method name')
    require(cfg.K_p == p0_module.sc.BASE_V
            and cfg.upper_objective_mode == 'true_dpp'
            and cfg.completion_accounting_mode == 'unified'
            and cfg.completion_tolerance_bits == 1e-6
            and cfg.online_training_enabled is True,
            'P0 physical, objective or accounting configuration differs')
    expected_resource = ('single_sat_shared' if scenario == 'S3'
                         else 'multi_sat_ledger')
    require(cfg.sat_resource_model == expected_resource,
            'satellite resource model differs')
    config = {key: getattr(cfg, key, None) for key in p0_module.CONFIG_KEYS}
    config['K_p'] = cfg.K_p
    return _clean(config)


def build_identity(sources, cases, weights, references, p0_science,
                   protocol, evidence):
    inputs = {}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            case = cases[scenario, seed]
            inputs['{}/{}'.format(scenario, seed)] = {
                'frames': len(case.workloads),
                'hashes': list(case.hashes),
                'reference_sha256': checksum(list(case.hashes)),
                'pass_window': list(PASS_WINDOW) if scenario == 'S3' else None,
            }
    reference_manifest = {}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            binding = references[scenario, seed]
            source = (binding['receipt'] if binding['kind'] == 'p0'
                      else binding['source'])
            reference_manifest['{}/{}'.format(scenario, seed)] = {
                'kind': binding['kind'],
                'method': binding['method'],
                'source': source,
            }
    return _clean({
        'schema': SCHEMA,
        'methods': list(METHODS),
        'seeds': list(SEEDS),
        'scenarios': {scenario: {'frames': HORIZONS[scenario],
                                 'reference_method': reference_method(scenario)}
                      for scenario in SCENARIOS},
        'jobs': [list(job) for job in jobs()],
        'sources': {key: value for key, value in sources.items()
                    if not key.startswith('tests/')},
        'weights': {'HierAttn/seed{}'.format(seed): weights[seed]
                    for seed in SEEDS},
        'inputs': inputs,
        'references': reference_manifest,
        'p0': {
            'science_sha256': P0_SCIENCE_SHA,
            'identity': p0_science['identity'],
            'chunks': {'{}/{}/{}'.format(scenario, seed, value['method']):
                       value['receipt']
                       for (scenario, seed), value in references.items()
                       if value['kind'] == 'p0'},
        },
        'rf_protocol_sha256': checksum(protocol),
        'rf_evidence_sha256': checksum(evidence),
        'pass_window': list(PASS_WINDOW),
    })


def execute(case, job, weight, identity, gate, reference_binding, config):
    p0, m3 = _p0(), _m3()
    scenario, seed, method = job
    original_job = ('S1' if scenario == 'legacy' else scenario, seed,
                    reference_method(scenario))
    path = chunk_path(job)
    reference = _reference_signature(case, reference_binding)
    key = checkpoint_key(job, identity, config, weight, reference)
    require(reference_binding.get('weight') == weight,
            'reference weight differs for {}'.format(job))
    cached = path.exists()
    if cached:
        doc = m3.read_sealed(path)
        validate_checkpoint(doc, key)
        m3.verify_gate(OUT, OUT, doc['gate'])
        rows = doc['records']
        verify_candidate(rows, job)
        original = restore(rows, original_job)
    else:
        model = p0.bound_model(p0.M2, weight) if weight is not None else None
        phase1 = _phase1_module()
        with phase1.treatment(method):
            original = list(p0.trajectory(_run_case(case, scenario),
                                          original_job[2], model))
        rows = None
    # Only the Baseline arm is held byte-for-byte to a P0 reference.  Treatment
    # arms are legitimate reruns and need not reproduce the reference action.
    reference_rows = (load_p0_reference(reference_binding, case.hashes, p0, m3)
                      if method == 'Baseline' and reference_binding['kind'] == 'p0'
                      else None)
    verify_original(original, original_job, case.hashes, weight, method,
                    p0_module=p0, m3_module=m3)
    if reference_rows is not None:
        compare_reference(original, reference_rows, job)
    if not cached:
        rows = relabel(original, job)
        verify_candidate(rows, job)
        m3.seal(OUT, path, {
            'job': list(job),
            'identity': identity,
            'config': config,
            'weight': weight,
            'reference': reference,
            'gate': gate,
            'records': _clean(p0.policy._archive_comparison_value(rows)),
        })
    return m3.receipt(OUT, path)


def init_worker(log):
    _p0().init_worker(log)


def run(workers):
    p0, m3, advisor = _p0(), _m3(), _advisor()
    m3.gpu_environment()
    require(Path.cwd() == p0.ROOT and OUT.resolve() == OUT
            and 1 <= workers <= 20, 'invalid project root or worker count')
    require(p0.ONLINE == ONLINE and p0.FAST == FAST,
            'P0 online/fastSD method names changed')
    invocation = OUT / 'invocations' / uuid4().hex
    gate = m3.run_gate(p0.ROOT, OUT, invocation)
    log = m3.verify_gate(OUT, OUT, gate)
    print(log.read_text(), flush=True)
    sources = m3.source_snapshot()
    cases, protocol, evidence, m2_sources = build_cases(p0, advisor, sources)
    weights = build_weights(p0)
    references, p0_science = build_references(p0, m3, cases, m2_sources, weights)
    identity_doc = build_identity(sources, cases, weights, references, p0_science,
                                  protocol, evidence)
    signature = checksum(identity_doc)
    m3.seal(OUT, invocation / 'inputs.json', identity_doc)
    print('P0 inputs verified for 15 archived scenarios/seeds', flush=True)
    receipts, failures = {}, []
    with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context('spawn'),
            initializer=init_worker, initargs=(str(log),)) as pool:
        futures = {}
        for job in jobs():
            scenario, seed, _ = job
            config = config_for(job, cases[scenario, seed], p0)
            future = pool.submit(execute, cases[scenario, seed], job,
                                 weights[seed], signature, gate,
                                 references[scenario, seed], config)
            futures[future] = job
        for future in as_completed(futures):
            job = futures[future]
            key = '{}/{}/{}'.format(*job)
            try:
                receipts[key] = future.result()
                print('DONE', len(receipts), key, flush=True)
            except Exception as exc:
                traceback.print_exc()
                failures.append((key, str(exc)))
                print('FAILED', key, exc, flush=True)
    require(not failures and len(receipts) == JOB_COUNT,
            'incomplete candidate matrix: {}'.format(failures))
    require(set(receipts) == {'{}/{}/{}'.format(*job) for job in jobs()},
            'candidate receipt product differs')
    p0.sc.step2.recheck_rf(protocol)
    require(m3.source_snapshot() == sources,
            'candidate or protected sources changed during the run')
    science = {
        'schema': SCHEMA,
        'identity': signature,
        'gate': gate,
        'chunks': receipts,
        'inputs': m3.receipt(OUT, invocation / 'inputs.json'),
        'p0_science': {'sha256': P0_SCIENCE_SHA,
                       'identity': p0_science['identity']},
    }
    m3.seal(OUT, SCIENCE, science)
    print('sealed', SCIENCE.relative_to(p0.ROOT), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.workers)


if __name__ == '__main__':
    main()
