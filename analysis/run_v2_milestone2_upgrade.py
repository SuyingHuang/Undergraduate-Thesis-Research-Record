"""Four-phase Path B Milestone 2 benchmark and scientifically checked recovery."""
from __future__ import annotations

import argparse
from collections import deque
from copy import copy
from itertools import accumulate, count
from dataclasses import asdict, dataclass
from importlib import import_module
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from analysis import run_v2_physical_step2_benchmark as step2
from analysis import run_v2_physical_v_sweep as step1
from analysis import v2_milestone2_offline as offline
from analysis import v2_milestone2_report as report

SCHEMA = 'v2-physical-milestone2-v1'
STEP2_SHA = '5748f2a96e9f213cf281e31dd4baf8f3e6a9ba60dc09d8a0fd83090ee0ad88b0'
OUTPUT_RELATIVE = step1.OUTPUT_RELATIVE.with_name('milestone2_algo_upgrade_5seed')
ORIGIN = '01a24508-1968-7953-898b-876762a507b0'
LOCAL_BASE = 'deffad4'
GPU_UUID = 'GPU-9bd37703-4d1f-1565-6e12-6630229223e5'
BASE_V = step2.BASE_V
POLICY_MODULE = 'analysis.v2_hybrid_search'
POLICY_SOURCE = 'analysis/v2_hybrid_search.py'
ACTOR_MODULE = 'core.models.v2_actors'
ACTOR_SOURCE = 'core/models/v2_actors.py'
NEIGHBOR_BATCH_SIZE = 10
RESMLP, LOCAL, HIER, HYBRID, FLAGSHIP = (
    'Arch1_ResMLP_topk_b16', 'Arch2_LocalEquiv_topk_b16', 'Arch4_HierAttn_topk_b16',
    'Arch4_HierAttn_hybrid_b16', 'Arch4_HierAttn_hybrid_b16_onlineSD')
NEW_METHODS = (RESMLP, LOCAL, HIER, HYBRID, FLAGSHIP)
ARCHITECTURE = dict(zip(NEW_METHODS, ('ResMLP', 'LocalEquiv', 'HierAttn', 'HierAttn', 'HierAttn')))
BUDGET = dict.fromkeys(NEW_METHODS, 16)
ARCHIVED_METHODS = (step1.LINEAR, 'COB', 'MTD', step2.HEURISTIC, step2.CLIMB, step2.B16, step2.NATIVE)
UNIFIED_METHODS = (*NEW_METHODS, *ARCHIVED_METHODS)
PARETO_METHODS = (step1.LINEAR, step1.NATIVE, step2.B16, step2.B16_LINEAR, FLAGSHIP)
UNIFIED_ARCHIVE_SOURCES = {
    arm: {method: 'step1' if (arm, method) == ('legacy', step1.LINEAR) else 'step2'
          for method in ARCHIVED_METHODS} for arm in step2.HORIZONS}
PARETO_ARCHIVE_SOURCES = {
    method: 'step1' if method in step1.METHODS else 'step2'
    for method in PARETO_METHODS if method != FLAGSHIP}
LABELS = {RESMLP: 'ResMLP Top-k b16', LOCAL: 'LocalEquiv Top-k b16', HIER: 'HierAttn Top-k b16',
          HYBRID: 'HierAttn hybrid b16', FLAGSHIP: 'HierAttn hybrid b16 online SD',
          step2.B16: 'DeepSets Top-k b16', step2.B16_LINEAR: 'DeepSets Top-k b16 G1',
          step2.CLIMB: 'C true DPP b16', step2.NATIVE: 'LDA true DPP', step1.LINEAR: 'LDA G1'}
PHASES = ('offline', 'phase1', 'profile', 'phase3')
ONLINE_RECIPE = {'warmup_labels': 64, 'update_every_completed_frames': 8, 'capacity': 512,
                 'batch_size': 64, 'optimizer': 'Adam', 'learning_rate': .0003, 'clip_norm': 1.,
                 'retention': 'FIFO of eligible committed frames',
                 'corrected_label': 'verified search_record.successful_moves > 0',
                 'corrected_priority_slots': 32, 'rf_updates': 0}
CACHE_COUNTERS = ('requested', 'hits', 'misses', 'coalesced')
GPU_POLL_SECONDS = 2
require = step2.require


@dataclass(frozen=True)
class Plan:
    stage: str
    seeds: tuple
    values: tuple
    legacy_frames: int
    rf_frames: int
    epochs: int

    @property
    def phase1(self):
        return tuple((arm, seed, method) for arm in step2.HORIZONS
                     for seed in self.seeds for method in NEW_METHODS)

    @property
    def phase3(self):
        return tuple((value, seed, FLAGSHIP) for value in self.values for seed in self.seeds)


def plan_for(stage):
    if stage == 'run':
        return Plan(stage, step1.SEEDS, step1.VALUES, 512, 128, offline.EPOCHS)
    require(stage == 'smoke', f'unknown stage: {stage}')
    return Plan(stage, (42,), (.1, BASE_V), 96, 128, 1)


def stage_output(stage, project_root):
    plan_for(stage)
    project = Path(project_root)
    require(project.is_absolute() and project.is_dir() and project.resolve() == project
            and not {'results', 'weights'}.intersection(project.parts),
            f'expected an explicit canonical project root: {project}')
    experiment = project / OUTPUT_RELATIVE
    root = experiment / 'smoke' if stage == 'smoke' else experiment
    require(experiment.resolve() == experiment and root.resolve() == root,
            f'symlink in Milestone 2 output path: {root}')
    return project, experiment, root


def checked_archive(project, relative, expected_sha):
    root = project / relative
    path = root / 'manifest.json'
    receipt = step2.file_receipt(root, path)
    require(receipt['sha256'] == expected_sha, f'archive manifest SHA-256 differs: {path}')
    doc = step2.read_json(path)
    require(doc['status'] == 'complete' and doc['identity']['stage'] == 'run'
            and step2.checksum(doc['identity']) == doc['identity_sha256'],
            f'archive is incomplete or its identity failed: {path}')
    identity = step2.check_receipt(root, doc['identity_receipt'])
    require(step2.read_sealed(identity) == doc['identity'], f'archive identity differs: {identity}')
    return root, doc, receipt


class Archives:
    """Read original receipts, including Step 2 Phase 1's recovered attempt."""

    def __init__(self, project, sources):
        self.one_root, self.one, self.one_receipt = checked_archive(
            project, step1.OUTPUT_RELATIVE, step2.STEP1_SHA)
        self.two_root, self.two, self.two_receipt = checked_archive(
            project, step2.OUTPUT_RELATIVE, STEP2_SHA)
        self.one_jobs = step2.archive_index(self.one)
        phase1, phase3, gates = (self.two[key] for key in ('phase1', 'phase3', 'gates'))
        require(self.two['schema'] == step2.SCHEMA and gates['phase1_chunks'] == 90
                and gates['phase3_chunks'] == 70 and gates['canonical_cases'] == 35
                and gates['zero_physical_excess'] and self.two['identity']['host_gpu']['gate']['status'] == 'PASS',
                'Step 2 is not an accepted complete run')
        archived_sources = step2.protected_sources(self.one['identity']['source_sha256'])
        require(all(sources.get(path) == sha for path, sha in archived_sources.items()),
                'an accepted core, KKT, utility or configuration source changed')
        old_phase1 = phase1['recovery']['receipts']['identity']
        old_identity = step2.read_sealed(step2.check_receipt(self.two_root, old_phase1))
        self.phase1_identity = phase1['identity_sha256']
        require(step2.checksum(old_identity) == self.phase1_identity
                and old_identity['attempt'] == Path(phase1['attempt']).name
                and Path(old_phase1['path']).parent.as_posix() == phase1['attempt'],
                'Step 2 Phase 1 identity differs from the recovered attempt')
        step2.require_product((tuple(x['job']) for x in phase1['chunks']),
                              step2.plan_for('run').unified_jobs, 'archived Step 2 Phase 1')
        step2.require_product((tuple(x['job']) for x in phase3['chunks']),
                              step2.plan_for('run').ablation_jobs, 'archived Step 2 Phase 3')
        self.phase1 = {tuple(x['job']): x for x in phase1['chunks']}
        self.phase3 = {tuple(x['job']): x for x in phase3['chunks']}
        self.receipts = {'step1': {}, 'step2': {}}
        self.record('step1', self.one_receipt, self.one['identity_receipt'])
        self.record('step2', self.two_receipt, self.two['identity_receipt'], old_phase1)

    def record(self, archive, *receipts):
        for receipt in receipts:
            self.receipts[archive][receipt['path']] = receipt

    def legacy_references(self, evaluation):
        references = {}
        for value in step1.VALUES:
            for seed in step1.SEEDS:
                case = step1.case_id(value, seed)
                a = self.one['references'][case]
                path = self.one_root / self.one['attempt'] / 'references' / case / 'inputs.json'
                doc = step2.read_sealed(step2.check_receipt(self.one_root, a['receipt'], path))
                hashes = doc.pop('canonical_frame_hashes')
                reference = step2.checksum(hashes)
                step2.verify_reference(a, reference, case)
                require(doc == {k: v for k, v in a.items() if k != 'receipt'}
                        and doc['V'] == value and doc['seed'] == seed
                        and hashes == list(evaluation['legacy', seed]),
                        f'Step 1 canonical exogenous sequence differs: {case}')
                b = self.two['phase3']['references'][case]
                linked = step2.read_sealed(step2.check_receipt(self.two_root, b['receipt']))
                require(b['reference_sha256'] == reference and b['step1_reference_receipt'] == a['receipt']
                        and linked == {'V': value, 'seed': seed, 'reference_sha256': reference,
                                       'frame_hashes': hashes, 'step1_receipt': a['receipt']},
                        f'Step 2 canonical V sequence differs: {case}')
                references[case] = {'sha256': reference, 'step1': a['receipt'], 'step2': b['receipt']}
                self.record('step1', a['receipt'])
                self.record('step2', b['receipt'])
        return references

    def step2_rows(self, phase, job, value, hashes):
        is_phase1 = phase == 'phase1'
        item = self.phase1[job] if is_phase1 else self.phase3[value, job[1], job[2]]
        parent = self.two['phase1']['attempt'] if is_phase1 else self.two['attempt']
        identity = self.phase1_identity if is_phase1 else self.two['identity_sha256']
        weight = self.two['identity']['weights'][str(job[1])] if job[2] in step2.ACTOR_METHODS else None
        reference = step2.checksum(list(hashes))
        rows, elapsed, checks = step2.load_chunk(
            self.two_root, self.two_root / parent, identity, phase, job, value, reference,
            hashes, weight, {key: item[key] for key in ('audit', 'chunk')})
        require(checks == item['checks'] and (not is_phase1 or
                item['reference_sha256'] == reference and item['elapsed_seconds'] == elapsed),
                f'Step 2 audit differs from the accepted manifest: {job}/{value:g}')
        require([row['exogenous_hash'] for row in rows] == list(hashes),
                f'Step 2 chunk did not play the independent exogenous reference: {job}/{value:g}')
        self.record('step2', item['chunk'], item['audit'])
        return rows

    def step1_rows(self, value, seed, method, hashes):
        job = value, seed, method
        item = self.one_jobs[job]
        rows = step2.archive_chunk(self.one_root, self.one_root / self.one['attempt'],
                                   self.one['identity_sha256'], job, item, step2.checksum(list(hashes)))
        require([row['exogenous_hash'] for row in rows] == list(hashes)
                and all((row['arm'], row['seed'], row['method'], row['frame'])
                        == ('legacy', seed, method, frame) for frame, row in enumerate(rows)),
                f'Step 1 chunk did not play the independent exogenous reference: {job}')
        self.record('step1', item['receipt'])
        return rows

    def verify_receipts(self):
        for root, archive in ((self.one_root, 'step1'), (self.two_root, 'step2')):
            for receipt in self.receipts[archive].values():
                step2.check_receipt(root, receipt)


def prepare(project, sources, plan, archives):
    import numpy as np

    specs, evaluation, rf = step2.prepare_specs(project, sources, step2.plan_for('run'))
    expected_pass = [34 <= frame < 108 for frame in range(128)]
    require(rf == archives.two['rf_frozen_protocol']
            and list(rf['pass_mask_first_128']) == expected_pass
            and all(np.array_equal(specs['rf', seed]['pass_mask'], expected_pass) for seed in step1.SEEDS),
            'frozen RF protocol, pass edges or 10 W reference changed')
    document = step2.evaluation_document(evaluation, rf)
    receipt = archives.two['identity']['evaluation_references']
    old = step2.read_sealed(step2.check_receipt(archives.two_root, receipt))
    require(old == document, 'independent per-frame inputs differ from the accepted Step 2 run')
    archives.record('step2', receipt)
    references = archives.legacy_references(evaluation)
    for seed in plan.seeds:
        for arm in step2.HORIZONS:
            cfg = specs[arm, seed]['cfg']
            require(cfg.resource_solver == 'coupled' and cfg.old_bs_policy == 'legacy',
                    f'accepted resource solver or old BS policy changed: {arm}, {seed}')
    return specs, evaluation, rf, document, references


def project_module(name, relative):
    module = import_module(name)
    path = step2.SOURCE / relative
    require(module.__spec__ is not None and module.__spec__.origin == str(path)
            and module.__file__ == str(path) and path.is_file() and path.resolve() == path,
            f'{name} must resolve to the canonical project source {path}')
    return module


def policy_module():
    module = project_module(POLICY_MODULE, POLICY_SOURCE)
    require(module.METHODS == NEW_METHODS and module.ARCHITECTURES == ARCHITECTURE
            and module.TOPK_METHODS == NEW_METHODS[:3] and module.BUDGET == 16
            and module.BASE_V == BASE_V and module.NEIGHBOR_BATCH_SIZE == NEIGHBOR_BATCH_SIZE
            and callable(module.run_trajectory) and callable(module.select_replay_indices),
            'reviewed policy interface differs from the fixed matrix')
    return module


def checkpoint_key(architecture, seed):
    return f'{architecture}/seed{seed}'


def key_for_chunk(arm, seed, method, value):
    return f'V={value:g}/{arm}/seed{seed}/{method}'


def exact_frames(job, actual, expected, *, prefix=False, rf_parity=False):
    if rf_parity:
        require(job[0] == 'rf' and job[2] == FLAGSHIP, 'RF parity needs the flagship RF job')
        actual = [dict(row, method=HYBRID) for row in actual]
    return step2.compare_frames(job, actual, expected, frames=len(actual), profile_prefix=prefix)


def expected_update(job, frame, replay_size=ONLINE_RECIPE['warmup_labels']):
    completed = frame + 1
    return int(job[0] == 'legacy' and job[2] == FLAGSHIP
               and replay_size >= ONLINE_RECIPE['warmup_labels']
               and completed >= ONLINE_RECIPE['warmup_labels']
               and completed % ONLINE_RECIPE['update_every_completed_frames'] == 0)


def check_weight_transition(row, before, update, where):
    require('parameter_sha256_before' in row and 'parameter_sha256_after' in row,
            f'missing pre/post tensor hashes: {where}')
    first, after = row['parameter_sha256_before'], row['parameter_sha256_after']
    require(first == before and step2.is_sha(after) and (after != first) == bool(update),
            f'invalid weight transition: {where}')
    return after


def validate_candidate_ledger(row, decoder, b, method, where):
    import numpy as np

    search, used = row['search_record'], row['candidate_count']
    batches, path, events = (search[key] for key in ('evaluated_batches', 'candidate_path', 'events'))
    audit = row['candidate_audit']
    zero_fields = ('reserved_fallback', 'fallback_used', 'truncated', 'duplicate_inputs',
                   'cache_hits', 'direct_used')
    require(type(used) is int and 1 <= used <= BUDGET[method] == search['budget'] == search['search_limit']
            and used == search['used'] == search['search_used'] == len(path)
            and len(batches) == len(events) == search['rounds']
            and all(type(size) is int and size > 0 for size in batches) and sum(batches) == used
            and not any(search[key] for key in zero_fields)
            and not any(row.get(key, False) for key in ('fallback_selected', 'heuristic_selected'))
            and row['fallback_winner'] is None and not audit['evaluated']
            and not audit['baseline_selected'] and search['fallback'] == audit,
            f'candidate budget, heuristic or fallback gate failed: {where}')
    masks = [np.asarray(entry['b']) for entry in path]
    require(all(decoder.is_legal(mask) for mask in masks), f'illegal candidate mask: {where}')
    keys = [mask.astype(np.int8).tobytes() for mask in masks]
    require(len(set(keys)) == used, f'duplicate candidate mask: {where}')
    scores = [entry['active_score'] for entry in path]
    optional = [decoder.optional_count(mask) for mask in masks]
    mandatory = int(decoder.forced_leo.sum())
    require(all(math.isfinite(score) for score in scores)
            and [entry['optional_k'] for entry in path] == search['candidate_optional_cardinalities'] == optional
            and search['candidate_cardinalities'] == [k + mandatory for k in optional]
            and row['active_score'] == min(scores),
            f'candidate scores or cardinalities differ: {where}')
    for event, size, stop in zip(events, batches, accumulate(batches), strict=True):
        require(event['phase'] == 'search' and event['scored'] is True
                and event['requested'] == event['new'] == size and event['used_after'] == stop
                and event['best_after'] == min(scores[:stop])
                and not any(event[key] for key in ('cache_hits', 'duplicate_inputs', 'truncated')),
                f'candidate scoring event differs: {where}')

    first_stop = batches[0]
    first = min(range(first_stop), key=lambda i: (scores[i], keys[i]))
    require(search['initial_G1'] == scores[first]
            and row['first_batch_optional_k'] == optional[first]
            and row['first_batch_k'] == optional[first] + mandatory
            and all(entry['move'] == 'prefix' and entry['parent_b'] is None
                    and entry['parent_active_score'] is None and entry['accepted_move'] is False
                    for entry in path[:first_stop]),
            f'initial prefix ledger differs: {where}')
    accepted_moves = 0
    if method in NEW_METHODS[:3]:
        first_batch = decoder.first_batch(BUDGET[method])
        second_batch = decoder.second_batch(first_batch, masks[first])
        expected = first_batch + second_batch
        winner = min(range(used), key=lambda i: (scores[i], keys[i]))
        require(batches == [len(first_batch)] + ([len(second_batch)] if second_batch else [])
                and keys == [mask.tobytes() for mask in expected]
                and all(entry['move'] == 'topk_second_batch' and entry['parent_b'] == path[first]['b']
                        and entry['parent_active_score'] == scores[first] and entry['accepted_move'] is False
                        for entry in path[first_stop:])
                and search['climb_used'] == search.get('successful_moves', 0) == 0
                and search['stop_reason'] == 'ranked_actions_scored'
                and search['selected_kind'] == ('scored_prefix' if winner == first else 'boundary_neighbor'),
                f'Top-k b16 decoder ledger differs: {where}')
    else:
        available = len(decoder.ranking)
        k = min(available, max(0, round(search['forecast_total_leo']) - mandatory))
        sizes = list(dict.fromkeys(min(available, max(0, size)) for size in (0, k - 1, k, k + 1, k + 2)))
        neighbors = search['neighbor_batches']
        require(search['forecast_optional_k'] == k and optional[:first_stop] == sizes
                and search['prefix_optional_cardinalities'] == sizes
                and keys[:first_stop] == [decoder.prefix(size).tobytes() for size in sizes]
                and search['climb_used'] == used - first_stop
                and len(neighbors) == len(batches) - 1,
                f'hybrid prefix or batch ledger differs: {where}')
        winner, offset = first, first_stop
        for batch, size in zip(neighbors, batches[1:], strict=True):
            parent = winner
            require(batch['proposal_origin_b'] == path[parent]['b']
                    and batch['proposal_origin_active_score'] == scores[parent]
                    and batch['candidate_count'] == size <= NEIGHBOR_BATCH_SIZE,
                    f'hybrid neighbor origin or batch size differs: {where}')
            for i in range(offset, offset + size):
                entry = path[i]
                changed = masks[i] != masks[parent]
                stations, _ = np.where(changed)
                legal_move = (entry['move'] == 'flip' and len(stations) == 1
                              or entry['move'] == 'swap' and len(stations) == 2 and stations[0] != stations[1]
                              and sorted(masks[parent][changed]) == [0, 1]
                              and optional[i] == optional[parent])
                improved = scores[i] < scores[winner]
                require(legal_move and entry['parent_b'] == path[parent]['b']
                        and entry['parent_active_score'] == scores[parent]
                        and entry['incumbent_b'] == path[winner]['b']
                        and entry['incumbent_active_score'] == scores[winner]
                        and entry['accepted_move'] is improved,
                        f'hybrid neighbor move or improvement ledger differs: {where}')
                if improved:
                    winner = i
                    accepted_moves += 1
            offset += size
        require(type(search['successful_moves']) is int and search['successful_moves'] == accepted_moves
                and search['selected_kind'] == ('strict_improvement' if accepted_moves else 'scored_prefix')
                and search['stop_reason'] == ('budget_exhausted' if used == BUDGET[method]
                                              else 'neighbors_exhausted'),
                f'hybrid move or stop ledger differs: {where}')
    require(np.array_equal(b, masks[winner]) and row['active_score'] == scores[winner],
            f'committed mask differs from the audited search winner: {where}')
    return accepted_moves


def validate_cache_evidence(row, where):
    # The coupled BS cache counts station requests. The search ledger counts masks.
    ledgers = [value for record in (row, row['search_record']) for value in record.values()
               if isinstance(value, dict) and {'enabled', *CACHE_COUNTERS} <= value.keys()]
    require(len(ledgers) == 1, f'missing or ambiguous per-frame BS cache evidence: {where}')
    ledger, = ledgers
    counts = {key: ledger[key] for key in CACHE_COUNTERS}
    require(ledger['enabled'] is True and all(type(n) is int and n >= 0 for n in counts.values())
            and counts['requested'] == counts['hits'] + counts['misses'] + counts['coalesced']
            == 3 * row['candidate_count'],
            f'BS cache accounting differs from the audited unique candidate count: {where}')
    return counts


def validate_replay_batch(replay, rng, select_indices, evidence, where):
    frames, flags = zip(*replay, strict=True)
    draws = select_indices(rng, list(flags))
    require(type(draws) is list and len(draws) == ONLINE_RECIPE['batch_size']
            and all(type(i) is int and 0 <= i < len(replay) for i in draws)
            and len(set(draws)) == len(draws),
            f'invalid replay slots from the deterministic policy selector: {where}')
    corrected_count = sum(flags[i] for i in draws)
    priority = min(ONLINE_RECIPE['corrected_priority_slots'], sum(flags))
    require(isinstance(evidence, dict) and evidence['batch_frames'] == [frames[i] for i in draws]
            and type(evidence['corrected_batch_count']) is int
            and evidence['corrected_batch_count'] == corrected_count >= priority
            and math.isfinite(evidence['loss']) and evidence['loss'] >= 0,
            f'online update batch, corrected priority or loss differs: {where}')


def validate_new(job, value, spec, rows, hashes, weight, *, profile=False):
    import numpy as np
    from analysis.run_exp4_kp_pareto_ablation import nonnegative
    from analysis.run_formal_3x10_unified_5seed import LIMITS, strict_excess
    from analysis.scale_3x10_topk_decoder import TopKDecoder
    from analysis.scale_3x10_trajectory import hash_inputs
    from analysis.search_ablation import local_decisions
    from core.env import SAGINEnvironment

    arm, seed, method = job
    cfg = spec['cfg']
    require((cfg.K_p, cfg.objective_scaling_mode, cfg.Q_ref_phys, cfg.energy_weight_beta,
             cfg.resource_solver, cfg.old_bs_policy, cfg.paoi_ablation)
            == (value, 'physical', 12e6, 1.0, 'coupled', 'legacy', 'none'),
            f'wrong physical or legacy config: {job}')
    require(len(rows) == len(hashes) > 0 and (spec['pass_mask'] is not None) == (arm == 'rf')
            and (arm != 'rf' or len(spec['pass_mask']) == len(rows)), f'incomplete played input prefix: {job}')
    initial = weight['tensor_sha256']
    require(rows[0]['initial_parameter_sha256'] == initial and step2.is_sha(initial)
            and weight['seed'] == seed and weight['architecture'] == ARCHITECTURE[method],
            f'wrong matched-seed checkpoint: {job}')
    previous_hash, tensor_sha = None, initial
    shape = (cfg.I, cfg.J)
    before = (np.zeros(shape), np.zeros(shape), np.zeros(cfg.I))
    adaptation = arm == 'legacy' and method == FLAGSHIP
    replay = deque(maxlen=ONLINE_RECIPE['capacity'])
    rng = np.random.default_rng(seed)
    select_indices = policy_module().select_replay_indices if adaptation else None
    cache_totals = dict.fromkeys(CACHE_COUNTERS, 0)
    errors, operation_fractions, mixed_fractions, state_fractions = [], [], [], []
    for frame, (row, fingerprint) in enumerate(zip(rows, hashes, strict=True)):
        where = (*job, frame)
        require((row['arm'], row['seed'], row['method'], row['frame'], row['policy_seed'])
                == (arm, seed, method, frame, seed) and row['compute_device'] == 'cuda:0',
                f'frame identity, seed or pinned CUDA mismatch: {where}')
        require(row['exogenous_hash'] == hash_inputs(row) == fingerprint and step2.is_sha(fingerprint)
                and step2.is_sha(row['state_hash']) and step2.is_sha(row['after_state_hash'])
                and (previous_hash is None or previous_hash == row['state_hash']),
                f'exogenous input or committed state chain differs: {where}')
        previous_hash = row['after_state_hash']
        sat_ok = bs_ok = None
        if arm == 'rf':
            require(row['pass_available'] == bool(spec['pass_mask'][frame])
                    and row['reference_relay_tx_power_w'] == 10.0, f'RF pass or relay differs: {where}')
        workload = nonnegative(row['workload_bits'], shape, where, 'workload')
        plan = row['action']
        b, local, f_bs, f_sat = (nonnegative(plan[key], shape, where, key)
                                 for key in ('b', 'l', 'f_bs', 'f_sat'))
        leo = (local == 0) & (b == 0)
        require(np.isin(b, (0, 1)).all() and np.array_equal(local, local_decisions(cfg, workload))
                and row['local_users'] == int(local.sum()) and row['leo_users'] == int(leo.sum())
                and row['leo_users_by_bs'] == leo.sum(axis=1).tolist(),
                f'committed route or cardinality mismatch: {where}')
        if arm == 'rf':
            channels = row['channels']
            fit = SAGINEnvironment._platform_task_fits
            bs_ok = fit(SimpleNamespace(cfg=cfg), workload,
                        nonnegative(channels['R_bs_bps'], shape, where, 'R_bs_bps'),
                        nonnegative(channels['T_bs_prop_s'], shape, where, 'T_bs_prop_s'))
            sat_ok = fit(SimpleNamespace(cfg=cfg), workload,
                         nonnegative(channels['R_sat_bps'], shape, where, 'R_sat_bps'),
                         nonnegative(channels['T_prop_s'], shape, where, 'T_prop_s'))
            require(not np.any((local == 0) & (workload > 0) & np.where(leo, ~sat_ok, ~bs_ok)),
                    f'illegal RF route: {where}')
        ranking = row['search_record']['ranked_optional_flat_indices']
        eligible = TopKDecoder(np.zeros(shape), local, workload, sat_ok=sat_ok, bs_ok=bs_ok)
        require(all(type(i) is int for i in ranking) and sorted(ranking) == list(eligible.ranking),
                f'candidate ranking used unavailable or mandatory routes: {where}')
        ranks = np.zeros(shape)
        ranks.ravel()[ranking] = np.arange(len(ranking), 0, -1)
        decoder = TopKDecoder(ranks, local, workload, sat_ok=sat_ok, bs_ok=bs_ok)
        require(decoder.is_legal(b), f'committed mask violates canonical fixed route bits: {where}')
        for field in ('physical_violations', 'physical_raw_excess', 'solver_rounding_corrections',
                      'solver_rounding_max_raw_excess'):
            require(set(row[field]) == set(LIMITS) and not any(row[field].values()),
                    f'missing or nonzero physical ledger: {where}, {field}')
        energy = nonnegative(row['bs_node_energy_j'], (cfg.I,), where, 'BS energy')
        require(not any(strict_excess(row).values()) and bool(row['sat_node_frequency_hz'])
                and f_sat.sum() == row['sat_node_frequency_hz'][-1]
                and np.array_equal(f_bs.sum(axis=1), row['bs_node_frequency_hz'])
                and not np.any(f_bs[leo | (local == 1)]) and not np.any(f_sat[~leo]),
                f'allocated resources disagree with strict caps or committed routes: {where}')
        mandatory = int(decoder.forced_leo.sum())
        optional = decoder.optional_count(b)
        route_evidence = {'eligible_sat_mask': decoder.eligible.tolist(),
                          'forced_sat_mask': decoder.forced_leo.tolist(),
                          'forced_sat_users_count': mandatory, 'selected_optional_k': optional,
                          'eligible_sat_users': int(decoder.eligible.sum()),
                          'eligible_optional_users': len(ranking), 'selected_k': mandatory + optional,
                          'ranking_source': ARCHITECTURE[method]}
        require(all(row[field] == expected for field, expected in route_evidence.items()),
                f'route evidence or mandatory/optional cardinality differs: {where}')
        successful_moves = validate_candidate_ledger(row, decoder, b, method, where)
        for key, count in validate_cache_evidence(row, where).items():
            cache_totals[key] += count
        after = tuple(nonnegative(row['after'][key], dims, where, key) for key, dims in
                      (('Q_bs_bits', shape), ('Q_sat_bits', shape), ('E_BS_j', (cfg.I,))))
        require(row['backlog_total_mbit'] == float((after[0] + after[1]).sum() / 1e6)
                and row['bs_virtual_queue_j'] == row['after']['E_BS_j']
                and np.array_equal(after[2], np.maximum(0., before[2] + energy - cfg.E_max_BS)),
                f'committed backlog or energy debt differs: {where}')
        error = step2.validate_score(cfg, row, before, after, 'true_dpp', where)
        errors.append(error)
        witness = row['true_dpp_operation_roundoff']
        operation_fractions.append(error / witness['bound'] if witness['bound'] else 0.)
        mixed_fractions.append(error / witness['mixed_tolerance'])
        state_fractions.append(max(d / limit for d, limit in
                                   zip(witness['state_drift'], witness['state_limits'], strict=True)))
        before = after
        if adaptation and decoder.eligible.any():
            replay.append((frame, successful_moves > 0))
        update = expected_update(job, frame, len(replay))
        require(type(row['online_updates']) is int and row['online_updates'] == update
                and row['online_updates_shared'] == update and row['online_update_frame'] is bool(update)
                and row['online_updates_by_bs'] == [0] * cfg.I and row['replay_size'] == len(replay)
                and row['online_adaptation_enabled'] is adaptation,
                f'online update schedule or replay differs: {where}')
        evidence = row['online_update']
        if update:
            validate_replay_batch(replay, rng, select_indices, evidence, where)
        else:
            require(evidence is None, f'unauthorized online update evidence: {where}')
        tensor_sha = check_weight_transition(row, tensor_sha, update, where)
        endpoint_fields = ['decision_ms', 'training_ms', 'frame_elapsed_ms', 'cost_mean_seconds', 'scoring_ms']
        if profile:
            components = ('dnn_forward_ms', 'bs_opt_ms', 'leo_opt_ms', 'other_ms')
            endpoint_fields.extend(components)
            require(math.isclose(math.fsum(row[field] for field in components), row['decision_ms'],
                                 rel_tol=1e-12, abs_tol=1e-12),
                    f'profile components do not sum to decision time: {where}')
        require(all(math.isfinite(row[field]) and row[field] >= 0 for field in endpoint_fields)
                and row['frame_elapsed_ms'] >= row['decision_ms'] + row['training_ms']
                and row['scoring_ms'] <= row['decision_ms']
                and (update > 0 or row['training_ms'] == 0),
                f'nonfinite timings or overlapping decision/training clocks: {where}')
    require(rows[-1]['final_parameter_sha256'] == tensor_sha, f'final checkpoint tensor differs: {job}')
    return {'frames': len(rows), 'verified_input_list_sha256': step2.checksum(list(hashes)),
            'initial_parameter_sha256': initial, 'final_parameter_sha256': tensor_sha,
            'online_updates': sum(row['online_updates'] for row in rows), 'true_dpp_frames': len(errors),
            'bs_cache': cache_totals,
            'max_true_dpp_abs_error': max(errors), 'max_error_fraction_of_roundoff_bound': max(operation_fractions),
            'max_error_fraction_of_mixed_limit': max(mixed_fractions),
            'max_state_fraction_of_ulp_limit': max(state_fractions)}


def trajectory(root, job, spec, hashes, weight, *, profile=False, runner=None):
    arm, seed, method = job
    value = spec['cfg'].K_p
    require(value == BASE_V or (arm == 'legacy' and method == FLAGSHIP
            and value in step1.VALUES and not profile),
            f'non-base V is restricted to the fixed flagship sweep: {job}/{value:g}')
    model = offline.bound_model(root, weight)
    args = (arm, seed, method, copy(spec['cfg']), spec['workloads'], spec['pass_mask'])
    kwargs = dict(legacy_tape=spec['legacy_tape'], model=model, expected_hashes=list(hashes),
                  profile=profile, cache_enabled=True)
    if runner is not None:
        return runner(*args, **kwargs)
    return policy_module().run_trajectory(*args, **kwargs)


def canonical_document(value):
    """Convert integer object keys to JSON strings before sealing or comparing."""
    def unique_keys(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), 'duplicate normalized JSON object keys')
        return result

    return json.loads(json.dumps(value, allow_nan=False), object_pairs_hook=unique_keys)


def stable_document(root, path, expected, *, resume=True):
    expected = canonical_document(expected)
    step2.target(root, path)
    if path.exists():
        require(resume and step2.read_sealed(path) == expected, f'prior sealed document differs: {path}')
        return step2.file_receipt(root, path)
    receipt = step2.write_sealed(root, path, expected)
    require(step2.read_sealed(step2.check_receipt(root, receipt)) == expected,
            f'new sealed document failed roundtrip: {path}')
    return receipt


def check_child_gate(root, gate):
    from analysis.run_scale_3x10_true_dpp import require_gpu

    log = step2.check_receipt(root, gate['log'])
    require(gate['hardware']['visible_devices'] == GPU_UUID and gate['gate']['status'] == 'PASS'
            and gate['gate']['sha256'] == gate['log']['sha256'], 'invalid pinned gate binding')
    os.environ.update(gate['environment'])
    hardware, _ = require_gpu(log)
    require(hardware == gate['hardware'], 'current CUDA device differs from the pinned host gate')
    step2.configure_threads()


def run_offline(root, attempt, plan, archives, evaluation, identifier, gate_ref):
    train, valid, lineage = offline.datasets_from_archive(archives.two_root, archives.two, evaluation)
    models = {}
    for architecture in report.ARCHITECTURES:
        for seed in plan.seeds:
            key = checkpoint_key(architecture, seed)
            path = attempt / 'checkpoints' / f'{architecture}_seed{seed}.pt'
            fit_path = path.with_suffix('.fit.json')
            evidence_path = path.with_suffix('.json')
            fixed = {'identity_sha256': identifier, 'lineage_sha256': step2.checksum(lineage)}
            if architecture == 'DeepSets':
                publication = f'checkpoints/{step2.checkpoint_name("run", seed)}'
                binding, ranking, history = offline.qualify_archived(
                    archives.two_root, archives.two, seed, publication)
                fit = dict(fixed, binding=binding, ranking=ranking, history=history,
                           best_epoch=archives.two['offline']['models'][str(seed)]['best_epoch'])
                source_root = archives.two_root
            else:
                step2.target(root, fit_path)
                if fit_path.exists():
                    fit = step2.read_sealed(fit_path)
                else:
                    model, ranking, details = offline.fit_model(
                        architecture, seed, train, valid, epochs=plan.epochs)
                    binding = offline.save_checkpoint(root, path, model, architecture, seed)
                    fit = dict(fixed, binding=binding, ranking=ranking, details=details,
                               best_epoch=details['best_epoch'], fit_gate=gate_ref)
                    step2.write_sealed(root, fit_path, fit)
                step2.check_receipt(root, fit['binding']['file'], path)
                step2.check_receipt(root, fit['fit_gate'])
                source_root = root
            require(all(fit[f] == v for f, v in fixed.items()), f'offline fit lineage differs: {key}')
            model = offline.bound_model(source_root, fit['binding'])
            step2.target(root, evidence_path)
            if evidence_path.exists():
                evidence = step2.read_sealed(evidence_path)
            else:
                evidence = dict(fit, forward=offline.time_forward(model, valid, architecture),
                                timing_gate=gate_ref)
                step2.write_sealed(root, evidence_path, evidence)
            require(all(evidence[f] == v for f, v in fit.items()), f'offline timing fit differs: {key}')
            step2.check_receipt(root, evidence['timing_gate'])
            offline.validate_snapshot(evidence, architecture, seed, plan.epochs)
            models[key] = step2.file_receipt(root, evidence_path)
            print(f'offline sealed {key}, epoch {evidence["best_epoch"]}', flush=True)
    return {'models': models, 'lineage': lineage}


def weight_for(root, models, job):
    key = checkpoint_key(ARCHITECTURE[job[2]], job[1])
    model = step2.read_sealed(step2.check_receipt(root, models[key]))
    return model['binding']


def evaluate_offline(root, plan, archives, manifest, identity_sha, evaluation):
    models = manifest['models']
    _, _, lineage = offline.datasets_from_archive(archives.two_root, archives.two, evaluation)
    require(lineage == manifest['lineage'], 'offline teacher evidence differs from the immutable archive')
    step2.require_product(models, (checkpoint_key(arch, seed) for arch in report.ARCHITECTURES
                                  for seed in plan.seeds), 'offline architecture/seed checkpoints')
    ranking = []
    for architecture in report.ARCHITECTURES:
        for seed in plan.seeds:
            key = checkpoint_key(architecture, seed)
            path = step2.check_receipt(root, models[key])
            evidence = step2.read_sealed(path)
            require(evidence['identity_sha256'] == identity_sha
                    and evidence['lineage_sha256'] == step2.checksum(manifest['lineage']),
                    f'offline architecture lineage differs: {key}')
            offline.validate_snapshot(evidence, architecture, seed, plan.epochs)
            step2.check_receipt(root, evidence['timing_gate'])
            if architecture == 'DeepSets':
                published_name = f'checkpoints/{step2.checkpoint_name("run", seed)}'
                publication = archives.two['artifacts'][published_name]
                binding, baseline_ranking, history = offline.qualify_archived(
                    archives.two_root, archives.two, seed, published_name)
                require((binding, baseline_ranking, history)
                        == (evidence['binding'], evidence['ranking'], evidence['history']),
                        f'archived baseline evidence changed for seed {seed}')
                archives.record('step2', evidence['binding']['file'], evidence['history'], publication)
            else:
                offline.bound_model(root, evidence['binding'])
                step2.check_receipt(root, evidence['fit_gate'])
                archived_fit = step2.read_sealed(path.with_name(path.stem + '.fit.json'))
                require(archived_fit == {k: v for k, v in evidence.items()
                                         if k not in ('forward', 'timing_gate')},
                        f'partial offline checkpoint evidence differs: {path}')
            ranking.extend(offline.offline_rows(evidence, 'step2_read_only' if architecture == 'DeepSets'
                                                else 'milestone2_cuda_fit'))
    for seed in step2.TEACHER_SEEDS:
        source = manifest['lineage']['teachers'][str(seed)]
        archives.record('step2', source['labels'], source['trajectory'])
    return ranking


def job_spec(plan, specs, evaluation, job, value, phase, *, independent_v=False):
    arm, seed, _ = job
    frames = report.PROFILE_STOP if phase == 'profile' else (
        plan.legacy_frames if arm == 'legacy' else plan.rf_frames)
    full = evaluation[arm, seed]
    spec = step2.prefix_spec(specs[arm, seed], frames)
    if phase == 'phase3':
        spec['cfg'] = step1.case_config(value, step1.FRAMES)
        if independent_v:
            canonical, hashes, workload, tape = step1.prepare_case(spec['cfg'], seed, frames)
            require(list(full) == canonical and list(full[:frames]) == hashes,
                    f'fresh V-sensitive configuration changed exogenous inputs: {value:g}/{seed}')
            spec.update(workloads=workload, legacy_tape=tape)
    return spec, full[:frames], step2.checksum(list(full))


def chunk_document(root, directory, identity_sha, job, value, spec, hashes, full_sha, weight,
                   phase, *, gate_ref=None, execute=False, runner=None):
    from analysis.run_solver_objective_audit import atomic_bytes

    arm, seed, method = job
    path = step2.chunk_path(directory, phase, job, value)
    expected = {'schema': SCHEMA, 'phase': phase, 'identity_sha256': identity_sha,
                'job': list(job), 'V': value, 'full_reference_sha256': full_sha,
                'prefix_sha256': step2.checksum(list(hashes)), 'weight': weight}
    raw, audit = path, path.with_suffix('.audit.json')
    try:
        step2.target(root, raw)
        if not raw.exists():
            require(execute and gate_ref is not None, f'missing completed trajectory: {raw}')
            started = time.perf_counter()
            rows = trajectory(root, job, spec, hashes, weight, profile=phase == 'profile', runner=runner)
            step2.write_sealed(root, raw, dict(expected, records=rows, gate=gate_ref,
                                              elapsed_seconds=time.perf_counter() - started))
        payload = step2.read_sealed(raw)
        require(all(payload[field] == required for field, required in expected.items())
                and math.isfinite(payload['elapsed_seconds']) and payload['elapsed_seconds'] >= 0,
                f'chunk does not match its sealed execution request: {job}/{value:g}')
        sealed_gate = payload['gate']
        step2.check_receipt(root, sealed_gate)
        rows = payload['records']
        checks = validate_new(job, value, spec, rows, hashes, weight, profile=phase == 'profile')
        raw_receipt = step2.file_receipt(root, raw)
        if not execute:
            require(audit.exists(), f'missing scientifically accepted trajectory audit: {audit}')
        audit_receipt = stable_document(root, audit, {'chunk': raw_receipt, 'checks': checks})
        return rows, {'chunk': raw_receipt, 'audit': audit_receipt, 'checks': checks}
    except Exception:
        if execute:
            failure = path.with_name(f'{path.stem}.error.{uuid4().hex}.log')
            atomic_bytes(step2.target(root, failure), traceback.format_exc().encode())
        raise


def phase_jobs(plan, phase):
    if phase == 'phase1':
        return ((BASE_V, job) for job in plan.phase1)
    if phase == 'profile':
        return ((BASE_V, ('legacy', plan.seeds[0], method)) for method in NEW_METHODS)
    require(phase == 'phase3', f'invalid trajectory phase: {phase}')
    return ((value, ('legacy', seed, method)) for value, seed, method in plan.phase3)


def gpu_occupants():
    result = subprocess.run(
        ['nvidia-smi', '--id=' + GPU_UUID, '--query-compute-apps=pid,process_name,used_gpu_memory',
         '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True, timeout=10)
    entries = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    require(all(line.split(',', 1)[0].strip().isdigit() for line in entries),
            f'invalid pinned GPU process query: {entries}')
    return entries


def other_gpu_process(entries, pid):
    return any(line.split(',', 1)[0].strip() != str(pid) for line in entries)


class ProfileContention(ValueError):
    """Observed CPU or GPU competition that invalidates a timing trial."""


def profile_child(root, directory, plan, request, specs, evaluation, gate):
    core = request['core']
    cpu = core['cpu']
    require(os.sched_getaffinity(0) == {cpu}
            and os.sched_getaffinity(os.getppid()).isdisjoint(core['siblings'])
            and all(core[key] == val for key, val in step2.core_topology(cpu).items()),
            'profile is not isolated on the requested physical core')
    initial = gpu_occupants()
    if initial:
        return {'contention': 'GPU was occupied before CUDA profiling', 'gpu_initial': initial}
    check_child_gate(root, gate)
    ticks0 = step2.cpu_ticks()
    usage0 = step2.cpu_usage(resource.RUSAGE_SELF)
    chunks, probes, gpu_samples, method_cpu = {}, {}, {}, {}

    def check_pid(method, point):
        before = step2.cpu_usage(resource.RUSAGE_CHILDREN)
        seen = gpu_occupants()
        probes.setdefault(method, {})[point] = step2.cpu_usage_seconds(
            before, step2.cpu_usage(resource.RUSAGE_CHILDREN))
        gpu_samples.setdefault(method, {})[point] = seen
        if other_gpu_process(seen, os.getpid()):
            raise ProfileContention(f'pinned GPU has other processes: {seen}')

    try:
        for value, job in phase_jobs(plan, 'profile'):
            method = job[2]
            method_ticks = step2.cpu_ticks()
            method_usage = step2.cpu_usage(resource.RUSAGE_SELF)
            check_pid(method, 'before')
            spec, hashes, full_sha = job_spec(plan, specs, evaluation, job, value, 'profile')
            weight = weight_for(root, request['models'], job)
            _, chunks[key_for_chunk(*job, value)] = chunk_document(
                root, directory, request['identity_sha256'], job, value, spec, hashes, full_sha,
                weight, 'profile', gate_ref=request['gate'], execute=True)
            check_pid(method, 'after')
            method_usage_end = step2.cpu_usage(resource.RUSAGE_SELF)
            method_cpu[method] = {
                'occupancy': step2.occupancy(method_ticks, step2.cpu_ticks(), core['online_siblings']),
                'self_before': method_usage, 'self_after': method_usage_end,
            }
            require(os.sched_getaffinity(0) == {cpu}, f'profile affinity drift after {method}')
    except ProfileContention as error:
        return {'contention': str(error), 'gpu_initial': initial, 'gpu_by_method': gpu_samples}
    usage1 = step2.cpu_usage(resource.RUSAGE_SELF)
    during = step2.occupancy(ticks0, step2.cpu_ticks(), core['online_siblings'])
    return {'core': core, 'pid': os.getpid(), 'affinity': [cpu], 'gpu_initial': initial,
            'gpu_by_method': gpu_samples, 'occupancy_during': during, 'method_cpu': method_cpu,
            'chunks': chunks,
            'accounting': {'clock_ticks_per_second': os.sysconf('SC_CLK_TCK'),
                           'self_before': usage0, 'self_after': usage1, 'nvidia_smi_seconds': probes}}


def child_command(project, attempt, plan, request_path, *, cpu=None):
    module = 'analysis.run_v2_milestone2_upgrade'
    if sys.version_info >= (3, 11):
        entry = ['-P', '-m', module]
    else:
        # Python 3.10 has no -P. Remove the implicit cwd before importing the runner.
        entry = ['-c', f'import sys; sys.path.pop(0); from {module} import main; main()']
    command = [sys.executable, '-B', *entry,
               '--stage', plan.stage, '--project-root', str(project), '--child', str(request_path),
               '--attempt', attempt.name]
    return ['taskset', '--cpu-list', str(cpu), *command] if cpu is not None else command


def child_environment(project):
    env = os.environ.copy()
    inherited = env.get('PYTHONPATH', '').split(os.pathsep)
    local = {str(project), str(step2.SOURCE)}
    dependencies = [path for path in inherited if os.path.realpath(project / path) not in local]
    env['PYTHONPATH'] = os.pathsep.join((str(step2.SOURCE), *dependencies))
    return env


def launch_child(project, root, attempt, directory, plan, phase, details, *, cpu=None):
    request = directory / 'request.json'
    request_receipt = step2.write_sealed(root, request, {'stage': plan.stage, 'phase': phase, **details})
    command = child_command(project, attempt, plan, request.relative_to(attempt), cpu=cpu)
    env = child_environment(project)
    observations = []
    if cpu is None:
        subprocess.run(command, cwd=project, env=env, check=True)
    else:
        with subprocess.Popen(command, cwd=project, env=env) as process:
            while True:
                try:
                    process.wait(timeout=GPU_POLL_SECONDS)
                    break
                except subprocess.TimeoutExpired:
                    entries = gpu_occupants()
                    observations.append({'monotonic_seconds': time.monotonic(), 'entries': entries})
                    if other_gpu_process(entries, process.pid):
                        process.terminate()
                        process.wait()
                        step2.write_sealed(root, directory / 'gpu_interference.json',
                                           {'expected_pid': process.pid, 'samples': observations})
                        raise ProfileContention(f'pinned GPU had another compute PID: {entries}')
            require(process.returncode == 0, f'profile child failed with exit {process.returncode}')
    response = directory / 'response.json'
    payload = step2.read_sealed(response)
    require(payload['request'] == request_receipt, f'child response request binding differs: {response}')
    return payload['data'], {'request': request_receipt, 'response': step2.file_receipt(root, response)}, observations


def enter_child(project, root, attempt, plan, relative):
    from analysis.run_solver_objective_audit import atomic_bytes

    request_path = attempt / relative
    require(relative.name == 'request.json' and request_path.is_relative_to(attempt),
            'invalid internal child request path')
    receipt = step2.file_receipt(root, request_path)
    request = step2.read_sealed(request_path)
    directory = request_path.parent
    phase = request['phase']
    require(request['stage'] == plan.stage and phase in ('gate', *PHASES), 'wrong internal child scope')
    try:
        sources = source_snapshot()
        policy_sha = sources[POLICY_SOURCE]
        require(policy_sha == request['policy_sha256'], 'child policy source differs from the request')
        if phase == 'gate':
            require(step2.checksum(sources) == request['source_snapshot_sha256'],
                    'gate child source snapshot differs from the request')
            step2.configure_threads()
            log = step2.target(root, directory / 'formal_gpu_gate.log')
            hardware, host = step1.host_gate(log)
            data = {'hardware': hardware, 'gate': host, 'log': step2.file_receipt(root, log),
                    'environment': {key: os.environ[key] for key in
                                    ('CUDA_VISIBLE_DEVICES', 'LDA_EXPECTED_GPU_UUID', 'PYTHON_BIN')}}
        else:
            identity = step2.read_sealed(attempt / 'identity.json')
            require(step2.checksum(identity) == request['identity_sha256'], 'child identity mismatch')
            verify_source_identity(identity, sources)
            gate = step2.read_sealed(step2.check_receipt(root, request['gate']))['data']
            if phase != 'profile':
                check_child_gate(root, gate)
            archives = Archives(project, sources)
            specs, evaluation, _, document, _ = prepare(project, sources, plan, archives)
            require(step2.checksum(document) == identity['inputs_sha256'], 'child exogenous references differ')
            if phase == 'offline':
                data = run_offline(root, attempt, plan, archives, evaluation,
                                   request['identity_sha256'], request['gate'])
            elif phase == 'profile':
                data = profile_child(root, directory, plan, request, specs, evaluation, gate)
            else:
                chunks = {}
                for value, job in phase_jobs(plan, phase):
                    spec, hashes, full = job_spec(plan, specs, evaluation, job, value, phase, independent_v=True)
                    weight = weight_for(root, request['models'], job)
                    _, checks = chunk_document(root, attempt, request['identity_sha256'], job, value,
                                               spec, hashes, full, weight, phase,
                                               gate_ref=request['gate'], execute=True)
                    chunks[key_for_chunk(*job, value)] = checks
                    print(f'{phase} sealed {key_for_chunk(*job, value)}', flush=True)
                data = {'chunks': chunks}
        require(source_snapshot() == sources, 'child source snapshot changed during execution')
        step2.check_receipt(root, receipt, request_path)
        step2.write_sealed(root, directory / 'response.json', {'request': receipt, 'data': data})
    except BaseException:
        atomic_bytes(step2.target(root, directory / 'error.log'), traceback.format_exc().encode())
        raise


def profile_acceptance(data, core, before, after, parent_gpu):
    if 'contention' in data:
        raise ProfileContention(data['contention'])
    require(core['quiet_threshold'] == step2.PROFILE_QUIET_THRESHOLD
            and data['core'] == core and data['affinity'] == [core['cpu']] and not data['gpu_initial']
            and type(data['pid']) is int and data['pid'] > 0,
            'serial child core, affinity or initial GPU evidence differs')
    step2.require_product(data['gpu_by_method'], NEW_METHODS, 'serial GPU PID methods')
    gpu_samples = [entry['entries'] for entry in parent_gpu]
    for snapshots in data['gpu_by_method'].values():
        step2.require_product(snapshots, ('before', 'after'), 'serial GPU PID snapshots')
        gpu_samples.extend(snapshots.values())
    if any(other_gpu_process(entries, data['pid']) for entries in gpu_samples):
        raise ProfileContention('unexpected GPU PID was present during the serial profile')
    require(parent_gpu and any(line.split(',', 1)[0].strip() == str(data['pid'])
                               for entries in gpu_samples for line in entries),
            'serial profile lacks the measured child CUDA PID')
    try:
        step2.check_quiet(after, core)
        # The accepted estimator is generic except for checking Step 2's method IDs.
        with patch.object(step2, 'METHODS', NEW_METHODS):
            aggregate = step2.check_profile_cpu(core, before, after, data['occupancy_during'], data['accounting'])
        estimates = {'aggregate': aggregate}
        step2.require_product(data['method_cpu'], NEW_METHODS, 'per-method profile CPU accounting')
        for method, observed in data['method_cpu'].items():
            accounting = {'clock_ticks_per_second': data['accounting']['clock_ticks_per_second'],
                          'self_before': observed['self_before'], 'self_after': observed['self_after'],
                          'nvidia_smi_seconds': {method: data['accounting']['nvidia_smi_seconds'][method]}}
            with patch.object(step2, 'METHODS', (method,)):
                estimates[method] = step2.check_profile_cpu(
                    core, before, after, observed['occupancy'], accounting)
        if any(estimate['estimated_unattributed_busy_fraction'] > core['quiet_threshold']
               for estimate in estimates.values()):
            raise ProfileContention(f'profile pinned CPU exceeded strict 5% residual occupancy: {estimates}')
        return estimates
    except step2.CoreContention as error:
        raise ProfileContention(str(error)) from error
    except ValueError as error:
        if 'unattributed busy time' in str(error):
            raise ProfileContention(str(error)) from error
        raise


def serial_profile(project, root, attempt, invocation, plan, details):
    path = attempt / 'profile.json'
    if path.exists():
        result = step2.read_sealed(step2.check_receipt(root, step2.file_receipt(root, path)))
        estimate = profile_acceptance(result['data'], result['data']['core'], result['before'],
                                      result['after'], result['parent_gpu'])
        require(result['estimate'] == estimate, 'resumed profile CPU estimate differs')
        request = step2.read_sealed(step2.check_receipt(root, result['launch']['request']))
        response = step2.read_sealed(step2.check_receipt(root, result['launch']['response']))
        require(response == {'request': result['launch']['request'], 'data': result['data']}
                and request['identity_sha256'] == details['identity_sha256']
                and request['policy_sha256'] == details['policy_sha256']
                and request['models'] == details['models'] and request['core'] == result['data']['core'],
                'resumed serial profile request or response differs')
        before_seal = step2.read_sealed(step2.check_receipt(root, result['before_receipt']))
        after_seal = step2.read_sealed(step2.check_receipt(root, result['occupancy_receipt']))
        require(before_seal['core'] == result['data']['core']
                and before_seal['before_child'] == result['before']
                and after_seal == {'before': result['before'], 'after': result['after'],
                                   'parent_gpu': result['parent_gpu'], 'response': result['launch']['response']},
                'resumed profile occupancy evidence differs')
        return result, step2.file_receipt(root, path)
    rejected = []

    def progress(phase, **evidence):
        print(f'{phase}: {evidence["reason"]}', flush=True)

    for index in count(1):
        directory = invocation / 'profiles' / f'{index:02}'
        try:
            with step2.acquire_profile_core(root, directory, progress) as (core, before, before_ref, failures):
                data, child, gpu = launch_child(
                    project, root, attempt, directory, plan, 'profile', dict(details, core=core), cpu=core['cpu'])
                after = step2.sample_core(core)
            occupancy_receipt = step2.write_sealed(
                root, directory / 'occupancy.json',
                {'before': before, 'after': after, 'parent_gpu': gpu, 'response': child['response']})
            estimate = profile_acceptance(data, core, before, after, gpu)
            result = {'directory': str(directory.relative_to(attempt)), 'data': data, 'launch': child,
                      'before': before, 'after': after, 'before_receipt': before_ref,
                      'parent_gpu': gpu, 'estimate': estimate, 'occupancy_receipt': occupancy_receipt,
                      'rejected_trials': rejected, 'rejected_acquisition': failures}
            return result, stable_document(root, path, result)
        except ProfileContention as error:
            rejected.append(step2.write_sealed(root, directory / 'contention.json', {'reason': str(error)}))
            print(f'profile trial {index} rejected: {error}. Waiting for quiet host resources. '
                  f'Interrupted attempts can continue with --resume {attempt.name}', flush=True)
            time.sleep(step2.PROFILE_POLL_SECONDS)


def launch_host_gate(project, root, attempt, invocation, plan, sources):
    details = {'policy_sha256': sources[POLICY_SOURCE], 'source_snapshot_sha256': step2.checksum(sources)}
    for index in count(1):
        directory = invocation / 'gate' / f'{index:02}'
        try:
            return launch_child(project, root, attempt, directory, plan, 'gate', details)
        except subprocess.CalledProcessError:
            log = directory / 'formal_gpu_gate.log'
            if not log.is_file() or 'target GPU is already used by compute process(es)' not in log.read_text():
                raise
            print(f'formal gate observed GPU contention in {log}. Waiting for the pinned GPU. '
                  f'Interrupted attempts can continue with --resume {attempt.name}', flush=True)
            time.sleep(step2.PROFILE_POLL_SECONDS)


def complete_trajectory_phase(project, root, attempt, invocation, plan, phase, details):
    seal = attempt / f'{phase}.json'
    if seal.exists():
        data = step2.read_sealed(step2.check_receipt(root, step2.file_receipt(root, seal)))
        require(data['identity_sha256'] == details['identity_sha256'], f'{phase} identity differs')
        req = step2.read_sealed(step2.check_receipt(root, data['launch']['request']))
        response = step2.read_sealed(step2.check_receipt(root, data['launch']['response']))
        require(req['phase'] == phase and req['stage'] == plan.stage
                and all(req[field] == details[field] for field in details if field != 'gate')
                and response == {'request': data['launch']['request'], 'data': data['result']},
                f'{phase} recovery request or response binding differs')
        step2.check_receipt(root, req['gate'])
        return data['result'], step2.file_receipt(root, seal)
    result, launch, _ = launch_child(project, root, attempt, invocation / phase, plan, phase, details)
    return result, stable_document(root, seal, {'identity_sha256': details['identity_sha256'],
                                               'launch': launch, 'result': result})


def load_trajectory_phase(root, directory, plan, phase, evidence, launch, specs, evaluation):
    expected = tuple(phase_jobs(plan, phase))
    step2.require_product(evidence['chunks'], (key_for_chunk(*job, value) for value, job in expected),
                          f'{phase} complete matrix')
    for value, job in expected:
        spec, hashes, full = job_spec(plan, specs, evaluation, job, value, phase)
        weight = weight_for(root, launch['models'], job)
        rows, receipts = chunk_document(root, directory, launch['identity_sha256'], job, value,
                                       spec, hashes, full, weight, phase)
        require(receipts == evidence['chunks'][key_for_chunk(*job, value)],
                f'{phase} scientific evidence or raw receipt changed: {job}/{value:g}')
        yield value, job, rows


def read_new(root, attempt, plan, launch, specs, evaluation, phase, job, value=BASE_V):
    spec, hashes, full = job_spec(plan, specs, evaluation, job, value, phase)
    weight = weight_for(root, launch['models'], job)
    return chunk_document(root, attempt, launch['identity_sha256'], job, value, spec, hashes,
                          full, weight, phase)[0]


def record_phase1(root, attempt, plan, archives, evidence, launch, specs, evaluation):
    observations, parity = {}, {}
    for _, job, rows in load_trajectory_phase(root, attempt, plan, 'phase1', evidence,
                                               launch, specs, evaluation):
        observations[job] = report.measure(job, rows)
        if job[0] == 'rf' and job[2] == FLAGSHIP:
            hybrid = read_new(root, attempt, plan, launch, specs, evaluation,
                              'phase1', ('rf', job[1], HYBRID))
            parity[str(job[1])] = exact_frames(job, rows, hybrid, rf_parity=True)
    step2.require_product(parity, map(str, plan.seeds), 'RF frozen parity seeds')
    # Verify all published archived Phase 1 receipts. Select the seven declared
    # comparators only when populating the new twelve-method table.
    for arm, method, seed in ((arm, method, seed) for arm in step2.HORIZONS
                              for method in step2.METHODS for seed in plan.seeds):
        job = arm, seed, method
        full = evaluation[arm, seed]
        prior = archives.step2_rows('phase1', job, BASE_V, full)
        spec = specs[arm, seed]
        checks = step2.validate_trajectory(job, BASE_V, spec, prior, full,
                                           archives.two['identity']['weights'][str(seed)]
                                           if method in step2.ACTOR_METHODS else None)
        require(checks == archives.phase1[job]['checks'], f'archived Phase 1 scientific audit differs: {job}')
        if method not in ARCHIVED_METHODS:
            continue
        if UNIFIED_ARCHIVE_SOURCES[arm][method] == 'step1':
            prior = archives.step1_rows(BASE_V, seed, method, full)
        frames = plan.legacy_frames if arm == 'legacy' else plan.rf_frames
        observations[job] = report.measure(job, prior[:frames])
    return observations, parity


def record_profile(root, attempt, plan, seal, launch, specs, evaluation):
    directory = attempt / seal['directory']
    rows = []
    for _, job, measured in load_trajectory_phase(root, directory, plan, 'profile', seal['data'],
                                                   launch, specs, evaluation):
        full = read_new(root, attempt, plan, launch, specs, evaluation, 'phase1', job)
        exact_frames(job, measured, full, prefix=True)
        row = report.profile_rows(job, measured)
        rows.append(row)
    return rows


def record_pareto(root, attempt, plan, archives, evidence, launch, specs, evaluation):
    data, parity = {}, {}
    for value, job, rows in load_trajectory_phase(root, attempt, plan, 'phase3', evidence,
                                                   launch, specs, evaluation):
        _, seed, method = job
        data[value, seed, method] = step2.pareto_measure(rows, 1)
        if value == BASE_V:
            prior = read_new(root, attempt, plan, launch, specs, evaluation, 'phase1', job)
            parity[str(seed)] = exact_frames(job, rows, prior)
        fingerprint = evaluation['legacy', seed]
        for archived, source in PARETO_ARCHIVE_SOURCES.items():
            if source == 'step1':
                prior = archives.step1_rows(value, seed, archived, fingerprint)
            else:
                prior = archives.step2_rows('phase3', ('legacy', seed, archived), value, fingerprint)
            data[value, seed, archived] = step2.pareto_measure(prior[:plan.legacy_frames], 1)
    step2.require_product(parity, map(str, plan.seeds), 'V=0.3 scientific parity seeds')
    return data, parity


def checkpoint_receipts(root, model_receipts):
    paths = {}
    for receipt in model_receipts.values():
        path = step2.check_receipt(root, receipt)
        info = step2.read_sealed(path)
        if info['binding']['architecture'] != 'DeepSets':
            name = info['binding']['file']['path']
            paths[name] = info['binding']['file']
            fit = step2.file_receipt(root, path.with_name(path.stem + '.fit.json'))
            paths[fit['path']] = fit
        paths[receipt['path']] = receipt
    return paths


def collect_attempt_receipts(root, attempt):
    # Preserve independently sealed artifacts and rejected execution evidence.
    receipts = {}
    for path in sorted(attempt.rglob('*')):
        if path.is_file() and path.suffix in ('.json', '.log', '.pt') and 'scratch' not in path.parts:
            receipt = step2.file_receipt(root, path)
            receipts[receipt['path']] = receipt
    return receipts


def configure_scratch(root, attempt):
    homes = {'MPLCONFIGDIR': 'mpl', 'XDG_CACHE_HOME': 'xdg-cache', 'TMPDIR': 'tmp',
             'TMP': 'tmp', 'TEMP': 'tmp', 'CUDA_CACHE_PATH': 'cuda-cache',
             'TORCHINDUCTOR_CACHE_DIR': 'torch-cache', 'TRITON_CACHE_DIR': 'triton-cache'}
    for name, folder in homes.items():
        path = step2.target(root, attempt / 'scratch' / folder / '.boundary')
        os.environ[name] = str(path.parent)
    # Matplotlib honors MPLCONFIGDIR late, while tempfile may already be imported.
    import tempfile
    tempfile.tempdir = os.environ['TMPDIR']


def source_snapshot():
    sources = step2.source_snapshot()
    for relative in (POLICY_SOURCE, ACTOR_SOURCE):
        receipt = step2.file_receipt(step2.SOURCE, step2.SOURCE / relative)
        require(sources.get(relative) == receipt['sha256'], f'live source changed during snapshot: {relative}')
    patterns = ('test_v2_milestone2*.py', 'test_v2_actors*.py', 'test_v2_hybrid_search*.py')
    for pattern in patterns:
        for path in sorted((step2.SOURCE / 'tests').rglob(pattern)):
            receipt = step2.file_receipt(step2.SOURCE, path)
            sources[receipt['path']] = receipt['sha256']
    return sources


def verify_source_identity(identity, sources):
    require(sources == identity['source_sha256'] and identity['policy_module'] == POLICY_MODULE
            and identity['policy_sha256'] == sources[POLICY_SOURCE]
            and identity['hybrid_neighbor_batch_size'] == NEIGHBOR_BATCH_SIZE,
            'source snapshot, policy identity or hybrid neighbor batch width changed')


def run_attempt(project, root, attempt, plan, resume):
    import matplotlib
    from analysis.run_solver_objective_audit import software_identity
    from utils.objective import objective_coefficients

    invocation = attempt / 'invocations' / uuid4().hex
    invocation.mkdir(parents=True)
    reused = [phase for phase in PHASES if (attempt / f'{phase}.json').is_file()]

    def progress(phase):
        print(f'{phase}: {attempt.name}', flush=True)

    try:
        progress('archive and independent input verification')
        sources = source_snapshot()
        policy_sha = sources[POLICY_SOURCE]
        prior_identity = attempt / 'identity.json'
        if resume and prior_identity.exists():
            verified = step2.check_receipt(root, step2.file_receipt(root, prior_identity))
            verify_source_identity(step2.read_sealed(verified), sources)
        archives = Archives(project, sources)
        specs, evaluation, rf, inputs, references = prepare(project, sources, plan, archives)
        inputs_seal = stable_document(root, attempt / 'inputs.json', inputs, resume=resume)
        legacy_refs = stable_document(root, attempt / 'legacy_references.json', references, resume=resume)
        progress('host GPU gate')
        host, gate_launch, _ = launch_host_gate(project, root, attempt, invocation, plan, sources)
        step2.check_receipt(root, host['log'])
        require(host['gate']['status'] == 'PASS' and host['hardware']['visible_devices'] == GPU_UUID,
                'gate response does not identify the pinned host RTX 4090')
        os.environ.update(host['environment'])
        os.environ['LDA_GPU_GATE_LOG'] = str(root / host['log']['path'])
        step2.configure_threads()
        identity = {
            'schema': SCHEMA, 'stage': plan.stage, 'project_root': str(project), 'output_root': str(root),
            'attempt': attempt.name, 'origin_session': ORIGIN, 'origin_thread': ORIGIN,
            'assigned_local_base': LOCAL_BASE, 'parent_fail_job': '2f2a603cd34b4f0dbd71e472d0954d83',
            'source_sha256': sources,
            'source_head': subprocess.run(['git', '-C', str(step2.SOURCE), 'rev-parse', 'HEAD'],
                                          capture_output=True, text=True, check=False).stdout.strip() or None,
            'plan': asdict(plan), 'phase1_jobs': plan.phase1, 'phase3_jobs': plan.phase3,
            'unified_methods': UNIFIED_METHODS, 'pareto_methods': PARETO_METHODS,
            'policy_module': POLICY_MODULE, 'method_to_architecture': ARCHITECTURE,
            'hard_target_limits': {'architecture_forward_ms_lt': report.FORWARD_LIMIT,
                                   'flagship_serial_decision_mean_ms_lt': report.LATENCY_LIMIT,
                                   'flagship_jain_mean_gte': report.JAIN_TARGET,
                                   'primary_jain_windows': report.PRIMARY_WINDOWS},
            'method_budget': BUDGET, 'policy_sha256': policy_sha,
            'hybrid_neighbor_batch_size': NEIGHBOR_BATCH_SIZE,
            'pareto_policy_guard': 'accepted flagship V carried by the independently prepared cfg.K_p',
            'training_recipe': dict(offline.TRAINING_RECIPE, epochs=plan.epochs),
            'online_recipe': ONLINE_RECIPE, 'inputs_sha256': step2.checksum(inputs),
            'inputs_receipt': inputs_seal, 'legacy_reference_receipt': legacy_refs,
            'archive_manifests': {'step1': archives.one_receipt, 'step2': archives.two_receipt},
            'unified_archive_sources': UNIFIED_ARCHIVE_SOURCES,
            'pareto_archive_sources': PARETO_ARCHIVE_SOURCES,
            'profile': {'seed': plan.seeds[0], 'range': [report.PROFILE_START, report.PROFILE_STOP],
                        'latency_limit_ms': report.LATENCY_LIMIT, 'quiet_threshold': .05,
                        'taskset_logical_cpus': 1},
            'legacy_config': vars(specs['legacy', plan.seeds[0]]['cfg']),
            'rf_config': vars(specs['rf', plan.seeds[0]]['cfg']),
            'coefficients_by_V': {f'{value:g}': objective_coefficients(step1.case_config(value, 512))
                                  for value in plan.values},
            'software': {**software_identity(), 'matplotlib': matplotlib.__version__},
            'math_env': {key: os.environ[key] for key in step1.MATH_ENV},
            'gpu': host['hardware'],
        }
        identity_receipt = stable_document(root, attempt / 'identity.json', identity, resume=resume)
        identity = step2.read_sealed(root / identity_receipt['path'])
        launch = {'identity_sha256': step2.checksum(identity), 'policy_sha256': policy_sha,
                  'gate': gate_launch['response']}
        progress('phase 0 offline architecture fit')
        offline_evidence, offline_seal = complete_trajectory_phase(
            project, root, attempt, invocation, plan, 'offline', launch)
        comparison = evaluate_offline(
            root, plan, archives, offline_evidence, launch['identity_sha256'], evaluation)
        launch['models'] = offline_evidence['models']

        progress('phase 1 scientific trajectories')
        phase1, phase1_seal = complete_trajectory_phase(
            project, root, attempt, invocation, plan, 'phase1', launch)
        unified_data, rf_parity = record_phase1(root, attempt, plan, archives, phase1,
                                               launch, specs, evaluation)
        unified, pairs = report.intervals(unified_data, plan, UNIFIED_METHODS)
        rf_seal = stable_document(root, attempt / 'rf_frozen_parity.json', rf_parity)

        progress('phase 2 isolated serial profile')
        profile, profile_seal = serial_profile(project, root, attempt, invocation, plan, launch)
        profiles = record_profile(root, attempt, plan, profile, launch, specs, evaluation)

        progress('phase 3 V sweep')
        phase3, phase3_seal = complete_trajectory_phase(
            project, root, attempt, invocation, plan, 'phase3', launch)
        pareto_data, v_parity = record_pareto(root, attempt, plan, archives, phase3,
                                             launch, specs, evaluation)
        pareto = report.pareto_intervals(pareto_data, plan, PARETO_METHODS)
        v_seal = stable_document(root, attempt / 'v03_parity.json', v_parity)
        audits = [chunk['checks'] for phase in (phase1, profile['data'], phase3)
                  for chunk in phase['chunks'].values()]
        gates = report_gates(plan, rf_parity, v_parity, profiles, references, audits)
        targets = report.hard_targets(plan, comparison, profiles, unified, FLAGSHIP)
        comparisons = report.scientific_comparisons(plan, unified, pairs, FLAGSHIP)
        manifest = {'schema': SCHEMA, 'status': 'complete', 'stage': plan.stage,
                    'attempt': attempt.name, 'identity': identity, 'identity_receipt': identity_receipt,
                    'identity_sha256': launch['identity_sha256'], 'host_gpu': host,
                    'resume': {'requested': resume, 'revalidated_phase_seals': reused,
                               'final_invocation': invocation.name},
                    'host_gate_launch': gate_launch, 'archives': archives.receipts,
                    'rf_frozen_protocol': rf, 'offline': offline_evidence, 'offline_receipt': offline_seal,
                    'phase1': phase1, 'phase1_receipt': phase1_seal, 'rf_frozen_parity': rf_seal,
                    'profile': {'acceptance': profile_seal, 'rows': profiles},
                    'phase3': phase3, 'phase3_receipt': phase3_seal, 'v03_parity': v_seal,
                    'checkpoints': checkpoint_receipts(root, launch['models']),
                    'gates': gates, 'hard_targets': targets, 'scientific_comparisons': comparisons,
                    'scientific_release': {'measurements': 'audited',
                                           'measured_threshold_status': targets['status']}}
        progress('publication')
        archives.verify_receipts()
        step2.recheck_rf(rf)
        require(source_snapshot() == sources, 'candidate or protected sources changed during the run')
        artifacts = report.publish_files(
            root, dict(zip(report.TABLES, (comparison, unified, pairs, profiles, pareto), strict=True)),
            report.render_report(plan, unified, pairs, profiles, pareto, comparison, gates,
                                 NEW_METHODS, targets, comparisons,
                                 identity['archive_manifests'], ONLINE_RECIPE),
            report.render_figures(plan, comparison, unified, pareto, NEW_METHODS, PARETO_METHODS, LABELS))
        manifest['artifacts'] = artifacts
        manifest['bound_receipts'] = collect_attempt_receipts(root, attempt)
        report.verify_artifacts(root, artifacts)
        stable_document(root, root / 'manifest.json', manifest, resume=False)
    except BaseException:
        from analysis.run_solver_objective_audit import atomic_bytes

        atomic_bytes(step2.target(root, invocation / 'failed.log'), traceback.format_exc().encode())
        raise
    print(f'complete: {root / "manifest.json"}', flush=True)


def report_gates(plan, rf_parity, v_parity, profiles, references, audits):
    frames = sum(row['frames'] for row in audits)
    expected_frames = len(plan.phase1) // 2 * (plan.legacy_frames + plan.rf_frames) + (
        len(plan.phase3) * plan.legacy_frames + len(NEW_METHODS) * report.PROFILE_STOP)
    require(frames == expected_frames and sum(row['true_dpp_frames'] for row in audits) == frames
            and all(count == plan.rf_frames for count in rf_parity.values())
            and all(count == plan.legacy_frames for count in v_parity.values())
            and len(rf_parity) == len(v_parity) == len(plan.seeds)
            and len(profiles) == len(NEW_METHODS) and len(references) == 35,
            'formal gate frame, case or parity count differs')
    cache = {key: sum(checks['bs_cache'][key] for checks in audits) for key in CACHE_COUNTERS}
    cache['reuse_fraction'] = (cache['hits'] + cache['coalesced']) / cache['requested']
    return {'accepted_pinned_gpu': GPU_UUID, 'archived_V_seed_references': len(references),
            'phase1_new_chunks': len(plan.phase1), 'phase3_new_chunks': len(plan.phase3),
            'profile_verified_prefix_frames_per_method': report.PROFILE_STOP,
            'verified_true_dpp_frames': frames, 'exogenous_mismatches': 0,
            'physical_violations': 0, 'rounding_corrections': 0,
            'new_heuristic_or_fallback_uses': 0, 'rf_online_updates': 0,
            'rf_frozen_exact_seeds': len(rf_parity), 'V=.3_exact_seeds': len(v_parity),
            'new_candidate_ledger_failures': 0, 'hybrid_neighbor_batch_size': NEIGHBOR_BATCH_SIZE,
            'bs_cache': cache, **step2.quality_summary(audits)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('smoke', 'run'), required=True)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--resume', metavar='ATTEMPT', help='verify and continue an existing attempt UUID')
    parser.add_argument('--child', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--attempt', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    project, experiment, root = stage_output(args.stage, args.project_root)
    plan = plan_for(args.stage)
    require(Path.cwd() == project, f'run with the canonical project as cwd: {project}')
    require(step2.SOURCE == step1.SOURCE == Path(__file__).resolve().parents[1],
            'Milestone 2, Step 1 and Step 2 must share one canonical source root')
    os.environ.update(step1.MATH_ENV)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    policy_module()
    actor_module = project_module(ACTOR_MODULE, ACTOR_SOURCE)
    require(callable(actor_module.make_actor) and callable(actor_module.actor_outputs),
            'actor module exports differ from the reviewed integration')
    if args.child:
        require(args.resume is None and args.attempt is not None and not args.child.is_absolute(),
                'invalid internal child invocation')
        attempt = step2.attempt_directory(root, args.attempt)
        configure_scratch(root, attempt)
        enter_child(project, root, attempt, plan, args.child)
        return
    require(args.attempt is None, '--attempt is for internal child execution')
    from analysis.run_solver_objective_audit import OutputLock

    experiment.mkdir(parents=True, exist_ok=True)
    step2.target(experiment, experiment / '.solver-objective-audit.lock')
    with OutputLock(experiment):
        published = step2.target(root, root / 'manifest.json')
        if published.exists():
            result = step2.read_sealed(published)
            require(args.resume is not None and args.resume == result['attempt'],
                    f'stage already published: {published}')
            identity = step2.read_sealed(step2.check_receipt(root, result['identity_receipt']))
            require(result['schema'] == SCHEMA and result['stage'] == plan.stage
                    and result['status'] == 'complete' and result['identity'] == identity
                    and result['identity_sha256'] == step2.checksum(identity),
                    'published Milestone 2 schema, stage or identity differs')
            verify_source_identity(identity, source_snapshot())
            report.verify_artifacts(root, result['artifacts'])
            for archive, output in (('step1', step1.OUTPUT_RELATIVE), ('step2', step2.OUTPUT_RELATIVE)):
                for receipt in result['archives'][archive].values():
                    step2.check_receipt(project / output, receipt)
            step2.recheck_rf(result['rf_frozen_protocol'])
            for receipt in result['bound_receipts'].values():
                step2.check_receipt(root, receipt)
            print(f'already complete and receipts verified: {published}', flush=True)
            return
        if args.resume:
            attempt = step2.attempt_directory(root, args.resume)
        else:
            attempt = step2.target(root, root / 'attempts' / uuid4().hex)
            attempt.mkdir()
        configure_scratch(root, attempt)
        print(f'Attempt {attempt.name} at {attempt}', flush=True)
        run_attempt(project, root, attempt, plan, resume=bool(args.resume))


if __name__ == '__main__':
    main()
