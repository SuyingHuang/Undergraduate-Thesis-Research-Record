"""Milestone 3 exogenous inputs and read-only RF reference verification."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from analysis import run_v2_physical_step2_benchmark as step2
from analysis import run_v2_physical_v_sweep as step1

if TYPE_CHECKING:
    from config import SystemConfig


S1, S2, S3 = 'S1', 'S2', 'S3'
SEEDS = (42, 123, 456, 789, 1000)
HORIZONS = {S1: 512, S2: 512, S3: 128}
PASS_WINDOW = (34, 108)
OUTPUT_RELATIVE = step1.OUTPUT_RELATIVE.with_name('milestone3_realistic_5seed')

LEGACY_METHODS = (
    'LDA_G1', 'MTD', 'C_trueDPP_b16', 'LDA_trueDPP',
    'ResMLP_hybrid_b16', 'LocalEquiv_hybrid_b16', 'LocalEquiv_hybrid_b16_onlineSD',
    'HierAttn_hybrid_b16', 'HierAttn_hybrid_b16_onlineSD',
)
RF_METHODS = (
    'ResMLP_hybrid_b16', 'ResMLP_hybrid_b16_fastSD',
    'LocalEquiv_hybrid_b16', 'LocalEquiv_hybrid_b16_fastSD', 'HierAttn_hybrid_b16_fastSD',
)
RF_ARCHIVED_METHODS = (*LEGACY_METHODS[:4], 'HierAttn_hybrid_b16')
PROFILE_METHODS = (
    'LocalEquiv_hybrid_b16_onlineSD',
    'HierAttn_hybrid_b16_onlineSD',
    'ResMLP_hybrid_b16',
    'C_trueDPP_b16',
    'LDA_trueDPP',
)
TRACKING_METHODS = (
    'MTD',
    'C_trueDPP_b16',
    'LocalEquiv_hybrid_b16_onlineSD',
    'HierAttn_hybrid_b16_onlineSD',
    'LDA_trueDPP',
)

# Each phase gives a half-open frame interval and zero-based hotspot BS indices.
PHASES = ((0, 128, (0,)), (128, 256, (1,)), (256, 384, (2,)), (384, 512, (0, 1)))
PHASE_LOADS_MBIT = (
    ((18, 12, 6), (3, 3, 2)),
    ((6, 18, 12), (2, 3, 3)),
    ((12, 6, 18), (3, 2, 3)),
    ((16, 16, 4), (3, 3, 1.5)),
)
NOMINAL_MBIT_PER_FRAME = 360
WORKLOAD_BOUNDS_BITS = (1e6, 28e6)
BASE_V = 0.3
TASK_SHAPE = (3, 10)
LEGACY_BANDWIDTHS_HZ = (12e6, 100e6)
RF_BANDWIDTHS_HZ = (500e6, 800e6)

STEP2_MANIFEST_SHA256 = '5748f2a96e9f213cf281e31dd4baf8f3e6a9ba60dc09d8a0fd83090ee0ad88b0'
M2_MANIFEST_SHA256 = 'a5cf748d42e0dfbad7264620261ada4b191de93393241b038a3e1f0499fe9edf'
M2_OUTPUT_RELATIVE = step1.OUTPUT_RELATIVE.with_name('milestone2_algo_upgrade_5seed')
M2_SCHEMA = 'v2-physical-milestone2-v1'


@dataclass(frozen=True, eq=False)
class ScenarioCase:
    """One episode. Configs are case-local and input arrays are read-only."""

    scenario: str
    seed: int
    cfg: SystemConfig
    workloads: np.ndarray
    hashes: tuple[str, ...]
    legacy_tape: tuple[dict, ...] | None = None
    pass_mask: np.ndarray | None = None


def _readonly(array):
    array.setflags(write=False)
    return array


def _validate_physics(cfg, backend, frames, bandwidths):
    step2.require(
        (cfg.I, cfg.J, cfg.K_p, cfg.tau, cfg.objective_scaling_mode, cfg.Q_ref_phys,
         cfg.energy_weight_beta, cfg.channel_backend, cfg.sim_frames, cfg.resource_solver,
         cfg.old_bs_policy, cfg.B_c, cfg.B_sat)
        == (*TASK_SHAPE, BASE_V, 5.0, 'physical', 12e6, 1.0, backend, frames, 'coupled',
            'legacy', *bandwidths),
        f'Milestone 3 {backend} physical configuration differs',
    )
    bw_bs, bw_sat = cfg.B_c / cfg.J, cfg.B_sat / (cfg.I * cfg.J)
    noise = cfg._calculate_noise_power
    step2.require(
        (cfg.bw_per_user_bs, cfg.bw_per_user_sat, cfg.sigma1, cfg.sigma2, cfg.sigma_uavr)
        == (bw_bs, bw_sat, noise(bw_bs, cfg.NF_BS_dB, cfg.T_ant_BS),
            noise(bw_sat, cfg.NF_Sat_dB, cfg.T_ant_Sat),
            noise(bw_bs, cfg.NF_UAV_dB, cfg.T_ant_UAV)),
        f'Milestone 3 {backend} derived bandwidth or noise differs',
    )


def _legacy_config(frames):
    cfg = step1.case_config(BASE_V, frames)
    before = vars(cfg).copy()
    cfg.B_c, cfg.B_sat = LEGACY_BANDWIDTHS_HZ
    cfg._update_bandwidth_params()
    radio = {'B_c', 'B_sat', 'bw_per_user_bs', 'bw_per_user_sat', 'sigma1', 'sigma2', 'sigma_uavr'}
    step2.require({key: value for key, value in vars(cfg).items() if key not in radio}
                  == {key: value for key, value in before.items() if key not in radio},
                  'legacy bandwidth update changed other configuration fields')
    _validate_physics(cfg, 'legacy', frames, LEGACY_BANDWIDTHS_HZ)
    return cfg


def _legacy_workloads(scenario, seed, frames):
    # One C-order stream in frame, BS, UE order. A short episode uses the same draws
    # as the full episode at its first frames, including across phase boundaries.
    phases = ((0, HORIZONS[S1], (0,)),) if scenario == S1 else PHASES
    means, deviations = np.empty((2, frames, TASK_SHAPE[0], 1), dtype=np.float64)
    for (start, stop, _), (mean, deviation) in zip(phases, PHASE_LOADS_MBIT):
        means[start:stop, :, 0] = mean
        deviations[start:stop, :, 0] = deviation
    mbit = np.random.default_rng(seed).normal(means, deviations, (frames, *TASK_SHAPE))
    return _readonly(np.clip(mbit * 1e6, *WORKLOAD_BOUNDS_BITS))


def _route_audit(cfg, workloads, tape):
    from core.models.tcopq import check_local_feasibility

    local_freqs = np.full(TASK_SHAPE, cfg.f_max_UE, dtype=float)
    checked_tasks = 0
    worst = {'bs': 0.0, 'leo': 0.0}
    for frame, (work, entry) in enumerate(zip(workloads, tape, strict=True)):
        nonlocal_tasks = check_local_feasibility(work, local_freqs, cfg) == 0
        checked_tasks += int(np.count_nonzero(nonlocal_tasks))
        for route, name in (('bs', 'R_bs'), ('leo', 'R_sat')):
            rates = entry[name][nonlocal_tasks]
            delay = entry['T_prop'][nonlocal_tasks] if route == 'leo' else 0.0
            with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                transfer = work[nonlocal_tasks] / rates + delay
            valid = ((rates > 0) & np.isfinite(rates) & np.isfinite(delay) & (delay >= 0)
                     & np.isfinite(transfer) & (transfer <= cfg.tau))
            if not np.all(valid):
                bs, ue = np.argwhere(nonlocal_tasks)[np.flatnonzero(~valid)[0]]
                raise ValueError(f'legacy {route} transfer exceeds or cannot be checked against '
                                 f'{cfg.tau:g} s at frame {frame}, BS {bs}, UE {ue}')
            worst[route] = max(worst[route], float(transfer.max(initial=0.0)))
    return {'frame_limit_s': cfg.tau, 'nonlocal_tasks': checked_tasks,
            'max_bs_transfer_s': worst['bs'], 'max_leo_transfer_s': worst['leo']}


def legacy_case(scenario, seed, frames=512):
    """Generate an audited S1 or S2 input episode or its exact prefix."""
    if scenario not in (S1, S2) or type(seed) is not int or seed not in SEEDS:
        raise ValueError(f'unknown legacy Milestone 3 case: {(scenario, seed)}')
    if type(frames) is not int or not 1 <= frames <= HORIZONS[scenario]:
        raise ValueError(f'legacy frame count must be in [1, {HORIZONS[scenario]}]: {frames!r}')

    from analysis.run_search_ablation import build_exogenous_tape
    from analysis.scale_3x10_trajectory import hash_inputs

    cfg = _legacy_config(frames)
    workloads = _legacy_workloads(scenario, seed, frames)
    tape = tuple(build_exogenous_tape(cfg, frames, seed))
    names = ('R_bs', 'R_sat', 'T_prop')
    step2.require(len(tape) == frames and all(entry[name].shape == TASK_SHAPE
                  for entry in tape for name in names), f'{scenario}/{seed}: malformed radio tape')
    _route_audit(cfg, workloads, tape)
    for entry in tape:
        for name in names:
            _readonly(entry[name])
        _readonly(entry['rng_state'][1])
    hashes = tuple(hash_inputs({'workload_bits': work, 'channels': {
        'R_bs_bps': entry['R_bs'], 'R_sat_bps': entry['R_sat'], 'T_prop_s': entry['T_prop'],
    }}) for work, entry in zip(workloads, tape, strict=True))
    return ScenarioCase(scenario, seed, cfg, workloads, hashes, legacy_tape=tape)


def workload_sha256(workloads):
    """Hash shape, dtype and C-order bytes using the frozen RF workload format."""
    array = np.ascontiguousarray(workloads)
    digest = sha256()
    digest.update(str(array.shape).encode('ascii'))
    digest.update(str(array.dtype).encode('ascii'))
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def case_evidence(case):
    """Return JSON-ready episode and per-frame input signatures for a case or prefix."""
    frames = len(case.workloads)
    data = {'scenario': case.scenario, 'seed': case.seed, 'frames': frames,
            'workload_sha256': workload_sha256(case.workloads),
            'workload_frame_sha256': [workload_sha256(work) for work in case.workloads],
            'reference_sha256': step2.checksum(list(case.hashes)), 'frame_hashes': list(case.hashes)}
    if case.scenario == S3:
        data['pass_window'] = list(PASS_WINDOW)
        data['pass_mask_sha256_uint8'] = sha256(case.pass_mask.astype(np.uint8).tobytes()).hexdigest()
    else:
        data['nominal_mbit_per_frame'] = NOMINAL_MBIT_PER_FRAME
        data['raw_transfer_audit'] = _route_audit(case.cfg, case.workloads, case.legacy_tape)
    return data


def _canonical_file(root, path):
    step2.require(path != root and path.is_relative_to(root) and '..' not in path.parts
                  and path.resolve() == path and path.is_file(),
                  f'expected a canonical regular file inside {root}: {path}')
    return path


def _read_artifact(root, path, *, expected=None, expected_sha=None):
    """Hash the same bytes parsed below using the Step 2 file receipt format."""
    raw = _canonical_file(root, path).read_bytes()
    receipt = {'path': path.relative_to(root).as_posix(), 'bytes': len(raw),
               'sha256': sha256(raw).hexdigest()}
    step2.require(expected is None or receipt == expected, f'archive receipt differs: {path}')
    step2.require(expected_sha is None or receipt['sha256'] == expected_sha,
                  f'archive SHA-256 differs: {path}')
    return raw, receipt


def _sealed_document(root, path, receipt):
    raw, _ = _read_artifact(root, path, expected=receipt)
    document = json.loads(raw)
    step2.require(document.pop('checksum', None) == step2.checksum(document),
                  f'archive document seal differs: {path}')
    return document


def _archive(project, relative, schema, expected_sha, input_key, input_name):
    root = project / relative
    raw, manifest_receipt = _read_artifact(root, root / 'manifest.json', expected_sha=expected_sha)
    manifest = json.loads(raw)
    if schema == M2_SCHEMA:
        step2.require(manifest.pop('checksum', None) == step2.checksum(manifest),
                      f'Milestone 2 manifest seal differs: {root}')
    identity = manifest['identity']
    attempt = identity['attempt']
    step2.require(step2.ATTEMPT_PATTERN.fullmatch(attempt) is not None
                  and manifest['attempt'] == (attempt if schema == M2_SCHEMA else f'attempts/{attempt}')
                  and manifest['schema'] == identity['schema'] == schema
                  and manifest['status'] == 'complete' and identity['stage'] == 'run'
                  and manifest['identity_sha256'] == step2.checksum(identity),
                  f'archive is incomplete or its identity differs: {root}')
    directory = root / 'attempts' / attempt
    identity_receipt, inputs_receipt = manifest['identity_receipt'], identity[input_key]
    step2.require(_sealed_document(root, directory / 'identity.json', identity_receipt) == identity,
                  f'archive identity document differs: {root}')
    inputs = _sealed_document(root, directory / input_name, inputs_receipt)
    receipts = {'manifest': manifest_receipt, 'identity': identity_receipt, 'inputs': inputs_receipt}
    return manifest, inputs, receipts


def _verify_protocol_files(project, protocol):
    for name in ('protocol', 'scene', 'calibration_archive'):
        _read_artifact(project, Path(protocol[f'{name}_path']), expected_sha=protocol[f'{name}_sha256'])
    snapshot = Path(protocol['snapshot_root'])
    sums, _ = _read_artifact(project, snapshot / 'SHA256SUMS',
                             expected_sha=protocol['snapshot_manifest_sha256'])
    # The accepted loader verifies the listed digests. Check here that it will
    # only read regular files in the bound snapshot through canonical paths.
    entries = sums.decode('utf-8').splitlines()
    step2.require(bool(entries), 'frozen RF snapshot has an empty SHA256SUMS')
    for entry in entries:
        digest, separator, name = entry.partition(' ')
        step2.require(step2.is_sha(digest) and separator and name[:1] in (' ', '*'),
                      'invalid frozen RF SHA256SUMS entry')
        _canonical_file(snapshot, snapshot / name[1:])


def rf_cases(project, sources):
    """Return five S3 cases, the unchanged RF protocol, and verified reference evidence.

    Run from the canonical project root because the accepted Step 2 loader opens
    its RF protocol and calibration archive using project-relative paths.
    """
    project = Path(project)
    step2.require(project.is_absolute() and project.resolve() == project and project == Path.cwd(),
                  f'RF inputs require the canonical project working directory: {project}')
    two, two_inputs, two_receipts = _archive(
        project, step2.OUTPUT_RELATIVE, step2.SCHEMA, STEP2_MANIFEST_SHA256,
        'evaluation_references', 'evaluation_references.json',
    )
    m2, m2_inputs, m2_receipts = _archive(
        project, M2_OUTPUT_RELATIVE, M2_SCHEMA, M2_MANIFEST_SHA256, 'inputs_receipt', 'inputs.json',
    )
    two_id, m2_id = two['identity'], m2['identity']
    protocol = two['rf_frozen_protocol']
    protocol_bytes = step2.json_bytes(protocol)
    frames = HORIZONS[S3]
    start, stop = PASS_WINDOW
    mask = (np.arange(frames) >= start) & (np.arange(frames) < stop)
    step2.require(
        m2_id['archive_manifests']['step2'] == two_receipts['manifest']
        and m2_id['inputs_sha256'] == step2.checksum(m2_inputs)
        and protocol_bytes == step2.json_bytes(m2['rf_frozen_protocol'])
        and protocol_bytes == step2.json_bytes(two_inputs['frozen_rf'])
        and protocol_bytes == step2.json_bytes(m2_inputs['frozen_rf'])
        and protocol['workload_prefix_frames'] == frames
        and protocol['workload_hashes_match_protocol'] is True
        and protocol['pass_mask_matches_first_128'] is True
        and protocol['pass_mask_first_128'] == mask.astype(int).tolist()
        and protocol['pass_mask_first_128_sha256_uint8'] == sha256(mask.astype(np.uint8)).hexdigest()
        and two_id['rf_pass'] == {'mask_inclusive_bounds': [start, stop - 1],
                                  'reference_relay_power_W': 10.0,
                                  'timestamp_rule': 'frozen SpaceAgent epoch plus frame times tau'},
        'Step 2 and Milestone 2 RF protocol, input lineage or pass window differ',
    )
    _verify_protocol_files(project, protocol)
    specs, hashes, regenerated_protocol = step2.prepare_specs(project, sources, step2.plan_for('run'))
    protocol_difference = step2.first_difference(regenerated_protocol, protocol)
    if protocol_difference is not None:
        raise ValueError(f'regenerated full RF protocol differs at {protocol_difference[0]}')
    regenerated = step2.evaluation_document(hashes, regenerated_protocol)
    for name, inputs in (('Step 2', two_inputs), ('Milestone 2', m2_inputs)):
        difference = step2.first_difference(regenerated, inputs)
        if difference is not None:
            raise ValueError(f'regenerated per-frame inputs differ from {name} at {difference[0]}')

    cases = {}
    for seed in SEEDS:
        spec = specs['rf', seed]
        cfg = deepcopy(spec['cfg'])
        _validate_physics(cfg, 'spaceagent', frames, RF_BANDWIDTHS_HZ)
        workload, pass_mask = spec['workloads'], spec['pass_mask']
        episode_hashes = tuple(hashes['rf', seed])
        step2.require(step2.json_bytes(vars(cfg)) == step2.json_bytes(two_id['rf_config'])
                      == step2.json_bytes(m2_id['rf_config'])
                      and cfg.online_training_enabled is False and spec['legacy_tape'] is None
                      and workload.shape == (frames, *TASK_SHAPE)
                      and workload_sha256(workload) == protocol['workload_prefix_hashes'][str(seed)]
                      and np.array_equal(pass_mask, mask)
                      and len(episode_hashes) == frames and all(map(step2.is_sha, episode_hashes)),
                      f'RF configuration, workload, pass mask or frame hashes differ for seed {seed}')
        cases[seed] = ScenarioCase(S3, seed, cfg, _readonly(workload.copy()), episode_hashes,
                                   pass_mask=_readonly(pass_mask.copy()))

    evidence = {'pass_window': list(PASS_WINDOW), 'step2': two_receipts, 'milestone2': m2_receipts,
                'cases': {str(seed): case_evidence(case) for seed, case in cases.items()}}
    return cases, protocol, evidence
