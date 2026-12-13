"""Build the Phase 3B teacher dataset by replaying the sealed Phase 3A C actions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis import run_v2_milestone3_realistic as m3


METHOD = 'C_trueDPP_b16'
FRAMES = 512
REPLICATES = range(10)
ARCHIVE_SHA256 = {
    'protocol.json': '8682d879f3fcd386aff4f865359e02ae004772ab312de40f6f5089f274d3ac69',
    'science.json': '3a74a1fb2fcd6ec9fecf374a324ee5bca46905cf5d9528baeda690923a23f6ad',
    'manifest.json': '5f9edbd7720e79185f0177bcc10768a3a79e7fdbb9f193ffb733fce3dc56d27a',
}
OUTPUTS = ('teacher.npz', 'train_validation_split.csv', 'teacher_dataset_manifest.json')
ACTION_FIELDS = ('b', 'l', 'f_bs', 'f_sat')
REPLAY_FIELDS = ('state_hash', 'after_state_hash', 'exogenous_hash', 'action_hash', 'active_score')


def extract(s, r, rows, case, channel_seed):
    """Verify a prefix from frame zero and return one example per committed C frame.

    Raw policy rows carry the S1 identity. Chunk rows additionally carry the
    load and replicate binding. The caller supplies the case and its channel
    seed, so the same replay can extract held-out examples separately.
    """
    import numpy as np

    from analysis import p0_experiment as p0
    from analysis import phase3a_inputs as historical
    from analysis import v2_milestone3_policy as policy
    from analysis.phase11_replay import _fixed_action
    from analysis.run_search_ablation import make_env, state_summary
    from analysis.scale_3x10_topk_decoder import TopKDecoder
    from core.agents.lda_agent import LDAAgent
    from core.models.dnn_model import get_input_vector

    binding = historical.binding(r)
    r = binding['replicate_id']
    horizon = len(case.workloads)
    where = (s, r, METHOD)
    m3.require(type(channel_seed) is int and channel_seed in (31000 + r, 32000 + r)
               and s in historical.SCENARIOS, f'invalid replay binding: {where}')
    binding.update(channel_seed=channel_seed, workload_seed=channel_seed + 10000)
    m3.require(case.scenario == 'S1' and case.seed == binding['policy_seed']
               and case.cfg.channel_backend == 'legacy'
               and case.pass_mask is None and case.legacy_tape is not None
               and 0 < len(rows) <= horizon == len(case.hashes) == len(case.legacy_tape) <= FRAMES,
               f'invalid S1 case or replay prefix: {where}')

    _, cfg, _ = p0.configure(case, METHOD)
    cfg.dnn_device = 'cpu'
    policy.set_seed(case.seed, use_cuda=False)
    env = make_env(cfg, channel_seed)
    scorer = object.__new__(LDAAgent)
    scorer.cfg = cfg
    scorer._configure_paoi_ablation()
    observer = p0.Observer()
    states, optional, forced, local, actions = [], [], [], [], []
    action_hashes, scores = [], []
    for frame, row in enumerate(rows):
        here = (*where, frame)
        m3.require((row['scenario'], row['seed'], row['method'], row['frame'], row['arm'],
                    row['compute_device']) == ('S1', case.seed, METHOD, frame, 'legacy', 'cpu')
                   and type(row['frame']) is int and type(row['seed']) is int
                   and row.get('load_scenario', s) == s
                   and type(row.get('policy_seed')) is int
                   and all(key not in row or (type(row[key]) is int and row[key] == value)
                           for key, value in binding.items()),
                   f'archived frame binding differs: {here}')
        work, rates, exogenous = policy._inputs(case, env, frame, here)
        before, state_hash = policy._state(env)
        m3.require(env.frame_count == frame and row['state_hash'] == state_hash
                   and row['exogenous_hash'] == exogenous['exogenous_hash'] == policy.base.hash_inputs(row)
                   and (frame == 0 or rows[frame - 1]['after_state_hash'] == state_hash),
                   f'archived input or pre-decision state chain differs: {here}')

        env.prepare_frame()
        state = get_input_vector(work, env.Q_bs, env.Q_sat, env.E_BS, env.T_BS_left_prev,
                                 rates[0], rates[1], T_prop=rates[2], tau=cfg.tau)[0].numpy().copy()
        m3.require(state.ndim == 1 and state.dtype == np.float32 and np.isfinite(state).all()
                   and state_summary(env)['hash'] == state_hash,
                   f'invalid prepared actor state: {here}')

        archived_action = row['action']
        action = {name: np.asarray(archived_action[name]) for name in ACTION_FIELDS}
        # The Phase 3A chunk seal covers the full recorded action.
        action_hash = m3.checksum(archived_action)
        m3.require(action_hash == m3.checksum({name: array.tolist() for name, array in action.items()})
                   and row.get('action_hash', action_hash) == action_hash,
                   f'archived action hash differs: {here}')
        bs_ok, sat_ok = policy._legacy_route_masks(env, work, rates)
        decoder = TopKDecoder(np.zeros_like(work), action['l'], work, bs_ok=bs_ok, sat_ok=sat_ok)
        m3.require(decoder.is_legal(action['b']), f'archived action is physically infeasible: {here}')
        _fixed_action(scorer, policy, env, work, rates, action, here)
        m3.require(action['G1'] == row['active_score'] and state_summary(env)['hash'] == state_hash,
                   f'fixed action score or state differs: {here}')
        routes = policy._routes(env, work, rates, action, here)
        committed = policy._commit(env, frame, work, action, routes, before, observer, here)
        checked = ('after_state_hash', 'active_score', 'true_dpp_accepted', 'physical_violations',
                   'physical_raw_excess', 'bs_node_frequency_hz', 'bs_old_node_frequency_hz',
                   'sat_node_frequency_hz', 'sat_node_energy_j')
        m3.require(all(committed[key] == row[key] for key in checked),
                   f'committed state, score or physical ledger differs: {here}')

        states.append(state)
        optional.append(decoder.optional)
        forced.append(decoder.forced_leo)
        local.append(action['l'] == 1)
        actions.append(action['b'])
        action_hashes.append(action_hash)
        scores.append(action['G1'])

    optional = np.stack(optional)
    actions = np.asarray(actions, dtype=np.uint8)
    size = len(rows)
    return dict(
        states=np.stack(states), optional=optional, forced=np.stack(forced), local=np.stack(local),
        actions=actions, n=optional.sum(axis=2, dtype=np.int64),
        y=(optional & (actions == 0)).sum(axis=2, dtype=np.int64),
        frame=np.arange(size, dtype=np.int64), replicate_id=np.full(size, r, dtype=np.int64),
        scenario=np.full(size, s), state_hash=np.asarray([row['state_hash'] for row in rows]),
        after_state_hash=np.asarray([row['after_state_hash'] for row in rows]),
        exogenous_hash=np.asarray([row['exogenous_hash'] for row in rows]),
        action_hash=np.asarray(action_hashes), active_score=np.asarray(scores, dtype=np.float64),
    )


def _archive(historical):
    out = historical.OUT
    files = {name: m3.receipt(out, out / name) for name in ARCHIVE_SHA256}
    m3.require(all(files[name]['sha256'] == digest for name, digest in ARCHIVE_SHA256.items()),
               f'pinned Phase 3A archive SHA-256 differs: {out}')
    protocol = json.loads((out / 'protocol.json').read_bytes())
    science = m3.read_sealed(out / 'science.json')
    identity = m3.checksum(dict(protocol_sha256=ARCHIVE_SHA256['protocol.json'], protocol=protocol))
    jobs = [list(job) for job in historical.jobs()]
    episodes = [(s, r) for s in historical.SCENARIOS for r in REPLICATES]
    m3.require(jobs == protocol['jobs'] and science['identity'] == identity
               and set(science['chunks']) == {'/'.join(map(str, job)) for job in jobs}
               and set(protocol['input_hashes']) == {f'{s}/{r}' for s, r in episodes}
               and len(episodes) == len(set(episodes)) == 80,
               'pinned Phase 3A job inventory or protocol identity differs')
    m3.verify_gate(out, out, science['gate'])
    return episodes, files, protocol, science


def _read_episode(episode, *, input_hashes, identity, gate, receipts):
    from analysis import phase3a_inputs as historical
    from analysis import phase3a_policy

    s, r = episode
    key = f'{s}/{r}/{METHOD}'
    path = historical.chunk(s, r, METHOD)
    receipt = receipts[key]
    document = m3.read_sealed(m3.check_receipt(historical.OUT, receipt, path))
    binding = historical.binding(r)
    m3.require(document['job'] == [s, r, METHOD]
               and m3.checksum(document['binding']) == m3.checksum(binding)
               and document['identity'] == identity and document['gate'] == gate
               and document['weight'] is None,
               f'sealed Phase 3A teacher chunk binding differs: {key}')
    case = historical.case_for(s, r, frames=FRAMES)
    case_hash = m3.checksum(list(case.hashes))
    m3.require(case_hash == input_hashes[f'{s}/{r}'], f'protocol input digest differs: {key}')
    rows = document['records']
    phase3a_policy.verify(rows, case, METHOD, None, formal=True)
    for row in rows:
        m3.require(any(candidate['b'] == row['action']['b']
                       and candidate['active_score'] == row['active_score']
                       for candidate in row['search_record']['candidate_path']),
                   f'committed action missing from the sealed C path: {key}/{row["frame"]}')
    data = extract(s, r, rows, case, binding['channel_seed'])
    evidence = dict(
        job=document['job'], binding=binding, chunk=receipt, frames=len(rows),
        input_hashes_sha256=case_hash, initial_state_hash=rows[0]['state_hash'],
        final_state_hash=rows[-1]['after_state_hash'],
        replay_sha256={name: m3.checksum(data[name].tolist()) for name in REPLAY_FIELDS},
        verified_frames=dict.fromkeys((*REPLAY_FIELDS, 'binding', 'physical', 'C_action_path'),
                                      len(rows)),
    )
    return data, evidence


def _array_checks(array):
    return dict(dtype=array.dtype.str, shape=list(array.shape),
                sha256=hashlib.sha256(array.tobytes(order='C')).hexdigest())


def _distribution(data, selection):
    import numpy as np

    states = data['states'][selection]
    counts = {}
    for name in ('n', 'y'):
        counts[name] = [np.bincount(station, minlength=11).tolist()
                        for station in data[name][selection].T]
    return dict(
        rows=len(states), states=dict(min=states.min(axis=0).tolist(),
                                     max=states.max(axis=0).tolist(),
                                     mean=states.mean(axis=0, dtype=np.float64).tolist()),
        station_histogram_0_to_10=counts,
        users_by_station={name: data[name][selection].sum(axis=(0, 2)).tolist()
                          for name in ('optional', 'forced', 'local', 'actions')},
    )


def _publish(out, data, split, manifest):
    import numpy as np

    dataset, split_path, sealed = (m3.contained(out, out / name) for name in OUTPUTS)
    with TemporaryDirectory(dir=out, prefix='.teacher-') as directory:
        staging = Path(directory)
        np.savez(staging / dataset.name, **data)
        with (staging / split_path.name).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(split[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(split)

        try:
            for path in (dataset, split_path):
                os.link(staging / path.name, path)
            manifest['dataset'] = m3.receipt(out, dataset)
            manifest['train_validation_split'] = m3.receipt(out, split_path)
            m3.seal(out, staging / sealed.name, manifest)
            os.link(staging / sealed.name, sealed)
        except BaseException:
            for path in (sealed, split_path, dataset):
                staged = staging / path.name
                if staged.exists() and path.exists() and path.samefile(staged):
                    path.unlink()
            raise
    return sealed


def run(workers=12):
    """Write the complete historical teacher matrix once, without touching Phase 3A."""
    m3.require(type(workers) is int and workers >= 1, 'worker count must be positive')
    os.environ.update(CUDA_VISIBLE_DEVICES='', LDA_DEVICE='cpu', OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')

    import numpy as np

    from analysis import phase3a_inputs as historical
    from analysis import phase3b_inputs as inputs

    out = inputs.OUT
    m3.require(tuple(inputs.SCENARIOS) == historical.SCENARIOS
               and inputs.ROOT == historical.ROOT
               and out == historical.OUT.with_name('phase3b_station_quota_5seed'),
               'unexpected Phase 3B output or scenario inventory')
    for name in OUTPUTS:
        path = m3.contained(out, out / name)
        m3.require(not path.exists(), f'teacher output already exists: {path}')

    episodes, source_files, protocol, science = _archive(historical)
    read = partial(_read_episode, input_hashes=protocol['input_hashes'], identity=science['identity'],
                   gate=science['gate'],
                   receipts={f'{s}/{r}/{METHOD}': science['chunks'][f'{s}/{r}/{METHOD}']
                             for s, r in episodes})
    batches, evidence, split = [], [], []
    with ProcessPoolExecutor(max_workers=min(workers, len(episodes)),
                             mp_context=get_context('spawn')) as pool:
        for index, ((s, r), (data, witness)) in enumerate(zip(episodes, pool.map(read, episodes),
                                                            strict=True)):
            start = index * FRAMES
            m3.require(len(data['frame']) == FRAMES, f'incomplete teacher episode: {s}/{r}')
            split.append(dict(scenario=s, **witness['binding'],
                              split='train' if r <= 6 else 'validation',
                              start_row=start, stop_row=start + FRAMES, frames=FRAMES))
            batches.append(data)
            evidence.append(witness)

    data = {name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]}
    train = data['replicate_id'] <= 6
    m3.require(len(train) == 40960 and train.sum() == 28672, 'teacher split row count differs')
    manifest = dict(
        schema='phase3b-teacher-v1', rows=len(train), trajectories=len(evidence),
        protocol_scenario='S1', channel_backend='legacy', method=METHOD,
        source=dict(directory=historical.OUT.relative_to(inputs.ROOT).as_posix(),
                    files=source_files, science_identity=science['identity'], gate=science['gate'],
                    episodes=evidence),
        implementation=m3.receipt(inputs.ROOT, Path(__file__).resolve()),
        arrays={name: _array_checks(array) for name, array in data.items()},
        features=['states'], labels=['optional', 'forced', 'local', 'actions', 'n', 'y'],
        row_order=['scenario', 'replicate_id', 'frame'],
        split=dict(train_replicate_ids=list(range(7)), validation_replicate_ids=list(range(7, 10)),
                   csv_row_ranges='zero-based, stop excluded'),
        distribution=dict(all=_distribution(data, slice(None)), train=_distribution(data, train),
                          validation=_distribution(data, ~train)),
    )
    out.mkdir(parents=True, exist_ok=True)
    return _publish(out, data, split, manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    print(run(parser.parse_args(argv).workers))


if __name__ == '__main__':
    main()
