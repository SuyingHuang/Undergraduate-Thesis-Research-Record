"""Compare the online and frozen backbones on sealed Station_QSum states.

The committed optional LEO counts are the outcome of the online policy's
own search. Errors and hits against those counts measure self-commitment
agreement. All frame numbers and window starts are zero-based.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import csv
import io
import json
from multiprocessing import get_context
import os

from analysis import run_v2_milestone3_realistic as m3
from analysis.phase3a_replay import ACTION_FIELDS, _csv_value
from analysis.phase3a_run import _read_protocol

METHOD = 'Station_QSum'
FRAMES = 512
COLD = 64
WINDOWS = ('full512', 'cold64', 'transition64', 'warm', 'second_half')
AGREEMENT_REFERENCE = 'online_station_qsum_committed_optional_leo'


def _init_cpu():
    os.environ.update(CUDA_VISIBLE_DEVICES='', LDA_DEVICE='cpu')
    import torch

    torch.set_num_threads(1)


def _replay(job, *, reference, identity, weight, checkpoint, input_sha):
    """Recover each action input with the recorded action and the real legacy tape."""
    import numpy as np

    from analysis import p0_experiment as p0
    from analysis import phase3b_inputs as inputs
    from analysis import phase3b_policy as adapter
    from analysis.phase11_replay import _fixed_action, _topk
    from analysis.v2_milestone3_policy import _commit, _inputs, _routes, _state
    from analysis.run_search_ablation import make_env
    from core.agents.lda_agent import LDAAgent
    from core.models.dnn_model import get_input_vector

    s, r, method = job
    out, binding = inputs.OUT, inputs.binding(r)
    path = m3.check_receipt(out, reference, inputs.chunk(*job))
    doc = m3.read_sealed(path)
    m3.require((doc['job'], doc['binding'], doc['identity'], doc['weight'], doc['head'])
               == (list(job), binding, identity, weight, checkpoint),
               f'drift source binding differs: {job}')
    m3.verify_gate(out, out, doc['gate'])
    rows = doc['records']
    case = inputs.case_for(s, r, frames=FRAMES)
    m3.require(case.scenario == 'S1' and case.seed == binding['policy_seed']
               and case.cfg.channel_backend == 'legacy' and case.pass_mask is None
               and case.legacy_tape is not None and len(case.legacy_tape) == FRAMES
               and len(rows) == len(case.hashes) == FRAMES
               and (input_sha is None or m3.checksum(list(case.hashes)) == input_sha),
               f'invalid drift case or horizon: {job}')
    head_sha = checkpoint['head_sha256']
    adapter.verify(rows, case, method, weight, formal=True, head_sha256=head_sha)

    _, cfg, _ = p0.configure(case, p0.ONLINE)
    cfg.dnn_device = 'cpu'
    p0.policy.set_seed(binding['policy_seed'], use_cuda=False)
    env = make_env(cfg, binding['channel_seed'])
    observer = p0.Observer()
    scorer = object.__new__(LDAAgent)
    scorer.cfg = cfg
    scorer._configure_paoi_ablation()

    result = []
    updates = 0
    for frame, row in enumerate(rows):
        where = (*job, frame)
        quota = row['quota']
        m3.require(row['frame'] == frame and row['method'] == METHOD
                   and row['scenario'] == 'S1' and row['arm'] == 'legacy'
                   and row['compute_device'] == 'cuda:0' and row['load_scenario'] == s
                   and all(type(row.get(key)) is int and row[key] == value
                           for key, value in binding.items())
                   and quota['head_sha256'] == head_sha and m3.is_sha(quota['site_sha256']),
                   f'drift row identity differs: {where}')
        work, rates, exogenous = _inputs(case, env, frame, where)
        before, state_sha = _state(env)
        m3.require(env.frame_count == frame and row['state_hash'] == state_sha
                   and row['exogenous_hash'] == exogenous['exogenous_hash'],
                   f'drift predecision state or exogenous hash differs: {where}')
        env.prepare_frame()
        state = get_input_vector(work, env.Q_bs, env.Q_sat, env.E_BS, env.T_BS_left_prev,
                                 *rates[:2], T_prop=rates[2], tau=cfg.tau)[:1].contiguous().numpy()
        action = {key: np.asarray(row['action'][key]) for key in ACTION_FIELDS}
        topk = _topk(row, work, action)
        selected = (topk.optional & (action['b'] == 0)).sum(axis=1)
        m3.require(np.array_equal(topk.optional.sum(axis=1), quota['n'])
                   and int(selected.sum()) == row['selected_optional_k']
                   and quota['k'] == quota['kq'],
                   f'drift optional route counts differ: {where}')

        _fixed_action(scorer, p0.policy, env, work, rates, action, where)
        m3.require(action['G1'] == row['active_score'] and _state(env)[1] == state_sha,
                   f'drift fixed-action score or predecision state differs: {where}')
        routes = _routes(env, work, rates, action, where)
        committed = _commit(env, frame, work, action, routes, before, observer, where)
        m3.require(committed['after_state_hash'] == row['after_state_hash']
                   and committed['active_score'] == row['active_score'],
                   f'drift committed state or score differs: {where}')
        result.append((state, work, action['l'], topk.eligible, topk.forced_leo, selected,
                       quota, dict(frame=frame, state_hash=state_sha,
                                   exogenous_hash=row['exogenous_hash'],
                                   online_parameter_sha256=row['parameter_sha256_before'],
                                   updates_before=updates, updates_after=updates + row['online_updates'])))
        updates += row['online_updates']
    return result


def _measure(job, replay, actor, head, weight):
    import numpy as np
    import torch

    from analysis import phase3b_model as model
    from analysis.scale_3x10_topk_decoder import TopKDecoder
    from analysis.search_ablation import array_hash

    with torch.inference_mode():
        for state, work, local, eligible, forced, selected, quota, row in replay:
            where = (*job, row['frame'])
            n = np.asarray(quota['n'], dtype=int)
            state = torch.from_numpy(state).to('cuda:0')
            logits, forecast, sites = model.backbone_outputs(actor, state)
            probs = model.probabilities(head(sites), torch.as_tensor(n[None], device=sites.device))
            mu = model.expectations(probs)[0].cpu().numpy()
            probs = probs[0].cpu().numpy()
            logits = logits[0].cpu().numpy()
            site_sha = array_hash(sites.cpu().numpy())
            m3.require(sites.shape == (1, 3, 64) and np.isfinite(mu).all()
                       and np.isfinite(probs).all(), f'invalid frozen quota output: {where}')
            k0, kq = map(int, model.optional_totals(float(forecast.item()), int(forced.sum()), n, mu))
            topk = TopKDecoder(logits, local, work, sat_ok=eligible, bs_ok=~forced)
            q = model.allocate(kq, mu, topk, logits)
            online_mu, online_probs, online_q = (np.asarray(quota[key]) for key in ('mu', 'probs', 'q'))

            if row['frame'] < COLD:
                m3.require(row['updates_before'] == 0
                           and row['online_parameter_sha256'] == weight['tensor_sha256']
                           and site_sha == quota['site_sha256']
                           and np.array_equal(logits, quota['logits'])
                           and np.array_equal(mu, online_mu) and np.array_equal(probs, online_probs)
                           and (k0, kq) == (quota['k0'], quota['kq'])
                           and np.array_equal(q, online_q)
                           and np.array_equal(topk.prefix(kq), quota['global_mask'])
                           and np.array_equal(model.station_mask(topk, q), quota['target_mask']),
                           f'cold64 CUDA replay differs: {where}')
            else:
                m3.require(row['updates_before'] > 0, f'online update missing after cold64: {where}')

            mu_delta = online_mu - mu
            tv = 0.5 * np.abs(online_probs - probs).sum(axis=-1)
            total = int(selected.sum())
            row.update(dict(
                online_site_sha256=quota['site_sha256'], frozen_site_sha256=site_sha,
                online_mu=online_mu.tolist(), frozen_mu=mu.tolist(),
                online_q=online_q.tolist(), frozen_q=q.tolist(),
                optional_capacity=n.tolist(), committed_optional_by_bs=selected.tolist(),
                committed_optional_total=total,
                mu_mean_abs_shift=float(np.abs(mu_delta).mean()), mean_station_tv=float(tv.mean()),
                site_hash_match=int(site_sha == quota['site_sha256']),
                q_all_stations_match=int(np.array_equal(online_q, q)),
                q_mean_abs_shift=float(np.abs(online_q - q).mean()),
            ))
            for key, frozen in (('k0', k0), ('kq', kq)):
                online = quota[key]
                row.update({f'online_{key}': online, f'frozen_{key}': frozen,
                            f'{key}_match': int(online == frozen),
                            f'{key}_shift': online - frozen, f'{key}_abs_shift': abs(online - frozen)})
                for side, value in (('online', online), ('frozen', frozen)):
                    row[f'{side}_{key}_self_commit_bias'] = value - total
                    row[f'{side}_{key}_self_commit_abs_error'] = abs(value - total)
                    row[f'{side}_{key}_self_commit_hit'] = int(value == total)
            for side, applied_q, applied_mu in (('online', online_q, online_mu), ('frozen', q, mu)):
                q_bias, mu_bias = applied_q - selected, applied_mu - selected
                row[f'{side}_q_self_commit_all_stations_hit'] = int(not q_bias.any())
                row[f'{side}_q_self_commit_station_hits'] = int((q_bias == 0).sum())
                row[f'{side}_q_self_commit_mae'] = float(np.abs(q_bias).mean())
                row[f'{side}_mu_self_commit_mae'] = float(np.abs(mu_bias).mean())
                for i in range(3):
                    row[f'{side}_bs{i}_q_self_commit_bias'] = int(q_bias[i])
                    row[f'{side}_bs{i}_q_self_commit_abs_error'] = int(abs(q_bias[i]))
                    row[f'{side}_bs{i}_q_self_commit_hit'] = int(q_bias[i] == 0)
                    row[f'{side}_bs{i}_mu_self_commit_bias'] = float(mu_bias[i])
            for i in range(3):
                row[f'bs{i}_mu_shift'] = float(mu_delta[i])
                row[f'bs{i}_tv'] = float(tv[i])
                row[f'bs{i}_q_shift'] = int(online_q[i] - q[i])
            yield row


def _summaries(inputs, by_seed):
    for (s, seed), rows in by_seed.items():
        windows = {name: (start, stop) for name, start, stop in inputs.windows(s)}
        for name in WINDOWS:
            start, stop = windows[name]
            group = [row for row in rows if start <= row['frame'] < stop]
            n = len(group)
            m3.require(n == (stop - start) * 2, f'incomplete drift window: {(s, seed, name)}')
            info = dict(scenario=s, model_seed=seed, window=name, start_frame=start, stop_frame=stop,
                        agreement_reference=AGREEMENT_REFERENCE, replicate_count=2, frame_count=n,
                        station_frame_count=3 * n,
                        pre_update_frame_count=sum(row['updates_before'] == 0 for row in group),
                        online_update_events=sum(row['updates_after'] - row['updates_before'] for row in group))
            info['post_update_frame_count'] = n - info['pre_update_frame_count']
            for key in ('protocol_sha256', 'science_sha256', 'gate_sha256', 'head_sha256',
                        'frozen_parameter_sha256'):
                info[key] = group[0][key]
            for key, value in group[0].items():
                if type(value) not in (int, float) or key in (
                        'frame', 'replicate_id', 'model_seed', 'policy_seed', 'workload_seed', 'channel_seed'):
                    continue
                total = sum(row[key] for row in group)
                if key.endswith(('_hit', '_match', '_hits')):
                    denom = 3 * n if key.endswith('_station_hits') else n
                    info[f'{key}_count'] = total
                    info[f'{key}_denominator'] = denom
                    info[f'{key}_rate'] = total / denom
                else:
                    info[f'mean_{key}'] = total / n
            yield info


def _csv_bytes(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows({key: _csv_value(value) for key, value in row.items()} for row in rows)
    return stream.getvalue().encode('utf-8')


def _verify_sources(root, sources):
    m3.require(isinstance(sources, dict) and sources, 'missing Phase 3B runtime source bindings')
    for name, digest in sources.items():
        path = root / name
        m3.require(m3.is_sha(digest) and path.is_relative_to(root)
                   and path.relative_to(root).as_posix() == name
                   and m3.receipt(root, path)['sha256'] == digest, f'runtime source differs: {name}')


def run(workers=10):
    m3.require(workers > 0, 'workers must be positive')
    m3.gpu_environment()

    from analysis import p0_experiment as p0
    from analysis import phase3b_inputs as inputs
    from analysis import phase3b_model as model
    from analysis import phase3b_policy as adapter
    from analysis import phase3b_train as train

    root, out = inputs.ROOT, inputs.OUT
    protocol_bytes, protocol_sha = _read_protocol(out)
    protocol = json.loads(protocol_bytes)
    _verify_sources(root, protocol['runtime_sources'])
    weights = adapter.weights()
    m3.product(weights, m3.SEEDS, 'Phase 3B initial weights')
    frozen_weights = {str(seed): weight for seed, weight in weights.items()}
    m3.require(protocol['weights'] == frozen_weights, 'frozen M2 weight bindings differ')

    manifest_path = out / 'checkpoint_manifest.json'
    manifest_ref = m3.receipt(out, manifest_path)
    manifest = m3.read_sealed(manifest_path)
    m3.verify_gate(out, out, manifest['gate'])
    checkpoints = train.checkpoints()
    m3.product(checkpoints, m3.SEEDS, 'Phase 3B quota checkpoints')
    m3.require(manifest['protocol_sha256'] == protocol_sha
               and manifest['checkpoints'] == {str(seed): head for seed, head in checkpoints.items()},
               'frozen quota checkpoint manifest differs')
    for seed, head in checkpoints.items():
        m3.require(head['seed'] == seed and m3.is_sha(head['head_sha256']),
                   f'invalid quota checkpoint identity: {seed}')
        m3.check_receipt(out, head['file'], out / head['file']['path'])

    science_path = out / 'science.json'
    science_ref = m3.receipt(out, science_path)
    science = m3.read_sealed(science_path)
    jobs = list(inputs.jobs())
    m3.product(jobs, ((s, r, method) for s in inputs.SCENARIOS for r in range(10)
                      for method in inputs.METHODS), 'Phase 3B jobs')
    m3.product(science['chunks'], ('/'.join(map(str, job)) for job in jobs), 'Phase 3B science chunks')
    selected = [job for job in jobs if job[2] == METHOD]
    m3.require(m3.is_sha(science['identity']) and len(selected) == 80, 'invalid drift job product')
    input_hashes = protocol.get('input_hashes')
    if input_hashes is not None:
        m3.product(input_hashes, (f'{s}/{r}' for s, r, _ in selected), 'Phase 3B input receipts')
        m3.require(all(map(m3.is_sha, input_hashes.values())), 'invalid Phase 3B input hash')
    gate = science['gate']
    m3.verify_gate(out, out, gate)
    m3.require(not m3.gpu_occupants(), 'pinned GPU is occupied before drift inference')
    m3.initialize_cuda(out, out, gate)

    models = {}
    for seed, weight in weights.items():
        actor = p0.bound_model(p0.M2, weight).eval().requires_grad_(False).to('cuda:0')
        head = train.load_head(seed).eval().requires_grad_(False).to('cuda:0')
        m3.require(model.head_hash(head) == checkpoints[seed]['head_sha256'],
                   f'loaded quota head differs: {seed}')
        models[seed] = actor, head

    def replays(pool):
        pending = deque()
        for job in selected:
            s, r, _ = job
            seed = inputs.binding(r)['model_seed']
            key = '/'.join(map(str, job))
            task = pool.submit(_replay, job, reference=science['chunks'][key],
                               identity=science['identity'], weight=weights[seed],
                               checkpoint=checkpoints[seed],
                               input_sha=None if input_hashes is None else input_hashes[f'{s}/{r}'])
            pending.append((job, seed, task))
            if len(pending) >= 2 * workers:
                yield pending.popleft()
        yield from pending

    frames, by_seed = [], {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                             initializer=_init_cpu) as pool:
        for job, seed, task in replays(pool):
            s, r, _ = job
            key = '/'.join(map(str, job))
            labels = dict(scenario=s, protocol_scenario='S1', method=METHOD, **inputs.binding(r),
                          agreement_reference=AGREEMENT_REFERENCE, compute_device='cuda:0',
                          protocol_sha256=protocol_sha, science_sha256=science_ref['sha256'],
                          chunk_sha256=science['chunks'][key]['sha256'], gate_sha256=gate['sha256'],
                          head_sha256=checkpoints[seed]['head_sha256'],
                          frozen_parameter_sha256=weights[seed]['tensor_sha256'])
            episode = [{**labels, **row} for row in _measure(job, task.result(), *models[seed], weights[seed])]
            frames.extend(episode)
            by_seed.setdefault((s, seed), []).extend(episode)

    from analysis.v2_milestone2_offline import model_signature

    for seed, (actor, head) in models.items():
        m3.require(model.head_hash(head) == checkpoints[seed]['head_sha256']
                   and model_signature(actor)['tensor_sha256'] == weights[seed]['tensor_sha256'],
                   f'frozen model changed during drift inference: {seed}')
    m3.require(len(frames) == 80 * FRAMES and len(by_seed) == 8 * len(m3.SEEDS),
               'incomplete Phase 3B drift frame product')
    _verify_sources(root, protocol['runtime_sources'])
    m3.require(_read_protocol(out)[1] == protocol_sha, 'Phase 3B protocol changed during drift inference')
    m3.check_receipt(out, science_ref, science_path)
    m3.check_receipt(out, manifest_ref, manifest_path)
    m3.verify_gate(out, out, gate)

    summary = list(_summaries(inputs, by_seed))
    outputs = (out / 'drift_frames.csv', out / 'drift_summary.csv')
    for path, rows in zip(outputs, (frames, summary), strict=True):
        m3.write_atomic(out, path, _csv_bytes(rows))
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    for path in run(parser.parse_args(argv).workers):
        print(path)


if __name__ == '__main__':
    main()
