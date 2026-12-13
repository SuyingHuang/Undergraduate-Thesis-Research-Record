"""Measure Phase 3C drift on each treatment's sealed predecision states."""

from contextlib import contextmanager
from copy import deepcopy
from math import sqrt
from threading import Lock

import numpy as np
import torch

from analysis import phase3b_model as quota_model
from analysis import phase3c_inputs as inputs
from analysis.phase3c_online import Anchor
from analysis.phase3c_policy import _head_distribution, _sites_hash
from analysis.phase3c_run import load_job
from analysis.phase3c_states import boundary, iter_states, snapshot_at
from analysis.run_v2_milestone3_realistic import require
from analysis.scale_3x10_topk_decoder import TopKDecoder
from core.models.v2_actors import HierarchicalEquivariantActor


FRAMES = 512
CF_MOTHERS = ('Station_K0_SD', 'Station_QSum')
_INFERENCE_LOCK = Lock()


@contextmanager
def _decision_inference():
    # M3 enables deterministic algorithms and inference mode for decision forwards.
    with _INFERENCE_LOCK, torch.inference_mode():
        previous = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            yield
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def _module(factory, state, device, trainable):
    # Allocate from the snapshot without consuming the caller's RNG state.
    with torch.device('meta'):
        module = factory()
    module.to_empty(device=device).load_state_dict(state, strict=True)
    return module.eval().requires_grad_(trainable)


def _relative(delta, reference):
    return delta / reference if reference else (None if delta else 0.)


def _parameter_l2(initial, current):
    squared = {}
    for name, reference in initial.items():
        reference = reference.numpy().astype(float)
        delta = current[name].numpy().astype(float) - reference
        norms = squared.setdefault(name.partition('.')[0], np.zeros(2))
        norms += (np.square(delta).sum(), np.square(reference).sum())
    delta, reference = map(sqrt, np.sum(list(squared.values()), axis=0))
    modules = {f'{name}_l2': _relative(sqrt(d), sqrt(r)) for name, (d, r) in squared.items()}
    return delta, _relative(delta, reference), modules


def _site_metrics(live, anchor):
    live, anchor = (sites[0].numpy().astype(float) for sites in (live, anchor))
    metrics = {}
    pairs = [(live.ravel(), anchor.ravel()), *zip(live, anchor, strict=True)]
    for suffix, (current, initial) in zip(('', '0', '1', '2'), pairs, strict=True):
        current_norm, initial_norm = map(float, (np.linalg.norm(current), np.linalg.norm(initial)))
        if np.array_equal(current, initial):
            cosine = 1.
        elif current_norm and initial_norm:
            cosine = float(np.clip(np.dot(current, initial) / (current_norm * initial_norm), -1., 1.))
        else:
            cosine = float(current_norm == initial_norm)
        metrics[f'cos_sites{suffix}'] = cosine
        metrics[f'rel_l2_sites{suffix}'] = _relative(float(np.linalg.norm(current - initial)), initial_norm)
    return metrics


def _exact(actual, saved):
    expected = np.asarray(saved, dtype=actual.dtype)
    return actual.shape == expected.shape and actual.tobytes() == expected.tobytes()


def _measure(row, replay, actor, initial_actor, head, initial_head, *, anchored, device, where):
    quota, n = row['quota'], replay['n']
    with _decision_inference():
        state = replay['state'].to(device)
        live = quota_model.backbone_outputs(actor, state)
        frozen = live if actor is initial_actor else quota_model.backbone_outputs(initial_actor, state)
        logits, forecast, live_sites = live
        frozen_logits, frozen_forecast, anchor_sites = frozen

        def predict(model, sites):
            probs, mu, _, _ = _head_distribution(model, sites, n, False)
            return probs, mu

        live_initial = predict(initial_head, live_sites)
        anchor_initial = live_initial if frozen is live else predict(initial_head, anchor_sites)
        live_current = live_initial if head is initial_head else predict(head, live_sites)
        if frozen is live:
            anchor_current = live_current
        else:
            anchor_current = anchor_initial if head is initial_head else predict(head, anchor_sites)

        live_sites = live_sites.cpu()
        anchor_sites = live_sites if frozen is live else anchor_sites.cpu()
        logits = logits[0].cpu().numpy().astype(float)
        forecast = float(forecast.item())
        if frozen is live:
            frozen_logits, frozen_forecast = logits, forecast
        else:
            frozen_logits = frozen_logits[0].cpu().numpy().astype(float)
            frozen_forecast = float(frozen_forecast.item())

    live_sha = _sites_hash(live_sites)
    anchor_sha = live_sha if frozen is live else _sites_hash(anchor_sites)
    applied_sha = anchor_sha if anchored else live_sha
    probs, mu = anchor_current if anchored else live_current
    require(live_sha == quota['live_site_sha256'] and applied_sha == quota['site_sha256'],
            f'Phase 3C site bytes differ: {where}')
    for field, value in (('logits', logits), ('probs', probs), ('mu', mu)):
        require(_exact(value, quota[field]), f'Phase 3C quota {field} differs: {where}')

    action, search = replay['action'], row['search_record']
    topk = TopKDecoder(logits, action['l'], replay['work'], sat_ok=row['eligible_sat_mask'],
                       bs_ok=~np.asarray(row['forced_sat_mask'], dtype=bool))
    require(list(topk.ranking) == search['ranked_optional_flat_indices']
            and np.array_equal(topk.optional, replay['optional'])
            and n.tolist() == quota['n'] and forecast == search['forecast_total_leo'],
            f'Phase 3C ranking, capacity or count forecast differs: {where}')
    mandatory = int(topk.forced_leo.sum())

    k0, live_kq = quota_model.optional_totals(forecast, mandatory, n, live_current[1])
    frozen_k0, anchor_current_kq = quota_model.optional_totals(frozen_forecast, mandatory, n, anchor_current[1])
    _, anchor_kq = quota_model.optional_totals(forecast, mandatory, n, anchor_initial[1])
    _, live_initial_kq = quota_model.optional_totals(forecast, mandatory, n, live_initial[1])
    kq = anchor_current_kq if anchored else live_kq
    target_k = kq if row['method'].startswith('Station_QSum') else k0
    target = quota_model.allocate(target_k, mu, topk, logits)
    selected_k = topk.optional_count(action['b'])
    require((k0, kq, target_k) == (quota['k0'], quota['kq'], quota['k'])
            and target.tolist() == quota['q']
            and quota_model.station_mask(topk, target).tolist() == quota['target_mask']
            and topk.prefix(target_k).tolist() == quota['global_mask']
            and np.array_equal(replay['y'], (topk.optional & (action['b'] == 0)).sum(axis=1))
            and selected_k == int(replay['y'].sum()) == row['selected_optional_k'],
            f'Phase 3C target or committed count differs: {where}')

    live_q = quota_model.allocate(live_kq, live_current[1], topk, logits)
    anchor_q = quota_model.allocate(anchor_current_kq, anchor_current[1], topk, logits)
    tv = .5 * np.abs(live_current[0] - anchor_current[0]).sum(axis=1)
    mu_change = live_current[1] - anchor_current[1]
    feature = dict(**_site_metrics(live_sites, anchor_sites),
                   logits_mae=float(np.abs(logits - frozen_logits).mean()),
                   k0=k0, frozen_k0=frozen_k0, k0_shift=k0 - frozen_k0,
                   k0_match=int(k0 == frozen_k0), prob_tv=float(tv.mean()),
                   kq_match=int(live_kq == anchor_current_kq), q_match=int(np.array_equal(live_q, anchor_q)))
    log_probs = np.log(probs, out=np.zeros_like(probs), where=probs > 0)
    entropy = -(probs * log_probs).sum(axis=1)
    modes, max_prob = probs.argmax(axis=1), probs.max(axis=1)
    quota_metrics = dict(k0=k0, kq=kq, k4=min(4, int(n.sum())), anchor_kq=anchor_kq, live_kq=live_kq,
                         live_initial_kq=live_initial_kq, anchor_current_kq=anchor_current_kq,
                         selected_k=selected_k, target_k=target_k, entropy=float(entropy.mean()),
                         mode_zero=int((modes == 0).sum()), mode_nonzero=int((modes != 0).sum()),
                         saturated=int((max_prob >= .99).sum()))
    expectations = dict(live_initial_mu=live_initial[1], anchor_initial_mu=anchor_initial[1],
                        live_current_mu=live_current[1], anchor_current_mu=anchor_current[1])
    for i in range(3):
        feature.update({f'prob_tv{i}': float(tv[i]), f'mu_shift{i}': float(mu_change[i]),
                        f'q_shift{i}': int(live_q[i] - anchor_q[i]),
                        f'q_match{i}': int(live_q[i] == anchor_q[i])})
        quota_metrics.update({f'mu{i}': float(mu[i]), f'entropy{i}': float(entropy[i]),
                              f'mode{i}': int(modes[i]), f'max_prob{i}': float(max_prob[i]),
                              f'saturated{i}': int(max_prob[i] >= .99), f'n{i}': int(n[i]),
                              f'target_q{i}': int(target[i]), f'selected_q{i}': int(replay['y'][i]),
                              f'live_q{i}': int(live_q[i]), f'anchor_current_q{i}': int(anchor_q[i])})
        quota_metrics.update({f'{name}{i}': float(value[i]) for name, value in expectations.items()})
    hashes = dict(site_sha256=applied_sha, live_site_sha256=live_sha, anchor_site_sha256=anchor_sha)
    return feature, quota_metrics, expectations, hashes


def one(job, science, device='cuda:0'):
    """Return flat feature and quota rows plus sampled counterfactual inputs.

    L2 parameter fields are relative to initialization unless marked absolute.
    Station suffixes are zero-based. Mode and saturation totals count stations.
    """
    s, r, method = job
    require(method in inputs.FACTOR, f'Phase 3C drift requires an M8–M15 job: {job}')
    doc, states = load_job(job, science, snapshots=True)
    rows, binding = doc['records'], doc['binding']
    device = torch.device(device)
    require(len(rows) == FRAMES and all(row['compute_device'] == str(device) for row in rows),
            f'Phase 3C drift horizon or device differs: {job}/{device}')
    case = inputs.case_for(s, r)
    initial = snapshot_at(states, rows, 0)
    anchored, sd = method in inputs.ANCHOR, method in inputs.SD
    actor_initial = _module(HierarchicalEquivariantActor, initial['actor'], device, True)
    head_initial = _module(quota_model.QuotaHead, initial['head'], device, sd)
    actor, head = deepcopy(actor_initial), deepcopy(head_initial) if sd else head_initial
    anchor_sha = quota_model.head_hash(Anchor(actor_initial)) if anchored else None
    actor_initial_sha = rows[0]['parameter_sha256_before']
    head_initial_sha = rows[0]['head_before']
    current_key, current_actor_sha, current_head_sha = 0, actor_initial_sha, head_initial_sha
    actor_metrics = dict(actor_l2=0., **_parameter_l2(initial['actor'], initial['actor'])[2])
    head_metrics = dict(head_l2=0., head_abs_l2=0.)
    sampled = {t for t in inputs.sample_frames(s, r) if 0 <= t < FRAMES} if method in CF_MOTHERS else set()
    feature_rows, quota_rows, extras = [], [], {}

    for t, (row, replay) in enumerate(zip(rows, iter_states(job, rows, case, binding['channel_seed']), strict=True)):
        where = (*job, t)
        require(row['frame'] == replay['frame'] == t and row['anchor_sha256'] == anchor_sha,
                f'Phase 3C replay frame or anchor version differs: {where}')
        key = boundary(t)
        if key != current_key:
            current = snapshot_at(states, rows, t)
            actor.load_state_dict(current['actor'], strict=True)
            _, actor_l2, module_l2 = _parameter_l2(initial['actor'], current['actor'])
            actor_metrics = dict(actor_l2=actor_l2, **module_l2)
            current_actor_sha = row['parameter_sha256_before']
            if row['head_before'] != current_head_sha:
                require(sd, f'frozen Phase 3C head changed: {where}')
                head.load_state_dict(current['head'], strict=True)
                head_abs_l2, head_l2, _ = _parameter_l2(initial['head'], current['head'])
                head_metrics = dict(head_l2=head_l2, head_abs_l2=head_abs_l2)
                current_head_sha = row['head_before']
            current_key = key
        require(current_actor_sha == row['parameter_sha256_before']
                and current_head_sha == row['head_before'] == row['quota']['head_sha256'],
                f'Phase 3C decision snapshot version differs: {where}')

        feature, quota_metrics, expectations, hashes = _measure(
            row, replay, actor_initial if key == 0 else actor, actor_initial,
            head_initial if current_head_sha == head_initial_sha else head, head_initial,
            anchored=anchored, device=device, where=where)
        labels = dict(scenario=s, method=method, replicate_id=binding['replicate_id'],
                      model_seed=binding['model_seed'], frame=t)
        feature_rows.append(dict(labels, **feature, **actor_metrics))
        quota_rows.append(dict(labels, **quota_metrics, **head_metrics))
        if t in sampled:
            extras[t] = dict(labels, **{name: value.tolist() for name, value in expectations.items()},
                             **hashes, parameter_sha256_before=current_actor_sha,
                             head_before=current_head_sha, anchor_sha256=anchor_sha,
                             initial_parameter_sha256=actor_initial_sha, initial_head_sha256=head_initial_sha)
    expected_samples = 64 if FRAMES == 512 and method in CF_MOTHERS else len(sampled)
    require(len(extras) == expected_samples, f'Phase 3C CF sample count differs: {job}')
    return feature_rows, quota_rows, extras
