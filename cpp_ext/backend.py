"""Explicit adapter for the optional Path B C++17 backend."""
from functools import lru_cache, partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sysconfig
from time import perf_counter

import numpy as np

from analysis import v2_hybrid_search as hybrid
from analysis.scale_3x10_equivariant_trajectory import projected_base_diagnostics
from analysis.scale_3x10_pretrained_trajectory import dnn_base_diagnostics
from analysis.search_ablation import local_decisions
from utils.objective import objective_coefficients
from utils.old_bs import old_bs_service


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/cpp_accel_prototype'
MOVES = ('prefix', 'flip', 'swap')


@lru_cache(maxsize=1)
def native_module():
    library = OUT / 'build' / ('_lda_fast_cpp' + sysconfig.get_config_var('EXT_SUFFIX'))
    if not library.is_file():
        raise ImportError(f'{library} is missing. Run cpp_ext/build_ext.py to enable the backend.')
    spec = spec_from_file_location('_lda_fast_cpp', library)
    native = module_from_spec(spec)
    spec.loader.exec_module(native)
    return native


def engine_for(cfg):
    fields = ('I', 'J', 'tau', 'phi', 'w', 'f_max_UE', 'E_max_BS', 'E_max_Sat',
              'f_max_BS', 'f_max_Sat', 'Q_ref_phys', 'kappa1', 'kappa2',
              'newton_iter', 'completion_enum_limit', 'completion_neighbor_budget')
    values = {name: getattr(cfg, name) for name in fields}
    values.update({key + '_weight': val for key, val in objective_coefficients(cfg).items()})
    power_capacity = (cfg.E_max_Sat / (cfg.kappa2 * cfg.tau)) ** (1 / 3)
    values['sat_future_frequency'] = min(cfg.f_max_Sat, power_capacity)
    return native_module().Engine(values)


def nonlinear_recovery(cfg, bs, load, queue, available, seed, energy_weight, old_left):
    """Run the accepted recovery on a reported nonlinear binding branch only."""
    from core.optimizers.coupled import recover_primal

    weights = objective_coefficients(cfg)
    future = min(cfg.f_max_Sat, (cfg.E_max_Sat / (cfg.kappa2 * cfg.tau)) ** (1 / 3))
    options = {'capacity': cfg.f_max_BS, 'kappa': cfg.kappa1} if bs else {
        'capacity': cfg.f_max_Sat, 'kappa': cfg.kappa2, 'energy_limit': cfg.E_max_Sat,
        'future_frequency': future}
    return recover_primal(load, queue, available, seed, cfg, **options,
                          queue_weight=weights['queue'], paoi_weight=weights['paoi'],
                          energy_weight=energy_weight, old_left=old_left)


def old_service(env):
    cfg = env.cfg
    plan = env.current_old_bs_plan
    if plan is not None:
        processed, energy, occupied = (np.asarray(plan[name], dtype=np.float64)
                                       for name in ('processed', 'energy', 'occupied'))
        solver_left = (env.L_BS_left_prev_vec - processed).sum(axis=1)
    else:
        processed, energy, _ = old_bs_service(cfg, env.L_BS_left_prev_vec, env.E_BS)
        occupied = env.T_BS_left_prev
        # Python BS_Optimizer deliberately computes its residual from Q_bs
        # using two separate reductions, even though scoring consumes a row
        # from the old-task ledger. Preserve both quantities.
        solver_processed, _, _ = old_bs_service(cfg, env.Q_bs, env.E_BS)
        solver_left = env.Q_bs.sum(axis=1) - solver_processed.sum(axis=1)
    return (occupied, processed, np.maximum(0., env.L_BS_left_prev_vec - processed),
            energy, np.maximum(0., solver_left))


def select_frame(engine, env, workload, rates, logits, forecast, local, commitments, frame,
                 *, cache_enabled=True, trace_allocations=False, bs_ok=None, sat_ok=None,
                 allow_nonlinear=True):
    """One Python→C++ call for every normal frame."""
    env.prepare_frame()
    bs_rate, sat_rate, prop = rates
    occupied, processed, old_residual, old_energy, lower_left = old_service(env)
    native = native_module()
    ans = native.select_action_hybrid_cpp(
        engine, frame, forecast, hybrid.BUDGET, workload, logits, env.Q_bs, env.Q_sat,
        env.E_BS, env.platform_bs_transmission_time(workload, bs_rate), sat_rate, prop,
        occupied, processed, old_residual, old_energy, env.current_q_sat_reduction_mat,
        lower_left, commitments, local, bs_ok, sat_ok, cache_enabled, trace_allocations,
        partial(nonlinear_recovery, env.cfg) if allow_nonlinear else None)
    if ans['status']:
        raise RuntimeError(f'native frame failed with status {ans["status"]} at frame {frame}')
    return ans


def expand_trace(result, shape, *, audited_score=None):
    """Translate the native trace into the accepted benchmark's ledger schema."""
    scores = result['scores'].tolist()
    current = result['winner']
    if audited_score is not None:
        scores[current] = audited_score
    masks = result['masks'].reshape((-1, *shape)).tolist()
    path = []
    for i, (move, parent, incumbent, optional_k, accepted) in enumerate(result['trace'].tolist()):
        entry = {'move': MOVES[move], 'b': masks[i], 'optional_k': optional_k,
                 'active_score': scores[i], 'parent_b': None if parent < 0 else masks[parent],
                 'parent_active_score': None if parent < 0 else scores[parent],
                 'accepted_move': bool(accepted)}
        if incumbent >= 0:
            entry.update(incumbent_b=masks[incumbent], incumbent_active_score=scores[incumbent])
        path.append(entry)
    return path


class CppHybridAgent(hybrid.Milestone2Agent):
    """Opt-in class used with the existing PyTorch actors and trajectory player."""

    def __init__(self, cfg, method, model, outputs, device, *, profile, cache_enabled):
        if (cfg.resource_solver, cfg.objective_scaling_mode, cfg.upper_objective_mode,
                cfg.old_bs_policy) != ('coupled', 'physical', 'true_dpp', 'legacy'):
            raise ValueError('the prototype requires physical true_dpp with the legacy old-task plan')
        if method in hybrid.TOPK_METHODS:
            raise ValueError('the optional backend runs the hybrid search only')
        super().__init__(cfg, method, model, outputs, device, profile=profile, cache_enabled=cache_enabled)
        self.engine = engine_for(cfg)
        self.native_samples = []

    def select_action(self, env, workload, R_bs, R_sat, T_prop, t=0):
        start = perf_counter()
        self.scored_candidates, self.scoring_seconds = 0, 0.
        self.limit_corrections = dict.fromkeys(hybrid.LIMIT_NAMES, 0)
        self.limit_excess = dict.fromkeys(hybrid.LIMIT_NAMES, 0.)
        env.prepare_frame()
        rates = R_bs, R_sat, T_prop
        local = local_decisions(self.cfg, workload)
        forced_routes = None
        bs_ok = sat_ok = None
        if self.cfg.channel_backend == 'spaceagent':
            rates = self._resolve_platform_rates(env, workload, *rates)
            bs_ok, sat_ok = env.platform_route_feasibility(workload, *rates)
            required = (local == 0) & (workload > 0)
            forced_routes = required & ~sat_ok, required & ~bs_ok

        after_state = perf_counter()
        _, probabilities = self._dnn_probabilities(env, workload, *rates)
        if self.forecast is None:
            # The LocalEquiv head supplies logits only. Reuse the definition
            # used by M3 for its expected feasible LEO cardinality.
            from analysis.v2_milestone3_policy import expected_leo_count

            decoder = hybrid.TopKDecoder(self.leo_logits, local, workload, bs_ok=bs_ok, sat_ok=sat_ok)
            self.forecast = expected_leo_count(self.leo_logits, decoder)
        after_network = perf_counter()
        result = select_frame(self.engine, env, workload, rates, self.leo_logits, self.forecast,
                              local, self.committed_leo_by_bs, t, cache_enabled=self.cache_enabled,
                              bs_ok=bs_ok, sat_ok=sat_ok)
        self.scoring_seconds = perf_counter() - after_network

        # The environment still consumes the unchanged Python details schema.
        # Audit only the chosen mask, independently of native candidate scoring.
        b, bs, sat = (result[key] for key in ('b', 'f_bs', 'f_sat'))
        mask_bs, mask_sat = (local == 0) & (b == 1), (local == 0) & (b == 0)
        transfer = env.platform_bs_transmission_time(np.where(mask_bs, workload, 0.), rates[0])
        sat_tx = np.divide(workload, rates[1], out=np.zeros_like(workload), where=mask_sat & (rates[1] > 0))
        sat_available = np.maximum(0., self.cfg.tau - sat_tx - rates[2])
        score, details = self.calculate_objective(
            env, workload, local, mask_bs, mask_sat, bs, sat, np.full_like(workload, self.cfg.f_max_UE),
            transfer, sat_available, old_bs_plan=env.current_old_bs_plan)
        if abs(score - result['score']) > 1e-11:
            raise RuntimeError(f'native winner scoring differs from Python at frame {t}')
        path = expand_trace(result, b.shape, audited_score=float(score))
        if score != min(row['active_score'] for row in path):
            raise RuntimeError(f'Python winner audit changed the native minimum at frame {t}')
        self.path = path
        used = self.scored_candidates = len(path)
        first, winner = result['first'], result['winner']
        accepted = sum(entry['accepted_move'] for entry in path)
        cache = {key: result['cache_' + key] for key in ('hits', 'misses', 'requested', 'coalesced')}
        cache['enabled'] = self.cache_enabled
        action = {'b': b, 'l': local, 'f_bs': bs, 'f_sat': sat, 'G1': score, 'details': details}
        audit = hybrid._disabled_fallback_audit(action)
        action['candidate_audit'] = audit
        batch_sizes = result['batches'].tolist()
        boundaries = np.cumsum(batch_sizes)
        parents = [path[int(offset)] for offset in boundaries[:-1]]
        mandatory = result['mandatory']
        counts = [entry['optional_k'] for entry in path]
        rank = result['rank'].tolist()
        success = result['solver_fallbacks']
        action['search_record'] = {
            'budget': hybrid.BUDGET, 'used': used, 'rounds': len(batch_sizes),
            'direct_used': 0, 'reserved_fallback': 0, 'fallback_used': 0, 'search_limit': hybrid.BUDGET,
            'search_used': used, 'climb_used': used - batch_sizes[0], 'cache_hits': 0,
            'duplicate_inputs': 0, 'truncated': 0,
            'stop_reason': 'budget_exhausted' if used == hybrid.BUDGET else 'neighbors_exhausted',
            'events': [{'phase': 'search', 'requested': n, 'new': n, 'cache_hits': 0,
                        'duplicate_inputs': 0, 'truncated': 0, 'scored': True, 'used_after': int(end),
                        'best_after': min(row['active_score'] for row in path[:int(end)]),
                        'seconds': elapsed / 1000}
                       for n, end, elapsed in zip(batch_sizes, boundaries, result['batch_ms'], strict=True)],
            'evaluated_batches': batch_sizes,
            'neighbor_batches': [{'proposal_origin_b': entry['parent_b'],
                                  'proposal_origin_active_score': entry['parent_active_score'],
                                  'candidate_count': n}
                                 for entry, n in zip(parents, batch_sizes[1:], strict=True)],
            'timing_seconds': {'state': after_state - start, 'network': after_network - after_state,
                               'scoring': self.scoring_seconds, 'total': perf_counter() - start},
            'candidate_cardinalities': [k + mandatory for k in counts],
            'candidate_optional_cardinalities': counts,
            'ranked_optional_flat_indices': rank, 'initial_G1': path[first]['active_score'],
            'selected_kind': 'strict_improvement' if accepted else 'scored_prefix',
            'forecast_total_leo': self.forecast, 'forecast_optional_k': result['forecast_optional_k'],
            'prefix_optional_cardinalities': result['prefixes'].tolist(),
            'station_order': result['station_order'].tolist(),
            'committed_leo_users_by_bs': self.committed_leo_by_bs.tolist(),
            'priority_add_by_bs': [group.tolist() for group in result['add_order']],
            'priority_drop_by_bs': [group.tolist() for group in result['drop_order']],
            'optional_leo_pressure': result['pressure'][rank].tolist(), 'successful_moves': accepted,
            'fallback': audit, 'candidate_path': path, 'bs_cache': cache,
        }
        eligible, forced = (result[name].astype(bool) for name in ('eligible', 'forced'))
        action['topk_diagnostics'] = {
            'ranking_source': type(self.actors).__name__,
            'selected_k': counts[winner] + mandatory, 'selected_optional_k': counts[winner],
            'first_batch_k': counts[first] + mandatory, 'first_batch_optional_k': counts[first],
            'eligible_sat_users': int(eligible.sum()), 'forced_sat_users_count': mandatory,
            'eligible_optional_users': result['available'],
            'forced_sat_mask': forced.tolist(), 'eligible_sat_mask': eligible.tolist(),
            **dnn_base_diagnostics(probabilities, b, local),
            **projected_base_diagnostics(probabilities, b, local, forced_routes),
        }
        self.native_samples.append({
            'frame': t, 'native_bs_ms': result['bs_ms'], 'native_leo_ms': result['leo_ms'],
            'native_search_ms': result['search_ms'], 'native_total_ms': result['total_ms'],
            'native_score_error': abs(float(score) - result['score']), 'solver_fallbacks': success,
        })
        return action
