"""Independent, read-only checks of a completed SAGIN frame (bits, J, seconds)."""

from dataclasses import dataclass

import numpy as np


def same(name, actual, expected, *, atol=1e-5, rtol=1e-9):
    a, b = np.asarray(actual), np.asarray(expected)
    if (
        a.shape != b.shape
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or not np.allclose(a, b, rtol=rtol, atol=atol)
    ):
        raise ValueError(f"{name}: observed {a}, expected {b}")


def check_sat_limit(energy, limit, rtol=1e-10):
    if not np.isfinite(energy) or energy < 0 or energy > limit * (1 + rtol):
        raise ValueError(f"per-satellite energy {energy} exceeds physical limits [0,{limit}]")


@dataclass
class FrameState:
    frame: int
    bs: np.ndarray
    bs_ledger: np.ndarray
    sats: list
    debt: np.ndarray

    @classmethod
    def capture(cls, env):
        return cls(
            env.frame_count,
            env.Q_bs.copy(),
            env.L_BS_left_prev_vec.copy(),
            [m.copy() for m in env.sat_ledger],
            env.E_BS.copy(),
        )

    @property
    def sat(self):
        return sum(self.sats, np.zeros_like(self.bs))


def drift(pre, post, increments, weights):
    """Evaluate the two sides independently. Extended precision limits cancellation."""
    actual = upper = scale = np.longdouble(0)
    for before, after, dx, w in zip(pre, post, increments, weights, strict=True):
        a, b, dx = (np.asarray(x, dtype=np.longdouble) for x in (before, after, dx))
        actual += w * np.sum((b - a) * (b + a)) / 2
        upper += w * np.sum(a * dx + dx**2 / 2)
        scale += w * np.sum(a**2 + b**2) / 2
    tolerance = max(1e-9 * max(1, abs(actual), abs(upper)), 16 * np.finfo(float).eps * scale)
    if not np.isfinite([actual, upper, tolerance]).all() or actual > upper + tolerance:
        raise ValueError(f"drift {actual} > independent bound {upper}, tolerance {tolerance}")
    return {
        "actual": float(actual),
        "upper": float(upper),
        "excess": float(actual - upper),
        "tolerance": float(tolerance),
    }


def inspect_frame(before, env, work, links, action):
    """Read selected frequencies, independently reconstruct service, compare committed state."""
    cfg = env.cfg
    if env.frame_count != before.frame + 1:
        raise ValueError("expected exactly one committed frame")
    d = action["details"]
    bs_mask = (action["l"] == 0) & (action["b"] == 1)
    sat_mask = (action["l"] == 0) & (action["b"] == 0)
    r_bs, r_sat, prop = links
    if np.any(~np.isfinite(work)) or np.any(work < 0):
        raise ValueError("invalid input workload")
    b_in, s_in = np.where(bs_mask, work, 0), np.where(sat_mask, work, 0)

    def transfer(bits, rate):
        if np.any((bits > 0) & (~np.isfinite(rate) | (rate <= 0))):
            raise ValueError("selected input link has no identifiable finite transmission time")
        return np.divide(bits, rate, out=np.zeros_like(work, dtype=float), where=bits > 0)

    b_rx = transfer(b_in, r_bs)
    s_tx = transfer(s_in, r_sat)
    s_rx = np.where(sat_mask, s_tx + prop, 0)
    old_f = d.get("old_bs_aggregate_frequency")
    if old_f is None:
        if cfg.old_bs_policy == "legacy":
            old_f = np.full(cfg.I, cfg.f_max_BS)
        else:
            # For proportional old service all occupied cells share the same span.
            served = np.asarray(d["l_proc_old_bs"]).sum(axis=1)
            duration = np.asarray(d["old_bs_occupied"])
            old_f = np.divide(
                cfg.phi * served, duration, out=np.zeros_like(duration), where=duration > 0
            )
    shares = d.get("old_bs_frequency_shares")
    if shares is None:
        total = before.bs_ledger.sum(axis=1, keepdims=True)
        shares = np.divide(before.bs_ledger, total, out=np.zeros_like(before.bs), where=total > 0)
    old_f = np.asarray(old_f)[:, None] * shares
    bo = np.minimum(before.bs_ledger, old_f * cfg.tau / cfg.phi)
    occupied = np.max(
        np.divide(cfg.phi * bo, old_f, out=np.zeros_like(bo), where=old_f > 0), axis=1
    )
    # A stalled proportional-service BS can reserve the whole frame, even with f=0.
    occupied = np.where(
        (before.bs_ledger.sum(1) > 0) & (old_f.sum(1) == 0),
        np.asarray(d["old_bs_occupied"]),
        occupied,
    )
    same("old BS service", d["l_proc_old_bs"], bo)
    same("old BS occupied", d["old_bs_occupied"], occupied, atol=1e-8)
    b_start = np.maximum(b_rx, occupied[:, None])
    bn = np.minimum(b_in, action["f_bs"] * np.maximum(0, cfg.tau - b_start) / cfg.phi)
    sn = np.minimum(s_in, action["f_sat"] * np.maximum(0, cfg.tau - s_rx) / cfg.phi)
    for name, freq, cap in [
        ("BS", action["f_bs"], cfg.f_max_BS),
        ("sat", action["f_sat"], cfg.f_max_Sat),
    ]:
        used = freq.sum(axis=1) if name == "BS" else freq.sum()
        if not np.isfinite(freq).all() or np.any(freq < 0) or np.any(used > cap * (1 + 1e-10)):
            raise ValueError(f"{name} CPU frequency outside capacity")
    same("new BS service", d["l_proc_bs"], bn)
    same("new satellite service", d["l_proc_sat"], sn)
    ebo = cfg.kappa1 * cfg.phi * (old_f**2 * bo).sum(1)
    ebn = cfg.kappa1 * cfg.phi * (action["f_bs"] ** 2 * bn).sum(1)
    esn = float(cfg.kappa2 * cfg.phi * (action["f_sat"] ** 2 * sn).sum())
    same("old BS energy", d["e_bs_old"], ebo, atol=1e-8)
    same("new BS energy", d["e_bs_new"], ebn, atol=1e-8)
    same("combined BS energy", d["e_bs_total"], ebo + ebn, atol=1e-8)
    same("new satellite energy", d["e_sat_new"], esn, atol=1e-8)
    check_sat_limit(esn, cfg.E_max_Sat)
    cap = (
        cfg.tau * min(cfg.f_max_Sat, (cfg.E_max_Sat / (cfg.kappa2 * cfg.tau)) ** (1 / 3)) / cfg.phi
    )
    old_sats, surviving = [], []
    for old in before.sats:
        bits = float(old.sum())
        if bits <= 1e-9:
            so = np.zeros_like(old)
        else:
            so = old * (min(cap, bits) / bits)
        remain = old - so
        freq = cfg.phi * float(so.sum()) / cfg.tau
        energy = cfg.kappa2 * freq**2 * cfg.phi * float(so.sum())
        check_sat_limit(energy, cfg.E_max_Sat)
        old_sats.append((so, remain, energy))
        if remain.sum() > 1e-9:
            surviving.append(remain)
    if (s_in - sn).sum() > 1e-9:
        surviving.append(s_in - sn)
    if len(surviving) != len(env.sat_ledger):
        raise ValueError("number of committed satellite cohorts differs")
    for got, want in zip(env.sat_ledger, surviving, strict=True):
        same("individual satellite balance", got, want)
    so = sum((row[0] for row in old_sats), np.zeros_like(work))
    eso = sum(row[2] for row in old_sats)
    same("aggregate satellite service", env.current_q_sat_reduction_mat, so)
    same("total satellite energy", d["e_sat"], eso + esn, atol=1e-8)
    same(
        "satellite max energy",
        env.history["E_sat_node_max"][-1],
        max([esn] + [row[2] for row in old_sats]),
        atol=1e-8,
    )
    same("BS replicas before", before.bs, before.bs_ledger)
    same("BS replicas after", env.Q_bs, env.L_BS_left_prev_vec)
    dx_b, dx_s, dy = b_in - bo - bn, s_in - so - sn, ebn + ebo - cfg.E_max_BS
    same("BS balance", env.Q_bs, before.bs + dx_b)
    same("satellite balance", env.Q_sat, before.sat + dx_s)
    same("BS virtual queue", env.E_BS, np.maximum(0, before.debt + dy), atol=1e-8)
    uav = float(env.current_uavr_power * s_tx.sum()) if cfg.use_uav_relay else 0.0
    same("UAV communication energy", env.current_uavr_energy, uav, atol=1e-8)
    same("UAV energy history", env.history["uavr_energy"][-1], uav, atol=1e-8)
    drifts = {}
    for label, q, z, field in [
        ("raw", 1, 1, "lyapunov_drift_upper_bound"),
        ("weighted", 1 / (1e9 * cfg.Q_ref), 1 / cfg.E_ref, "normalized_lyapunov_drift_upper_bound"),
    ]:
        check = drift(
            (before.bs, before.sat, before.debt),
            (env.Q_bs, env.Q_sat, env.E_BS),
            (dx_b, dx_s, dy),
            (q, q, z),
        )
        same(label + " bound reported", d[field], check["upper"], atol=check["tolerance"])
        drifts[label] = check
    # Keep the actual posted service for identity tracking, after the independent
    # comparisons above. Algebraically equal reassociations can differ by nanobits.
    return {
        "bs_in": b_in,
        "sat_in": s_in,
        "bs_old": d["l_proc_old_bs"],
        "bs_new": d["l_proc_bs"],
        "sat_new": d["l_proc_sat"],
        "old_sats": old_sats,
        "bs_old_freq": old_f,
        "bs_start": b_start,
        "bs_rx": b_rx,
        "sat_rx": s_rx,
        "bs_old_energy": ebo,
        "bs_new_energy": ebn,
        "sat_new_energy": esn,
        "uav_energy": uav,
        "drifts": drifts,
    }
