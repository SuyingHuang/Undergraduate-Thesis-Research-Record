"""Run a read-only E2–E4 audit on small reachable states and export selected task histories."""

import argparse
import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from analysis.independent_tasks import TaskObserver
from analysis.run_search_ablation import (
    build_exogenous_tape,
    load_profile,
    make_env,
    replay_channel,
)
from analysis.search_ablation import enumerate_valid_actions, local_decisions
from analysis.task_audit import FrameState, inspect_frame
from config import SystemConfig
from core.agents.baselines import HeuristicAgent


def run(output, seed, frames):
    cfg = SystemConfig()
    cfg.I, cfg.J = 2, 3
    cfg._update_bandwidth_params()
    output.mkdir(parents=True, exist_ok=False)
    work = load_profile(cfg, frames, seed + 7777, "default")
    tape = build_exogenous_tape(cfg, frames, seed)
    rng = np.random.default_rng(seed + 17011)
    env = make_env(cfg, seed)
    agent = HeuristicAgent(cfg)
    observer = TaskObserver(str(seed))
    summary = {
        "seed": seed,
        "requested_frames": frames,
        "frames": 0,
        "candidates": 0,
        "workload_sha256": hashlib.sha256(work.tobytes()).hexdigest(),
        "channel_sha256": hashlib.sha256(
            b"".join(x[k].tobytes() for x in tape for k in ("R_bs", "R_sat", "T_prop"))
        ).hexdigest(),
        "max_raw_excess": None,
        "max_weighted_excess": None,
        "max_sat_energy_j": 0.0,
        "max_old_cohorts": 0,
        "old_policy": cfg.old_bs_policy,
        "solver": cfg.resource_solver,
        "shape": [cfg.I, cfg.J],
        "tau": cfg.tau,
        "status": "running",
    }
    root = Path(__file__).resolve().parents[1]
    sources = [
        "analysis/run_task_audit.py",
        "analysis/task_audit.py",
        "analysis/independent_tasks.py",
        "analysis/run_search_ablation.py",
        "analysis/search_ablation.py",
        "config.py",
        "core/env.py",
        "core/agents/lda_agent.py",
        "utils/old_bs.py",
        "core/optimizers/bs_optimizer.py",
        "core/optimizers/leo_optimizer.py",
        "core/optimizers/coupled.py",
        "utils/objective.py",
        "utils/lyapunov.py",
    ]
    summary["source_hashes"] = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in sources
    }
    t, order = 0, None
    start = time.perf_counter()
    try:
        with (output / "candidates.csv").open("x") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "frame",
                    "candidate",
                    "bs_bits_row_major",
                    "G1",
                    "old_cohorts",
                    "raw_excess",
                    "raw_tol",
                    "normalized_excess",
                    "normalized_tol",
                    "max_sat_J",
                    "uav_J",
                    "selected",
                ]
            )
            for t, L in enumerate(work):
                links = replay_channel(env, tape[t])
                env.prepare_frame()
                pre = FrameState.capture(env)
                local = local_decisions(cfg, L)
                actions = enumerate_valid_actions(local)
                cache = {}
                agent._evaluate_joint_candidates(
                    env, L, *links, local, actions, solution_cache=cache
                )
                if len(cache) != len(actions):
                    raise ValueError("incomplete enumeration")
                # Seeded exploratory actions vary reachable state; no future score informs this choice.
                selected = int(rng.integers(len(actions)))
                for order, b in enumerate(actions):
                    a = cache[b.astype(np.int8).tobytes()]
                    branch = copy.deepcopy(env)
                    branch.step(a, L)
                    audit = inspect_frame(pre, branch, L, links, a)
                    raw, weighted = (audit["drifts"][w] for w in ("raw", "weighted"))
                    max_sat = max([audit["sat_new_energy"]] + [s[2] for s in audit["old_sats"]])
                    writer.writerow(
                        [
                            t,
                            order,
                            "".join(str(i) for i in b.flat),
                            a["G1"],
                            len(pre.sats),
                            raw["excess"],
                            raw["tolerance"],
                            weighted["excess"],
                            weighted["tolerance"],
                            max_sat,
                            audit["uav_energy"],
                            order == selected,
                        ]
                    )
                    for key, value in [
                        ("max_raw_excess", raw["excess"]),
                        ("max_weighted_excess", weighted["excess"]),
                    ]:
                        prev = summary[key]
                        summary[key] = value if prev is None else max(prev, value)
                    summary["max_sat_energy_j"] = max(summary["max_sat_energy_j"], max_sat)
                    summary["candidates"] += 1
                chosen = cache[actions[selected].astype(np.int8).tobytes()]
                env.step(chosen, L)
                observer.observe(pre, env, L, links, chosen)
                summary["max_old_cohorts"] = max(summary["max_old_cohorts"], len(pre.sats))
                summary["frames"] += 1
        cutoff = frames * cfg.tau
        observer.write(output / "ledger", cutoff)
        states = {}
        for row in observer.rows(cutoff):
            name = row["delivery_state"]
            states[name] = states.get(name, 0) + 1
        summary.update(status="PASS", task_states=states)
    except Exception as exc:
        summary.update(status="FAIL", failed_frame=t, candidate=order, reason=repr(exc))
        if "pre" in locals():
            np.savez_compressed(
                output / "first-failure.npz",
                before_bs=pre.bs,
                debt=pre.debt,
                work=L,
                bs_rate=links[0],
                sat_rate=links[1],
                prop=links[2],
                **{f"sat_{i}": v for i, v in enumerate(pre.sats)},
            )
        raise
    finally:
        summary["seconds"] = time.perf_counter() - start
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new directory for this seed")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--frames", type=int, default=32)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    print(json.dumps(run(args.output, args.seed, args.frames), allow_nan=False))
