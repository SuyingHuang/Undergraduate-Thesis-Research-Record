"""Shadow task ledger for observations taken around the ordinary environment step."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.task_audit import inspect_frame, same


class TaskObserver:
    """Start at an empty frame zero. Task identities and epochs belong to this replay."""

    def __init__(self, run_id, *, feedback="zero_delay"):
        if feedback not in ("zero_delay", "observed"):
            raise ValueError("feedback must be zero_delay or observed")
        self.run_id, self.feedback = str(run_id), feedback
        self.tasks, self.service, self.nodes, self.decisions = {}, [], [], []
        self.pending = defaultdict(list)
        self.cohorts = []
        self.unattributed = {}
        self.cutoff = 0.0
        self.next_frame = 0
        self.valid = True

    def _new(self, frame, i, j, g, bits, node, receive):
        ident = f"{self.run_id}/{frame}/{i}/{j}"
        if ident in self.tasks:
            raise ValueError("duplicate task ID")
        task = {
            "task_id": ident,
            "run_id": self.run_id,
            "frame": frame,
            "bs": i,
            "user": j,
            "generation_time": g,
            "initial_bits": bits,
            "remaining_workload": bits,
            "execution_node": node,
            "transmission_start": None if node == "UE" else g,
            "transmission_end": receive,
            "computation_start": None,
            "computation_end": None,
            "cleared_by": None,
            "delivery_time": None,
            "delivery_basis": None,
            "issues": [],
        }
        self.tasks[ident] = task
        return task

    def _serve(self, key, ids, frame, amount, start, end, freq, old, *, resolved=True):
        if amount <= 0:
            return
        node, i, j = key
        if not ids:
            raise ValueError(f"unowned service at {key}")
        self.service.append(
            {
                "frame": frame,
                "node": node,
                "bs": i,
                "user": j,
                "task_id": ids[0] if resolved else None,
                "possible_ids": [] if resolved else list(ids),
                "bits": float(amount),
                "start": float(start),
                "end": float(end),
                "frequency": float(freq),
                "old": old,
            }
        )
        if not resolved:
            for ident in ids:
                row = self.tasks[ident]
                row["remaining_workload"] = None
                if "service_attribution_unknown" not in row["issues"]:
                    row["issues"].append("service_attribution_unknown")
            return
        task = self.tasks[ids[0]]
        if task["remaining_workload"] is None:
            raise ValueError("cannot assign unresolved balance")
        if task["computation_start"] is None:
            task["computation_start"] = float(start)
        rx = task["transmission_end"]
        if rx is not None and start + 1e-8 < rx and "service_before_input" not in task["issues"]:
            task["issues"].append("service_before_input")
        task["remaining_workload"] -= float(amount)

    def _finish(self, ids, end, frame_end):
        for ident in ids:
            row = self.tasks[ident]
            row["remaining_workload"] = 0.0
            row["cleared_by"] = frame_end
            if len(ids) == 1 and "service_attribution_unknown" not in row["issues"]:
                row["computation_end"] = float(end)
                if not row["issues"] and self.feedback == "zero_delay":
                    row["delivery_time"] = float(end)
                    row["delivery_basis"] = "inferred_zero_feedback"

    def accept_delivery(self, ident, at):
        row = self.tasks[ident]
        if (
            not self.valid
            or self.feedback != "observed"
            or row["delivery_time"] is not None
            or row["computation_end"] is None
            or row["issues"]
            or not np.isfinite(at)
            or at > self.cutoff
            or at < row["computation_end"]
        ):
            raise ValueError("invalid or duplicate explicit feedback")
        row.update(delivery_time=float(at), delivery_basis="observed_event")

    def _old(self, key, before_bits, served, remaining, start, duration, frame, tau, phi):
        ids = self.pending.get(key, [])
        for ident in ids:
            row = self.tasks[ident]
            n, i, j = key
            if (row["execution_node"], row["bs"], row["user"]) != (n, i, j) or row[
                "frame"
            ] >= frame:
                raise ValueError("old service identity does not match node, source or epoch")
        if before_bits > 0 and not ids:
            raise ValueError(f"old workload missing its identities at {key}")
        if ids:
            known = sum(self.tasks[k]["remaining_workload"] or 0.0 for k in ids)
            same("opening task ledger", known + self.unattributed.get(key, 0.0), before_bits)
        if served > 0:
            self._serve(
                key,
                ids,
                frame,
                served,
                start,
                start + duration,
                phi * served / duration,
                True,
                resolved=len(ids) == 1 and self.tasks[ids[0]]["remaining_workload"] is not None,
            )
            if any(self.tasks[k]["remaining_workload"] is None for k in ids):
                self.unattributed[key] = float(before_bits - served)
        if ids and remaining <= 0:
            self._finish(ids, start + duration, start + tau)
            self.pending.pop(key)
            self.unattributed.pop(key, None)

    def observe(self, before, env, work, links, action, *, decision_seconds=None):
        """Call after step with a pre-step FrameState. Does not mutate any simulator state."""
        if (
            not self.valid
            or before.frame != self.next_frame
            or env.frame_count != self.next_frame + 1
        ):
            raise ValueError("each committed frame must be observed exactly once, in order")
        if len(self.cohorts) != len(before.sats) or (not self.next_frame and np.any(before.bs)):
            raise ValueError("an initial backlog needs its original task history")
        physics = inspect_frame(before, env, work, links, action)
        self.valid = False  # A failed append cannot be mistaken for a committed observation.
        cfg, frame = env.cfg, before.frame
        g, boundary = float(frame * cfg.tau), float((frame + 1) * cfg.tau)
        cohorts = []
        for cohort, old, (served, remaining, energy) in zip(
            self.cohorts, before.sats, physics["old_sats"], strict=True
        ):
            keep = remaining.sum() > 1e-9
            for i, j in np.ndindex(work.shape):
                key = (cohort, i, j)
                self._old(
                    key,
                    old[i, j],
                    served[i, j],
                    remaining[i, j],
                    g,
                    cfg.tau,
                    frame,
                    cfg.tau,
                    cfg.phi,
                )
                if not keep and key in self.pending:
                    self._roundoff_clear(key, boundary)
            self.nodes.append(
                {
                    "frame": frame,
                    "node": cohort,
                    "opening": old.tolist(),
                    "arrival": 0,
                    "old_service": served.tolist(),
                    "new_service": 0,
                    "closing": remaining.tolist() if keep else np.zeros_like(old).tolist(),
                    "old_energy": energy,
                    "new_energy": 0.0,
                }
            )
            if keep:
                cohorts.append(cohort)

        new_star = f"LEO-{frame}"
        sat_remaining = physics["sat_in"] - physics["sat_new"]
        keep_star = sat_remaining.sum() > 1e-9
        if keep_star:
            cohorts.append(new_star)
        for i, j in np.ndindex(work.shape):
            f_old = physics["bs_old_freq"][i, j]
            old = physics["bs_old"][i, j]
            bs_node = f"BS-{i}"
            bs_key = (bs_node, i, j)
            self._old(
                bs_key,
                before.bs_ledger[i, j],
                old,
                action["details"]["l_left_old_bs"][i, j],
                g,
                cfg.phi * old / f_old if old else 0.0,
                frame,
                cfg.tau,
                cfg.phi,
            )
            local = action["l"][i, j] == 1
            bs = not local and action["b"][i, j] == 1
            node = "UE" if local else bs_node if bs else new_star
            bits = float(work[i, j])
            if local:
                served, delay, freq, rx = (
                    min(bits, cfg.f_max_UE * cfg.tau / cfg.phi),
                    0.0,
                    cfg.f_max_UE,
                    None,
                )
            elif bs:
                served, delay = physics["bs_new"][i, j], physics["bs_start"][i, j]
                freq, rx = action["f_bs"][i, j], g + physics["bs_rx"][i, j]
            else:
                served, delay = physics["sat_new"][i, j], physics["sat_rx"][i, j]
                freq, rx = action["f_sat"][i, j], g + delay
            task = self._new(frame, i, j, g, bits, node, rx)
            ident, key = task["task_id"], (node, i, j)
            if bits == 0:
                task["issues"].append("zero_work_slot_unspecified")
                continue
            end = g + delay + cfg.phi * served / freq if served else g
            self._serve(key, [ident], frame, served, g + delay, end, freq, False)
            if served >= bits:
                self._finish([ident], end, boundary)
            else:
                self.pending[key].append(ident)
                if node == new_star and not keep_star:
                    self._roundoff_clear(key, boundary)
                if local:
                    raise ValueError("local rule admitted work that cannot finish this frame")
        for i, j in np.ndindex(work.shape):
            key = (f"BS-{i}", i, j)
            if key in self.pending and env.L_BS_left_prev_vec[i, j] == 0:
                self._roundoff_clear(key, boundary, "numeric_bs_removal")
        for i in range(cfg.I):
            self.nodes.append(
                {
                    "frame": frame,
                    "node": f"BS-{i}",
                    "opening": before.bs[i].tolist(),
                    "arrival": physics["bs_in"][i].tolist(),
                    "old_service": physics["bs_old"][i].tolist(),
                    "new_service": physics["bs_new"][i].tolist(),
                    "closing": env.Q_bs[i].tolist(),
                    "closing_replica": env.L_BS_left_prev_vec[i].tolist(),
                    "unresolved_bits": [
                        self.unattributed.get((f"BS-{i}", i, j), 0.0) for j in range(cfg.J)
                    ],
                    "old_energy": physics["bs_old_energy"][i],
                    "new_energy": physics["bs_new_energy"][i],
                    "debt_before": before.debt[i],
                    "debt_after": env.E_BS[i],
                }
            )
        self.nodes.append(
            {
                "frame": frame,
                "node": new_star,
                "opening": 0,
                "arrival": physics["sat_in"].tolist(),
                "old_service": 0,
                "new_service": physics["sat_new"].tolist(),
                "closing": sat_remaining.tolist() if keep_star else np.zeros_like(work).tolist(),
                "old_energy": 0.0,
                "new_energy": physics["sat_new_energy"],
            }
        )
        self.nodes.append(
            {"frame": frame, "node": "UAV", "communication_energy": physics["uav_energy"]}
        )
        self.decisions.append(
            {
                "frame": frame,
                "local": action["l"].tolist(),
                "bs_route": action["b"].tolist(),
                "G1": float(action["G1"]),
                "terms": action["details"]["objective_terms"],
                "decision_seconds": decision_seconds,
                "drifts": physics["drifts"],
            }
        )
        self.cohorts = cohorts
        # Verify every identifiable cell against the physical balance just committed.
        for node, matrix in [(f"BS-{i}", env.Q_bs[i : i + 1]) for i in range(cfg.I)] + list(
            zip(cohorts, env.sat_ledger)
        ):
            for row, j in np.ndindex(matrix.shape):
                i = int(node[3:]) if node.startswith("BS-") else row
                ids = self.pending.get((node, i, j), [])
                values = [self.tasks[k]["remaining_workload"] for k in ids]
                balance = sum(v for v in values if v is not None) + self.unattributed.get(
                    (node, i, j), 0.0
                )
                same("closing task ledger", balance, matrix[row, j])
        self.cutoff = boundary
        self.next_frame += 1
        self.valid = True

    def _roundoff_clear(self, key, boundary, reason="numeric_cohort_removal"):
        self.unattributed.pop(key, None)
        for ident in self.pending.pop(key):
            self.tasks[ident]["issues"].append(reason)
            self.tasks[ident]["cleared_by"] = boundary

    def rows(self, cutoff):
        """Right censor only genuinely pending deliveries. Keep ambiguous/invalid records apart."""
        if not self.valid:
            raise ValueError("incomplete frame")
        if cutoff != self.cutoff:
            raise ValueError("export the ledger at its last committed frame boundary")
        for task in self.tasks.values():
            g, d = task["generation_time"], task["delivery_time"]
            if g > cutoff:
                continue
            delivered = d is not None and d <= cutoff
            state = (
                "delivered" if delivered else "unidentified" if task["issues"] else "right_censored"
            )
            tx = task["transmission_end"]
            transmission = "local" if tx is None else "arrived" if tx <= cutoff else "in_transit"
            if task["cleared_by"] is not None:
                computation = "ledger_cleared"
            elif task["issues"]:
                computation = "unidentified"
            else:
                computation = "waiting" if task["computation_start"] is None else "in_progress"
            yield dict(
                task,
                delivery_state=state,
                transmission_state=transmission,
                computation_state=computation,
                elapsed_since_generation=cutoff - g,
                age_at_cutoff=(d if delivered else cutoff) - g if state != "unidentified" else None,
            )

    def write(self, directory, cutoff):
        directory = Path(directory)
        if not self.valid or cutoff != self.cutoff:
            raise ValueError("cannot publish an incomplete or mismatched ledger")
        directory.mkdir(parents=True, exist_ok=False)
        counts = {}
        for name, rows in [
            ("tasks", self.rows(cutoff)),
            ("service", self.service),
            ("nodes", self.nodes),
            ("decisions", self.decisions),
        ]:
            with (directory / (name + ".jsonl")).open("x") as stream:
                counts[name] = 0
                for row in rows:
                    counts[name] += 1
                    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
        # Publish the completion marker only after every stream closed successfully.
        manifest = {
            "run_id": self.run_id,
            "cutoff_seconds": cutoff,
            "frames": self.next_frame,
            "feedback": self.feedback,
            "zero_work_slots": "unspecified",
            "cohort_identity": "logical_generation",
            "rows": counts,
        }
        (directory / "complete.json").write_text(json.dumps(manifest, indent=2) + "\n")
