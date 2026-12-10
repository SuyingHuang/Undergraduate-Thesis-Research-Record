"""Paired prototype timing using the accepted Path B isolation gates."""

import os
import resource
import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from analysis import run_v2_milestone2_upgrade as m2
from analysis import run_v2_physical_step2_benchmark as step2


_REQUEST_ENV = "LDA_CPP_PROFILE_REQUEST"


def profile_evidence(work, output=None, core=None):
    """Run an ordered mapping of named profile callables in a pinned child.

    Each callable returns its profile data. Its whole interval appears in
    the resource evidence, with GPU probes outside the caller's frame timers.
    """
    if output is None or core is None:
        request = step2.read_sealed(Path(os.environ[_REQUEST_ENV]))
        output = Path(request["response"])
        core = request["core"]
    output = Path(output).resolve()
    cpu = core["cpu"]
    pid = os.getpid()
    if (os.sched_getaffinity(0) != {cpu}
            or not os.sched_getaffinity(os.getppid()).isdisjoint(core["siblings"])
            or any(core[key] != value for key, value in step2.core_topology(cpu).items())):
        raise RuntimeError("profile child, orchestrator or physical CPU topology differs from request")

    initial = m2.gpu_occupants()
    if initial:
        step2.write_sealed(output.parent, output, {
            "contention": "pinned GPU occupied before profile child started",
            "gpu_initial": initial,
        })
        return None

    def cpu_ticks():
        ticks = step2.cpu_ticks()
        return {cpu: ticks[cpu] for cpu in core["online_siblings"]}

    gpu, probes, method_cpu, result = {}, {}, {}, {}
    ticks0, usage0 = cpu_ticks(), step2.cpu_usage(resource.RUSAGE_SELF)

    def observe_gpu(name, point):
        before = step2.cpu_usage(resource.RUSAGE_CHILDREN)
        seen = m2.gpu_occupants()
        seconds = step2.cpu_usage_seconds(before, step2.cpu_usage(resource.RUSAGE_CHILDREN))
        probes.setdefault(name, {})[point] = seconds
        gpu.setdefault(name, {})[point] = seen
        if m2.other_gpu_process(seen, pid):
            raise m2.ProfileContention(f"foreign compute PID on pinned GPU: {seen}")

    try:
        for name, run in work.items():
            ticks, usage = cpu_ticks(), step2.cpu_usage(resource.RUSAGE_SELF)
            observe_gpu(name, "before")
            result[name] = run()
            observe_gpu(name, "after")
            ticks_end, usage_end = cpu_ticks(), step2.cpu_usage(resource.RUSAGE_SELF)
            method_cpu[name] = {
                "occupancy": step2.occupancy(ticks, ticks_end, core["online_siblings"]),
                "ticks_before": {str(cpu): values for cpu, values in ticks.items()},
                "ticks_after": {str(cpu): values for cpu, values in ticks_end.items()},
                "self_before": usage,
                "self_after": usage_end,
            }
            if os.sched_getaffinity(0) != {cpu}:
                raise RuntimeError(f"profile child affinity changed during {name}")
    except m2.ProfileContention as exc:
        step2.write_sealed(output.parent, output, {
            "contention": str(exc), "gpu_initial": initial, "gpu_by_method": gpu,
        })
        return None

    ticks1, usage1 = cpu_ticks(), step2.cpu_usage(resource.RUSAGE_SELF)
    evidence = {
        "core": core, "pid": pid, "affinity": [cpu],
        "gpu_initial": initial, "gpu_by_method": gpu,
        "occupancy_during": step2.occupancy(ticks0, ticks1, core["online_siblings"]),
        "method_cpu": method_cpu,
        "accounting": {
            "clock_ticks_per_second": os.sysconf("SC_CLK_TCK"),
            "ticks_before": {str(cpu): values for cpu, values in ticks0.items()},
            "ticks_after": {str(cpu): values for cpu, values in ticks1.items()},
            "self_before": usage0,
            "self_after": usage1,
            "nvidia_smi_seconds": probes,
        },
        "result": result,
    }
    step2.write_sealed(output.parent, output, evidence)
    return result


def run_profile_child(command, output: Path, max_attempts=3):
    """Run the complete serial suite on one quiet physical core per trial."""
    if max_attempts < 1:
        raise ValueError("at least one profile attempt is required")
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    last_error = None

    def progress(phase, **evidence):
        print(f"{phase}: {evidence['reason']}", flush=True)

    for _ in range(max_attempts):
        trial = Path(tempfile.mkdtemp(prefix="cpu_trial_", dir=root))
        request, response = trial / "request.json", trial / "response.json"
        observations = []
        try:
            with step2.acquire_profile_core(root, trial, progress) as (core, before, receipt, rejected):
                request_ref = step2.write_sealed(root, request, {
                    "core": core, "response": str(response),
                })
                argv = ["taskset", "--cpu-list", str(core["cpu"]), *command]
                env = {**os.environ, _REQUEST_ENV: str(request)}
                with subprocess.Popen(argv, env=env) as child:
                    try:
                        while True:
                            try:
                                child.wait(timeout=1)
                                break
                            except subprocess.TimeoutExpired:
                                entries = m2.gpu_occupants()
                                observations.append({"monotonic_seconds": time.monotonic(),
                                                     "entries": entries})
                                if m2.other_gpu_process(entries, child.pid):
                                    raise m2.ProfileContention(f"foreign compute PID on pinned GPU: {entries}")
                        if child.returncode != 0:
                            raise subprocess.CalledProcessError(child.returncode, argv)
                    finally:
                        if child.poll() is None:
                            child.kill()
                            child.wait()
                after = step2.sample_core(core)
            data = step2.read_sealed(response)
            if data.get("contention"):
                raise m2.ProfileContention(data["contention"])
            if data.get("pid") != child.pid:
                raise RuntimeError("profile child PID mismatch")
            with patch.object(m2, "NEW_METHODS", tuple(data["result"])):
                estimates = m2.profile_acceptance(data, core, before, after, observations)
            if any(x["estimated_unattributed_busy_fraction"] >= core["quiet_threshold"]
                   for x in estimates.values()):
                raise m2.ProfileContention(f"strict 5% profile isolation threshold exceeded: {estimates}")
            record = {"core": core, "before": before, "after": after,
                      "parent_gpu": observations, "estimates": estimates,
                      "result": data["result"], "request": request_ref,
                      "response": step2.file_receipt(root, response),
                      "acquisition_before": receipt, "rejected_acquisition": rejected}
            step2.write_sealed(root, trial / "accepted.json", record)
            return record
        except (step2.CoreContention, m2.ProfileContention) as exc:
            last_error = exc
            step2.write_sealed(root, trial / "contention.json",
                               {"reason": str(exc), "parent_gpu": observations})
            print(f"profile trial rejected: {exc}", flush=True)
    raise RuntimeError(f"no isolated profile after {max_attempts} trials") from last_error
