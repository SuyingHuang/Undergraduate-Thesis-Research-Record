# Optional Path B native backend

Build from the repository root with the experiment interpreter and GCC:

```bash
/home/hp/miniconda3/envs/sagin/bin/python3.11 -B cpp_ext/build_ext.py
```

The builder uses installed pybind11 headers or the copy bundled with PyTorch. The
shared library is written to the ignored `results/cpp_accel_prototype/build/`
directory. It is loaded only by `cpp_ext.backend.native_module()`. Existing
entry points continue to create Python agents. To opt in, pass
`cpp_ext.backend.CppHybridAgent` as the hybrid player's policy factory, or
construct it directly with the same PyTorch actor, output callback, and device.
The adapter validates the coupled solver, physical scaling, true DPP and
legacy old-task policy settings.

Float64, C-contiguous NumPy arrays pass their existing buffers into pybind11.
Other dtypes or layouts are converted once at the frame boundary. The native
frame keeps candidate planning, cache accounting, BS and satellite solves, and
true-DPP scoring inside that call. The Python adapter independently audits the
winning score, prepares the environment's commit payload and retains PyTorch
training. A reported nonlinear satellite branch may call the original Python
recovery routine. The ledger counts these calls separately from candidate
fallbacks.

Builds disable floating-point contraction and fast math. On the reference
Linux host the module uses the NumPy build's available SVML and BLAS kernels
for operations whose last bits depend on that implementation. Other NumPy
builds may differ in their last bits. Qualify them with the parity test before use.

```bash
python -B -m pytest -q tests/test_cpp_accel_parity.py
python -B -m cpp_ext.benchmark --phase parity
```

The closed-loop and serial profiling phases must run on the host with the
`sagin` interpreter and the physical GPU selected by `systemd/formal-gpu.env`.
Run the phases in serial to keep the profile's GPU occupancy gate meaningful.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m cpp_ext.benchmark --phase closed
python -B -m cpp_ext.benchmark --phase profile
python -B -m cpp_ext.benchmark --phase report
```

The profile acquires a single logical CPU on a quiet physical core, checks its
SMT sibling, and rejects trials with competing compute. All experiment reports,
raw data and gate receipts go into `results/cpp_accel_prototype/`.
