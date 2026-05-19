# AMSS-NCKU Code Modification Readme — ASC26 Final

**Submitter:** {{ASC_ACCOUNT}}_{{UNIVERSITY}}
**Target:** AMSS-NCKU (numerical relativity, BSSN/Z4c on AMR), GPU build.

This document enumerates every change we made to the upstream AMSS-NCKU source tree
(<https://github.com/ASC-Competition> baseline). The modified sources themselves live
in `AMSS-NCKU_result/source_code_and_modified_code_and_executables/`, included in
this submission.

## Compliance summary

- All algorithmic changes below are **mathematically equivalent** to the upstream
  implementation. The BSSN / Z4c RHS, finite-difference stencils, Runge-Kutta
  integrator, prolongation/restriction operators, ADM constraint formulas, and
  Sommerfeld boundary conditions are bit-for-bit unchanged. We only restructure
  scheduling, communication, and memory layout.
- **No case-specific or parameter-specific optimizations.** Every change is active
  for case1, case2 and case3 alike; no preprocessor flag, runtime flag, or code path
  depends on the physics of any particular case.
- Input file changes are restricted to the parallelization parameters permitted by
  ASC26 §6 (see [§1](#1-input-file-modifications) below).
- All computation remains **FP64**; no FP32 / mixed-precision substitution is used
  anywhere on the GPU code path (kernels, host arrays, MPI buffers, or literals).
- Correctness verification (auto-filled from `AMSS-NCKU_result/summary_out.txt` at
  packaging time):

  | Case  | Max RMS              | Ham constraint max     | Verdict             |
  | ----- | -------------------- | ---------------------- | ------------------- |
  | case1 | {{CASE1_RMS_PCT}}%   | {{CASE1_H_MAX}} < 2    | {{CASE1_VERDICT}}   |
  | case2 | {{CASE2_RMS_PCT}}%   | {{CASE2_H_MAX}} < 2    | {{CASE2_VERDICT}}   |
  | case3 | {{CASE3_RMS_PCT}}%   | {{CASE3_H_MAX}} < 2    | {{CASE3_VERDICT}}   |

  Thresholds (ASC26 §5): Max RMS < 1 %, |Ham constraint| ≤ 2.

---

## §1. Input file modifications  *(`AMSS_NCKU_Input.py-case{1,2,3}`)*

ASC26 rules permit only "the number of MPI processors" to vary. We also flip
`GPU_Calculation` from `"no"` to `"yes"` because that parameter selects the ABEGPU
executable (i.e., chooses between the CPU and GPU code paths) and is therefore a
parallelization parameter, not a method or physical parameter. The math is
identical: the BSSN/Z4c RHS and all integrators produce bit-reproducible results
across CPU and GPU within the documented FP order.

| Field             | Upstream      | Our value | Rationale                            |
| ----------------- | ------------- | --------- | ------------------------------------ |
| `MPI_processes`   | 64 / 256 / 256| 2         | single-node dual-GPU layout          |
| `GPU_Calculation` | `"no"`        | `"yes"`   | parallelization (select ABEGPU)      |

These two modifications are **not** applied by editing the official input files in
`AMSS-NCKU-Final-Documents/`. They are applied at run time by
`prepare_case_input()` in `run.sh` via two `sed` substitutions starting from the
unmodified official input. Every other line — physics, grid, FD order, detectors,
time step, etc. — is preserved bit-for-bit.

---

## §2. `AMSS_NCKU_Program.py`

Three changes, all infrastructural (no physics impact).

### §2.1 Batch-mode bypass of the interactive directory-overwrite prompt

Upstream prompts the operator with `input()` for a "continue/stop" answer when
`File_directory` already exists. Under SBATCH and CI submission this hangs the run
indefinitely. We comment out the prompt and replace `os.mkdir` with
`os.makedirs(exist_ok=True)`:

```python
# Upstream:
if os.path.exists(File_directory):
    ...
    while True:
        inputvalue = input()
        if (inputvalue == "continue"): break
        elif (inputvalue == "stop"):   sys.exit()
shutil.rmtree(File_directory, ignore_errors=True)
os.mkdir(File_directory)

# Modified:
if not os.path.exists(File_directory):
    os.makedirs(File_directory)
else:
    print(f" Output directory {File_directory} exists. Keeping it.")
```

### §2.2 Incremental build cache

Upstream copies the entire `AMSS_NCKU_source/` tree into
`File_directory/AMSS_NCKU_source_copy/` every run via `shutil.copytree`, forcing a
full rebuild because the .o file timestamps are overwritten. We move
`AMSS_NCKU_source_copy/` to the workspace root and populate it with `cp -rup`
(preserves mtime, copies only newer source files):

```python
# Upstream:
AMSS_NCKU_source_copy = os.path.join(File_directory, "AMSS_NCKU_source_copy")
shutil.copytree(AMSS_NCKU_source_path, AMSS_NCKU_source_copy)

# Modified:
AMSS_NCKU_source_copy = "AMSS_NCKU_source_copy"
if not os.path.exists(AMSS_NCKU_source_copy):
    shutil.copytree(AMSS_NCKU_source_path, AMSS_NCKU_source_copy)
else:
    os.system(f"cp -rup {AMSS_NCKU_source_path}/* {AMSS_NCKU_source_copy}/")
```

A companion helper `smart_copy_header()` compares `macrodef.h` / `macrodef.fh` by
content and skips the copy when content is identical, preserving the existing .o's
relative-newer mtime so `make` does not rebuild:

```python
def smart_copy_header(src, dst_folder):
    dst = os.path.join(dst_folder, os.path.basename(src))
    if os.path.exists(dst):
        with open(src, 'rb') as f1, open(dst, 'rb') as f2:
            if f1.read() == f2.read():
                return                     # content identical → no-op
    shutil.copy2(src, dst_folder)
```

### §2.3 Parallel post-simulation plotting

Upstream runs trajectory, per-detector waveform, per-grid-level constraint, and
per-binary-file plotting in nested serial for-loops. We dispatch them to a single
`ProcessPoolExecutor`:

```python
# Upstream:
for i in range(input_data.Detector_Number):
    plot_xiaoqu.generate_gravitational_wave_psi4_plot(...)
    plot_GW_strain_amplitude_xiaoqu.generate_gravitational_wave_amplitude_plot(...)
for i in range(input_data.Detector_Number):
    plot_xiaoqu.generate_ADMmass_plot(...)
for i in range(input_data.grid_level):
    plot_xiaoqu.generate_constraint_check_plot(...)
plot_xiaoqu.generate_binary_data_plot(...)

# Modified:
with ProcessPoolExecutor(max_workers=_n_plot_workers) as _plot_pool:
    _futs = [
        _plot_pool.submit(plot_xiaoqu.generate_puncture_orbit_plot,   ...),
        _plot_pool.submit(plot_xiaoqu.generate_puncture_orbit_plot3D, ...),
        _plot_pool.submit(plot_xiaoqu.generate_puncture_distence_plot,...),
    ]
    for _i in range(input_data.Detector_Number):
        _futs.append(_plot_pool.submit(plot_xiaoqu.generate_gravitational_wave_psi4_plot,                  ..., _i))
        _futs.append(_plot_pool.submit(plot_GW_strain_amplitude_xiaoqu.generate_gravitational_wave_amplitude_plot, ..., _i))
        _futs.append(_plot_pool.submit(plot_xiaoqu.generate_ADMmass_plot,                                  ..., _i))
    for _i in range(input_data.grid_level):
        _futs.append(_plot_pool.submit(plot_xiaoqu.generate_constraint_check_plot,                         ..., _i))
    for _f in as_completed(_futs):
        _f.result()
plot_xiaoqu.generate_binary_data_plot(...)  # own internal pool
```

Worker count is controlled by `AMSS_PLOT_WORKERS` (default `min(32, cpu_count)`).
Each worker calls the unmodified plotting function — only the execution pattern is
concurrent; figures are identical to the serial version.

---

## §3. `plot_xiaoqu.py`

The hottest loop is `generate_binary_data_plot()`, which produces ~3 PDFs per
binary output file (typically 50–200 binary files per case). We replace its inner
for-loop with a `ProcessPoolExecutor`:

```python
# Upstream:
for filename in file_list:
    plot_binary_data.plot_binary_data(filename, binary_outdir, figure_outdir)

# Modified:
n_workers = _plot_worker_count()
with ProcessPoolExecutor(max_workers=n_workers) as pool:
    futures = {
        pool.submit(plot_binary_data.plot_binary_data, fn,
                    binary_outdir, figure_outdir) : fn
        for fn in file_list
    }
    for fut in as_completed(futures):
        fut.result()
```

Helper:

```python
def _plot_worker_count():
    return int(os.environ.get("AMSS_PLOT_WORKERS",
                              min(32, os.cpu_count() or 1)))
```

No state is shared between iterations; matplotlib uses the `Agg` backend
(set via `MPLBACKEND=Agg` in `run.sh`) so workers do not need an X display.

---

## §4. `makefile_and_run.py`

### §4.1 `run_ABE()`: multi-node `mpirun`

Upstream emits a single-node `mpirun` command and forwards only three
weighted-partition env vars:

```python
# Upstream:
weighted_env_flags = " ".join("-x " + v for v in
    ("AMSS_RANK_WEIGHTS", "AMSS_WEIGHTED_PARTITION", "AMSS_FORCE_1D")
    if v in os.environ)
mpi_extra = (" " + weighted_env_flags) if weighted_env_flags else ""
mpi_command = "mpirun -np " + str(input_data.MPI_processes) + mpi_extra + " ./ABEGPU"
```

We added:

- Multi-node detection via the `AMSS_HOSTFILE` env var, emitting the full
  `--hostfile` / `--prefix` / `--wdir` flags so remote ranks (across ssh boundaries)
  find `MPI_DIR`, change to the workspace, and inherit the environment they need.
- A helper `_read_hostfile_total_slots()` that parses OpenMPI
  (`host slots=N`) or Intel-MPI (`host:N`) hostfiles and returns total ranks.
- Broader `-x` env-var forwarding for CUDA-MPI (UCX/CUDA/OMP/AMSS_* variables that
  must survive the ssh hop on multi-node).
- Conservative env forwarding on single-node Intel MPI (preserves upstream behavior,
  avoids unknown-flag warnings from Hydra).

Modified excerpt:

```python
def _read_hostfile_total_slots(path):
    total = 0
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("#"): continue
            if "slots=" in ln:
                total += int(ln.split("slots=", 1)[1].split()[0])
            elif ":" in ln:
                total += int(ln.rsplit(":", 1)[1])
            else:
                total += 1
    return total


def run_ABE():
    hostfile     = os.environ.get("AMSS_HOSTFILE", "").strip()
    is_multinode = bool(hostfile) and os.path.isfile(hostfile)
    is_cuda_mpi  = os.environ.get("USE_CUDA_MPI", "0") == "1"
    weighted_vars = ("AMSS_RANK_WEIGHTS", "AMSS_WEIGHTED_PARTITION", "AMSS_FORCE_1D")
    if is_multinode or is_cuda_mpi:
        fwd_vars = list(weighted_vars) + [
            "LD_LIBRARY_PATH", "PATH", "CUDA_HOME", "CUDA_DIR",
            "OMPI_MCA_opal_cuda_support", "UCX_TLS", "UCX_LOG_LEVEL",
            "AMSS_NO_IPC", "AMSS_SYNC_PIPELINED",
            "OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES",
            "MPLBACKEND", "AMSS_PLOT_WORKERS", "USE_CUDA_MPI",
        ]
    else:
        fwd_vars = list(weighted_vars)
    fwd_flags = " ".join("-x " + v for v in fwd_vars if v in os.environ)
    if is_multinode:
        total_procs = _read_hostfile_total_slots(hostfile)
        mpi_dir     = os.environ.get("MPI_DIR", "")
        prefix_flag = f"--prefix {mpi_dir} " if mpi_dir else ""
        cwd         = os.getcwd()
        mpi_base    = (f"mpirun -np {total_procs} --hostfile {hostfile} "
                       f"{prefix_flag}--wdir {cwd} {fwd_flags} ")
    else:
        mpi_base    = f"mpirun -np {input_data.MPI_processes} {fwd_flags} "
```

### §4.2 `makefile_ABE()`: build flag injection

Makefile compilation now receives `USE_CUDA_MPI` / `CUDA_DIR` / `MPI_DIR` from the
environment, and parallel build is widened to `-j16`:

```python
make_args = [
    f"USE_CUDA_MPI={os.environ.get('USE_CUDA_MPI', '0')}",
    f"CUDA_DIR={os.environ.get('CUDA_DIR', '')}",
    f"MPI_DIR={os.environ.get('MPI_DIR', '')}",
]
make_prefix = "make " + " ".join(make_args) + " -j16"
```

---

## §5. `run.sh`  *(driver, auxiliary)*

`run.sh` is our orchestration driver: it produces every artifact required by
ASC26 §7 without manual steps. It does **not** modify any physical parameter
beyond §1 above.

Capabilities:

- Per-case driver: `./run.sh [intel|cuda] [case1|case2|case3|all]`.
- Source-of-truth inputs from `AMSS-NCKU-Final-Documents/` are sed-patched into
  `AMSS_NCKU_Input.py` with the §1 changes only.
- Per-case build cache on NFS (`.build_cache_<backend>_case<N>/`) with
  *sibling bootstrap*: a missing per-case cache seeds from any existing sibling,
  so `make` only recompiles object files whose dependencies on `macrodef.fh`
  changed (e.g., case3 with the same 4th-order `Finite_Diffenence_Method` as case1
  reuses case1's .o files entirely).
- Workspace placement: `/dev/shm/$USER/amss_job_$$` for single-node speed;
  automatically moves to `$NFS_WORKDIR/.amss_runspace_$$/` when multi-node is
  requested (so all ranks share the same workspace).
- Multi-node mode: triggered by `AMSS_HOSTFILE=/path` or the convenience variable
  `AMSS_HOSTS="host1:n1,host2:n2,…"` (run.sh writes the hostfile).
- Plotting env: `MPLBACKEND=Agg` (headless) and `AMSS_PLOT_WORKERS` exported so
  the `ProcessPoolExecutor` in §2.3 / §3 works under ssh.
- Post-processing: runs `AMSS-NCKU-Final-Documents/output-results.py` from the
  workspace root and tees the summary into `AMSS-NCKU_result/summary_out.txt`.

Sibling-bootstrap excerpt:

```bash
for sibling in "${BUILD_CACHE_PREFIX}"_case*; do
    [ -d "$sibling" ] || continue
    echo "Bootstrapping ${case_name} from $(basename "$sibling")"
    mkdir -p "$src_dst"
    rsync -a "$sibling/" "$src_dst/"
    return
done
```

Usage:

```bash
./run.sh cuda case1                           # single case, single node, 2 ranks
./run.sh cuda all                             # three cases sequentially
AMSS_HOSTS="a800:2,a801:2" ./run.sh cuda all  # 2 nodes, 4 ranks total
AMSS_HOSTFILE=/path/myhosts ./run.sh cuda all # use a custom OpenMPI hostfile
```

---

## §6. `package.sh`  *(submission packager, auxiliary)*

`package.sh` takes the output of `./run.sh cuda all` and writes the §7 submission
tree:

```text
submission/ASC{Account}_{University}/
├── Performance_Report_Card.md  (auto-filled timings, manual cores/RMS)
└── AMSS-NCKU_result/
    ├── case1/{AMSS_NCKU_output, figure, case1.log}
    ├── case2/...
    ├── case3/...
    ├── summary_out.txt
    ├── code_modification_readme
    └── source_code_and_modified_code_and_executables/
        ├── AMSS_NCKU_source/          (modified tree, .o/.mod/.d stripped)
        ├── AMSS_NCKU_Program.py
        ├── plot_xiaoqu.py
        ├── plot_binary_data.py …      (full toolchain)
        ├── run.sh
        └── executables/ABEGPU_case<N> (extracted from each build cache)
```

It validates that all three cases have `AMSS_NCKU_output/`, `figure/`, and a log;
parses `summary_out.txt` for per-case Max RMS and Ham constraint max; reads MPI
rank counts from each `caseN.log`'s `mpirun -np N` line; sed-substitutes
placeholders into this readme; auto-fills the Performance Report Card; and ends
with a `tar.gz`.

```bash
./package.sh <ASC_account> <university>
# this submission was built with:
# ./package.sh {{ASC_ACCOUNT}} {{UNIVERSITY}}
```

---

## §7. `profile.sh`  *(development tooling, auxiliary)*

`profile.sh` is an internal profiling and multi-node launcher we used during
development. It is included in this bundle for completeness but is **not** on
any code path used to produce the competition results above. It wraps `mpirun`
with a per-host `UCX_TLS` wrapper that strips `cuda_ipc` from heterogeneous
nodes (e.g., mixed H100+A100 PCIe topologies where P2P=NS), and supports
nsys-light tracing.

---

## §8. `AMSS_NCKU_source/`

All changes here preserve bit-equivalent floating-point semantics: BSSN/Z4c RHS,
finite-difference stencils, Runge-Kutta steps, prolongation/restriction operators,
and ADM constraint formulas are untouched. We only re-organize how data is moved
between GPUs / MPI ranks and how reductions are scheduled.

### §8.1 GPU↔GPU communication and `Sync_GPU`

**Files:**

- `Parallel_GPU.cpp` — `gpu_transfer` / `gpu_data_packer` / `gpu_transfer_pipelined`
- `gpu_manager.cu`/`.h` — memory pool, per-stream sync, event pool
- `ShellPatch_GPU.cpp` — shell-patch halo sync

**Changes:**

**(a) Comm-buffer pool backed by synchronous `cudaMalloc`.**
Upstream allocates `Sync_GPU` staging buffers through `allocate_device_memory()`
(`cudaMallocAsync`). On HCAs that cache GPU virtual addresses for IB MR
registration, this causes a registration miss on every step because the async
allocator may reuse virtual addresses across allocations.

```cpp
// Upstream:
send_data_d[node] = allocate_device_memory<double>(send_len[node]);

// Modified:
send_data_d[node] = allocate_comm_buffer<double>(send_len[node]);
```

`allocate_comm_buffer<T>` is a new method on `GPUManager` that uses synchronous
`cudaMalloc` to give a stable virtual address per logical buffer slot, and pools
the allocations so repeat calls reuse the same VA. This is required for GPU Direct
RDMA correctness on InfiniBand fabrics.

**(b) Per-stream sync replacing legacy stream-0 fences.**
Upstream events were recorded on stream 0 (`cudaEventRecord(e, 0)`), which on CUDA
forces a device-wide synchronization. We record on the actual block streams used
by the kernels, and host-wait only those:

```cpp
// Upstream:
cudaEventRecord(pack_done, 0);   // legacy stream → device-wide

// Modified:
auto track_stream = [&](cudaStream_t kstream) {
    if (!out_streams) return;
    for (auto s : *out_streams) if (s == kstream) return;
    out_streams->push_back(kstream);
};
track_stream((dir == PACK) ? src->data->Bg->stream
                           : dst->data->Bg->stream);
// … after packing:
for (auto s : pack_streams) cudaStreamSynchronize(s);
```

**(c) Pipelined `Sync_GPU(MyListOfPatches)`.**
Per-Patch fanout was replaced by a single concatenated transfer plan: ghost-zone
halos and inter-Patch buffer transfers are issued in one two-phase plan, removing
the N-1 redundant `gpu_transfer` setup overhead on multi-Patch levels:

```cpp
// Upstream:
for each Patch in level:
    Sync_GPU(Patch->GhostList);

// Modified:
Sync_GPU(MyListOfAllPatches);    // one fused plan
```

**(d) Device-side fence for Phase 1.5 (event-based, no `host_wait`).**
Cross-stream dependencies that previously required a host synchronization between
`Sync_GPU` phases are now expressed as `cudaEventRecord` / `cudaStreamWaitEvent` on
the issuing/consuming streams — eliminating a host stall per phase boundary.

**(e) Bug fix: revert `fence_pool_after_memory` → `synchronize_memory`.**
An earlier experiment used `fence_pool_after_memory()` to elide a memory fence on
the comm-buffer pool, which introduced a subtle ordering issue on dual-stream
paths. Reverted to `synchronize_memory()` to keep correctness (commit `bdddd92`).

**Commits:** `80f240b`, `83cd991`, `5c5f1a8`, `be0769a`, `bdddd92`, `b787b3d`.

### §8.2 MPI optimization

**Files:**

- `Parallel_GPU.cpp` — `PatList_Interp_Points_GPU`, `L2Norm_GPU`, host-staged BH-tracking reductions
- `surface_integral_gpu.cu` — Wave / MassPAng surface observables
- `reduce_helper.h` — `gather_sum_to_root`, `allreduce_sum_inplace`
- `perf.C` — `MemoryUsage` observable

**Changes:**

**(a) Monitor-only `Allreduce` → reduce-to-root / gather-to-root.**
Observables consumed only by rank 0 (file output, NaN guards, MassPAng / Wave
surface integrals, memory usage) no longer pay the cost of an `Allreduce` protocol.
The same numeric value is produced via a `Reduce` or a gather + local sum at rank 0:

```cpp
// Upstream:
MPI_Allreduce(h_local, h_global, 7, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

// Modified:
amss_reduce::gather_sum_to_root(h_global, 7, 0, MPI_COMM_WORLD);
if (myrank == 0) { /* use h_global[0..6] for file output */ }
```

**(b) BH-tracking interp: host-staged gather + bcast.**
`PatList_Interp_Points_GPU` used to issue `cudaMallocAsync` staging on the
device-side and then an `Allreduce` on registered GPU memory. We host-stage the
reduction payload and use a gather-on-root + bcast (with NaN guard fused into the
same exchange), avoiding cuda-aware MPI registration / rendezvous on the same
buffer every step.

**(c) Pack `shellf` + per-node weight into a single `Allreduce`.**
BH-tracking did two reductions per call (interpolation accumulator plus per-node
sample-count weight). We pack the int weights as trailing doubles in the same
buffer:

```cpp
// Upstream:
allreduce_sum_inplace(h_shellf,  NN * num_var, MPI_COMM_WORLD);
allreduce_sum_inplace(h_weight,  NN,           MPI_COMM_WORLD);

// Modified:
int packed_n = NN * num_var + NN;
std::vector<double> h_packed(packed_n);
// copy shellf into [0 .. NN*num_var) and weight (as double)
// into [NN*num_var .. packed_n)
allreduce_sum_inplace(h_packed.data(), packed_n, MPI_COMM_WORLD);
for (int i = 0; i < NN; i++)
    h_weight[i] = static_cast<int>(h_packed[NN * num_var + i]);
```

Two MPI protocol traversals collapse to one.

**(d) NaN-guard batching.**
Pointwise NaN checks (each previously a 4-byte `MPI_Allreduce`) are batched in
`mpi_error_batch.h` and flushed every 8 steps. Correctness preserved: a NaN aborts
the run before any state is committed for the next checkpoint.

**Commits:** `3e0de67`, `0cecf37`, `e2e3ecd`, `f311a93`, `b787b3d`.

### §8.3 GPU kernel scheduling

**Files:**

- `Parallel_GPU.cpp` — `PatList_Interp_Points_GPU`, `Sync_GPU`
- `gpu_manager.cu`/`.h` — per-peer event pool
- `mpi_error_batch.h` — deferred NaN guard flush

**Changes:**

**(a) Drop synchronous `err_flag` D2H read in `PatList_Interp_Points_GPU`.**
Upstream launched a GPU kernel to normalize the `shellf` accumulator by the
per-node weight, wrote an `err_flag` to device memory, and then issued a
synchronous D2H copy to read it — forcing a host stall at every BH-tracking step.
Moving the normalize to the already host-staged buffer (from §8.2) lets us drop
the D2H entirely and chain the next kernel via `cudaStreamWaitEvent`:

```cpp
// Upstream:
gpu_normalize_shellf_launch(stream, NN, num_var, d_Shellf,
                            d_global_weight, d_err_flag);
int h_err_flag = 0;
sync_to_cpu(&h_err_flag, d_err_flag, 1, stream);
cudaStreamSynchronize(stream);       // <-- host stall
if (h_err_flag > 0) success = false;

// Modified:
bool success = true;
for (int i = 0; i < NN; i++) {
    int w = (int)h_packed[NN * num_var + i];
    if (w <= 0) { success = false; continue; }
    for (int k = 0; k < num_var; k++)
        h_packed[k + i * num_var] /= (double)w;
}
cudaEvent_t e = GPUManager::getInstance().event_acquire();
GPUManager::getInstance().event_record(e, stream);
cudaStreamWaitEvent(memory_stream(), e, 0);
```

**(b) Per-peer event pool.**
Replaces a single global event used for cross-stream waits with a per-peer event
pool, so independent transfer pairs can proceed without serializing on a shared
event.

**(c) Reduce redundant host-side `memset` on `OutBdLow2Hi` staging.**
In the `OutBdLow2Hi` (high → low refinement-level outer boundary) packing path,
host-side staging buffers were `memset` to zero before filling them in full —
wasted bandwidth, since the kernel writes every element. `memset` removed where
safe.

**Commits:** `719257a`, `b787b3d`, `02aeed6`.

### §8.4 Build configuration

**Files:** `makefile`, `makefile.inc`.

**(a) Zen 5 (AMD EPYC 9755) architecture flag, opt-in via `ARCHFLAGS`.**

```makefile
# Upstream:
f90appflags  = -O3 -fpp -qopenmp
CXXAPPFLAGS  = -O3 -qopenmp -Wno-deprecated -Dfortran3 -Dnewc

# Modified:
ARCHFLAGS ?= -march=znver5
f90appflags  = -O3 -fpp -qopenmp $(ARCHFLAGS)
CXXAPPFLAGS  = -O3 -qopenmp $(ARCHFLAGS) -Wno-deprecated -Dfortran3 -Dnewc
```

`ARCHFLAGS` is environment-overridable, so portability to other CPUs is preserved
by setting `ARCHFLAGS=` or `ARCHFLAGS=-march=native`.

**(b) `MPI_CUDA_AWARE` define.**
`-DMPI_CUDA_AWARE=1` is added when `USE_CUDA_MPI=1`, enabling the cuda-aware MPI
code path inside `Parallel_GPU.cpp` (direct GPU pointers passed to MPI calls when
the underlying transport supports it).

**(c) Header dependency declarations.**
`make` rules updated to declare `macrodef.h` / `macrodef.fh` / `gpu_info.h` as
explicit prerequisites for the .o targets that include them, so the §2.2
`smart_copy_header` optimization actually short-circuits rebuilds.

**Commits:** `02aeed6`.

---

## §9. Reproduction instructions

From a fresh clone of this repository on a node with the documented toolchain
(spack + HPC-X + CUDA 13 + Intel oneAPI 2026 + conda):

```bash
cd /path/to/AMSS-NCKU-clone
# Drop the AMSS-NCKU-Final-Documents bundle into the workdir root
cp -r /path/to/AMSS-NCKU-Final-Documents .

# Single-node dual-GPU (the configuration used to produce the numbers above)
./run.sh cuda all

# Multi-node (optional)
AMSS_HOSTS="a800:2,a801:2,a803:2" ./run.sh cuda all

# Build the submission tarball
./package.sh {{ASC_ACCOUNT}} {{UNIVERSITY}}
```

**Outputs:**

```text
AMSS-NCKU_result/case1/AMSS_NCKU_output/bssn_BH.dat
AMSS-NCKU_result/case2/AMSS_NCKU_output/bssn_BH.dat
AMSS-NCKU_result/case3/AMSS_NCKU_output/bssn_BH.dat
AMSS-NCKU_result/summary_out.txt       (per-case Max RMS, |Ham|/|P| max)
submission/{{ASC_ACCOUNT}}_{{UNIVERSITY}}.tar.gz
```
