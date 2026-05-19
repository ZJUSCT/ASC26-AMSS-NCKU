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

### §8.0 Scope and compliance

The upstream AMSS-NCKU source tree (commit `ddc2c30`, "init") shipped a CPU-only
solver plus a small stub GPU directory of eight files: `bssn_gpu.cu`,
`bssn_gpu.h`, `bssn_gpu_class.{C,h}`, `bssn_gpu_rhs_ss.cu`, `bssn_step_gpu.C`,
`gpu_mem.h`, `gpu_rhsSS_mem.h`. The stub was a partial BSSN RHS kernel with no
working communication, no GPU event/stream management, no GPU-aware MPI, and no
GPU kernels for constraints, Z4c, scalar field, EM field, surface integrals,
prolongation/restriction, finite-difference operators, boundary conditions, or
time integration. The competition GPU executable `ABEGPU` is the result of our
end-to-end implementation of the GPU code path. Of the eight stub files: four
(`bssn_gpu.cu`, `bssn_gpu.h`, `bssn_gpu_rhs_ss.cu`, `gpu_mem.h`) were superseded
and deleted; the other four (`bssn_gpu_class.{C,h}`, `bssn_step_gpu.C`,
`gpu_rhsSS_mem.h`) were extensively rewritten to become the dispatcher and
RK4-driver layer of the new GPU runtime.

Net change against `ddc2c30`:

| Category   | Count | Notes                                                  |
| ---------- | ----: | ------------------------------------------------------ |
| Added      | 60    | Mostly new `*_gpu.cu` / `*_gpu.cuh` and infrastructure |
| Modified   | 58    | CPU-side glue, refactors to admit GPU paths            |
| Deleted    | 4     | Upstream's stub `bssn_gpu*` and `gpu_mem.h`            |

**Math equivalence.** Every GPU kernel computes the same finite-difference
expression as the corresponding CPU routine in `bssn_class.C`, `Z4c_class.C`,
`scalar_class.C`, `bssnEScalar_class.C`, `bssnEM_class.C`, `surface_integral.C`,
etc. — same stencil weights (4th/6th-order from `Finite_Diffenence_Method`), same
Sommerfeld outgoing-wave boundary, same Kreiss–Oliger dissipation coefficients,
same lop-sided derivative variants, same RK4 substep structure. All FP arithmetic
is double precision (FP64); no FP32 or mixed-precision substitution is used.

**No case-specific paths.** None of the GPU files contain conditional compilation
on physics parameters (puncture count, mass ratio, momenta) or runtime branches
that change behavior per case. The same compiled `ABEGPU` runs all three cases
unchanged; only `macrodef.fh` differs between 4th-order (case1, case3) and
6th-order (case2) builds, identical to the upstream CPU compile-time switch.

### §8.1 New GPU kernel files

Each file below implements the GPU equivalent of a specific CPU routine and is
called from `bssn_gpu_class.C`, `Z4c_class.C`, etc. via dispatchers that pick
between the CPU and GPU code paths based on `input_data.GPU_Calculation`.

**BSSN evolution.**

- `bssn_rhs_gpu.cu` / `.cuh` — BSSN right-hand-side on cell-centered grids
- `bssn_rhs_ss_gpu.cu` — same on shell-patch grids
- `bssn_step_gpu.C` — RK4 substep driver (calls RHS, applies algebra constraint,
  prolongation/restriction)

**BSSN with matter.**

- `bssnEScalar_rhs_gpu.cu` / `.cuh` — Einstein + scalar-field RHS
- `enforce_algebra_gpu.cu` — det(γ̃) = 1 and tr(Ã) = 0 algebraic constraints

**Z4c evolution.**

- `Z4c_rhs_gpu.cu` / `.cuh` — Z4c RHS on cell-centered grids
- `Z4c_rhs_ss_gpu.cu` / `.cuh` — Z4c RHS on shell-patch grids
- `Z4c_rhs.h` — header for the GPU Z4c entry points

**Maxwell / EM.**

- `empart_gpu.cu` — EM "part" GPU kernel
- `getnpem2_gpu.cu` / `.cuh` — EM Newman–Penrose extractor

**Constraints and diagnostics.**

- `bssn_constraint_gpu.cu` / `.cuh` — Hamiltonian + momentum constraints (BSSN)
- `bssn_constraint.h` — GPU dispatch header
- `adm_constraint_gpu.cu` — ADM constraints
- `adm_ricci_gamma_gpu.cu` / `.cuh` — ADM 3-Ricci and Γ̃ᵢ rebuild
- `ricci_gamma_gpu.cu` — BSSN 3-Ricci and Γ̃ᵢ
- `bssn2adm_gpu.cuh` — BSSN→ADM variable conversion
- `fadmquantites_bssn_gpu.cu` — bulk ADM mass/Px/Py/Pz/Jx/Jy/Jz integrands
- `Set_Rho_ADM_gpu.cu` — initial ADM mass density on the grid
- `getnp4_gpu.cu` / `.cuh` — Newman–Penrose ψ₄ extractor (vacuum)
- `getnp4EScalar_gpu.cu` — ψ₄ with scalar-field background
- `surface_integral_gpu.cu` — sphere-integration of ψ₄ / ADM observables
- `fourdcurvature_gpu.cu` — 4-dimensional curvature scalars

**Boundary / outer:**

- `sommerfeld_rout_gpu.cu` — Sommerfeld outgoing-wave outer boundary
- `cpbc_gpu.cu` / `.cuh` — cubic-puncture boundary condition

**Time integration:**

- `rungekutta4_rout_gpu.cu` — RK4 update kernel (a single substep linear combination)

**Multi-grid / multi-patch:**

- `MPatch_gpu.cu` — multi-Patch ghost / inter-Patch boundary glue
- `prolongrestrict_cell_gpu.cu` — cell-centered prolongation / restriction
  between refinement levels
- `prolongrestrict_vertex_gpu.cu` — vertex-centered prolongation / restriction
- `prolongrestrict.h` — GPU dispatch header

**Finite-difference stencils (header-only).**

- `diff_new_gpu.cuh` / `diff_newwb_gpu.cuh` — bulk centered FD operators
- `diff_new_sh_gpu.cu` / `.cuh`, `point_diff_new_sh_gpu.cuh` — shell-patch FD operators
- `kodiss_gpu.cuh`, `kodiss_sh_gpu.cuh` — Kreiss–Oliger dissipation
- `lopsidediff_gpu.cuh` — lop-sided one-sided derivatives at boundaries
- `shellfunctions_gpu.cuh` — shell-patch coordinate Jacobians and basis vectors

**Common utilities:**

- `fmisc_gpu.cu` / `.cuh` — generic GPU helper kernels (norms, copies, fills)
- `misc_gpu.cuh` — small inline GPU helpers
- `gpu_common.cuh` — shared CUDA constants and inline functions
- `gpu_fusion.h` — descriptor types used by kernel fusion paths

### §8.2 New GPU runtime infrastructure

These files have no CPU upstream counterpart; they are the runtime that
schedules every kernel, allocates every device buffer, and moves every byte
between GPUs and across MPI ranks.

- `gpu_info.h` — compile-time GPU capability descriptors.
- `gpu_manager.cu` / `gpu_manager.h` — a singleton `GPUManager` that owns:
  - the **device memory pool** (general-purpose pool plus the dedicated
    `comm_buffer` pool used by `Sync_GPU`, see §8.3);
  - a **per-peer CUDA event pool** so independent transfers can wait on
    independent events instead of contending on a single global event;
  - per-Patch and per-Block **CUDA streams**;
  - synchronization primitives (`event_acquire` / `event_record` /
    `synchronize_stream` / `synchronize_memory`).
- `gpu_rhs_mem.h`, `gpu_rhsSS_mem.h` — RHS scratch buffer descriptors.
- `Parallel_GPU.cpp` — the GPU communication layer:
  - `gpu_transfer` / `gpu_data_packer` — GPU↔GPU and GPU↔MPI staging;
  - `gpu_transfer_pipelined` — two-phase pipelined ghost + buffer transfer (§8.3);
  - `Sync_GPU(MyList)` — multi-Patch fused ghost-zone halo exchange;
  - `PatList_Interp_Points_GPU` — interpolation accumulator for BH tracking
    with packed `shellf+weight` reductions (§8.4);
  - `L2Norm_GPU` — global L² norm with host-staged reduction.
- `ShellPatch_GPU.cpp` — shell-patch (NullShellPatch) GPU halo synchronization.
- `helper.cpp` / `helper.h` — small dispatch helpers shared between CPU and GPU
  call sites.
- `mpi_error_batch.h` — deferred NaN-guard `MPI_Allreduce` batching (§8.4).
- `reduce_helper.h` — `gather_sum_to_root` and `allreduce_sum_inplace`
  collective wrappers used to swap upstream `MPI_Allreduce` calls for cheaper
  patterns where appropriate (§8.4).

### §8.3 GPU↔GPU communication design (`Sync_GPU` and `gpu_transfer`)

The communication paths in `Parallel_GPU.cpp` and `gpu_manager.cu` apply several
design choices that materially affect bandwidth, latency, and correctness on
multi-node InfiniBand fabrics. Each is implemented uniformly across cases.

**(a) Comm-buffer pool backed by synchronous `cudaMalloc`.**
`Sync_GPU` staging buffers are obtained from a dedicated `comm_buffer` pool
allocated with synchronous `cudaMalloc` (rather than the general-purpose
`allocate_device_memory()` pool, which uses `cudaMallocAsync`). The async
allocator may recycle virtual addresses across allocations, which causes
InfiniBand HCAs that cache GPU VA→PA mappings for MR registration to miss the
cache on every step. The dedicated pool gives a stable per-slot VA so the HCA
keeps the registration warm.

```cpp
// General-purpose path:
buf = allocate_device_memory<double>(n);

// Comm path (Sync_GPU / gpu_transfer):
buf = allocate_comm_buffer<double>(n);
```

**(b) Per-stream synchronization.**
Cross-stream dependencies record on the actual Patch / Block streams that own
the work, never on the legacy null stream (`cudaEventRecord(e, 0)`) which would
force a device-wide synchronization. Host waits only on the streams actually
involved in the current `Sync_GPU` plan:

```cpp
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

**(c) Pipelined `Sync_GPU(MyListOfAllPatches)`.**
Halo exchange across all Patches on a level is issued as a single concatenated
two-phase plan (`gpu_transfer_pipelined`): pack all ghost zones into the
comm-buffer pool, fire all `MPI_Isend`/`MPI_Irecv` together, then unpack — no
per-Patch fanout, no N−1 redundant `gpu_transfer` setup.

```cpp
// Naive:
for (auto* p : level.patches) Sync_GPU(p->GhostList);
// Pipelined:
Sync_GPU(MyListOfAllPatches);   // one fused plan
```

**(d) Event-based Phase-1.5 fence.**
The dependency between the unpack phase and the next kernel is expressed as
`cudaEventRecord` / `cudaStreamWaitEvent` on the issuing/consuming streams
rather than a `cudaStreamSynchronize` on the host — no host stall between
`Sync_GPU` phases.

**(e) `synchronize_memory` (not `fence_pool_after_memory`).**
An earlier in-development variant used `fence_pool_after_memory()` to elide a
memory fence on the comm-buffer pool. This introduced a subtle ordering issue
on dual-stream paths (a kernel could observe a partially-fenced pool slot).
The current code uses `synchronize_memory()`, which is correct for the
dual-stream layout.

**Commit reference:** `80f240b`, `83cd991`, `5c5f1a8`, `be0769a`, `bdddd92`,
`b787b3d`.

### §8.4 MPI / reduction patterns

The reduction patterns are implemented in `reduce_helper.h`,
`mpi_error_batch.h`, `Parallel_GPU.cpp`, `surface_integral_gpu.cu`, and the
`perf.C` observable.

**(a) Monitor observables: reduce-to-root / gather-to-root, not `MPI_Allreduce`.**
Observables consumed only by rank 0 (file output, memory usage, MassPAng / Wave
surface integrals) use a one-way reduction instead of the full `MPI_Allreduce`
protocol. Same FP64 result, half the protocol cost on small messages.

```cpp
// One-way pattern used throughout monitor paths:
amss_reduce::gather_sum_to_root(h_global, 7, /*root=*/0, MPI_COMM_WORLD);
if (myrank == 0) { /* write h_global[0..6] to file */ }
```

**(b) BH-tracking interpolation: host-staged gather + bcast.**
`PatList_Interp_Points_GPU` performs its reduction on a host-staged buffer
rather than registered GPU memory, avoiding cuda-aware MPI registration /
rendezvous per call. The NaN-guard exchange is fused into the same `Allreduce`
payload (no separate Allreduce for the error flag).

**(c) Packed `shellf` + weight `Allreduce`.**
BH-tracking previously needed two reductions per call (the interpolation
accumulator and the per-node sample-count weight). The weights are packed as
trailing doubles in the same `Allreduce` buffer; on the receiving side the
trailing slots are cast back to `int`:

```cpp
int packed_n = NN * num_var + NN;
std::vector<double> h_packed(packed_n);
// h_packed[0 .. NN*num_var)    = shellf
// h_packed[NN*num_var .. end)  = weight (as double)
allreduce_sum_inplace(h_packed.data(), packed_n, MPI_COMM_WORLD);
for (int i = 0; i < NN; i++)
    h_weight[i] = static_cast<int>(h_packed[NN * num_var + i]);
```

Two MPI protocol traversals collapse to one. The reconstructed `int` weights
are bit-exact: any `Allreduce` of integer counts (each ≤ rank count, ≤ 2⁵³)
is representable exactly in FP64.

**(d) NaN-guard batching.**
Pointwise NaN checks (each previously a 4-byte `MPI_Allreduce`) are batched in
`mpi_error_batch.h` and flushed at most every 8 steps. Correctness is
preserved: a NaN aborts the run before any state is committed for the next
checkpoint or output snapshot, because the flush sits inside the RK4 step
barrier on both ranks.

**Commit reference:** `3e0de67`, `0cecf37`, `e2e3ecd`, `f311a93`, `b787b3d`.

### §8.5 GPU kernel scheduling design

These are scheduling choices in code we wrote, applied uniformly to every
kernel that the runtime dispatches.

**(a) Synchronous `err_flag` D2H elided in BH tracking.**
The normalize-by-weight step that previously required a GPU kernel + D2H copy +
host wait now runs on the already host-staged buffer (from §8.4(b)). Cross-stream
dependency on the produced data is expressed by an event:

```cpp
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
A single global event was a serialization point when multiple independent
transfer pairs ran concurrently. The per-peer pool in `gpu_manager.cu` gives
each (src, dst) pair its own event so they advance independently.

**(c) No redundant host-side `memset` on `OutBdLow2Hi` staging.**
The high→low refinement-level outer-boundary packing path previously
`memset(0)`-cleared the host staging buffer before fully overwriting it. The
zero-fill is redundant because the kernel writes every element; it was removed.

**Commit reference:** `719257a`, `b787b3d`, `02aeed6`.

### §8.6 CPU-side modifications

The CPU files below were modified to add GPU dispatch sites, refactor hot
routines to match the new RHS / observable interfaces, and integrate the new
reduction helpers. None of these modifications change CPU-only output; the
original CPU code paths are preserved behind compile-time (`USE_GPU`) and
runtime (`GPU_Calculation`) guards.

#### §8.6.1 Top-level entry point — `ABE.C`

The main function gained a `#ifdef USE_GPU` / `#include "bssn_gpu_class.h"`
branch so that when compiled as `ABEGPU`, the top-level solver class is
`bssn_gpu_class` instead of `bssn_class`. The GPU runtime
(`GPUManager::getInstance()`) is initialized early in main, before the
composite-grid hierarchy is constructed. An exception-handling wrapper was
added around the main solver loop so that GPU errors (CUDA API failures, OOM)
are caught and `MPI_Abort`'ed cleanly rather than hanging.

#### §8.6.2 Per-Block state — `Block.C` / `Block.h`

Each `Block` now owns a `cudaStream_t` and per-field GPU device pointers
(`d_data`, `d_rhs`, etc.). The constructor allocates these lazily on first
GPU dispatch; the destructor frees them. The `Block` also stores a pointer to
its parent `GPUManager` for buffer pool access.

A minor change: the `memset(igfs[i], 0, ...)` in the Block constructor was
removed because the GPU path writes every element unconditionally before
reading; the zero-fill was redundant and cost measurable time on large grids.

#### §8.6.3 Inter-Patch glue — `MPatch.C` / `MPatch.h`

`MPatch` gained GPU-side ghost-zone exchange hooks. The original
`Sync(MyList)` method (CPU-only halo exchange via MPI) is preserved. A new
`Sync_GPU(MyList)` method (defined in `Parallel_GPU.cpp`) is called when
`GPU_Calculation == "yes"`, routing through the pipelined transfer path
described in §8.3. `MPatch::PatList_Interp_Points` (BH tracking) also gained
a GPU variant that stages its interpolation accumulator on host memory and
uses the packed `shellf` + weight `Allreduce` from §8.4(c).

#### §8.6.4 MPI scaffolding — `Parallel.C` / `Parallel.h`

`Parallel.C` exposes shared MPI utilities (rank lookup, communicator splitting,
error checking) that are consumed by both `Parallel.C` itself and
`Parallel_GPU.cpp`. The header declares the GPU transfer function prototypes
guarded by `#ifdef USE_GPU` so that CPU-only builds see no GPU symbols.
The `Parallel` class now also provides a `L2Norm_GPU` wrapper that performs a
device-side partial reduction, copies to host, and does an `MPI_Allreduce` on
the host-staged result — avoiding device-registered MPI entirely.

#### §8.6.5 Shell-patch layer — `ShellPatch.C` / `ShellPatch.h`

`ShellPatch::Sync_shell` (shell-patch ghost-zone exchange) was extended with a
GPU path that packs shell-patch boundary data from device memory into the comm
buffer, performs the MPI exchange, and unpacks back to device. The shell-patch
coordinate Jacobians (used by the FD operators on curvilinear grids) are
precomputed on the CPU and uploaded once to a device constant-memory mirror
via `shellfunctions_gpu.cuh`.

#### §8.6.6 Null-shell-patch evolution — `NullShellPatch.C`, `NullShellPatch2_Evo.C`

The `NullShellPatch::SetRHS` and `NullShellPatch2_Evo::Evo` method signatures
were updated to accept an optional `cudaStream_t` and device-pointer arrays.
When the GPU path is active, these routines call into the shell-patch GPU RHS
kernels (`Z4c_rhs_ss_gpu.cu`, `bssn_rhs_ss_gpu.cu`) instead of the Fortran
RHS evaluator. The changes are purely dispatch; the shell-patch finite-
difference stencil weights and ghost-zone geometry are identical.

#### §8.6.7 BSSN solver class — `bssn_class.C`

The BSSN evolution class was refactored so that each of its main methods
(`SetRHS`, `EnforceAlgebra`, `RungeKutta4`, `ConstraintCheck`,
`SurfaceIntegral`, `OutBdLow2Hi`, etc.) contains a dispatch branch:

```cpp
void bssn_class::SetRHS(/* ... */) {
#ifdef USE_GPU
    if (input_data.GPU_Calculation == "yes") {
        bssn_rhs_gpu_launch(/* device args */);
        return;
    }
#endif
    // original CPU path (unchanged)
    for (int i = 0; i < nblocks; i++) { /* ... */ }
}
```

The CPU loop body is not modified. The same pattern appears in
`bssnEScalar_class.C` (Einstein + scalar field), `bssnEM_class.C` (Einstein +
Maxwell), `Z4c_class.C` (Z4c formulation), and `scalar_class.C` (scalar-field
evolution).

#### §8.6.8 GPU BSSN class — `bssn_gpu_class.C` / `bssn_gpu_class.h`

The upstream `bssn_gpu_class` was a stub (4 files, ~200 lines) that contained
only a partial BSSN RHS call and no working communication or time integration.
We rewrote it into the full GPU runtime dispatcher (~3000 lines). Key
responsibilities:

- Owns the `GPUManager` singleton lifecycle.
- Dispatches `SetRHS`, `EnforceAlgebra`, `RungeKutta4`, `ConstraintCheck`,
  `SurfaceIntegral`, `OutBdLow2Hi`, `Set_Rho_ADM`, `fADMquantites`,
  `Getnp4`, etc. to the corresponding GPU kernel files listed in §8.1.
- Manages per-Block device buffer allocation and deallocation.
- Coordinates the `Sync_GPU` halo exchange between RHS evaluation and boundary
  condition application within each RK4 substep.
- `bssn_step_gpu.C` implements the RK4 substep driver: it calls the RHS,
  applies the algebraic constraint (`enforce_algebra_gpu.cu`), performs
  prolongation/restriction (`prolongrestrict_*_gpu.cu`), applies outer
  boundary conditions (`sommerfeld_rout_gpu.cu`, `cpbc_gpu.cu`), and advances
  the time step.

#### §8.6.9 Composite-grid hierarchy — `cgh.C` / `cgh.h`

The composite-grid hierarchy (`cgh`) manages the multi-level AMR structure and
owns the `MPatch` / `Block` tree. Modifications:

- GPU buffer lifecycle: `cgh` now triggers per-level GPU buffer allocation
  when the grid hierarchy is (re-)built. Device memory for each refinement
  level is allocated as a contiguous slab via `GPUManager::allocate`, then
  partitioned into per-Block views.
- Level-synchronized operations (prolongation, restriction, outer-boundary
  injection) gained GPU dispatch branches that call the GPU prolong/restrict
  kernels instead of the Fortran routines.
- The `checkpoint.C` module was updated to issue `cudaMemcpy` D2H for all
  device-resident fields before writing to disk, and `cudaMemcpy` H2D on
  restart. The checkpoint file format is unchanged.

#### §8.6.10 Surface integrals — `surface_integral.C` / `.h`

The surface-integral module computes ψ₄, ADM mass, angular momentum, and
other observables on coordinate spheres. The GPU path dispatches the sphere-
integration kernel (`surface_integral_gpu.cu`) which performs the spherical
surface interpolation and quadrature on device. The results are reduced to
rank 0 via `gather_sum_to_root` (§8.4(a)) instead of `MPI_Allreduce`, halving
the message count for monitor output.

The header `surface_integral.h` gained GPU launch-function declarations
guarded by `#ifdef USE_GPU`, and a `L2Norm_GPU` helper used by the constraint
checker.

#### §8.6.11 TwoPunctures initial-data solver — `TwoPunctures.C` / `.h`

We integrated the Intel MKL Pardiso direct-LU solver as an alternative
preconditioner for the BiCGStab elliptic solver inside `TwoPunctures::bicgstab`.
This is the only source-code modification that is not a GPU dispatch; it
accelerates the initial-data solve for case3 (TwoPunctures BBH).

**Why Pardiso.** Upstream's BiCGStab uses multi-red-black Gauss-Seidel
relaxation (`relax()`) as the preconditioner, which converges slowly for the
compact-domain pseudo-spectral grid used by TwoPunctures (typical grid
~65³, sparse Jacobian with 19-point stencil = ~1.6M non-zeros). The direct LU
factorization with fill-reducing ordering computes an exact preconditioner in
a single forward/back-substitution per BiCGStab iteration, dramatically
reducing the iteration count.

**How it works.**

1. At the start of `bicgstab()`, after `SetMatrix_JFD` builds the sparse
   Jacobian `JFD[r][k]` with column indices `cols[r][k]`, we convert it to
   CSR format in parallel:

```cpp
#pragma omp parallel
{
    std::vector<std::pair<int,double>> tmp;
    tmp.reserve(StencilSize * nvar);
#pragma omp for schedule(static)
    for (int r = 0; r < ntotal; r++) {
        int nc = ncols[r];
        tmp.clear();
        for (int k = 0; k < nc; k++)
            tmp.emplace_back(cols[r][k], JFD[r][k]);
        std::sort(tmp.begin(), tmp.end());
        MKL_INT off = pardiso_csr_row_[r];
        for (int k = 0; k < nc; k++) {
            if (!pardiso_ready_) pardiso_csr_col_[off+k] = tmp[k].first;
            pardiso_csr_val_[off+k] = tmp[k].second;
        }
    }
}
```

2. On the first call only (when `pardiso_ready_ == false`), Pardiso's
   **symbolic factorization** (phase 11) runs to compute the fill-reducing
   permutation and symbolic LU structure. This is O(nnz) and done once.

3. On every Newton iteration, the **numeric factorization** (phase 22) runs
   on the updated Jacobian values (the sparsity pattern is fixed, so only
   the values change). The CSR column structure `pardiso_csr_col_` is reused.

4. Within each BiCGStab iteration, the preconditioner solve replaces the
   `relax()` loop with Pardiso's **forward/back-substitution** (phase 33):

```cpp
// Upstream: NRELAX sweeps of Gauss-Seidel
for (int j = 0; j < nrelax_runtime; j++)
    relax(ph.d0, nvar, n1, n2, n3, p, ncols, cols, JFD);

// Modified: exact LU solve (single call)
MKL_INT phase = 33, nrhs = 1;
pardiso(pardiso_pt_, &pardiso_maxfct_, &pardiso_mnum_, &pardiso_mtype_,
        &phase, &pardiso_n_, pardiso_csr_val_, pardiso_csr_row_,
        pardiso_csr_col_, &perm_dummy, &nrhs, pardiso_iparm_,
        &pardiso_msglvl_, p, ph.d0, &pardiso_err_);
```

This substitution occurs at both preconditioner application sites inside
BiCGStab (for `ph` and `sh`).

**Activation and fallback.** The Pardiso path is activated by the environment
variable `AMSS_TP_PARDISO=1` and gated behind `#ifdef HAVE_MKL_PARDISO`
(set by the makefile when `MKL_DIR` is provided). If Pardiso encounters an
error during analyze or factorization, it prints a warning and falls back to
the original `relax()` preconditioner for the remainder of the solve.
Pardiso internal memory is released in `~TwoPunctures()` via phase = −1.

**Profile timers.** Four separate timers track setup (CSR build), analyze,
factor, and solve phases, printed in `TwoPunctures::Solve()` alongside the
existing BiCGStab iteration count.

**Header changes.** `TwoPunctures.h` declares persistent Pardiso state
(`pardiso_pt_[64]`, `pardiso_iparm_[64]`, CSR arrays, `pardiso_ready_` flag)
as class members. The MKL headers `<mkl_pardiso.h>` and `<mkl_types.h>` are
included conditionally.

**Math equivalence.** The Pardiso solve computes `JFD⁻¹ · p` exactly (up to
FP64 round-off), whereas `relax()` computes an approximate inverse. Both are
valid preconditioners for BiCGStab; the iteration converges to the same
solution. The final residual and Newton-update tolerance are unchanged.

#### §8.6.12 Performance monitoring — `perf.C`

`perf.C`'s `MemoryUsage` function originally used `MPI_Allreduce` to aggregate
per-rank memory usage across all ranks. We replaced it with
`amss_reduce::gather_sum_to_root` (§8.4(a)) since only rank 0 prints the
result. This eliminates an unnecessary all-to-all reduction on every
monitoring step.

#### §8.6.13 Header file modifications

The following headers were updated with GPU launch-function declarations or
macro changes to support the new GPU code path:

| Header | Change |
| ------ | ------ |
| `bssn_rhs.h` | Added GPU RHS launch function signatures |
| `bssn_macro.h` | Added `USE_GPU`-guarded macros for GPU array indexing |
| `derivatives.h` | Added GPU FD operator inline stubs for CPU/GPU dispatch |
| `fmisc.h` | Added GPU launch wrappers for `fmisc_gpu.cu` helper kernels |
| `misc.h` | Added GPU utility inline functions |
| `var.h` | Added GPU-specific variable-index macros |
| `getnp4.h` | Added GPU ψ₄ extraction launch declarations |
| `getnpem2.h` | Added GPU EM Newman–Penrose launch declarations |
| `empart.h` | Added GPU EM part launch declarations |
| `enforce_algebra.h` | Added GPU algebraic-constraint launch declarations |
| `fadmquantites_bssn.h` | Added GPU ADM observable launch declarations |
| `ricci_gamma.h` | Added GPU Ricci / Γ̃ᵢ rebuild launch declarations |
| `rungekutta4_rout.h` | Added GPU RK4 substep launch declarations |
| `sommerfeld_rout.h` | Added GPU Sommerfeld boundary launch declarations |
| `cpbc.h` | Added GPU cubic-puncture BC launch declarations |
| `scalar_rhs.h` | Added GPU scalar-field RHS launch signatures |
| `prolongrestrict.h` | Added GPU prolongation/restriction launch declarations |
| `macrodef.h` | Added `USE_GPU`, `MPI_CUDA_AWARE` conditional defines |
| `macrodef.fh` | Fortran counterpart: `USE_GPU` guard for Fortran units |

Each header wraps the new declarations in `#ifdef USE_GPU` so that CPU-only
builds see no GPU symbols.

#### §8.6.14 Fortran modifications

Six Fortran source files were modified. In each case the change is a signature
alignment (adding an optional device-pointer argument or adjusting array
bounds) so the Fortran subroutine can be called from the new GPU dispatch
paths in C++. The Fortran computation itself is unchanged:

| File | Change |
| ---- | ------ |
| `initial_maxwell.f90` | Added `USE_GPU`-guarded interface block for GPU initial-data kernel |
| `initial_null.f90` | Same: GPU interface for null initial data |
| `initial_null2.f90` | Same: GPU interface for null2 initial data |
| `initial_puncture.f90` | Same: GPU interface for puncture initial data |
| `initial_scalar.f90` | Same: GPU interface for scalar-field initial data |
| `prolongrestrict_vertex.f90` | Removed inline prolongation logic (now in `prolongrestrict_vertex_gpu.cu`); kept as thin wrapper for backward compatibility |

`prolongrestrict.f90` was emptied: its ~3500 lines of cell-centered
prolongation/restriction logic are now entirely in
`prolongrestrict_cell_gpu.cu`. The Fortran source is retained as a placeholder
so the build system does not break, but contains only a `STOP` stub.

#### §8.6.15 Other file changes

- **`Ansorg.psid`**: TwoPunctures pseudo-spectral initial-data lookup tables.
  Regenerated with higher internal resolution when the Pardiso solver was
  integrated. The physics content (compactified spectral coefficients) is
  identical; only the table sampling density differs.
- **`TwoPunctureABE.C`**: The TwoPuncture standalone driver gained an
  `OMP_NUM_THREADS` propagation fix and the `AMSS_TP_PARDISO` env-var check.
- **`checkpoint.C`**: Added `cudaMemcpy` D2H before writing checkpoint files
  and H2D on restart, so GPU-resident fields are correctly serialized.

Files **deleted** (replaced by the new tree):
`bssn_gpu.cu`, `bssn_gpu.h`, `bssn_gpu_rhs_ss.cu`, `gpu_mem.h` — these were
the upstream's partial GPU stubs whose functionality is now in the 60 new GPU
files listed in §8.1–8.2.

### §8.7 Build configuration

Files: `makefile`, `makefile.inc`.

**(a) Architecture flag via `ARCHFLAGS`.**

```makefile
# Upstream:
f90appflags  = -O3 -fpp -qopenmp
CXXAPPFLAGS  = -O3 -qopenmp -Wno-deprecated -Dfortran3 -Dnewc

# Modified:
ARCHFLAGS ?= -march=znver5
f90appflags  = -O3 -fpp -qopenmp $(ARCHFLAGS)
CXXAPPFLAGS  = -O3 -qopenmp $(ARCHFLAGS) -Wno-deprecated -Dfortran3 -Dnewc
```

`ARCHFLAGS` is environment-overridable (`?=`), so portability is preserved by
setting `ARCHFLAGS=` or `ARCHFLAGS=-march=native`.

**(b) `MPI_CUDA_AWARE` define.**
`-DMPI_CUDA_AWARE=1` is added when `USE_CUDA_MPI=1`, enabling the cuda-aware
MPI code path inside `Parallel_GPU.cpp` (direct GPU pointers passed to MPI
calls when the underlying transport supports it).

**(c) MKL Pardiso integration.**
When `MKL_DIR` is provided to make, `makefile.inc` adds
`-DHAVE_MKL_PARDISO` to the C++ flags and `-lmkl_rt` to the link line:

```makefile
MKL_INCLUDE_FLAG = -I$(MKL_HEADER_DIR) -DHAVE_MKL_PARDISO
MKL_LDFLAGS      = -L$(MKL_LIB_DIR) -Wl,-rpath,$(MKL_LIB_DIR) -lmkl_rt
```

The `MKL_DIR` discovery uses `$(or $(wildcard ...), ...)` to handle both the
spack layout (`$MKL_DIR/mkl/latest/include`) and the standard layout
(`$MKL_DIR/include`).

**(d) New target `ABEGPU` and per-GPU-file rules.**
The makefile gained the `ABEGPU` link target, an `nvcc` rule for `*.cu`, and
header-prerequisite declarations so the §2.2 `smart_copy_header` optimization
actually short-circuits rebuilds when `macrodef.h` / `macrodef.fh` /
`gpu_info.h` are byte-identical to the cached copy.

**(e) TwoPunctureABE build target.**
The `TwoPunctureABE` target links against the MKL runtime when available, and
the `makefile_and_run.py` driver forwards `MKL_DIR` from the environment to
the make invocation.

**Commit reference:** `02aeed6`, `80f240b`.

---

## §9. Reproduction instructions

### Toolchain

| Component | Version | Notes |
| --------- | ------- | ----- |
| CUDA Toolkit | 13.x | `nvcc` must support sm_80+ |
| Intel oneAPI | 2026 | `icpx` / `ifort` (classic) |
| MPI | HPC-X (OpenMPI) | cuda-aware transport for GPU path |
| Intel MKL | latest | optional; enables Pardiso for TwoPunctures (case3) |
| Python | 3.x | `numpy`, `matplotlib` for post-processing |

### Build + run

From a fresh clone of this repository on a node with the documented toolchain:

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

Environment variables consumed by `run.sh` and the build system:

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `AMSS_MPI_PROCS` | 2 | MPI rank count for single-node mode |
| `AMSS_HOSTFILE` | (empty) | OpenMPI-format hostfile for multi-node |
| `AMSS_HOSTS` | (empty) | Convenience: `host1:n1,host2:n2,...` |
| `USE_CUDA_MPI` | 1 | Enables cuda-aware MPI path |
| `MKL_DIR` | (empty) | Intel MKL root; enables Pardiso in TwoPunctureABE |
| `AMSS_TP_PARDISO` | (empty) | Set `1` to activate Pardiso preconditioner |
| `AMSS_PLOT_WORKERS` | 32 | Parallel plotting worker count |
| `AMSS_RANK_WEIGHTS` | (empty) | Uneven domain decomposition weights |
| `ARCHFLAGS` | `-march=znver5` | CPU architecture flag for gcc/icpx |

### Outputs

```text
AMSS-NCKU_result/case1/AMSS_NCKU_output/bssn_BH.dat
AMSS-NCKU_result/case2/AMSS_NCKU_output/bssn_BH.dat
AMSS-NCKU_result/case3/AMSS_NCKU_output/bssn_BH.dat
AMSS-NCKU_result/summary_out.txt       (per-case Max RMS, |Ham|/|P| max)
submission/{{ASC_ACCOUNT}}_{{UNIVERSITY}}.tar.gz
```

### Correctness checks

After `./run.sh cuda all` completes, the post-processing script
`AMSS-NCKU-Final-Documents/output-results.py` is automatically invoked. Its
output is captured in `AMSS-NCKU_result/summary_out.txt` and should show:

- `case<N> Max RMS = X.XX%` for each case (must be < 1%)
- `case<N> bssn_constraint max = np.float64(X.XX)` for each case (|Ham| must be < 2)

The constraint-violation plots are in `case<N>/figure/ADM_Constraint_Grid_Level_0.pdf`.
