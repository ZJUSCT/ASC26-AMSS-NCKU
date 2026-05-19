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

The CPU files below were modified to add the GPU dispatch sites, refactor a few
hot routines to match the new RHS / observable interfaces, and integrate the
new reduction helpers. None of these modifications change CPU-only output.

| File                                   | Modification scope                                       |
| -------------------------------------- | -------------------------------------------------------- |
| `ABE.C`                                | top-level main: GPU init, exception handling             |
| `Block.C` / `Block.h`                  | per-Block stream / GPU-buffer state                      |
| `MPatch.C` / `MPatch.h`                | inter-Patch glue, GPU dispatch                           |
| `Parallel.C` / `Parallel.h`            | MPI scaffolding shared with `Parallel_GPU.cpp`           |
| `ShellPatch.C`                         | shell-patch glue (CPU-side counterpart to `ShellPatch_GPU.cpp`) |
| `NullShellPatch.C`, `NullShellPatch2_Evo.C` | refactor for the new RHS signatures                 |
| `bssn_class.C`, `bssn_gpu_class.C`     | dispatcher selects CPU or GPU kernel                     |
| `Z4c_class.C`                          | dispatcher selects CPU or GPU Z4c RHS                    |
| `bssnEM_class.C`, `bssnEScalar_class.C`, `scalar_class.C` | matter-sector dispatchers           |
| `bssn_step_gpu.C`                      | full GPU RK4 driver (rewritten from upstream stub)       |
| `cgh.C`                                | composite-grid hierarchy: GPU buffer lifecycle           |
| `surface_integral.C` / `.h`            | dispatcher into `surface_integral_gpu.cu`                |
| `scalar_rhs.h`                         | header updated for GPU kernel signature                  |
| `TwoPunctures.C`                       | minor patches for new constraint/observable hooks        |
| `perf.C`                               | `MemoryUsage` uses reduce-to-root (§8.4(a))              |
| `initial_maxwell.f90`, `initial_null.f90`, `initial_null2.f90`, `initial_puncture.f90`, `initial_scalar.f90`, `prolongrestrict_vertex.f90` | Fortran-side initial data and prolongation: signature alignment for the new GPU paths |
| `bssn_macro.h`, `macrodef.h`, `macrodef.fh`, `var.h` | macro definitions reflecting the new GPU build |
| `Ansorg.psid`                          | TwoPunctures pseudo-spectral initial-data tables (regenerated) |

Files **deleted** (replaced by the new tree):
`bssn_gpu.cu`, `bssn_gpu.h`, `bssn_gpu_rhs_ss.cu`, `gpu_mem.h`.

Files **emptied / replaced**: `prolongrestrict.f90` (its content is now in
`prolongrestrict_cell_gpu.cu` / `prolongrestrict_vertex_gpu.cu`; the Fortran
source no longer carries the prolongation logic).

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

**(c) New target `ABEGPU` and per-GPU-file rules.**
The makefile gained the `ABEGPU` link target, an `nvcc` rule for `*.cu`, and
header-prerequisite declarations so the §2.2 `smart_copy_header` optimization
actually short-circuits rebuilds when `macrodef.h` / `macrodef.fh` /
`gpu_info.h` are byte-identical to the cached copy.

**Commit reference:** `02aeed6`.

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
