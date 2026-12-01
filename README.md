# AMSS-NCKU-GPU: GPU-Accelerated Numerical Relativity (ASC26)

ASC26 Student Supercomputer Challenge (Final Round) entry by the Zhejiang University Supercomputing Team, based on [AMSS-NCKU](https://github.com/ASC-Competition/AMSS-NCKU), a finite-difference numerical-relativity code with adaptive mesh refinement for binary and multiple black-hole systems.

## Overview

AMSS-NCKU solves Einstein's equations on adaptive meshes and extracts the gravitational waves (ψ₄) from binary black-hole mergers. It supports BSSN, Z4c, BSSN-EM and BSSN-EScalar formulations on cell- or vertex-centered patch grids, with Sommerfeld outer boundaries, apparent-horizon finding and spherical surface integrals at finite detector radii.

This repository contains the competition version. The main change is a GPU-resident evolution pipeline (`ABEGPU`) that keeps all fields on device; the `TwoPuncture` initial-data solver was also rewritten:

- `ABEGPU`: the host AMR linked-list structures are mirrored into flat device memory ("shadow arrays"), ghost-zone packing runs on the GPU and overlaps with CUDA-aware MPI, blocks execute concurrently on multiple CUDA streams backed by a `cudaMallocAsync` pool, and the RHS kernels are split with tuned launch bounds.
- `TwoPunctureABE`: the original solver is parallelized with OpenMP and runs with either an MKL Pardiso direct-LU preconditioner (used in the final round) or a handwritten algebraic-multigrid mini V-cycle (current default), plus optional CUDA spectral-transform and Jacobian–vector backends.

The GPU changes have been contributed back to the upstream repository maintained by the original authors ([xiaoqu0000/NR-amssncku](https://github.com/xiaoqu0000/NR-amssncku)). This repository keeps the final-round competition version and its validation workflow.

## Performance

### Spacetime evolution

| Baseline | Optimized | Speedup |
| --- | --- | --- |
| 32-core MPI CPU: 44,425 s | 2× NVIDIA A100 PCIe 80 GB: 670 s | **66.3×** |

Black-hole trajectory RMS deviation from the CPU baseline: below 0.05 %.

### Initial data (`TwoPunctureABE`)

| Path | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Original relax solver → Pardiso (final round) | 1229.7 s | ≈1.2 s | **≈1000×** |
| Original solver, OpenMP only | 548 s | 57 s | **9.6×** |
| mini V-cycle vs. Pardiso, 1 CPU core | 63.04 s | 18.80 s | **3.35×** |
| mini V-cycle vs. Pardiso, 16 CPU threads + 1× A100 | 5.73 s | 2.98 s | **1.92×** |

The first two rows compare against the original solver; the last two compare the two preconditioners on the same binary, five alternating rounds each. Times cover the full `TwoPunctureABE` run. See [tools/twopuncture/RESULTS.md](tools/twopuncture/RESULTS.md) for details.

![Representative output of the default binary-black-hole configuration](run-result.png)

*ADM angular-momentum conservation, ADM constraint evolution, and the puncture trajectories in 3D and in the orbital plane.*

## Key optimizations

### Evolution (`ABEGPU`)

- Shadow arrays mirror the AMR linked-list hierarchy in contiguous device memory, so the grid hierarchy is traversed without per-step deep copies.
- Ghost-zone extraction and packing run on the GPU and overlap with `MPI_Irecv`/`MPI_Isend`.
- Independent AMR blocks run on separate CUDA streams, with buffers recycled through a `cudaMallocAsync` pool.
- The monolithic RHS kernels are split into smaller kernels with explicit `__launch_bounds__` to avoid register spilling.

### Initial data (`TwoPunctureABE`)

- OpenMP parallelization with thread-local buffers and independent computational planes.
- MKL Pardiso direct-LU preconditioner, used in the final round.
- mini V-cycle AMG: one multigrid hierarchy is built once and reused across all Newton/BiCGSTAB iterations; 3.35× faster than Pardiso on one core.

All source changes are listed in [code_modification_readme.md](code_modification_readme.md).

## Requirements

| Component | Version |
| --- | --- |
| NVIDIA GPU | sm_80+, validated on 2× A100 PCIe 80 GB |
| CUDA Toolkit | 13.0.2 |
| C++ / Fortran | Intel oneAPI compilers 2025.3.2 (`icpx` / `ifx`) |
| MPI | Intel MPI 2021.17.2, or HPC-X / Open MPI for CUDA-aware MPI |
| Intel MKL | 2025.3.1 (optional, for Pardiso) |
| Python | 3.x with `numpy` and `matplotlib` |

The build scripts load a Spack toolchain and HPC-X tree, defaulting to `/home/jjsnam/{spack,hpcx}`; override with `AMSS_STACK_ROOT`, `SPACK_ROOT` and `HPCX_ROOT`. Spack specs are set at the top of `run.sh`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `AMSS_MPI_PROCS` | 1 | MPI rank count |
| `AMSS_HOSTS` / `AMSS_HOSTFILE` | — | multi-node runs |
| `AMSS_PLOT_WORKERS` | `min(32, ncpu)` | plotting workers |

## Quick start

```bash
git clone https://github.com/ZJUSCT/ASC26-AMSS-NCKU.git
cd ASC26-AMSS-NCKU

# Build + initial data + evolution + plots, using ./AMSS_NCKU_Input.py
# (the default GW150914 binary-black-hole case, MPI_processes = 1).
./run.sh cuda
```

On a single node the harness runs in a RAM disk (`/dev/shm`) and copies the results back to `AMSS-NCKU_result/<File_directory>/`:

```text
AMSS-NCKU_result/GW150914/
├── AMSS_NCKU_output/   # bssn_BH.dat, constraint/GW data, binary_output/
├── figure/             # post-processing plots
└── GW150914.log
```

To build without running:

```bash
./compile.sh cuda          # GPU + CUDA-aware MPI; installs into GW/AMSS_NCKU_output/
./compile.sh intel         # CPU path
./compile.sh cuda full     # clean rebuild
```

### Options

```bash
AMSS_MPI_PROCS=2 ./run.sh cuda               # two-GPU configuration used in the final round
AMSS_MPI_PROCS=4 ./run.sh cuda               # override the MPI rank count
./run.sh intel                               # CPU build of the same input
AMSS_HOSTS="gpu01:2,gpu02:2" ./run.sh cuda   # multi-node CUDA-aware MPI
```

### Competition mode

With the `AMSS-NCKU-Final-Documents/` bundle (per-case inputs and baselines) in the repository root, `run.sh` switches to competition mode:

```bash
cp -r /path/to/AMSS-NCKU-Final-Documents .
./run.sh cuda all                            # case1, case2, case3
```

Outputs go to `AMSS-NCKU_result/case<N>/`; the bundled `output-results.py` writes `AMSS-NCKU_result/summary_out.txt`, and `./package.sh <ASC_account> <university>` assembles the submission tree.

### Standalone initial-data solver

```bash
bash tools/twopuncture/build.sh
cd /path/to/case                             # directory containing TwoPunctureinput.par
/path/to/repo/build/twopuncture/mini/TwoPunctureABE \
    --preconditioner=mini --backend=cpu --spectral-backend=cpu
```

The build needs only `g++`, OpenMP, Python 3 and git; it reconstructs the reference solver from commit `b9e45a1` to build the residual oracle. CPU spectral / CUDA builds and the full flag set are documented in [tools/twopuncture/README.md](tools/twopuncture/README.md).

## Input configuration

`AMSS_NCKU_Input.py` sets the physics, numerics, grid layout and parallelization:

| Field | Default | Notes |
| --- | --- | --- |
| `File_directory` | `"GW150914"` | output directory; also the normal-mode case name |
| `MPI_processes` | 1 | MPI ranks |
| `GPU_Calculation` | `"yes"` | selects `ABEGPU` (GPU) over `ABE` (CPU) |
| `CPU_Part` / `GPU_Part` | `0.0` / `1.0` | CPU/GPU load split for domain decomposition |
| `Run_TwoPuncture` | `"yes"` | run initial data before evolution |
| `TwoPuncture_Preconditioner` | `"mini"` | `"mini"` (handwritten V-cycle) or `"relax"` |
| `TwoPuncture_Backend` | `"cpu"` | V-cycle backend: `"cpu"` or `"cuda"` |
| `TwoPuncture_Spectral_Backend` | `"cpu"` | spectral transforms: `"cpu"` or `"cuda"` |
| `Symmetry` | `"equatorial-symmetry"` | also `"octant-symmetry"`, `"no-symmetry"` |
| `Equation_Class` | `"BSSN"` | `"BSSN"`, `"BSSN-EScalar"`, `"BSSN-EM"`, `"Z4C"` |
| `Initial_Data_Method` | `"Ansorg-TwoPuncture"` | also `"Lousto-Analytical"`, `"Cao-Analytical"`, `"KerrSchild-Analytical"` |
| `Time_Evolution_Method` | `"runge-kutta-45"` | |
| `Finite_Diffenence_Method` | `"4th-order"` | `"2nd-order"` … `"8th-order"` |
| `grid_level` / `static_grid_level` | 9 / 5 | total / static AMR levels |
| `static_grid_number` / `moving_grid_number` | 96 / 48 | grid points per static / moving grid |
| `largest_box_xyz_max` | `[320, 320, 320]` | outer domain extent |
| `Final_Evolution_Time` | 1000.0 | |
| `Courant_Factor` / `Dissipation` | 0.5 / 0.15 | |
| `GW_L_max` / `GW_M_max` | 4 / 4 | ψ₄ mode decomposition |
| `puncture_data_set` | `"Manually"` | or `"Automatically-BBH"` |

Reference inputs for all supported formulations (GW150914, GW151226, GW170729, GW170814, BSSN, BSSN-EM, BSSN-EScalar, Z4C, Shell-Patch and three-body cases) are in [inputfile_example/](inputfile_example/).

## Repository layout

| Path | Contents |
| --- | --- |
| `AMSS_NCKU_source/` | C++/Fortran/CUDA sources: upstream CPU code plus the GPU port (31 `.cu`, 23 `.cuh`, GPU dispatch/driver `.C` files) |
| `AMSS_NCKU_Input.py` | physics, numerics and parallelization parameters |
| `AMSS_NCKU_Program.py` | driver: generates parfiles/macros, builds, runs initial data and evolution, post-processes |
| `compile.sh` | build-only entry point (`intel` or `cuda`, incremental or full) |
| `run.sh` | full harness: RAM-disk workspace, per-case build cache, single/multi-node, competition mode |
| `profile.sh` | profiling wrapper (NVIDIA Nsight Systems / Intel VTune) |
| `package.sh` | assembles the ASC26 submission tree from `AMSS-NCKU_result/` |
| `generate_*.py`, `setup.py`, `numerical_grid.py`, `makefile_and_run.py`, `tp_runtime_config.py` | input generation and build/run wrappers |
| `plot_xiaoqu.py`, `plot_GW_strain_amplitude_xiaoqu.py`, `plot_binary_data.py`, `derivative*.py` | waveform and trajectory post-processing |
| `check.py`, `check.sh`, `check_hy.py` | verification scripts |
| `tools/twopuncture/` | standalone initial-data solver, oracle/benchmark suite and evidence |
| `inputfile_example/` | reference inputs |

## Verification

The ASC26 acceptance criteria are a trajectory RMS below 1 % and a Hamiltonian-constraint maximum below 2 on the outermost grid level:

```bash
./check.sh -g <baseline_dir> -t AMSS-NCKU_result/GW150914
```

`check.sh` wraps `check.py` and can also run `check_hy.py`; `-g` points to a baseline output directory of the same case.

### Reproducibility

`TwoPunctureABE` parallel reductions are not order-deterministic: with `OMP_NUM_THREADS > 1`, repeated runs differ at the 1e-10 level and Newton may converge to a different, equally valid solution. Run the solver with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` if bit-identical initial data is needed.

### Initial-data oracle

`tools/twopuncture/` builds the upstream solver at commit `b9e45a1` plus a residual oracle for repeated benchmark rounds:

```bash
python3 tools/twopuncture/benchmark.py --exe <binary> --oracle <oracle> \
    --case <TwoPunctureinput.par> --output <dir> --threads 1 --cpus 0
```

## Documentation

| Document | Contents |
| --- | --- |
| [code_modification_readme.md](code_modification_readme.md) | full change log against the upstream tree: GPU kernels, dispatch points, MPI/communication design, build tooling, reproduction instructions |
| [tools/twopuncture/README.md](tools/twopuncture/README.md) | standalone mini V-cycle build, usage and test suite |
| [tools/twopuncture/RESULTS.md](tools/twopuncture/RESULTS.md) | benchmark methodology and measurements |
| [How to run AMSS-NCKU-Python in Ubuntu2204.pdf](How%20to%20run%20AMSS-NCKU-Python%20in%20Ubuntu2204.pdf) | upstream Python-interface tutorial |
| [AMSS-NCKU-Python Debug in Ubuntu2204.pdf](AMSS-NCKU-Python%20Debug%20in%20Ubuntu2204.pdf) | upstream debugging guide |

## Limitations

The GPU paths cover BSSN, BSSN-EM, BSSN-EScalar and Z4c evolution, Patch and Shell-Patch grids, prolongation/restriction, ghost exchange, constraints, ψ₄ extraction, surface integrals and Sommerfeld boundaries. Configurations outside the reference inputs in `inputfile_example/` have not been validated on GPU. All GPU arithmetic is FP64. The standalone initial-data solver does not always speed up on two GPUs.

## Authors

### Original AMSS-NCKU

- **Cao, Zhoujian** (Beijing Normal University; AMSS, CAS; HIAS, UCAS)
- **Yo, Hwei-Jang** (National Cheng Kung University)
- **Liu, Runqiu** (AMSS, CAS)
- **Du, Zhihui** (Tsinghua University)
- **Ji, Liwei** (Rochester Institute of Technology)
- **Zhao, Zhichao** (China Agricultural University)
- **Qiao, Chenkai** (Chongqing University of Technology)
- **Yu, Jui-Ping** (Former student)
- **Lin, Chun-Yu** (Former student)
- **Zuo, Yi** (Student)

### GPU-based AMSS-NCKU (Zhejiang University Supercomputing Team)

- **Tianyang Liu** [@jjsnam](https://github.com/jjsnam): lead developer; GPU-resident evolution pipeline, initial-data solver, build/run tooling and verification.
- **Yixun Hong** [@ForeverHYX](https://github.com/ForeverHYX): OpenMP parallelization of the initial-data solver.
- **Liheng Hu** [@ckyasb](https://github.com/ckyasb) and **Chen Xu** [@Sushidesu486](https://github.com/Sushidesu486): GPU porting of the remaining code paths (non-BSSN evolution).
- **Yu Huang** [@514InParadox](https://github.com/514InParadox): CPU AMSS-NCKU optimization at ZJUSCT; methodology guidance and resource support for this project.
- **Yixiao Xu** [@N0nsense1](https://github.com/N0nsense1): after ASC, contributed the linear-algorithm initial-data solver (mini V-cycle), most effective at low CPU parallelism.

### Acknowledgements

We thank the ZJUSCT team lead and team members, and our advisors, for their guidance and support during the optimization work. We also thank Chenkai Qiao (xiaoqu) and other upstream AMSS-NCKU authors for their recognition of this work.

AMSS-NCKU builds on code from the BAM and Cactus/AHFDirect projects.

## License

MIT License (see [LICENSE](LICENSE)). The upstream AMSS-NCKU repository keeps its own license (LGPL-2.1).
