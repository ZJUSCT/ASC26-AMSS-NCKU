#!/bin/bash
#
# Usage:  ./run.sh [intel|cuda] [case1|case2|case3|all]
#
# Two modes, auto-detected:
#   * Competition mode — when AMSS-NCKU-Final-Documents/ is present: runs the
#     bundled per-case inputs and compares against baselines.
#   * Normal mode      — when that bundle is absent: runs the repo-root
#     AMSS_NCKU_Input.py directly (like the pre-merge main branch). The case
#     argument is ignored and no baseline comparison is done.
#
# Environment overrides:
#   AMSS_MPI_PROCS=N      Override MPI_processes in the case input file.
#                         (Default: 1 = single A100 on host m701.
#                          Only permitted input mod per ASC26 rules.)
#   AMSS_RANK_WEIGHTS, AMSS_WEIGHTED_PARTITION, AMSS_FORCE_1D
#                         Heterogeneous-GPU weighted partition (opt-in).
#   AMSS_PLOT_WORKERS=N   Parallel post-simulation plotting workers.
#                         (Default: min(32, cpu_count); set 1 to serialize.)
#
# Multi-node CUDA-MPI:
#   AMSS_HOSTFILE=/path   OpenMPI-format hostfile ("host slots=N" per line).
#                         Triggers multi-node mode: workspace moves to NFS
#                         (shared across ranks), AMSS_MPI_PROCS is auto-derived
#                         from total slots, and makefile_and_run.py emits the
#                         full --hostfile/--prefix/--wdir/-x mpirun command.
#   AMSS_HOSTS=h1:n1,h2:n2[,h3:n3...]
#                         Convenience: run.sh writes a hostfile from this and
#                         sets AMSS_HOSTFILE for you. Example:
#                           AMSS_HOSTS="a800:2,a801:2,a803:2" ./run.sh cuda all
#
# Behavior:
#   - Reads AMSS-NCKU-Final-Documents/AMSS_NCKU_Input.py-case<N> as the
#     source-of-truth for each case; the only patches applied are
#     (a) MPI_processes (when AMSS_MPI_PROCS is set) and
#     (b) GPU_Calculation -> "yes"  (treated as a parallelization parameter
#         per user decision 2026-05-19; document in code_modification_readme).
#   - Keeps the local AMSS_NCKU_Program.py (which contains the incremental
#     build-cache optimization). Final-Documents' version is NOT copied over.
#     This modification must also be documented in code_modification_readme.
#   - Per-case output lands in AMSS-NCKU_result/case<N>/{AMSS_NCKU_output, figure, case<N>.log}.
#   - After all requested cases finish, output-results.py runs from the NFS
#     workdir (its hard-coded relative paths require it) and writes
#     AMSS-NCKU_result/summary_out.txt.

echo "Job start at $(date)"
echo "Node: $(hostname)"
echo "Process ID: $$"

# ================= 0. Args =================
BACKEND=${1:-intel}
CASE_ARG=${2:-}

NFS_WORKDIR=$PWD
FINAL_DOCS="$NFS_WORKDIR/AMSS-NCKU-Final-Documents"
RESULT_DIR="$NFS_WORKDIR/AMSS-NCKU_result"

# Mode detection. Competition mode needs the AMSS-NCKU-Final-Documents bundle
# (per-case inputs + baselines). Without it, fall back to "normal mode": run the
# repo-root AMSS_NCKU_Input.py directly, as the pre-merge main branch's run.sh did.
if [ -d "$FINAL_DOCS" ]; then
    COMPETITION_MODE=1
    CASE=${CASE_ARG:-case1}
    case "$CASE" in
        case1|case2|case3) CASES=("$CASE");;
        all)               CASES=(case1 case2 case3);;
        *)
            echo "Usage: $0 [intel|cuda] [case1|case2|case3|all]"
            exit 1
            ;;
    esac
else
    COMPETITION_MODE=0
    if [ -n "$CASE_ARG" ]; then
        echo "Note: AMSS-NCKU-Final-Documents/ absent; ignoring case arg '$CASE_ARG' (normal mode)."
    fi
    if [ ! -f "$NFS_WORKDIR/AMSS_NCKU_Input.py" ]; then
        echo "Error: neither AMSS-NCKU-Final-Documents/ nor AMSS_NCKU_Input.py is present."
        exit 1
    fi
    # Normal-mode "case name" = File_directory in the repo-root input file, so the
    # output directory Program.py creates matches what run_one_case looks for.
    NORMAL_CASE=$(grep -P '^\s*File_directory\s*=' "$NFS_WORKDIR/AMSS_NCKU_Input.py" \
                  | head -1 | sed "s/.*['\"]\\([^'\"]*\\)['\"].*/\\1/")
    [ -z "$NORMAL_CASE" ] && NORMAL_CASE="AMSS_NCKU_run"
    CASES=("$NORMAL_CASE")
    echo -e "[\033[33m>>> AMSS-NCKU-Final-Documents/ not found -> NORMAL MODE\033[0m]"
    echo -e "[\033[33m>>> Driving repo-root AMSS_NCKU_Input.py (File_directory='${NORMAL_CASE}')\033[0m]"
fi

# Re-export weighted-partition env so children (makefile_and_run.py → mpirun) see them.
[ -n "${AMSS_RANK_WEIGHTS:-}" ]       && export AMSS_RANK_WEIGHTS
[ -n "${AMSS_WEIGHTED_PARTITION:-}" ] && export AMSS_WEIGHTED_PARTITION
[ -n "${AMSS_FORCE_1D:-}" ]           && export AMSS_FORCE_1D
if [ -n "${AMSS_RANK_WEIGHTS:-}" ]; then
    echo -e "[\033[33m>>> Weighted partition env:\033[0m AMSS_RANK_WEIGHTS='${AMSS_RANK_WEIGHTS}' \
WEIGHTED_PARTITION='${AMSS_WEIGHTED_PARTITION:-default}' FORCE_1D='${AMSS_FORCE_1D:-default}']"
fi

# --- Environment retargeted to host m701.clusters.zjusct.io (single A100) ---
AMSS_STACK_ROOT=${AMSS_STACK_ROOT:-/home/jjsnam}
SPACK_ROOT=${SPACK_ROOT:-${AMSS_STACK_ROOT}/spack}
HPCX_ROOT=${HPCX_ROOT:-${AMSS_STACK_ROOT}/hpcx}
AMSS_COMPILER_SPEC=${AMSS_COMPILER_SPEC:-intel-oneapi-compilers@2025.3.2}
AMSS_MPI_SPEC=${AMSS_MPI_SPEC:-intel-oneapi-mpi@2021.17.2}
AMSS_CUDA_SPEC=${AMSS_CUDA_SPEC:-cuda@13.0.2}
AMSS_MKL_SPEC=${AMSS_MKL_SPEC:-intel-oneapi-mkl@2025.3.1}
AMSS_PYTHON_VENV=${AMSS_PYTHON_VENV:-${AMSS_STACK_ROOT}/AMSS/.venv}
AMSS_CONDA_SH=${AMSS_CONDA_SH:-/home/jjsnam/anaconda3/etc/profile.d/conda.sh}
AMSS_CONDA_ENV=${AMSS_CONDA_ENV:-AMSS}
# makefile.inc defaults ARCHFLAGS to AMD znver5 (competition box). On every
# other host (incl. this Intel Xeon Sapphire Rapids), znver5 produces a
# different FP order vs the golden baseline (which was compiled with NO
# -march). We default to empty here for bit-identical reproduction; set
# AMSS_ARCHFLAGS=-march=native (or -march=znver5) to opt into host tuning.
AMSS_ARCHFLAGS=${AMSS_ARCHFLAGS-}

if [ "$BACKEND" == "cuda" ]; then
    export USE_CUDA_MPI=1
    echo -e "[\033[32m>>> Target Backend: CUDA MPI (HPC-X)\033[0m]"
else
    export USE_CUDA_MPI=0
    echo -e "[\033[34m>>> Target Backend: Intel MPI\033[0m]"
fi
echo -e "[\033[36m>>> Cases: ${CASES[*]}\033[0m]"
# ===============================================

load_python_env() {
    if [ -f "${AMSS_CONDA_SH}" ]; then
        source "${AMSS_CONDA_SH}"
        conda activate "${AMSS_CONDA_ENV}"
        echo "Activated conda env: ${AMSS_CONDA_ENV} ($(which python))"
    elif [ -f "${AMSS_PYTHON_VENV}/bin/activate" ]; then
        source "${AMSS_PYTHON_VENV}/bin/activate"
    else
        echo "Warning: Conda/Python virtualenv setup not found; using current python."
    fi
}

load_base_env() {
    if [ ! -f "${SPACK_ROOT}/share/spack/setup-env.sh" ]; then
        echo "Error: Spack setup not found: ${SPACK_ROOT}/share/spack/setup-env.sh"
        exit 1
    fi

    . "${SPACK_ROOT}/share/spack/setup-env.sh"
    spack load "${AMSS_COMPILER_SPEC}" || exit 1
    spack load "${AMSS_CUDA_SPEC}" || exit 1

    export CUDA_DIR="${CUDA_DIR:-$(spack location -i "${AMSS_CUDA_SPEC}")}"
    export CUDA_HOME="${CUDA_DIR}"

    CUDA_LIB_DIR="${CUDA_DIR}/targets/x86_64-linux/lib"
    if [ ! -d "${CUDA_LIB_DIR}" ]; then
        CUDA_LIB_DIR="${CUDA_DIR}/lib64"
    fi
    export LD_LIBRARY_PATH="${CUDA_LIB_DIR}:${LD_LIBRARY_PATH:-}"

    # MKL is optional: only used by TwoPunctureABE's Pardiso preconditioner.
    if MKL_LOC=$(spack location -i "${AMSS_MKL_SPEC}" 2>/dev/null); then
        export MKL_DIR="${MKL_DIR:-${MKL_LOC}}"
        MKL_LIB_DIR="${MKL_DIR}/mkl/latest/lib/intel64"
        [ ! -d "${MKL_LIB_DIR}" ] && MKL_LIB_DIR="${MKL_DIR}/mkl/latest/lib"
        export LD_LIBRARY_PATH="${MKL_LIB_DIR}:${LD_LIBRARY_PATH}"
        echo "  MKL_DIR=${MKL_DIR}"
    fi

    # Override makefile.inc's AMD znver5 default for this Intel host. make's
    # `ARCHFLAGS ?=` honors the environment unless overridden on the cmdline.
    export ARCHFLAGS="${AMSS_ARCHFLAGS}"
}

setup_mpi_backend() {
    if [ "$USE_CUDA_MPI" == "1" ]; then
        if [ ! -f "${HPCX_ROOT}/hpcx-init.sh" ]; then
            echo "Error: HPC-X init script not found: ${HPCX_ROOT}/hpcx-init.sh"
            exit 1
        fi
        source "${HPCX_ROOT}/hpcx-init.sh"
        hpcx_load

        export MPI_DIR="${MPI_DIR:-${HPCX_ROOT}/ompi4}"
        export OMPI_CXX=icpx
        export OMPI_CC=icx
        export OMPI_FC=ifx
        export OMPI_MCA_opal_cuda_support=1
        export UCX_LOG_LEVEL=error

        # Single-node CUDA path. cuda_ipc gives direct GPU→GPU PCIe P2P copy
        # when the hardware supports it. When P2P is "NS" — e.g., mixed-arch
        # H100+A100 on a800 — UCX still selects cuda_ipc but the driver
        # host-bounces every transfer with a shared lock, costing ~0.5s/step
        # (measured 15.9s vs 5.8s on a 20-step bench). So probe and only
        # include cuda_ipc when at least one GPU pair reports OK.
        CUDA_IPC_TLS="self,shm,cuda_ipc,cuda_copy"
        CUDA_NOIPC_TLS="self,shm,cuda_copy"
        if [ -z "${AMSS_NO_IPC:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
            if nvidia-smi topo -p2p r 2>/dev/null \
                | awk '/^ ?GPU[0-9]+/ {for(i=2;i<=NF;i++) if($i=="OK"){found=1; exit}} END{exit !found}'; then
                export UCX_TLS="${UCX_TLS:-$CUDA_IPC_TLS}"
            else
                echo "  P2P unavailable on $(hostname) (no OK pair); disabling cuda_ipc TLS"
                export UCX_TLS="${UCX_TLS:-$CUDA_NOIPC_TLS}"
            fi
        else
            export UCX_TLS="${UCX_TLS:-$CUDA_NOIPC_TLS}"
        fi
    else
        spack load "${AMSS_MPI_SPEC}" || exit 1
        export MPI_DIR="${MPI_DIR:-$(spack location -i "${AMSS_MPI_SPEC}")/mpi/latest}"
        export I_MPI_FABRICS=shm
        export I_MPI_PIN_DOMAIN=core
        export I_MPI_DEBUG=0
        export I_MPI_HYDRA_BOOTSTRAP=fork
    fi
}

# (NFS_WORKDIR / FINAL_DOCS / RESULT_DIR / mode are resolved in section 0 above.)

# ----- Multi-node hostfile resolution -----
# Generate a hostfile from AMSS_HOSTS (convenience), or honor AMSS_HOSTFILE
# directly. If neither is set, run single-node from /dev/shm.
HOSTFILE_AUTOGEN=""
if [ -z "${AMSS_HOSTFILE:-}" ] && [ -n "${AMSS_HOSTS:-}" ]; then
    AMSS_HOSTFILE="$NFS_WORKDIR/.amss_hostfile_$$"
    : > "$AMSS_HOSTFILE"
    IFS=',' read -ra _H_ENTRIES <<< "$AMSS_HOSTS"
    for _ent in "${_H_ENTRIES[@]}"; do
        _h="${_ent%%:*}"
        _s="${_ent##*:}"
        # If no ":n" suffix, default to 1 slot.
        [ "$_h" = "$_s" ] && _s=1
        printf '%s slots=%s\n' "$_h" "$_s" >> "$AMSS_HOSTFILE"
    done
    HOSTFILE_AUTOGEN="$AMSS_HOSTFILE"
    echo -e "[\033[33m>>> Auto-generated hostfile:\033[0m $AMSS_HOSTFILE"
    cat "$AMSS_HOSTFILE" | sed 's/^/    /'
fi

if [ -n "${AMSS_HOSTFILE:-}" ] && [ -f "$AMSS_HOSTFILE" ]; then
    export AMSS_HOSTFILE
    MULTINODE=1
    # Total ranks = sum of slots= in hostfile (OpenMPI 'host slots=N' format).
    # Falls back to 'host:N' (Intel format). Bare 'host' counts as 1.
    AMSS_MPI_PROCS=$(awk '
        /^[[:space:]]*#/ || NF==0 { next }
        {
            n = 0
            if ($0 ~ /slots=[0-9]+/) {
                s = $0; sub(/.*slots=/, "", s); sub(/[^0-9].*/, "", s); n = s + 0
            } else if ($0 ~ /:[0-9]+$/) {
                s = $0; sub(/.*:/, "", s); n = s + 0
            } else {
                n = 1
            }
            sum += n
        }
        END { print sum+0 }
    ' "$AMSS_HOSTFILE")
    export AMSS_MPI_PROCS
    # Workspace must be visible to every host → NFS, not /dev/shm.
    NEMP_WORKDIR="$NFS_WORKDIR/.amss_runspace_$$"
    echo -e "[\033[33m>>> Multi-node CUDA-MPI:\033[0m hostfile=$AMSS_HOSTFILE  total ranks=$AMSS_MPI_PROCS  workspace=$NEMP_WORKDIR"
else
    MULTINODE=0
    NEMP_WORKDIR="/dev/shm/$USER/amss_job_$$"
fi
export MULTINODE

if [ "$COMPETITION_MODE" = "1" ]; then
    for c in "${CASES[@]}"; do
        if [ ! -f "$FINAL_DOCS/AMSS_NCKU_Input.py-${c}" ]; then
            echo "Error: $FINAL_DOCS/AMSS_NCKU_Input.py-${c} not found"
            exit 1
        fi
    done
fi

# Per-backend, per-case build cache on NFS. macrodef.fh differs across cases
# (ghost_width depends on Finite_Diffenence_Method), so case1↔case2↔case3 each
# get their own .o tree. Sibling bootstrap (see prep_build_cache_for_case) lets
# a missing cache seed from any existing one so make only rebuilds the deltas.
if [ "$USE_CUDA_MPI" == "1" ]; then
    BACKEND_TAG="cuda"
else
    BACKEND_TAG="intel"
fi
BUILD_CACHE_PREFIX="$NFS_WORKDIR/.build_cache_${BACKEND_TAG}"
export BUILD_CACHE_PREFIX

if [ "$MULTINODE" = "1" ]; then
    echo "Creating NFS workspace (multi-node, shared) at: $NEMP_WORKDIR"
else
    echo "Creating RAM-disk workspace (single-node) at: $NEMP_WORKDIR"
fi
mkdir -p "$NEMP_WORKDIR"
mkdir -p "$RESULT_DIR"

echo "Copying required source files to workspace..."
cp "$NFS_WORKDIR"/*.py "$NEMP_WORKDIR/"
rsync -a --no-perms --no-owner --no-group "$NFS_WORKDIR/AMSS_NCKU_source" "$NEMP_WORKDIR/"

# Symlink Final-Documents into NEMP so the case input lookup also works there.
if [ "$COMPETITION_MODE" = "1" ]; then
    ln -sfn "$FINAL_DOCS" "$NEMP_WORKDIR/AMSS-NCKU-Final-Documents"
fi

# (Build cache restore is now per-case; see prep_build_cache_for_case.)

CURRENT_CASE=""

cleanup() {
    echo "Caught exit signal or job finished. Performing final data sync..."
    trap '' EXIT INT TERM

    # Emergency sync: any case dir left in NEMP that the normal flow didn't ship.
    for cname in "${CASES[@]}"; do
        d="$NEMP_WORKDIR/${cname}"
        [ -d "$d" ] || continue
        target="$RESULT_DIR/${cname}"
        mkdir -p "$target"
        [ -d "$d/AMSS_NCKU_output" ] && rsync -a --update "$d/AMSS_NCKU_output/" "$target/AMSS_NCKU_output/"
        [ -d "$d/figure" ]           && rsync -a --update "$d/figure/"           "$target/figure/"
        [ -f "$NEMP_WORKDIR/${cname}.log" ] && cp "$NEMP_WORKDIR/${cname}.log" "$target/${cname}.log"
    done

    # Safety net: save the in-flight case's build cache if we were interrupted mid-run.
    if [ -n "$CURRENT_CASE" ] && [ -d "$NEMP_WORKDIR/AMSS_NCKU_source_copy" ]; then
        cache="${BUILD_CACHE_PREFIX}_${CURRENT_CASE}"
        mkdir -p "$cache"
        rsync -a --update "$NEMP_WORKDIR/AMSS_NCKU_source_copy/" "$cache/"
        echo "Build cache (mid-flight, ${CURRENT_CASE}) synced to NFS."
    fi

    rm -rf "$NEMP_WORKDIR"
    # Drop the run-scoped auto-generated hostfile (if we made one).
    if [ -n "${HOSTFILE_AUTOGEN:-}" ] && [ -f "$HOSTFILE_AUTOGEN" ]; then
        rm -f "$HOSTFILE_AUTOGEN"
    fi
    echo "Job exit at $(date)"
}

trap cleanup EXIT INT TERM

# ================= 1. Environment Loading =================
load_base_env
load_python_env

# ================= 2. MPI Branching =================
setup_mpi_backend
# ====================================================

ulimit -s unlimited
# Host has 48 physical cores (2x24 Xeon Gold 5418Y).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-48}
export OMP_PROC_BIND=true
export OMP_PLACES=cores

# Headless matplotlib so ProcessPoolExecutor workers don't try to open a display.
export MPLBACKEND=Agg
# Plot workers env — Program.py / plot_xiaoqu.py honor this.
export AMSS_PLOT_WORKERS=${AMSS_PLOT_WORKERS:-$(python3 -c "import os; print(min(32, os.cpu_count() or 1))")}
echo -e "[\033[36m>>> Plot workers: ${AMSS_PLOT_WORKERS} (AMSS_PLOT_WORKERS env)\033[0m]"

prep_build_cache_for_case() {
    case_name="$1"
    cache="${BUILD_CACHE_PREFIX}_${case_name}"
    src_dst="$NEMP_WORKDIR/AMSS_NCKU_source_copy"

    # Always start the case with a clean source_copy tree (avoid cross-case .o contamination).
    rm -rf "$src_dst"

    if [ -d "$cache" ]; then
        echo "  Restoring build cache for ${case_name} from $(basename "$cache")"
        mkdir -p "$src_dst"
        rsync -a "$cache/" "$src_dst/"
        return
    fi

    # Sibling bootstrap: seed from any existing per-case cache so make only
    # rebuilds the .o that depend on the (possibly) changed macrodef.fh.
    for sibling in "${BUILD_CACHE_PREFIX}"_case*; do
        [ -d "$sibling" ] || continue
        echo "  Bootstrapping ${case_name} build cache from $(basename "$sibling")"
        mkdir -p "$src_dst"
        rsync -a "$sibling/" "$src_dst/"
        return
    done

    echo "  No build cache available for ${case_name}; full compile."
}

save_build_cache_for_case() {
    case_name="$1"
    cache="${BUILD_CACHE_PREFIX}_${case_name}"
    src_dst="$NEMP_WORKDIR/AMSS_NCKU_source_copy"
    if [ -d "$src_dst" ]; then
        mkdir -p "$cache"
        rsync -a --update "$src_dst/" "$cache/"
        echo "  Saved build cache for ${case_name} → $(basename "$cache")"
    fi
}

prepare_case_input() {
    case_name="$1"
    if [ "$COMPETITION_MODE" = "1" ]; then
        src="$FINAL_DOCS/AMSS_NCKU_Input.py-${case_name}"
    else
        src="$NFS_WORKDIR/AMSS_NCKU_Input.py"
    fi
    dst="$NEMP_WORKDIR/AMSS_NCKU_Input.py"
    cp "$src" "$dst"

    # Permitted modification (1): MPI_processes.
    #   Competition mode: default 1 (ASC26 rules for host m701); AMSS_MPI_PROCS overrides.
    #   Normal mode:      respect the user's Input.py; only override if AMSS_MPI_PROCS is set.
    if [ "$COMPETITION_MODE" = "1" ]; then
        mpi_procs=${AMSS_MPI_PROCS:-1}
        sed -i -E "s/^([[:space:]]*MPI_processes[[:space:]]*=[[:space:]]*)[0-9]+/\1${mpi_procs}/" "$dst"
    elif [ -n "${AMSS_MPI_PROCS:-}" ]; then
        sed -i -E "s/^([[:space:]]*MPI_processes[[:space:]]*=[[:space:]]*)[0-9]+/\1${AMSS_MPI_PROCS}/" "$dst"
    fi
    # Permitted modification (2): GPU_Calculation -> yes (parallelization parameter).
    sed -i -E 's/^([[:space:]]*GPU_Calculation[[:space:]]*=[[:space:]]*)"no"/\1"yes"/' "$dst"

    eff_mpi=$(grep -E '^[[:space:]]*MPI_processes' "$dst" | head -1 | sed 's/[[:space:]]*##.*//')
    eff_gpu=$(grep -E '^[[:space:]]*GPU_Calculation' "$dst" | head -1 | sed 's/[[:space:]]*##.*//')
    echo "  Input ready: $eff_mpi | $eff_gpu"
}

run_one_case() {
    case_name="$1"
    echo -e "\n[\033[35m========== Running ${case_name} ==========\033[0m]"

    CURRENT_CASE="$case_name"
    prepare_case_input  "$case_name"
    prep_build_cache_for_case "$case_name"

    # Program.py refuses or prompts when File_directory exists; keep it fresh.
    rm -rf "${NEMP_WORKDIR:?}/${case_name}"
    # Also clear stale submission directory so we don't mix runs.
    rm -rf "${RESULT_DIR:?}/${case_name}"

    logfile="$NEMP_WORKDIR/${case_name}.log"

    pushd "$NEMP_WORKDIR" > /dev/null
    # `tee` so the run also streams to the terminal.
    python -u AMSS_NCKU_Program.py 2>&1 | tee "$logfile"
    rc=${PIPESTATUS[0]}
    popd > /dev/null

    if [ "$rc" != "0" ]; then
        echo -e "[\033[31m>>> ${case_name} exited with $rc\033[0m]"
    fi

    # Save updated .o tree to this case's NFS cache before the next case mutates it.
    save_build_cache_for_case "$case_name"
    CURRENT_CASE=""

    case_result="$RESULT_DIR/${case_name}"
    mkdir -p "$case_result"
    if [ -d "$NEMP_WORKDIR/${case_name}/AMSS_NCKU_output" ]; then
        rsync -a "$NEMP_WORKDIR/${case_name}/AMSS_NCKU_output/" "$case_result/AMSS_NCKU_output/"
    else
        echo -e "[\033[31mWarning: $NEMP_WORKDIR/${case_name}/AMSS_NCKU_output not found\033[0m]"
    fi
    if [ -d "$NEMP_WORKDIR/${case_name}/figure" ]; then
        rsync -a "$NEMP_WORKDIR/${case_name}/figure/" "$case_result/figure/"
    fi
    cp "$logfile" "$case_result/${case_name}.log"
    echo "Synced ${case_name} → ${case_result}"
}

for c in "${CASES[@]}"; do
    run_one_case "$c"
done

# Post-processing: output-results.py compares against the Final-Documents
# baselines, so it only runs in competition mode. It uses relative paths
#   ./case<N>/AMSS_NCKU_output/...
#   ./AMSS-NCKU-Final-Documents/baseline/case<N>/...
# so we cwd into NFS_WORKDIR and symlink case<N> → AMSS-NCKU_result/case<N>.
if [ "$COMPETITION_MODE" = "1" ] && [ -f "$FINAL_DOCS/output-results.py" ]; then
    echo -e "\n[\033[36m>>> Running output-results.py\033[0m]"
    pushd "$NFS_WORKDIR" > /dev/null
    for c in "${CASES[@]}"; do
        ln -sfn "AMSS-NCKU_result/${c}" "${c}"
    done
    python3 "$FINAL_DOCS/output-results.py" 2>&1 | tee "$RESULT_DIR/summary_out.txt"
    popd > /dev/null
else
    echo -e "\n[\033[36m>>> Normal mode: skipping baseline comparison (output-results.py).\033[0m]"
    echo -e "[\033[36m>>> Results are in: $RESULT_DIR/${CASES[0]}\033[0m]"
fi
