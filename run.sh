#!/bin/bash
#
# Usage:  ./run.sh [intel|cuda]
#
# Heterogeneous-GPU weighted partition (optional, env-overridable):
#   AMSS_RANK_WEIGHTS="w0,w1,..."     per-rank weights (e.g. "1.5,1.0" for H100+A100)
#                                     priority: env > input.par > GPU hw probe > 1.0
#   AMSS_WEIGHTED_PARTITION=0/1       master switch (default 1)
#   AMSS_FORCE_1D=0/1                 force nxyz=(cpusize,1,1) along longest axis (default 1)
#
# These are exported to mpirun children via -x in makefile_and_run.py.

echo "Job start at $(date)"
echo "Node: $(hostname)"
echo "Process ID: $$"

# ================= 0. 参数解析 =================
BACKEND=${1:-intel}

# Re-export weighted-partition env so children (makefile_and_run.py → mpirun) see them.
[ -n "${AMSS_RANK_WEIGHTS:-}" ]       && export AMSS_RANK_WEIGHTS
[ -n "${AMSS_WEIGHTED_PARTITION:-}" ] && export AMSS_WEIGHTED_PARTITION
[ -n "${AMSS_FORCE_1D:-}" ]           && export AMSS_FORCE_1D
if [ -n "${AMSS_RANK_WEIGHTS:-}" ]; then
    echo -e "[\033[33m>>> Weighted partition env:\033[0m AMSS_RANK_WEIGHTS='${AMSS_RANK_WEIGHTS}' \
WEIGHTED_PARTITION='${AMSS_WEIGHTED_PARTITION:-default}' FORCE_1D='${AMSS_FORCE_1D:-default}']"
fi

AMSS_STACK_ROOT=${AMSS_STACK_ROOT:-/nfs/asc26/AMSS-NCKU}
SPACK_ROOT=${SPACK_ROOT:-${AMSS_STACK_ROOT}/spack}
HPCX_ROOT=${HPCX_ROOT:-${AMSS_STACK_ROOT}/hpcx-v2.26-gcc-doca_ofed-debian13-cuda13-x86_64}
AMSS_COMPILER_SPEC=${AMSS_COMPILER_SPEC:-intel-oneapi-compilers@2026.0.0}
AMSS_MPI_SPEC=${AMSS_MPI_SPEC:-intel-oneapi-mpi@2021.18.0}
AMSS_CUDA_SPEC=${AMSS_CUDA_SPEC:-cuda@13.0.2}
AMSS_PYTHON_VENV=${AMSS_PYTHON_VENV:-${AMSS_STACK_ROOT}/AMSS/.venv}
AMSS_CONDA_SH=${AMSS_CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}
AMSS_CONDA_ENV=${AMSS_CONDA_ENV:-base}

if [ "$BACKEND" == "cuda" ]; then
    export USE_CUDA_MPI=1
    echo -e "[\033[32m>>> Target Backend: CUDA MPI (HPC-X)\033[0m]"
else
    export USE_CUDA_MPI=0
    echo -e "[\033[34m>>> Target Backend: Intel MPI\033[0m]"
fi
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
        export MPI_DIR="${MPI_DIR:-$(spack location -i "${AMSS_MPI_SPEC}")/mpi/2021.18}"
        export I_MPI_FABRICS=shm
        export I_MPI_PIN_DOMAIN=core
        export I_MPI_DEBUG=0
        export I_MPI_HYDRA_BOOTSTRAP=fork
    fi
}

NFS_WORKDIR=$PWD
NEMP_WORKDIR="/dev/shm/$USER/amss_job_$$"

# Per-backend build cache on NFS (Intel and CUDA MPI use different compilers/flags)
if [ "$USE_CUDA_MPI" == "1" ]; then
    BUILD_CACHE="$NFS_WORKDIR/.build_cache_cuda"
else
    BUILD_CACHE="$NFS_WORKDIR/.build_cache_intel"
fi
export BUILD_CACHE

EVENT_NAME=$(grep -P '^\s*File_directory\s*=' AMSS_NCKU_Input.py | sed "s/.*['\"]\\([^'\"]*\\)['\"].*/\\1/")
echo "Event: $EVENT_NAME (from AMSS_NCKU_Input.py)"

echo "Cleaning old output in NFS..."
rm -rf "$NFS_WORKDIR/$EVENT_NAME"

echo "Creating RAM disk workspace at: $NEMP_WORKDIR"
mkdir -p "$NEMP_WORKDIR"

echo "Copying required source files to RAM disk..."
cp "$NFS_WORKDIR"/*.py "$NEMP_WORKDIR/"
cp -a "$NFS_WORKDIR/AMSS_NCKU_source" "$NEMP_WORKDIR/"

# Restore build cache from NFS for incremental compilation
if [ -d "$BUILD_CACHE" ]; then
    echo "Restoring build cache from NFS for incremental compilation..."
    mkdir -p "$NEMP_WORKDIR/AMSS_NCKU_source_copy"
    rsync -a "$BUILD_CACHE/" "$NEMP_WORKDIR/AMSS_NCKU_source_copy/"
else
    echo "No build cache found. Full compilation required."
fi

cleanup() {
    echo "Caught exit signal or job finished. Performing final data sync..."
    trap '' EXIT INT TERM

    if [ -d "$NEMP_WORKDIR/$EVENT_NAME" ]; then
        rsync -a --update "$NEMP_WORKDIR/$EVENT_NAME/" "$NFS_WORKDIR/$EVENT_NAME/"
        echo "Successfully synced $EVENT_NAME to NFS."
    else
        echo -e "[\033[31mWarning: $EVENT_NAME directory not found in RAM disk. Did the program fail early?\033[0m]"
    fi

    # Save build artifacts to NFS cache
    if [ -d "$NEMP_WORKDIR/AMSS_NCKU_source_copy" ]; then
        mkdir -p "$BUILD_CACHE"
        rsync -a --update "$NEMP_WORKDIR/AMSS_NCKU_source_copy/" "$BUILD_CACHE/"
        echo "Build cache synced to NFS."
    fi

    rm -rf "$NEMP_WORKDIR"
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
export OMP_NUM_THREADS=52
export OMP_PROC_BIND=true
export OMP_PLACES=cores

cd "$NEMP_WORKDIR" || exit

echo "Starting full AMSS Python pipeline in RAM disk..."
python -u AMSS_NCKU_Program.py
