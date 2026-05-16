#!/bin/bash

echo "Job start at $(date)"
echo "Node: $(hostname)"
echo "Process ID: $$"

# ================= 0. 参数解析 =================
BACKEND=${1:-intel}

AMSS_STACK_ROOT=${AMSS_STACK_ROOT:-/nfs/asc26/AMSS-NCKU}
SPACK_ROOT=${SPACK_ROOT:-${AMSS_STACK_ROOT}/spack}
HPCX_ROOT=${HPCX_ROOT:-${AMSS_STACK_ROOT}/hpcx-v2.26-gcc-doca_ofed-debian13-cuda13-x86_64}
AMSS_COMPILER_SPEC=${AMSS_COMPILER_SPEC:-intel-oneapi-compilers@2026.0.0}
AMSS_MPI_SPEC=${AMSS_MPI_SPEC:-intel-oneapi-mpi@2021.18.0}
AMSS_CUDA_SPEC=${AMSS_CUDA_SPEC:-cuda@13.0.2}
AMSS_PYTHON_VENV=${AMSS_PYTHON_VENV:-${AMSS_STACK_ROOT}/AMSS/.venv}

if [ "$BACKEND" == "cuda" ]; then
    export USE_CUDA_MPI=1
    echo -e "[\033[32m>>> Target Backend: CUDA MPI (HPC-X)\033[0m]"
else
    export USE_CUDA_MPI=0
    echo -e "[\033[34m>>> Target Backend: Intel MPI\033[0m]"
fi
# ===============================================

load_python_env() {
    if [ -f "${AMSS_PYTHON_VENV}/bin/activate" ]; then
        source "${AMSS_PYTHON_VENV}/bin/activate"
    elif [ -n "${AMSS_CONDA_SH:-}" ] && [ -f "${AMSS_CONDA_SH}" ]; then
        source "${AMSS_CONDA_SH}"
        conda activate "${AMSS_CONDA_ENV:-AMSS}"
    else
        echo "Warning: Python virtualenv/Conda setup not found; using current python."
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
        export UCX_TLS="${UCX_TLS:-self,shm,cuda_copy}"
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
