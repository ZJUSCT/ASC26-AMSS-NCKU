#!/bin/bash

echo "Job start at $(date)"
echo "Node: $(hostname)"
echo "Process ID: $$"

# ================= 0. 参数解析 =================
# 接受命令行参数 (如 ./run.sh cuda)，默认值为 intel
BACKEND="intel"
USE_NVSHMEM=0
POSITIONAL_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --nvshmem)
            USE_NVSHMEM=1
            ;;
        -*)
            echo "Error: Unknown option '$arg'"
            echo "Usage: $0 [intel|cuda] [--nvshmem]"
            exit 1
            ;;
        *)
            POSITIONAL_ARGS+=("$arg")
            ;;
    esac
done

if [ ${#POSITIONAL_ARGS[@]} -ge 1 ]; then
    BACKEND="${POSITIONAL_ARGS[0]}"
fi
if [ ${#POSITIONAL_ARGS[@]} -gt 1 ]; then
    echo "Error: Too many positional arguments."
    echo "Usage: $0 [intel|cuda] [--nvshmem]"
    exit 1
fi

case "$BACKEND" in
    intel|cuda) ;;
    *)
        echo "Error: BACKEND must be 'intel' or 'cuda' (got '$BACKEND')."
        exit 1
        ;;
esac

if [ "$USE_NVSHMEM" == "1" ] && [ "$BACKEND" != "cuda" ]; then
    echo "Error: --nvshmem requires BACKEND=cuda. Intel MPI cannot use NVSHMEM."
    exit 1
fi

if [ "$USE_NVSHMEM" == "1" ]; then
    COMM_BACKEND="nvshmem"
else
    COMM_BACKEND="mpi"
fi

if [ "$BACKEND" == "cuda" ]; then
    export USE_CUDA_MPI=1
    if [ "$USE_NVSHMEM" == "1" ]; then
        echo -e "[\033[32m>>> Target Backend: CUDA MPI (HPC-X) + NVSHMEM\033[0m]"
    else
        echo -e "[\033[32m>>> Target Backend: CUDA MPI (HPC-X)\033[0m]"
    fi
else
    export USE_CUDA_MPI=0
    echo -e "[\033[34m>>> Target Backend: Intel MPI\033[0m]"
fi
export USE_NVSHMEM
# ===============================================

NFS_WORKDIR=$PWD
mkdir -p "$NFS_WORKDIR/GW"
echo "$COMM_BACKEND" > "$NFS_WORKDIR/GW/.comm_backend"
NEMP_WORKDIR="/dev/shm/$USER/amss_job_$$"

# Per-backend build cache on NFS (Intel, CUDA MPI, and NVSHMEM use different compilers/flags)
if [ "$USE_NVSHMEM" == "1" ]; then
    BUILD_CACHE="$NFS_WORKDIR/.build_cache_cuda_nvshmem"
elif [ "$USE_CUDA_MPI" == "1" ]; then
    BUILD_CACHE="$NFS_WORKDIR/.build_cache_cuda"
else
    BUILD_CACHE="$NFS_WORKDIR/.build_cache_intel"
fi
export BUILD_CACHE

EVENT_NAME=$(grep -P '^\s*File_directory\s*=' AMSS_NCKU_Input.py | sed "s/.*['\"]\\([^'\"]*\\)['\"].*/\\1/")
echo "Event: $EVENT_NAME (from AMSS_NCKU_Input.py)"

echo "Cleaning old output in NFS..."
rm -rf $NFS_WORKDIR/$EVENT_NAME

echo "Creating RAM disk workspace at: $NEMP_WORKDIR"
mkdir -p $NEMP_WORKDIR

echo "Copying required source files to RAM disk..."
cp $NFS_WORKDIR/*.py $NEMP_WORKDIR/
cp -a $NFS_WORKDIR/AMSS_NCKU_source $NEMP_WORKDIR/

# Restore build cache from NFS for incremental compilation
if [ -d "$BUILD_CACHE" ]; then
    echo "Restoring build cache from NFS for incremental compilation..."
    mkdir -p $NEMP_WORKDIR/AMSS_NCKU_source_copy
    rsync -a $BUILD_CACHE/ $NEMP_WORKDIR/AMSS_NCKU_source_copy/
else
    echo "No build cache found. Full compilation required."
fi

cleanup() {
    echo "Caught exit signal or job finished. Performing final data sync..."
    trap '' EXIT INT TERM

    if [ -d "$NEMP_WORKDIR/$EVENT_NAME" ]; then
        rsync -a --update $NEMP_WORKDIR/$EVENT_NAME/ $NFS_WORKDIR/$EVENT_NAME/
        echo "Successfully synced $EVENT_NAME to NFS."
    else
        echo -e "[\033[31mWarning: $EVENT_NAME directory not found in RAM disk. Did the program fail early?\033[0m]"
    fi

    # Save build artifacts to NFS cache
    if [ -d "$NEMP_WORKDIR/AMSS_NCKU_source_copy" ]; then
        mkdir -p $BUILD_CACHE
        rsync -a --update $NEMP_WORKDIR/AMSS_NCKU_source_copy/ $BUILD_CACHE/
        echo "Build cache synced to NFS."
    fi

    rm -rf $NEMP_WORKDIR
    echo "Job exit at $(date)"
}

trap cleanup EXIT INT TERM

# ================= 1. Environment Loading =================
. /nfs/asc26/AMSS-NCKU/spack/share/spack/setup-env.sh
spack load intel-oneapi-compilers@2026.0.0
spack load cuda@13.0.2

source /nfs/asc26/AMSS-NCKU/AMSS/.venv/bin/activate

# ================= 2. MPI Branching =================
if [ "$USE_CUDA_MPI" == "1" ]; then
    source /nfs/asc26/AMSS-NCKU/hpcx-v2.26-gcc-doca_ofed-debian13-cuda13-x86_64/hpcx-init.sh
    hpcx_load

    export OMPI_CXX=icpx
    export OMPI_CC=icx
    export OMPI_FC=ifx
    export OMPI_MCA_opal_cuda_support=1
    export UCX_LOG_LEVEL=error

    # CUDA IPC provides P2P GPU-to-GPU copy, ~2x faster than cuda_copy staging.
    export UCX_TLS=shm,cuda_ipc,cuda_copy,rc,tcp
    if [ "$USE_NVSHMEM" == "1" ]; then
        NVSHMEM_PREFIX="/nfs/asc26/AMSS-NCKU/spack/opt/spack/linux-icelake/nvshmem-3.4.5-fjvrmncfy6u6bhf356a7ianjf4ovpxwn"
        export LD_LIBRARY_PATH="${NVSHMEM_PREFIX}/lib:${LD_LIBRARY_PATH}"
    fi
else
    spack load intel-oneapi-mpi@2021.18.0
    export I_MPI_FABRICS=shm
    export I_MPI_PIN_DOMAIN=core
    export I_MPI_DEBUG=0
    export I_MPI_HYDRA_BOOTSTRAP=fork 
fi
# ====================================================

export LD_LIBRARY_PATH=/nfs/asc26/AMSS-NCKU/spack/opt/spack/linux-icelake/cuda-13.0.2-ycgjmcko5k2gcnqrmfbo6yto5bxkx5dq/lib64:${LD_LIBRARY_PATH}
if [ "$USE_NVSHMEM" == "1" ]; then
    NVSHMEM_PREFIX="/nfs/asc26/AMSS-NCKU/spack/opt/spack/linux-icelake/nvshmem-3.4.5-fjvrmncfy6u6bhf356a7ianjf4ovpxwn"
    export LD_LIBRARY_PATH="${NVSHMEM_PREFIX}/lib:${LD_LIBRARY_PATH}"
fi

ulimit -s unlimited
export OMP_NUM_THREADS=52
export OMP_PROC_BIND=true
export OMP_PLACES=cores

cd $NEMP_WORKDIR

echo "Starting full AMSS Python pipeline in RAM disk..."
python -u AMSS_NCKU_Program.py