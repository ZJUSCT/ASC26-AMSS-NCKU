#!/bin/bash

echo "Job start at $(date)"
echo "Node: $(hostname)"
echo "Process ID: $$"

# ================= 0. 参数解析 =================
# 接受命令行参数 (如 ./run.sh cuda)，默认值为 intel
BACKEND=${1:-intel}

if [ "$BACKEND" == "cuda" ]; then
    export USE_CUDA_MPI=1
    echo -e "[\033[32m>>> Target Backend: CUDA MPI (HPC-X)\033[0m]"
else
    export USE_CUDA_MPI=0
    echo -e "[\033[34m>>> Target Backend: Intel MPI\033[0m]"
fi
# ===============================================

NFS_WORKDIR=$PWD
NVME_WORKDIR="/dev/shm/$USER/amss_job_$$"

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
rm -rf $NFS_WORKDIR/$EVENT_NAME

echo "Creating RAM disk workspace at: $NVME_WORKDIR"
mkdir -p $NVME_WORKDIR

echo "Copying required source files to RAM disk..."
cp $NFS_WORKDIR/*.py $NVME_WORKDIR/
cp -a $NFS_WORKDIR/AMSS_NCKU_source $NVME_WORKDIR/

# Restore build cache from NFS for incremental compilation (only .o files, not source)
if [ -d "$BUILD_CACHE" ]; then
    echo "Restoring build cache (.o files only) from NFS for incremental compilation..."
    mkdir -p $NVME_WORKDIR/AMSS_NCKU_source_copy
    rsync -a --include='*.o' --exclude='*' $BUILD_CACHE/ $NVME_WORKDIR/AMSS_NCKU_source_copy/
else
    echo "No build cache found. Full compilation required."
fi

cleanup() {
    echo "Caught exit signal or job finished. Performing final data sync..."
    trap '' EXIT INT TERM

    if [ -d "$NVME_WORKDIR/$EVENT_NAME" ]; then
        rsync -a --update $NVME_WORKDIR/$EVENT_NAME/ $NFS_WORKDIR/$EVENT_NAME/
        echo "Successfully synced $EVENT_NAME to NFS."
    else
        echo -e "[\033[31mWarning: $EVENT_NAME directory not found in RAM disk. Did the program fail early?\033[0m]"
    fi

    # Save build artifacts to NFS cache (.o files and executables only, not source)
    if [ -d "$NVME_WORKDIR/AMSS_NCKU_source_copy" ]; then
        mkdir -p $BUILD_CACHE
        rsync -a --update --include='*.o' --include='ABEGPU' --include='ABE' --exclude='*' $NVME_WORKDIR/AMSS_NCKU_source_copy/ $BUILD_CACHE/
        echo "Build cache synced to NFS."
    fi

    rm -rf $NVME_WORKDIR
    echo "Job exit at $(date)"
}

trap cleanup EXIT INT TERM

# ================= 1. Environment Loading =================
. ~/spack/share/spack/setup-env.sh
spack load intel-oneapi-compilers@2025.3.2
spack load cuda

source ~/anaconda3/etc/profile.d/conda.sh
conda activate AMSS

# ================= 2. MPI Branching =================
if [ "$USE_CUDA_MPI" == "1" ]; then
    source /home/jjsnam/hpcx/hpcx-init.sh
    hpcx_load

    export OMPI_CXX=icpx
    export OMPI_CC=icx
    export OMPI_FC=ifx
    export OMPI_MCA_opal_cuda_support=1
    export UCX_LOG_LEVEL=error
    export OMPI_MCA_coll_ucc_enable=0
    export UCC_TLS=^cuda
    export UCC_EC=cpu

    GPU_COUNT=$(nvidia-smi -L 2>/dev/null | wc -l)
    if [ "$GPU_COUNT" -gt 1 ]; then
        if command -v nvidia-smi &> /dev/null && nvidia-smi topo -m 2>/dev/null | grep "^GPU" | grep -qE "SYS|NODE"; then
            echo -e "[\033[33mAdaptive Routing] Cross-NUMA/SYS detected. Disabling CUDA IPC.\033[0m]"
            export UCX_CUDA_IPC_ENABLE=no
            export UCX_TLS=rc,tcp,shm,cuda_copy
        else
            echo -e "[\033[33mAdaptive Routing] Same NUMA. Enabling CUDA IPC.\033[0m]"
            export UCX_CUDA_IPC_ENABLE=yes
            export UCX_TLS=rc,tcp,shm,cuda_copy,cuda_ipc
        fi
    else
        echo -e "[\033[33mAdaptive Routing] Single GPU detected. Enabling CUDA IPC.\033[0m]"
        export UCX_CUDA_IPC_ENABLE=yes
        export UCX_TLS=rc,tcp,shm,cuda_copy,cuda_ipc
    fi
else
    spack load intel-oneapi-mpi
    export I_MPI_FABRICS=shm
    export I_MPI_PIN_DOMAIN=core
    export I_MPI_DEBUG=0
    export I_MPI_HYDRA_BOOTSTRAP=fork 
fi
# ====================================================

export LD_LIBRARY_PATH=/home/jjsnam/spack/opt/spack/linux-icelake/cuda-13.0.2-nxiq75wz7g54wiu5ublimzvgspxrweit/lib64:${LD_LIBRARY_PATH}

ulimit -s unlimited
export OMP_NUM_THREADS=52
export OMP_PROC_BIND=true
export OMP_PLACES=cores

cd $NVME_WORKDIR

echo "Starting full AMSS Python pipeline in RAM disk..."
python -u AMSS_NCKU_Program.py