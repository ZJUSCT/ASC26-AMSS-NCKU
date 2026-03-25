#!/bin/bash

echo "Job start at $(date)"
echo "Node: $(hostname)"
echo "Process ID: $$"

NFS_WORKDIR=$PWD
NVME_WORKDIR="/mnt/nvme/$USER/amss_profile_$$"

STATE_FILE="${NFS_WORKDIR}/GW/.mpi_backend"
if [ -f "$STATE_FILE" ]; then
    COMPILED_BACKEND=$(cat "$STATE_FILE")
else
    COMPILED_BACKEND="intel"
fi

BACKEND=${1:-$COMPILED_BACKEND}

if [ "$BACKEND" == "cuda" ]; then
    USE_CUDA_MPI=1
    echo -e ">>> [\033[33mAuto-detected backend: CUDA MPI\033[0m]"
else
    USE_CUDA_MPI=0
    echo -e ">>> [\033[33mAuto-detected backend: Intel MPI\033[0m]"
fi

NFS_WORKDIR=$PWD
NVME_WORKDIR="/mnt/nvme/$USER/amss_profile_$$"

rm -rf GW/AMSS_NCKU_output/binary_output

echo "Creating RAM disk workspace at: $NVME_WORKDIR"
mkdir -p $NVME_WORKDIR

echo "Copying required source files to RAM disk..."
cp -r $NFS_WORKDIR/GW $NVME_WORKDIR/
mkdir -p $NVME_WORKDIR/profile

cleanup() {
    trap '' EXIT INT TERM
    echo "Caught exit signal or job finished. Performing final data sync..."
    
    if [ -d "$NVME_WORKDIR/GW" ]; then
        rsync -a --update $NVME_WORKDIR/GW/AMSS_NCKU_output/ $NFS_WORKDIR/GW/AMSS_NCKU_output/
        echo "Successfully synced GW/AMSS_NCKU_output/ to NFS."
    else
        echo "Warning: GW directory not found in RAM disk."
    fi
    
    if [ -d "$NVME_WORKDIR/profile" ]; then
        rsync -a --update $NVME_WORKDIR/profile/ $NFS_WORKDIR/profile/
        echo "Successfully synced profile to NFS."
    fi
    
    rm -rf $NVME_WORKDIR
    echo "Job exit at $(date)"
}

trap cleanup EXIT INT TERM

# ================= 1. Environment Loading =================
. /home/jjsnam/spack/share/spack/setup-env.sh
spack load intel-oneapi-vtune
spack load intel-oneapi-compilers@2025.3.2
spack load cuda

source /home/jjsnam/anaconda3/etc/profile.d/conda.sh
conda activate AMSS

# ================= 2. MPI Branching =================
if [ "$USE_CUDA_MPI" == "1" ]; then
    source /home/jjsnam/hpcx/hpcx-init.sh
    hpcx_load

    export OMPI_MCA_opal_cuda_support=1
    export UCX_LOG_LEVEL=error

    GPU_COUNT=$(nvidia-smi -L 2>/dev/null | wc -l)
    if [ "$GPU_COUNT" -gt 1 ]; then
        if command -v nvidia-smi &> /dev/null && nvidia-smi topo -m 2>/dev/null | grep "^GPU" | grep -qE "SYS|NODE"; then
            echo -e ">>> [\033[33m[Adaptive Routing] Cross-NUMA/SYS detected. Disabling CUDA IPC.\033[0m]"
            export UCX_CUDA_IPC_ENABLE=no
            export UCX_TLS=rc,tcp,shm,cuda_copy
        else
            echo -e ">>> [\033[33m[Adaptive Routing] Same NUMA. Enabling CUDA IPC.\033[0m]"
            export UCX_CUDA_IPC_ENABLE=yes
            export UCX_TLS=rc,tcp,shm,cuda_copy,cuda_ipc
        fi
    else
        export UCX_CUDA_IPC_ENABLE=yes
        export UCX_TLS=rc,tcp,shm,cuda_copy,cuda_ipc
    fi
else
    spack load intel-oneapi-mpi
    export I_MPI_FABRICS=shm
    export I_MPI_PIN_DOMAIN=core
    export I_MPI_DEBUG=0
fi

ulimit -s unlimited
export LD_LIBRARY_PATH=/home/jjsnam/spack/opt/spack/linux-icelake/cuda-13.0.2-nxiq75wz7g54wiu5ublimzvgspxrweit/lib64:${LD_LIBRARY_PATH}

cd $NVME_WORKDIR/GW/AMSS_NCKU_output/

TS=$(date +"%Y%m%d_%H%M%S")

echo "Starting profile run in RAM disk..."

if [ "$USE_CUDA_MPI" == "1" ]; then
    echo -e "\n>>> Running with [\033[32mCUDA-Aware MPI (HPC-X)\033[0m]"
    mpirun -np 2 ./ABEGPU
else
    echo -e "\n>>> Running with [\033[34mIntel MPI (CPU Staging)\033[0m]"
    mpirun -bootstrap fork -np 1 ./ABEGPU
fi

# ================= Profiling Command Archive =================
# vtune -collect hotspots -result-dir ../../profile/TwoPunctureABE/${TS}/ -- ./TwoPunctureABE
# ./TwoPunctureABE
#
# ncu \
#   -o ~/profile/kernel/rhs_profile_$(date +%Y%m%d_%H%M%S) \
#   --target-processes all \
#   --kernel-name regex:bssn_advection_dissipation_kernel \
#   --launch-skip 10 \
#   --launch-count 5 \
#   mpirun -np 1 ./ABEGPU
#
# mpirun -np 1 compute-sanitizer --tool memcheck ./ABEGPU
#
# Note: '-trace-mpi' in VTune may have limited functionality with OpenMPI compared to Intel MPI
# mpirun -np 1 vtune -collect hotspots -trace-mpi -result-dir ../../profile/ABEGPU/${TS}/ -- ./ABEGPU
#
# echo quit | nvidia-cuda-mps-control
# mpirun -np 2 ncu --target-processes all ./ABEGPU
#
# mpirun -np 1 vtune -collect uarch-exploration -trace-mpi -result-dir ../../profile/ABEGPU/ue${TS}/ -- ./ABEGPU