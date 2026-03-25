#!/bin/bash

echo "Job start at $(date)"
echo "Node: $(hostname)"
echo "Process ID: $$"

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

# ================= 2. HPC-X & Adaptive Topology Setup =================
source /home/jjsnam/hpcx/hpcx-init.sh
hpcx_load

export OMPI_MCA_opal_cuda_support=1
export UCX_LOG_LEVEL=error

GPU_COUNT=$(nvidia-smi -L 2>/dev/null | wc -l)

if [ "$GPU_COUNT" -gt 1 ]; then
    if command -v nvidia-smi &> /dev/null && nvidia-smi topo -m 2>/dev/null | grep "^GPU" | grep -qE "SYS|NODE"; then
        echo "[Adaptive Routing] Cross-NUMA or cross-system GPU topology detected."
        echo "                   Disabling CUDA IPC to prevent PCIe deadlock."
        export UCX_CUDA_IPC_ENABLE=no
        export UCX_TLS=rc,tcp,shm,cuda_copy
    else
        echo "[Adaptive Routing] GPUs are on the same NUMA node or single GPU environment."
        echo "                   Enabling CUDA IPC for maximum P2P bandwidth."
        export UCX_CUDA_IPC_ENABLE=yes
        export UCX_TLS=rc,tcp,shm,cuda_copy,cuda_ipc
    fi
else
    echo "[Adaptive Routing] Single GPU detected. Enabling CUDA IPC for maximum performance."
    export UCX_CUDA_IPC_ENABLE=yes
    export UCX_TLS=rc,tcp,shm,cuda_copy,cuda_ipc
fi
# ======================================================================

ulimit -s unlimited
export LD_LIBRARY_PATH=/home/jjsnam/spack/opt/spack/linux-icelake/cuda-13.0.2-nxiq75wz7g54wiu5ublimzvgspxrweit/lib64:${LD_LIBRARY_PATH}

cd $NVME_WORKDIR/GW/AMSS_NCKU_output/

TS=$(date +"%Y%m%d_%H%M%S")

echo "Starting profile run in RAM disk..."

mpirun -np 1 ./ABEGPU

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