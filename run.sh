#!/bin/bash

echo "Job start at $(date)"
echo "Node: $(hostname)"
echo "Process ID: $$"

NFS_WORKDIR=$PWD
NVME_WORKDIR="/mnt/nvme/$USER/amss_job_$$"

echo "Cleaning old output in NFS..."
rm -rf $NFS_WORKDIR/GW150914

echo "Creating RAM disk workspace at: $NVME_WORKDIR"
mkdir -p $NVME_WORKDIR

echo "Copying required source files to RAM disk..."
cp $NFS_WORKDIR/*.py $NVME_WORKDIR/
cp -r $NFS_WORKDIR/AMSS_NCKU_source $NVME_WORKDIR/

cleanup() {
    echo "Caught exit signal or job finished. Performing final data sync..."
    trap '' EXIT INT TERM
    
    if [ -d "$NVME_WORKDIR/GW150914" ]; then
        rsync -a --update $NVME_WORKDIR/GW150914/ $NFS_WORKDIR/GW150914/
        echo "Successfully synced GW150914 to NFS."
    else
        echo "Warning: GW150914 directory not found in RAM disk. Did the program fail early?"
    fi
    
    rm -rf $NVME_WORKDIR
    echo "Job exit at $(date)"
}

trap cleanup EXIT INT TERM

. ~/spack/share/spack/setup-env.sh
# 仅保留 Intel 编译器和 CUDA
spack load intel-oneapi-compilers@2025.3.2
spack load cuda

source ~/anaconda3/etc/profile.d/conda.sh
conda activate AMSS

# ================= HPC-X / CUDA-Aware MPI 自适应核心配置 =================
source /home/jjsnam/hpcx/hpcx-init.sh
hpcx_load

export OMPI_CXX=icpx
export OMPI_CC=icx
export OMPI_FC=ifx

export OMPI_MCA_opal_cuda_support=1
export UCX_LOG_LEVEL=error

if [ "$GPU_COUNT" -gt 1 ]; then
    if command -v nvidia-smi &> /dev/null && nvidia-smi topo -m 2>/dev/null | grep "^GPU" | grep -qE "SYS|NODE"; then
        echo "[Adaptive Routing] Cross-NUMA or cross-system GPU topology detected."
        echo "                   Disabling CUDA IPC to prevent PCIe deadlock."
        export UCX_CUDA_IPC_ENABLE=no
    else
        echo "[Adaptive Routing] GPUs are on the same NUMA node or single GPU environment."
        echo "                   Enabling CUDA IPC for maximum P2P bandwidth."
        export UCX_CUDA_IPC_ENABLE=yes
    fi
else
    echo "[Adaptive Routing] Single GPU detected. Enabling CUDA IPC for maximum performance."
    export UCX_CUDA_IPC_ENABLE=yes
fi

# 智能传输层白名单 (UCX 将从左至右组合出最高效的安全路径)
# rc: 跨节点 RDMA 直通
# tcp: 跨节点 以太网兜底
# shm: 节点内 CPU 共享内存
# cuda_copy: 节点内/跨 NUMA 显存流水线互拷
# cuda_ipc: 节点内显存直通 (是否生效受上方侦测逻辑控制)
export UCX_TLS=rc,tcp,shm,cuda_copy,cuda_ipc
# =========================================================================

export LD_LIBRARY_PATH=/home/jjsnam/spack/opt/spack/linux-icelake/cuda-13.0.2-nxiq75wz7g54wiu5ublimzvgspxrweit/lib64:${LD_LIBRARY_PATH}

ulimit -s unlimited
export OMP_NUM_THREADS=104
export OMP_PROC_BIND=true
export OMP_PLACES=cores

cd $NVME_WORKDIR

echo "Starting full AMSS Python pipeline in RAM disk with HPC-X..."
python -u AMSS_NCKU_Program.py