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
spack load intel-oneapi-compilers@2025.3.2
spack load intel-oneapi-mpi
spack load cuda

source ~/anaconda3/etc/profile.d/conda.sh
conda activate AMSS

export LD_LIBRARY_PATH=/home/jjsnam/spack/opt/spack/linux-icelake/cuda-13.0.2-nxiq75wz7g54wiu5ublimzvgspxrweit/lib64:${LD_LIBRARY_PATH}

export I_MPI_FABRICS=shm
export I_MPI_PIN_DOMAIN=core

ulimit -s unlimited
export OMP_NUM_THREADS=104
export OMP_PROC_BIND=true
export OMP_PLACES=cores

# export I_MPI_CUDA_SUPPORT=1
# export CUDA_VISIBLE_DEVICES=0

cd $NVME_WORKDIR

echo "Starting full AMSS Python pipeline in RAM disk..."

python -u AMSS_NCKU_Program.py