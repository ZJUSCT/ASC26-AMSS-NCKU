#!/bin/bash

echo "Job start at $(date)"
echo "Node: $(hostname)"
echo "Process ID: $$"

NFS_WORKDIR=$PWD
SHM_WORKDIR="/dev/shm/$USER/amss_profile_$$"

rm -rf GW/AMSS_NCKU_output/binary_output

echo "Creating RAM disk workspace at: $SHM_WORKDIR"
mkdir -p $SHM_WORKDIR

echo "Copying required source files to RAM disk..."

cp -r $NFS_WORKDIR/GW $SHM_WORKDIR/

mkdir -p $SHM_WORKDIR/profile

cleanup() {
    trap '' EXIT INT TERM
    echo "Caught exit signal or job finished. Performing final data sync..."
    
    if [ -d "$SHM_WORKDIR/GW" ]; then
        rsync -a --update $SHM_WORKDIR/GW/AMSS_NCKU_output/ $NFS_WORKDIR/GW/AMSS_NCKU_output/
        echo "Successfully synced GW/AMSS_NCKU_output/ to NFS."
    else
        echo "Warning: GW directory not found in RAM disk."
    fi
    
    if [ -d "$SHM_WORKDIR/profile" ]; then
        rsync -a --update $SHM_WORKDIR/profile/ $NFS_WORKDIR/profile/
        echo "Successfully synced profile to NFS."
    fi
    
    rm -rf $SHM_WORKDIR
    echo "Job exit at $(date)"
}

trap cleanup EXIT INT TERM

. /home/jjsnam/spack/share/spack/setup-env.sh
spack load intel-oneapi-vtune
spack load intel-oneapi-mpi
# spack load openmpi
spack load intel-oneapi-compilers

spack load cuda

source /home/jjsnam/anaconda3/etc/profile.d/conda.sh
conda activate AMSS

export I_MPI_FABRICS=shm
export I_MPI_PIN_DOMAIN=core

ulimit -s unlimited

export LD_LIBRARY_PATH=/home/jjsnam/spack/opt/spack/linux-icelake/cuda-13.0.2-nxiq75wz7g54wiu5ublimzvgspxrweit/lib64:${LD_LIBRARY_PATH}

cd $SHM_WORKDIR/GW/AMSS_NCKU_output/

TS=$(date +"%Y%m%d_%H%M%S")

export I_MPI_DEBUG=0
# export CUDA_VISIBLE_DEVICES=0

echo "Starting profile run in RAM disk..."

mpirun -bootstrap fork -np 1 ./ABEGPU

# 以下为你保留的性能分析命令注释
# vtune -collect hotspots -result-dir ../../profile/TwoPunctureABE/${TS}/ -- ./TwoPunctureABE
# ./TwoPunctureABE
# ncu \
#   -o ~/profile/kernel/rhs_profile_%p \
#   --target-processes all \
#   --kernel-name regex:bssn_advection_dissipation_kernel \
#   --launch-skip 10 \
#   --launch-count 5 \
#   mpirun -bootstrap fork -np 1 ./ABEGPU
#   mpirun -bootstrap fork -np 1 ./ABEGPU
# mpirun -bootstrap fork -np 1 compute-sanitizer --tool memcheck ./ABEGPU
# mpirun -bootstrap fork -np 1 vtune -collect hotspots -trace-mpi -result-dir ../../profile/ABEGPU/${TS}/ -- ./ABEGPU
# echo quit | nvidia-cuda-mps-control
# mpirun -bootstrap fork -np 2 ncu --target-processes all ./ABEGPU
# uarch-exploration
# mpirun -bootstrap fork -np 1 vtune -collect uarch-exploration -trace-mpi -result-dir ../../profile/ABEGPU/ue${TS}/ -- ./ABEGPU