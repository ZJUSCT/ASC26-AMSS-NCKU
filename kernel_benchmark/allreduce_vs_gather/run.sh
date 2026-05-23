#!/usr/bin/env bash
# Build + run the Allreduce-vs-Gather+sum micro-benchmark with spack Intel MPI.
set -euo pipefail
cd "$(dirname "$0")"

source /nfs/asc26/AMSS-NCKU/spack/share/spack/setup-env.sh
spack load intel-oneapi-mpi

mpicxx -O2 -std=c++17 bench.cpp -o bench

ITERS="${ITERS:-10000}"
NP="${NP:-4}"

echo "==== run ($NP ranks, $ITERS iters/size) ===="
mpirun -n "$NP" ./bench "$ITERS"
