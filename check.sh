#!/bin/bash

. /home/jjsnam/spack/share/spack/setup-env.sh
spack load intel-oneapi-vtune
spack load intel-oneapi-compilers@2025.3.2
spack load cuda

source /home/jjsnam/anaconda3/etc/profile.d/conda.sh
conda activate AMSS

cp GW/AMSS_NCKU_output/binary_output/bssn_BH.dat GW/AMSS_NCKU_output/

python check.py golden/ GW/