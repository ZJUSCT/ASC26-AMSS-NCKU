#!/bin/bash

# ================= 0. 参数解析与状态检测 =================
BACKEND=${1:-intel} # or cuda
MODE=${2:-incremental} # or full

PROJECT_ROOT="$(pwd)"
WORK_DIR="${PROJECT_ROOT}/GW"
ORIGINAL_SRC="${PROJECT_ROOT}/AMSS_NCKU_source"
TARGET_SRC="${WORK_DIR}/AMSS_NCKU_source_copy"
OUTPUT_RUN_DIR="${WORK_DIR}/AMSS_NCKU_output"
OUTPUT_BIN_DIR="${OUTPUT_RUN_DIR}/binary_output"
FIGURE_DIR="${WORK_DIR}/figure"
INPUT_FILE="${PROJECT_ROOT}/AMSS_NCKU_Input.py"

mkdir -p "${WORK_DIR}"

STATE_FILE="${WORK_DIR}/.mpi_backend"
if [ -f "$STATE_FILE" ]; then
    LAST_BACKEND=$(cat "$STATE_FILE")
else
    LAST_BACKEND="none"
fi

if [ "$LAST_BACKEND" != "$BACKEND" ] && [ "$LAST_BACKEND" != "none" ]; then
    echo -e "\n\033[33m>>> [Warning] MPI backend changed from '${LAST_BACKEND}' to '${BACKEND}'.\033[0m"
    echo -e "\033[33m>>> Forcing FULL rebuild to prevent MPI library linkage conflicts.\033[0m"
    MODE="full"
fi

# 更新状态文件
echo "$BACKEND" > "$STATE_FILE"

if [ "$BACKEND" == "cuda" ]; then
    USE_CUDA_MPI=1
else
    USE_CUDA_MPI=0
fi

# ================= 1. 环境加载 =================
. ~/spack/share/spack/setup-env.sh
spack load intel-oneapi-compilers@2025.3.2/h35psaa
spack load cuda

if [ "$USE_CUDA_MPI" == "1" ]; then
    echo -e "\n>>> Building with [\033[33mCUDA-Aware MPI (HPC-X)\033[0m]"
    HPCX_DIR=~/hpcx/hpcx-v2.25.1-gcc-doca_ofed-debian13-cuda13-x86_64
    export PATH=$HPCX_DIR/ompi/bin:$PATH
    export LD_LIBRARY_PATH=$HPCX_DIR/ompi/lib:$HPCX_DIR/ucx/lib:$HPCX_DIR/nccl/lib:$LD_LIBRARY_PATH
    export OPAL_PREFIX=$HPCX_DIR
    export OMPI_CXX=icpx
    export OMPI_CC=icx
    export OMPI_FC=ifx
    export OMPI_MCA_opal_cuda_support=1
    export UCX_LOG_LEVEL=error
else
    echo -e "\n>>> Building with [\033[33mIntel MPI (CPU Staging)\033[0m]"
    spack load intel-oneapi-mpi
    export I_MPI_FABRICS=shm
    export I_MPI_PIN_DOMAIN=core
    export I_MPI_DEBUG=5
fi

ulimit -s unlimited
export OMP_NUM_THREADS=16

# ================= 2. Variable Definition =================
# Get absolute path to prevent relative path failure after 'cd'
PROJECT_ROOT="$(pwd)"

# Use absolute paths for working directories
WORK_DIR="${PROJECT_ROOT}/GW"
ORIGINAL_SRC="${PROJECT_ROOT}/AMSS_NCKU_source"

# Target source for compilation
TARGET_SRC="${WORK_DIR}/AMSS_NCKU_source_copy"
# Final run directory (contains binaries)
OUTPUT_RUN_DIR="${WORK_DIR}/AMSS_NCKU_output"
# Final data directory
OUTPUT_BIN_DIR="${OUTPUT_RUN_DIR}/binary_output"
FIGURE_DIR="${WORK_DIR}/figure"
INPUT_FILE="${PROJECT_ROOT}/AMSS_NCKU_Input.py"

# Check original source
if [ ! -d "$ORIGINAL_SRC" ]; then
    echo "Error: Source directory '$ORIGINAL_SRC' not found!"
    exit 1
fi

# ================= 3. Pre-processing: Build Directories =================
echo -e "\n>>> [Step 1] Building directory structure in ${WORK_DIR}..."

mkdir -p "${WORK_DIR}"
mkdir -p "${OUTPUT_RUN_DIR}"
mkdir -p "${OUTPUT_BIN_DIR}"
mkdir -p "${FIGURE_DIR}"

cp -u "${INPUT_FILE}" "${WORK_DIR}/"

# ================= 4. Generate Configurations =================
echo -e "\n>>> [Step 2] Generating configuration files from ${INPUT_FILE}..."

# 1. Generate macrodef.h
python3 -c "import generate_macrodef; generate_macrodef.generate_macrodef_h()"
if [ $? -ne 0 ]; then 
    echo "Error: Failed to generate macrodef.h"
    exit 1
fi

# 2. Generate macrodef.fh
python3 -c "import generate_macrodef; generate_macrodef.generate_macrodef_fh()"
if [ $? -ne 0 ]; then 
    echo "Warning: Failed to generate macrodef.fh (ignore if not needed)"
fi

# 3. Generate TwoPuncture input
python3 -c "import generate_TwoPuncture_input; generate_TwoPuncture_input.generate_AMSSNCKU_TwoPuncture_input()"
if [ $? -ne 0 ]; then 
    echo "Error: Failed to generate TwoPuncture input"
    exit 1
fi

# Copy generated input to output directory
TP_INPUT_NAME="AMSS-NCKU-TwoPuncture.input"
if [ -f "${WORK_DIR}/${TP_INPUT_NAME}" ]; then
    TP_SRC="${WORK_DIR}/${TP_INPUT_NAME}"
elif [ -f "${PROJECT_ROOT}/${TP_INPUT_NAME}" ]; then
    TP_SRC="${PROJECT_ROOT}/${TP_INPUT_NAME}"
else
    echo "Warning: Generated ${TP_INPUT_NAME} not found, skipping copy."
fi

if [ -n "$TP_SRC" ]; then
    cp "$TP_SRC" "${OUTPUT_RUN_DIR}/TwoPunctureinput.par"
    echo "   Copied ${TP_INPUT_NAME} -> ${OUTPUT_RUN_DIR}/TwoPunctureinput.par"
fi

# ================= 5. Source Synchronization =================
if [ "$MODE" == "full" ]; then
    echo -e "\n>>> [Step 3] Mode: \033[31mFULL REBUILD\033[0m"
    if [ -d "$TARGET_SRC" ]; then
        rm -rf "${TARGET_SRC}"
    fi
    cp -r "${ORIGINAL_SRC}" "${TARGET_SRC}"
else
    echo -e "\n>>> [Step 3] Mode: \033[32mINCREMENTAL BUILD\033[0m"
    if [ ! -d "$TARGET_SRC" ]; then
        cp -r "${ORIGINAL_SRC}" "${TARGET_SRC}"
    else
        cp -rup "${ORIGINAL_SRC}/"* "${TARGET_SRC}/"
    fi
fi

# ================= 6. Smart Config Injection =================
echo -e "\n>>> [Step 4] Injecting generated configs into build tree..."

smart_copy() {
    local src="$1"
    local dest_dir="$2"
    local filename=$(basename "$src")
    local dest_file="${dest_dir}/${filename}"

    if [ ! -f "$src" ]; then
        return
    fi

    if [ ! -f "$dest_file" ]; then
        cp -p "$src" "$dest_file"
        echo "   [New] Copied $filename"
    else
        if cmp -s "$src" "$dest_file"; then
            echo "   [Skip] $filename unchanged (Preserving timestamp)"
        else
            cp -p "$src" "$dest_file"
            echo "   [Update] $filename changed (Will trigger recompile)"
        fi
    fi
}

smart_copy "${WORK_DIR}/macrodef.h"       "${TARGET_SRC}"
smart_copy "${WORK_DIR}/macrodef.fh"      "${TARGET_SRC}"
smart_copy "${WORK_DIR}/TwoPunctures.par" "${TARGET_SRC}"

# ================= 7. Execute Compilation =================
cd "${TARGET_SRC}" || exit
echo -e "\n>>> [Step 5] Starting Compilation in $(pwd)..."

if [ "$MODE" == "full" ]; then
    make clean > /dev/null 2>&1
fi

J_NUM=16

echo -e "   [Make] TwoPunctureABE..."
make USE_CUDA_MPI=${USE_CUDA_MPI} -j${J_NUM} TwoPunctureABE
if [ $? -ne 0 ]; then echo "Error: TwoPunctureABE build failed!"; exit 1; fi

echo -e "   [Make] ABEGPU..."
make USE_CUDA_MPI=${USE_CUDA_MPI} -j${J_NUM} ABEGPU
if [ $? -ne 0 ]; then echo "Error: ABEGPU build failed!"; exit 1; fi

# ================= 8. Install Binaries =================
echo -e "\n>>> [Step 6] Installing executables to ${OUTPUT_RUN_DIR}..."

if [ -f "ABE" ]; then
    cp -u "ABE" "${OUTPUT_RUN_DIR}/"
    echo "   Installed: ABE"
elif [ -f "ABEGPU" ]; then
    cp -u "ABEGPU" "${OUTPUT_RUN_DIR}/"
    echo "   Installed: ABEGPU"
else
    echo "Error: ABE/ABEGPU executable not found after make!"
    exit 1
fi

if [ -f "TwoPunctureABE" ]; then
    cp -u "TwoPunctureABE" "${OUTPUT_RUN_DIR}/"
    echo "   Installed: TwoPunctureABE"
fi

if [ -f "Ansorg.psid" ]; then
    cp -u "Ansorg.psid" "${OUTPUT_RUN_DIR}/"
    echo "   Copied: Ansorg.psid"
fi

echo -e "\n\033[32m=== SUCCESS: Build & Setup Complete ===\033[0m"
echo "Work Directory: ${WORK_DIR}"
echo "Executables are ready in: ${OUTPUT_RUN_DIR}"