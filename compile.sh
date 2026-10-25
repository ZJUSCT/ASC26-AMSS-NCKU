#!/bin/bash

# ================= 0. 参数解析与状态检测 =================
BACKEND=${1:-intel} # or cuda
MODE=${2:-incremental} # or full

# --- Environment retargeted to host m701.clusters.zjusct.io (single A100) ---
AMSS_STACK_ROOT=${AMSS_STACK_ROOT:-/home/jjsnam}
SPACK_ROOT=${SPACK_ROOT:-${AMSS_STACK_ROOT}/spack}
HPCX_ROOT=${HPCX_ROOT:-${AMSS_STACK_ROOT}/hpcx}
AMSS_COMPILER_SPEC=${AMSS_COMPILER_SPEC:-intel-oneapi-compilers@2025.3.2}
AMSS_MPI_SPEC=${AMSS_MPI_SPEC:-intel-oneapi-mpi@2021.17.2}
AMSS_CUDA_SPEC=${AMSS_CUDA_SPEC:-cuda@13.0.2}
AMSS_MKL_SPEC=${AMSS_MKL_SPEC:-intel-oneapi-mkl@2025.3.1}
AMSS_PYTHON_VENV=${AMSS_PYTHON_VENV:-${AMSS_STACK_ROOT}/AMSS/.venv}
AMSS_CONDA_SH=${AMSS_CONDA_SH:-/home/jjsnam/anaconda3/etc/profile.d/conda.sh}
AMSS_CONDA_ENV=${AMSS_CONDA_ENV:-AMSS}
# makefile.inc defaults ARCHFLAGS to AMD znver5; this host is Intel Xeon.
AMSS_ARCHFLAGS=${AMSS_ARCHFLAGS:--march=native}

load_python_env() {
    if [ -f "${AMSS_PYTHON_VENV}/bin/activate" ]; then
        source "${AMSS_PYTHON_VENV}/bin/activate"
    elif [ -n "${AMSS_CONDA_SH:-}" ] && [ -f "${AMSS_CONDA_SH}" ]; then
        source "${AMSS_CONDA_SH}"
        conda activate "${AMSS_CONDA_ENV:-AMSS}"
    else
        echo "Warning: Python virtualenv/Conda setup not found; using current python."
    fi
}

load_base_env() {
    if [ ! -f "${SPACK_ROOT}/share/spack/setup-env.sh" ]; then
        echo "Error: Spack setup not found: ${SPACK_ROOT}/share/spack/setup-env.sh"
        exit 1
    fi

    . "${SPACK_ROOT}/share/spack/setup-env.sh"
    spack load "${AMSS_COMPILER_SPEC}" || exit 1
    spack load "${AMSS_CUDA_SPEC}" || exit 1

    export CUDA_DIR="${CUDA_DIR:-$(spack location -i "${AMSS_CUDA_SPEC}")}"
    export CUDA_HOME="${CUDA_DIR}"

    CUDA_LIB_DIR="${CUDA_DIR}/targets/x86_64-linux/lib"
    if [ ! -d "${CUDA_LIB_DIR}" ]; then
        CUDA_LIB_DIR="${CUDA_DIR}/lib64"
    fi
    export LD_LIBRARY_PATH="${CUDA_LIB_DIR}:${LD_LIBRARY_PATH:-}"

    # MKL is optional: only used by TwoPunctureABE's Pardiso preconditioner.
    if MKL_LOC=$(spack location -i "${AMSS_MKL_SPEC}" 2>/dev/null); then
        export MKL_DIR="${MKL_DIR:-${MKL_LOC}}"
        MKL_LIB_DIR="${MKL_DIR}/mkl/latest/lib/intel64"
        [ ! -d "${MKL_LIB_DIR}" ] && MKL_LIB_DIR="${MKL_DIR}/mkl/latest/lib"
        export LD_LIBRARY_PATH="${MKL_LIB_DIR}:${LD_LIBRARY_PATH}"
        echo "  MKL_DIR=${MKL_DIR}"
    fi

    # Override makefile.inc's AMD znver5 default for this Intel host.
    export ARCHFLAGS="${AMSS_ARCHFLAGS}"
}

setup_mpi_backend() {
    if [ "$USE_CUDA_MPI" == "1" ]; then
        echo -e "\n>>> Building with [\033[33mCUDA-Aware MPI (HPC-X)\033[0m]"
        if [ ! -f "${HPCX_ROOT}/hpcx-init.sh" ]; then
            echo "Error: HPC-X init script not found: ${HPCX_ROOT}/hpcx-init.sh"
            exit 1
        fi
        source "${HPCX_ROOT}/hpcx-init.sh"
        hpcx_load
        export MPI_DIR="${MPI_DIR:-${HPCX_ROOT}/ompi4}"
        export OMPI_CXX=icpx
        export OMPI_CC=icx
        export OMPI_FC=ifx
        export OMPI_MCA_opal_cuda_support=1
        export UCX_LOG_LEVEL=error
        export UCX_TLS="${UCX_TLS:-self,shm,cuda_copy}"
    else
        echo -e "\n>>> Building with [\033[33mIntel MPI (CPU Staging)\033[0m]"
        spack load "${AMSS_MPI_SPEC}" || exit 1
        export MPI_DIR="${MPI_DIR:-$(spack location -i "${AMSS_MPI_SPEC}")/mpi/latest}"
        export I_MPI_FABRICS=shm
        export I_MPI_PIN_DOMAIN=core
        export I_MPI_DEBUG=5
    fi
}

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

echo "$BACKEND" > "$STATE_FILE"

if [ "$BACKEND" == "cuda" ]; then
    USE_CUDA_MPI=1
else
    USE_CUDA_MPI=0
fi

# ================= 1. 环境加载 =================
load_base_env
load_python_env
setup_mpi_backend

ulimit -s unlimited
export OMP_NUM_THREADS=16

# ================= 2. Variable Definition =================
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

export AMSS_FILE_DIRECTORY="${WORK_DIR}"

python3 -c "import generate_macrodef; generate_macrodef.generate_macrodef_h()"
if [ $? -ne 0 ]; then
    echo "Error: Failed to generate macrodef.h"
    exit 1
fi

python3 -c "import generate_macrodef; generate_macrodef.generate_macrodef_fh()"
if [ $? -ne 0 ]; then
    echo "Warning: Failed to generate macrodef.fh (ignore if not needed)"
fi

python3 -c "import generate_TwoPuncture_input; generate_TwoPuncture_input.generate_AMSSNCKU_TwoPuncture_input()"
if [ $? -ne 0 ]; then
    echo "Error: Failed to generate TwoPuncture input"
    exit 1
fi

TP_INPUT_NAME="AMSS-NCKU-TwoPuncture.input"
TP_SRC=""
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

if [ -f "${PROJECT_ROOT}/input.par" ]; then
    cp "${PROJECT_ROOT}/input.par" "${OUTPUT_RUN_DIR}/input.par"
    echo "   Copied input.par -> ${OUTPUT_RUN_DIR}/input.par"
else
    echo "Warning: ${PROJECT_ROOT}/input.par not found; profile.sh will need input.par before launching ABEGPU."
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
    local filename
    local dest_file

    filename=$(basename "$src")
    dest_file="${dest_dir}/${filename}"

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

J_NUM=16

MAKE_ENV=(USE_CUDA_MPI="${USE_CUDA_MPI}" CUDA_DIR="${CUDA_DIR}" MPI_DIR="${MPI_DIR}")

if [ "$MODE" == "full" ]; then
    make "${MAKE_ENV[@]}" clean > /dev/null 2>&1
fi

echo -e "   [Make] TwoPunctureABE..."
# Use the same validated Python settings as the input generator. The wrapper
# builds CUDA initial data in isolation when requested and installs that exact
# executable here; the CPU branch retains USE_CUDA_MPI and J_NUM.
PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" USE_CUDA_MPI="${USE_CUDA_MPI}" \
    python3 -c "import makefile_and_run; makefile_and_run.makefile_TwoPunctureABE(jobs=${J_NUM})"
if [ $? -ne 0 ]; then echo "Error: TwoPunctureABE build failed!"; exit 1; fi

echo -e "   [Make] ABEGPU..."
make "${MAKE_ENV[@]}" -j"${J_NUM}" ABEGPU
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
