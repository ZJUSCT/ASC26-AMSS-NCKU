#!/bin/bash

# ============================================================
#  AMSS Profile Runner — Single & Multi-Node
# ============================================================
#  Usage: ./profile.sh [BACKEND] [MODE] [HOST_SPEC]
#
#  BACKEND   : cuda | intel | auto   (default: auto)
#  MODE      : single | multi | mps   (default: single)
#  HOST_SPEC : host1:slots,host2:slots  (multi mode; optional)
#              slots can be a number or 'auto' for GPU detection
#
#  Examples:
#    ./profile.sh cuda single                 # 1 node, 2 GPU procs
#    ./profile.sh cuda multi                  # multi, auto-detect GPUs
#    ./profile.sh cuda multi m602:1,m603:1    # multi, 1 proc per node
#    ./profile.sh cuda multi m602:auto,m603:auto  # multi, auto-detect
#
#  Environment overrides:
#    AMSS_HOSTS=m602:1,m603:1   Default host spec for multi mode
#    AMSS_NO_NVME=1             Skip NVMe staging, use NFS directly
# ============================================================

# ---- Cluster defaults (edit here for your environment) ----
DEFAULT_HOSTS="${AMSS_HOSTS:-m602:auto,m603:auto}"
TEMP_BASE="/dev/shm"
# -----------------------------------------------------------

echo "Job start at $(date)"
echo "Launcher: $(hostname)  PID: $$"

NFS_WORKDIR=$PWD
SESSION_ID=$$
NVME_WORKDIR="${TEMP_BASE}/$USER/amss_profile_${SESSION_ID}"
LOCAL_HOST=$(hostname -s 2>/dev/null || hostname | sed 's/\..*//')

# ======================== Args ========================
BACKEND=${1:-auto}
MODE=${2:-single}
HOST_SPEC=${3:-$DEFAULT_HOSTS}

STATE_FILE="${NFS_WORKDIR}/GW/.mpi_backend"
COMPILED_BACKEND=$(cat "$STATE_FILE" 2>/dev/null || echo "intel")
[ "$BACKEND" == "auto" ] && BACKEND=$COMPILED_BACKEND

USE_CUDA_MPI=0
[ "$BACKEND" == "cuda" ] && USE_CUDA_MPI=1

echo -e ">>> Backend: \033[33m$BACKEND\033[0m  Mode: \033[33m$MODE\033[0m"

# ================ Host Resolution (multi) =============
declare -a HOSTS=() SLOTS=()
TOTAL_PROCS=0

if [ "$MODE" == "multi" ]; then
    IFS=',' read -ra ENTRIES <<< "$HOST_SPEC"
    for entry in "${ENTRIES[@]}"; do
        h=${entry%%:*}
        s=${entry##*:}
        # Auto-detect slot count if omitted, 'auto', or same as hostname
        if [[ -z "$s" || "$s" == "$h" || "$s" == "auto" ]]; then
            if [ "$USE_CUDA_MPI" == "1" ]; then
                s=$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$h" \
                     "nvidia-smi -L 2>/dev/null | wc -l" 2>/dev/null || echo 1)
                echo "  Auto-detected $h → $s GPU(s)"
            else
                s=$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$h" \
                     "nproc" 2>/dev/null || echo 1)
                echo "  Auto-detected $h → $s CPU core(s)"
            fi
        fi
        HOSTS+=("$h")
        SLOTS+=("$s")
        TOTAL_PROCS=$((TOTAL_PROCS + s))
    done

    # Pre-flight SSH check
    echo "Pre-flight connectivity check..."
    for node in "${HOSTS[@]}"; do
        if [[ "$node" == "$LOCAL_HOST" ]]; then continue; fi
        if ! ssh -o BatchMode=yes -o ConnectTimeout=5 "$node" "true" 2>/dev/null; then
            echo "ERROR: Cannot reach $node via SSH. Aborting."
            exit 1
        fi
        echo "  $node: OK"
    done

    echo -e ">>> \033[35mMulti-Node\033[0m: $TOTAL_PROCS proc(s) across ${#HOSTS[@]} node(s)"
    for i in "${!HOSTS[@]}"; do
        echo "    ${HOSTS[$i]}: ${SLOTS[$i]} slot(s)"
    done
fi

# ================= Workspace Setup ====================
rm -rf GW/AMSS_NCKU_output/binary_output

setup_nvme_on() {
    local node=$1
    local cmd="mkdir -p '${NVME_WORKDIR}' && \
               cp -r '${NFS_WORKDIR}/GW' '${NVME_WORKDIR}/' && \
               mkdir -p '${NVME_WORKDIR}/profile'"
    if [[ "$node" == "$LOCAL_HOST" ]]; then
        echo "  [local] Staging GW → NVMe..."
        eval "$cmd"
    else
        echo "  [$node] Staging GW → NVMe via SSH..."
        ssh -o BatchMode=yes "$node" "$cmd"
    fi
}

if [ "${AMSS_NO_NVME:-0}" == "1" ]; then
    echo ">>> NVMe staging disabled (AMSS_NO_NVME=1). Using NFS."
    WORKDIR="${NFS_WORKDIR}/GW/AMSS_NCKU_output"
elif [ "$MODE" == "multi" ]; then
    echo ">>> Staging to NVMe on all nodes..."
    for node in "${HOSTS[@]}"; do setup_nvme_on "$node" & done
    wait
    WORKDIR="${NVME_WORKDIR}/GW/AMSS_NCKU_output"
else
    echo "Creating RAM disk workspace at: $NVME_WORKDIR"
    mkdir -p "$NVME_WORKDIR"
    cp -r "$NFS_WORKDIR/GW" "$NVME_WORKDIR/"
    mkdir -p "$NVME_WORKDIR/profile"
    WORKDIR="${NVME_WORKDIR}/GW/AMSS_NCKU_output"
fi

# ===================== Cleanup =========================
cleanup() {
    trap '' EXIT INT TERM
    echo "Cleaning up..."

    # Stop MPS daemon if running
    if pgrep -f nvidia-cuda-mps-control >/dev/null 2>&1; then
        echo "Stopping MPS daemon..."
        echo quit | nvidia-cuda-mps-control 2>/dev/null
    fi

    if [ "${AMSS_NO_NVME:-0}" == "1" ]; then
        echo "Job exit at $(date)"
        return
    fi

    if [ "$MODE" == "multi" ]; then
        echo "Syncing results from all nodes..."
        for node in "${HOSTS[@]}"; do
            (
            if [[ "$node" == "$LOCAL_HOST" ]]; then
                rsync -a --update "${NVME_WORKDIR}/GW/AMSS_NCKU_output/" \
                    "${NFS_WORKDIR}/GW/AMSS_NCKU_output/" 2>/dev/null
                rsync -a --update "${NVME_WORKDIR}/profile/" \
                    "${NFS_WORKDIR}/profile/" 2>/dev/null
                rm -rf "${NVME_WORKDIR}"
            else
                rsync -a --update -e ssh "${node}:${NVME_WORKDIR}/GW/AMSS_NCKU_output/" \
                    "${NFS_WORKDIR}/GW/AMSS_NCKU_output/" 2>/dev/null
                rsync -a --update -e ssh "${node}:${NVME_WORKDIR}/profile/" \
                    "${NFS_WORKDIR}/profile/" 2>/dev/null
                ssh -o BatchMode=yes "$node" "rm -rf '${NVME_WORKDIR}'" 2>/dev/null
            fi
            ) &
        done
        wait
        echo "All nodes synced and cleaned."
    else
        if [ -d "${NVME_WORKDIR}/GW" ]; then
            rsync -a --update "${NVME_WORKDIR}/GW/AMSS_NCKU_output/" \
                "${NFS_WORKDIR}/GW/AMSS_NCKU_output/"
            echo "Synced GW/AMSS_NCKU_output/ to NFS."
        fi
        if [ -d "${NVME_WORKDIR}/profile" ]; then
            rsync -a --update "${NVME_WORKDIR}/profile/" \
                "${NFS_WORKDIR}/profile/"
            echo "Synced profile/ to NFS."
        fi
        rm -rf "${NVME_WORKDIR}"
    fi
    echo "Job exit at $(date)"
}
trap cleanup EXIT INT TERM

# ============== 1. Environment Loading ================
. /home/jjsnam/spack/share/spack/setup-env.sh
spack load intel-oneapi-vtune
spack load intel-oneapi-compilers@2025.3.2
spack load cuda

source /home/jjsnam/anaconda3/etc/profile.d/conda.sh
conda activate AMSS

# ============== 2. MPI Backend Setup ==================
if [ "$USE_CUDA_MPI" == "1" ]; then
    source /home/jjsnam/hpcx/hpcx-init.sh
    hpcx_load

    export OMPI_MCA_opal_cuda_support=1
    export UCX_LOG_LEVEL=error

    # CUDA IPC enables direct P2P GPU-to-GPU copy, ~2x faster than
    # the cuda_copy staging path (GPU→Host→Host→GPU).  UCX internally
    # handles cudaMallocAsync memory through its own staging buffers.
    CUDA_IPC_TLS="shm,cuda_ipc,cuda_copy,rc,tcp"
    CUDA_NOIPC_TLS="rc,tcp,shm,cuda_copy"
    export UCX_TLS="${AMSS_NO_IPC:+$CUDA_NOIPC_TLS}"
    export UCX_TLS="${UCX_TLS:-$CUDA_IPC_TLS}"
else
    spack load intel-oneapi-mpi
    if [ "$MODE" == "multi" ]; then
        export I_MPI_FABRICS=shm:ofi
    else
        export I_MPI_FABRICS=shm
    fi
    export I_MPI_PIN_DOMAIN=core
    export I_MPI_DEBUG=0
fi

ulimit -s unlimited
export LD_LIBRARY_PATH=/home/jjsnam/spack/opt/spack/linux-icelake/cuda-13.0.2-nxiq75wz7g54wiu5ublimzvgspxrweit/lib64:${LD_LIBRARY_PATH}

cd "$WORKDIR"

TS=$(date +"%Y%m%d_%H%M%S")
echo "Starting profile run in $WORKDIR ..."

# ============== 3. Launch ============================
if [ "$MODE" == "multi" ]; then
    echo -e "\n>>> [\033[35mMulti-Node\033[0m] $TOTAL_PROCS proc(s)"

    if [ "$USE_CUDA_MPI" == "1" ]; then
        # OpenMPI (HPC-X) hostfile format: host slots=N
        HOSTFILE="${NFS_WORKDIR}/hostfile_${SESSION_ID}"
        > "$HOSTFILE"
        for i in "${!HOSTS[@]}"; do
            echo "${HOSTS[$i]} slots=${SLOTS[$i]}" >> "$HOSTFILE"
        done
        echo "Hostfile ($HOSTFILE):"
        cat "$HOSTFILE"
        echo
        mpirun -np "$TOTAL_PROCS" --hostfile "$HOSTFILE" \
            -x LD_LIBRARY_PATH -x PATH \
            ./ABEGPU
        RC=$?
        if [ $RC -ne 0 ] && [ "$UCX_TLS" = "$CUDA_IPC_TLS" ]; then
            echo -e "\n\033[33m>>> IPC failed, retrying with cuda_copy...\033[0m"
            export UCX_TLS="$CUDA_NOIPC_TLS"
            mpirun -np "$TOTAL_PROCS" --hostfile "$HOSTFILE" \
                -x LD_LIBRARY_PATH -x PATH \
                ./ABEGPU
        fi
        rm -f "$HOSTFILE"
    else
        # Intel MPI: build -hosts string  host1,n1,host2,n2
        IMPI_HOSTS=""
        for i in "${!HOSTS[@]}"; do
            [ -n "$IMPI_HOSTS" ] && IMPI_HOSTS+=","
            IMPI_HOSTS+="${HOSTS[$i]},${SLOTS[$i]}"
        done
        echo "Intel MPI hosts: $IMPI_HOSTS"
        mpirun -hosts "$IMPI_HOSTS" -np "$TOTAL_PROCS" ./ABEGPU
    fi

elif [ "$MODE" == "mps" ]; then
    echo -e "\n>>> [\033[36mSingle GPU (GPU1) — 2 procs via MPS\033[0m]"

    # MPS server binds to GPU1; clients must NOT set CUDA_VISIBLE_DEVICES
    export CUDA_VISIBLE_DEVICES=1
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
    export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log
    mkdir -p "$CUDA_MPS_LOG_DIRECTORY" 2>/dev/null

    echo "Starting MPS daemon on GPU1..."
    nvidia-cuda-mps-control -d
    sleep 1
    echo "start_server -uid $(id -u)" | nvidia-cuda-mps-control 2>&1
    sleep 1

    unset CUDA_VISIBLE_DEVICES

    if [ "$USE_CUDA_MPI" == "1" ]; then
        echo -e "  MPI: [\033[32mHPC-X (OpenMPI)\033[0m]"
        mpirun -np 2 -x CUDA_MPS_PIPE_DIRECTORY ./ABEGPU
        RC=$?
        if [ $RC -ne 0 ] && [ "$UCX_TLS" = "$CUDA_IPC_TLS" ]; then
            echo -e "\n\033[33m>>> IPC failed, retrying with cuda_copy...\033[0m"
            export UCX_TLS="$CUDA_NOIPC_TLS"
            mpirun -np 2 -x CUDA_MPS_PIPE_DIRECTORY ./ABEGPU
        fi
    else
        echo -e "  MPI: [\033[34mIntel MPI\033[0m]"
        mpirun -bootstrap fork -np 2 ./ABEGPU
    fi

    echo "Stopping MPS daemon..."
    echo quit | nvidia-cuda-mps-control

elif [ "$USE_CUDA_MPI" == "1" ]; then
    echo -e "\n>>> [\033[32mCUDA-Aware MPI (HPC-X)\033[0m] Single Node"
    mpirun -np 2 ./ABEGPU
    RC=$?
    if [ $RC -ne 0 ] && [ "$UCX_TLS" = "$CUDA_IPC_TLS" ]; then
        echo -e "\n\033[33m>>> IPC failed, retrying with cuda_copy...\033[0m"
        export UCX_TLS="$CUDA_NOIPC_TLS"
        mpirun -np 2 ./ABEGPU
    fi
else
    echo -e "\n>>> [\033[34mIntel MPI (CPU Staging)\033[0m]"
    mpirun -bootstrap fork -np 1 ./ABEGPU
fi

# ==================== Profiling Command Archive =================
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
