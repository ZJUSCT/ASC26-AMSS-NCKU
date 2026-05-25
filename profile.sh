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
#    AMSS_RANK_WEIGHTS="1.5,1.0"  Per-rank partition weights (heterogeneous GPU). e.g.
#                                  H100+A100 try 1.314 (hw probe), measured 1.22, or 1.5-2 for stronger tilt.
#    AMSS_WEIGHTED_PARTITION=0  Disable weighted partition entirely (default 1).
#    AMSS_FORCE_1D=0            Disable nxyz=(cpusize,1,1) override (default 1).
# ============================================================

# ---- Cluster defaults (edit here for your environment) ----
# Single-node host m701.clusters.zjusct.io with one A100-PCIE-40GB.
DEFAULT_HOSTS="${AMSS_HOSTS:-m701:auto}"
TEMP_BASE="/dev/shm"
# -----------------------------------------------------------

# --- Environment retargeted to host m701.clusters.zjusct.io (single A100) ---
AMSS_STACK_ROOT=${AMSS_STACK_ROOT:-/home/jjsnam}
SPACK_ROOT=${SPACK_ROOT:-${AMSS_STACK_ROOT}/spack}
HPCX_ROOT=${HPCX_ROOT:-${AMSS_STACK_ROOT}/hpcx}
AMSS_COMPILER_SPEC=${AMSS_COMPILER_SPEC:-intel-oneapi-compilers@2025.3.2}
AMSS_MPI_SPEC=${AMSS_MPI_SPEC:-intel-oneapi-mpi@2021.17.2}
AMSS_CUDA_SPEC=${AMSS_CUDA_SPEC:-cuda@13.0.2}
AMSS_VTUNE_SPEC=${AMSS_VTUNE_SPEC:-intel-oneapi-vtune@2025.8.1}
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
    spack load "${AMSS_VTUNE_SPEC}" || exit 1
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
        export UCX_LOG_LEVEL="${UCX_LOG_LEVEL:-error}"

        # CUDA IPC enables direct P2P GPU-to-GPU copy, ~2x faster than
        # the cuda_copy staging path (GPU→Host→Host→GPU).  UCX internally
        # handles cudaMallocAsync memory through its own staging buffers.
        if [ "$MODE" == "multi" ]; then
            # MPI-bound GPU buffers now go through GPUManager::allocate_comm_buffer,
            # which is backed by synchronous cudaMalloc. The VA->PA mapping is
            # stable for the lifetime of the buffer, so IB memory-region
            # registration is safe; GDR is on by default for multi-node CUDA.
            #
            # Preflight: nvidia_peermem is required for IB to register GPU
            # memory regions on this kernel. If it's not loaded on the local
            # node, fall back to host-staged transport rather than crashing
            # at runtime with "Local protection error synd 0x4".
            if [ "${AMSS_GDR:-1}" == "1" ]; then
                if ! lsmod 2>/dev/null | grep -q '^nvidia_peermem '; then
                    echo -e "[\033[33m  Warning: nvidia_peermem module not loaded on $(hostname); disabling GDR (set AMSS_GDR=0 to silence, or 'sudo modprobe nvidia_peermem')\033[0m]"
                    AMSS_GDR=0
                fi
            fi

            if [ "${AMSS_GDR:-1}" == "1" ]; then
                echo "  AMSS_GDR=1: GPU Direct RDMA enabled (cudaMalloc-backed comm pool)"
                CUDA_IPC_TLS="self,shm,cuda_ipc,cuda_copy,rc_mlx5,tcp"
                CUDA_NOIPC_TLS="self,shm,cuda_copy,rc_mlx5,tcp"
                export UCX_IB_GPU_DIRECT_RDMA="${UCX_IB_GPU_DIRECT_RDMA:-try}"
            else
                echo "  AMSS_GDR=0: GDR disabled, using host-staged cuda_copy"
                CUDA_IPC_TLS="self,shm,cuda_ipc,cuda_copy,rc,tcp"
                CUDA_NOIPC_TLS="self,shm,cuda_copy,rc,tcp"
                export UCX_IB_GPU_DIRECT_RDMA="${UCX_IB_GPU_DIRECT_RDMA:-no}"
            fi

            # Per-host UCX_TLS selection. Some nodes (e.g. a800: H100+A100 across
            # NUMA) have intra-node P2P "NS" — leaving cuda_ipc in TLS makes UCX
            # still pick it, then the driver host-bounces every transfer under a
            # shared lock, costing 0.5s/step. We export both candidate TLS lists
            # plus a comma-separated AMSS_NOIPC_HOSTS, and the per-rank wrapper
            # (built below in the launch section) chooses CUDA_NOIPC_TLS on those
            # hosts and CUDA_IPC_TLS everywhere else.
            export AMSS_TLS_IPC="$CUDA_IPC_TLS"
            export AMSS_TLS_NOIPC="$CUDA_NOIPC_TLS"
            export AMSS_NOIPC_HOSTS="${AMSS_NOIPC_HOSTS:-a800}"
        else
            # Single-node 2-proc path. cuda_ipc gives direct GPU→GPU PCIe P2P
            # copy when the hardware supports it (nvidia-smi topo -p2p r → OK).
            # When P2P is "NS" — e.g., mixed-arch H100+A100 on a800 — UCX still
            # selects cuda_ipc, but the driver internally host-bounces each
            # transfer and holds a shared lock, costing ~0.5s/step (measured
            # 15.9s vs 5.8s for a 20-step bench). So we probe and strip
            # cuda_ipc when no GPU pair reports OK.
            CUDA_IPC_TLS="self,shm,cuda_ipc,cuda_copy"
            CUDA_NOIPC_TLS="self,shm,cuda_copy"
            if [ -z "${AMSS_NO_IPC:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
                if ! nvidia-smi topo -p2p r 2>/dev/null \
                    | awk '/^ ?GPU[0-9]+/ {for(i=2;i<=NF;i++) if($i=="OK"){found=1; exit}} END{exit !found}'; then
                    echo "  P2P unavailable on $(hostname) (no OK pair); disabling cuda_ipc TLS"
                    AMSS_NO_IPC=1
                fi
            fi
        fi
        export UCX_TLS="${AMSS_NO_IPC:+$CUDA_NOIPC_TLS}"
        export UCX_TLS="${UCX_TLS:-$CUDA_IPC_TLS}"
    else
        spack load "${AMSS_MPI_SPEC}" || exit 1
        export MPI_DIR="${MPI_DIR:-$(spack location -i "${AMSS_MPI_SPEC}")/mpi/latest}"
        if [ "$MODE" == "multi" ]; then
            export I_MPI_FABRICS=shm:ofi
        else
            export I_MPI_FABRICS=shm
        fi
        export I_MPI_PIN_DOMAIN=core
        export I_MPI_DEBUG=0
    fi
}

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
                # Filter for actual "GPU N:" lines — on nodes without an NVIDIA
                # driver, nvidia-smi prints its error to stdout and wc -l would
                # otherwise misreport a fake GPU count.
                s=$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$h" \
                     "nvidia-smi -L 2>/dev/null | grep -c '^GPU '" 2>/dev/null || echo 0)
                if [ "${s:-0}" -eq 0 ] 2>/dev/null; then
                    echo "  ERROR: $h reports 0 NVIDIA GPUs. Aborting."
                    exit 1
                fi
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
    echo ">>> Staging to /dev/shm on all nodes..."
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

if [ ! -f "${WORKDIR}/input.par" ] && [ -f "${NFS_WORKDIR}/input.par" ]; then
    cp "${NFS_WORKDIR}/input.par" "${WORKDIR}/input.par"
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
load_base_env
load_python_env

# ============== 2. MPI Backend Setup ==================
setup_mpi_backend

ulimit -s unlimited

cd "$WORKDIR" || exit

mkdir -p binary_output

TS=$(date +"%Y%m%d_%H%M%S")
echo "Starting profile run in $WORKDIR ..."

# ============== 3. Profiler Setup =====================
# AMSS_PROFILE selects how (or whether) to wrap each MPI rank.
#   unset / 0 / off : no profiler (default — bare run)
#   nsys, nsys-mpi  : Nsight Systems, trace MPI + CUDA + NVTX  (recommended)
#   nsys-light      : Nsight Systems, MPI + osrt only (lowest overhead, MPI focus)
#
# Reports land in profile/nsys_${MODE}_${TS}/rank_<R>.nsys-rep on NFS so
# multi-node ranks share one directory automatically.
APP_LAUNCHER=()
PROFILE_REPORT_DIR=""
case "${AMSS_PROFILE:-}" in
    ""|0|off)
        ;;
    nsys|nsys-mpi|nsys-light)
        if ! command -v nsys >/dev/null 2>&1; then
            echo "Error: AMSS_PROFILE=${AMSS_PROFILE} but 'nsys' is not on PATH."
            echo "       Ensure CUDA toolkit is loaded (spack load ${AMSS_CUDA_SPEC})."
            exit 1
        fi
        PROFILE_REPORT_DIR="${NFS_WORKDIR}/profile/nsys_${MODE}_${TS}"
        mkdir -p "$PROFILE_REPORT_DIR"
        if [ "$AMSS_PROFILE" = "nsys-light" ]; then
            NSYS_TRACE="mpi,osrt"
        else
            NSYS_TRACE="mpi,cuda,nvtx,osrt"
        fi
        echo -e ">>> Profiler: [\033[33mnsys\033[0m] trace=${NSYS_TRACE}  out=${PROFILE_REPORT_DIR}"
        APP_LAUNCHER=(nsys profile
            --trace="${NSYS_TRACE}"
            --mpi-impl=openmpi
            --sample=none --cpuctxsw=none
            --force-overwrite=true
            --stats=false
            -o "${PROFILE_REPORT_DIR}/rank_%q{OMPI_COMM_WORLD_RANK}")
        ;;
    vtune|vtune-hotspots|vtune-mpi)
        if ! command -v vtune >/dev/null 2>&1; then
            echo "Error: AMSS_PROFILE=${AMSS_PROFILE} but 'vtune' is not on PATH."
            echo "       Ensure VTune is loaded (spack load ${AMSS_VTUNE_SPEC})."
            exit 1
        fi
        PROFILE_REPORT_DIR="${NFS_WORKDIR}/profile/vtune_${MODE}_${TS}"
        mkdir -p "$PROFILE_REPORT_DIR"
        # VTune appends ".<host>.<rank>" to -r when run under mpirun with -trace-mpi,
        # so per-rank dirs end up as ${PROFILE_REPORT_DIR}/rank.<host>.<rank>.
        # Note: -trace-mpi has full ITAC fidelity only on Intel MPI. With OpenMPI/HPC-X
        # (CUDA backend) it falls back to basic PMPI counters — function counts but
        # no message-size or wait-time breakdown.
        if [ "$USE_CUDA_MPI" == "1" ]; then
            echo -e ">>> Profiler: [\033[33mvtune\033[0m] hotspots+trace-mpi (OpenMPI: \033[33mlimited MPI trace\033[0m)  out=${PROFILE_REPORT_DIR}"
        else
            echo -e ">>> Profiler: [\033[33mvtune\033[0m] hotspots+trace-mpi (Intel MPI: full ITAC)  out=${PROFILE_REPORT_DIR}"
        fi
        # Preflight: VTune driverless sampling needs perf_event_paranoid <= 1.
        PARANOID=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo 4)
        if [ "$PARANOID" -gt 1 ] 2>/dev/null; then
            echo -e "  \033[33mWarning\033[0m: perf_event_paranoid=${PARANOID} on $(hostname); hotspots may lack kernel/stack data."
            echo "           To fix:  sudo sysctl -w kernel.perf_event_paranoid=0"
        fi
        # sampling-mode=sw → user-mode software sampling via Linux perf. Required on
        # AMD CPUs (VTune's hw/PMU sampling is Intel-only). On zen5 (EPYC 9xxx) even
        # sw mode may fail if VTune doesn't recognize the CPU model — in that case
        # fall back to `perf record` / AMD uProf.
        APP_LAUNCHER=(vtune -collect hotspots
            -knob sampling-mode=sw
            -trace-mpi
            -r "${PROFILE_REPORT_DIR}/rank"
            --)
        ;;
    *)
        echo "Error: unknown AMSS_PROFILE=${AMSS_PROFILE} (use: nsys | nsys-mpi | nsys-light | vtune)"
        exit 1
        ;;
esac

# ============== 4. Launch ============================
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

        # Per-rank wrapper: chooses UCX_TLS based on hostname. Nodes listed in
        # AMSS_NOIPC_HOSTS (default: a800) get CUDA_NOIPC_TLS — no cuda_ipc —
        # because their intra-node GPU pair is non-P2P (cross-NUMA / mixed-arch),
        # which makes UCX's cuda_ipc transport fall back to a host-locked bounce
        # path that's ~10x slower than just using cuda_copy directly.
        TLS_WRAPPER="${NFS_WORKDIR}/.tls_wrapper_${SESSION_ID}.sh"
        cat > "$TLS_WRAPPER" <<'WRAP_EOF'
#!/bin/bash
H=$(hostname -s 2>/dev/null || hostname | sed 's/\..*//')
IFS=',' read -ra _NOIPC <<< "${AMSS_NOIPC_HOSTS:-}"
_use_noipc=0
for h in "${_NOIPC[@]}"; do [ "$h" = "$H" ] && _use_noipc=1; done
if [ "$_use_noipc" = "1" ] && [ -n "${AMSS_TLS_NOIPC:-}" ]; then
    export UCX_TLS="$AMSS_TLS_NOIPC"
else
    export UCX_TLS="${AMSS_TLS_IPC:-$UCX_TLS}"
fi
exec "$@"
WRAP_EOF
        chmod +x "$TLS_WRAPPER"
        echo "  TLS wrapper: per-host UCX_TLS (NOIPC on: ${AMSS_NOIPC_HOSTS:-<none>})"

        # --prefix: remote ssh login does NOT have HPC-X on PATH, so orted
        #   can't be found without telling mpirun where it lives.
        # --wdir: remote ranks default to $HOME; force them into the staged
        #   /dev/shm dir so ./ABEGPU resolves on every node.
        # -x FOO: forward env vars to remote ranks. LD_LIBRARY_PATH/PATH bring
        #   the spack+hpcx stack; OMPI_*/CUDA_* configure MPI and CUDA. UCX_TLS
        #   is intentionally NOT forwarded here — the wrapper sets it per host
        #   from AMSS_TLS_IPC / AMSS_TLS_NOIPC / AMSS_NOIPC_HOSTS.
        MPI_RUN=(mpirun -np "$TOTAL_PROCS" --hostfile "$HOSTFILE"
            --prefix "$MPI_DIR"
            --wdir "$WORKDIR"
            -x LD_LIBRARY_PATH -x PATH
            -x OMPI_MCA_opal_cuda_support
            -x CUDA_HOME -x CUDA_DIR
            -x AMSS_TLS_IPC -x AMSS_TLS_NOIPC -x AMSS_NOIPC_HOSTS
            -x AMSS_RANK_WEIGHTS -x AMSS_WEIGHTED_PARTITION -x AMSS_FORCE_1D
            -x AMSS_SYNC_PIPELINED)
        while IFS= read -r ucx_var; do
            # Skip UCX_TLS — the wrapper sets it per host. Forward everything else.
            [ "$ucx_var" = "UCX_TLS" ] && continue
            MPI_RUN+=(-x "$ucx_var")
        done < <(compgen -v UCX_)
        "${MPI_RUN[@]}" "$TLS_WRAPPER" "${APP_LAUNCHER[@]}" ./ABEGPU
        RC=$?
        if [ $RC -ne 0 ] && [ -n "${AMSS_TLS_IPC:-}" ] && [ "${AMSS_TLS_NOIPC:-}" != "$AMSS_TLS_IPC" ]; then
            echo -e "\n\033[33m>>> IPC failed, retrying with cuda_copy on every host...\033[0m"
            # Force NOIPC everywhere by making the wrapper see every host as noipc
            AMSS_NOIPC_HOSTS_RETRY=$(printf '%s,' "${HOSTS[@]}" | sed 's/,$//')
            AMSS_NOIPC_HOSTS="$AMSS_NOIPC_HOSTS_RETRY" \
                "${MPI_RUN[@]}" "$TLS_WRAPPER" "${APP_LAUNCHER[@]}" ./ABEGPU
        fi
        rm -f "$HOSTFILE" "$TLS_WRAPPER"
    else
        # Intel MPI multi-node: use machinefile with `host:slots` lines.
        # The previous `-hosts host,n,host,n` was MPICH-style and not valid for
        # Intel MPI's Hydra launcher, which expects `host:slots` per entry.
        MACHINEFILE="${NFS_WORKDIR}/machinefile_${SESSION_ID}"
        > "$MACHINEFILE"
        for i in "${!HOSTS[@]}"; do
            echo "${HOSTS[$i]}:${SLOTS[$i]}" >> "$MACHINEFILE"
        done
        echo "Intel MPI machinefile ($MACHINEFILE):"
        cat "$MACHINEFILE"
        echo
        mpirun -bootstrap ssh -machinefile "$MACHINEFILE" \
            -np "$TOTAL_PROCS" -wdir "$WORKDIR" "${APP_LAUNCHER[@]}" ./ABEGPU
        rm -f "$MACHINEFILE"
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
        mpirun -np 2 -x CUDA_MPS_PIPE_DIRECTORY "${APP_LAUNCHER[@]}" ./ABEGPU
        RC=$?
        if [ $RC -ne 0 ] && [ "$UCX_TLS" = "$CUDA_IPC_TLS" ]; then
            echo -e "\n\033[33m>>> IPC failed, retrying with cuda_copy...\033[0m"
            export UCX_TLS="$CUDA_NOIPC_TLS"
            mpirun -np 2 -x CUDA_MPS_PIPE_DIRECTORY "${APP_LAUNCHER[@]}" ./ABEGPU
        fi
    else
        echo -e "  MPI: [\033[34mIntel MPI\033[0m]"
        mpirun -bootstrap fork -np 2 "${APP_LAUNCHER[@]}" ./ABEGPU
    fi

    echo "Stopping MPS daemon..."
    echo quit | nvidia-cuda-mps-control

elif [ "$USE_CUDA_MPI" == "1" ]; then
    echo -e "\n>>> [\033[32mCUDA-Aware MPI (HPC-X)\033[0m] Single Node"
    mpirun -np 2 "${APP_LAUNCHER[@]}" ./ABEGPU
    RC=$?
    if [ $RC -ne 0 ] && [ "$UCX_TLS" = "$CUDA_IPC_TLS" ]; then
        echo -e "\n\033[33m>>> IPC failed, retrying with cuda_copy...\033[0m"
        export UCX_TLS="$CUDA_NOIPC_TLS"
        mpirun -np 2 "${APP_LAUNCHER[@]}" ./ABEGPU
    fi
else
    echo -e "\n>>> [\033[34mIntel MPI (CPU Staging)\033[0m]"
    mpirun -bootstrap fork -np 1 "${APP_LAUNCHER[@]}" ./ABEGPU
fi

# ============== 5. Post-Run MPI Summary ==============
# When nsys was used, dump per-rank MPI time and a quick communication-share
# estimate so we don't have to open the GUI to see the headline number.
if [ -n "$PROFILE_REPORT_DIR" ]; then
    case "${AMSS_PROFILE:-}" in
        nsys|nsys-mpi|nsys-light)
            echo
            echo -e ">>> [\033[33mnsys summary\033[0m] $PROFILE_REPORT_DIR"
            shopt -s nullglob
            REPS=("$PROFILE_REPORT_DIR"/rank_*.nsys-rep)
            shopt -u nullglob
            if [ ${#REPS[@]} -eq 0 ]; then
                echo "  No .nsys-rep files produced — check for nsys errors above."
            else
                for rep in "${REPS[@]}"; do
                    echo
                    echo "=== $(basename "$rep") ==="
                    nsys stats --report mpi_event_sum --format table --force-export=true "$rep" 2>&1 \
                        | sed -n '/Time/,$p' | head -25 || true
                done
                echo
                echo "  Full reports: ${PROFILE_REPORT_DIR}/"
                echo "  Open in GUI:  nsys-ui ${PROFILE_REPORT_DIR}/rank_0.nsys-rep"
            fi
            ;;
        vtune|vtune-hotspots|vtune-mpi)
            echo
            echo -e ">>> [\033[33mvtune summary\033[0m] $PROFILE_REPORT_DIR"
            shopt -s nullglob
            VRES=("$PROFILE_REPORT_DIR"/rank.*)
            shopt -u nullglob
            if [ ${#VRES[@]} -eq 0 ]; then
                echo "  No vtune result dirs produced — check for errors above."
            else
                for r in "${VRES[@]}"; do
                    [ -d "$r" ] || continue
                    echo
                    echo "=== $(basename "$r") ==="
                    vtune -report hotspots -r "$r" -format text -group-by function 2>/dev/null \
                        | head -20 || true
                done
                echo
                echo "  Full reports: ${PROFILE_REPORT_DIR}/"
                echo "  Open in GUI:  vtune-gui ${PROFILE_REPORT_DIR}/rank.<host>.0"
                echo "  CLI summary:  vtune -report summary -r ${PROFILE_REPORT_DIR}/rank.<host>.0"
            fi
            ;;
    esac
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
