// GPU V-cycles for the local handwritten AMG. Hierarchy construction stays on
// the CPU. Multicolor Gauss-Seidel deliberately changes the serial GS ordering;
// the original spectral residual remains the acceptance criterion for a solve.
#include "MiniAMGCuda.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void checked(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("MiniAMG CUDA: ") + operation +
                                 ": " + cudaGetErrorString(status));
}
template<class T> void allocate(T*& pointer, size_t count) {
    if (count) checked(cudaMalloc(reinterpret_cast<void**>(&pointer), count * sizeof(T)), "allocate");
}
template<class T> void upload(T*& destination, const T* source, size_t count) {
    allocate(destination, count);
    if (count) checked(cudaMemcpy(destination, source, count * sizeof(T), cudaMemcpyHostToDevice), "upload hierarchy");
}
struct DeviceMatrix {
    int n = 0;
    int* row = nullptr;
    int* col = nullptr;
    double* value = nullptr;
    double* inv = nullptr;
    DeviceMatrix() = default;
    DeviceMatrix(const DeviceMatrix&) = delete;
    DeviceMatrix& operator=(const DeviceMatrix&) = delete;
    ~DeviceMatrix() { cudaFree(row); cudaFree(col); cudaFree(value); cudaFree(inv); }
    void init(const MiniAMGCudaCSR& host) {
        n = host.rows;
        upload(row, host.row, n + 1);
        upload(col, host.col, host.row[n]);
        upload(value, host.value, host.row[n]);
        if (host.inverse_diagonal) upload(inv, host.inverse_diagonal, n);
    }
};
struct DeviceLevel {
    DeviceMatrix A, P, R;
    int* colored_rows = nullptr;
    int* device_color_offsets = nullptr;
    std::vector<int> color_offsets;
    double* rhs = nullptr;
    double* u = nullptr;
    double* residual = nullptr;
    ~DeviceLevel() {
        cudaFree(colored_rows); cudaFree(device_color_offsets);
        cudaFree(rhs); cudaFree(u); cudaFree(residual);
    }
};

// Color the structural union A + A^T, including weak connections. No two rows
// updated by the same kernel may read each other's solution components, even
// when the matrix is nonsymmetric. Explicit zeros are harmless extra edges.
void color(DeviceLevel& device, const MiniAMGCudaCSR& matrix, int split = -1) {
    const int n = matrix.rows;
    std::vector<std::vector<int>> incoming(n);
    for (int row = 0; row < n; ++row)
        for (int p = matrix.row[row]; p < matrix.row[row + 1]; ++p) {
            const int column = matrix.col[p];
            if (column < 0 || column >= n) throw std::runtime_error("MiniAMG CUDA: invalid column");
            if (column != row) incoming[column].push_back(row);
        }
    std::vector<int> colors(n, -1), seen(n, -1);
    int color_count = 0;
    for (int row = 0; row < n; ++row) {
        for (int p = matrix.row[row]; p < matrix.row[row + 1]; ++p) {
            const int other = colors[matrix.col[p]];
            if (other >= 0) seen[other] = row;
        }
        for (int neighbor : incoming[row])
            if (colors[neighbor] >= 0) seen[colors[neighbor]] = row;
        int selected = 0;
        while (seen[selected] == row) ++selected;
        colors[row] = selected;
        color_count = std::max(color_count, selected + 1);
    }
    device.color_offsets.assign(color_count + 1, 0);
    for (int selected : colors) ++device.color_offsets[selected + 1];
    for (int c = 0; c < color_count; ++c)
        device.color_offsets[c + 1] += device.color_offsets[c];
    std::vector<int> order(n), next(device.color_offsets);
    for (int row = 0; row < n; ++row) order[next[colors[row]]++] = row;
    if (split >= 0)
        for (int c = 0; c < color_count; ++c) {
            int primary = 0, peer = 0;
            for (int p = device.color_offsets[c]; p < device.color_offsets[c + 1]; ++p)
                if (order[p] < split) ++primary; else ++peer;
            std::printf("MINIAMG_CUDA_PARTITION color=%d primary_rows=%d peer_rows=%d\n", c, primary, peer);
        }
    upload(device.colored_rows, order.data(), order.size());
    upload(device.device_color_offsets, device.color_offsets.data(), device.color_offsets.size());
}

__global__ void colored_gs(int count, const int* order, const int* row,
                           const int* col, const double* values, const double* inv,
                           const double* rhs, double* u) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int r = order[index];
    double sum = rhs[r];
    for (int p = row[r]; p < row[r + 1]; ++p)
        if (col[p] != r) sum -= values[p] * u[col[p]];
    u[r] = sum * inv[r];
}
// The two devices update disjoint owned rows of the SAME color. Both begin
// each color with identical u, so this preserves multicolor GS dependencies.
__global__ void partitioned_colored_gs(int count, const int* order, const int* row,
                                      const int* col, const double* values, const double* inv,
                                      const double* rhs, double* u, int first, int last) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int r = order[index];
    if (r < first || r >= last) return;
    double sum = rhs[r];
    for (int p = row[r]; p < row[r + 1]; ++p)
        if (col[p] != r) sum -= values[p] * u[col[p]];
    u[r] = sum * inv[r];
}
// Small coarse levels have little work per color. Keep their solution in
// shared memory and perform the identical color sequence inside one CTA,
// avoiding hundreds of separate tiny kernels and graph scheduling edges.
// Every structural edge crosses colors, so in-color updates remain independent.
template<int Lanes>
__global__ void small_colored_gs(int n, int color_count, const int* offsets,
                                const int* order, const int* row, const int* col,
                                const double* values, const double* inv,
                                const double* rhs, double* u, int sweeps,
                                int relax_type, bool zero_initial) {
    extern __shared__ double shared_u[];
    for (int r = threadIdx.x; r < n; r += blockDim.x)
        shared_u[r] = zero_initial ? 0.0 : u[r];
    __syncthreads();
    const int lane = threadIdx.x % Lanes;
    const int group = threadIdx.x / Lanes;
    const int groups = blockDim.x / Lanes;
    for (int sweep = 0; sweep < sweeps; ++sweep)
        for (int position = 0; position < color_count; ++position) {
            const int color = (relax_type == 3 && sweep % 2)
                                ? color_count - 1 - position : position;
            // Dense coarse rows have about 80--100 entries, but often fewer
            // than 16 rows in a color. Cooperate on each dot product instead
            // of leaving almost the entire CTA idle. All lanes, including
            // groups beyond the color's end, participate in every shuffle.
            for (int begin = offsets[color]; begin < offsets[color + 1]; begin += groups) {
                const int index = begin + group;
                const bool active = index < offsets[color + 1];
                const int r = active ? order[index] : 0;
                double sum = 0.0;
                if (active)
                    for (int p = row[r] + lane; p < row[r + 1]; p += Lanes)
                        if (col[p] != r) sum += values[p] * shared_u[col[p]];
                for (int offset = Lanes / 2; offset > 0; offset /= 2)
                    sum += __shfl_down_sync(0xffffffffu, sum, offset, Lanes);
                if (active && lane == 0) shared_u[r] = (rhs[r] - sum) * inv[r];
            }
            __syncthreads();
        }
    for (int r = threadIdx.x; r < n; r += blockDim.x) u[r] = shared_u[r];
}
__global__ void serial_coarse(int n, const int* row, const int* col,
                              const double* values, const double* inv,
                              const double* rhs, double* u) {
    for (int r = 0; r < n; ++r) u[r] = 0.0;
    for (int sweep = 0; sweep < 5; ++sweep)
        for (int index = 0; index < n; ++index) {
            const int r = (sweep % 2 == 0) ? index : n - 1 - index;
            double sum = rhs[r];
            for (int p = row[r]; p < row[r + 1]; ++p)
                if (col[p] != r) sum -= values[p] * u[col[p]];
            u[r] = sum * inv[r];
        }
}
// mode 0: y = A*x; mode 1: y = rhs-A*x; mode 2: y += A*x.
__global__ void sparse_product(int n, const int* row, const int* col,
                               const double* values, const double* x,
                               const double* rhs, double* y, int mode) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    double sum = 0.0;
    for (int p = row[r]; p < row[r + 1]; ++p) sum += values[p] * x[col[p]];
    if (mode == 1) y[r] = rhs[r] - sum;
    else if (mode == 2) y[r] += sum;
    else y[r] = sum;
}
void product(const DeviceMatrix& A, const double* x, const double* rhs,
             double* result, int mode, cudaStream_t stream) {
    sparse_product<<<(A.n + 127) / 128, 128, 0, stream>>>
        (A.n, A.row, A.col, A.value, x, rhs, result, mode);
}
void smooth(DeviceLevel& level, int sweeps, int relax_type, cudaStream_t stream,
            bool zero_initial = false) {
    const auto& offsets = level.color_offsets;
    const int colors = static_cast<int>(offsets.size()) - 1;
    if (level.A.n <= 4096) {
        // The smallest levels have only a handful of rows per color. Full
        // warps suit those rows; groups of eight expose more row parallelism
        // on the larger coarse levels. Reduction stays in FP64.
        if (level.A.n <= 1024)
            small_colored_gs<32><<<1, 256, level.A.n * sizeof(double), stream>>>
                (level.A.n, colors, level.device_color_offsets, level.colored_rows,
                 level.A.row, level.A.col, level.A.value, level.A.inv, level.rhs,
                 level.u, sweeps, relax_type, zero_initial);
        else
            small_colored_gs<8><<<1, 256, level.A.n * sizeof(double), stream>>>
                (level.A.n, colors, level.device_color_offsets, level.colored_rows,
                 level.A.row, level.A.col, level.A.value, level.A.inv, level.rhs,
                 level.u, sweeps, relax_type, zero_initial);
        return;
    }
    if (zero_initial)
        checked(cudaMemsetAsync(level.u, 0, level.A.n * sizeof(double), stream), "zero coarse solution");
    for (int sweep = 0; sweep < sweeps; ++sweep)
        for (int position = 0; position < colors; ++position) {
            const int c = (relax_type == 3 && sweep % 2) ? colors - 1 - position : position;
            const int count = offsets[c + 1] - offsets[c];
            colored_gs<<<(count + 127) / 128, 128, 0, stream>>>
                (count, level.colored_rows + offsets[c], level.A.row,
                 level.A.col, level.A.value, level.A.inv, level.rhs, level.u);
        }
}
} // namespace

struct MiniAMGCuda {
    std::vector<std::unique_ptr<DeviceLevel>> levels;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    double* host_rhs = nullptr;
    double* host_solution = nullptr;
    int sweeps = 2;
    int relax_type = 3;
    int device = -1;
    int peer_device = -1, split = 0;
    bool pair_failed = false;
    std::unique_ptr<DeviceLevel> peer_finest;
    cudaStream_t peer_stream = nullptr;
    cudaEvent_t primary_ready = nullptr, peer_ready = nullptr;
    ~MiniAMGCuda() {
        int previous_device = -1;
        const bool restore_device = cudaGetDevice(&previous_device) == cudaSuccess &&
                                    device >= 0 && previous_device != device;
        if (restore_device) cudaSetDevice(device);
        if (stream) cudaStreamSynchronize(stream);
        if (peer_device >= 0) {
            cudaSetDevice(peer_device);
            if (peer_stream) cudaStreamSynchronize(peer_stream);
            peer_finest.reset();
            if (peer_ready) cudaEventDestroy(peer_ready);
            if (peer_stream) cudaStreamDestroy(peer_stream);
            cudaSetDevice(device);
        }
        if (primary_ready) cudaEventDestroy(primary_ready);
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
        levels.clear();
        cudaFreeHost(host_rhs); cudaFreeHost(host_solution);
        if (stream) cudaStreamDestroy(stream);
        if (restore_device) cudaSetDevice(previous_device);
    }
    void synchronize_pair() {
        checked(cudaSetDevice(device), "select primary for barrier");
        checked(cudaStreamSynchronize(stream), "primary partition barrier");
        checked(cudaSetDevice(peer_device), "select peer for barrier");
        checked(cudaStreamSynchronize(peer_stream), "peer partition barrier");
        checked(cudaSetDevice(device), "restore primary after barrier");
    }
    void initialize_peer(const MiniAMGCudaCSR& matrix) {
        if (levels.size() < 2)
            throw std::invalid_argument("AMSS_TP_AMG_GPUS=2 requires at least two AMG levels");
        int devices = 0, primary_access = 0, peer_access = 0;
        checked(cudaGetDeviceCount(&devices), "count devices");
        if (devices < 2) throw std::runtime_error("AMSS_TP_AMG_GPUS=2 requires two visible CUDA devices");
        peer_device = device == 0 ? 1 : 0;
        checked(cudaDeviceCanAccessPeer(&primary_access, device, peer_device), "query primary peer access");
        checked(cudaDeviceCanAccessPeer(&peer_access, peer_device, device), "query reverse peer access");
        if (!primary_access || !peer_access)
            throw std::runtime_error("AMSS_TP_AMG_GPUS=2 requires bidirectional CUDA peer access; host staging is disabled");
        split = matrix.rows / 2;
        // Do not disable peer access in the destructor: it is device-global
        // and may also be used by another live solver or spectral backend.
        cudaError_t enabled = cudaDeviceEnablePeerAccess(peer_device, 0);
        if (enabled == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else checked(enabled, "enable primary peer access");
        checked(cudaEventCreateWithFlags(&primary_ready, cudaEventDisableTiming), "create primary ready event");
        checked(cudaSetDevice(peer_device), "select peer for setup");
        try {
            enabled = cudaDeviceEnablePeerAccess(device, 0);
            if (enabled == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else checked(enabled, "enable reverse peer access");
            checked(cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking), "create peer stream");
            checked(cudaEventCreateWithFlags(&peer_ready, cudaEventDisableTiming), "create peer ready event");
            peer_finest.reset(new DeviceLevel);
            peer_finest->A.init(matrix);
            color(*peer_finest, matrix, split);
            allocate(peer_finest->rhs, matrix.rows);
            allocate(peer_finest->u, matrix.rows);
            checked(cudaDeviceSynchronize(), "finish peer hierarchy uploads");
        } catch (...) {
            cudaSetDevice(device);
            throw;
        }
        checked(cudaSetDevice(device), "restore primary after peer setup");
        std::printf("MINIAMG_CUDA_DEVICES requested=2 primary=%d peer=%d p2p_primary_to_peer=%d p2p_peer_to_primary=%d finest_rows=%d primary_first=0 primary_last=%d peer_first=%d peer_last=%d coarse_device=%d\n",
                    device, peer_device, primary_access, peer_access, matrix.rows, split, split, matrix.rows, device);
    }
    void smooth_pair() {
        DeviceLevel& primary = *levels[0];
        DeviceLevel& peer = *peer_finest;
        const auto& offsets = primary.color_offsets;
        const int colors = static_cast<int>(offsets.size()) - 1;
        for (int sweep = 0; sweep < sweeps; ++sweep)
            for (int position = 0; position < colors; ++position) {
                const int c = (relax_type == 3 && sweep % 2) ? colors - 1 - position : position;
                const int count = offsets[c + 1] - offsets[c];
                checked(cudaSetDevice(device), "select primary partition");
                partitioned_colored_gs<<<(count + 127) / 128, 128, 0, stream>>>
                    (count, primary.colored_rows + offsets[c], primary.A.row, primary.A.col,
                     primary.A.value, primary.A.inv, primary.rhs, primary.u, 0, split);
                checked(cudaGetLastError(), "launch primary partition");
                checked(cudaEventRecord(primary_ready, stream), "record primary partition ready");
                checked(cudaSetDevice(peer_device), "select peer partition");
                partitioned_colored_gs<<<(count + 127) / 128, 128, 0, peer_stream>>>
                    (count, peer.colored_rows + offsets[c], peer.A.row, peer.A.col,
                     peer.A.value, peer.A.inv, peer.rhs, peer.u, split, primary.A.n);
                checked(cudaGetLastError(), "launch peer partition");
                checked(cudaEventRecord(peer_ready, peer_stream), "record peer partition ready");
                // Cross-device waits order the reads after the other GPU's
                // writes. The host barrier below also completes both reads
                // before either source half can be modified by the next color.
                checked(cudaStreamWaitEvent(peer_stream, primary_ready, 0), "peer waits for primary color");
                checked(cudaMemcpyPeerAsync(peer.u, peer_device, primary.u, device,
                                             size_t(split) * sizeof(double), peer_stream), "exchange primary owned half");
                checked(cudaSetDevice(device), "select primary exchange");
                checked(cudaStreamWaitEvent(stream, peer_ready, 0), "primary waits for peer color");
                checked(cudaMemcpyPeerAsync(primary.u + split, device, peer.u + split, peer_device,
                                             size_t(primary.A.n - split) * sizeof(double), stream), "exchange peer owned half");
                synchronize_pair();
            }
    }
    void coarse_correction() {
        DeviceLevel& finest = *levels[0];
        DeviceLevel& coarse = *levels[1];
        product(finest.A, finest.u, finest.rhs, finest.residual, 1, stream);
        product(finest.R, finest.residual, nullptr, coarse.rhs, 0, stream);
        checked(cudaMemsetAsync(coarse.u, 0, coarse.A.n * sizeof(double), stream), "zero coarse correction");
        vcycle(1);
        product(finest.P, coarse.u, nullptr, finest.u, 2, stream);
    }
    void apply_pair_work(const double* rhs, double* solution) {
        struct RestorePrimary {
            int device;
            ~RestorePrimary() { cudaSetDevice(device); }
        } restore{device};
        DeviceLevel& primary = *levels[0];
        const size_t bytes = size_t(primary.A.n) * sizeof(double);
        std::memcpy(host_rhs, rhs, bytes);
        checked(cudaMemcpyAsync(primary.rhs, host_rhs, bytes, cudaMemcpyHostToDevice, stream), "upload pair rhs");
        checked(cudaMemsetAsync(primary.u, 0, bytes, stream), "zero primary initial guess");
        checked(cudaEventRecord(primary_ready, stream), "record pair input ready");
        checked(cudaSetDevice(peer_device), "select peer input");
        checked(cudaStreamWaitEvent(peer_stream, primary_ready, 0), "peer waits for input");
        checked(cudaMemcpyPeerAsync(peer_finest->rhs, peer_device, primary.rhs, device, bytes, peer_stream), "copy peer rhs");
        checked(cudaMemsetAsync(peer_finest->u, 0, bytes, peer_stream), "zero peer initial guess");
        synchronize_pair();
        for (int cycle = 0; cycle < 2; ++cycle) {
            smooth_pair();
            checked(cudaGraphLaunch(executable, stream), "launch primary coarse graph");
            checked(cudaEventRecord(primary_ready, stream), "record coarse correction ready");
            checked(cudaSetDevice(peer_device), "select peer correction");
            checked(cudaStreamWaitEvent(peer_stream, primary_ready, 0), "peer waits for coarse correction");
            checked(cudaMemcpyPeerAsync(peer_finest->u, peer_device, primary.u, device, bytes, peer_stream), "copy corrected finest solution");
            synchronize_pair();
            smooth_pair();
        }
        checked(cudaMemcpyAsync(host_solution, primary.u, bytes, cudaMemcpyDeviceToHost, stream), "download pair solution");
        checked(cudaStreamSynchronize(stream), "finish pair V-cycles");
        std::memcpy(solution, host_solution, bytes);
    }
    void apply_pair(const double* rhs, double* solution) {
        if (pair_failed)
            throw std::runtime_error("MiniAMG CUDA: two-device instance failed; destroy and recreate it before applying again");
        try {
            apply_pair_work(rhs, solution);
        } catch (...) {
            // A failed enqueue may leave earlier H2D/P2P operations in flight.
            // Drain BOTH owners before exposing host_rhs to the caller again;
            // preserve the original exception if cleanup reports another CUDA
            // error. The numerical state may be partial, so retries require a
            // new hierarchy even when the streams drained successfully.
            pair_failed = true;
            if (cudaSetDevice(device) == cudaSuccess && stream)
                cudaStreamSynchronize(stream);
            if (cudaSetDevice(peer_device) == cudaSuccess && peer_stream)
                cudaStreamSynchronize(peer_stream);
            cudaSetDevice(device);
            throw;
        }
    }
    void vcycle(size_t index) {
        DeviceLevel& level = *levels[index];
        if (index + 1 == levels.size()) {
            if (level.A.n <= 64)
                serial_coarse<<<1, 1, 0, stream>>>(level.A.n, level.A.row,
                    level.A.col, level.A.value, level.A.inv, level.rhs, level.u);
            else {
                smooth(level, 5, 3, stream, true);
            }
            return;
        }
        smooth(level, sweeps, relax_type, stream);
        product(level.A, level.u, level.rhs, level.residual, 1, stream);
        DeviceLevel& coarse = *levels[index + 1];
        product(level.R, level.residual, nullptr, coarse.rhs, 0, stream);
        checked(cudaMemsetAsync(coarse.u, 0, coarse.A.n * sizeof(double), stream), "zero correction");
        vcycle(index + 1);
        product(level.P, coarse.u, nullptr, level.u, 2, stream);
        smooth(level, sweeps, relax_type, stream);
    }
};

MiniAMGCuda* mini_amg_cuda_create(const MiniAMGCudaLevel* input, int count,
                                 int sweeps, int relax_type) {
    if (count <= 0 || sweeps < 1) throw std::invalid_argument("MiniAMG CUDA: empty hierarchy or sweeps");
    const char* gpu_setting = std::getenv("AMSS_TP_AMG_GPUS");
    if (gpu_setting && std::strcmp(gpu_setting, "1") && std::strcmp(gpu_setting, "2"))
        throw std::invalid_argument("AMSS_TP_AMG_GPUS must be 1 or 2");
    const bool two_gpus = gpu_setting && std::strcmp(gpu_setting, "2") == 0;
    std::unique_ptr<MiniAMGCuda> result(new MiniAMGCuda);
    result->sweeps = sweeps; result->relax_type = relax_type;
    checked(cudaGetDevice(&result->device), "get setup device");
    checked(cudaStreamCreateWithFlags(&result->stream, cudaStreamNonBlocking), "create stream");
    for (int i = 0; i < count; ++i) {
        if (input[i].A.rows <= 0 || input[i].A.rows != input[i].A.columns)
            throw std::invalid_argument("MiniAMG CUDA: invalid square matrix");
        if (i + 1 < count && (input[i].P.rows != input[i].A.rows ||
            input[i].P.columns != input[i + 1].A.rows ||
            input[i].R.rows != input[i + 1].A.rows || input[i].R.columns != input[i].A.rows))
            throw std::invalid_argument("MiniAMG CUDA: invalid transfer shape");
        result->levels.emplace_back(new DeviceLevel);
        DeviceLevel& level = *result->levels.back();
        level.A.init(input[i].A);
        if (i + 1 < count) { level.P.init(input[i].P); level.R.init(input[i].R); }
        color(level, input[i].A);
        allocate(level.rhs, level.A.n); allocate(level.u, level.A.n);
        allocate(level.residual, level.A.n);
        std::printf("MINIAMG_CUDA level=%d rows=%d nnz=%d colors=%zu\n",
                    i, level.A.n, input[i].A.row[level.A.n], level.color_offsets.size() - 1);
    }
    const size_t bytes = result->levels[0]->A.n * sizeof(double);
    checked(cudaMallocHost(reinterpret_cast<void**>(&result->host_rhs), bytes), "allocate pinned rhs");
    checked(cudaMallocHost(reinterpret_cast<void**>(&result->host_solution), bytes), "allocate pinned solution");
    // Pageable H2D cudaMemcpy may return once staging is complete while its
    // default-stream DMA is pending. Our nonblocking stream has no implicit
    // dependency on that stream, so finish all immutable uploads before capture.
    checked(cudaDeviceSynchronize(), "finish hierarchy uploads");
    if (two_gpus) result->initialize_peer(input[0].A);
    else std::printf("MINIAMG_CUDA_DEVICES requested=1 primary=%d finest_rows=%d coarse_device=%d\n",
                     result->device, input[0].A.rows, result->device);
    // Graph contains only device operations; pageable caller arrays are staged
    // outside capture. Every application starts from zero and executes 2 cycles.
    checked(cudaStreamBeginCapture(result->stream, cudaStreamCaptureModeThreadLocal), "begin graph capture");
    try {
        if (two_gpus) result->coarse_correction();
        else {
            checked(cudaMemsetAsync(result->levels[0]->u, 0, bytes, result->stream), "zero initial guess");
            result->vcycle(0); result->vcycle(0);
        }
        checked(cudaGetLastError(), "capture V-cycle kernels");
    } catch (...) {
        // End even an invalidated capture before RAII frees stream resources.
        cudaStreamEndCapture(result->stream, &result->graph);
        throw;
    }
    checked(cudaStreamEndCapture(result->stream, &result->graph), "end graph capture");
    checked(cudaGraphInstantiate(&result->executable, result->graph, nullptr, nullptr, 0), "instantiate graph");
    checked(cudaGraphUpload(result->executable, result->stream), "upload graph");
    checked(cudaStreamSynchronize(result->stream), "finish setup");
    return result.release();
}

void mini_amg_cuda_apply(MiniAMGCuda* amg, const double* rhs, double* solution) {
    if (!amg || amg->levels.empty()) throw std::logic_error("MiniAMG CUDA apply before setup");
    int current_device = -1;
    checked(cudaGetDevice(&current_device), "get apply device");
    if (current_device != amg->device)
        throw std::runtime_error("MiniAMG CUDA: current device differs from setup device");
    if (amg->peer_finest) {
        amg->apply_pair(rhs, solution);
        return;
    }
    DeviceLevel& finest = *amg->levels[0];
    const size_t bytes = finest.A.n * sizeof(double);
    std::memcpy(amg->host_rhs, rhs, bytes);
    checked(cudaMemcpyAsync(finest.rhs, amg->host_rhs, bytes, cudaMemcpyHostToDevice, amg->stream), "copy rhs");
    checked(cudaGraphLaunch(amg->executable, amg->stream), "launch V-cycle graph");
    checked(cudaMemcpyAsync(amg->host_solution, finest.u, bytes, cudaMemcpyDeviceToHost, amg->stream), "copy solution");
    checked(cudaStreamSynchronize(amg->stream), "finish V-cycles");
    std::memcpy(solution, amg->host_solution, bytes);
}
void mini_amg_cuda_destroy(MiniAMGCuda* amg) noexcept { delete amg; }
