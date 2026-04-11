#include "gpu_manager.h"
#include <vector>
#include <unordered_map>
#include <mutex>
#include <atomic>

#include <cassert>

struct GPUManager::Impl {
    static constexpr int NUM_STREAMS = 16;
    cudaStream_t stream_pool[NUM_STREAMS];
    std::atomic<unsigned int> stream_idx{0};
    cudaStream_t memory_stream;
};

// 单例获取
GPUManager& GPUManager::getInstance() {
    static GPUManager instance;
    return instance;
}

// 构造与析构
GPUManager::GPUManager() : pimpl(new Impl()) {
    for (int i = 0; i < Impl::NUM_STREAMS; ++i) {
        CUDA_CHECK(cudaStreamCreate(&pimpl->stream_pool[i]));
    }
    CUDA_CHECK(cudaStreamCreate(&pimpl->memory_stream));
}

GPUManager::~GPUManager() {
    for (int i = 0; i < Impl::NUM_STREAMS; ++i) {
        cudaStreamDestroy(pimpl->stream_pool[i]);
    }
    cudaStreamDestroy(pimpl->memory_stream);
    delete pimpl;
}
// GPUManager::getInstance().synchronize_all();
template<typename T>
T* GPUManager::allocate_device_memory(size_t num_elements, cudaStream_t stream) {
    T* d_ptr = nullptr;
    if (stream == 0) {
        stream = pimpl->memory_stream;
    }
    CUDA_CHECK(cudaMallocAsync((void**)&d_ptr, num_elements * sizeof(T), stream));
    CUDA_CHECK(cudaMemsetAsync(d_ptr, 0, num_elements * sizeof(T), stream));
    // CUDA_CHECK(cudaStreamSynchronize(pimpl->memory_stream));
    return d_ptr;
}

template<typename T>
void GPUManager::free_device_memory(T* d_ptr, size_t num_elements, cudaStream_t stream) {
    if (d_ptr == nullptr) return;
    if (stream == 0) {
        stream = pimpl->memory_stream;
    }
    CUDA_CHECK(cudaFreeAsync(d_ptr, stream));
    // CUDA_CHECK(cudaStreamSynchronize(stream));
}

cudaStream_t GPUManager::get_stream() {
    unsigned int cur = pimpl->stream_idx.fetch_add(1);
    return pimpl->stream_pool[cur % Impl::NUM_STREAMS];
}

template<typename T>
void GPUManager::sync_to_gpu(const T* h_ptr, T* d_ptr, size_t num_elements, cudaStream_t stream) {
    if (stream == 0) {
        stream = getInstance().pimpl->memory_stream;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ptr, h_ptr, num_elements * sizeof(T), cudaMemcpyHostToDevice, stream));
    // CUDA_CHECK(cudaStreamSynchronize(stream));
}

template<typename T>
void GPUManager::sync_to_cpu(T* h_ptr, const T* d_ptr, size_t num_elements, cudaStream_t stream) {
    if (stream == 0) {
        stream = getInstance().pimpl->memory_stream;
    }
    CUDA_CHECK(cudaMemcpyAsync(h_ptr, d_ptr, num_elements * sizeof(T), cudaMemcpyDeviceToHost, stream));
    // CUDA_CHECK(cudaStreamSynchronize(stream));
}

void GPUManager::synchronize_memory() {
    CUDA_CHECK(cudaStreamSynchronize(pimpl->memory_stream));
}

void GPUManager::synchronize_all() {
    CUDA_CHECK(cudaDeviceSynchronize());
}

void GPUManager::synchronize_pool() {
    for (int i = 0; i < Impl::NUM_STREAMS; ++i)
        CUDA_CHECK(cudaStreamSynchronize(pimpl->stream_pool[i]));
    CUDA_CHECK(cudaStreamSynchronize(pimpl->memory_stream));
}

void GPUManager::synchronize_stream(cudaStream_t stream) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

template double* GPUManager::allocate_device_memory<double>(size_t num_elements, cudaStream_t stream = 0);
template int* GPUManager::allocate_device_memory<int>(size_t num_elements, cudaStream_t stream = 0);
template void GPUManager::free_device_memory<double>(double* d_ptr, size_t num_elements, cudaStream_t stream = 0);
template void GPUManager::free_device_memory<int>(int* d_ptr, size_t num_elements, cudaStream_t stream = 0);
template void GPUManager::sync_to_gpu<double>(const double* h_ptr, double* d_ptr, size_t num_elements, cudaStream_t stream = 0);
template void GPUManager::sync_to_gpu<int>(const int* h_ptr, int* d_ptr, size_t num_elements, cudaStream_t stream = 0);
template void GPUManager::sync_to_cpu<double>(double* h_ptr, const double* d_ptr, size_t num_elements, cudaStream_t stream = 0);
template void GPUManager::sync_to_cpu<int>(int* h_ptr, const int* d_ptr, size_t num_elements, cudaStream_t stream = 0);

__global__ void unpack_padding_kernel(
    const double* __restrict__ src_unpadded, double* __restrict__ dst_shifted,
    int nx, int ny, int nz, int px, int py
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i < nx && j < ny && k < nz) {
        dst_shifted[(k * py + j) * px + i] = src_unpadded[(k * ny + j) * nx + i];
    }
}

__global__ void pack_padding_kernel(
    const double* __restrict__ src_shifted, double* __restrict__ dst_unpadded,
    int nx, int ny, int nz, int px, int py
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i < nx && j < ny && k < nz) {
        dst_unpadded[(k * ny + j) * nx + i] = src_shifted[(k * py + j) * px + i];
    }
}

void GPUManager::unpack_to_pad(const double* src, double* dst, int shape[3], int shape_pad[3], cudaStream_t stream) {
    if (stream == 0) {
        stream = pimpl->memory_stream;
    }

    dim3 block(32, 8, 1);
    dim3 grid(
        (shape[0] + block.x - 1) / block.x,
        (shape[1] + block.y - 1) / block.y,
        (shape[2] + block.z - 1) / block.z
    );

    unpack_padding_kernel<<<grid, block, 0, stream>>>(
        src, dst,
        shape[0], shape[1], shape[2],
        shape_pad[0], shape_pad[1]
    );
}

void GPUManager::pack_to_pad(const double* src, double* dst, int shape[3], int shape_pad[3], cudaStream_t stream) {
    if (stream == 0) {
        stream = pimpl->memory_stream;
    }

    dim3 block(32, 8, 1);
    dim3 grid(
        (shape[0] + block.x - 1) / block.x,
        (shape[1] + block.y - 1) / block.y,
        (shape[2] + block.z - 1) / block.z
    );

    pack_padding_kernel<<<grid, block, 0, stream>>>(
        src, dst,
        shape[0], shape[1], shape[2],
        shape_pad[0], shape_pad[1]
    );
}