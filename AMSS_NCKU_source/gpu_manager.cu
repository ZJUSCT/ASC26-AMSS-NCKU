#include "gpu_manager.h"
#include "gpu_common.cuh"
#include <vector>
#include <unordered_map>
#include <mutex>
#include <atomic>
#include <cstdlib>

#include <cassert>

struct GPUManager::Impl {
    static constexpr int NUM_STREAMS = 16;
    cudaStream_t stream_pool[NUM_STREAMS];
    std::atomic<unsigned int> stream_idx{0};
    cudaStream_t memory_stream;

    // --- Buffer Pool ---
    struct PoolEntry {
        void* ptr;
        size_t capacity;    // bytes (size-class aligned)
        PoolEntry* next;
    };

    // Free lists keyed by rounded size class
    std::unordered_map<size_t, PoolEntry*> free_lists;

    // In-use tracking: ptr -> capacity in bytes
    std::unordered_map<void*, size_t> in_use;

    // Total bytes cached in free lists
    size_t total_pooled_bytes = 0;

    // Pool memory cap (default 4GB)
    size_t pool_cap_bytes = 4ULL * 1024 * 1024 * 1024;

    // --- Communication Buffer Pool (cudaMalloc-backed for stable IB MR) ---
    // Stream-ordered cudaMallocAsync would remap physical pages and invalidate
    // IB memory-region cache entries; comm buffers use plain cudaMalloc so the
    // VA->PA mapping is stable until cudaFree.
    std::unordered_map<size_t, PoolEntry*> comm_free_lists;
    std::unordered_map<void*, size_t> comm_in_use;
    size_t comm_total_pooled_bytes = 0;
    size_t comm_pool_cap_bytes = 1ULL * 1024 * 1024 * 1024;  // 1 GiB
    bool comm_pool_cap_warned = false;

    static size_t size_class(size_t bytes) {
        if (bytes == 0) return 128;
        if (bytes <= 4096) {
            return ((bytes + 127) / 128) * 128;
        }
        return ((bytes + 4095) / 4096) * 4096;
    }

    void* pool_acquire(size_t bytes, cudaStream_t stream) {
        size_t sc = size_class(bytes);
        auto it = free_lists.find(sc);
        if (it != free_lists.end() && it->second != nullptr) {
            // Pool hit: pop from free list
            PoolEntry* entry = it->second;
            void* ptr = entry->ptr;
            it->second = entry->next;
            delete entry;

            if (it->second == nullptr) {
                free_lists.erase(it);
            }

            in_use[ptr] = sc;
            total_pooled_bytes -= sc;
            CUDA_CHECK(cudaMemsetAsync(ptr, 0, sc, stream));
            return ptr;
        }

        // Pool miss: allocate fresh from CUDA
        void* ptr = nullptr;
        CUDA_CHECK(cudaMallocAsync(&ptr, sc, stream));
        CUDA_CHECK(cudaMemsetAsync(ptr, 0, sc, stream));
        in_use[ptr] = sc;
        return ptr;
    }

    void pool_release(void* ptr) {
        if (ptr == nullptr) return;

        auto it = in_use.find(ptr);
        if (it == in_use.end()) return;

        size_t sc = it->second;
        in_use.erase(it);

        // Return to free list instead of cudaFreeAsync
        PoolEntry* entry = new PoolEntry{ptr, sc, nullptr};
        auto& head = free_lists[sc];
        entry->next = head;
        head = entry;
        total_pooled_bytes += sc;

        // Evict largest entries to get back under cap
        if (total_pooled_bytes > pool_cap_bytes) {
            pool_drain();
        }
    }

    void pool_drain() {
        // Evict only enough to get back under 50% of cap, using async free.
        // This avoids the synchronous cudaFree stall that kills performance.
        size_t target = pool_cap_bytes / 2;
        while (total_pooled_bytes > target && !free_lists.empty()) {
            // Find and free the largest entry
            size_t max_sc = 0;
            for (auto& kv : free_lists) {
                if (kv.second && kv.first > max_sc) max_sc = kv.first;
            }
            auto it = free_lists.find(max_sc);
            if (it == free_lists.end() || it->second == nullptr) break;

            PoolEntry* e = it->second;
            it->second = e->next;
            total_pooled_bytes -= e->capacity;
            CUDA_CHECK(cudaFreeAsync(e->ptr, memory_stream));
            delete e;

            if (it->second == nullptr) {
                free_lists.erase(it);
            }
        }
    }

    void pool_drain_all() {
        // Full synchronous cleanup for destructor
        for (auto& kv : free_lists) {
            PoolEntry* e = kv.second;
            while (e) {
                PoolEntry* next = e->next;
                cudaFree(e->ptr);
                delete e;
                e = next;
            }
        }
        free_lists.clear();
        total_pooled_bytes = 0;
    }

    // --- Comm pool methods ---
    void* comm_pool_acquire(size_t bytes, cudaStream_t stream) {
        size_t sc = size_class(bytes);
        auto it = comm_free_lists.find(sc);
        if (it != comm_free_lists.end() && it->second != nullptr) {
            PoolEntry* entry = it->second;
            void* ptr = entry->ptr;
            it->second = entry->next;
            delete entry;
            if (it->second == nullptr) comm_free_lists.erase(it);

            comm_in_use[ptr] = sc;
            comm_total_pooled_bytes -= sc;
            CUDA_CHECK(cudaMemsetAsync(ptr, 0, sc, stream));
            return ptr;
        }

        // Synchronous cudaMalloc keeps the VA->PA mapping stable for IB MR.
        void* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, sc));
        CUDA_CHECK(cudaMemsetAsync(ptr, 0, sc, stream));
        comm_in_use[ptr] = sc;
        return ptr;
    }

    void comm_pool_release(void* ptr) {
        if (ptr == nullptr) return;
        auto it = comm_in_use.find(ptr);
        if (it == comm_in_use.end()) return;

        size_t sc = it->second;
        comm_in_use.erase(it);

        PoolEntry* entry = new PoolEntry{ptr, sc, nullptr};
        auto& head = comm_free_lists[sc];
        entry->next = head;
        head = entry;
        comm_total_pooled_bytes += sc;

        // Safety valve: evict only if we blow past the cap. cudaFree is synchronous
        // and triggers UCX rcache invalidation; the warning surfaces unexpected growth.
        if (comm_total_pooled_bytes > comm_pool_cap_bytes) {
            if (!comm_pool_cap_warned) {
                std::cerr << "[GPUManager] comm pool exceeded cap ("
                          << comm_total_pooled_bytes << " > " << comm_pool_cap_bytes
                          << " bytes); evicting. Set AMSS_COMM_POOL_CAP_MB to tune."
                          << std::endl;
                comm_pool_cap_warned = true;
            }
            comm_pool_drain();
        }
    }

    void comm_pool_drain() {
        size_t target = comm_pool_cap_bytes / 2;
        while (comm_total_pooled_bytes > target && !comm_free_lists.empty()) {
            size_t max_sc = 0;
            for (auto& kv : comm_free_lists) {
                if (kv.second && kv.first > max_sc) max_sc = kv.first;
            }
            auto it = comm_free_lists.find(max_sc);
            if (it == comm_free_lists.end() || it->second == nullptr) break;

            PoolEntry* e = it->second;
            it->second = e->next;
            comm_total_pooled_bytes -= e->capacity;
            CUDA_CHECK(cudaFree(e->ptr));
            delete e;

            if (it->second == nullptr) comm_free_lists.erase(it);
        }
    }

    void comm_pool_drain_all() {
        for (auto& kv : comm_free_lists) {
            PoolEntry* e = kv.second;
            while (e) {
                PoolEntry* next = e->next;
                cudaFree(e->ptr);
                delete e;
                e = next;
            }
        }
        comm_free_lists.clear();
        comm_total_pooled_bytes = 0;
    }

    // --- Event pool ---
    std::vector<cudaEvent_t> event_pool;

    cudaEvent_t event_acquire_impl() {
        if (!event_pool.empty()) {
            cudaEvent_t e = event_pool.back();
            event_pool.pop_back();
            return e;
        }
        cudaEvent_t e;
        CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        return e;
    }

    void event_release_impl(cudaEvent_t e) {
        if (e) event_pool.push_back(e);
    }

    void event_pool_drain_all() {
        for (auto e : event_pool) cudaEventDestroy(e);
        event_pool.clear();
    }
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

    if (const char* env = std::getenv("AMSS_COMM_POOL_CAP_MB")) {
        size_t mb = static_cast<size_t>(std::strtoull(env, nullptr, 10));
        if (mb > 0) pimpl->comm_pool_cap_bytes = mb * 1024ULL * 1024ULL;
    }
}

GPUManager::~GPUManager() {
    pimpl->pool_drain_all();
    pimpl->comm_pool_drain_all();
    pimpl->event_pool_drain_all();
    // Free any buffers still in use (all GPU work should be done at this point)
    cudaDeviceSynchronize();
    for (auto& kv : pimpl->in_use) {
        cudaFree(kv.first);
    }
    pimpl->in_use.clear();
    for (auto& kv : pimpl->comm_in_use) {
        cudaFree(kv.first);
    }
    pimpl->comm_in_use.clear();
    for (int i = 0; i < Impl::NUM_STREAMS; ++i) {
        cudaStreamDestroy(pimpl->stream_pool[i]);
    }
    cudaStreamDestroy(pimpl->memory_stream);
    delete pimpl;
}

template<typename T>
T* GPUManager::allocate_device_memory(size_t num_elements, cudaStream_t stream, bool pooled) {
    if (stream == 0) {
        stream = pimpl->memory_stream;
    }
    size_t bytes = num_elements * sizeof(T);
    if (!pooled) {
        void* raw = nullptr;
        CUDA_CHECK(cudaMallocAsync(&raw, bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(raw, 0, bytes, stream));
        return static_cast<T*>(raw);
    }
    void* raw = pimpl->pool_acquire(bytes, stream);
    return static_cast<T*>(raw);
}

template<typename T>
void GPUManager::free_device_memory(T* d_ptr, size_t num_elements, cudaStream_t stream, bool pooled) {
    if (d_ptr == nullptr) return;
    if (!pooled) {
        CUDA_CHECK(cudaFreeAsync(static_cast<void*>(d_ptr), stream));
        return;
    }
    pimpl->pool_release(static_cast<void*>(d_ptr));
}

template<typename T>
T* GPUManager::allocate_comm_buffer(size_t num_elements, cudaStream_t stream) {
    if (stream == 0) {
        stream = pimpl->memory_stream;
    }
    size_t bytes = num_elements * sizeof(T);
    if (bytes == 0) bytes = sizeof(T);  // pool always returns a valid pointer
    void* raw = pimpl->comm_pool_acquire(bytes, stream);
    return static_cast<T*>(raw);
}

template<typename T>
void GPUManager::free_comm_buffer(T* d_ptr, size_t /*num_elements*/, cudaStream_t /*stream*/) {
    if (d_ptr == nullptr) return;
    pimpl->comm_pool_release(static_cast<void*>(d_ptr));
}

template<typename T>
void GPUManager::memset_device_memory(T* d_ptr, size_t num_elements, cudaStream_t stream) {
    if (d_ptr == nullptr) return;
    if (stream == 0) {
        stream = pimpl->memory_stream;
    }
    CUDA_CHECK(cudaMemsetAsync(d_ptr, 0, num_elements * sizeof(T), stream));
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
}

template<typename T>
void GPUManager::sync_to_cpu(T* h_ptr, const T* d_ptr, size_t num_elements, cudaStream_t stream) {
    if (stream == 0) {
        stream = getInstance().pimpl->memory_stream;
    }
    CUDA_CHECK(cudaMemcpyAsync(h_ptr, d_ptr, num_elements * sizeof(T), cudaMemcpyDeviceToHost, stream));
}

void GPUManager::synchronize_memory() {
    CUDA_CHECK(cudaStreamSynchronize(pimpl->memory_stream));
}

cudaStream_t GPUManager::memory_stream() const {
    return pimpl->memory_stream;
}

void GPUManager::fence_pool_after_memory() {
    // Record one event capturing memory_stream's current queue, then have every
    // pool stream cudaStreamWaitEvent it. No host block.
    cudaEvent_t e = pimpl->event_acquire_impl();
    CUDA_CHECK(cudaEventRecord(e, pimpl->memory_stream));
    for (int i = 0; i < Impl::NUM_STREAMS; ++i)
        CUDA_CHECK(cudaStreamWaitEvent(pimpl->stream_pool[i], e, 0));
    pimpl->event_release_impl(e);  // waitEvent ops already captured e's state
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

void GPUManager::drain_buffer_pool() {
    pimpl->pool_drain_all();
}

void GPUManager::set_buffer_pool_cap(size_t bytes) {
    pimpl->pool_cap_bytes = bytes;
}

void GPUManager::drain_comm_pool() {
    pimpl->comm_pool_drain_all();
}

void GPUManager::set_comm_pool_cap(size_t bytes) {
    pimpl->comm_pool_cap_bytes = bytes;
}

template double* GPUManager::allocate_device_memory<double>(size_t num_elements, cudaStream_t stream, bool pooled);
template int* GPUManager::allocate_device_memory<int>(size_t num_elements, cudaStream_t stream, bool pooled);
template void GPUManager::free_device_memory<double>(double* d_ptr, size_t num_elements, cudaStream_t stream, bool pooled);
template void GPUManager::free_device_memory<int>(int* d_ptr, size_t num_elements, cudaStream_t stream, bool pooled);
template double* GPUManager::allocate_comm_buffer<double>(size_t num_elements, cudaStream_t stream);
template int* GPUManager::allocate_comm_buffer<int>(size_t num_elements, cudaStream_t stream);
template void GPUManager::free_comm_buffer<double>(double* d_ptr, size_t num_elements, cudaStream_t stream);
template void GPUManager::free_comm_buffer<int>(int* d_ptr, size_t num_elements, cudaStream_t stream);
template void GPUManager::memset_device_memory<double>(double* d_ptr, size_t num_elements, cudaStream_t stream);
template void GPUManager::memset_device_memory<int>(int* d_ptr, size_t num_elements, cudaStream_t stream);
template void GPUManager::sync_to_gpu<double>(const double* h_ptr, double* d_ptr, size_t num_elements, cudaStream_t stream);
template void GPUManager::sync_to_gpu<int>(const int* h_ptr, int* d_ptr, size_t num_elements, cudaStream_t stream);
template void GPUManager::sync_to_cpu<double>(double* h_ptr, const double* d_ptr, size_t num_elements, cudaStream_t stream);
template void GPUManager::sync_to_cpu<int>(int* h_ptr, const int* d_ptr, size_t num_elements, cudaStream_t stream);
template unsigned long long* GPUManager::allocate_device_memory<unsigned long long>(size_t num_elements, cudaStream_t stream, bool pooled);
template void GPUManager::free_device_memory<unsigned long long>(unsigned long long* d_ptr, size_t num_elements, cudaStream_t stream, bool pooled);
template void GPUManager::sync_to_gpu<unsigned long long>(const unsigned long long* h_ptr, unsigned long long* d_ptr, size_t num_elements, cudaStream_t stream);
template void GPUManager::sync_to_cpu<unsigned long long>(unsigned long long* h_ptr, const unsigned long long* d_ptr, size_t num_elements, cudaStream_t stream);
template unsigned long* GPUManager::allocate_device_memory<unsigned long>(size_t num_elements, cudaStream_t stream, bool pooled);
template void GPUManager::free_device_memory<unsigned long>(unsigned long* d_ptr, size_t num_elements, cudaStream_t stream, bool pooled);
template void GPUManager::sync_to_gpu<unsigned long>(const unsigned long * h_ptr, unsigned long* d_ptr, size_t num_elements, cudaStream_t stream);
template void GPUManager::sync_to_cpu<unsigned long>(unsigned long* h_ptr, const unsigned long* d_ptr, size_t num_elements, cudaStream_t stream);

__global__ void unpack_padding_kernel(
    const double* __restrict__ src_unpadded, double* __restrict__ dst_shifted,
    int nx, int ny, int nz, int px, int py
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nx * ny * nz) return;
    int i, j, k;
    linear_to_ijk(tid, nx, ny, i, j, k);

    dst_shifted[(k * py + j) * px + i] = src_unpadded[(k * ny + j) * nx + i];
}

__global__ void pack_padding_kernel(
    const double* __restrict__ src_shifted, double* __restrict__ dst_unpadded,
    int nx, int ny, int nz, int px, int py
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nx * ny * nz) return;
    int i, j, k;
    linear_to_ijk(tid, nx, ny, i, j, k);

    dst_unpadded[(k * ny + j) * nx + i] = src_shifted[(k * py + j) * px + i];
}

void GPUManager::unpack_to_pad(const double* src, double* dst, int shape[3], int shape_pad[3], cudaStream_t stream) {
    if (stream == 0) {
        stream = pimpl->memory_stream;
    }

    int total = shape[0] * shape[1] * shape[2];
    dim3 block(256);
    dim3 grid((total + 255) / 256);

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

    int total = shape[0] * shape[1] * shape[2];
    dim3 block(256);
    dim3 grid((total + 255) / 256);

    pack_padding_kernel<<<grid, block, 0, stream>>>(
        src, dst,
        shape[0], shape[1], shape[2],
        shape_pad[0], shape_pad[1]
    );
}

cudaEvent_t GPUManager::event_acquire() {
    return pimpl->event_acquire_impl();
}

void GPUManager::event_release(cudaEvent_t e) {
    pimpl->event_release_impl(e);
}

void GPUManager::event_record(cudaEvent_t e, cudaStream_t stream) {
    CUDA_CHECK(cudaEventRecord(e, stream));
}

void GPUManager::event_host_wait(cudaEvent_t e) {
    CUDA_CHECK(cudaEventSynchronize(e));
}
