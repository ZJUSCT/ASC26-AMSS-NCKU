#ifdef USE_NVSHMEM
#include <nvshmem_host.h>
#endif

#include "Parallel.h"

#include "gpu_manager.h"
#include "prolongrestrict.h"
#include "misc.h"
#include "parameters.h"
#include "fmisc.h"

#include "gpu_manager.h"
#include "MPatch.h"
#include "helper.h"
#include "gpu_info.h"

#ifdef USE_NVSHMEM
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <vector>
#endif

#ifdef USE_NVSHMEM
namespace {
std::once_flag nvshmem_init_once;
bool nvshmem_ready = false;
double *nvshmem_cached_recv = nullptr;
uint64_t *nvshmem_cached_signals = nullptr;
size_t nvshmem_cached_recv_elems = 0;
uint64_t nvshmem_signal_epoch = 0;
int nvshmem_mpi_keyval = MPI_KEYVAL_INVALID;
int nvshmem_mpi_attr_value = 1;

void finalize_nvshmem_once() {
    if (nvshmem_ready) {
        if (nvshmem_cached_recv) {
            nvshmem_free(nvshmem_cached_recv);
            nvshmem_cached_recv = nullptr;
            nvshmem_cached_recv_elems = 0;
        }
        if (nvshmem_cached_signals) {
            nvshmem_free(nvshmem_cached_signals);
            nvshmem_cached_signals = nullptr;
        }
        nvshmem_finalize();
        nvshmem_ready = false;
    }
}

int finalize_nvshmem_mpi_attr(MPI_Comm, int, void *, void *) {
    finalize_nvshmem_once();
    return MPI_SUCCESS;
}

void finalize_nvshmem_at_exit() {
    int mpi_finalized = 0;
    MPI_Finalized(&mpi_finalized);
    if (!mpi_finalized) {
        finalize_nvshmem_once();
    }
}

bool nvshmem_runtime_enabled() {
    const char *use_nvshmem = std::getenv("USE_NVSHMEM");
    return use_nvshmem && std::strcmp(use_nvshmem, "1") == 0;
}

bool ensure_nvshmem_initialized() {
    std::call_once(nvshmem_init_once, []() {
        int mpi_rank = 0, mpi_size = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

        nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
        nvshmemx_uniqueid_t id = NVSHMEMX_UNIQUEID_INITIALIZER;
        if (mpi_rank == 0) {
            nvshmemx_get_uniqueid(&id);
        }
        MPI_Bcast(&id, sizeof(nvshmemx_uniqueid_t), MPI_UINT8_T, 0, MPI_COMM_WORLD);
        nvshmemx_set_attr_uniqueid_args(mpi_rank, mpi_size, &id, &attr);
        nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);

        int pe = nvshmem_my_pe();
        int npes = nvshmem_n_pes();
        if (pe != mpi_rank || npes != mpi_size) {
            if (mpi_rank == 0) {
                std::cerr << "NVSHMEM PE layout does not match MPI_COMM_WORLD; falling back is unsafe." << std::endl;
            }
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        nvshmem_cached_signals = static_cast<uint64_t *>(nvshmem_malloc(std::max(1, mpi_size) * sizeof(uint64_t)));
        if (!nvshmem_cached_signals) {
            std::cerr << "NVSHMEM signal buffer allocation failed." << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        CUDA_CHECK(cudaMemset(nvshmem_cached_signals, 0, mpi_size * sizeof(uint64_t)));
        CUDA_CHECK(cudaDeviceSynchronize());

        nvshmem_ready = true;
        MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, finalize_nvshmem_mpi_attr, &nvshmem_mpi_keyval, nullptr);
        MPI_Comm_set_attr(MPI_COMM_SELF, nvshmem_mpi_keyval, &nvshmem_mpi_attr_value);
        std::atexit(finalize_nvshmem_at_exit);
    });
    return nvshmem_ready;
}

bool nvshmem_transport(
    double **send_data_d, double **rec_data_d,
    const int *send_len, const int *recv_len,
    int cpusize, int myrank,
    MPI_Request *meta_req, const int *global_meta
) {
    if (!ensure_nvshmem_initialized()) return false;

    if (meta_req && *meta_req != MPI_REQUEST_NULL) {
        MPI_Wait(meta_req, MPI_STATUS_IGNORE);
    }

    int max_recv_len = global_meta[0];
    if (!global_meta[1]) return true;

    const int total_recv_len = cpusize * max_recv_len;

    const size_t required_elems = std::max(1, total_recv_len);
    bool resized_recv = false;
    if (required_elems > nvshmem_cached_recv_elems) {
        if (nvshmem_cached_recv) {
            nvshmem_free(nvshmem_cached_recv);
        }
        nvshmem_cached_recv = static_cast<double *>(nvshmem_malloc(required_elems * sizeof(double)));
        nvshmem_cached_recv_elems = nvshmem_cached_recv ? required_elems : 0;
        resized_recv = true;
    }

    if (resized_recv) {
        int local_nvshmem_ok = (nvshmem_cached_recv != nullptr) ? 1 : 0;
        int global_nvshmem_ok = 0;
        MPI_Allreduce(&local_nvshmem_ok, &global_nvshmem_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (!global_nvshmem_ok) {
            if (myrank == 0) {
                std::cerr << "NVSHMEM symmetric receive buffer allocation failed." << std::endl;
            }
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    double *sym_recv = nvshmem_cached_recv;
    uint64_t signal_epoch = ++nvshmem_signal_epoch;
    cudaStream_t stream = GPUManager::getInstance().get_stream();
    for (int node = 0; node < cpusize; node++) {
        if (node == myrank || send_len[node] <= 0) continue;
        if (send_len[node] > max_recv_len) {
            std::cerr << "Invalid NVSHMEM transfer length; aborting to avoid buffer overflow." << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        nvshmemx_putmem_signal_on_stream(
            sym_recv + myrank * max_recv_len,
            send_data_d[node],
            send_len[node] * sizeof(double),
            nvshmem_cached_signals + myrank,
            signal_epoch,
            NVSHMEM_SIGNAL_SET,
            node,
            stream
        );
    }

    for (int node = 0; node < cpusize; node++) {
        if (node == myrank || recv_len[node] <= 0) continue;
        nvshmemx_signal_wait_until_on_stream(nvshmem_cached_signals + node, NVSHMEM_CMP_GE, signal_epoch, stream);
    }
    GPUManager::synchronize_stream(stream);

    for (int node = 0; node < cpusize; node++) {
        if (node == myrank || recv_len[node] <= 0) continue;
        if (rec_data_d[node]) {
            GPUManager::getInstance().free_device_memory(rec_data_d[node]);
        }
        rec_data_d[node] = sym_recv + node * max_recv_len;
    }

    return true;
}
}
#endif

int Parallel::gpu_data_packer(
    double *d_data, MyList<Parallel::gridseg> *src, MyList<Parallel::gridseg> *dst, int rank_in, int dir,
    MyList<var> *VarLists, MyList<var> *VarListd, int Symmetry
) { // Fused version
    int myrank;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

    int DIM = dim;

    if (dir != PACK && dir != UNPACK) {
        cout << "error dir " << dir << " for data_packer " << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int size_out = 0;

    if (!src || !dst) return size_out;

    MyList<var> *varls, *varld;

    varls = VarLists;
    varld = VarListd;
    while (varls && varld) {
        varls = varls->next;
        varld = varld->next;
    }

    if (varls || varld) {
        cout << "error in short data packer, var lists does not match." << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int type; /* 1 copy, 2 restrict, 3 prolong */
    if (src->data->Bg->lev == dst->data->Bg->lev) type = 1;
    else if (src->data->Bg->lev > dst->data->Bg->lev) type = 2;
    else type = 3;
    
    while (src && dst) {
        if (
            (dir == PACK && dst->data->Bg->rank == rank_in && src->data->Bg->rank == myrank) ||
            (dir == UNPACK && src->data->Bg->rank == rank_in && dst->data->Bg->rank == myrank)
        ) {
            varls = VarLists;
            varld = VarListd;
            
            // 增加内层分批循环，防止变量总数超过 MAX_FUSED_VARS
            while (varls && varld) {
                FusedVars fused_vars;
                fused_vars.num_vars = 0;
                int fused_dst_sgfn[MAX_FUSED_VARS];

                while (varls && varld && fused_vars.num_vars < MAX_FUSED_VARS) {
                    if (dir == PACK) {
                        fused_vars.ptrs[fused_vars.num_vars] = src->data->Bg->d_fgfs[varls->data->sgfn];
                    } else if (dir == UNPACK) {
                        fused_vars.ptrs[fused_vars.num_vars] = dst->data->Bg->d_fgfs[varld->data->sgfn];
                        fused_dst_sgfn[fused_vars.num_vars] = varld->data->sgfn;
                    }

                    fused_vars.SoA0[fused_vars.num_vars] = varls->data->SoA[0];
                    fused_vars.SoA1[fused_vars.num_vars] = varls->data->SoA[1];
                    fused_vars.SoA2[fused_vars.num_vars] = varls->data->SoA[2];

                    fused_vars.num_vars++;
                    varls = varls->next;
                    varld = varld->next;
                }

                if (d_data) {
                    if (dir == PACK) {
                        double* d_dst_ptr = d_data + size_out; 

                        switch (type) {
                        case 1: { // COPY (PACK)
#ifdef Vertex
                            double dx = (src->data->Bg->bbox[3] - src->data->Bg->bbox[0]) / (src->data->Bg->shape[0] - 1);
                            double dy = (src->data->Bg->bbox[4] - src->data->Bg->bbox[1]) / (src->data->Bg->shape[1] - 1);
                            double dz = (src->data->Bg->bbox[5] - src->data->Bg->bbox[2]) / (src->data->Bg->shape[2] - 1);
#else
                            double dx = (src->data->Bg->bbox[3] - src->data->Bg->bbox[0]) / src->data->Bg->shape[0];
                            double dy = (src->data->Bg->bbox[4] - src->data->Bg->bbox[1]) / src->data->Bg->shape[1];
                            double dz = (src->data->Bg->bbox[5] - src->data->Bg->bbox[2]) / src->data->Bg->shape[2];
#endif

                            int off_x = (int)std::trunc((dst->data->llb[0] - src->data->Bg->bbox[0]) / dx + 0.4);
                            int off_y = (int)std::trunc((dst->data->llb[1] - src->data->Bg->bbox[1]) / dy + 0.4);
                            int off_z = (int)std::trunc((dst->data->llb[2] - src->data->Bg->bbox[2]) / dz + 0.4);

                            gpu_fused_pack_launch(
                                src->data->Bg->stream,
                                fused_vars, d_dst_ptr,
                                src->data->Bg->shape_pad[0], src->data->Bg->shape_pad[1],
                                dst->data->shape[0], dst->data->shape[1], dst->data->shape[2],
                                off_x, off_y, off_z
                            );
                            break;
                        }

                        case 2: { // RESTRICT
                            gpu_apply_symmetry_bd_vars_launch(
                                src->data->Bg->stream,
                                src->data->Bg->shape[0], src->data->Bg->shape[1], src->data->Bg->shape[2],
                                src->data->Bg->shape_pad[0], src->data->Bg->shape_pad[1], src->data->Bg->shape_pad[2],
                                fused_vars
                            );
                            gpu_fused_restrict3_launch(
                                src->data->Bg->stream,
                                fused_vars, d_dst_ptr,
                                dst->data->llb, dst->data->uub, dst->data->shape,
                                src->data->Bg->bbox, src->data->Bg->bbox + dim, src->data->Bg->shape, src->data->Bg->shape_pad,
                                dst->data->llb, dst->data->uub,
                                Symmetry
                            );
                            break;
                        }

                        case 3: { // PROLONG
                            gpu_apply_symmetry_bd_vars_launch(
                                src->data->Bg->stream,
                                src->data->Bg->shape[0], src->data->Bg->shape[1], src->data->Bg->shape[2],
                                src->data->Bg->shape_pad[0], src->data->Bg->shape_pad[1], src->data->Bg->shape_pad[2],
                                fused_vars
                            );
                            gpu_fused_prolong3_launch(
                                src->data->Bg->stream,
                                fused_vars, d_dst_ptr,
                                src->data->Bg->bbox, src->data->Bg->bbox + dim, src->data->Bg->shape, src->data->Bg->shape_pad,
                                dst->data->llb, dst->data->uub, dst->data->shape,
                                dst->data->llb, dst->data->uub,
                                Symmetry
                            );
                            break;
                        }
                        }
                    }
                    
                    if (dir == UNPACK) {
                        double* d_src_ptr = d_data + size_out;

#ifdef Vertex
                        double dx = (dst->data->Bg->bbox[3] - dst->data->Bg->bbox[0]) / (dst->data->Bg->shape[0] - 1);
                        double dy = (dst->data->Bg->bbox[4] - dst->data->Bg->bbox[1]) / (dst->data->Bg->shape[1] - 1);
                        double dz = (dst->data->Bg->bbox[5] - dst->data->Bg->bbox[2]) / (dst->data->Bg->shape[2] - 1);
#else
                        double dx = (dst->data->Bg->bbox[3] - dst->data->Bg->bbox[0]) / dst->data->Bg->shape[0];
                        double dy = (dst->data->Bg->bbox[4] - dst->data->Bg->bbox[1]) / dst->data->Bg->shape[1];
                        double dz = (dst->data->Bg->bbox[5] - dst->data->Bg->bbox[2]) / dst->data->Bg->shape[2];
#endif

                        int off_x = (int)std::trunc((dst->data->llb[0] - dst->data->Bg->bbox[0]) / dx + 0.4);
                        int off_y = (int)std::trunc((dst->data->llb[1] - dst->data->Bg->bbox[1]) / dy + 0.4);
                        int off_z = (int)std::trunc((dst->data->llb[2] - dst->data->Bg->bbox[2]) / dz + 0.4);

                        gpu_fused_unpack_launch(
                            dst->data->Bg->stream,
                            d_src_ptr, fused_vars,
                            dst->data->Bg->shape_pad[0], dst->data->Bg->shape_pad[1],
                            dst->data->shape[0], dst->data->shape[1], dst->data->shape[2],
                            off_x, off_y, off_z
                        );
                        for (int v = 0; v < fused_vars.num_vars; v++) {
                            dst->data->Bg->mark_gpu_modified(fused_dst_sgfn[v]);
                        }
                    }
                }
                
                // 统一累加 size_out，保证下一次循环的起始指针完全正确
                int single_var_size = dst->data->shape[0] * dst->data->shape[1] * dst->data->shape[2];
                size_out += single_var_size * fused_vars.num_vars;
            }
        }
        dst = dst->next;
        src = src->next;
    }
    return size_out;
}

#if MPI_CUDA_AWARE
void Parallel::gpu_transfer(
    MyList<gridseg> **src, MyList<gridseg> **dst,
    MyList<var> *VarList1 /* source */, MyList<var> *VarList2 /*target */,
    int Symmetry
) {
    int myrank, cpusize;
    MPI_Comm_size(MPI_COMM_WORLD, &cpusize);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);


    double **send_data_d = new double *[cpusize];
    double **rec_data_d  = new double *[cpusize];
    int *send_len = new int[cpusize];
    int *recv_len = new int[cpusize];

    // Phase 1: Size calc + allocate
    for (int node = 0; node < cpusize; node++) {
        send_data_d[node] = rec_data_d[node] = nullptr;
        send_len[node] = recv_len[node] = 0;

        if (node == myrank) {
            recv_len[node] = gpu_data_packer(0, src[myrank], dst[myrank], node, PACK, VarList1, VarList2, Symmetry);
            if (recv_len[node] > 0)
                rec_data_d[node] = GPUManager::getInstance().allocate_device_memory<double>(recv_len[node]);
        } else {
            send_len[node] = gpu_data_packer(0, src[myrank], dst[myrank], node, PACK, VarList1, VarList2, Symmetry);
            if (send_len[node] > 0)
                send_data_d[node] = GPUManager::getInstance().allocate_device_memory<double>(send_len[node]);

            recv_len[node] = gpu_data_packer(0, src[node], dst[node], node, UNPACK, VarList1, VarList2, Symmetry);
            if (recv_len[node] > 0)
                rec_data_d[node] = GPUManager::getInstance().allocate_device_memory<double>(recv_len[node]);
        }
    }

#ifdef USE_NVSHMEM
    bool try_nvshmem = nvshmem_runtime_enabled();
    int nvshmem_local_meta[2] = {0, 0};
    int nvshmem_global_meta[2] = {0, 0};
    MPI_Request nvshmem_meta_req = MPI_REQUEST_NULL;
    if (try_nvshmem && ensure_nvshmem_initialized()) {
        for (int node = 0; node < cpusize; node++) {
            nvshmem_local_meta[0] = std::max(nvshmem_local_meta[0], recv_len[node]);
            if (node != myrank && (send_len[node] > 0 || recv_len[node] > 0)) {
                nvshmem_local_meta[1] = 1;
            }
        }
        if (cpusize == 2) {
            int peer = 1 - myrank;
            nvshmem_global_meta[0] = std::max(recv_len[peer], send_len[peer]);
            nvshmem_global_meta[1] = nvshmem_local_meta[1];
        } else {
            MPI_Iallreduce(nvshmem_local_meta, nvshmem_global_meta, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD, &nvshmem_meta_req);
        }
    }
#endif

    // Phase 1.5: Ensure all async allocations complete on memory_stream before PACK kernels start
    GPUManager::getInstance().synchronize_memory();

    // Phase 2: All PACK (no sync between individual packs)
    for (int node = 0; node < cpusize; node++) {
        if (node == myrank) {
            if (recv_len[node] > 0)
                gpu_data_packer(rec_data_d[node], src[myrank], dst[myrank], node, PACK, VarList1, VarList2, Symmetry);
        } else {
            if (send_len[node] > 0)
                gpu_data_packer(send_data_d[node], src[myrank], dst[myrank], node, PACK, VarList1, VarList2, Symmetry);
        }
    }

    // Phase 3: Sync once — all PACK kernels complete before MPI
    GPUManager::getInstance().synchronize_all();

    // Phase 4: communication transport. Prefer NVSHMEM when enabled; keep CUDA-aware MPI as fallback.
    bool transported_by_nvshmem = false;
#ifdef USE_NVSHMEM
    if (try_nvshmem) {
        transported_by_nvshmem = nvshmem_transport(
            send_data_d, rec_data_d, send_len, recv_len,
            cpusize, myrank, &nvshmem_meta_req, nvshmem_global_meta
        );
    }
#endif

    MPI_Request *reqs = nullptr;
    MPI_Status *stats = nullptr;
    if (!transported_by_nvshmem) {
        reqs = new MPI_Request[2 * cpusize];
        stats = new MPI_Status[2 * cpusize];
        int req_no = 0;

        for (int node = 0; node < cpusize; node++) {
            if (node != myrank) {
                if (send_len[node] > 0)
                    MPI_Isend((void *)send_data_d[node], send_len[node], MPI_DOUBLE, node, 1, MPI_COMM_WORLD, reqs + req_no++);
                if (recv_len[node] > 0)
                    MPI_Irecv((void *)rec_data_d[node], recv_len[node], MPI_DOUBLE, node, 1, MPI_COMM_WORLD, reqs + req_no++);
            }
        }
        MPI_Waitall(req_no, reqs, stats);
    }

    // Phase 5: All UNPACK
    for (int node = 0; node < cpusize; node++) {
        if (node == myrank) {
            // Self-copy: PACK wrote to rec_data_d[myrank], now UNPACK to dst[myrank]
            if (rec_data_d[node])
                gpu_data_packer(rec_data_d[node], src[node], dst[node], node, UNPACK, VarList1, VarList2, Symmetry);
        } else {
            if (rec_data_d[node])
                gpu_data_packer(rec_data_d[node], src[node], dst[node], node, UNPACK, VarList1, VarList2, Symmetry);
        }
    }

    // Phase 6: Sync + cleanup
    GPUManager::getInstance().synchronize_all();
    for (int node = 0; node < cpusize; node++) {
        if (send_data_d[node]) GPUManager::getInstance().free_device_memory(send_data_d[node]);
        if (rec_data_d[node] && (!transported_by_nvshmem || node == myrank)) {
            GPUManager::getInstance().free_device_memory(rec_data_d[node]);
        }
    }

    if (reqs) delete[] reqs;
    if (stats) delete[] stats;
    delete[] send_data_d;
    delete[] rec_data_d;
    delete[] send_len;
    delete[] recv_len;
}
#else
void Parallel::gpu_transfer(
    MyList<gridseg> **src, MyList<gridseg> **dst,
    MyList<var> *VarList1 /* source */, MyList<var> *VarList2 /*target */,
    int Symmetry
) {
    int myrank, cpusize;
    MPI_Comm_size(MPI_COMM_WORLD, &cpusize);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

    double **send_data_d = new double *[cpusize];
    double **rec_data_d  = new double *[cpusize];
    double **send_data_h = new double *[cpusize];
    double **rec_data_h  = new double *[cpusize];
    int *send_len = new int[cpusize];
    int *recv_len = new int[cpusize];

    // Phase 1: Size calc + allocate (no sync)
    for (int node = 0; node < cpusize; node++) {
        send_data_d[node] = rec_data_d[node] = nullptr;
        send_data_h[node] = rec_data_h[node] = nullptr;
        send_len[node] = recv_len[node] = 0;

        if (node == myrank) {
            recv_len[node] = gpu_data_packer(0, src[myrank], dst[myrank], node, PACK, VarList1, VarList2, Symmetry);
            if (recv_len[node] > 0)
                rec_data_d[node] = GPUManager::getInstance().allocate_device_memory<double>(recv_len[node]);
        } else {
            send_len[node] = gpu_data_packer(0, src[myrank], dst[myrank], node, PACK, VarList1, VarList2, Symmetry);
            if (send_len[node] > 0) {
                send_data_d[node] = GPUManager::getInstance().allocate_device_memory<double>(send_len[node]);
                send_data_h[node] = new double[send_len[node]];
            }
            recv_len[node] = gpu_data_packer(0, src[node], dst[node], node, UNPACK, VarList1, VarList2, Symmetry);
            if (recv_len[node] > 0) {
                rec_data_d[node] = GPUManager::getInstance().allocate_device_memory<double>(recv_len[node]);
                rec_data_h[node] = new double[recv_len[node]];
            }
        }
    }

    // Phase 1.5: Ensure all async allocations complete on memory_stream before PACK kernels start
    GPUManager::getInstance().synchronize_memory();

    // Phase 2: All PACK kernels (no sync between individual packs)
    for (int node = 0; node < cpusize; node++) {
        if (node == myrank) {
            if (recv_len[node] > 0)
                gpu_data_packer(rec_data_d[node], src[myrank], dst[myrank], node, PACK, VarList1, VarList2, Symmetry);
        } else {
            if (send_len[node] > 0)
                gpu_data_packer(send_data_d[node], src[myrank], dst[myrank], node, PACK, VarList1, VarList2, Symmetry);
        }
    }

    // Phase 2.5: Ensure all PACK kernels complete before D2H copies or self-copy UNPACK
    GPUManager::getInstance().synchronize_all();

    // Phase 3: D2H copies for PACK results
    for (int node = 0; node < cpusize; node++) {
        if (node != myrank && send_len[node] > 0)
            GPUManager::getInstance().sync_to_cpu(send_data_h[node], send_data_d[node], send_len[node]);
    }
    GPUManager::getInstance().synchronize_memory();

    // Phase 4: MPI communication
    MPI_Request *reqs = new MPI_Request[2 * cpusize];
    MPI_Status *stats = new MPI_Status[2 * cpusize];
    int req_no = 0;
    for (int node = 0; node < cpusize; node++) {
        if (node != myrank) {
            if (send_len[node] > 0)
                MPI_Isend((void *)send_data_h[node], send_len[node], MPI_DOUBLE, node, 1, MPI_COMM_WORLD, reqs + req_no++);
            if (recv_len[node] > 0)
                MPI_Irecv((void *)rec_data_h[node], recv_len[node], MPI_DOUBLE, node, 1, MPI_COMM_WORLD, reqs + req_no++);
        }
    }
    MPI_Waitall(req_no, reqs, stats);

    // Phase 5: H2D copies for UNPACK inputs
    for (int node = 0; node < cpusize; node++) {
        if (node != myrank && recv_len[node] > 0)
            GPUManager::getInstance().sync_to_gpu(rec_data_h[node], rec_data_d[node], recv_len[node]);
    }
    GPUManager::getInstance().synchronize_memory();

    // Phase 6: All UNPACK kernels
    for (int node = 0; node < cpusize; node++) {
        if (node == myrank) {
            if (rec_data_d[node])
                gpu_data_packer(rec_data_d[node], src[node], dst[node], node, UNPACK, VarList1, VarList2, Symmetry);
        } else {
            if (rec_data_h[node])
                gpu_data_packer(rec_data_d[node], src[node], dst[node], node, UNPACK, VarList1, VarList2, Symmetry);
        }
    }

    // Phase 7: Sync + cleanup
    GPUManager::getInstance().synchronize_all();
    for (int node = 0; node < cpusize; node++) {
        if (send_data_d[node]) GPUManager::getInstance().free_device_memory(send_data_d[node]);
        if (rec_data_d[node]) GPUManager::getInstance().free_device_memory(rec_data_d[node]);
        if (send_data_h[node]) delete[] send_data_h[node];
        if (rec_data_h[node]) delete[] rec_data_h[node];
    }

    delete[] reqs;
    delete[] stats;
    delete[] send_data_d;
    delete[] rec_data_d;
    delete[] send_data_h;
    delete[] rec_data_h;
    delete[] send_len;
    delete[] recv_len;
}
#endif

void Parallel::Sync_GPU(Patch *Pat, MyList<var> *VarList, int Symmetry) {
    int cpusize;
    MPI_Comm_size(MPI_COMM_WORLD, &cpusize);

    MyList<Parallel::gridseg> *dst;
    MyList<Parallel::gridseg> **src, **transfer_src, **transfer_dst;
    src = new MyList<Parallel::gridseg> *[cpusize];
    transfer_src = new MyList<Parallel::gridseg> *[cpusize];
    transfer_dst = new MyList<Parallel::gridseg> *[cpusize];

    dst = build_ghost_gsl(Pat); // ghost region only
    for (int node = 0; node < cpusize; node++) {
        src[node] = build_owned_gsl0(Pat, node);                              // for the part without ghost points and do not extend
        build_gstl(src[node], dst, &transfer_src[node], &transfer_dst[node]); // for transfer_src[node], data locate on cpu#node;                                                                                                                                            // but for transfer_dst[node] the data may locate on any node
    }

    gpu_transfer(transfer_src, transfer_dst, VarList, VarList, Symmetry);

    if (dst) dst->destroyList();
    for (int node = 0; node < cpusize; node++) {
        if (src[node]) src[node]->destroyList();
        if (transfer_src[node]) transfer_src[node]->destroyList();
        if (transfer_dst[node]) transfer_dst[node]->destroyList();
    }

    delete[] src;
    delete[] transfer_src;
    delete[] transfer_dst;
}

void Parallel::Sync_GPU(MyList<Patch> *PatL, MyList<var> *VarList, int Symmetry) {
    // Patch inner Synch
    MyList<Patch> *Pp = PatL;
    while (Pp) {
        Sync_GPU(Pp->data, VarList, Symmetry);
        Pp = Pp->next;
    }

    // Patch inter Synch
    int cpusize;
    MPI_Comm_size(MPI_COMM_WORLD, &cpusize);

    MyList<Parallel::gridseg> *dst;
    MyList<Parallel::gridseg> **src, **transfer_src, **transfer_dst;
    src = new MyList<Parallel::gridseg> *[cpusize];
    transfer_src = new MyList<Parallel::gridseg> *[cpusize];
    transfer_dst = new MyList<Parallel::gridseg> *[cpusize];

    dst = build_buffer_gsl(PatL); // buffer region only
    for (int node = 0; node < cpusize; node++) {
        src[node] = build_owned_gsl(PatL, node, 5, Symmetry);                 // for the part without ghost nor buffer points and do not extend
        build_gstl(src[node], dst, &transfer_src[node], &transfer_dst[node]); // for transfer[node], data locate on cpu#node
    }

    gpu_transfer(transfer_src, transfer_dst, VarList, VarList, Symmetry);

    if (dst) dst->destroyList();
    for (int node = 0; node < cpusize; node++) {
        if (src[node]) src[node]->destroyList();
        if (transfer_src[node]) transfer_src[node]->destroyList();
        if (transfer_dst[node]) transfer_dst[node]->destroyList();
    }

    delete[] src;
    delete[] transfer_src;
    delete[] transfer_dst;
}

void Parallel::Restrict_GPU(
    MyList<Patch> *PatcL, MyList<Patch> *PatfL,
    MyList<var> *VarList1 /* source */, MyList<var> *VarList2 /* target */,
    int Symmetry
) {
    if (PatcL->data->lev >= PatfL->data->lev)
    {
        cout << "Parallel::Restrict: meet requst of Restrict from lev#" << PatfL->data->lev << " to lev#" << PatcL->data->lev << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int cpusize;
    MPI_Comm_size(MPI_COMM_WORLD, &cpusize);

    MyList<Parallel::gridseg> *dst;
    MyList<Parallel::gridseg> **src, **transfer_src, **transfer_dst;
    src = new MyList<Parallel::gridseg> *[cpusize];
    transfer_src = new MyList<Parallel::gridseg> *[cpusize];
    transfer_dst = new MyList<Parallel::gridseg> *[cpusize];

    dst = build_complete_gsl(PatcL); // including ghost
    for (int node = 0; node < cpusize; node++)
    {
        // it seems bam always use this
        src[node] = build_owned_gsl(PatfL, node, 2, Symmetry); // - buffer - ghost
        build_gstl(src[node], dst, &transfer_src[node], &transfer_dst[node]); // for transfer[node], data locate on cpu#node
    }

    gpu_transfer(transfer_src, transfer_dst, VarList1, VarList2, Symmetry);

    if (dst)
        dst->destroyList();
    for (int node = 0; node < cpusize; node++)
    {
        if (src[node])
            src[node]->destroyList();
        if (transfer_src[node])
            transfer_src[node]->destroyList();
        if (transfer_dst[node])
            transfer_dst[node]->destroyList();
    }

    delete[] src;
    delete[] transfer_src;
    delete[] transfer_dst;
}

void Parallel::OutBdLow2Hi_GPU(
    Patch *Patc, Patch *Patf,
    MyList<var> *VarList1 /* source */, MyList<var> *VarList2 /* target */,
    int Symmetry
) {
    if (Patc->lev >= Patf->lev)
    {
        cout << "Parallel::OutBdLow2Hi: meet requst of Prolong from lev#" << Patc->lev << " to lev#" << Patf->lev << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int cpusize;
    MPI_Comm_size(MPI_COMM_WORLD, &cpusize);

    MyList<Parallel::gridseg> *dst;
    MyList<Parallel::gridseg> **src, **transfer_src, **transfer_dst;
    src = new MyList<Parallel::gridseg> *[cpusize];
    transfer_src = new MyList<Parallel::gridseg> *[cpusize];
    transfer_dst = new MyList<Parallel::gridseg> *[cpusize];

    dst = build_buffer_gsl(Patf); // buffer region only

    for (int node = 0; node < cpusize; node++)
    {
        src[node] = build_owned_gsl4(Patc, node, Symmetry);                   // - buffer - ghost - BD ghost
        build_gstl(src[node], dst, &transfer_src[node], &transfer_dst[node]); // for transfer[node], data locate on cpu#node
    }

    gpu_transfer(transfer_src, transfer_dst, VarList1, VarList2, Symmetry);

    if (dst)
        dst->destroyList();
    for (int node = 0; node < cpusize; node++)
    {
        if (src[node])
            src[node]->destroyList();
        if (transfer_src[node])
            transfer_src[node]->destroyList();
        if (transfer_dst[node])
            transfer_dst[node]->destroyList();
    }

    delete[] src;
    delete[] transfer_src;
    delete[] transfer_dst;
}

void Parallel::gpu_prepare_inter_time_level(
    Patch *Pat,
    MyList<var> *VarList1 /* source (t+dt) */, MyList<var> *VarList2 /* source (t) */,
    MyList<var> *VarList3 /* target (t+a*dt) */, int tindex
) { // Fused version
    int myrank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

    if (tindex != 0 && tindex != 1 && tindex != -1) {
        cout << "error tindex in Parallel::prepare_inter_time_level" << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MyList<Block> *BP = Pat->blb;
    while (BP) {
        Block *cg = BP->data;
        if (myrank == cg->rank) {
            MyList<var> *varl1 = VarList1;
            MyList<var> *varl2 = VarList2;
            MyList<var> *varl3 = VarList3;

            // 分批打包发送给 GPU
            while (varl1 && varl2 && varl3) {
                FusedTimeVars3 fused_vars;
                fused_vars.num_vars = 0;
                
                while (varl1 && varl2 && varl3 && fused_vars.num_vars < MAX_FUSED_VARS) {
                    fused_vars.ptrs1[fused_vars.num_vars] = cg->d_fgfs[varl1->data->sgfn];
                    fused_vars.ptrs2[fused_vars.num_vars] = cg->d_fgfs[varl2->data->sgfn];
                    fused_vars.ptrs3[fused_vars.num_vars] = cg->d_fgfs[varl3->data->sgfn];
                    fused_vars.num_vars++;
                    
                    varl1 = varl1->next;
                    varl2 = varl2->next;
                    varl3 = varl3->next;
                }
                
                gpu_fused_time_interp_3_launch(cg->stream, cg->shape, cg->shape_pad, fused_vars, tindex);
            }
        }
        if (BP == Pat->ble)
            break;
        BP = BP->next;
    }
}

void Parallel::gpu_prepare_inter_time_level(
    Patch *Pat,
    MyList<var> *VarList1 /* source (t+dt) */, MyList<var> *VarList2 /* source (t) */,
    MyList<var> *VarList3 /* source (t-dt) */, MyList<var> *VarList4 /* target (t+a*dt) */, int tindex
) { // Fused version
    int myrank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

    if (tindex != 0 && tindex != 1 && tindex != -1) {
        cout << "error tindex in long cgh::prepare_inter_time_level" << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MyList<Block> *BP = Pat->blb;
    while (BP) {
        Block *cg = BP->data;
        if (myrank == cg->rank) {
            MyList<var> *varl1 = VarList1;
            MyList<var> *varl2 = VarList2;
            MyList<var> *varl3 = VarList3;
            MyList<var> *varl4 = VarList4;

            while (varl1 && varl2 && varl3 && varl4) {
                FusedTimeVars4 fused_vars;
                fused_vars.num_vars = 0;

                while (varl1 && varl2 && varl3 && varl4 && fused_vars.num_vars < MAX_FUSED_VARS) {
                    fused_vars.ptrs1[fused_vars.num_vars] = cg->d_fgfs[varl1->data->sgfn];
                    fused_vars.ptrs2[fused_vars.num_vars] = cg->d_fgfs[varl2->data->sgfn];
                    fused_vars.ptrs3[fused_vars.num_vars] = cg->d_fgfs[varl3->data->sgfn];
                    fused_vars.ptrs4[fused_vars.num_vars] = cg->d_fgfs[varl4->data->sgfn];
                    fused_vars.num_vars++;

                    varl1 = varl1->next;
                    varl2 = varl2->next;
                    varl3 = varl3->next;
                    varl4 = varl4->next;
                }

                gpu_fused_time_interp_4_launch(cg->stream, cg->shape, cg->shape_pad, fused_vars, tindex);
            }
        }
        if (BP == Pat->ble)
            break;
        BP = BP->next;
    }
}

bool Parallel::PatList_Interp_Points_GPU(
    cudaStream_t stream,
    MyList<Patch> *PatL, MyList<var> *VarList,
    int NN, double *d_XX[3], 
    double *d_Shellf,
    int Symmetry
) {
    int myrank;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

    MyList<var> *varl = VarList;
    int num_var = 0;
    while (varl) {
        num_var++;
        varl = varl->next;
    }

    if (!PatL || !PatL->data) {
        return false;
    }

    double *d_local_shellf = GPUManager::getInstance().allocate_device_memory<double>(NN * num_var, stream);
    int *d_local_weight = GPUManager::getInstance().allocate_device_memory<int>(NN, stream);
    GPUManager::getInstance().memset_device_memory(d_local_shellf, NN * num_var, stream);
    GPUManager::getInstance().memset_device_memory(d_local_weight, NN, stream);

    int ordn = 2 * ghost_width;

    Patch *selected_patch = nullptr;
    Block *selected_block = nullptr;
    if (NN == 1) {
        double h_XX[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < dim; i++) {
            GPUManager::getInstance().sync_to_cpu(&h_XX[i], d_XX[i], 1, stream);
        }
        GPUManager::synchronize_stream(stream);

        MyList<Patch> *PL_select = PatL;
        while (PL_select && !selected_block) {
            Patch *patch = PL_select->data;
            double DH[3] = {0.0, 0.0, 0.0};
            bool patch_hit = true;
            for (int i = 0; i < dim; i++) {
                DH[i] = patch->getdX(i);
                double lld = patch->lli[i] * DH[i];
                double uud = patch->uui[i] * DH[i];
                if (h_XX[i] < patch->bbox[i] + lld || h_XX[i] > patch->bbox[dim + i] - uud) {
                    patch_hit = false;
                    break;
                }
            }
            if (patch_hit) {
                MyList<Block> *Bp_select = patch->blb;
                while (Bp_select) {
                    Block *BP = Bp_select->data;
                    bool block_hit = true;
                    for (int i = 0; i < dim; i++) {
                        double llb = (feq(BP->bbox[i], patch->bbox[i], DH[i] / 2)) ? BP->bbox[i] + patch->lli[i] * DH[i] : BP->bbox[i] + ghost_width * DH[i];
                        double uub = (feq(BP->bbox[dim + i], patch->bbox[dim + i], DH[i] / 2)) ? BP->bbox[dim + i] - patch->uui[i] * DH[i] : BP->bbox[dim + i] - ghost_width * DH[i];
                        if (h_XX[i] - llb < -DH[i] / 2 || h_XX[i] - uub > DH[i] / 2) {
                            block_hit = false;
                            break;
                        }
                    }
                    if (block_hit) {
                        selected_patch = patch;
                        selected_block = BP;
                        break;
                    }
                    if (Bp_select == patch->ble) break;
                    Bp_select = Bp_select->next;
                }
            }
            PL_select = PL_select->next;
        }
    }

    MyList<Patch> *PL = PatL;
    while (PL) {
        Patch *patch = PL->data;
        if (NN == 1 && selected_patch && patch != selected_patch) {
            PL = PL->next;
            continue;
        }

        double *DH = new double[dim];
        for (int i = 0; i < dim; i++) DH[i] = patch->getdX(i);

        MyList<Block> *Bp = patch->blb;
        while (Bp) {
            Block *BP = Bp->data;
            if (NN == 1 && selected_block && BP != selected_block) {
                if (Bp == patch->ble) break;
                Bp = Bp->next;
                continue;
            }
            if (myrank == BP->rank) {
                double llb[3] = {0}, uub[3] = {0};
                for (int i = 0; i < dim; i++) {
                    llb[i] = (feq(BP->bbox[i], patch->bbox[i], DH[i] / 2)) ? BP->bbox[i] + patch->lli[i] * DH[i] : BP->bbox[i] + ghost_width * DH[i];
                    uub[i] = (feq(BP->bbox[dim + i], patch->bbox[dim + i], DH[i] / 2)) ? BP->bbox[dim + i] - patch->uui[i] * DH[i] : BP->bbox[dim + i] - ghost_width * DH[i];
                }

                int shape_0 = BP->shape[0];
                int shape_1 = BP->shape[1];
                int shape_2 = BP->shape[2];

                varl = VarList;
                int k = 0;

                while (varl) {
                    FusedVars fused_vars;
                    fused_vars.num_vars = 0;

                    while (varl && fused_vars.num_vars < MAX_FUSED_VARS) {
                        fused_vars.ptrs[fused_vars.num_vars] = BP->d_fgfs[varl->data->sgfn];
                        fused_vars.SoA0[fused_vars.num_vars] = varl->data->SoA[0];
                        fused_vars.SoA1[fused_vars.num_vars] = varl->data->SoA[1];
                        fused_vars.SoA2[fused_vars.num_vars] = varl->data->SoA[2];

                        fused_vars.num_vars++;
                        varl = varl->next;
                    }

                    gpu_fused_global_interp_launch(
                        stream,
                        NN, dim,
                        d_XX[0], d_XX[1], d_XX[2],
                        shape_0, shape_1, shape_2,
                        BP->shape_pad[0], BP->shape_pad[1], BP->shape_pad[2],
                        BP->d_X[0], BP->d_X[1], BP->d_X[2],
                        fused_vars,
                        llb[0], llb[1], llb[2],
                        uub[0], uub[1], uub[2],
                        DH[0], DH[1], DH[2],
                        ordn, Symmetry,
                        k, num_var, d_local_shellf, d_local_weight
                    );

                    k += fused_vars.num_vars;
                }
            }
            if (Bp == patch->ble) break;
            Bp = Bp->next;
        }
        delete[] DH;
        PL = PL->next;
    }

    int *d_global_weight = GPUManager::getInstance().allocate_device_memory<int>(NN, stream);
    GPUManager::getInstance().memset_device_memory(d_global_weight, NN, stream);

#if MPI_CUDA_AWARE
    // CUDA MPI 分支：全在显存上操作
    GPUManager::synchronize_stream(stream);
    MPI_Allreduce(d_local_shellf, d_Shellf, NN * num_var, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(d_local_weight, d_global_weight, NN, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#else
    // 传统 MPI 分支：涉及大量 Host 数组声明与 CPU 拷贝
    double *h_local_shellf = new double[NN * num_var];
    int    *h_local_weight = new int[NN];
    GPUManager::getInstance().sync_to_cpu(h_local_shellf, d_local_shellf, NN * num_var, stream);
    GPUManager::getInstance().sync_to_cpu(h_local_weight, d_local_weight, NN, stream);

    double *h_global_shellf = new double[NN * num_var];
    int    *h_global_weight = new int[NN];
    GPUManager::synchronize_stream(stream);
    MPI_Allreduce(h_local_shellf, h_global_shellf, NN * num_var, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(h_local_weight, h_global_weight, NN, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    GPUManager::getInstance().sync_to_gpu(h_global_shellf, d_Shellf, NN * num_var, stream);
    GPUManager::getInstance().sync_to_gpu(h_global_weight, d_global_weight, NN, stream);
#endif

    int *d_err_flag = GPUManager::getInstance().allocate_device_memory<int>(1, stream);
    GPUManager::getInstance().memset_device_memory(d_err_flag, 1, stream);

    gpu_normalize_shellf_launch(stream, NN, num_var, d_Shellf, d_global_weight, d_err_flag);

    int h_err_flag = 0;
    GPUManager::getInstance().sync_to_cpu(&h_err_flag, d_err_flag, 1, stream);

    bool success = true;
    GPUManager::synchronize_stream(stream);

    if (h_err_flag > 0) {
        checkpatchlist(PatL, false);
        success = false;
    }

#if !MPI_CUDA_AWARE
    // 只有在非 CUDA MPI 下才需要释放这些 Host 数组
    delete[] h_local_shellf; 
    delete[] h_local_weight;
    delete[] h_global_shellf; 
    delete[] h_global_weight;
#endif

    GPUManager::getInstance().free_device_memory(d_local_shellf, NN * num_var, stream);
    GPUManager::getInstance().free_device_memory(d_local_weight, NN, stream);
    GPUManager::getInstance().free_device_memory(d_global_weight, NN, stream);
    GPUManager::getInstance().free_device_memory(d_err_flag, 1, stream);
    
    return success;
}

void Parallel::gpu_prepare_inter_time_level(
    MyList<Patch> *PatL,
    MyList<var> *VarList1 /* source (t+dt) */, MyList<var> *VarList2 /* source (t) */,
    MyList<var> *VarList3 /* source (t-dt) */, MyList<var> *VarList4 /* target (t+a*dt) */, int tindex
) {
    while (PatL) {
        gpu_prepare_inter_time_level(PatL->data, VarList1, VarList2, VarList3, VarList4, tindex);
        PatL = PatL->next;
    }
}

void Parallel::gpu_prepare_inter_time_level(
    MyList<Patch> *PatL,
    MyList<var> *VarList1 /* source (t+dt) */, MyList<var> *VarList2 /* source (t) */,
    MyList<var> *VarList3 /* target (t+a*dt) */, int tindex
) {
    while (PatL) {
        prepare_inter_time_level(PatL->data, VarList1, VarList2, VarList3, tindex);
        PatL = PatL->next;
    }
}

void Parallel::gpu_fill_level_data(
    MyList<Patch> *PatLd, MyList<Patch> *PatLs, MyList<Patch> *PatcL,
    MyList<var> *OldList, MyList<var> *StateList, MyList<var> *FutureList,
    MyList<var> *tmList, int Symmetry, bool BB, bool CC
) {
    if (PatLd->data->lev != PatLs->data->lev) {
        cout << "Parallel::fill_level_data: meet requst from lev#" << PatLs->data->lev << " to lev#" << PatLd->data->lev << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (PatLd->data->lev <= PatcL->data->lev) {
        cout << "Parallel::fill_level_data: meet prolong requst from lev#" << PatcL->data->lev << " to lev#" << PatLd->data->lev << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int cpusize;
    MPI_Comm_size(MPI_COMM_WORLD, &cpusize);

    MyList<var> *VarList = 0;
    MyList<var> *p;
    p = StateList;
    while (p) {
        if (VarList) VarList->insert(p->data);
        else VarList = new MyList<var>(p->data);
        p = p->next;
    }
    p = FutureList;
    while (p) {
        if (VarList) VarList->insert(p->data);
        else VarList = new MyList<var>(p->data);
        p = p->next;
    }

    MyList<Parallel::gridseg> *dst;
    MyList<Parallel::gridseg> **src, **transfer_src, **transfer_dst;
    src = new MyList<Parallel::gridseg> *[cpusize];
    transfer_src = new MyList<Parallel::gridseg> *[cpusize];
    transfer_dst = new MyList<Parallel::gridseg> *[cpusize];

    dst = build_complete_gsl(PatLd); // including ghost
    // copy part
    for (int node = 0; node < cpusize; node++) {
        src[node] = build_owned_gsl(PatLs, node, 0, Symmetry);                // similar to Sync
        build_gstl(src[node], dst, &transfer_src[node], &transfer_dst[node]); // for transfer[node], data locate on cpu#node
    }

    gpu_transfer(transfer_src, transfer_dst, VarList, VarList, Symmetry);

    for (int node = 0; node < cpusize; node++) {
        if (src[node]) src[node]->destroyList();
        if (transfer_src[node]) transfer_src[node]->destroyList();
        if (transfer_dst[node]) transfer_dst[node]->destroyList();
    }

    MyList<Parallel::gridseg> *dsts, *dstd;
    dsts = build_complete_gsl_virtual(PatLs);
    dstd = dst;
    dst = gsl_subtract(dstd, dsts);
    if (dstd) dstd->destroyList();
    if (dsts) dsts->destroyList();

    if (dst) {
        // prolongation part
        for (int node = 0; node < cpusize; node++) {
            src[node] = build_owned_gsl(PatcL, node, 4, Symmetry);                // - buffer - ghost - BD ghost
            build_gstl(src[node], dst, &transfer_src[node], &transfer_dst[node]); // for transfer[node], data locate on cpu#node
        }

        if (CC) {
            // for FutureList
            // restrict first~~~>
            {
                Restrict_GPU(PatcL, PatLs, FutureList, FutureList, Symmetry);
                Sync_GPU(PatcL, FutureList, Symmetry);
            }
            //<~~~prolong then
            gpu_transfer(transfer_src, transfer_dst, FutureList, FutureList, Symmetry);

            // for StateList
            // time interpolation part
            if (BB) gpu_prepare_inter_time_level(PatcL, FutureList, StateList, OldList, tmList, 0); // use SynchList_pre as temporal storage space
            else gpu_prepare_inter_time_level(PatcL, FutureList, StateList, tmList, 0); // use SynchList_pre as temporal storage space
            
            {
                Restrict_GPU(PatcL, PatLs, StateList, tmList, Symmetry);
                Sync_GPU(PatcL, tmList, Symmetry);
            }
            //<~~~prolong then
            gpu_transfer(transfer_src, transfer_dst, tmList, StateList, Symmetry);
        }
        else {
            // for both FutureList and StateList
            // restrict first~~~>
            {
                Restrict_GPU(PatcL, PatLs, VarList, VarList, Symmetry);
                Sync_GPU(PatcL, VarList, Symmetry);
            }
            //<~~~prolong then
            gpu_transfer(transfer_src, transfer_dst, VarList, VarList, Symmetry);
        }

        for (int node = 0; node < cpusize; node++) {
            if (src[node])
                src[node]->destroyList();
            if (transfer_src[node])
                transfer_src[node]->destroyList();
            if (transfer_dst[node])
                transfer_dst[node]->destroyList();
        }

        dst->destroyList();
    }

    delete[] src;
    delete[] transfer_src;
    delete[] transfer_dst;

    VarList->clearList();
}

double Parallel::L2Norm_GPU(Patch *Pat, var *vf) {
    int myrank;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

    double tvf = 0.0;
    int BDW = ghost_width;

    // 1. 在显存上分配当前进程的本地求和标量，并清零
    double* d_local_sum = GPUManager::getInstance().allocate_device_memory<double>(1);
    GPUManager::getInstance().memset_device_memory(d_local_sum, 1);
    GPUManager::getInstance().synchronize_memory();

    // 2. 异步发射所有 Block 的 Kernel，它们会自动并发地归约到 d_local_sum

    // 2. 异步发射所有 Block 的 Kernel，它们会自动并发地归约到 d_local_sum
    MyList<Block> *BP = Pat->blb;
    while (BP) {
        Block *cg = BP->data;
        if (myrank == cg->rank) {
            gpu_l2normhelper_launch(
                cg->stream,
                cg->shape, cg->shape_pad,
                cg->X[0], cg->X[1], cg->X[2],
                Pat->bbox[0], Pat->bbox[1], Pat->bbox[2],
                Pat->bbox[3], Pat->bbox[4], Pat->bbox[5],
                cg->d_fgfs[vf->sgfn], d_local_sum, BDW
            );
        }
        if (BP == Pat->ble)
            break;
        BP = BP->next;
    }

    GPUManager::getInstance().synchronize_all();

#if MPI_CUDA_AWARE
    // 3A. CUDA MPI：直接在显存上进行全局 Allreduce
    double* d_global_sum = GPUManager::getInstance().allocate_device_memory<double>(1);
    MPI_Allreduce(d_local_sum, d_global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    
    GPUManager::getInstance().sync_to_cpu(&tvf, d_global_sum, 1);
    GPUManager::getInstance().free_device_memory(d_global_sum, 1);
#else
    // 3B. 传统 MPI 回退逻辑
    double h_local_sum = 0.0;
    GPUManager::getInstance().sync_to_cpu(&h_local_sum, d_local_sum, 1);
    GPUManager::getInstance().synchronize_memory(); 

    MPI_Allreduce(&h_local_sum, &tvf, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

    GPUManager::getInstance().free_device_memory(d_local_sum, 1);
    return sqrt(tvf);
}

void Parallel::Dump_Data_GPU(MyList<Patch> *PL, MyList<var> *DumpList, char *tag, double time, double dT) {
    int myrank;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    Helper::move_to_cpu_whole(PL, myrank, DumpList);
    MyList<Patch> *Pp;
    Pp = PL;
    int grd = 0;
    while (Pp)
    {
        Patch *PP = Pp->data;
        Dump_Data(PP, DumpList, tag, time, dT, grd);
        grd++;
        Pp = Pp->next;
    }
}

void Parallel::d2Dump_Data_GPU(MyList<Patch> *PL, MyList<var> *DumpList, char *tag, double time, double dT) {
    int myrank;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    Helper::move_to_cpu_whole(PL, myrank, DumpList);
    MyList<Patch> *Pp;
    Pp = PL;
    int grd = 0;
    while (Pp)
    {
        Patch *PP = Pp->data;
        d2Dump_Data(PP, DumpList, tag, time, dT, grd);
        grd++;
        Pp = Pp->next;
    }
}