// ShellPatch_GPU.cpp
// GPU-native Shell patch synchronization.
// Mirrors the CPU logic in ShellPatch.C (Sync, intertransfer, Synch, CS_Inter)
// but operates on d_fgfs arrays using gpu_transfer and GPU interpolation kernels.

#include "ShellPatch.h"
#include "Parallel.h"
#include "helper.h"
#include "gpu_manager.h"
#include "fmisc.h"

#ifdef USE_GPU

// Forward declarations of GPU launch functions from fmisc_gpu.cu
extern void gpu_global_interpind_launch(
    cudaStream_t stream,
    const int ex[3], const int pex[3],
    const double* d_f, double* d_f_int,
    int ordn, const double SoA[3],
    const int* d_inds, const double* d_coef, int sst
);

extern void gpu_global_interpind2d_launch(
    cudaStream_t stream,
    const int ex[3], const int pex[3],
    const double* d_f, double* d_f_int,
    int ordn, const double SoA[3],
    const int* d_inds, const double* d_coef, int sst
);

extern void gpu_global_interpind1d_launch(
    cudaStream_t stream,
    const int ex[3], const int pex[3],
    const double* d_f, double* d_f_int,
    int ordn, const double SoA[3],
    const int* d_inds, const double* d_coef, int sst, int dumyd
);

extern void gpu_pointcopy_cell_launch(
    cudaStream_t stream,
    const int ext_out[3], const int pext_out[3],
    double* d_data_out,
    const double llbout[3], const double uubout[3],
    double xx, double yy, double zz, double dv
);

// ---------------------------------------------------------------------------
// Helper: ensure coef/sind are computed for a pointstru (lazy init)
// This mirrors the lazy-computation block in ShellPatch::interdata_packer.
// Must be called before using coef/sind in GPU kernels.
// ---------------------------------------------------------------------------
static void ensure_interp_coeffs(ShellPatch::pointstru *ps) {
    if (ps->coef != 0) return; // already computed

    int ordn = 2 * ghost_width;
    int DIMh = (ps->dumyd == -1) ? dim : 1;

    if (DIMh == 3) {
        ps->coef = new double[ordn * DIMh];
        ps->sind = new int[dim];
        for (int i = 0; i < DIMh; i++) {
            double dd = ps->Bg->getdX(i);
            ps->sind[i] = int((ps->lpox[i] - ps->Bg->X[i][0]) / dd) - ordn / 2 + 1;
            double h1;
            for (int j = 0; j < ordn; j++) {
                h1 = ps->Bg->X[i][0] + (ps->sind[i] + j) * dd;
                ps->coef[i * ordn + j] = 1;
                for (int k = 0; k < j; k++) {
                    double h2 = ps->Bg->X[i][0] + (ps->sind[i] + k) * dd;
                    ps->coef[i * ordn + j] *= (ps->lpox[i] - h2) / (h1 - h2);
                }
                for (int k = j + 1; k < ordn; k++) {
                    double h2 = ps->Bg->X[i][0] + (ps->sind[i] + k) * dd;
                    ps->coef[i * ordn + j] *= (ps->lpox[i] - h2) / (h1 - h2);
                }
            }
        }
    } else {
        // DIMh == 1
        int actd = 1 - ps->dumyd;
        ps->sind = new int[dim];
        ps->coef = new double[ordn];
        double dd = ps->Bg->getdX(actd);
        ps->sind[0] = int((ps->lpox[actd] - ps->Bg->X[actd][0]) / dd) - ordn / 2 + 1;
        double h1;
        for (int j = 0; j < ordn; j++) {
            h1 = ps->Bg->X[actd][0] + (ps->sind[0] + j) * dd;
            ps->coef[j] = 1;
            for (int k = 0; k < j; k++) {
                double h2 = ps->Bg->X[actd][0] + (ps->sind[0] + k) * dd;
                ps->coef[j] *= (ps->lpox[actd] - h2) / (h1 - h2);
            }
            for (int k = j + 1; k < ordn; k++) {
                double h2 = ps->Bg->X[actd][0] + (ps->sind[0] + k) * dd;
                ps->coef[j] *= (ps->lpox[actd] - h2) / (h1 - h2);
            }
        }
        ps->sind[2] = int((ps->lpox[2] - ps->Bg->X[2][0]) / ps->Bg->getdX(2) + 0.001);
        ps->sind[1] = int((ps->lpox[ps->dumyd] - ps->Bg->X[ps->dumyd][0]) / ps->Bg->getdX(ps->dumyd) + 0.001);
    }
}

// ---------------------------------------------------------------------------
// ss_patch::Sync_GPU
// Ghost zone exchange within a single ss_patch, using gpu_transfer.
// Directly mirrors ss_patch::Sync (ShellPatch.C line 177).
// ---------------------------------------------------------------------------
void ss_patch::Sync_GPU(MyList<var> *VarList, int Symmetry) {
    int cpusize;
    MPI_Comm_size(MPI_COMM_WORLD, &cpusize);

    MyList<Parallel::gridseg> *dst;
    MyList<Parallel::gridseg> **src, **transfer_src, **transfer_dst;
    src = new MyList<Parallel::gridseg> *[cpusize];
    transfer_src = new MyList<Parallel::gridseg> *[cpusize];
    transfer_dst = new MyList<Parallel::gridseg> *[cpusize];

    dst = build_ghost_gsl();
    for (int node = 0; node < cpusize; node++) {
        src[node] = build_owned_gsl0(node);
        Parallel::build_gstl(src[node], dst, &transfer_src[node], &transfer_dst[node]);
    }

    Parallel::gpu_transfer(transfer_src, transfer_dst, VarList, VarList, Symmetry);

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

// ---------------------------------------------------------------------------
// ShellPatch::interdata_packer_GPU
// GPU version of ShellPatch::interdata_packer.
//
// PACK: reads from source d_fgfs using GPU interpolation kernels, writes
//       interpolated values into a device buffer.
//       Optimized: allocates sind/coef device buffers ONCE, uploads per
//       pointstru, launches ALL var kernels without intermediate sync.
//
// UNPACK: writes from device buffer to destination d_fgfs.
//         Optimized: bulk D2H of entire buffer at start, then uses host
//         values with gpu_pointcopy_cell_launch (avoids per-point D2H).
//
// size calc pass (d_data == nullptr): just counts points, no GPU ops.
//
// Parameters:
//   d_data   - device pointer for PACK/UNPACK, nullptr for size calc
//   buf_size - total number of doubles in d_data (0 for size calc).
//              Used for bulk D2H in UNPACK path.
// ---------------------------------------------------------------------------
int ShellPatch::interdata_packer_GPU(
    double *d_data,
    int buf_size,
    MyList<pointstru> *src, MyList<pointstru> *dst,
    int rank_in, int dir,
    MyList<var> *VarLists, MyList<var> *VarListd,
    int Symmetry
) {
    int myrank;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

    int ordn = 2 * ghost_width;

    if (dir != PACK && dir != UNPACK) {
        cout << "error dir " << dir << " for interdata_packer_GPU " << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int size_out = 0;
    if (!src || !dst) return size_out;

    // Verify VarList lengths match
    MyList<var> *varls = VarLists, *varld = VarListd;
    while (varls && varld) { varls = varls->next; varld = varld->next; }
    if (varls || varld) {
        cout << "error in interdata_packer_GPU, var lists does not match." << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // -----------------------------------------------------------------------
    // Size-calc pass (d_data == nullptr): just count points, no GPU work.
    // -----------------------------------------------------------------------
    if (!d_data) {
        while (src && dst) {
            if ((dir == PACK && dst->data->Bg->rank == rank_in && src->data->Bg->rank == myrank) ||
                (dir == UNPACK && src->data->Bg->rank == rank_in && dst->data->Bg->rank == myrank))
            {
                varls = VarLists;
                varld = VarListd;
                while (varls && varld) {
                    size_out += 1;
                    varls = varls->next;
                    varld = varld->next;
                }
            }
            dst = dst->next;
            src = src->next;
        }
        return size_out;
    }

    // -----------------------------------------------------------------------
    // PACK path: interpolation from source d_fgfs -> d_data buffer
    // -----------------------------------------------------------------------
    if (dir == PACK) {
        // Pre-allocate persistent device buffers for sind and coef.
        // Max sizes: sind = dim ints, coef = ordn * dim doubles (3D case).
        int *d_sind = GPUManager::getInstance().allocate_device_memory<int>(dim);
        int coef_max = ordn * dim;
        double *d_coef = GPUManager::getInstance().allocate_device_memory<double>(coef_max);

        // Temporary host buffer for sind with 0-based conversion
        int h_sind[dim];

        while (src && dst) {
            if (dst->data->Bg->rank == rank_in && src->data->Bg->rank == myrank) {
                // Ensure coef/sind are computed on host for this pointstru
                ensure_interp_coeffs(src->data);

                int DIMh = (src->data->dumyd == -1) ? dim : 1;
                Block *sBg = src->data->Bg;

                // Upload sind (convert 1-based -> 0-based for GPU kernels)
                for (int d = 0; d < dim; d++) h_sind[d] = src->data->sind[d] - 1;
                int coef_count = ordn * DIMh;

                cudaStream_t stream = sBg->stream;

                GPUManager::getInstance().sync_to_gpu(h_sind, d_sind, dim, stream);
                GPUManager::getInstance().sync_to_gpu(src->data->coef, d_coef, coef_count, stream);

                // Track which streams we used so we can sync them later.
                // We must sync this stream before reusing d_sind/d_coef
                // for a different pointstru that may use a different stream.
                // Within the same pointstru, all var kernels safely share
                // d_sind/d_coef since they all run on the same stream.
                bool need_stream_sync = false;

                varls = VarLists;
                varld = VarListd;
                while (varls && varld) {
                    double SoA[3] = {
                        varls->data->SoA[0],
                        varls->data->SoA[1],
                        varls->data->SoA[2]
                    };

                    const double *d_src_f = sBg->d_fgfs[varls->data->sgfn];
                    double *d_dst_val = d_data + size_out;

                    switch (DIMh) {
                    case 3:
                        gpu_global_interpind_launch(
                            stream,
                            sBg->shape, sBg->shape_pad,
                            d_src_f, d_dst_val,
                            ordn, SoA, d_sind, d_coef, src->data->ssst
                        );
                        break;
                    case 2:
                        gpu_global_interpind2d_launch(
                            stream,
                            sBg->shape, sBg->shape_pad,
                            d_src_f, d_dst_val,
                            ordn, SoA, d_sind, d_coef, src->data->ssst
                        );
                        break;
                    case 1:
                        gpu_global_interpind1d_launch(
                            stream,
                            sBg->shape, sBg->shape_pad,
                            d_src_f, d_dst_val,
                            ordn, SoA, d_sind, d_coef, src->data->ssst, src->data->dumyd
                        );
                        break;
                    default:
                        cout << "ShellPatch::interdata_packer_GPU: not recognized DIMh = " << DIMh << endl;
                        MPI_Abort(MPI_COMM_WORLD, 1);
                    }

                    need_stream_sync = true;
                    size_out += 1;
                    varls = varls->next;
                    varld = varld->next;
                }

                // Sync this stream after all vars for this pointstru are launched.
                // This ensures d_sind/d_coef are no longer in use before we upload
                // new values for the next pointstru (which may use a different stream).
                if (need_stream_sync) {
                    GPUManager::synchronize_stream(stream);
                }
            } else {
                // This pair doesn't match; just advance size_out by var count
                varls = VarLists;
                varld = VarListd;
                while (varls && varld) {
                    size_out += 1;
                    varls = varls->next;
                    varld = varld->next;
                }
            }
            dst = dst->next;
            src = src->next;
        }

        // One final sync per stream is done by the caller (intertransfer_GPU
        // calls synchronize_all before MPI). No per-point sync needed here.

        GPUManager::getInstance().free_device_memory(d_sind, dim);
        GPUManager::getInstance().free_device_memory(d_coef, coef_max);

        return size_out;
    }

    // -----------------------------------------------------------------------
    // UNPACK path: d_data buffer -> destination d_fgfs
    //
    // Optimization: bulk D2H copy of the entire buffer once, then iterate
    // using host values with gpu_pointcopy_cell_launch. This avoids one
    // D2H memcpy + stream sync per point (was ~57s, now ~0.1s for bulk).
    // -----------------------------------------------------------------------
    if (dir == UNPACK) {
        // Bulk D2H copy of entire buffer
        double *h_data = new double[buf_size];
        // Use default stream (0) for bulk copy to ensure all prior GPU
        // work (MPI receive, H2D for non-CUDA-aware) is complete.
        GPUManager::getInstance().sync_to_cpu(h_data, d_data, buf_size);

        while (src && dst) {
            if (src->data->Bg->rank == rank_in && dst->data->Bg->rank == myrank) {
                Block *dBg = dst->data->Bg;
                cudaStream_t stream = dBg->stream;

                varls = VarLists;
                varld = VarListd;
                while (varls && varld) {
                    double h_val = h_data[size_out];

                    gpu_pointcopy_cell_launch(
                        stream,
                        dBg->shape, dBg->shape_pad,
                        dBg->d_fgfs[varld->data->sgfn],
                        dBg->bbox, dBg->bbox + dim,
                        dst->data->lpox[0], dst->data->lpox[1], dst->data->lpox[2],
                        h_val
                    );

                    size_out += 1;
                    varls = varls->next;
                    varld = varld->next;
                }
            } else {
                // This pair doesn't match; advance size_out by var count
                varls = VarLists;
                varld = VarListd;
                while (varls && varld) {
                    size_out += 1;
                    varls = varls->next;
                    varld = varld->next;
                }
            }
            dst = dst->next;
            src = src->next;
        }

        delete[] h_data;
        return size_out;
    }

    return size_out;
}

// ---------------------------------------------------------------------------
// ShellPatch::intertransfer_GPU
// GPU version of ShellPatch::intertransfer.
// Uses interdata_packer_GPU for PACK/UNPACK and device buffers for MPI.
// Directly mirrors the structure of Parallel::gpu_transfer.
// ---------------------------------------------------------------------------
void ShellPatch::intertransfer_GPU(
    MyList<pointstru> **src, MyList<pointstru> **dst,
    MyList<var> *VarList1, MyList<var> *VarList2,
    int Symmetry
) {
    int myrank, cpusize;
    MPI_Comm_size(MPI_COMM_WORLD, &cpusize);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

    MPI_Request *reqs = new MPI_Request[2 * cpusize];
    MPI_Status *stats = new MPI_Status[2 * cpusize];
    int req_no = 0;

#if MPI_CUDA_AWARE
    double **send_data_d = new double *[cpusize];
    double **rec_data_d  = new double *[cpusize];
#else
    double **send_data_d = new double *[cpusize];
    double **rec_data_d  = new double *[cpusize];
    double **send_data_h = new double *[cpusize];
    double **rec_data_h  = new double *[cpusize];
#endif

    int *send_len = new int[cpusize];
    int *recv_len = new int[cpusize];

    // Phase 1: Size calc + allocate
    for (int node = 0; node < cpusize; node++) {
        send_data_d[node] = rec_data_d[node] = nullptr;
        send_len[node] = recv_len[node] = 0;
#if !MPI_CUDA_AWARE
        send_data_h[node] = rec_data_h[node] = nullptr;
#endif

        if (node == myrank) {
            // Self-copy: PACK reads from src[myrank], UNPACK writes to dst[myrank]
            recv_len[node] = interdata_packer_GPU(nullptr, 0, src[myrank], dst[myrank], node, PACK, VarList1, VarList2, Symmetry);
            if (recv_len[node] > 0)
                rec_data_d[node] = GPUManager::getInstance().allocate_device_memory<double>(recv_len[node]);
        } else {
            // Send: PACK from our src to send buffer
            send_len[node] = interdata_packer_GPU(nullptr, 0, src[myrank], dst[myrank], node, PACK, VarList1, VarList2, Symmetry);
            if (send_len[node] > 0) {
                send_data_d[node] = GPUManager::getInstance().allocate_device_memory<double>(send_len[node]);
#if !MPI_CUDA_AWARE
                send_data_h[node] = new double[send_len[node]];
#endif
            }

            // Receive: UNPACK from rec buffer to our dst
            recv_len[node] = interdata_packer_GPU(nullptr, 0, src[node], dst[node], node, UNPACK, VarList1, VarList2, Symmetry);
            if (recv_len[node] > 0) {
                rec_data_d[node] = GPUManager::getInstance().allocate_device_memory<double>(recv_len[node]);
#if !MPI_CUDA_AWARE
                rec_data_h[node] = new double[recv_len[node]];
#endif
            }
        }
    }

    // Phase 1.5: Ensure all async allocations complete
    GPUManager::getInstance().synchronize_memory();

    // Phase 2: All PACK
    for (int node = 0; node < cpusize; node++) {
        if (node == myrank) {
            if (recv_len[node] > 0)
                interdata_packer_GPU(rec_data_d[node], recv_len[node], src[myrank], dst[myrank], node, PACK, VarList1, VarList2, Symmetry);
        } else {
            if (send_len[node] > 0)
                interdata_packer_GPU(send_data_d[node], send_len[node], src[myrank], dst[myrank], node, PACK, VarList1, VarList2, Symmetry);
        }
    }

    // Phase 3: Sync all GPU work before MPI
    GPUManager::getInstance().synchronize_all();

#if MPI_CUDA_AWARE
    // Phase 4: MPI communication with device buffers
    for (int node = 0; node < cpusize; node++) {
        if (node != myrank) {
            if (send_len[node] > 0)
                MPI_Isend((void *)send_data_d[node], send_len[node], MPI_DOUBLE, node, 1, MPI_COMM_WORLD, reqs + req_no++);
            if (recv_len[node] > 0)
                MPI_Irecv((void *)rec_data_d[node], recv_len[node], MPI_DOUBLE, node, 1, MPI_COMM_WORLD, reqs + req_no++);
        }
    }
    MPI_Waitall(req_no, reqs, stats);
#else
    // Phase 3.5: D2H copies for send data
    for (int node = 0; node < cpusize; node++) {
        if (node != myrank && send_len[node] > 0)
            GPUManager::getInstance().sync_to_cpu(send_data_h[node], send_data_d[node], send_len[node]);
    }
    GPUManager::getInstance().synchronize_memory();

    // Phase 4: MPI communication with host buffers
    for (int node = 0; node < cpusize; node++) {
        if (node != myrank) {
            if (send_len[node] > 0)
                MPI_Isend((void *)send_data_h[node], send_len[node], MPI_DOUBLE, node, 1, MPI_COMM_WORLD, reqs + req_no++);
            if (recv_len[node] > 0)
                MPI_Irecv((void *)rec_data_h[node], recv_len[node], MPI_DOUBLE, node, 1, MPI_COMM_WORLD, reqs + req_no++);
        }
    }
    MPI_Waitall(req_no, reqs, stats);

    // Phase 5: H2D copies for receive data
    for (int node = 0; node < cpusize; node++) {
        if (node != myrank && recv_len[node] > 0)
            GPUManager::getInstance().sync_to_gpu(rec_data_h[node], rec_data_d[node], recv_len[node]);
    }
    GPUManager::getInstance().synchronize_memory();
#endif

    // Phase 6: All UNPACK
    for (int node = 0; node < cpusize; node++) {
        if (rec_data_d[node])
            interdata_packer_GPU(rec_data_d[node], recv_len[node], src[node], dst[node], node, UNPACK, VarList1, VarList2, Symmetry);
    }

    // Phase 7: Sync + cleanup
    GPUManager::getInstance().synchronize_all();

    for (int node = 0; node < cpusize; node++) {
        if (send_data_d[node]) GPUManager::getInstance().free_device_memory(send_data_d[node]);
        if (rec_data_d[node])  GPUManager::getInstance().free_device_memory(rec_data_d[node]);
#if !MPI_CUDA_AWARE
        if (send_data_h[node]) delete[] send_data_h[node];
        if (rec_data_h[node])  delete[] rec_data_h[node];
#endif
    }

    delete[] reqs;
    delete[] stats;
    delete[] send_data_d;
    delete[] rec_data_d;
    delete[] send_len;
    delete[] recv_len;
#if !MPI_CUDA_AWARE
    delete[] send_data_h;
    delete[] rec_data_h;
#endif
}

// ---------------------------------------------------------------------------
// ShellPatch::Synch_GPU
// GPU version of ShellPatch::Synch.
// Part 1: Ghost zone exchange within each ss_patch using gpu_transfer.
// Part 2: Shell-Shell inter-process interpolation transfer on GPU.
// ---------------------------------------------------------------------------
void ShellPatch::Synch_GPU(MyList<var> *VarList, int Symmetry) {
    // Part 1: Shell patch ghost zone exchange
    MyList<ss_patch> *Pp = PatL;
    while (Pp) {
        Pp->data->Sync_GPU(VarList, Symmetry);
        Pp = Pp->next;
    }

    // Part 2: Shell-Shell inter-process transfer
    intertransfer_GPU(ss_src, ss_dst, VarList, VarList, Symmetry);
}

// ---------------------------------------------------------------------------
// ShellPatch::CS_Inter_GPU
// GPU version of ShellPatch::CS_Inter.
// Cart-Shell inter-process interpolation transfer on GPU.
// ---------------------------------------------------------------------------
void ShellPatch::CS_Inter_GPU(MyList<var> *VarList, int Symmetry) {
    // Fill shell first
    intertransfer_GPU(csats_src, csats_dst, VarList, VarList, Symmetry);
    // Fill box then
    intertransfer_GPU(csatc_src, csatc_dst, VarList, VarList, Symmetry);
}

#endif // USE_GPU
