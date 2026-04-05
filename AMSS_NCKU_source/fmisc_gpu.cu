#include <cuda_runtime.h>
#include <math.h>

#include <iostream>
#include "gpu_manager.h"
#include "fmisc_gpu.cuh"
#include "fmisc.h"
#include "macrodef.h"
#include "MyList.h"
#include "var.h"
#include "MPatch.h"

__global__ void lowerboundset_kernel(
    int ex0, int ex1, int ex2,
    int pex0, int pex1,
    double* chi0, double TINNY
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    int idx = i + j * pex0 + k * pex0 * pex1;
    if (chi0[idx] < TINNY) chi0[idx] = TINNY;
}

void gpu_lowerboundset_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    double* d_chi0, double TINNY
) {
    dim3 block(32, 8, 1);
    dim3 grid((ex[0] + block.x - 1) / block.x,
              (ex[1] + block.y - 1) / block.y,
              (ex[2] + block.z - 1) / block.z);

    lowerboundset_kernel<<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2], pex[0], pex[1], d_chi0, TINNY
    );
}

__global__ void gpu_pack_kernel(
    const double* __restrict__ src_3d, double* __restrict__ dst_1d,
    int src_pnx, int src_pny,
    int dst_nx, int dst_ny, int dst_nz,
    int off_x, int off_y, int off_z
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= dst_nx || j >= dst_ny || k >= dst_nz) return;

    int src_idx = (i + off_x)
                   + src_pnx * ((j + off_y)
                   + src_pny * (k + off_z));

    int dst_idx = i
                   + dst_nx * (j + dst_ny * k);

    dst_1d[dst_idx] = src_3d[src_idx];
}

__global__ void gpu_unpack_kernel(
    const double* __restrict__ src_1d, double* __restrict__ dst_3d,
    int dst_pnx, int dst_pny,
    int src_nx, int src_ny, int src_nz,
    int off_x, int off_y, int off_z
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= src_nx || j >= src_ny || k >= src_nz) return;

    int src_idx = i
                   + src_nx * (j + src_ny * k);

    int dst_idx = (i + off_x)
                   + dst_pnx * ((j + off_y)
                   + dst_pny * (k + off_z));

    dst_3d[dst_idx] = src_1d[src_idx];
}

void gpu_pack_launch(
    cudaStream_t stream, const double* d_src_3d, double* d_dst_1d,
    int src_pnx, int src_pny, int dst_nx, int dst_ny, int dst_nz,
    int off_x, int off_y, int off_z
) {
    dim3 block(32, 8, 1);
    dim3 grid((dst_nx + block.x - 1) / block.x,
              (dst_ny + block.y - 1) / block.y,
              (dst_nz + block.z - 1) / block.z);

    gpu_pack_kernel<<<grid, block, 0, stream>>>(
        d_src_3d, d_dst_1d, src_pnx, src_pny, dst_nx, dst_ny, dst_nz, off_x, off_y, off_z
    );
}

void gpu_unpack_launch(
    cudaStream_t stream, const double* d_src_1d, double* d_dst_3d,
    int dst_pnx, int dst_pny, int src_nx, int src_ny, int src_nz,
    int off_x, int off_y, int off_z
) {
    dim3 block(32, 8, 1);
    dim3 grid((src_nx + block.x - 1) / block.x,
              (src_ny + block.y - 1) / block.y,
              (src_nz + block.z - 1) / block.z);

    gpu_unpack_kernel<<<grid, block, 0, stream>>>(
        d_src_1d, d_dst_3d, dst_pnx, dst_pny, src_nx, src_ny, src_nz, off_x, off_y, off_z
    );
}

// =====================================================================
// Time Level Interpolation Kernels
// =====================================================================

__global__ void average_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1,
    const double* f1, const double* f2, double* fout
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    int idx = i + j * pex0 + k * pex0 * pex1;
    fout[idx] = 0.5 * (f1[idx] + f2[idx]);
}

__global__ void average3_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1,
    const double* f1, const double* f2, double* fout
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    int idx = i + j * pex0 + k * pex0 * pex1;
    fout[idx] = 0.75 * f1[idx] + 0.25 * f2[idx];
}

__global__ void average2_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1,
    const double* f1, const double* f2, const double* f3, double* fout
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    int idx = i + j * pex0 + k * pex0 * pex1;
    fout[idx] = (3.0 / 8.0) * f1[idx] + (3.0 / 4.0) * f2[idx] - (1.0 / 8.0) * f3[idx];
}

__global__ void average2p_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1,
    const double* f1, const double* f2, const double* f3, double* fout
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    int idx = i + j * pex0 + k * pex0 * pex1;
    fout[idx] = (21.0 / 32.0) * f1[idx] + (7.0 / 16.0) * f2[idx] - (3.0 / 32.0) * f3[idx];
}

__global__ void average2m_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1,
    const double* f1, const double* f2, const double* f3, double* fout
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    int idx = i + j * pex0 + k * pex0 * pex1;
    fout[idx] = (5.0 / 32.0) * f1[idx] + (15.0 / 16.0) * f2[idx] - (3.0 / 32.0) * f3[idx];
}

void gpu_average_launch(cudaStream_t stream, const int ex[3], const int pex[3], const double* d_f1, const double* d_f2, double* d_fout) {
    dim3 block(32, 8, 1);
    dim3 grid((ex[0] + block.x - 1) / block.x,
              (ex[1] + block.y - 1) / block.y,
              (ex[2] + block.z - 1) / block.z);
    average_kernel<<<grid, block, 0, stream>>>(ex[0], ex[1], ex[2], pex[0], pex[1], d_f1, d_f2, d_fout);
}

void gpu_average3_launch(cudaStream_t stream, const int ex[3], const int pex[3], const double* d_f1, const double* d_f2, double* d_fout) {
    dim3 block(32, 8, 1);
    dim3 grid((ex[0] + block.x - 1) / block.x,
              (ex[1] + block.y - 1) / block.y,
              (ex[2] + block.z - 1) / block.z);
    average3_kernel<<<grid, block, 0, stream>>>(ex[0], ex[1], ex[2], pex[0], pex[1], d_f1, d_f2, d_fout);
}

void gpu_average2_launch(cudaStream_t stream, const int ex[3], const int pex[3], const double* d_f1, const double* d_f2, const double* d_f3, double* d_fout) {
    dim3 block(32, 8, 1);
    dim3 grid((ex[0] + block.x - 1) / block.x,
              (ex[1] + block.y - 1) / block.y,
              (ex[2] + block.z - 1) / block.z);
    average2_kernel<<<grid, block, 0, stream>>>(ex[0], ex[1], ex[2], pex[0], pex[1], d_f1, d_f2, d_f3, d_fout);
}

void gpu_average2p_launch(cudaStream_t stream, const int ex[3], const int pex[3], const double* d_f1, const double* d_f2, const double* d_f3, double* d_fout) {
    dim3 block(32, 8, 1);
    dim3 grid((ex[0] + block.x - 1) / block.x,
              (ex[1] + block.y - 1) / block.y,
              (ex[2] + block.z - 1) / block.z);
    average2p_kernel<<<grid, block, 0, stream>>>(ex[0], ex[1], ex[2], pex[0], pex[1], d_f1, d_f2, d_f3, d_fout);
}

void gpu_average2m_launch(cudaStream_t stream, const int ex[3], const int pex[3], const double* d_f1, const double* d_f2, const double* d_f3, double* d_fout) {
    dim3 block(32, 8, 1);
    dim3 grid((ex[0] + block.x - 1) / block.x,
              (ex[1] + block.y - 1) / block.y,
              (ex[2] + block.z - 1) / block.z);
    average2m_kernel<<<grid, block, 0, stream>>>(ex[0], ex[1], ex[2], pex[0], pex[1], d_f1, d_f2, d_f3, d_fout);
}

__global__ void global_interp_kernel(
    int NN, int DIM,
    double* d_XX_0, double* d_XX_1, double* d_XX_2,
    int ex0, int ex1, int ex2,
    int pex0, int pex1, int pex2,
    double* d_X_0, double* d_X_1, double* d_X_2,
    double* d_field,
    double llb_0, double llb_1, double llb_2,
    double uub_0, double uub_1, double uub_2,
    int ordn, double SoA_0, double SoA_1, double SoA_2, int Symmetry,
    int var_idx, int num_var,
    double* d_shellf, int* d_weight
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= NN) return;

    double px = d_XX_0[j], py = d_XX_1[j], pz = d_XX_2[j];
    if (px < llb_0 || px > uub_0) return;
    if (py < llb_1 || py > uub_1) return;
    if (pz < llb_2 || pz > uub_2) return;

    double SoA_arr[3] = {SoA_0, SoA_1, SoA_2};
    const int ex[3]  = {ex0, ex1, ex2};
    const int pex[3] = {pex0, pex1, pex2};

    double val = 0.0;
    global_interp_device(
        ex, pex, d_X_0, d_X_1, d_X_2,
        d_field, &val,
        px, py, pz,
        ordn, SoA_arr, Symmetry
    );

    atomicAdd(&d_shellf[j * num_var + var_idx], val);
    if (var_idx == 0) atomicAdd(&d_weight[j], 1);
}

void gpu_global_interp_launch(
    cudaStream_t stream,
    int NN, int DIM,
    double* d_XX_0, double* d_XX_1, double* d_XX_2,
    int shape_0, int shape_1, int shape_2,
    int pshape_0, int pshape_1, int pshape_2,
    double* d_X_0, double* d_X_1, double* d_X_2,
    double* d_field,
    double llb_0, double llb_1, double llb_2,
    double uub_0, double uub_1, double uub_2,
    int ordn, double SoA_0, double SoA_1, double SoA_2,
    int Symmetry, int var_idx, int num_var,
    double* d_shellf, int* d_weight
) {
    int blockSize = 256;
    int gridSize = (NN + blockSize - 1) / blockSize;

    global_interp_kernel<<<gridSize, blockSize, 0, stream>>>(
        NN, DIM,
        d_XX_0, d_XX_1, d_XX_2,
        shape_0, shape_1, shape_2,
        pshape_0, pshape_1, pshape_2,
        d_X_0, d_X_1, d_X_2, d_field,
        llb_0, llb_1, llb_2, uub_0, uub_1, uub_2,
        ordn, SoA_0, SoA_1, SoA_2, Symmetry,
        var_idx, num_var, d_shellf, d_weight
    );
}

__global__ void l2normhelper_kernel(
    const double* __restrict__ f,
    int imin, int imax,
    int jmin, int jmax,
    int kmin, int kmax,
    int pnx, int pny,
    double dv,
    double* __restrict__ d_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + imin;
    int j = blockIdx.y * blockDim.y + threadIdx.y + jmin;
    int k = blockIdx.z * blockDim.z + threadIdx.z + kmin;

    double my_val = 0.0;

    if (i <= imax && j <= jmax && k <= kmax) {
        long long idx = (long long)i + (long long)j * pnx + (long long)k * pnx * pny;
        double val = f[idx];
        my_val = val * val * dv;
    }

    my_val = warpReduceSum(my_val);

    int tid = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;

    if ((tid % warpSize) == 0) {
        atomicAdd(d_out, my_val);
    }
}

void gpu_l2normhelper_launch(
    cudaStream_t stream,
    const int* ex, const int* pex,
    const double* X, const double* Y, const double* Z,
    double xmin, double ymin, double zmin,
    double xmax, double ymax, double zmax,
    const double* d_f, double* d_sum, int gw
) {
    double dX = X[1] - X[0];
    double dY = Y[1] - Y[0];
    double dZ = Z[1] - Z[0];
    double dv = dX * dY * dZ;

    int imin = gw;
    int jmin = gw;
    int kmin = gw;
    int imax = ex[0] - gw - 1;
    int jmax = ex[1] - gw - 1;
    int kmax = ex[2] - gw - 1;

    if (fabs(X[ex[0] - 1] - xmax) < dX) imax = ex[0] - 1;
    if (fabs(Y[ex[1] - 1] - ymax) < dY) jmax = ex[1] - 1;
    if (fabs(Z[ex[2] - 1] - zmax) < dZ) kmax = ex[2] - 1;

    if (fabs(X[0] - xmin) < dX) imin = 0;
    if (fabs(Y[0] - ymin) < dY) jmin = 0;
    if (fabs(Z[0] - zmin) < dZ) kmin = 0;

    int nx_proc = imax - imin + 1;
    int ny_proc = jmax - jmin + 1;
    int nz_proc = kmax - kmin + 1;

    if (nx_proc <= 0 || ny_proc <= 0 || nz_proc <= 0) {
        return;
    }

    dim3 blockDim(8, 8, 8);
    dim3 gridDim((nx_proc + blockDim.x - 1) / blockDim.x,
                 (ny_proc + blockDim.y - 1) / blockDim.y,
                 (nz_proc + blockDim.z - 1) / blockDim.z);

    l2normhelper_kernel<<<gridDim, blockDim, 0, stream>>>(
        d_f,
        imin, imax, jmin, jmax, kmin, kmax,
        pex[0], pex[1],
        dv, d_sum
    );
}

__global__ void global_interp_amr_kernel(
    int active_count, int DIM,
    int* d_active_indices,
    double* d_XX_0, double* d_XX_1, double* d_XX_2,
    int ex0, int ex1, int ex2,
    int pex0, int pex1, int pex2,
    double* d_X_0, double* d_X_1, double* d_X_2,
    double* d_field,
    int ordn, double SoA_0, double SoA_1, double SoA_2, int Symmetry,
    int var_idx, int num_var,
    double* d_shellf
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= active_count) return;

    int j = d_active_indices[idx];
    double px = d_XX_0[j], py = d_XX_1[j], pz = d_XX_2[j];

    double SoA_arr[3] = {SoA_0, SoA_1, SoA_2};
    const int ex[3]  = {ex0, ex1, ex2};
    const int pex[3] = {pex0, pex1, pex2};

    double val = 0.0;
    global_interp_device(
        ex, pex, d_X_0, d_X_1, d_X_2,
        d_field, &val,
        px, py, pz,
        ordn, SoA_arr, Symmetry
    );

    d_shellf[j * num_var + var_idx] = val;
}

void gpu_global_interp_amr_launch(
    cudaStream_t stream,
    int active_count, int DIM,
    int* d_active_indices,
    double* d_XX_0, double* d_XX_1, double* d_XX_2,
    int shape_0, int shape_1, int shape_2,
    int pshape_0, int pshape_1, int pshape_2,
    double* d_X_0, double* d_X_1, double* d_X_2,
    double* d_field,
    int ordn, double SoA_0, double SoA_1, double SoA_2,
    int Symmetry, int var_idx, int num_var,
    double* d_shellf
) {
    if (active_count == 0) return;
    int blockSize = 256;
    int gridSize = (active_count + blockSize - 1) / blockSize;

    global_interp_amr_kernel<<<gridSize, blockSize, 0, stream>>>(
        active_count, DIM, d_active_indices,
        d_XX_0, d_XX_1, d_XX_2,
        shape_0, shape_1, shape_2,
        pshape_0, pshape_1, pshape_2,
        d_X_0, d_X_1, d_X_2, d_field,
        ordn, SoA_0, SoA_1, SoA_2, Symmetry,
        var_idx, num_var, d_shellf
    );
}

__global__ void apply_symmetry_bd_kernel(
    int extc0, int extc1, int extc2,
    int pextc0, int pextc1, int pextc2,
    double* __restrict__ f,
    double SYM0, double SYM1, double SYM2
) {
    int i_pad = blockIdx.x * blockDim.x + threadIdx.x;
    int j_pad = blockIdx.y * blockDim.y + threadIdx.y;
    int k_pad = blockIdx.z * blockDim.z + threadIdx.z;

    if (i_pad >= pextc0 || j_pad >= pextc1 || k_pad >= pextc2) return;

    int i = i_pad - ghost_width;
    int j = j_pad - ghost_width;
    int k = k_pad - ghost_width;

    if (i >= 0 && j >= 0 && k >= 0) {
        return;
    }

    int out_idx = (k * pextc1 + j) * pextc0 + i;

    f[out_idx] = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, f, i, j, k, SYM0, SYM1, SYM2);
}

__global__ void apply_symmetry_bd_fused_kernel(
    int extc0, int extc1, int extc2,
    int pextc0, int pextc1, int pextc2,
    double* __restrict__ chi, double* __restrict__ trK,
    double* __restrict__ dxx, double* __restrict__ gxy, double* __restrict__ gxz,
    double* __restrict__ dyy, double* __restrict__ gyz, double* __restrict__ dzz,
    double* __restrict__ Axx, double* __restrict__ Axy, double* __restrict__ Axz,
    double* __restrict__ Ayy, double* __restrict__ Ayz, double* __restrict__ Azz,
    double* __restrict__ Gamx, double* __restrict__ Gamy, double* __restrict__ Gamz,
    double* __restrict__ Lap,
    double* __restrict__ betax, double* __restrict__ betay, double* __restrict__ betaz,
    double* __restrict__ dtSfx, double* __restrict__ dtSfy, double* __restrict__ dtSfz
) {
    int i_pad = blockIdx.x * blockDim.x + threadIdx.x;
    int j_pad = blockIdx.y * blockDim.y + threadIdx.y;
    int k_pad = blockIdx.z * blockDim.z + threadIdx.z;

    if (i_pad >= pextc0 || j_pad >= pextc1 || k_pad >= pextc2) return;

    int i = i_pad - ghost_width;
    int j = j_pad - ghost_width;
    int k = k_pad - ghost_width;

    if (i >= 0 && j >= 0 && k >= 0) {
        return;
    }

    int out_idx = (k * pextc1 + j) * pextc0 + i;

    constexpr double SYM = 1.0;
    constexpr double ANTI = -1.0;

    chi[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, chi,   i, j, k, SYM, SYM, SYM);
    trK[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, trK,   i, j, k, SYM, SYM, SYM);
    dxx[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, dxx,   i, j, k, SYM, SYM, SYM);
    dyy[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, dyy,   i, j, k, SYM, SYM, SYM);
    dzz[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, dzz,   i, j, k, SYM, SYM, SYM);

    gxy[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, gxy,   i, j, k, ANTI, ANTI, SYM);
    gxz[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, gxz,   i, j, k, ANTI, SYM, ANTI);
    gyz[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, gyz,   i, j, k, SYM, ANTI, ANTI);

    Axx[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, Axx,   i, j, k, SYM, SYM, SYM);
    Ayy[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, Ayy,   i, j, k, SYM, SYM, SYM);
    Azz[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, Azz,   i, j, k, SYM, SYM, SYM);
    Axy[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, Axy,   i, j, k, ANTI, ANTI, SYM);
    Axz[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, Axz,   i, j, k, ANTI, SYM, ANTI);
    Ayz[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, Ayz,   i, j, k, SYM, ANTI, ANTI);

    Gamx[out_idx]  = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, Gamx,  i, j, k, ANTI, SYM, SYM);
    Gamy[out_idx]  = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, Gamy,  i, j, k, SYM, ANTI, SYM);
    Gamz[out_idx]  = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, Gamz,  i, j, k, SYM, SYM, ANTI);

    Lap[out_idx]   = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, Lap,   i, j, k, SYM, SYM, SYM);

    betax[out_idx] = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, betax, i, j, k, ANTI, SYM, SYM);
    betay[out_idx] = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, betay, i, j, k, SYM, ANTI, SYM);
    betaz[out_idx] = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, betaz, i, j, k, SYM, SYM, ANTI);

    dtSfx[out_idx] = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, dtSfx, i, j, k, ANTI, SYM, SYM);
    dtSfy[out_idx] = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, dtSfy, i, j, k, SYM, ANTI, SYM);
    dtSfz[out_idx] = d_symmetry_bd_0b_pad(ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2, dtSfz, i, j, k, SYM, SYM, ANTI);
}

void gpu_apply_symmetry_bd(
    cudaStream_t stream,
    int extc0, int extc1, int extc2,
    int pextc0, int pextc1, int pextc2,
    double* __restrict__ func,
    double SoA0, double SoA1, double SoA2
) {
    dim3 threads(32, 8, 1);
    dim3 grid((pextc0 + threads.x - 1) / threads.x,
              (pextc1 + threads.y - 1) / threads.y,
              (pextc2 + threads.z - 1) / threads.z);

    apply_symmetry_bd_kernel<<<grid, threads, 0, stream>>>(
        extc0, extc1, extc2, pextc0, pextc1, pextc2,
        func, SoA0, SoA1, SoA2
    );
}

void gpu_apply_symmetry_bd_fused_launch(
    cudaStream_t stream,
    int extc0, int extc1, int extc2,
    int pextc0, int pextc1, int pextc2,
    double* chi, double* trK,
    double* dxx, double* gxy, double* gxz, double* dyy, double* gyz, double* dzz,
    double* Axx, double* Axy, double* Axz, double* Ayy, double* Ayz, double* Azz,
    double* Gamx, double* Gamy, double* Gamz, double* Lap,
    double* betax, double* betay, double* betaz,
    double* dtSfx, double* dtSfy, double* dtSfz
) {
    dim3 threads(32, 8, 1);
    dim3 grid((pextc0 + threads.x - 1) / threads.x,
              (pextc1 + threads.y - 1) / threads.y,
              (pextc2 + threads.z - 1) / threads.z);

    apply_symmetry_bd_fused_kernel<<<grid, threads, 0, stream>>>(
        extc0, extc1, extc2, pextc0, pextc1, pextc2,
        chi, trK, dxx, gxy, gxz, dyy, gyz, dzz,
        Axx, Axy, Axz, Ayy, Ayz, Azz,
        Gamx, Gamy, Gamz, Lap,
        betax, betay, betaz, dtSfx, dtSfy, dtSfz
    );
}

// ==========================================
// Fused Pack Kernel (from main_merge)
// ==========================================
__global__ void gpu_fused_pack_kernel(
    FusedVars vars,
    double* __restrict__ dst_1d,
    int src_nx, int src_ny,
    int dst_nx, int dst_ny, int dst_nz,
    int off_x, int off_y, int off_z
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_per_var = dst_nx * dst_ny * dst_nz;
    if (idx >= total_per_var) return;

    int i = idx % dst_nx;
    int j = (idx / dst_nx) % dst_ny;
    int k = idx / (dst_nx * dst_ny);

    int src_idx = (k + off_z) * (src_nx * src_ny) + (j + off_y) * src_nx + (i + off_x);

    for (int v = 0; v < vars.num_vars; ++v) {
        dst_1d[v * total_per_var + idx] = vars.ptrs[v][src_idx];
    }
}

void gpu_fused_pack_launch(
    cudaStream_t stream,
    FusedVars vars, double* d_dst_1d,
    int src_nx, int src_ny,
    int dst_nx, int dst_ny, int dst_nz,
    int off_x, int off_y, int off_z
) {
    if (vars.num_vars == 0) return;
    int n = dst_nx * dst_ny * dst_nz;
    int block = 256;
    int grid = (n + block - 1) / block;
    gpu_fused_pack_kernel<<<grid, block, 0, stream>>>(
        vars, d_dst_1d,
        src_nx, src_ny, dst_nx, dst_ny, dst_nz,
        off_x, off_y, off_z
    );
}

// ==========================================
// Fused Unpack Kernel (from main_merge)
// ==========================================
__global__ void gpu_fused_unpack_kernel(
    const double* __restrict__ src_1d,
    FusedVars vars,
    int dst_nx, int dst_ny,
    int src_nx, int src_ny, int src_nz,
    int off_x, int off_y, int off_z
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_per_var = src_nx * src_ny * src_nz;
    if (idx >= total_per_var) return;

    int i = idx % src_nx;
    int j = (idx / src_nx) % src_ny;
    int k = idx / (src_nx * src_ny);

    int dst_idx = (k + off_z) * (dst_nx * dst_ny) + (j + off_y) * dst_nx + (i + off_x);

    for (int v = 0; v < vars.num_vars; ++v) {
        vars.ptrs[v][dst_idx] = src_1d[v * total_per_var + idx];
    }
}

void gpu_fused_unpack_launch(
    cudaStream_t stream,
    const double* d_src_1d, FusedVars vars,
    int dst_nx, int dst_ny,
    int src_nx, int src_ny, int src_nz,
    int off_x, int off_y, int off_z
) {
    if (vars.num_vars == 0) return;
    int n = src_nx * src_ny * src_nz;
    int block = 256;
    int grid = (n + block - 1) / block;
    gpu_fused_unpack_kernel<<<grid, block, 0, stream>>>(
        d_src_1d, vars,
        dst_nx, dst_ny, src_nx, src_ny, src_nz,
        off_x, off_y, off_z
    );
}

// ==========================================
// Fused Time Level Interpolation Kernels (from main_merge)
// ==========================================

__global__ void gpu_fused_time_interp_3_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1, FusedTimeVars3 vars, int tindex
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;
    int idx = i + pex0 * (j + pex1 * k);
    for (int v = 0; v < vars.num_vars; ++v) {
        double f1 = vars.ptrs1[v][idx];
        double f2 = vars.ptrs2[v][idx];
        if (tindex == 0) {
            vars.ptrs3[v][idx] = 0.5 * (f1 + f2);
        } else if (tindex == 1) {
            vars.ptrs3[v][idx] = 0.75 * f1 + 0.25 * f2;
        } else if (tindex == -1) {
            vars.ptrs3[v][idx] = 0.75 * f2 + 0.25 * f1;
        }
    }
}

__global__ void gpu_fused_time_interp_4_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1, FusedTimeVars4 vars, int tindex
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;
    int idx = i + pex0 * (j + pex1 * k);
    for (int v = 0; v < vars.num_vars; ++v) {
        double f1 = vars.ptrs1[v][idx];
        double f2 = vars.ptrs2[v][idx];
        double f3 = vars.ptrs3[v][idx];
        if (tindex == 0) {
            vars.ptrs4[v][idx] = (3.0 / 8.0) * f1 + (3.0 / 4.0) * f2 - (1.0 / 8.0) * f3;
        } else if (tindex == 1) {
            vars.ptrs4[v][idx] = (21.0 / 32.0) * f1 + (7.0 / 16.0) * f2 - (3.0 / 32.0) * f3;
        } else if (tindex == -1) {
            vars.ptrs4[v][idx] = (5.0 / 32.0) * f1 + (15.0 / 16.0) * f2 - (3.0 / 32.0) * f3;
        }
    }
}

void gpu_fused_time_interp_3_launch(cudaStream_t stream, const int ext[3], const int pext[3], FusedTimeVars3 vars, int tindex) {
    if (vars.num_vars == 0) return;
    dim3 block(32, 8, 1);
    dim3 grid(
        (ext[0] + block.x - 1) / block.x,
        (ext[1] + block.y - 1) / block.y,
        (ext[2] + block.z - 1) / block.z
    );
    gpu_fused_time_interp_3_kernel<<<grid, block, 0, stream>>>(
        ext[0], ext[1], ext[2], pext[0], pext[1], vars, tindex
    );
}

void gpu_fused_time_interp_4_launch(cudaStream_t stream, const int ext[3], const int pext[3], FusedTimeVars4 vars, int tindex) {
    if (vars.num_vars == 0) return;
    dim3 block(32, 8, 1);
    dim3 grid(
        (ext[0] + block.x - 1) / block.x,
        (ext[1] + block.y - 1) / block.y,
        (ext[2] + block.z - 1) / block.z
    );
    gpu_fused_time_interp_4_kernel<<<grid, block, 0, stream>>>(
        ext[0], ext[1], ext[2], pext[0], pext[1], vars, tindex
    );
}

// =====================================================================
// Fused Global Interpolation Kernels (from main_merge)
// =====================================================================

__global__ void fused_global_interp_kernel(
    int NN, int DIM,
    double* d_XX_0, double* d_XX_1, double* d_XX_2,
    int ex0, int ex1, int ex2,
    int pex0, int pex1, int pex2,
    double* d_X_0, double* d_X_1, double* d_X_2,
    FusedVars vars,
    double llb_0, double llb_1, double llb_2,
    double uub_0, double uub_1, double uub_2,
    int ordn, int Symmetry,
    int base_var_idx, int total_num_var,
    double* d_shellf, int* d_weight
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= NN) return;

    double px = d_XX_0[j];
    double py = d_XX_1[j];
    double pz = d_XX_2[j];

    if (px < llb_0 || px > uub_0) return;
    if (py < llb_1 || py > uub_1) return;
    if (pz < llb_2 || pz > uub_2) return;

    double* d_X_arr[3] = {d_X_0, d_X_1, d_X_2};
    const int ex[3] = {ex0, ex1, ex2};
    const int pex[3] = {pex0, pex1, pex2};

    for (int v = 0; v < vars.num_vars; ++v) {
        double SoA_arr[3] = {vars.SoA0[v], vars.SoA1[v], vars.SoA2[v]};
        double val = 0.0;

        global_interp_device(
            ex, pex, d_X_arr[0], d_X_arr[1], d_X_arr[2],
            vars.ptrs[v], &val,
            px, py, pz,
            ordn, SoA_arr, Symmetry
        );

        atomicAdd(&d_shellf[j * total_num_var + (base_var_idx + v)], val);
    }

    if (base_var_idx == 0) {
        atomicAdd(&d_weight[j], 1);
    }
}

void gpu_fused_global_interp_launch(
    cudaStream_t stream,
    int NN, int DIM,
    double* d_XX_0, double* d_XX_1, double* d_XX_2,
    int shape_0, int shape_1, int shape_2,
    int pshape_0, int pshape_1, int pshape_2,
    double* d_X_0, double* d_X_1, double* d_X_2,
    FusedVars vars,
    double llb_0, double llb_1, double llb_2,
    double uub_0, double uub_1, double uub_2,
    int ordn, int Symmetry,
    int base_var_idx, int total_num_var,
    double* d_shellf, int* d_weight
) {
    if (vars.num_vars == 0) return;
    int blockSize = 256;
    int gridSize = (NN + blockSize - 1) / blockSize;

    fused_global_interp_kernel<<<gridSize, blockSize, 0, stream>>>(
        NN, DIM,
        d_XX_0, d_XX_1, d_XX_2,
        shape_0, shape_1, shape_2,
        pshape_0, pshape_1, pshape_2,
        d_X_0, d_X_1, d_X_2,
        vars,
        llb_0, llb_1, llb_2, uub_0, uub_1, uub_2,
        ordn, Symmetry,
        base_var_idx, total_num_var, d_shellf, d_weight
    );
}

__global__ void fused_global_interp_amr_kernel(
    int active_count, int DIM,
    int* d_active_indices,
    double* d_XX_0, double* d_XX_1, double* d_XX_2,
    int ex0, int ex1, int ex2,
    int pex0, int pex1, int pex2,
    double* d_X_0, double* d_X_1, double* d_X_2,
    FusedVars vars,
    int ordn, int Symmetry,
    int base_var_idx, int total_num_var,
    double* d_shellf
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= active_count) return;

    int j = d_active_indices[idx];

    double px = d_XX_0[j];
    double py = d_XX_1[j];
    double pz = d_XX_2[j];

    double* d_X_arr[3] = {d_X_0, d_X_1, d_X_2};
    const int ex[3] = {ex0, ex1, ex2};
    const int pex[3] = {pex0, pex1, pex2};

    for (int v = 0; v < vars.num_vars; ++v) {
        double SoA_arr[3] = {vars.SoA0[v], vars.SoA1[v], vars.SoA2[v]};
        double val = 0.0;

        global_interp_device(
            ex, pex, d_X_arr[0], d_X_arr[1], d_X_arr[2],
            vars.ptrs[v], &val,
            px, py, pz,
            ordn, SoA_arr, Symmetry
        );

        d_shellf[j * total_num_var + (base_var_idx + v)] = val;
    }
}

void gpu_fused_global_interp_amr_launch(
    cudaStream_t stream,
    int active_count, int DIM,
    int* d_active_indices,
    double* d_XX_0, double* d_XX_1, double* d_XX_2,
    int shape_0, int shape_1, int shape_2,
    int pshape_0, int pshape_1, int pshape_2,
    double* d_X_0, double* d_X_1, double* d_X_2,
    FusedVars vars,
    int ordn, int Symmetry,
    int base_var_idx, int total_num_var,
    double* d_shellf
) {
    if (active_count == 0 || vars.num_vars == 0) return;
    int blockSize = 256;
    int gridSize = (active_count + blockSize - 1) / blockSize;

    fused_global_interp_amr_kernel<<<gridSize, blockSize, 0, stream>>>(
        active_count, DIM, d_active_indices,
        d_XX_0, d_XX_1, d_XX_2,
        shape_0, shape_1, shape_2,
        pshape_0, pshape_1, pshape_2,
        d_X_0, d_X_1, d_X_2,
        vars,
        ordn, Symmetry,
        base_var_idx, total_num_var, d_shellf
    );
}

// =====================================================================
// Fused Apply Symmetry BD Kernel (task-queue style, general FusedVars)
// =====================================================================

__global__ void apply_symmetry_bd_fused_vars_kernel(
    int extc0, int extc1, int extc2,
    int pextc0, int pextc1, int pextc2,
    FusedVars vars
) {
    int i_pad = blockIdx.x * blockDim.x + threadIdx.x;
    int j_pad = blockIdx.y * blockDim.y + threadIdx.y;
    int k_pad = blockIdx.z * blockDim.z + threadIdx.z;

    if (i_pad >= pextc0 || j_pad >= pextc1 || k_pad >= pextc2) return;

    int i = i_pad - ghost_width;
    int j = j_pad - ghost_width;
    int k = k_pad - ghost_width;

    if (i >= 0 && j >= 0 && k >= 0) return;

    int out_idx = (k * pextc1 + j) * pextc0 + i;

    for (int v = 0; v < vars.num_vars; ++v) {
        vars.ptrs[v][out_idx] = d_symmetry_bd_0b_pad(
            ghost_width, extc0, extc1, extc2, pextc0, pextc1, pextc2,
            vars.ptrs[v], i, j, k,
            vars.SoA0[v], vars.SoA1[v], vars.SoA2[v]
        );
    }
}

void gpu_apply_symmetry_bd_vars_launch(
    cudaStream_t stream,
    int extc0, int extc1, int extc2,
    int pextc0, int pextc1, int pextc2,
    FusedVars vars
) {
    if (vars.num_vars == 0) return;
    dim3 threads(32, 8, 1);
    dim3 grid((pextc0 + threads.x - 1) / threads.x,
              (pextc1 + threads.y - 1) / threads.y,
              (pextc2 + threads.z - 1) / threads.z);

    apply_symmetry_bd_fused_vars_kernel<<<grid, threads, 0, stream>>>(
        extc0, extc1, extc2, pextc0, pextc1, pextc2, vars
    );
}
