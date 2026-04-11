#ifndef BSSN_RHS_GPU_CUH
#define BSSN_RHS_GPU_CUH

#include "fmisc_gpu.cuh"
#include <cuda_pipeline.h>

constexpr int DIMX = 8;
constexpr int DIMY = 8;
constexpr int DIMZ = 4;
constexpr int BLOCK_SIZE = DIMX * DIMY * DIMZ;
constexpr int TILE_X_2 = DIMX + 4;
constexpr int TILE_Y_2 = DIMY + 4;
constexpr int TILE_Z_2 = DIMZ + 4;
constexpr int TILE_XY_2 = TILE_X_2 * TILE_Y_2;
constexpr int TILE_SIZE_2 = TILE_X_2 * TILE_Y_2 * TILE_Z_2;
constexpr int TILE_X_3 = DIMX + 6;
constexpr int TILE_Y_3 = DIMY + 6;
constexpr int TILE_Z_3 = DIMZ + 6;
constexpr int TILE_XY_3 = TILE_X_3 * TILE_Y_3;
constexpr int TILE_SIZE_3 = TILE_X_3 * TILE_Y_3 * TILE_Z_3;

constexpr int TILE_X_3_SMEM = 16;  // 解决 Bank Conflict 的完美 Pitch
constexpr int LOAD_X_3 = 16;       // 保证 16 字节对齐的单行加载跨度
constexpr int LOAD_XY_3 = LOAD_X_3 * TILE_Y_3;
constexpr int LOAD_SIZE_3 = LOAD_X_3 * TILE_Y_3 * TILE_Z_3; // 共 2240 个 double

__device__ __forceinline__ void load_3_fields_to_smem(
    double smem[3][TILE_Z_2][TILE_Y_2][TILE_X_2],
    const double* fA, const double* fB, const double* fC,
    const int pex[3], int block_i, int block_j, int block_k
) {
    int tid = threadIdx.z * blockDim.y * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;
    for(int idx = tid; idx < TILE_SIZE_2; idx += BLOCK_SIZE) {
        int loc_k = idx / TILE_XY_2;
        int rem   = idx % TILE_XY_2;
        int loc_j = rem / TILE_X_2;
        int loc_i = rem % TILE_X_2;

        int glob_i = block_i + loc_i - 2;
        int glob_j = block_j + loc_j - 2;
        int glob_k = block_k + loc_k - 2;

        int gm_idx = (glob_k * pex[1] + glob_j) * pex[0] + glob_i;
        smem[0][loc_k][loc_j][loc_i] = fA[gm_idx];
        smem[1][loc_k][loc_j][loc_i] = fB[gm_idx];
        smem[2][loc_k][loc_j][loc_i] = fC[gm_idx];
    }
}

// --- 新增对齐加载函数 ---
__device__ __forceinline__ void load_2_fields_to_smem_rad3_aligned(
    double smem[2][TILE_Z_3][TILE_Y_3][TILE_X_3_SMEM],
    const double* fA, const double* fB,
    const int pex[3], int block_i, int block_j, int block_k
) {
    int tid = threadIdx.z * blockDim.y * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;

    // 直接使用 1D 展平遍历，总循环次数固定，消除了所有的线程 Divergence
    for(int idx = tid; idx < LOAD_SIZE_3; idx += BLOCK_SIZE) {
        int loc_k = idx / LOAD_XY_3;
        int rem   = idx % LOAD_XY_3;
        int loc_j = rem / LOAD_X_3;
        int loc_i = rem % LOAD_X_3;

        // X 起点强行左移到 -4，以严格对齐全局内存的 16 字节边界
        int glob_i = block_i + loc_i - 4; 
        int glob_j = block_j + loc_j - 3;
        int glob_k = block_k + loc_k - 3;

        // 直接读写，依赖于 Block.cpp 中 pad_x_left 提供的物理安全区
        int gm_idx = (glob_k * pex[1] + glob_j) * pex[0] + glob_i;
        smem[0][loc_k][loc_j][loc_i] = fA[gm_idx];
        smem[1][loc_k][loc_j][loc_i] = fB[gm_idx];
    }
}

__device__ __forceinline__ void load_field_to_smem(
    double smem[TILE_Z_2][TILE_Y_2][TILE_X_2], const double* f,
    const int ex[3], const int pex[3], int block_i, int block_j, int block_k,
    double SYM1, double SYM2, double SYM3
) {
    int tid = threadIdx.z * blockDim.y * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;
    for(int idx = tid; idx < TILE_SIZE_2; idx += BLOCK_SIZE) {
        int loc_k = idx / TILE_XY_2;
        int rem   = idx % TILE_XY_2;
        int loc_j = rem / TILE_X_2;
        int loc_i = rem % TILE_X_2;

        int glob_i = block_i + loc_i - 2;
        int glob_j = block_j + loc_j - 2;
        int glob_k = block_k + loc_k - 2;

        // smem[loc_k][loc_j][loc_i] = d_symmetry_bd_0b_pad(
        //     2,
        //     ex[0], ex[1], ex[2],
        //     pex[0], pex[1], pex[2],
        //     f, glob_i, glob_j, glob_k,
        //     SYM1, SYM2, SYM3
        // );
        smem[loc_k][loc_j][loc_i] = f[(glob_k * pex[1] + glob_j) * pex[0] + glob_i];
    }
}

__device__ __forceinline__ void compute_all_derivs_smem(
    const double smem[TILE_Z_2][TILE_Y_2][TILE_X_2],
    double* fx, double* fy, double* fz,
    double* fxx, double* fxy, double* fxz,
    double* fyy, double* fyz, double* fzz,
    double dX, double dY, double dZ,
    int i, int j, int k,
    int imin, int jmin, int kmin,
    int imax, int jmax, int kmax
) {
    *fx = 0.0; *fy = 0.0; *fz = 0.0;
    *fxx = 0.0; *fyy = 0.0; *fzz = 0.0;
    *fxy = 0.0; *fxz = 0.0; *fyz = 0.0;

    if (i >= imax || j >= jmax || k >= kmax) return;

    const double d12dx = 1.0 / 12.0 / dX;
    const double d12dy = 1.0 / 12.0 / dY;
    const double d12dz = 1.0 / 12.0 / dZ;
    const double d2dx = 1.0 / 2.0 / dX;
    const double d2dy = 1.0 / 2.0 / dY;
    const double d2dz = 1.0 / 2.0 / dZ;

    const double Sdxdx = 1.0 / (dX * dX);
    const double Sdydy = 1.0 / (dY * dY);
    const double Sdzdz = 1.0 / (dZ * dZ);
    const double Fdxdx = (1.0 / 12.0) / (dX * dX);
    const double Fdydy = (1.0 / 12.0) / (dY * dY);
    const double Fdzdz = (1.0 / 12.0) / (dZ * dZ);
    const double Sdxdy = 0.25 / (dX * dY);
    const double Sdxdz = 0.25 / (dX * dZ);
    const double Sdydz = 0.25 / (dY * dZ);
    const double Fdxdy = (1.0 / 144.0) / (dX * dY);
    const double Fdxdz = (1.0 / 144.0) / (dX * dZ);
    const double Fdydz = (1.0 / 144.0) / (dY * dZ);

    int c_i = threadIdx.x + 2;
    int c_j = threadIdx.y + 2;
    int c_k = threadIdx.z + 2;

    auto fh = [&](int di, int dj, int dk) -> double {
        return smem[c_k + dk][c_j + dj][c_i + di];
    };

    bool fit_4th = (i + 2 <= imax && i - 2 >= imin && j + 2 <= jmax && j - 2 >= jmin && k + 2 <= kmax && k - 2 >= kmin);
    bool fit_2nd = (i + 1 <= imax && i - 1 >= imin && j + 1 <= jmax && j - 1 >= jmin && k + 1 <= kmax && k - 1 >= kmin);

    if (fit_4th) {
        *fx = d12dx * (fh(-2,0,0) - 8.0*fh(-1,0,0) + 8.0*fh(1,0,0) - fh(2,0,0));
        *fy = d12dy * (fh(0,-2,0) - 8.0*fh(0,-1,0) + 8.0*fh(0,1,0) - fh(0,2,0));
        *fz = d12dz * (fh(0,0,-2) - 8.0*fh(0,0,-1) + 8.0*fh(0,0,1) - fh(0,0,2));

        *fxx = Fdxdx * (-fh(-2,0,0) + 16.0*fh(-1,0,0) - 30.0*fh(0,0,0) - fh(2,0,0) + 16.0*fh(1,0,0));
        *fyy = Fdydy * (-fh(0,-2,0) + 16.0*fh(0,-1,0) - 30.0*fh(0,0,0) - fh(0,2,0) + 16.0*fh(0,1,0));
        *fzz = Fdzdz * (-fh(0,0,-2) + 16.0*fh(0,0,-1) - 30.0*fh(0,0,0) - fh(0,0,2) + 16.0*fh(0,0,1));

        *fxy = Fdxdy * (    (fh(-2,-2,0) - 8.0*fh(-1,-2,0) + 8.0*fh(1,-2,0) - fh(2,-2,0))
                        -8.0*(fh(-2,-1,0) - 8.0*fh(-1,-1,0) + 8.0*fh(1,-1,0) - fh(2,-1,0))
                        +8.0*(fh(-2, 1,0) - 8.0*fh(-1, 1,0) + 8.0*fh(1, 1,0) - fh(2, 1,0))
                        -   (fh(-2, 2,0) - 8.0*fh(-1, 2,0) + 8.0*fh(1, 2,0) - fh(2, 2,0)) );
        *fxz = Fdxdz * (    (fh(-2,0,-2) - 8.0*fh(-1,0,-2) + 8.0*fh(1,0,-2) - fh(2,0,-2))
                        -8.0*(fh(-2,0,-1) - 8.0*fh(-1,0,-1) + 8.0*fh(1,0,-1) - fh(2,0,-1))
                        +8.0*(fh(-2,0, 1) - 8.0*fh(-1,0, 1) + 8.0*fh(1,0, 1) - fh(2,0, 1))
                        -   (fh(-2,0, 2) - 8.0*fh(-1,0, 2) + 8.0*fh(1,0, 2) - fh(2,0, 2)) );
        *fyz = Fdydz * (    (fh(0,-2,-2) - 8.0*fh(0,-1,-2) + 8.0*fh(0,1,-2) - fh(0,2,-2))
                        -8.0*(fh(0,-2,-1) - 8.0*fh(0,-1,-1) + 8.0*fh(0,1,-1) - fh(0,2,-1))
                        +8.0*(fh(0,-2, 1) - 8.0*fh(0,-1, 1) + 8.0*fh(0,1, 1) - fh(0,2, 1))
                        -   (fh(0,-2, 2) - 8.0*fh(0,-1, 2) + 8.0*fh(0,1, 2) - fh(0,2, 2)) );
    } 
    else if (fit_2nd) {
        *fx = d2dx * (-fh(-1,0,0) + fh(1,0,0));
        *fy = d2dy * (-fh(0,-1,0) + fh(0,1,0));
        *fz = d2dz * (-fh(0,0,-1) + fh(0,0,1));

        *fxx = Sdxdx * (fh(-1,0,0) - 2.0*fh(0,0,0) + fh(1,0,0));
        *fyy = Sdydy * (fh(0,-1,0) - 2.0*fh(0,0,0) + fh(0,1,0));
        *fzz = Sdzdz * (fh(0,0,-1) - 2.0*fh(0,0,0) + fh(0,0,1));

        *fxy = Sdxdy * (fh(-1,-1,0) - fh(1,-1,0) - fh(-1,1,0) + fh(1,1,0));
        *fxz = Sdxdz * (fh(-1,0,-1) - fh(1,0,-1) - fh(-1,0,1) + fh(1,0,1));
        *fyz = Sdydz * (fh(0,-1,-1) - fh(0,1,-1) - fh(0,-1,1) + fh(0,1,1));
    }
}

__device__ __forceinline__ void load_field_to_smem_rad3(
    double smem[TILE_Z_3][TILE_Y_3][TILE_X_3], const double* f,
    const int ex[3], const int pex[3], int block_i, int block_j, int block_k,
    double SYM1, double SYM2, double SYM3
) {
    int tid = threadIdx.z * blockDim.y * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;
    for(int idx = tid; idx < TILE_SIZE_3; idx += BLOCK_SIZE) {
        int loc_k = idx / TILE_XY_3;
        int rem   = idx % TILE_XY_3;
        int loc_j = rem / TILE_X_3;
        int loc_i = rem % TILE_X_3;

        int glob_i = block_i + loc_i - 3;
        int glob_j = block_j + loc_j - 3;
        int glob_k = block_k + loc_k - 3;

        // smem[loc_k][loc_j][loc_i] = d_symmetry_bd_0b_pad(
        //     3,
        //     ex[0], ex[1], ex[2],
        //     pex[0], pex[1], pex[2],
        //     f, glob_i, glob_j, glob_k,
        //     SYM1, SYM2, SYM3
        // );
        smem[loc_k][loc_j][loc_i] = f[(glob_k * pex[1] + glob_j) * pex[0] + glob_i];
    }
}

__device__ __forceinline__ void load_2_fields_to_smem_rad3(
    double smem[2][TILE_Z_3][TILE_Y_3][TILE_X_3],
    const double* fA, const double* fB,
    const int ex[3], const int pex[3], int block_i, int block_j, int block_k,
    double S1A, double S2A, double S3A,
    double S1B, double S2B, double S3B
) {
    int tid = threadIdx.z * blockDim.y * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;

    for(int idx = tid; idx < TILE_SIZE_3; idx += BLOCK_SIZE) {
        int loc_k = idx / TILE_XY_3;
        int rem   = idx % TILE_XY_3;
        int loc_j = rem / TILE_X_3;
        int loc_i = rem % TILE_X_3;

        int glob_i = block_i + loc_i - 3;
        int glob_j = block_j + loc_j - 3;
        int glob_k = block_k + loc_k - 3;

        // smem[0][loc_k][loc_j][loc_i] = d_symmetry_bd_0b_pad(
        //     3, ex[0], ex[1], ex[2], pex[0], pex[1], pex[2],
        //     fA, glob_i, glob_j, glob_k, S1A, S2A, S3A
        // );
        // smem[1][loc_k][loc_j][loc_i] = d_symmetry_bd_0b_pad(
        //     3, ex[0], ex[1], ex[2], pex[0], pex[1], pex[2],
        //     fB, glob_i, glob_j, glob_k, S1B, S2B, S3B
        // );
        smem[0][loc_k][loc_j][loc_i] = fA[(glob_k * pex[1] + glob_j) * pex[0] + glob_i];
        smem[1][loc_k][loc_j][loc_i] = fB[(glob_k * pex[1] + glob_j) * pex[0] + glob_i];
    }
}

__device__ __forceinline__ void compute_first_derivs_smem(
    const double smem[TILE_Z_2][TILE_Y_2][TILE_X_2],
    double* fx, double* fy, double* fz,
    double dX, double dY, double dZ,
    int i, int j, int k,
    int imin, int jmin, int kmin,
    int imax, int jmax, int kmax
) {
    *fx = 0.0; *fy = 0.0; *fz = 0.0;

    if (i >= imax || j >= jmax || k >= kmax) return;

    const double d12dx = 1.0 / 12.0 / dX;
    const double d12dy = 1.0 / 12.0 / dY;
    const double d12dz = 1.0 / 12.0 / dZ;
    const double d2dx  = 1.0 / 2.0  / dX;
    const double d2dy  = 1.0 / 2.0  / dY;
    const double d2dz  = 1.0 / 2.0  / dZ;

    int c_i = threadIdx.x + 2;
    int c_j = threadIdx.y + 2;
    int c_k = threadIdx.z + 2;

    auto fh = [&](int di, int dj, int dk) -> double {
        return smem[c_k + dk][c_j + dj][c_i + di];
    };

    bool fit_4th = (i + 2 <= imax && i - 2 >= imin && j + 2 <= jmax && j - 2 >= jmin && k + 2 <= kmax && k - 2 >= kmin);
    bool fit_2nd = (i + 1 <= imax && i - 1 >= imin && j + 1 <= jmax && j - 1 >= jmin && k + 1 <= kmax && k - 1 >= kmin);

    if (fit_4th) {
        *fx = d12dx * (fh(-2,0,0) - 8.0*fh(-1,0,0) + 8.0*fh(1,0,0) - fh(2,0,0));
        *fy = d12dy * (fh(0,-2,0) - 8.0*fh(0,-1,0) + 8.0*fh(0,1,0) - fh(0,2,0));
        *fz = d12dz * (fh(0,0,-2) - 8.0*fh(0,0,-1) + 8.0*fh(0,0,1) - fh(0,0,2));
    } 
    else if (fit_2nd) {
        *fx = d2dx * (-fh(-1,0,0) + fh(1,0,0));
        *fy = d2dy * (-fh(0,-1,0) + fh(0,1,0));
        *fz = d2dz * (-fh(0,0,-1) + fh(0,0,1));
    }
}

#endif // BSSN_RHS_GPU_CUH