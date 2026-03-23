#ifndef BSSN_RHS_GPU_CUH
#define BSSN_RHS_GPU_CUH

#include "fmisc_gpu.cuh"
#include "gpu_info.h"
#include "gpu_misc.cuh"

constexpr int BLOCK_SIZE = GPU_DIM_X * GPU_DIM_Y * GPU_DIM_Z;
constexpr int TILE_X_2 = GPU_DIM_X + 4;
constexpr int TILE_Y_2 = GPU_DIM_Y + 4;
constexpr int TILE_Z_2 = GPU_DIM_Z + 4;
constexpr int TILE_XY_2 = TILE_X_2 * TILE_Y_2;
constexpr int TILE_SIZE_2 = TILE_X_2 * TILE_Y_2 * TILE_Z_2;
constexpr int TILE_X_3 = GPU_DIM_X + 6;
constexpr int TILE_Y_3 = GPU_DIM_Y + 6;
constexpr int TILE_Z_3 = GPU_DIM_Z + 6;
constexpr int TILE_XY_3 = TILE_X_3 * TILE_Y_3;
constexpr int TILE_SIZE_3 = TILE_X_3 * TILE_Y_3 * TILE_Z_3;

template <int TILE_X, int TILE_Y, int TILE_Z, int BLOCK_SIZE>
__device__ __forceinline__ void build_smem_mapping(
    int ord,
    int* smem_gidx,       // 缓存底层全局内存的 1D 索引
    char* smem_flip,      // 缓存翻转极性 (使用位操作压缩: bit0=X, bit1=Y, bit2=Z)
    const int ex0, const int ex1, const int ex2,
    const int pex0, const int pex1, const int pex2,
    const int base_i, const int base_j, const int base_k
) {
    int tid = threadIdx.z * blockDim.y * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;
    constexpr int TILE_XY = TILE_X * TILE_Y;
    constexpr int TILE_SIZE = TILE_X * TILE_Y * TILE_Z;

    for (int idx = tid; idx < TILE_SIZE; idx += BLOCK_SIZE) {
        int loc_k = idx / TILE_XY;
        int rem   = idx % TILE_XY;
        int loc_j = rem / TILE_X;
        int loc_i = rem % TILE_X;

        int g_i = base_i + loc_i;
        int g_j = base_j + loc_j;
        int g_k = base_k + loc_k;

        // 越界截断标记为 -1
        if (g_i >= ex0 || g_j >= ex1 || g_k >= ex2 ||
            g_i < -ord || g_j < -ord || g_k < -ord) {
            smem_gidx[idx] = -1;
        } 
        else {
            int read_i = g_i < 0 ? (-g_i - 1) : g_i;
            int read_j = g_j < 0 ? (-g_j - 1) : g_j;
            int read_k = g_k < 0 ? (-g_k - 1) : g_k;

            smem_gidx[idx] = (read_k * pex1 + read_j) * pex0 + read_i;

            char flip = 0;
            if (g_i < 0) flip |= 1;
            if (g_j < 0) flip |= 2;
            if (g_k < 0) flip |= 4;
            smem_flip[idx] = flip;
        }
    }
    __syncthreads();
}

// =========================================================================
// 阶段 2：极速查表加载器（被调用 24 次，完全没有除法和几何逻辑）
// =========================================================================
template <int TILE_X, int TILE_Y, int TILE_Z, int BLOCK_SIZE>
__device__ __forceinline__ void load_mapped_field_to_smem(
    double* smem_work,                // 直接当做 1D 数组访问以榨干性能
    const double* __restrict__ global_ptr,
    const int* smem_gidx,
    const char* smem_flip,
    const double SoA0, const double SoA1, const double SoA2
) {
    int tid = threadIdx.z * blockDim.y * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;
    constexpr int TILE_SIZE = TILE_X * TILE_Y * TILE_Z;

    for (int idx = tid; idx < TILE_SIZE; idx += BLOCK_SIZE) {
        int g_idx = smem_gidx[idx];
        if (g_idx == -1) {
            smem_work[idx] = 0.0;
        } else {
            double val = global_ptr[g_idx];
            char flip = smem_flip[idx];
            // 无分支极性翻转
            if (flip & 1) val *= SoA0;
            if (flip & 2) val *= SoA1;
            if (flip & 4) val *= SoA2;
            smem_work[idx] = val;
        }
    }
    __syncthreads();
}

// =========================================================================
// 极速映射器：在整个 Block 生命周期内，只在初始化时调用 1 次！
// =========================================================================
__device__ __forceinline__ void build_smem_mapping_rad3(
    int ord,
    int* smem_gidx,       // 缓存 1D 全局索引
    char* smem_flip,      // 缓存翻转标志 (位 0:X, 1:Y, 2:Z)
    const int ex0, const int ex1, const int ex2,
    const int pex0, const int pex1, const int pex2,
    const int base_i, const int base_j, const int base_k
) {
    int tid = threadIdx.z * blockDim.y * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;

    for (int idx = tid; idx < TILE_SIZE_3; idx += BLOCK_SIZE) {
        int loc_k = idx / TILE_XY_3;
        int rem   = idx % TILE_XY_3;
        int loc_j = rem / TILE_X_3;
        int loc_i = rem % TILE_X_3;

        int g_i = base_i + loc_i;
        int g_j = base_j + loc_j;
        int g_k = base_k + loc_k;

        if (g_i >= ex0 || g_j >= ex1 || g_k >= ex2 ||
            g_i < -ord || g_j < -ord || g_k < -ord) {
            smem_gidx[idx] = -1; // 越界标记
        } else {
            int read_i = g_i < 0 ? (-g_i - 1) : g_i;
            int read_j = g_j < 0 ? (-g_j - 1) : g_j;
            int read_k = g_k < 0 ? (-g_k - 1) : g_k;

            smem_gidx[idx] = (read_k * pex1 + read_j) * pex0 + read_i;

            char flip = 0;
            if (g_i < 0) flip |= 1;
            if (g_j < 0) flip |= 2;
            if (g_k < 0) flip |= 4;
            smem_flip[idx] = flip;
        }
    }
    __syncthreads();
}

// =========================================================================
// 极速加载器：被调用 12 次，内部彻底没有任何几何数学计算与越界判断！
// =========================================================================
__device__ __forceinline__ void load_mapped_2_fields_rad3(
    double smem[2][TILE_Z_3][TILE_Y_3][TILE_X_3],
    const double* __restrict__ fA, const double* __restrict__ fB,
    const int* smem_gidx, const char* smem_flip,
    const double S1A, const double S2A, const double S3A,
    const double S1B, const double S2B, const double S3B
) {
    int tid = threadIdx.z * blockDim.y * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;
    
    // 直接用 1D 数组视角访问 SMEM 以获得最高读写性能
    double* smemA_1d = &smem[0][0][0][0];
    double* smemB_1d = &smem[1][0][0][0];

    for (int idx = tid; idx < TILE_SIZE_3; idx += BLOCK_SIZE) {
        int g_idx = smem_gidx[idx];
        if (g_idx == -1) {
            smemA_1d[idx] = 0.0;
            smemB_1d[idx] = 0.0;
        } else {
            double valA = fA[g_idx];
            double valB = fB[g_idx];
            char flip = smem_flip[idx];
            
            // 无分支极性翻转：如果该轴发生翻转，乘上传入的对应系数 (SYM: 1.0, ANTI: -1.0)
            if (flip & 1) { valA *= S1A; valB *= S1B; }
            if (flip & 2) { valA *= S2A; valB *= S2B; }
            if (flip & 4) { valA *= S3A; valB *= S3B; }
            
            smemA_1d[idx] = valA;
            smemB_1d[idx] = valB;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void load_field_to_smem(
    double smem[TILE_Z_2][TILE_Y_2][TILE_X_2], const double* f,
    const int ex[3], const int pex[3], int block_i, int block_j, int block_k,
    double SYM1, double SYM2, double SYM3
) {
    // 2层扩展的基准逻辑起点
    int base_i = block_i - 2;
    int base_j = block_j - 2;
    int base_k = block_k - 2;

    load_and_sym_smem_generic<TILE_X_2, TILE_Y_2, TILE_Z_2, BLOCK_SIZE>(
        2, smem, f, 
        ex[0], ex[1], ex[2], pex[0], pex[1], pex[2], 
        base_i, base_j, base_k, 
        SYM1, SYM2, SYM3
    );
}

__device__ __forceinline__ void load_field_to_smem_rad3(
    double smem[TILE_Z_3][TILE_Y_3][TILE_X_3], const double* f,
    const int ex[3], const int pex[3], int block_i, int block_j, int block_k,
    double SYM1, double SYM2, double SYM3
) {
    // 3层扩展的基准逻辑起点
    int base_i = block_i - 3;
    int base_j = block_j - 3;
    int base_k = block_k - 3;

    load_and_sym_smem_generic<TILE_X_3, TILE_Y_3, TILE_Z_3, BLOCK_SIZE>(
        3, smem, f, 
        ex[0], ex[1], ex[2], pex[0], pex[1], pex[2], 
        base_i, base_j, base_k, 
        SYM1, SYM2, SYM3
    );
}

__device__ __forceinline__ void load_2_fields_to_smem_rad3(
    double smem[2][TILE_Z_3][TILE_Y_3][TILE_X_3],
    const double* fA, const double* fB,
    const int ex[3], const int pex[3], int block_i, int block_j, int block_k,
    double S1A, double S2A, double S3A,
    double S1B, double S2B, double S3B
) {
    // 3层扩展的基准逻辑起点
    int base_i = block_i - 3;
    int base_j = block_j - 3;
    int base_k = block_k - 3;

    // 分别为数组A和B调用内联泛型模板，编译器会自动展开
    load_and_sym_smem_generic<TILE_X_3, TILE_Y_3, TILE_Z_3, BLOCK_SIZE>(
        3, smem[0], fA, 
        ex[0], ex[1], ex[2], pex[0], pex[1], pex[2], 
        base_i, base_j, base_k, 
        S1A, S2A, S3A
    );

    load_and_sym_smem_generic<TILE_X_3, TILE_Y_3, TILE_Z_3, BLOCK_SIZE>(
        3, smem[1], fB, 
        ex[0], ex[1], ex[2], pex[0], pex[1], pex[2], 
        base_i, base_j, base_k, 
        S1B, S2B, S3B
    );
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