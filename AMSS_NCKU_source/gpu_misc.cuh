#ifndef GPU_MISC_CUH
#define GPU_MISC_CUH

#include "macrodef.h"

template <int TILE_X, int TILE_Y, int TILE_Z, int BLOCK_SIZE>
__device__ __forceinline__ void load_and_sym_smem_generic(
    int ord,
    double smem[TILE_Z][TILE_Y][TILE_X],
    const double* __restrict__ global_ptr,
    const int ex0, const int ex1, const int ex2,
    const int pex0, const int pex1, const int pex2,
    const int base_i, const int base_j, const int base_k,
    const double SoA0, const double SoA1, const double SoA2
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

        int global_idx = (g_k * pex1 + g_j) * pex0 + g_i;
        
        smem[loc_k][loc_j][loc_i] = global_ptr[global_idx];
    }
    
    __syncthreads();

    for (int idx = tid; idx < TILE_SIZE; idx += BLOCK_SIZE) {
        int loc_k = idx / TILE_XY;
        int rem   = idx % TILE_XY;
        int loc_j = rem / TILE_X;
        int loc_i = rem % TILE_X;

        int i_logic = base_i + loc_i;
        int j_logic = base_j + loc_j;
        int k_logic = base_k + loc_k;

        if (i_logic < -ord || i_logic >= ex0 || j_logic < -ord || j_logic >= ex1 || k_logic < -ord || k_logic >= ex2) {
            smem[loc_k][loc_j][loc_i] = 0.0;
            continue;
        }
        double factor = 1.0;
        int src_i = loc_i;
        int src_j = loc_j;
        int src_k = loc_k;

        factor *= (i_logic < 0) ? SoA0 : 1.0;
        src_i   = (i_logic < 0) ? (loc_i - 2 * i_logic - 1) : src_i;

        factor *= (j_logic < 0) ? SoA1 : 1.0;
        src_j   = (j_logic < 0) ? (loc_j - 2 * j_logic - 1) : src_j;

        factor *= (k_logic < 0) ? SoA2 : 1.0;
        src_k   = (k_logic < 0) ? (loc_k - 2 * k_logic - 1) : src_k;

        smem[loc_k][loc_j][loc_i] = smem[src_k][src_j][src_i] * factor;
    }
    
    // __syncthreads();
}

#endif // GPU_MISC_CUH