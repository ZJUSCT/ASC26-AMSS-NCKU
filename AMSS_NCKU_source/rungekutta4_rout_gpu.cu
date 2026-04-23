#include "rungekutta4_rout.h"
#include "gpu_common.cuh"
#include <cuda_runtime.h>

// =============================================================================
// 核心 Kernel：合并了四个步骤，并优化了索引计算
// =============================================================================
__global__ void fused_rungekutta4_rout_kernel(
    int ex0, int ex1, int ex2, 
    int pex0, int pex1,
    FusedRK4Vars vars, 
    double dT, 
    int step  // 0, 1, 2, 3
) {
    // 优化 1：使用 3D 索引消除 linear_to_ijk 中的整数除法/取余
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= ex0 || j >= ex1 || k >= ex2) return;
    
    // 内存布局索引计算（仅包含乘加）
    int idx = i + pex0 * (j + pex1 * k);

    // 优化 2：根据 step 执行不同的逻辑
    // 由于同一个 Warp 内的线程执行的 step 相同（Uniform Branch），不会导致分化
    if (step == 0) {
        for (int v = 0; v < vars.num_vars; ++v) {
            vars.f1[v][idx] = vars.f0[v][idx] + 0.5 * dT * vars.f_rhs[v][idx];
        }
    } 
    else if (step == 1) {
        for (int v = 0; v < vars.num_vars; ++v) {
            double f1_val = vars.f1[v][idx];
            vars.f_rhs[v][idx] = vars.f_rhs[v][idx] + 2.0 * f1_val;
            vars.f1[v][idx]    = vars.f0[v][idx] + 0.5 * dT * f1_val;
        }
    } 
    else if (step == 2) {
        for (int v = 0; v < vars.num_vars; ++v) {
            double f1_val = vars.f1[v][idx];
            vars.f_rhs[v][idx] = vars.f_rhs[v][idx] + 2.0 * f1_val;
            vars.f1[v][idx]    = vars.f0[v][idx] + dT * f1_val;
        }
    } 
    else if (step == 3) {
        for (int v = 0; v < vars.num_vars; ++v) {
            vars.f1[v][idx] = vars.f0[v][idx] + (1.0 / 6.0) * dT * (vars.f1[v][idx] + vars.f_rhs[v][idx]);
        }
    }
}

// 单变量版本的 Kernel（同样进行了 3D 优化）
__global__ void rungekutta4_rout_kernel(
    int ex0, int ex1, int ex2, 
    int pex0, int pex1,
    const double* __restrict__ f0,
    double* __restrict__ f1,
    double* __restrict__ f_rhs,
    double dT,
    int step
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= ex0 || j >= ex1 || k >= ex2) return;
    int idx = i + pex0 * (j + pex1 * k);

    if (step == 0) {
        f1[idx] = f0[idx] + 0.5 * dT * f_rhs[idx];
    } else if (step == 1) {
        double f1_val = f1[idx];
        f_rhs[idx] = f_rhs[idx] + 2.0 * f1_val;
        f1[idx]    = f0[idx] + 0.5 * dT * f1_val;
    } else if (step == 2) {
        double f1_val = f1[idx];
        f_rhs[idx] = f_rhs[idx] + 2.0 * f1_val;
        f1[idx]    = f0[idx] + dT * f1_val;
    } else if (step == 3) {
        f1[idx] = f0[idx] + (1.0 / 6.0) * dT * (f1[idx] + f_rhs[idx]);
    }
}

// =============================================================================
// Launch 函数：配置 3D Grid
// =============================================================================

void gpu_fused_rungekutta4_rout_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3], double dT,
    FusedRK4Vars vars, int RK4_step
) {
    if (vars.num_vars == 0) return;

    // 优化 3：配置 3D Block 和 Grid。
    // 在 x 维度保持 32 的倍数（Warp 对齐）以实现合并访存。
    dim3 block(32, 4, 2); 
    dim3 grid(
        (ex[0] + block.x - 1) / block.x,
        (ex[1] + block.y - 1) / block.y,
        (ex[2] + block.z - 1) / block.z
    );

    fused_rungekutta4_rout_kernel<<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2], pex[0], pex[1], vars, dT, RK4_step
    );
}

void gpu_rungekutta4_rout_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3], double dT,
    const double* d_f0, double* d_f1, double* d_f_rhs, int RK4_step
) {
    dim3 block(32, 4, 2);
    dim3 grid(
        (ex[0] + block.x - 1) / block.x,
        (ex[1] + block.y - 1) / block.y,
        (ex[2] + block.z - 1) / block.z
    );

    rungekutta4_rout_kernel<<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2], pex[0], pex[1], d_f0, d_f1, d_f_rhs, dT, RK4_step
    );
}