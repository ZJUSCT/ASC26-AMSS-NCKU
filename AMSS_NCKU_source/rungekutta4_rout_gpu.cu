#include "rungekutta4_rout.h"
#include <cuda_runtime.h>

// 使用模板将 RK4 步骤在编译期固化
template <int RK4_STEP>
__global__ void rungekutta4_rout_kernel(
    int n_phys,
    int ex0, int ex1, int ex2,
    int pex0, int pex1,
    const double* __restrict__ f0,
    double* __restrict__ f1,
    double* __restrict__ f_rhs,
    double dT
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_phys) return;

    // 物理线性索引 -> (i,j,k)
    int i = t % ex0;
    int j = (t / ex0) % ex1;
    int k = t / (ex0 * ex1);
    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    // padding 线性索引
    size_t idx = (size_t)i + (size_t)pex0 * ((size_t)j + (size_t)pex1 * (size_t)k);

    if constexpr (RK4_STEP == 0) {
        f1[idx] = f0[idx] + 0.5 * dT * f_rhs[idx];
    }
    if constexpr (RK4_STEP == 1) {
        double f1_val = f1[idx];
        f_rhs[idx] = f_rhs[idx] + 2.0 * f1_val;
        f1[idx]    = f0[idx] + 0.5 * dT * f1_val;
    }
    if constexpr (RK4_STEP == 2) {
        double f1_val = f1[idx];
        f_rhs[idx] = f_rhs[idx] + 2.0 * f1_val;
        f1[idx]    = f0[idx] + dT * f1_val;
    }
    if constexpr (RK4_STEP == 3) {
        f1[idx] = f0[idx] + (1.0 / 6.0) * dT * (f1[idx] + f_rhs[idx]);
    }
}

void gpu_rungekutta4_rout_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3], double dT,
    const double* d_f0, double* d_f1, double* d_f_rhs, int RK4
) {
    int n_phys = ex[0] * ex[1] * ex[2];

    int block = 256;
    int grid = (n_phys + block - 1) / block;

    switch (RK4) {
        case 0:
            rungekutta4_rout_kernel<0><<<grid, block, 0, stream>>>(
                n_phys, ex[0], ex[1], ex[2], pex[0], pex[1], d_f0, d_f1, d_f_rhs, dT
            );
            break;
        case 1:
            rungekutta4_rout_kernel<1><<<grid, block, 0, stream>>>(
                n_phys, ex[0], ex[1], ex[2], pex[0], pex[1], d_f0, d_f1, d_f_rhs, dT
            );
            break;
        case 2:
            rungekutta4_rout_kernel<2><<<grid, block, 0, stream>>>(
                n_phys, ex[0], ex[1], ex[2], pex[0], pex[1], d_f0, d_f1, d_f_rhs, dT
            );
            break;
        case 3:
            rungekutta4_rout_kernel<3><<<grid, block, 0, stream>>>(
                n_phys, ex[0], ex[1], ex[2], pex[0], pex[1], d_f0, d_f1, d_f_rhs, dT
            );
            break;
    }
}