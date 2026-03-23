#include "rungekutta4_rout.h"
#include <cuda_runtime.h>

// 使用模板将 RK4 步骤在编译期固化
template <int RK4_STEP>
__global__ void rungekutta4_rout_kernel(
    int n,
    const double* __restrict__ f0,
    double* __restrict__ f1,
    double* __restrict__ f_rhs,
    double dT
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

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
    int ex[3], double dT,
    const double* d_f0, double* d_f1, double* d_f_rhs, int RK4
) {
    int n = ex[0] * ex[1] * ex[2];

    int block = 256;
    int grid = (n + block - 1) / block;

    switch (RK4) {
        case 0: 
            rungekutta4_rout_kernel<0><<<grid, block, 0, stream>>>(n, d_f0, d_f1, d_f_rhs, dT); 
            break;
        case 1: 
            rungekutta4_rout_kernel<1><<<grid, block, 0, stream>>>(n, d_f0, d_f1, d_f_rhs, dT); 
            break;
        case 2: 
            rungekutta4_rout_kernel<2><<<grid, block, 0, stream>>>(n, d_f0, d_f1, d_f_rhs, dT); 
            break;
        case 3: 
            rungekutta4_rout_kernel<3><<<grid, block, 0, stream>>>(n, d_f0, d_f1, d_f_rhs, dT); 
            break;
    }
}

template <int RK4_STEP>
__global__ void fused_rungekutta4_rout_kernel(
    int n,
    FusedRK4Vars vars,
    double dT
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (int v = 0; v < vars.num_vars; ++v) {
        if constexpr (RK4_STEP == 0) {
            vars.f1[v][idx] = vars.f0[v][idx] + 0.5 * dT * vars.f_rhs[v][idx];
        } 
        if constexpr (RK4_STEP == 1) {
            double f1_val = vars.f1[v][idx];
            vars.f_rhs[v][idx] = vars.f_rhs[v][idx] + 2.0 * f1_val;
            vars.f1[v][idx]    = vars.f0[v][idx] + 0.5 * dT * f1_val;
        } 
        if constexpr (RK4_STEP == 2) {
            double f1_val = vars.f1[v][idx];
            vars.f_rhs[v][idx] = vars.f_rhs[v][idx] + 2.0 * f1_val;
            vars.f1[v][idx]    = vars.f0[v][idx] + dT * f1_val;
        } 
        if constexpr (RK4_STEP == 3) {
            vars.f1[v][idx] = vars.f0[v][idx] + (1.0 / 6.0) * dT * (vars.f1[v][idx] + vars.f_rhs[v][idx]);
        }
    }
}

void gpu_fused_rungekutta4_rout_launch(
    cudaStream_t &stream,
    int ex[3], double dT,
    FusedRK4Vars vars, int RK4
) {
    if (vars.num_vars == 0) return;
    int n = ex[0] * ex[1] * ex[2];
    int block = 256;
    int grid = (n + block - 1) / block;

    switch (RK4) {
        case 0: fused_rungekutta4_rout_kernel<0><<<grid, block, 0, stream>>>(n, vars, dT); break;
        case 1: fused_rungekutta4_rout_kernel<1><<<grid, block, 0, stream>>>(n, vars, dT); break;
        case 2: fused_rungekutta4_rout_kernel<2><<<grid, block, 0, stream>>>(n, vars, dT); break;
        case 3: fused_rungekutta4_rout_kernel<3><<<grid, block, 0, stream>>>(n, vars, dT); break;
    }
}