#include "rungekutta4_rout.h"
#include <cuda_runtime.h>

// 使用模板将 RK4 步骤在编译期固化
template <int RK4_STEP>
__global__ void rungekutta4_rout_kernel(
    int ex0, int ex1, int ex2,
    int pex0, int pex1,
    const double* __restrict__ f0,
    double* __restrict__ f1,
    double* __restrict__ f_rhs,
    double dT
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    int idx = i + pex0 * (j + pex1 * k);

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
    dim3 block(32, 8, 1);
    dim3 grid((ex[0] + block.x - 1) / block.x,
              (ex[1] + block.y - 1) / block.y,
              (ex[2] + block.z - 1) / block.z);

    switch (RK4) {
        case 0:
            rungekutta4_rout_kernel<0><<<grid, block, 0, stream>>>(
                ex[0], ex[1], ex[2], pex[0], pex[1], d_f0, d_f1, d_f_rhs, dT
            );
            break;
        case 1:
            rungekutta4_rout_kernel<1><<<grid, block, 0, stream>>>(
                ex[0], ex[1], ex[2], pex[0], pex[1], d_f0, d_f1, d_f_rhs, dT
            );
            break;
        case 2:
            rungekutta4_rout_kernel<2><<<grid, block, 0, stream>>>(
                ex[0], ex[1], ex[2], pex[0], pex[1], d_f0, d_f1, d_f_rhs, dT
            );
            break;
        case 3:
            rungekutta4_rout_kernel<3><<<grid, block, 0, stream>>>(
                ex[0], ex[1], ex[2], pex[0], pex[1], d_f0, d_f1, d_f_rhs, dT
            );
            break;
    }
}

template <int RK4_STEP>
__global__ void fused_rungekutta4_rout_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1,
    FusedRK4Vars vars,
    double dT
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;
    int idx = i + pex0 * (j + pex1 * k);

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
    int ex[3], int pex[3], double dT,
    FusedRK4Vars vars, int RK4
) {
    if (vars.num_vars == 0) return;
    dim3 block(32, 8, 1);
    dim3 grid(
        (ex[0] + block.x - 1) / block.x,
        (ex[1] + block.y - 1) / block.y,
        (ex[2] + block.z - 1) / block.z
    );

    switch (RK4) {
        case 0: fused_rungekutta4_rout_kernel<0><<<grid, block, 0, stream>>>(ex[0], ex[1], ex[2], pex[0], pex[1], vars, dT); break;
        case 1: fused_rungekutta4_rout_kernel<1><<<grid, block, 0, stream>>>(ex[0], ex[1], ex[2], pex[0], pex[1], vars, dT); break;
        case 2: fused_rungekutta4_rout_kernel<2><<<grid, block, 0, stream>>>(ex[0], ex[1], ex[2], pex[0], pex[1], vars, dT); break;
        case 3: fused_rungekutta4_rout_kernel<3><<<grid, block, 0, stream>>>(ex[0], ex[1], ex[2], pex[0], pex[1], vars, dT); break;
    }
}
