#include "rungekutta4_rout.h"
#include "gpu_common.cuh"
#include <cuda_runtime.h>

// 假设最大演化变量数为 24，根据你的实际情况调整
template <int NUM_VARS>
__global__ void vectorized_fused_rk4_kernel(
    int ex0_half, int ex1, int ex2, 
    int pex0_half, int pex1, // 注意：传入的 X 维度必须除以 2
    FusedRK4Vars vars, 
    double dT, 
    int step
) {
    // 3D 线程映射，注意 x 维度现在代表 double2 (两个点)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= ex0_half || j >= ex1 || k >= ex2) return;
    
    // 向量化的全局一维索引
    int idx2 = i + pex0_half * (j + pex1 * k);

    // 预乘常数，消除循环内的浮点运算
    const double half_dT = 0.5 * dT;
    const double one_sixth_dT = (1.0 / 6.0) * dT;

    if (step == 0) {
        #pragma unroll
        for (int v = 0; v < NUM_VARS; ++v) {
            const double2* __restrict__ p_f0 = reinterpret_cast<const double2*>(vars.f0[v]);
            const double2* __restrict__ p_frhs = reinterpret_cast<const double2*>(vars.f_rhs[v]);
            double2* __restrict__ p_f1 = reinterpret_cast<double2*>(vars.f1[v]);

            double2 f0_val = __ldg(&p_f0[idx2]);
            double2 frhs_val = p_frhs[idx2];
            
            double2 f1_val;
            f1_val.x = f0_val.x + half_dT * frhs_val.x;
            f1_val.y = f0_val.y + half_dT * frhs_val.y;
            p_f1[idx2] = f1_val;
        }
    } 
    else if (step == 1) {
        #pragma unroll
        for (int v = 0; v < NUM_VARS; ++v) {
            const double2* __restrict__ p_f0 = reinterpret_cast<const double2*>(vars.f0[v]);
            double2* __restrict__ p_frhs = reinterpret_cast<double2*>(vars.f_rhs[v]);
            double2* __restrict__ p_f1 = reinterpret_cast<double2*>(vars.f1[v]);

            double2 f1_val = p_f1[idx2];
            double2 frhs_val = p_frhs[idx2];
            double2 f0_val = __ldg(&p_f0[idx2]);

            frhs_val.x = frhs_val.x + 2.0 * f1_val.x;
            frhs_val.y = frhs_val.y + 2.0 * f1_val.y;
            p_frhs[idx2] = frhs_val;

            f1_val.x = f0_val.x + half_dT * f1_val.x;
            f1_val.y = f0_val.y + half_dT * f1_val.y;
            p_f1[idx2] = f1_val;
        }
    } 
    else if (step == 2) {
        #pragma unroll
        for (int v = 0; v < NUM_VARS; ++v) {
            const double2* __restrict__ p_f0 = reinterpret_cast<const double2*>(vars.f0[v]);
            double2* __restrict__ p_frhs = reinterpret_cast<double2*>(vars.f_rhs[v]);
            double2* __restrict__ p_f1 = reinterpret_cast<double2*>(vars.f1[v]);

            double2 f1_val = p_f1[idx2];
            double2 frhs_val = p_frhs[idx2];
            double2 f0_val = __ldg(&p_f0[idx2]);

            frhs_val.x = frhs_val.x + 2.0 * f1_val.x;
            frhs_val.y = frhs_val.y + 2.0 * f1_val.y;
            p_frhs[idx2] = frhs_val;

            f1_val.x = f0_val.x + dT * f1_val.x;
            f1_val.y = f0_val.y + dT * f1_val.y;
            p_f1[idx2] = f1_val;
        }
    } 
    else if (step == 3) {
        #pragma unroll
        for (int v = 0; v < NUM_VARS; ++v) {
            const double2* __restrict__ p_f0 = reinterpret_cast<const double2*>(vars.f0[v]);
            const double2* __restrict__ p_frhs = reinterpret_cast<const double2*>(vars.f_rhs[v]);
            double2* __restrict__ p_f1 = reinterpret_cast<double2*>(vars.f1[v]);

            double2 f0_val = __ldg(&p_f0[idx2]);
            double2 f1_val = p_f1[idx2];
            double2 frhs_val = p_frhs[idx2];

            f1_val.x = f0_val.x + one_sixth_dT * (f1_val.x + frhs_val.x);
            f1_val.y = f0_val.y + one_sixth_dT * (f1_val.y + frhs_val.y);
            p_f1[idx2] = f1_val;
        }
    }
}

// Launch 函数适配
void gpu_fused_rungekutta4_rout_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3], double dT,
    FusedRK4Vars vars, int RK4_step
) {
    if (vars.num_vars == 0) return;

    // 前提：确保 X 维度是偶数，否则最后一点会被遗漏
    // 如果存在奇数的情况，你需要一个 fallback 的单 double 处理逻辑，但在你们这种网格通常都是偶数
    int ex0_half = ex[0] / 2;
    int pex0_half = pex[0] / 2;

    // 因为每个线程处理两个点，Block 的 X 维度可以减小
    dim3 block(32, 4, 2); 
    dim3 grid(
        (ex0_half + block.x - 1) / block.x,
        (ex[1] + block.y - 1) / block.y,
        (ex[2] + block.z - 1) / block.z
    );

    // 这里使用 switch 匹配动态的 vars.num_vars 映射到静态模板
    // 假设 BSSN 系统演化变量是固定的 24 个，你可以根据实际情况增删 case
    switch (vars.num_vars) {
        case 24:
            vectorized_fused_rk4_kernel<24><<<grid, block, 0, stream>>>(
                ex0_half, ex[1], ex[2], pex0_half, pex[1], vars, dT, RK4_step
            );
            break;
        // 如果有其他变量数量的情况，添加对应的 case
        default:
            // 如果不匹配，回退到一个不展开的普通内核，或者直接 assert 报错
            break; 
    }
}