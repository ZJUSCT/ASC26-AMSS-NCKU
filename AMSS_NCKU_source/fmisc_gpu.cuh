#ifndef FMISC_GPU_CUH
#define FMISC_GPU_CUH

#include <cuda_runtime.h>
#include <math.h>

#include <iostream>
#include "gpu_manager.h"

#define MAX_ORDN 6
#ifndef GPU_DEBUG_PRINT
#define GPU_DEBUG_PRINT 0
#endif

__device__ __forceinline__ double d_symmetry_bd_0b(
    int ord, 
    int extc0, int extc1, int extc2,
    const double* __restrict__ func,
    int i, int j, int k, // 0-based coordinates
    double SoA0, double SoA1, double SoA2
) {
    if (i < -ord || i >= extc0) return 0.0;
    if (j < -ord || j >= extc1) return 0.0;
    if (k < -ord || k >= extc2) return 0.0;

    double factor = 1.0;

    if (i < 0) { i = -i - 1; factor *= SoA0; }
    if (j < 0) { j = -j - 1; factor *= SoA1; }
    if (k < 0) { k = -k - 1; factor *= SoA2; }

    if (i >= extc0 || j >= extc1 || k >= extc2) return 0.0;

    return func[(k * extc1 + j) * extc0 + i] * factor;
}

__device__ __forceinline__ void gpu_stop() {
#if GPU_STRICT_STOP
    asm("trap;");
#endif
}

__device__ __forceinline__ double X_at_1b(const double* X, int i1b) {
	return X[i1b - 1];
}
__device__ __forceinline__ double f_at_1b(const double* f, const int ex[3], int i1b, int j1b, int k1b) {
	return f[((k1b - 1) * ex[1] + (j1b - 1)) * ex[0] + (i1b - 1)];
}

__device__ __forceinline__ void get_lagrange_weights(double x, double* w) {
    const double inv_den[MAX_ORDN] = {
        -1.0 / 120.0,  1.0 / 24.0, -1.0 / 12.0, 
         1.0 / 12.0,  -1.0 / 24.0,  1.0 / 120.0
    };
    
    #pragma unroll
    for (int i = 0; i < MAX_ORDN; ++i) {
        double num = 1.0;
        #pragma unroll
        for (int j = 0; j < MAX_ORDN; ++j) {
            if (i != j) num *= (x - (double)j);
        }
        w[i] = num * inv_den[i];
    }
}

__device__ __forceinline__ double fetch_f_sym_0b(
    const double* __restrict__ f, const int ex[3], 
    int gx, int gy, int gz, 
    const double SoA[3]
) {
    double sign = 1.0;
    
    if (gx < 0) { gx = -gx - 1; sign *= SoA[0]; }
    if (gy < 0) { gy = -gy - 1; sign *= SoA[1]; }
    if (gz < 0) { gz = -gz - 1; sign *= SoA[2]; }
    
    if (gx >= ex[0] || gy >= ex[1] || gz >= ex[2]) {
        return 0.0; 
    }
    
    return sign * f[(gz * ex[1] + gy) * ex[0] + gx];
}

__device__ __forceinline__ double fetch_f_sym(
    const double* f, const int ex[3], 
    int gx, int gy, int gz, 
    const double SoA[3]) 
{
    double sign = 1.0;
    
    if (gx < 1) { gx = 1 - gx; sign *= SoA[0]; }
    if (gy < 1) { gy = 1 - gy; sign *= SoA[1]; }
    if (gz < 1) { gz = 1 - gz; sign *= SoA[2]; }
    
    if (gx > ex[0] || gy > ex[1] || gz > ex[2]) {
        return NAN; 
    }
    
    return sign * f_at_1b(f, ex, gx, gy, gz);
}

// ---------------------------------------------------------
// 计算标准均匀网格 [0, 1, ..., ordn-1] 上的拉格朗日插值权重
// ---------------------------------------------------------
__device__ __forceinline__ void compute_lagrange_weights(double x, int ordn, double* w) {
    for (int i = 0; i < ordn; ++i) {
        double num = 1.0;
        double den = 1.0;
        for (int j = 0; j < ordn; ++j) {
            if (i != j) {
                num *= (x - (double)j);
                den *= (double)(i - j);
            }
        }
        w[i] = num / den;
    }
}

// ---------------------------------------------------------
// 优化后的核心设备端插值函数
// ---------------------------------------------------------
__device__ __forceinline__ void global_interp_device(
    const int* ex, const double* X, const double* Y, const double* Z,
    const double* f, double* f_int,
    double x1, double y1, double z1,
    int ORDN, const double* SoA, int symmetry
) {
    if (ORDN > MAX_ORDN) { f_int[0] = NAN; gpu_stop(); return; }

    const int NO_SYMM = 0, EQUATORIAL = 1, OCTANT = 2;
    int imin = 1, jmin = 1, kmin = 1;

    // 建议：如果 dX, dY, dZ 是全局一致的，应在 CPU 算好 1.0/dX 传进来，用乘法代替除法
    double dX = X_at_1b(X, imin + 1) - X_at_1b(X, imin);
    double dY = X_at_1b(Y, jmin + 1) - X_at_1b(Y, jmin);
    double dZ = X_at_1b(Z, kmin + 1) - X_at_1b(Z, kmin);

    // 寻找最近的网格点索引
    int cxI[3];
    cxI[0] = (int)((x1 - X_at_1b(X, 1)) / dX + 0.4) + 1;
    cxI[1] = (int)((y1 - X_at_1b(Y, 1)) / dY + 0.4) + 1;
    cxI[2] = (int)((z1 - X_at_1b(Z, 1)) / dZ + 0.4) + 1;

    // 确定插值窗口的起止范围
    int cxB[3], cxT[3], cmin[3], cmax[3];
    for (int m = 0; m < 3; ++m) {
        cxB[m] = cxI[m] - ORDN / 2 + 1;
        cxT[m] = cxB[m] + ORDN - 1;
        cmin[m] = 1;
        cmax[m] = ex[m];
    }
    
    if (symmetry == OCTANT && fabs(X_at_1b(X, 1)) < dX) cmin[0] = -ORDN / 2 + 1;
    if (symmetry == OCTANT && fabs(X_at_1b(Y, 1)) < dY) cmin[1] = -ORDN / 2 + 1;
    if (symmetry != NO_SYMM && fabs(X_at_1b(Z, 1)) < dZ) cmin[2] = -ORDN / 2 + 1;

    // 边界偏移修正
    for (int m = 0; m < 3; ++m) {
        if (cxB[m] < cmin[m]) { cxB[m] = cmin[m]; cxT[m] = cxB[m] + ORDN - 1; }
        if (cxT[m] > cmax[m]) { cxT[m] = cmax[m]; cxB[m] = cxT[m] + 1 - ORDN; }
    }

    // 计算相对于插值窗口起始点的局部坐标
    double cx[3];
    cx[0] = (cxB[0] > 0) ? (x1 - X_at_1b(X, cxB[0])) / dX : (x1 + X_at_1b(X, 1 - cxB[0])) / dX;
    cx[1] = (cxB[1] > 0) ? (y1 - X_at_1b(Y, cxB[1])) / dY : (y1 + X_at_1b(Y, 1 - cxB[1])) / dY;
    cx[2] = (cxB[2] > 0) ? (z1 - X_at_1b(Z, cxB[2])) / dZ : (z1 + X_at_1b(Z, 1 - cxB[2])) / dZ;

    // 预计算三个方向的 1D 拉格朗日权重 (只占用极少量寄存器)
    double wx[MAX_ORDN], wy[MAX_ORDN], wz[MAX_ORDN];
    compute_lagrange_weights(cx[0], ORDN, wx);
    compute_lagrange_weights(cx[1], ORDN, wy);
    compute_lagrange_weights(cx[2], ORDN, wz);

    // 三重循环：直接计算分离权重的乘积并累加
    double val = 0.0;
    for (int k = 0; k < ORDN; ++k) {
        int gz = cxB[2] + k;
        for (int j = 0; j < ORDN; ++j) {
            int gy = cxB[1] + j;
            for (int i = 0; i < ORDN; ++i) {
                int gx = cxB[0] + i;
                
                // 动态拉取数据并处理对称性
                double f_val = fetch_f_sym(f, ex, gx, gy, gz, SoA);
                
                if (isnan(f_val)) {
#if GPU_DEBUG_PRINT
                    printf("global_interp error at global idx: %d %d %d\n", gx, gy, gz);
#endif
                    f_int[0] = NAN;
                    gpu_stop();
                    return;
                }
                
                val += wx[i] * wy[j] * wz[k] * f_val;
            }
        }
    }

    // 输出结果，同时去掉了对 `dy` 的计算（如果你不需要导数）
    f_int[0] = val;
}

__device__ __forceinline__ double d_symmetry_bd_1b(
	int ord, const int extc[3], const double* func,
	int i1b, int j1b, int k1b, const double SoA[3]
) {
	if (i1b < -ord + 1 || i1b > extc[0]) return 0.0;
	if (j1b < -ord + 1 || j1b > extc[1]) return 0.0;
	if (k1b < -ord + 1 || k1b > extc[2]) return 0.0;

	int ii = i1b, jj = j1b, kk = k1b;
	double factor = 1.0;

	// apply symmetry in x, then y, then z (same order as Fortran)
	if (ii <= 0) { ii = 1 - ii; factor *= SoA[0]; }
	if (jj <= 0) { jj = 1 - jj; factor *= SoA[1]; }
	if (kk <= 0) { kk = 1 - kk; factor *= SoA[2]; }

	if (ii < 1 || ii > extc[0]) return 0.0;
	if (jj < 1 || jj > extc[1]) return 0.0;
	if (kk < 1 || kk > extc[2]) return 0.0;

	return f_at_1b(func, extc, ii, jj, kk) * factor;
}

__device__ __forceinline__ double warpReduceSum(double val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

#endif // FMISC_GPU_CUH