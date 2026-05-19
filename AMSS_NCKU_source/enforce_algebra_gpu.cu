#include "enforce_algebra.h"

#include <cuda_runtime.h>
#include <math.h>

#include "gpu_manager.h"

// =============================================================================
// enforce_ga: enforce det(gamma~) = 1 first, then tr(A~) = 0
// Reference: enforce_algebra.f90 subroutine enforce_ga (#if 1 block, lines 72-133)
// =============================================================================
__global__ void enforce_ga_kernel(
    int ex0, int ex1, int ex2,
    int pex0, int pex1,
    float* dxx, float* gxy, float* gxz,
    float* dyy, float* gyz, float* dzz,
    float* Axx, float* Axy, float* Axz,
    float* Ayy, float* Ayz, float* Azz
) {
    constexpr float ONE = 1.0;
    constexpr float F1o3 = 1.0 / 3.0;
    constexpr float TWO = 2.0;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    int idx = i + pex0 * (j + pex1 * k);

    // Build conformal metric
    float gxx = dxx[idx] + ONE;
    float gyy = dyy[idx] + ONE;
    float gzz = dzz[idx] + ONE;
    float gxyv = gxy[idx];
    float gxzv = gxz[idx];
    float gyzv = gyz[idx];

    // Enforce det(gamma~) = 1: scale metric by detg^(-1/3)
    float detg = gxx * gyy * gzz + gxyv * gyzv * gxzv + gxzv * gxyv * gyzv
                - gxzv * gyy * gxzv - gxyv * gxyv * gzz - gxx * gyzv * gyzv;

    float scale = ONE / cbrt(detg);

    gxx *= scale; gxyv *= scale; gxzv *= scale;
    gyy *= scale; gyzv *= scale; gzz *= scale;

    dxx[idx] = gxx - ONE;
    dyy[idx] = gyy - ONE;
    dzz[idx] = gzz - ONE;
    gxy[idx] = gxyv;
    gxz[idx] = gxzv;
    gyz[idx] = gyzv;

    // Enforce tr(A~) = 0: compute trace and subtract
    float gupxx =   ( gyy * gzz - gyzv * gyzv );
    float gupxy = - ( gxyv * gzz - gyzv * gxzv );
    float gupxz =   ( gxyv * gyzv - gyy * gxzv );
    float gupyy =   ( gxx * gzz - gxzv * gxzv );
    float gupyz = - ( gxx * gyzv - gxyv * gxzv );
    float gupzz =   ( gxx * gyy - gxyv * gxyv );

    float trA = gupxx * Axx[idx] + gupyy * Ayy[idx] + gupzz * Azz[idx]
                + TWO * (gupxy * Axy[idx] + gupxz * Axz[idx] + gupyz * Ayz[idx]);

    Axx[idx] -= F1o3 * gxx * trA;
    Axy[idx] -= F1o3 * gxyv * trA;
    Axz[idx] -= F1o3 * gxzv * trA;
    Ayy[idx] -= F1o3 * gyy * trA;
    Ayz[idx] -= F1o3 * gyzv * trA;
    Azz[idx] -= F1o3 * gzz * trA;
}

void gpu_enforce_ga_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    float* d_dxx, float* d_gxy, float* d_gxz,
    float* d_dyy, float* d_gyz, float* d_dzz,
    float* d_Axx, float* d_Axy, float* d_Axz,
    float* d_Ayy, float* d_Ayz, float* d_Azz
) {
    dim3 block(32, 4, 2);
    dim3 grid(
        (ex[0] + block.x - 1) / block.x,
        (ex[1] + block.y - 1) / block.y,
        (ex[2] + block.z - 1) / block.z
    );

    enforce_ga_kernel<<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2],
        pex[0], pex[1],
        d_dxx, d_gxy, d_gxz,
        d_dyy, d_gyz, d_dzz,
        d_Axx, d_Axy, d_Axz,
        d_Ayy, d_Ayz, d_Azz
    );
}

// =============================================================================
// enforce_ag: enforce tr(A~) = 0 first, then det(gamma~) = 1
// Reference: enforce_algebra.f90 subroutine enforce_ag (lines 8-67)
// =============================================================================
__global__ void enforce_ag_kernel(
    int ex0, int ex1, int ex2,
    int pex0, int pex1,
    float* dxx, float* gxy, float* gxz,
    float* dyy, float* gyz, float* dzz,
    float* Axx, float* Axy, float* Axz,
    float* Ayy, float* Ayz, float* Azz
) {
    constexpr float ONE = 1.0;
    constexpr float F1o3 = 1.0 / 3.0;
    constexpr float TWO = 2.0;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    int idx = i + pex0 * (j + pex1 * k);

    // Build conformal metric
    float gxx = dxx[idx] + ONE;
    float gyy = dyy[idx] + ONE;
    float gzz = dzz[idx] + ONE;
    float gxyv = gxy[idx];
    float gxzv = gxz[idx];
    float gyzv = gyz[idx];

    // Step 1: Compute detg and inverse metric, then enforce tr(A~) = 0
    float detg = gxx * gyy * gzz + gxyv * gyzv * gxzv + gxzv * gxyv * gyzv
                - gxzv * gyy * gxzv - gxyv * gxyv * gzz - gxx * gyzv * gyzv;

    float gupxx =   ( gyy * gzz - gyzv * gyzv ) / detg;
    float gupxy = - ( gxyv * gzz - gyzv * gxzv ) / detg;
    float gupxz =   ( gxyv * gyzv - gyy * gxzv ) / detg;
    float gupyy =   ( gxx * gzz - gxzv * gxzv ) / detg;
    float gupyz = - ( gxx * gyzv - gxyv * gxzv ) / detg;
    float gupzz =   ( gxx * gyy - gxyv * gxyv ) / detg;

    float trA = gupxx * Axx[idx] + gupyy * Ayy[idx] + gupzz * Azz[idx]
                + TWO * (gupxy * Axy[idx] + gupxz * Axz[idx] + gupyz * Ayz[idx]);

    Axx[idx] -= F1o3 * gxx * trA;
    Axy[idx] -= F1o3 * gxyv * trA;
    Axz[idx] -= F1o3 * gxzv * trA;
    Ayy[idx] -= F1o3 * gyy * trA;
    Ayz[idx] -= F1o3 * gyzv * trA;
    Azz[idx] -= F1o3 * gzz * trA;

    // Step 2: Enforce det(gamma~) = 1
    float scale = ONE / cbrt(detg);

    gxx *= scale; gxyv *= scale; gxzv *= scale;
    gyy *= scale; gyzv *= scale; gzz *= scale;

    dxx[idx] = gxx - ONE;
    dyy[idx] = gyy - ONE;
    dzz[idx] = gzz - ONE;
    gxy[idx] = gxyv;
    gxz[idx] = gxzv;
    gyz[idx] = gyzv;
}

void gpu_enforce_ag_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    float* d_dxx, float* d_gxy, float* d_gxz,
    float* d_dyy, float* d_gyz, float* d_dzz,
    float* d_Axx, float* d_Axy, float* d_Axz,
    float* d_Ayy, float* d_Ayz, float* d_Azz
) {
    dim3 block(32, 4, 2);
    dim3 grid(
        (ex[0] + block.x - 1) / block.x,
        (ex[1] + block.y - 1) / block.y,
        (ex[2] + block.z - 1) / block.z
    );

    enforce_ag_kernel<<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2],
        pex[0], pex[1],
        d_dxx, d_gxy, d_gxz,
        d_dyy, d_gyz, d_dzz,
        d_Axx, d_Axy, d_Axz,
        d_Ayy, d_Ayz, d_Azz
    );
}
