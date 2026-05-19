#include "fadmquantites_bssn.h"

#include <cuda_runtime.h>
#include <math.h>

#include "fmisc.h"
#include "gpu_manager.h"
#include "derivatives.h"
#include "diff_new_gpu.cuh"

// =============================================================================
// admmass_bssn: compute ADM mass density from BSSN variables
// Reference: fadmquantites_bssn.f90 subroutine admmass_bssn (lines 5-65)
// =============================================================================
__global__ void admmass_bssn_kernel(
    int ex0, int ex1, int ex2,
    int pex0, int pex1, int pex2,
    const float* __restrict__ d_X, const float* __restrict__ d_Y, const float* __restrict__ d_Z,
    const float* __restrict__ chi, const float* __restrict__ trK,
    const float* __restrict__ dxx, const float* __restrict__ gxy, const float* __restrict__ gxz,
    const float* __restrict__ dyy, const float* __restrict__ gyz, const float* __restrict__ dzz,
    const float* __restrict__ Axx, const float* __restrict__ Axy, const float* __restrict__ Axz,
    const float* __restrict__ Ayy, const float* __restrict__ Ayz, const float* __restrict__ Azz,
    const float* __restrict__ Gamx, const float* __restrict__ Gamy, const float* __restrict__ Gamz,
    float* __restrict__ massx, float* __restrict__ massy, float* __restrict__ massz,
    int symmetry
) {
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k0 = blockIdx.z * blockDim.z + threadIdx.z;

    if (i0 >= ex0 || j0 >= ex1 || k0 >= ex2) return;

    int idx = (k0 * pex1 + j0) * pex0 + i0;

    float F1o2pi = 1.0 / (2.0 * M_PI);
    float F1o8 = 1.0 / 8.0;

    int ext[3]  = {ex0, ex1, ex2};
    int pext[3] = {pex0, pex1, pex2};

    float chix = 0.0, chiy = 0.0, chiz = 0.0;
    d_fderivs_point(
        ext, pext, chi,
        &chix, &chiy, &chiz,
        d_X, d_Y, d_Z,
        1.0, 1.0, 1.0,
        symmetry, 0,
        i0, j0, k0
    );

    float gxx_v = dxx[idx] + 1.0;
    float gyy_v = dyy[idx] + 1.0;
    float gzz_v = dzz[idx] + 1.0;
    float gxy_v = gxy[idx];
    float gxz_v = gxz[idx];
    float gyz_v = gyz[idx];

    float det = gxx_v * gyy_v * gzz_v + gxy_v * gyz_v * gxz_v + gxz_v * gxy_v * gyz_v
               - gxz_v * gyy_v * gxz_v - gxy_v * gxy_v * gzz_v - gxx_v * gyz_v * gyz_v;

    float gupxx = (gyy_v * gzz_v - gyz_v * gyz_v) / det;
    float gupxy = -(gxy_v * gzz_v - gyz_v * gxz_v) / det;
    float gupxz = (gxy_v * gyz_v - gyy_v * gxz_v) / det;
    float gupyy = (gxx_v * gzz_v - gxz_v * gxz_v) / det;
    float gupyz = -(gxx_v * gyz_v - gxy_v * gxz_v) / det;
    float gupzz = (gxx_v * gyy_v - gxy_v * gxy_v) / det;

    float f = 0.25 * pow(chi[idx] + 1.0, -1.25);

    massx[idx] = (F1o8 * Gamx[idx] + f * (gupxx * chix + gupxy * chiy + gupxz * chiz)) * F1o2pi;
    massy[idx] = (F1o8 * Gamy[idx] + f * (gupxy * chix + gupyy * chiy + gupyz * chiz)) * F1o2pi;
    massz[idx] = (F1o8 * Gamz[idx] + f * (gupxz * chix + gupyz * chiy + gupzz * chiz)) * F1o2pi;
}

void gpu_admmass_bssn_launch(
    cudaStream_t stream, const int ext[3], const int pext[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* chi, const float* trK,
    const float* dxx, const float* gxy, const float* gxz,
    const float* dyy, const float* gyz, const float* dzz,
    const float* Axx, const float* Axy, const float* Axz,
    const float* Ayy, const float* Ayz, const float* Azz,
    const float* Gamx, const float* Gamy, const float* Gamz,
    float* massx, float* massy, float* massz,
    int symmetry
) {
    dim3 block(8, 8, 8);
    dim3 grid((ext[0] + block.x - 1) / block.x,
              (ext[1] + block.y - 1) / block.y,
              (ext[2] + block.z - 1) / block.z);

    admmass_bssn_kernel<<<grid, block, 0, stream>>>(
        ext[0], ext[1], ext[2],
        pext[0], pext[1], pext[2],
        d_X, d_Y, d_Z,
        chi, trK,
        dxx, gxy, gxz, dyy, gyz, dzz,
        Axx, Axy, Axz, Ayy, Ayz, Azz,
        Gamx, Gamy, Gamz,
        massx, massy, massz,
        symmetry
    );
}

// =============================================================================
// admmomentum_bssn: compute ADM momentum density from BSSN variables
// Reference: fadmquantites_bssn.f90 subroutine admmomentum_bssn (lines 69-115)
// =============================================================================
__global__ void admmomentum_bssn_kernel(
    int ex0, int ex1, int ex2,
    int pex0, int pex1,
    const float* __restrict__ chi, const float* __restrict__ trK,
    const float* __restrict__ dxx, const float* __restrict__ gxy, const float* __restrict__ gxz,
    const float* __restrict__ dyy, const float* __restrict__ gyz, const float* __restrict__ dzz,
    const float* __restrict__ Axx, const float* __restrict__ Axy, const float* __restrict__ Axz,
    const float* __restrict__ Ayy, const float* __restrict__ Ayz, const float* __restrict__ Azz,
    float* __restrict__ pxx, float* __restrict__ pxy, float* __restrict__ pxz,
    float* __restrict__ pyy, float* __restrict__ pyz, float* __restrict__ pzz
) {
    constexpr float ONE = 1.0;
    constexpr float F1o3 = 1.0 / 3.0;
    constexpr float F1o8pi = 1.0 / (8.0 * M_PI);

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

    // chim4 = 1/(chi+1)^4, used to reconstruct Kij from Aij
    float inv_chi_plus_one = 1.0 / (chi[idx] + ONE);
    float chim4 = inv_chi_plus_one * inv_chi_plus_one;
    chim4 *= chim4;
    float trK_val = trK[idx];

    // Reconstruct extrinsic curvature: Kij = chim4 * (Aij + 1/3 * gij * trK)
    float Kxx = chim4 * (Axx[idx] + F1o3 * gxx * trK_val);
    float Kxy = chim4 * (Axy[idx] + F1o3 * gxyv * trK_val);
    float Kxz = chim4 * (Axz[idx] + F1o3 * gxzv * trK_val);
    float Kyy = chim4 * (Ayy[idx] + F1o3 * gyy * trK_val);
    float Kyz = chim4 * (Ayz[idx] + F1o3 * gyzv * trK_val);
    float Kzz = chim4 * (Azz[idx] + F1o3 * gzz * trK_val);

    // Momentum density: pij = (Kij - delta_ij * trK) / (8*PI)
    pxx[idx] = (Kxx - trK_val) * F1o8pi;
    pxy[idx] = Kxy * F1o8pi;
    pxz[idx] = Kxz * F1o8pi;
    pyy[idx] = (Kyy - trK_val) * F1o8pi;
    pyz[idx] = Kyz * F1o8pi;
    pzz[idx] = (Kzz - trK_val) * F1o8pi;
}

void gpu_admmomentum_bssn_launch(
    cudaStream_t stream, const int ext[3], const int pext[3],
    const float* chi, const float* trK,
    const float* dxx, const float* gxy, const float* gxz,
    const float* dyy, const float* gyz, const float* dzz,
    const float* Axx, const float* Axy, const float* Axz,
    const float* Ayy, const float* Ayz, const float* Azz,
    float* pxx, float* pxy, float* pxz,
    float* pyy, float* pyz, float* pzz
) {
    dim3 block(8, 8, 8);
    dim3 grid((ext[0] + block.x - 1) / block.x,
              (ext[1] + block.y - 1) / block.y,
              (ext[2] + block.z - 1) / block.z);

    admmomentum_bssn_kernel<<<grid, block, 0, stream>>>(
        ext[0], ext[1], ext[2],
        pext[0], pext[1],
        chi, trK,
        dxx, gxy, gxz, dyy, gyz, dzz,
        Axx, Axy, Axz, Ayy, Ayz, Azz,
        pxx, pxy, pxz, pyy, pyz, pzz
    );
}
