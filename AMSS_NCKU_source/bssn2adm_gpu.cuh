#ifndef BSSN2ADM_GPU_CUH
#define BSSN2ADM_GPU_CUH

#include <cmath>

// Convert BSSN conformal variables to ADM physical variables.
// Ported from bssn2adm.f90.
// All inputs are conformal (tilde) BSSN quantities; outputs are ADM.
__device__ __forceinline__ void d_bssn2adm(
    float chi,
    float trK,
    float gxx, float gxy, float gxz,
    float gyy, float gyz, float gzz,
    float Axx, float Axy, float Axz,
    float Ayy, float Ayz, float Azz,
    float& adm_gxx, float& adm_gxy, float& adm_gxz,
    float& adm_gyy, float& adm_gyz, float& adm_gzz,
    float& Kxx, float& Kxy, float& Kxz,
    float& Kyy, float& Kyz, float& Kzz
) {
    const float F1o3 = 1.0 / 3.0;
    const float inv_chi = 1.0 / chi;

    adm_gxx = gxx * inv_chi;
    adm_gxy = gxy * inv_chi;
    adm_gxz = gxz * inv_chi;
    adm_gyy = gyy * inv_chi;
    adm_gyz = gyz * inv_chi;
    adm_gzz = gzz * inv_chi;

    Kxx = Axx * inv_chi + F1o3 * trK * adm_gxx;
    Kxy = Axy * inv_chi + F1o3 * trK * adm_gxy;
    Kxz = Axz * inv_chi + F1o3 * trK * adm_gxz;
    Kyy = Ayy * inv_chi + F1o3 * trK * adm_gyy;
    Kyz = Ayz * inv_chi + F1o3 * trK * adm_gyz;
    Kzz = Azz * inv_chi + F1o3 * trK * adm_gzz;
}

#endif // BSSN2ADM_GPU_CUH
