#ifndef BSSN2ADM_GPU_CUH
#define BSSN2ADM_GPU_CUH

#include <cmath>

// Convert BSSN conformal variables to ADM physical variables.
// Ported from bssn2adm.f90.
// All inputs are conformal (tilde) BSSN quantities; outputs are ADM.
__device__ __forceinline__ void d_bssn2adm(
    double chi,
    double trK,
    double gxx, double gxy, double gxz,
    double gyy, double gyz, double gzz,
    double Axx, double Axy, double Axz,
    double Ayy, double Ayz, double Azz,
    double& adm_gxx, double& adm_gxy, double& adm_gxz,
    double& adm_gyy, double& adm_gyz, double& adm_gzz,
    double& Kxx, double& Kxy, double& Kxz,
    double& Kyy, double& Kyz, double& Kzz
) {
    const double F1o3 = 1.0 / 3.0;

    adm_gxx = gxx / chi;
    adm_gxy = gxy / chi;
    adm_gxz = gxz / chi;
    adm_gyy = gyy / chi;
    adm_gyz = gyz / chi;
    adm_gzz = gzz / chi;

    Kxx = Axx / chi + F1o3 * trK * adm_gxx;
    Kxy = Axy / chi + F1o3 * trK * adm_gxy;
    Kxz = Axz / chi + F1o3 * trK * adm_gxz;
    Kyy = Ayy / chi + F1o3 * trK * adm_gyy;
    Kyz = Ayz / chi + F1o3 * trK * adm_gyz;
    Kzz = Azz / chi + F1o3 * trK * adm_gzz;
}

#endif // BSSN2ADM_GPU_CUH
