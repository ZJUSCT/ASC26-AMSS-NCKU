
#ifndef EMPART_H
#define EMPART_H

#ifdef fortran1
#define f_compute_rhs_empart compute_rhs_empart
#define f_compute_rhs_empart_ss compute_rhs_empart_ss
#endif
#ifdef fortran2
#define f_compute_rhs_empart COMPUTE_RHS_EMPART
#define f_compute_rhs_empart_ss COMPUTE_RHS_EMPART_SS
#endif
#ifdef fortran3
#define f_compute_rhs_empart compute_rhs_empart_
#define f_compute_rhs_empart_ss compute_rhs_empart_ss_
#endif

extern "C"
{
    int f_compute_rhs_empart(int *, float *, float *, float *,
                             float *, float *, float *, float *, float *, float *, float *,
                             float *, float *, float *, float *, float *,
                             float *, float *, float *, float *, float *, float *, float *, float *, float *, float *, float *, float *,
                             float *, float *, float *, float *, float *, float *, float *, float *,
                             float *, float *, float *, float *, float *, float *, float *, float *, float *, float *,
                             int &, int &, float &);
}

extern "C"
{
    int f_compute_rhs_empart_ss(int *, float *, float *, float *, float *, float *, float *,
                                float *, float *, float *,
                                float *, float *, float *,
                                float *, float *, float *,
                                float *, float *, float *, float *, float *, float *,
                                float *, float *, float *, float *, float *, float *,
                                float *, float *, float *, float *, float *, float *,
                                float *, float *, float *, float *, float *, float *, float *,
                                float *, float *, float *, float *, float *,
                                float *, float *, float *, float *, float *, float *, float *, float *, float *, float *, float *, float *,
                                float *, float *, float *, float *, float *, float *, float *, float *,
                                float *, float *, float *, float *, float *, float *, float *, float *, float *, float *,
                                int &, int &, float &, int &);
}
#ifdef newc
#include <cuda_runtime.h>

void gpu_compute_rhs_empart_launch(
    cudaStream_t &stream,
    int* ex, int* pex,
    float* X, float* Y, float* Z,
    float* chi, float* Jx, float* Jy, float* Jz, float* qchar,
    float* dxx, float* dxy, float* dxz, float* dyy, float* dyz, float* dzz,
    float* Lap, float* betax, float* betay, float* betaz, float* trK,
    float* Ex, float* Ey, float* Ez, float* Bx, float* By, float* Bz,
    float* Kpsi, float* Kphi,
    float* Ex_rhs, float* Ey_rhs, float* Ez_rhs,
    float* Bx_rhs, float* By_rhs, float* Bz_rhs,
    float* Kpsi_rhs, float* Kphi_rhs,
    float* rho, float* Sx, float* Sy, float* Sz,
    float* Sxx, float* Sxy, float* Sxz,
    float* Syy, float* Syz, float* Szz,
    int symmetry, int lev, float eps
);

void gpu_compute_rhs_empart_ss_launch(
    cudaStream_t &stream,
    int* ex, int* pex,
    float* crho, float* sigma, float* R,
    float* drhodx, float* drhody, float* drhodz,
    float* dsigmadx, float* dsigmady, float* dsigmadz,
    float* dRdx, float* dRdy, float* dRdz,
    float* chi, float* Jx, float* Jy, float* Jz, float* qchar,
    float* dxx, float* dxy, float* dxz, float* dyy, float* dyz, float* dzz,
    float* Lap, float* betax, float* betay, float* betaz, float* trK,
    float* Ex, float* Ey, float* Ez, float* Bx, float* By, float* Bz,
    float* Kpsi, float* Kphi,
    float* Ex_rhs, float* Ey_rhs, float* Ez_rhs,
    float* Bx_rhs, float* By_rhs, float* Bz_rhs,
    float* Kpsi_rhs, float* Kphi_rhs,
    float* rho, float* Sx, float* Sy, float* Sz,
    float* Sxx, float* Sxy, float* Sxz,
    float* Syy, float* Syz, float* Szz,
    int symmetry, int lev, float eps, int sst
);
#endif /* newc */

#endif /* EMPART_H */
