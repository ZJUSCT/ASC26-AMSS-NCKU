
#ifndef RICCI_GAMMA_H
#define RICCI_GAMMA_H

#ifdef fortran1
#define f_ricci_gamma ricci_gamma
#define f_ricci_gamma_ss ricci_gamma_ss
#endif
#ifdef fortran2
#define f_ricci_gamma RICCI_GAMMA
#define f_ricci_gamma_ss RICCI_GAMMA_SS
#endif
#ifdef fortran3
#define f_ricci_gamma ricci_gamma_
#define f_ricci_gamma_ss ricci_gamma_ss_
#endif
extern "C"
{
        void f_ricci_gamma(int *, float *, float *, float *,
                           float *,
                           float *, float *, float *, float *, float *, float *,
                           float *, float *, float *,
                           float *, float *, float *, float *, float *, float *,
                           float *, float *, float *, float *, float *, float *,
                           float *, float *, float *, float *, float *, float *,
                           float *, float *, float *, float *, float *, float *,
                           int &);
}

extern "C"
{
        void f_ricci_gamma_ss(int *, float *, float *, float *, float *, float *, float *,
                              float *, float *, float *,
                              float *, float *, float *,
                              float *, float *, float *,
                              float *, float *, float *, float *, float *, float *,
                              float *, float *, float *, float *, float *, float *,
                              float *, float *, float *, float *, float *, float *,
                              float *,
                              float *, float *, float *, float *, float *, float *,
                              float *, float *, float *,
                              float *, float *, float *, float *, float *, float *,
                              float *, float *, float *, float *, float *, float *,
                              float *, float *, float *, float *, float *, float *,
                              float *, float *, float *, float *, float *, float *,
                              int &, int &, int &);
}
#include "macrodef.h"
#ifdef USE_GPU
void gpu_ricci_gamma_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_chi,
    const float* d_dxx, const float* d_gxy, const float* d_gxz,
    const float* d_dyy, const float* d_gyz, const float* d_dzz,
    const float* d_Gamx, const float* d_Gamy, const float* d_Gamz,
    float* d_Gamxxx, float* d_Gamxxy, float* d_Gamxxz,
    float* d_Gamxyy, float* d_Gamxyz, float* d_Gamxzz,
    float* d_Gamyxx, float* d_Gamyxy, float* d_Gamyxz,
    float* d_Gamyyy, float* d_Gamyyz, float* d_Gamyzz,
    float* d_Gamzxx, float* d_Gamzxy, float* d_Gamzxz,
    float* d_Gamzyy, float* d_Gamzyz, float* d_Gamzzz,
    float* d_Rxx, float* d_Rxy, float* d_Rxz,
    float* d_Ryy, float* d_Ryz, float* d_Rzz,
    int symmetry
);

void gpu_ricci_gamma_ss_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_chi,
    const float* d_dxx, const float* d_gxy, const float* d_gxz,
    const float* d_dyy, const float* d_gyz, const float* d_dzz,
    const float* d_Gamx, const float* d_Gamy, const float* d_Gamz,
    float* d_Gamxxx, float* d_Gamxxy, float* d_Gamxxz,
    float* d_Gamxyy, float* d_Gamxyz, float* d_Gamxzz,
    float* d_Gamyxx, float* d_Gamyxy, float* d_Gamyxz,
    float* d_Gamyyy, float* d_Gamyyz, float* d_Gamyzz,
    float* d_Gamzxx, float* d_Gamzxy, float* d_Gamzxz,
    float* d_Gamzyy, float* d_Gamzyz, float* d_Gamzzz,
    float* d_Rxx, float* d_Rxy, float* d_Rxz,
    float* d_Ryy, float* d_Ryz, float* d_Rzz,
    int symmetry, int sst
);
#endif /* USE_GPU */

#endif /* RICCI_GAMMA_H */
