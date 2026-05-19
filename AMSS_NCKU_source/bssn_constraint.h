#ifndef BSSN_CONSTRAINT_H
#define BSSN_CONSTRAINT_H

#include <cuda_runtime.h>

void gpu_constraint_bssn_launch(
    cudaStream_t stream, int ex[3], int pex[3], float* X, float* Y, float* Z,
    float* chi, float* trK,
    float* dxx, float* gxy, float* gxz, float* dyy, float* gyz, float* dzz,
    float* Axx, float* Axy, float* Axz, float* Ayy, float* Ayz, float* Azz,
    float* Gmx, float* Gmy, float* Gmz,
    float* Lap, float* Sfx, float* Sfy, float* Sfz,
    float* rho, float* Sx, float* Sy, float* Sz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz,
    float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz,
    float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz,
    float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz, float* Ryy, float* Ryz, float* Rzz,
    float* ham_Res, float* movx_Res, float* movy_Res, float* movz_Res,
    float* Gmx_Res, float* Gmy_Res, float* Gmz_Res,
    int symmetry);

void gpu_constraint_bssn_ss_launch(
    cudaStream_t stream, int ex[3], int pex[3],
    float* crho, float* sigma, float* R,
    float* X, float* Y, float* Z,
    float* drhodx, float* drhody, float* drhodz,
    float* dsigmadx, float* dsigmady, float* dsigmadz,
    float* dRdx, float* dRdy, float* dRdz,
    float* drhodxx, float* drhodxy, float* drhodxz,
    float* drhodyy, float* drhodyz, float* drhodzz,
    float* dsigmadxx, float* dsigmadxy, float* dsigmadxz,
    float* dsigmadyy, float* dsigmadyz, float* dsigmadzz,
    float* dRdxx, float* dRdxy, float* dRdxz,
    float* dRdyy, float* dRdyz, float* dRdzz,
    float* chi, float* trK,
    float* dxx, float* gxy, float* gxz, float* dyy, float* gyz, float* dzz,
    float* Axx, float* Axy, float* Axz, float* Ayy, float* Ayz, float* Azz,
    float* Gmx, float* Gmy, float* Gmz,
    float* Lap, float* Sfx, float* Sfy, float* Sfz,
    float* rho, float* Sx, float* Sy, float* Sz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz,
    float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz,
    float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz,
    float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz, float* Ryy, float* Ryz, float* Rzz,
    float* ham_Res, float* movx_Res, float* movy_Res, float* movz_Res,
    float* Gmx_Res, float* Gmy_Res, float* Gmz_Res,
    int symmetry, int lev, int sst);

#endif
