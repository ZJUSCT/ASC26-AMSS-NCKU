#ifndef Z4C_RHS_H
#define Z4C_RHS_H

#include <cuda_runtime_api.h>

void gpu_compute_rhs_z4c_launch(
    cudaStream_t &stream, int* ex, int* pex, float T, float* X, float* Y, float* Z,
    float* chi, float* trK,
    float* dxx, float* gxy, float* gxz, float* dyy, float* gyz, float* dzz,
    float* Axx, float* Axy, float* Axz, float* Ayy, float* Ayz, float* Azz,
    float* Gamx, float* Gamy, float* Gamz, float* Lap,
    float* betax, float* betay, float* betaz,
    float* dtSfx, float* dtSfy, float* dtSfz, float* TZ,
    float* chi_rhs, float* trK_rhs,
    float* gxx_rhs, float* gxy_rhs, float* gxz_rhs, float* gyy_rhs, float* gyz_rhs, float* gzz_rhs,
    float* Axx_rhs, float* Axy_rhs, float* Axz_rhs, float* Ayy_rhs, float* Ayz_rhs, float* Azz_rhs,
    float* Gamx_rhs, float* Gamy_rhs, float* Gamz_rhs, float* Lap_rhs,
    float* betax_rhs, float* betay_rhs, float* betaz_rhs,
    float* dtSfx_rhs, float* dtSfy_rhs, float* dtSfz_rhs, float* TZ_rhs,
    float* rho, float* Sx, float* Sy, float* Sz,
    float* Sxx, float* Sxy, float* Sxz, float* Syy, float* Syz, float* Szz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz, float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz, float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz, float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz, float* Ryy, float* Ryz, float* Rzz,
    float* Hcon, float* Mxcon, float* Mycon, float* Mzcon,
    float* Gmxcon, float* Gmycon, float* Gmzcon,
    int symmetry, int lev, float eps, int co
);

// Shell-coordinate Z4c RHS GPU launch (Issue #20)
void gpu_compute_rhs_z4c_ss_launch(
    cudaStream_t &stream, int* ex, int* pex, float T,
    float* crho, float* sigma, float* R,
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
    float* Gamx, float* Gamy, float* Gamz, float* Lap,
    float* betax, float* betay, float* betaz,
    float* dtSfx, float* dtSfy, float* dtSfz, float* TZ,
    float* chi_rhs, float* trK_rhs,
    float* gxx_rhs, float* gxy_rhs, float* gxz_rhs, float* gyy_rhs, float* gyz_rhs, float* gzz_rhs,
    float* Axx_rhs, float* Axy_rhs, float* Axz_rhs, float* Ayy_rhs, float* Ayz_rhs, float* Azz_rhs,
    float* Gamx_rhs, float* Gamy_rhs, float* Gamz_rhs, float* Lap_rhs,
    float* betax_rhs, float* betay_rhs, float* betaz_rhs,
    float* dtSfx_rhs, float* dtSfy_rhs, float* dtSfz_rhs, float* TZ_rhs,
    float* rho, float* Sx, float* Sy, float* Sz,
    float* Sxx, float* Sxy, float* Sxz, float* Syy, float* Syz, float* Szz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz, float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz, float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz, float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz, float* Ryy, float* Ryz, float* Rzz,
    float* Hcon, float* Mxcon, float* Mycon, float* Mzcon,
    float* Gmxcon, float* Gmycon, float* Gmzcon,
    int symmetry, int lev, float eps, int sst, int co
);

void gpu_compute_rhs_z4cnot_launch(
    cudaStream_t &stream, int* ex, int* pex, float T, float* X, float* Y, float* Z,
    float* chi, float* trK,
    float* dxx, float* gxy, float* gxz, float* dyy, float* gyz, float* dzz,
    float* Axx, float* Axy, float* Axz, float* Ayy, float* Ayz, float* Azz,
    float* Gamx, float* Gamy, float* Gamz, float* Lap,
    float* betax, float* betay, float* betaz,
    float* dtSfx, float* dtSfy, float* dtSfz, float* TZ,
    float* chi_rhs, float* trK_rhs,
    float* gxx_rhs, float* gxy_rhs, float* gxz_rhs, float* gyy_rhs, float* gyz_rhs, float* gzz_rhs,
    float* Axx_rhs, float* Axy_rhs, float* Axz_rhs, float* Ayy_rhs, float* Ayz_rhs, float* Azz_rhs,
    float* Gamx_rhs, float* Gamy_rhs, float* Gamz_rhs, float* Lap_rhs,
    float* betax_rhs, float* betay_rhs, float* betaz_rhs,
    float* dtSfx_rhs, float* dtSfy_rhs, float* dtSfz_rhs, float* TZ_rhs,
    float* rho, float* Sx, float* Sy, float* Sz,
    float* Sxx, float* Sxy, float* Sxz, float* Syy, float* Syz, float* Szz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz, float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz, float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz, float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz, float* Ryy, float* Ryz, float* Rzz,
    float* Hcon, float* Mxcon, float* Mycon, float* Mzcon,
    float* Gmxcon, float* Gmycon, float* Gmzcon,
    int symmetry, int lev, float eps, int co, float chitiny = 0.0
);

#endif /* Z4C_RHS_H */
