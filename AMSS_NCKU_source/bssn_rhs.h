
#ifndef BSSN_H
#define BSSN_H

#include <cuda_runtime_api.h>

#ifdef fortran1
#define f_compute_rhs_bssn compute_rhs_bssn
#define f_compute_rhs_bssn_ss compute_rhs_bssn_ss
#define f_compute_rhs_bssn_escalar compute_rhs_bssn_escalar
#define f_compute_rhs_bssn_escalar_ss compute_rhs_bssn_escalar_ss
#define f_compute_rhs_Z4c compute_rhs_z4c
#define f_compute_rhs_Z4cnot compute_rhs_z4cnot
#define f_compute_rhs_Z4c_ss compute_rhs_z4c_ss
#define f_compute_constraint_fr compute_constraint_fr
#endif
#ifdef fortran2
#define f_compute_rhs_bssn COMPUTE_RHS_BSSN
#define f_compute_rhs_bssn_ss COMPUTE_RHS_BSSN_SS
#define f_compute_rhs_bssn_escalar COMPUTE_RHS_BSSN_ESCALAR
#define f_compute_rhs_bssn_escalar_ss COMPUTE_RHS_BSSN_ESCALAR_SS
#define f_compute_rhs_Z4c COMPUTE_RHS_Z4C
#define f_compute_rhs_Z4cnot COMPUTE_RHS_Z4CNOT
#define f_compute_rhs_Z4c_ss COMPUTE_RHS_Z4C_SS
#define f_compute_constraint_fr COMPUTE_CONSTRAINT_FR
#endif
#ifdef fortran3
#define f_compute_rhs_bssn compute_rhs_bssn_
#define f_compute_rhs_bssn_ss compute_rhs_bssn_ss_
#define f_compute_rhs_bssn_escalar compute_rhs_bssn_escalar_
#define f_compute_rhs_bssn_escalar_ss compute_rhs_bssn_escalar_ss_
#define f_compute_rhs_Z4c compute_rhs_z4c_
#define f_compute_rhs_Z4cnot compute_rhs_z4cnot_
#define f_compute_rhs_Z4c_ss compute_rhs_z4c_ss_
#define f_compute_constraint_fr compute_constraint_fr_
#endif
extern "C"
{
        int f_compute_rhs_bssn(int *, float &, float *, float *, float *,                                                      // ex,T,X,Y,Z
                               float *, float *,                                                                                 // chi, trK
                               float *, float *, float *, float *, float *, float *,                                         // gij
                               float *, float *, float *, float *, float *, float *,                                         // Aij
                               float *, float *, float *,                                                                       // Gam
                               float *, float *, float *, float *, float *, float *, float *,                               // Gauge
                               float *, float *,                                                                                 // chi, trK
                               float *, float *, float *, float *, float *, float *,                                         // gij
                               float *, float *, float *, float *, float *, float *,                                         // Aij
                               float *, float *, float *,                                                                       // Gam
                               float *, float *, float *, float *, float *, float *, float *,                               // Gauge
                               float *, float *, float *, float *, float *, float *, float *, float *, float *, float *, // stress-energy
                               float *, float *, float *, float *, float *, float *,                                         // Christoffel
                               float *, float *, float *, float *, float *, float *,                                         // Christoffel
                               float *, float *, float *, float *, float *, float *,                                         // Christoffel
                               float *, float *, float *, float *, float *, float *,                                         // Ricci
                               float *, float *, float *, float *, float *, float *, float *,                               // constraint violation
                               int &, int &, float &, int &);
}

extern "C"
{
        int f_compute_rhs_bssn_ss(int *, float &, float *, float *, float *,                                                      // ex,T,rho,sigma,R
                                  float *, float *, float *,                                                                       // X,Y,Z
                                  float *, float *, float *,                                                                       // drhodx,drhody,drhodz
                                  float *, float *, float *,                                                                       // dsigmadx,dsigmady,dsigmadz
                                  float *, float *, float *,                                                                       // dRdx,dRdy,dRdz
                                  float *, float *, float *, float *, float *, float *,                                         // drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz
                                  float *, float *, float *, float *, float *, float *,                                         // dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz
                                  float *, float *, float *, float *, float *, float *,                                         // dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz
                                  float *, float *,                                                                                 // chi, trK
                                  float *, float *, float *, float *, float *, float *,                                         // gij
                                  float *, float *, float *, float *, float *, float *,                                         // Aij
                                  float *, float *, float *,                                                                       // Gam
                                  float *, float *, float *, float *, float *, float *, float *,                               // Gauge
                                  float *, float *,                                                                                 // chi, trK
                                  float *, float *, float *, float *, float *, float *,                                         // gij
                                  float *, float *, float *, float *, float *, float *,                                         // Aij
                                  float *, float *, float *,                                                                       // Gam
                                  float *, float *, float *, float *, float *, float *, float *,                               // Gauge
                                  float *, float *, float *, float *, float *, float *, float *, float *, float *, float *, // stress-energy
                                  float *, float *, float *, float *, float *, float *,                                         // Christoffel
                                  float *, float *, float *, float *, float *, float *,                                         // Christoffel
                                  float *, float *, float *, float *, float *, float *,                                         // Christoffel
                                  float *, float *, float *, float *, float *, float *,                                         // Ricci
                                  float *, float *, float *, float *, float *, float *, float *,                               // constraint violation
                                  int &, int &, float &, int &, int &);
}

extern "C"
{
        int f_compute_rhs_bssn_escalar(int *, float &, float *, float *, float *,                                                      // ex,T,X,Y,Z
                                       float *, float *,                                                                                 // chi, trK
                                       float *, float *, float *, float *, float *, float *,                                         // gij
                                       float *, float *, float *, float *, float *, float *,                                         // Aij
                                       float *, float *, float *,                                                                       // Gam
                                       float *, float *, float *, float *, float *, float *, float *,                               // Gauge
                                       float *, float *,                                                                                 // Sphi, Spi
                                       float *, float *,                                                                                 // chi, trK
                                       float *, float *, float *, float *, float *, float *,                                         // gij
                                       float *, float *, float *, float *, float *, float *,                                         // Aij
                                       float *, float *, float *,                                                                       // Gam
                                       float *, float *, float *, float *, float *, float *, float *,                               // Gauge
                                       float *, float *,                                                                                 // Sphi, Spi
                                       float *, float *, float *, float *, float *, float *, float *, float *, float *, float *, // stress-energy
                                       float *, float *, float *, float *, float *, float *,                                         // Christoffel
                                       float *, float *, float *, float *, float *, float *,                                         // Christoffel
                                       float *, float *, float *, float *, float *, float *,                                         // Christoffel
                                       float *, float *, float *, float *, float *, float *,                                         // Ricci
                                       float *, float *, float *, float *, float *, float *, float *,                               // constraint violation
                                       int &, int &, float &, int &);
}

extern "C"
{
        int f_compute_rhs_bssn_escalar_ss(int *, float &, float *, float *, float *,                                                      // ex,T,rho,sigma,R
                                          float *, float *, float *,                                                                       // X,Y,Z
                                          float *, float *, float *,                                                                       // drhodx,drhody,drhodz
                                          float *, float *, float *,                                                                       // dsigmadx,dsigmady,dsigmadz
                                          float *, float *, float *,                                                                       // dRdx,dRdy,dRdz
                                          float *, float *, float *, float *, float *, float *,                                         // drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz
                                          float *, float *, float *, float *, float *, float *,                                         // dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz
                                          float *, float *, float *, float *, float *, float *,                                         // dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz
                                          float *, float *,                                                                                 // chi, trK
                                          float *, float *, float *, float *, float *, float *,                                         // gij
                                          float *, float *, float *, float *, float *, float *,                                         // Aij
                                          float *, float *, float *,                                                                       // Gam
                                          float *, float *, float *, float *, float *, float *, float *,                               // Gauge
                                          float *, float *,                                                                                 // Sphi,Spi
                                          float *, float *,                                                                                 // chi, trK
                                          float *, float *, float *, float *, float *, float *,                                         // gij
                                          float *, float *, float *, float *, float *, float *,                                         // Aij
                                          float *, float *, float *,                                                                       // Gam
                                          float *, float *, float *, float *, float *, float *, float *,                               // Gauge
                                          float *, float *,                                                                                 // Sphi,Spi
                                          float *, float *, float *, float *, float *, float *, float *, float *, float *, float *, // stress-energy
                                          float *, float *, float *, float *, float *, float *,                                         // Christoffel
                                          float *, float *, float *, float *, float *, float *,                                         // Christoffel
                                          float *, float *, float *, float *, float *, float *,                                         // Christoffel
                                          float *, float *, float *, float *, float *, float *,                                         // Ricci
                                          float *, float *, float *, float *, float *, float *, float *,                               // constraint violation
                                          int &, int &, float &, int &, int &);
}

void gpu_compute_rhs_bssn_escalar_launch(
    cudaStream_t &stream, int* ex, int* pex, float T, float* X, float* Y, float* Z,
    float* chi, float* trK,
    float* dxx, float* gxy, float* gxz, float* dyy, float* gyz, float* dzz,
    float* Axx, float* Axy, float* Axz, float* Ayy, float* Ayz, float* Azz,
    float* Gamx, float* Gamy, float* Gamz, float* Lap,
    float* betax, float* betay, float* betaz,
    float* dtSfx, float* dtSfy, float* dtSfz,
    float* Sphi, float* Spi,
    float* chi_rhs, float* trK_rhs,
    float* gxx_rhs, float* gxy_rhs, float* gxz_rhs, float* gyy_rhs, float* gyz_rhs, float* gzz_rhs,
    float* Axx_rhs, float* Axy_rhs, float* Axz_rhs, float* Ayy_rhs, float* Ayz_rhs, float* Azz_rhs,
    float* Gamx_rhs, float* Gamy_rhs, float* Gamz_rhs, float* Lap_rhs,
    float* betax_rhs, float* betay_rhs, float* betaz_rhs,
    float* dtSfx_rhs, float* dtSfy_rhs, float* dtSfz_rhs,
    float* Sphi_rhs, float* Spi_rhs,
    float* rho, float* Sx, float* Sy, float* Sz,
    float* Sxx, float* Sxy, float* Sxz, float* Syy, float* Syz, float* Szz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz, float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz, float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz, float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz, float* Ryy, float* Ryz, float* Rzz,
    float* ham_Res, float* movx_Res, float* movy_Res, float* movz_Res,
    float* Gmx_Res, float* Gmy_Res, float* Gmz_Res,
    int symmetry, int lev, float eps, int co);

void gpu_compute_rhs_bssn_escalar_ss_launch(
    cudaStream_t &stream, int* ex, int* pex, float T,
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
    float* Gamx, float* Gamy, float* Gamz, float* Lap,
    float* betax, float* betay, float* betaz,
    float* dtSfx, float* dtSfy, float* dtSfz,
    float* Sphi, float* Spi,
    float* chi_rhs, float* trK_rhs,
    float* gxx_rhs, float* gxy_rhs, float* gxz_rhs, float* gyy_rhs, float* gyz_rhs, float* gzz_rhs,
    float* Axx_rhs, float* Axy_rhs, float* Axz_rhs, float* Ayy_rhs, float* Ayz_rhs, float* Azz_rhs,
    float* Gamx_rhs, float* Gamy_rhs, float* Gamz_rhs, float* Lap_rhs,
    float* betax_rhs, float* betay_rhs, float* betaz_rhs,
    float* dtSfx_rhs, float* dtSfy_rhs, float* dtSfz_rhs,
    float* Sphi_rhs, float* Spi_rhs,
    float* rho, float* Sx, float* Sy, float* Sz,
    float* Sxx, float* Sxy, float* Sxz, float* Syy, float* Syz, float* Szz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz, float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz, float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz, float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz, float* Ryy, float* Ryz, float* Rzz,
    float* ham_Res, float* movx_Res, float* movy_Res, float* movz_Res,
    float* Gmx_Res, float* Gmy_Res, float* Gmz_Res,
    int symmetry, int lev, float eps, int sst, int co);

extern "C"
{
        int f_compute_rhs_Z4c(int *, float &, float *, float *, float *,                        // ex,T,X,Y,Z
                              float *, float *,                                                   // chi, trK
                              float *, float *, float *, float *, float *, float *,           // gij
                              float *, float *, float *, float *, float *, float *,           // Aij
                              float *, float *, float *,                                         // Gam
                              float *, float *, float *, float *, float *, float *, float *, // Gauge
                              float *,                                                             // Z4
                              float *, float *,                                                   // chi, trK
                              float *, float *, float *, float *, float *, float *,           // gij
                              float *, float *, float *, float *, float *, float *,           // Aij
                              float *, float *, float *,                                         // Gam
                              float *, float *, float *, float *, float *, float *, float *, // Gauge
                              float *,                                                             // Z4
                              float *, float *, float *, float *, float *, float *, float *, float *, float *, float *,
                              float *, float *, float *, float *, float *, float *,
                              float *, float *, float *, float *, float *, float *,
                              float *, float *, float *, float *, float *, float *,
                              float *, float *, float *, float *, float *, float *,
                              float *, float *, float *, float *, float *, float *, float *,
                              int &, int &, float &, int &);
}

extern "C"
{
        int f_compute_rhs_Z4c_ss(int *, float &, float *, float *, float *,                                                      // ex,T,rho,sigma,R
                                 float *, float *, float *,                                                                       // X,Y,Z
                                 float *, float *, float *,                                                                       // drhodx,drhody,drhodz
                                 float *, float *, float *,                                                                       // dsigmadx,dsigmady,dsigmadz
                                 float *, float *, float *,                                                                       // dRdx,dRdy,dRdz
                                 float *, float *, float *, float *, float *, float *,                                         // drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz
                                 float *, float *, float *, float *, float *, float *,                                         // dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz
                                 float *, float *, float *, float *, float *, float *,                                         // dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz
                                 float *, float *,                                                                                 // chi, trK
                                 float *, float *, float *, float *, float *, float *,                                         // gij
                                 float *, float *, float *, float *, float *, float *,                                         // Aij
                                 float *, float *, float *,                                                                       // Gam
                                 float *, float *, float *, float *, float *, float *, float *,                               // Gauge
                                 float *,                                                                                           // TZ
                                 float *, float *,                                                                                 // chi, trK
                                 float *, float *, float *, float *, float *, float *,                                         // gij
                                 float *, float *, float *, float *, float *, float *,                                         // Aij
                                 float *, float *, float *,                                                                       // Gam
                                 float *, float *, float *, float *, float *, float *, float *,                               // Gauge
                                 float *,                                                                                           // TZ
                                 float *, float *, float *, float *, float *, float *, float *, float *, float *, float *, // stress-energy
                                 float *, float *, float *, float *, float *, float *,                                         // Christoffel
                                 float *, float *, float *, float *, float *, float *,                                         // Christoffel
                                 float *, float *, float *, float *, float *, float *,                                         // Christoffel
                                 float *, float *, float *, float *, float *, float *,                                         // Ricci
                                 float *, float *, float *, float *, float *, float *, float *,                               // constraint violation
                                 int &, int &, float &, int &, int &);
}

extern "C"
{
        int f_compute_rhs_Z4cnot(int *, float &, float *, float *, float *,                        // ex,T,X,Y,Z
                                 float *, float *,                                                   // chi, trK
                                 float *, float *, float *, float *, float *, float *,           // gij
                                 float *, float *, float *, float *, float *, float *,           // Aij
                                 float *, float *, float *,                                         // Gam
                                 float *, float *, float *, float *, float *, float *, float *, // Gauge
                                 float *,                                                             // Z4
                                 float *, float *,                                                   // chi, trK
                                 float *, float *, float *, float *, float *, float *,           // gij
                                 float *, float *, float *, float *, float *, float *,           // Aij
                                 float *, float *, float *,                                         // Gam
                                 float *, float *, float *, float *, float *, float *, float *, // Gauge
                                 float *,                                                             // Z4
                                 float *, float *, float *, float *, float *, float *, float *, float *, float *, float *,
                                 float *, float *, float *, float *, float *, float *,
                                 float *, float *, float *, float *, float *, float *,
                                 float *, float *, float *, float *, float *, float *,
                                 float *, float *, float *, float *, float *, float *,
                                 float *, float *, float *, float *, float *, float *, float *,
                                 int &, int &, float &, int &, float &);
}

extern "C"
{
        void f_compute_constraint_fr(int *, float *, float *, float *,                        // ex,X,Y,Z
                                     float *, float *, float *, float *,                     // chi, trK,rho,Sphi
                                     float *, float *, float *, float *, float *, float *, // gij
                                     float *, float *, float *, float *, float *, float *, // Aij
                                     float *, float *, float *, float *, float *, float *, // Rij
                                     float *, float *, float *, float *, float *, float *, // Sij
                                     float *);
} // FR_cons

void gpu_compute_rhs_bssn_launch(
    cudaStream_t &stream, int* ex, int* pex, float T, float* X, float* Y, float* Z,
    float* chi, float* trK,
    float* dxx, float* gxy, float* gxz, float* dyy, float* gyz, float* dzz,
    float* Axx, float* Axy, float* Axz, float* Ayy, float* Ayz, float* Azz,
    float* Gamx, float* Gamy, float* Gamz, float* Lap,
    float* betax, float* betay, float* betaz,
    float* dtSfx, float* dtSfy, float* dtSfz,
    float* chi_rhs, float* trK_rhs,
    float* gxx_rhs, float* gxy_rhs, float* gxz_rhs, float* gyy_rhs, float* gyz_rhs, float* gzz_rhs,
    float* Axx_rhs, float* Axy_rhs, float* Axz_rhs, float* Ayy_rhs, float* Ayz_rhs, float* Azz_rhs,
    float* Gamx_rhs, float* Gamy_rhs, float* Gamz_rhs, float* Lap_rhs,
    float* betax_rhs, float* betay_rhs, float* betaz_rhs,
    float* dtSfx_rhs, float* dtSfy_rhs, float* dtSfz_rhs,
    float* rho, float* Sx, float* Sy, float* Sz,
    float* Sxx, float* Sxy, float* Sxz, float* Syy, float* Syz, float* Szz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz, float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz, float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz, float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz, float* Ryy, float* Ryz, float* Rzz,
    float* ham_Res, float* movx_Res, float* movy_Res, float* movz_Res,
    float* Gmx_Res, float* Gmy_Res, float* Gmz_Res,
    int symmetry, int lev, float eps, int co
);

void gpu_compute_rhs_bssn_ss_launch(
    cudaStream_t &stream, int* ex, int* pex, float T,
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
    float* Gamx, float* Gamy, float* Gamz, float* Lap,
    float* betax, float* betay, float* betaz,
    float* dtSfx, float* dtSfy, float* dtSfz,
    float* chi_rhs, float* trK_rhs,
    float* gxx_rhs, float* gxy_rhs, float* gxz_rhs, float* gyy_rhs, float* gyz_rhs, float* gzz_rhs,
    float* Axx_rhs, float* Axy_rhs, float* Axz_rhs, float* Ayy_rhs, float* Ayz_rhs, float* Azz_rhs,
    float* Gamx_rhs, float* Gamy_rhs, float* Gamz_rhs, float* Lap_rhs,
    float* betax_rhs, float* betay_rhs, float* betaz_rhs,
    float* dtSfx_rhs, float* dtSfy_rhs, float* dtSfz_rhs,
    float* rho, float* Sx, float* Sy, float* Sz,
    float* Sxx, float* Sxy, float* Sxz, float* Syy, float* Syz, float* Szz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz, float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz, float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz, float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz, float* Ryy, float* Ryz, float* Rzz,
    float* ham_Res, float* movx_Res, float* movy_Res, float* movz_Res,
    float* Gmx_Res, float* Gmy_Res, float* Gmz_Res,
    int symmetry, int lev, float eps, int co, int sst
);

void gpu_ricci_only_launch(
    cudaStream_t &stream, int* ex, int* pex, float T, float* X, float* Y, float* Z,
    float* chi, float* trK,
    float* dxx, float* gxy, float* gxz, float* dyy, float* gyz, float* dzz,
    float* Axx, float* Axy, float* Axz, float* Ayy, float* Ayz, float* Azz,
    float* Gamx, float* Gamy, float* Gamz, float* Lap,
    float* betax, float* betay, float* betaz,
    float* dtSfx, float* dtSfy, float* dtSfz,
    float* chi_rhs, float* trK_rhs,
    float* gxx_rhs, float* gxy_rhs, float* gxz_rhs, float* gyy_rhs, float* gyz_rhs, float* gzz_rhs,
    float* Axx_rhs, float* Axy_rhs, float* Axz_rhs, float* Ayy_rhs, float* Ayz_rhs, float* Azz_rhs,
    float* Gamx_rhs, float* Gamy_rhs, float* Gamz_rhs, float* Lap_rhs,
    float* betax_rhs, float* betay_rhs, float* betaz_rhs,
    float* dtSfx_rhs, float* dtSfy_rhs, float* dtSfz_rhs,
    float* rho, float* Sx, float* Sy, float* Sz,
    float* Sxx, float* Sxy, float* Sxz, float* Syy, float* Syz, float* Szz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz, float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz, float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz, float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz, float* Ryy, float* Ryz, float* Rzz,
    float* ham_Res, float* movx_Res, float* movy_Res, float* movz_Res,
    float* Gmx_Res, float* Gmy_Res, float* Gmz_Res,
    int symmetry, int lev, float eps, int co
);

void gpu_rhs_rest_launch(
    cudaStream_t &stream, int* ex, int* pex, float T, float* X, float* Y, float* Z,
    float* chi, float* trK,
    float* dxx, float* gxy, float* gxz, float* dyy, float* gyz, float* dzz,
    float* Axx, float* Axy, float* Axz, float* Ayy, float* Ayz, float* Azz,
    float* Gamx, float* Gamy, float* Gamz, float* Lap,
    float* betax, float* betay, float* betaz,
    float* dtSfx, float* dtSfy, float* dtSfz,
    float* chi_rhs, float* trK_rhs,
    float* gxx_rhs, float* gxy_rhs, float* gxz_rhs, float* gyy_rhs, float* gyz_rhs, float* gzz_rhs,
    float* Axx_rhs, float* Axy_rhs, float* Axz_rhs, float* Ayy_rhs, float* Ayz_rhs, float* Azz_rhs,
    float* Gamx_rhs, float* Gamy_rhs, float* Gamz_rhs, float* Lap_rhs,
    float* betax_rhs, float* betay_rhs, float* betaz_rhs,
    float* dtSfx_rhs, float* dtSfy_rhs, float* dtSfz_rhs,
    float* rho, float* Sx, float* Sy, float* Sz,
    float* Sxx, float* Sxy, float* Sxz, float* Syy, float* Syz, float* Szz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz, float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz, float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz, float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz, float* Ryy, float* Ryz, float* Rzz,
    float* ham_Res, float* movx_Res, float* movy_Res, float* movz_Res,
    float* Gmx_Res, float* Gmy_Res, float* Gmz_Res,
    int symmetry, int lev, float eps, int co
);

void gpu_compute_constraints_only_launch(
    cudaStream_t &stream, int* ex, int* pex, float T, float* X, float* Y, float* Z,
    float* chi, float* trK,
    float* dxx, float* gxy, float* gxz, float* dyy, float* gyz, float* dzz,
    float* Axx, float* Axy, float* Axz, float* Ayy, float* Ayz, float* Azz,
    float* Gamx, float* Gamy, float* Gamz, float* Lap,
    float* betax, float* betay, float* betaz,
    float* dtSfx, float* dtSfy, float* dtSfz,
    float* chi_rhs, float* trK_rhs,
    float* gxx_rhs, float* gxy_rhs, float* gxz_rhs, float* gyy_rhs, float* gyz_rhs, float* gzz_rhs,
    float* Axx_rhs, float* Axy_rhs, float* Axz_rhs, float* Ayy_rhs, float* Ayz_rhs, float* Azz_rhs,
    float* Gamx_rhs, float* Gamy_rhs, float* Gamz_rhs, float* Lap_rhs,
    float* betax_rhs, float* betay_rhs, float* betaz_rhs,
    float* dtSfx_rhs, float* dtSfy_rhs, float* dtSfz_rhs,
    float* rho, float* Sx, float* Sy, float* Sz,
    float* Sxx, float* Sxy, float* Sxz, float* Syy, float* Syz, float* Szz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz, float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz, float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz, float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz, float* Ryy, float* Ryz, float* Rzz,
    float* ham_Res, float* movx_Res, float* movy_Res, float* movz_Res,
    float* Gmx_Res, float* Gmy_Res, float* Gmz_Res,
    int symmetry, int lev, float eps, int co
);

#endif /* BSSN_H */
