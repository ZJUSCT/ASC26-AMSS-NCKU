#ifndef POINT_DIFF_NEW_SH_GPU_CUH
#define POINT_DIFF_NEW_SH_GPU_CUH

#include "diff_new_sh_gpu.cuh"
#include "macrodef.fh"

// ============================================================
// Single-direction first derivative wrappers (templated on GW)
// ============================================================

template<int GW>
__device__ __forceinline__ void d_point_fdx_sh_gw(
    const int ex[3], const int pex[3], const double* f,
    double* fx,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    double unused1, unused2;
    d_fderivs_sh_point_gw<GW>(ex, pex, f, fx, &unused1, &unused2,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

template<int GW>
__device__ __forceinline__ void d_point_fdy_sh_gw(
    const int ex[3], const int pex[3], const double* f,
    double* fy,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    double unused1, unused2;
    d_fderivs_sh_point_gw<GW>(ex, pex, f, &unused1, fy, &unused2,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

template<int GW>
__device__ __forceinline__ void d_point_fdz_sh_gw(
    const int ex[3], const int pex[3], const double* f,
    double* fz,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    double unused1, unused2;
    d_fderivs_sh_point_gw<GW>(ex, pex, f, &unused1, &unused2, fz,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

// ============================================================
// Single-direction second derivative wrappers (templated on GW)
// ============================================================

template<int GW>
__device__ __forceinline__ void d_point_fddxx_sh_gw(
    const int ex[3], const int pex[3], const double* f,
    double* fxx,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    double u1, u2, u3, u4, u5;
    d_fdderivs_sh_point_gw<GW>(ex, pex, f, fxx, &u1, &u2, &u3, &u4, &u5,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

template<int GW>
__device__ __forceinline__ void d_point_fddyy_sh_gw(
    const int ex[3], const int pex[3], const double* f,
    double* fyy,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    double u1, u2, u3, u4, u5;
    d_fdderivs_sh_point_gw<GW>(ex, pex, f, &u1, &u2, &u3, fyy, &u4, &u5,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

template<int GW>
__device__ __forceinline__ void d_point_fddzz_sh_gw(
    const int ex[3], const int pex[3], const double* f,
    double* fzz,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    double u1, u2, u3, u4, u5;
    d_fdderivs_sh_point_gw<GW>(ex, pex, f, &u1, &u2, &u3, &u4, &u5, fzz,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

template<int GW>
__device__ __forceinline__ void d_point_fddxy_sh_gw(
    const int ex[3], const int pex[3], const double* f,
    double* fxy,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    double u1, u2, u3, u4, u5;
    d_fdderivs_sh_point_gw<GW>(ex, pex, f, &u1, fxy, &u2, &u3, &u4, &u5,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

template<int GW>
__device__ __forceinline__ void d_point_fddxz_sh_gw(
    const int ex[3], const int pex[3], const double* f,
    double* fxz,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    double u1, u2, u3, u4, u5;
    d_fdderivs_sh_point_gw<GW>(ex, pex, f, &u1, &u2, fxz, &u3, &u4, &u5,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

template<int GW>
__device__ __forceinline__ void d_point_fddyz_sh_gw(
    const int ex[3], const int pex[3], const double* f,
    double* fyz,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    double u1, u2, u3, u4, u5;
    d_fdderivs_sh_point_gw<GW>(ex, pex, f, &u1, &u2, &u3, &u4, fyz, &u5,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

// ============================================================
// Non-templated convenience wrappers for single-direction
// ============================================================

__device__ __forceinline__ void d_point_fdx_sh(
    const int ex[3], const int pex[3], const double* f,
    double* fx,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    d_point_fdx_sh_gw<ghost_width>(ex, pex, f, fx,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

__device__ __forceinline__ void d_point_fdy_sh(
    const int ex[3], const int pex[3], const double* f,
    double* fy,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    d_point_fdy_sh_gw<ghost_width>(ex, pex, f, fy,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

__device__ __forceinline__ void d_point_fdz_sh(
    const int ex[3], const int pex[3], const double* f,
    double* fz,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    d_point_fdz_sh_gw<ghost_width>(ex, pex, f, fz,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

__device__ __forceinline__ void d_point_fddxx_sh(
    const int ex[3], const int pex[3], const double* f,
    double* fxx,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    d_point_fddxx_sh_gw<ghost_width>(ex, pex, f, fxx,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

__device__ __forceinline__ void d_point_fddyy_sh(
    const int ex[3], const int pex[3], const double* f,
    double* fyy,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    d_point_fddyy_sh_gw<ghost_width>(ex, pex, f, fyy,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

__device__ __forceinline__ void d_point_fddzz_sh(
    const int ex[3], const int pex[3], const double* f,
    double* fzz,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    d_point_fddzz_sh_gw<ghost_width>(ex, pex, f, fzz,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

__device__ __forceinline__ void d_point_fddxy_sh(
    const int ex[3], const int pex[3], const double* f,
    double* fxy,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    d_point_fddxy_sh_gw<ghost_width>(ex, pex, f, fxy,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

__device__ __forceinline__ void d_point_fddxz_sh(
    const int ex[3], const int pex[3], const double* f,
    double* fxz,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    d_point_fddxz_sh_gw<ghost_width>(ex, pex, f, fxz,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

__device__ __forceinline__ void d_point_fddyz_sh(
    const int ex[3], const int pex[3], const double* f,
    double* fyz,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    int i, int j, int k)
{
    d_point_fddyz_sh_gw<ghost_width>(ex, pex, f, fyz,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);
}

// ============================================================
// Coordinate-transformed first derivatives (templated on GW)
// ============================================================

template<int GW>
__device__ __forceinline__ void d_point_fderivs_shc_gw(
    const int ex[3], const int pex[3], const double* f,
    double* fx, double* fy, double* fz,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    const double* drhodx,  const double* drhody,  const double* drhodz,
    const double* dsigmadx, const double* dsigmady, const double* dsigmadz,
    const double* dRdx,    const double* dRdy,    const double* dRdz,
    int i, int j, int k)
{
    double gx, gy, gz;
    d_fderivs_sh_point_gw<GW>(ex, pex, f, &gx, &gy, &gz,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);

    int idx = (k * pex[1] + j) * pex[0] + i;

    *fx = dRdx[idx]*gz + drhodx[idx]*gx + dsigmadx[idx]*gy;
    *fy = dRdy[idx]*gz + drhody[idx]*gx + dsigmady[idx]*gy;
    *fz = dRdz[idx]*gz + drhodz[idx]*gx + dsigmadz[idx]*gy;
}

// ============================================================
// Coordinate-transformed second derivatives (templated on GW)
// ============================================================

template<int GW>
__device__ __forceinline__ void d_point_fdderivs_shc_gw(
    const int ex[3], const int pex[3], const double* f,
    double* fxx, double* fxy, double* fxz,
    double* fyy, double* fyz, double* fzz,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    const double* drhodx,  const double* drhody,  const double* drhodz,
    const double* dsigmadx, const double* dsigmady, const double* dsigmadz,
    const double* dRdx,    const double* dRdy,    const double* dRdz,
    const double* drhodxx, const double* drhodxy, const double* drhodxz,
    const double* drhodyy, const double* drhodyz, const double* drhodzz,
    const double* dsigmadxx, const double* dsigmadxy, const double* dsigmadxz,
    const double* dsigmadyy, const double* dsigmadyz, const double* dsigmadzz,
    const double* dRdxx,   const double* dRdxy,   const double* dRdxz,
    const double* dRdyy,   const double* dRdyz,   const double* dRdzz,
    int i, int j, int k)
{
    double gx, gy, gz;
    d_fderivs_sh_point_gw<GW>(ex, pex, f, &gx, &gy, &gz,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);

    double gxx, gxy, gxz, gyy, gyz, gzz;
    d_fdderivs_sh_point_gw<GW>(ex, pex, f, &gxx, &gxy, &gxz, &gyy, &gyz, &gzz,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst, i, j, k);

    int idx = (k * pex[1] + j) * pex[0] + i;

    *fxx = dRdxx[idx]*gz + drhodxx[idx]*gx + dsigmadxx[idx]*gy
         + dRdx[idx]*dRdx[idx]*gzz + drhodx[idx]*drhodx[idx]*gxx + dsigmadx[idx]*dsigmadx[idx]*gyy
         + 2.0*(dRdx[idx]*drhodx[idx]*gxz + dRdx[idx]*dsigmadx[idx]*gyz + drhodx[idx]*dsigmadx[idx]*gxy);

    *fyy = dRdyy[idx]*gz + drhodyy[idx]*gx + dsigmadyy[idx]*gy
         + dRdy[idx]*dRdy[idx]*gzz + drhody[idx]*drhody[idx]*gxx + dsigmady[idx]*dsigmady[idx]*gyy
         + 2.0*(dRdy[idx]*drhody[idx]*gxz + dRdy[idx]*dsigmady[idx]*gyz + drhody[idx]*dsigmady[idx]*gxy);

    *fzz = dRdzz[idx]*gz + drhodzz[idx]*gx + dsigmadzz[idx]*gy
         + dRdz[idx]*dRdz[idx]*gzz + drhodz[idx]*drhodz[idx]*gxx + dsigmadz[idx]*dsigmadz[idx]*gyy
         + 2.0*(dRdz[idx]*drhodz[idx]*gxz + dRdz[idx]*dsigmadz[idx]*gyz + drhodz[idx]*dsigmadz[idx]*gxy);

    *fxy = dRdxy[idx]*gz + drhodxy[idx]*gx + dsigmadxy[idx]*gy
         + dRdx[idx]*drhody[idx]*gxz + dRdx[idx]*dsigmady[idx]*gyz + drhodx[idx]*dsigmady[idx]*gxy
         + dRdy[idx]*drhodx[idx]*gxz + dRdy[idx]*dsigmadx[idx]*gyz + drhody[idx]*dsigmadx[idx]*gxy
         + dRdx[idx]*dRdy[idx]*gzz + drhodx[idx]*drhody[idx]*gxx + dsigmadx[idx]*dsigmady[idx]*gyy;

    *fxz = dRdxz[idx]*gz + drhodxz[idx]*gx + dsigmadxz[idx]*gy
         + dRdx[idx]*drhodz[idx]*gxz + dRdx[idx]*dsigmadz[idx]*gyz + drhodx[idx]*dsigmadz[idx]*gxy
         + dRdz[idx]*drhodx[idx]*gxz + dRdz[idx]*dsigmadx[idx]*gyz + drhodz[idx]*dsigmadx[idx]*gxy
         + dRdx[idx]*dRdz[idx]*gzz + drhodx[idx]*drhodz[idx]*gxx + dsigmadx[idx]*dsigmadz[idx]*gyy;

    *fyz = dRdyz[idx]*gz + drhodyz[idx]*gx + dsigmadyz[idx]*gy
         + dRdz[idx]*drhody[idx]*gxz + dRdz[idx]*dsigmady[idx]*gyz + drhodz[idx]*dsigmady[idx]*gxy
         + dRdy[idx]*drhodz[idx]*gxz + dRdy[idx]*dsigmadz[idx]*gyz + drhody[idx]*dsigmadz[idx]*gxy
         + dRdz[idx]*dRdy[idx]*gzz + drhodz[idx]*drhody[idx]*gxx + dsigmadz[idx]*dsigmady[idx]*gyy;
}

// ============================================================
// Non-templated convenience wrappers for coordinate-transformed
// ============================================================

__device__ __forceinline__ void d_point_fderivs_shc(
    const int ex[3], const int pex[3], const double* f,
    double* fx, double* fy, double* fz,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    const double* drhodx,  const double* drhody,  const double* drhodz,
    const double* dsigmadx, const double* dsigmady, const double* dsigmadz,
    const double* dRdx,    const double* dRdy,    const double* dRdz,
    int i, int j, int k)
{
    d_point_fderivs_shc_gw<ghost_width>(ex, pex, f, fx, fy, fz,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);
}

__device__ __forceinline__ void d_point_fdderivs_shc(
    const int ex[3], const int pex[3], const double* f,
    double* fxx, double* fxy, double* fxz,
    double* fyy, double* fyz, double* fzz,
    const double* X, const double* Y, const double* Z,
    double SYM1, double SYM2, double SYM3,
    int symmetry, int onoff, int sst,
    const double* drhodx,  const double* drhody,  const double* drhodz,
    const double* dsigmadx, const double* dsigmady, const double* dsigmadz,
    const double* dRdx,    const double* dRdy,    const double* dRdz,
    const double* drhodxx, const double* drhodxy, const double* drhodxz,
    const double* drhodyy, const double* drhodyz, const double* drhodzz,
    const double* dsigmadxx, const double* dsigmadxy, const double* dsigmadxz,
    const double* dsigmadyy, const double* dsigmadyz, const double* dsigmadzz,
    const double* dRdxx,   const double* dRdxy,   const double* dRdxz,
    const double* dRdyy,   const double* dRdyz,   const double* dRdzz,
    int i, int j, int k)
{
    d_point_fdderivs_shc_gw<ghost_width>(ex, pex, f, fxx, fxy, fxz, fyy, fyz, fzz,
        X, Y, Z, SYM1, SYM2, SYM3, symmetry, onoff, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        drhodxx, drhodxy, drhodxz, drhodyy, drhodyz, drhodzz,
        dsigmadxx, dsigmadxy, dsigmadxz, dsigmadyy, dsigmadyz, dsigmadzz,
        dRdxx, dRdxy, dRdxz, dRdyy, dRdyz, dRdzz,
        i, j, k);
}

#endif // POINT_DIFF_NEW_SH_GPU_CUH
