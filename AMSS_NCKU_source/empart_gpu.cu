#include "empart.h"
#include "diff_new_gpu.cuh"
#include "point_diff_new_sh_gpu.cuh"
#include "lopsidediff_gpu.cuh"
#include "kodiss_gpu.cuh"
#include "kodiss_sh_gpu.cuh"
#include "gpu_manager.h"
#include "macrodef.fh"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>

#ifndef IDX3D_PAD
#define IDX3D_PAD(i, j, k, pnx, pny) ((i) + (pnx) * ((j) + (pny) * (k)))
#endif

namespace {
    constexpr float SYM  =  1.0;
    constexpr float ANTI = -1.0;
    constexpr float ONE  =  1.0;
    constexpr float TWO  =  2.0;
    constexpr float FOUR =  4.0;
    constexpr float F3o2 =  1.5;
    constexpr float KAPPA = 1.0;
    constexpr int ONOFF = 0;
}

// ============================================================================
// Cartesian kernel: compute_rhs_empart per-point
// ============================================================================
template<int GW>
__launch_bounds__(256, 2)
__global__ void empart_rhs_kernel(
    const int ex0, const int ex1, const int ex2,
    const int pex0, const int pex1, const int pex2,
    const int symmetry, const int lev,
    const float eps,
    const float* __restrict__ X,
    const float* __restrict__ Y,
    const float* __restrict__ Z,
    const float* __restrict__ chi,
    const float* __restrict__ Jx,
    const float* __restrict__ Jy,
    const float* __restrict__ Jz,
    const float* __restrict__ qchar,
    const float* __restrict__ dxx,
    const float* __restrict__ dxy,
    const float* __restrict__ dxz,
    const float* __restrict__ dyy,
    const float* __restrict__ dyz,
    const float* __restrict__ dzz,
    const float* __restrict__ Lap,
    const float* __restrict__ betax,
    const float* __restrict__ betay,
    const float* __restrict__ betaz,
    const float* __restrict__ trK,
    const float* __restrict__ Ex,
    const float* __restrict__ Ey,
    const float* __restrict__ Ez,
    const float* __restrict__ Bx,
    const float* __restrict__ By,
    const float* __restrict__ Bz,
    const float* __restrict__ Kpsi,
    const float* __restrict__ Kphi,
    float* __restrict__ Ex_rhs,
    float* __restrict__ Ey_rhs,
    float* __restrict__ Ez_rhs,
    float* __restrict__ Bx_rhs,
    float* __restrict__ By_rhs,
    float* __restrict__ Bz_rhs,
    float* __restrict__ Kpsi_rhs,
    float* __restrict__ Kphi_rhs,
    float* __restrict__ rho,
    float* __restrict__ Sx,
    float* __restrict__ Sy,
    float* __restrict__ Sz,
    float* __restrict__ Sxx,
    float* __restrict__ Sxy,
    float* __restrict__ Sxz,
    float* __restrict__ Syy,
    float* __restrict__ Syz,
    float* __restrict__ Szz
) {
    // ---- Thread index ----
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;

    // ---- ex/pex as arrays for derivative function calls ----
    const int ex[3]  = {ex0, ex1, ex2};
    const int pex[3] = {pex0, pex1, pex2};

    const int imax = ex0 - 1;
    const int jmax = ex1 - 1;
    const int kmax = ex2 - 1;

    if (i >= imax || j >= jmax || k >= kmax) return;

    const int idx = IDX3D_PAD(i, j, k, pex0, pex1);

    // ---- Constants ----
    constexpr float PI = CUDART_PI;
    constexpr float FOUR_PI = 4.0 * CUDART_PI;
    constexpr float EIT = 8.0;

    // ---- Load local field values ----
    const float val_chi  = chi[idx];
    const float val_Jx   = Jx[idx];
    const float val_Jy   = Jy[idx];
    const float val_Jz   = Jz[idx];
    const float val_qchar = qchar[idx];

    const float val_dxx = dxx[idx];
    const float val_dxy = dxy[idx];
    const float val_dxz = dxz[idx];
    const float val_dyy = dyy[idx];
    const float val_dyz = dyz[idx];
    const float val_dzz = dzz[idx];

    const float val_Lap   = Lap[idx];
    const float val_trK   = trK[idx];

    const float val_Ex = Ex[idx];
    const float val_Ey = Ey[idx];
    const float val_Ez = Ez[idx];
    const float val_Bx = Bx[idx];
    const float val_By = By[idx];
    const float val_Bz = Bz[idx];
    const float val_Kpsi = Kpsi[idx];
    const float val_Kphi = Kphi[idx];

    // ---- alpn1 and chin1 (point-wise) ----
    const float alpn1 = val_Lap + ONE;
    const float chin1 = val_chi + ONE;
    const float chi3o2 = chin1 * sqrt(chin1);
    const float inv_chin1 = 1.0 / chin1;

    // ---- Conformal metric components ----
    float gxx = val_dxx + ONE;
    float gyy = val_dyy + ONE;
    float gzz = val_dzz + ONE;
    float gxy = val_dxy;
    float gxz = val_dxz;
    float gyz = val_dyz;

    // ======================================================================
    // Stage 3: First derivatives of 19 fields
    // ======================================================================

    // --- Lapse ---
    float Lapx, Lapy, Lapz;
    d_fderivs_point_gw<GW>(ex, pex, Lap, &Lapx, &Lapy, &Lapz,
        X, Y, Z, SYM, SYM, SYM, symmetry, ONOFF, i, j, k);

    // --- Shift vector ---
    // Note: scalar betax/y/z values are not loaded here because
    // lopsided advection uses the array pointers, and the RHS
    // equations only need the shift derivatives (betaxx etc.).
    float betaxx, betaxy, betaxz;
    d_fderivs_point_gw<GW>(ex, pex, betax, &betaxx, &betaxy, &betaxz,
        X, Y, Z, ANTI, SYM, SYM, symmetry, ONOFF, i, j, k);

    float betayx, betayy, betayz;
    d_fderivs_point_gw<GW>(ex, pex, betay, &betayx, &betayy, &betayz,
        X, Y, Z, SYM, ANTI, SYM, symmetry, ONOFF, i, j, k);

    float betazx, betazy, betazz;
    d_fderivs_point_gw<GW>(ex, pex, betaz, &betazx, &betazy, &betazz,
        X, Y, Z, SYM, SYM, ANTI, symmetry, ONOFF, i, j, k);

    // --- Conformal factor ---
    float chix, chiy, chiz;
    d_fderivs_point_gw<GW>(ex, pex, chi, &chix, &chiy, &chiz,
        X, Y, Z, SYM, SYM, SYM, symmetry, ONOFF, i, j, k);

    // --- Conformal metric perturbation derivatives ---
    float gxxx, gxxy, gxxz;
    d_fderivs_point_gw<GW>(ex, pex, dxx, &gxxx, &gxxy, &gxxz,
        X, Y, Z, SYM, SYM, SYM, symmetry, ONOFF, i, j, k);

    float gxyx, gxyy, gxyz;
    d_fderivs_point_gw<GW>(ex, pex, dxy, &gxyx, &gxyy, &gxyz,
        X, Y, Z, ANTI, ANTI, SYM, symmetry, ONOFF, i, j, k);

    float gxzx, gxzy, gxzz;
    d_fderivs_point_gw<GW>(ex, pex, dxz, &gxzx, &gxzy, &gxzz,
        X, Y, Z, ANTI, SYM, ANTI, symmetry, ONOFF, i, j, k);

    float gyyx, gyyy, gyyz;
    d_fderivs_point_gw<GW>(ex, pex, dyy, &gyyx, &gyyy, &gyyz,
        X, Y, Z, SYM, SYM, SYM, symmetry, ONOFF, i, j, k);

    float gyzx, gyzy, gyzz;
    d_fderivs_point_gw<GW>(ex, pex, dyz, &gyzx, &gyzy, &gyzz,
        X, Y, Z, SYM, ANTI, ANTI, symmetry, ONOFF, i, j, k);

    float gzzx, gzzy, gzzz;
    d_fderivs_point_gw<GW>(ex, pex, dzz, &gzzx, &gzzy, &gzzz,
        X, Y, Z, SYM, SYM, SYM, symmetry, ONOFF, i, j, k);

    // --- Constraint damping scalars ---
    float Kpsix, Kpsiy, Kpsiz;
    d_fderivs_point_gw<GW>(ex, pex, Kpsi, &Kpsix, &Kpsiy, &Kpsiz,
        X, Y, Z, SYM, SYM, SYM, symmetry, ONOFF, i, j, k);

    float Kphix, Kphiy, Kphiz;
    d_fderivs_point_gw<GW>(ex, pex, Kphi, &Kphix, &Kphiy, &Kphiz,
        X, Y, Z, SYM, SYM, SYM, symmetry, ONOFF, i, j, k);

    // --- Electric field ---
    float Exx, Exy, Exz;
    d_fderivs_point_gw<GW>(ex, pex, Ex, &Exx, &Exy, &Exz,
        X, Y, Z, ANTI, SYM, SYM, symmetry, ONOFF, i, j, k);

    float Eyx, Eyy, Eyz;
    d_fderivs_point_gw<GW>(ex, pex, Ey, &Eyx, &Eyy, &Eyz,
        X, Y, Z, SYM, ANTI, SYM, symmetry, ONOFF, i, j, k);

    float Ezx, Ezy, Ezz;
    d_fderivs_point_gw<GW>(ex, pex, Ez, &Ezx, &Ezy, &Ezz,
        X, Y, Z, SYM, SYM, ANTI, symmetry, ONOFF, i, j, k);

    // --- Magnetic field ---
    float Bxx, Bxy, Bxz;
    d_fderivs_point_gw<GW>(ex, pex, Bx, &Bxx, &Bxy, &Bxz,
        X, Y, Z, SYM, ANTI, ANTI, symmetry, ONOFF, i, j, k);

    float Byx, Byy, Byz;
    d_fderivs_point_gw<GW>(ex, pex, By, &Byx, &Byy, &Byz,
        X, Y, Z, ANTI, SYM, ANTI, symmetry, ONOFF, i, j, k);

    float Bzx, Bzy, Bzz;
    d_fderivs_point_gw<GW>(ex, pex, Bz, &Bzx, &Bzy, &Bzz,
        X, Y, Z, ANTI, ANTI, SYM, symmetry, ONOFF, i, j, k);

    // ======================================================================
    // Stage 4: Physical metric reconstruction
    // ======================================================================

    // Physical metric: gij_phys = gij_conf / chin1
    gxx /= chin1;
    gxy /= chin1;
    gxz /= chin1;
    gyy /= chin1;
    gyz /= chin1;
    gzz /= chin1;

    // Physical metric derivatives: gij,k = (gij,k_conf - gij_phys * chi,k) / chin1
    gxxx = (gxxx - gxx * chix) * inv_chin1;
    gxxy = (gxxy - gxx * chiy) * inv_chin1;
    gxxz = (gxxz - gxx * chiz) * inv_chin1;

    gxyx = (gxyx - gxy * chix) * inv_chin1;
    gxyy = (gxyy - gxy * chiy) * inv_chin1;
    gxyz = (gxyz - gxy * chiz) * inv_chin1;

    gxzx = (gxzx - gxz * chix) * inv_chin1;
    gxzy = (gxzy - gxz * chiy) * inv_chin1;
    gxzz = (gxzz - gxz * chiz) * inv_chin1;

    gyyx = (gyyx - gyy * chix) * inv_chin1;
    gyyy = (gyyy - gyy * chiy) * inv_chin1;
    gyyz = (gyyz - gyy * chiz) * inv_chin1;

    gyzx = (gyzx - gyz * chix) * inv_chin1;
    gyzy = (gyzy - gyz * chiy) * inv_chin1;
    gyzz = (gyzz - gyz * chiz) * inv_chin1;

    gzzx = (gzzx - gzz * chix) * inv_chin1;
    gzzy = (gzzy - gzz * chiy) * inv_chin1;
    gzzz = (gzzz - gzz * chiz) * inv_chin1;

    // Inverse physical metric via Cramer's rule
    const float det = gxx * gyy * gzz
        + gxy * gyz * gxz
        + gxz * gxy * gyz
        - gxz * gyy * gxz
        - gxy * gxy * gzz
        - gxx * gyz * gyz;
    const float inv_det = 1.0 / det;

    const float gupxx = (gyy * gzz - gyz * gyz) * inv_det;
    const float gupxy = -(gxy * gzz - gyz * gxz) * inv_det;
    const float gupxz = (gxy * gyz - gyy * gxz) * inv_det;
    const float gupyy = (gxx * gzz - gxz * gxz) * inv_det;
    const float gupyz = -(gxx * gyz - gxy * gxz) * inv_det;
    const float gupzz = (gxx * gyy - gxy * gxy) * inv_det;

    // ======================================================================
    // Stage 5: RHS source computation
    // ======================================================================

    float val_Ex_rhs, val_Ey_rhs, val_Ez_rhs;
    float val_Bx_rhs, val_By_rhs, val_Bz_rhs;
    float val_Kpsi_rhs, val_Kphi_rhs;

    // --- Ex_rhs ---
    val_Ex_rhs = alpn1 * val_trK * val_Ex
        - (val_Ex * betaxx + val_Ey * betaxy + val_Ez * betaxz)
        - FOUR_PI * alpn1 * val_Jx
        - alpn1 * (gupxx * Kpsix + gupxy * Kpsiy + gupxz * Kpsiz)
        + chi3o2 * (
            ((gxz * val_Bx + gyz * val_By + gzz * val_Bz) * Lapy
                + alpn1 * (gxz * Bxy + gyz * Byy + gzz * Bzy)
                + alpn1 * (val_Bx * gxzy + val_By * gyzy + val_Bz * gzzy))
          - ((gxy * val_Bx + gyy * val_By + gyz * val_Bz) * Lapz
                + alpn1 * (gxy * Bxz + gyy * Byz + gyz * Bzz)
                + alpn1 * (val_Bx * gxyz + val_By * gyyz + val_Bz * gyzz))
        );

    // --- Ey_rhs ---
    val_Ey_rhs = alpn1 * val_trK * val_Ey
        - (val_Ex * betayx + val_Ey * betayy + val_Ez * betayz)
        - FOUR_PI * alpn1 * val_Jy
        - alpn1 * (gupxy * Kpsix + gupyy * Kpsiy + gupyz * Kpsiz)
        + chi3o2 * (
            ((gxx * val_Bx + gxy * val_By + gxz * val_Bz) * Lapz
                + alpn1 * (gxx * Bxz + gxy * Byz + gxz * Bzz)
                + alpn1 * (val_Bx * gxxz + val_By * gxyz + val_Bz * gxzz))
          - ((gxz * val_Bx + gyz * val_By + gzz * val_Bz) * Lapx
                + alpn1 * (gxz * Bxx + gyz * Byx + gzz * Bzx)
                + alpn1 * (val_Bx * gxzx + val_By * gyzx + val_Bz * gzzx))
        );

    // --- Ez_rhs ---
    val_Ez_rhs = alpn1 * val_trK * val_Ez
        - (val_Ex * betazx + val_Ey * betazy + val_Ez * betazz)
        - FOUR_PI * alpn1 * val_Jz
        - alpn1 * (gupxz * Kpsix + gupyz * Kpsiy + gupzz * Kpsiz)
        + chi3o2 * (
            ((gxy * val_Bx + gyy * val_By + gyz * val_Bz) * Lapx
                + alpn1 * (gxy * Bxx + gyy * Byx + gyz * Bzx)
                + alpn1 * (val_Bx * gxyx + val_By * gyyx + val_Bz * gyzx))
          - ((gxx * val_Bx + gxy * val_By + gxz * val_Bz) * Lapy
                + alpn1 * (gxx * Bxy + gxy * Byy + gxz * Bzy)
                + alpn1 * (val_Bx * gxxy + val_By * gxyy + val_Bz * gxzy))
        );

    // --- Bx_rhs ---
    val_Bx_rhs = alpn1 * val_trK * val_Bx
        - (val_Bx * betaxx + val_By * betaxy + val_Bz * betaxz)
        - alpn1 * (gupxx * Kphix + gupxy * Kphiy + gupxz * Kphiz)
        - chi3o2 * (
            ((gxz * val_Ex + gyz * val_Ey + gzz * val_Ez) * Lapy
                + alpn1 * (gxz * Exy + gyz * Eyy + gzz * Ezy)
                + alpn1 * (val_Ex * gxzy + val_Ey * gyzy + val_Ez * gzzy))
          - ((gxy * val_Ex + gyy * val_Ey + gyz * val_Ez) * Lapz
                + alpn1 * (gxy * Exz + gyy * Eyz + gyz * Ezz)
                + alpn1 * (val_Ex * gxyz + val_Ey * gyyz + val_Ez * gyzz))
        );

    // --- By_rhs ---
    val_By_rhs = alpn1 * val_trK * val_By
        - (val_Bx * betayx + val_By * betayy + val_Bz * betayz)
        - alpn1 * (gupxy * Kphix + gupyy * Kphiy + gupyz * Kphiz)
        - chi3o2 * (
            ((gxx * val_Ex + gxy * val_Ey + gxz * val_Ez) * Lapz
                + alpn1 * (gxx * Exz + gxy * Eyz + gxz * Ezz)
                + alpn1 * (val_Ex * gxxz + val_Ey * gxyz + val_Ez * gxzz))
          - ((gxz * val_Ex + gyz * val_Ey + gzz * val_Ez) * Lapx
                + alpn1 * (gxz * Exx + gyz * Eyx + gzz * Ezx)
                + alpn1 * (val_Ex * gxzx + val_Ey * gyzx + val_Ez * gzzx))
        );

    // --- Bz_rhs ---
    val_Bz_rhs = alpn1 * val_trK * val_Bz
        - (val_Bx * betazx + val_By * betazy + val_Bz * betazz)
        - alpn1 * (gupxz * Kphix + gupyz * Kphiy + gupzz * Kphiz)
        - chi3o2 * (
            ((gxy * val_Ex + gyy * val_Ey + gyz * val_Ez) * Lapx
                + alpn1 * (gxy * Exx + gyy * Eyx + gyz * Ezx)
                + alpn1 * (val_Ex * gxyx + val_Ey * gyyx + val_Ez * gyzx))
          - ((gxx * val_Ex + gxy * val_Ey + gxz * val_Ez) * Lapy
                + alpn1 * (gxx * Exy + gxy * Eyy + gxz * Ezy)
                + alpn1 * (val_Ex * gxxy + val_Ey * gxyy + val_Ez * gxzy))
        );

    // --- Kpsi_rhs ---
    val_Kpsi_rhs = FOUR * PI * alpn1 * val_qchar
        - alpn1 * KAPPA * val_Kpsi
        - alpn1 * (Exx + Eyy + Ezz
            - F3o2 * inv_chin1 * (chix * val_Ex + chiy * val_Ey + chiz * val_Ez));

    // --- Kphi_rhs ---
    val_Kphi_rhs = -alpn1 * KAPPA * val_Kphi
        - alpn1 * (Bxx + Byy + Bzz
            - F3o2 * inv_chin1 * (chix * val_Bx + chiy * val_By + chiz * val_Bz));

    // ======================================================================
    // Stage 6: Advection (lopsided) + Kreiss-Oliger dissipation
    // ======================================================================

    // --- Kpsi ---
    val_Kpsi_rhs += d_lopsided_point<GW>(ex, pex, Kpsi,
        betax, betay, betaz, X, Y, Z,
        symmetry, SYM, SYM, SYM, i, j, k);

    // --- Kphi ---
    val_Kphi_rhs += d_lopsided_point<GW>(ex, pex, Kphi,
        betax, betay, betaz, X, Y, Z,
        symmetry, SYM, SYM, SYM, i, j, k);

    // --- Ex (ANTI,SYM,SYM) ---
    val_Ex_rhs += d_lopsided_point<GW>(ex, pex, Ex,
        betax, betay, betaz, X, Y, Z,
        symmetry, ANTI, SYM, SYM, i, j, k);

    // --- Ey (SYM,ANTI,SYM) ---
    val_Ey_rhs += d_lopsided_point<GW>(ex, pex, Ey,
        betax, betay, betaz, X, Y, Z,
        symmetry, SYM, ANTI, SYM, i, j, k);

    // --- Ez (SYM,SYM,ANTI) ---
    val_Ez_rhs += d_lopsided_point<GW>(ex, pex, Ez,
        betax, betay, betaz, X, Y, Z,
        symmetry, SYM, SYM, ANTI, i, j, k);

    // --- Bx (SYM,ANTI,ANTI) ---
    val_Bx_rhs += d_lopsided_point<GW>(ex, pex, Bx,
        betax, betay, betaz, X, Y, Z,
        symmetry, SYM, ANTI, ANTI, i, j, k);

    // --- By (ANTI,SYM,ANTI) ---
    val_By_rhs += d_lopsided_point<GW>(ex, pex, By,
        betax, betay, betaz, X, Y, Z,
        symmetry, ANTI, SYM, ANTI, i, j, k);

    // --- Bz (ANTI,ANTI,SYM) ---
    val_Bz_rhs += d_lopsided_point<GW>(ex, pex, Bz,
        betax, betay, betaz, X, Y, Z,
        symmetry, ANTI, ANTI, SYM, i, j, k);

    // --- Kreiss-Oliger dissipation ---
    if (eps > 0.0) {
        val_Kpsi_rhs += d_kodis_point<GW>(ex, pex, Kpsi,
            X, Y, Z, SYM, SYM, SYM, symmetry, eps, i, j, k);

        val_Kphi_rhs += d_kodis_point<GW>(ex, pex, Kphi,
            X, Y, Z, SYM, SYM, SYM, symmetry, eps, i, j, k);

        val_Ex_rhs += d_kodis_point<GW>(ex, pex, Ex,
            X, Y, Z, ANTI, SYM, SYM, symmetry, eps, i, j, k);

        val_Ey_rhs += d_kodis_point<GW>(ex, pex, Ey,
            X, Y, Z, SYM, ANTI, SYM, symmetry, eps, i, j, k);

        val_Ez_rhs += d_kodis_point<GW>(ex, pex, Ez,
            X, Y, Z, SYM, SYM, ANTI, symmetry, eps, i, j, k);

        val_Bx_rhs += d_kodis_point<GW>(ex, pex, Bx,
            X, Y, Z, SYM, ANTI, ANTI, symmetry, eps, i, j, k);

        val_By_rhs += d_kodis_point<GW>(ex, pex, By,
            X, Y, Z, ANTI, SYM, ANTI, symmetry, eps, i, j, k);

        val_Bz_rhs += d_kodis_point<GW>(ex, pex, Bz,
            X, Y, Z, ANTI, ANTI, SYM, symmetry, eps, i, j, k);
    }

    // ======================================================================
    // Stage 7: Stress-energy tensor
    // ======================================================================

    // --- rho ---
    const float val_rho = (
        gxx * (val_Ex * val_Ex + val_Bx * val_Bx)
        + gyy * (val_Ey * val_Ey + val_By * val_By)
        + gzz * (val_Ez * val_Ez + val_Bz * val_Bz)
        + TWO * (
            gxy * (val_Ex * val_Ey + val_Bx * val_By)
            + gxz * (val_Ex * val_Ez + val_Bx * val_Bz)
            + gyz * (val_Ey * val_Ez + val_By * val_Bz)
        )
    ) / (EIT * PI);

    // --- Sx, Sy, Sz (Poynting vector) ---
    const float val_Sx = (val_Ey * val_Bz - val_Ez * val_By) / (FOUR * PI * chi3o2);
    const float val_Sy = (val_Ez * val_Bx - val_Ex * val_Bz) / (FOUR * PI * chi3o2);
    const float val_Sz = (val_Ex * val_By - val_Ey * val_Bx) / (FOUR * PI * chi3o2);

    // --- Lowered-index electric field (physical metric) ---
    const float lEx = gxx * val_Ex + gxy * val_Ey + gxz * val_Ez;
    const float lEy = gxy * val_Ex + gyy * val_Ey + gyz * val_Ez;
    const float lEz = gxz * val_Ex + gyz * val_Ey + gzz * val_Ez;

    // --- Lowered-index magnetic field (physical metric) ---
    const float lBx = gxx * val_Bx + gxy * val_By + gxz * val_Bz;
    const float lBy = gxy * val_Bx + gyy * val_By + gyz * val_Bz;
    const float lBz = gxz * val_Bx + gyz * val_By + gzz * val_Bz;

    // --- Stress tensor S_ij ---
    const float val_Sxx = val_rho * gxx - (lEx * lEx + lBx * lBx) / (FOUR * PI);
    const float val_Sxy = val_rho * gxy - (lEx * lEy + lBx * lBy) / (FOUR * PI);
    const float val_Sxz = val_rho * gxz - (lEx * lEz + lBx * lBz) / (FOUR * PI);
    const float val_Syy = val_rho * gyy - (lEy * lEy + lBy * lBy) / (FOUR * PI);
    const float val_Syz = val_rho * gyz - (lEy * lEz + lBy * lBz) / (FOUR * PI);
    const float val_Szz = val_rho * gzz - (lEz * lEz + lBz * lBz) / (FOUR * PI);

    // ======================================================================
    // Write outputs
    // ======================================================================
    Ex_rhs[idx]   = val_Ex_rhs;
    Ey_rhs[idx]   = val_Ey_rhs;
    Ez_rhs[idx]   = val_Ez_rhs;
    Bx_rhs[idx]   = val_Bx_rhs;
    By_rhs[idx]   = val_By_rhs;
    Bz_rhs[idx]   = val_Bz_rhs;
    Kpsi_rhs[idx] = val_Kpsi_rhs;
    Kphi_rhs[idx] = val_Kphi_rhs;

    rho[idx] = val_rho;
    Sx[idx]  = val_Sx;
    Sy[idx]  = val_Sy;
    Sz[idx]  = val_Sz;
    Sxx[idx] = val_Sxx;
    Sxy[idx] = val_Sxy;
    Sxz[idx] = val_Sxz;
    Syy[idx] = val_Syy;
    Syz[idx] = val_Syz;
    Szz[idx] = val_Szz;

    (void)lev;
}

// ============================================================================
// Shell kernel: compute_rhs_empart_ss per-point
// ============================================================================
template<int GW>
__launch_bounds__(256, 2)
__global__ void empart_rhs_ss_kernel(
    const int ex0, const int ex1, const int ex2,
    const int pex0, const int pex1, const int pex2,
    const int symmetry, const int lev, const int sst,
    const float eps,
    const float* __restrict__ crho,
    const float* __restrict__ sigma,
    const float* __restrict__ R,
    const float* __restrict__ drhodx,
    const float* __restrict__ drhody,
    const float* __restrict__ drhodz,
    const float* __restrict__ dsigmadx,
    const float* __restrict__ dsigmady,
    const float* __restrict__ dsigmadz,
    const float* __restrict__ dRdx,
    const float* __restrict__ dRdy,
    const float* __restrict__ dRdz,
    const float* __restrict__ chi,
    const float* __restrict__ Jx,
    const float* __restrict__ Jy,
    const float* __restrict__ Jz,
    const float* __restrict__ qchar,
    const float* __restrict__ dxx,
    const float* __restrict__ dxy,
    const float* __restrict__ dxz,
    const float* __restrict__ dyy,
    const float* __restrict__ dyz,
    const float* __restrict__ dzz,
    const float* __restrict__ Lap,
    const float* __restrict__ betax,
    const float* __restrict__ betay,
    const float* __restrict__ betaz,
    const float* __restrict__ trK,
    const float* __restrict__ Ex,
    const float* __restrict__ Ey,
    const float* __restrict__ Ez,
    const float* __restrict__ Bx,
    const float* __restrict__ By,
    const float* __restrict__ Bz,
    const float* __restrict__ Kpsi,
    const float* __restrict__ Kphi,
    float* __restrict__ Ex_rhs,
    float* __restrict__ Ey_rhs,
    float* __restrict__ Ez_rhs,
    float* __restrict__ Bx_rhs,
    float* __restrict__ By_rhs,
    float* __restrict__ Bz_rhs,
    float* __restrict__ Kpsi_rhs,
    float* __restrict__ Kphi_rhs,
    float* __restrict__ rho,
    float* __restrict__ Sx,
    float* __restrict__ Sy,
    float* __restrict__ Sz,
    float* __restrict__ Sxx,
    float* __restrict__ Sxy,
    float* __restrict__ Sxz,
    float* __restrict__ Syy,
    float* __restrict__ Syz,
    float* __restrict__ Szz
) {
    // ---- Thread index ----
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;

    // ---- ex/pex as arrays for derivative function calls ----
    const int ex[3]  = {ex0, ex1, ex2};
    const int pex[3] = {pex0, pex1, pex2};

    const int imax = ex0 - 1;
    const int jmax = ex1 - 1;
    const int kmax = ex2 - 1;

    if (i >= imax || j >= jmax || k >= kmax) return;

    const int idx = IDX3D_PAD(i, j, k, pex0, pex1);

    // ---- Constants ----
    constexpr float PI = CUDART_PI;
    constexpr float FOUR_PI = 4.0 * CUDART_PI;
    constexpr float EIT = 8.0;

    // ---- Load local field values ----
    const float val_chi   = chi[idx];
    const float val_Jx    = Jx[idx];
    const float val_Jy    = Jy[idx];
    const float val_Jz    = Jz[idx];
    const float val_qchar = qchar[idx];

    const float val_dxx = dxx[idx];
    const float val_dxy = dxy[idx];
    const float val_dxz = dxz[idx];
    const float val_dyy = dyy[idx];
    const float val_dyz = dyz[idx];
    const float val_dzz = dzz[idx];

    const float val_Lap   = Lap[idx];
    const float val_betax = betax[idx];
    const float val_betay = betay[idx];
    const float val_betaz = betaz[idx];
    const float val_trK   = trK[idx];

    const float val_Ex = Ex[idx];
    const float val_Ey = Ey[idx];
    const float val_Ez = Ez[idx];
    const float val_Bx = Bx[idx];
    const float val_By = By[idx];
    const float val_Bz = Bz[idx];
    const float val_Kpsi = Kpsi[idx];
    const float val_Kphi = Kphi[idx];

    // ---- alpn1 and chin1 (point-wise) ----
    const float alpn1 = val_Lap + ONE;
    const float chin1 = val_chi + ONE;
    const float chi3o2 = chin1 * sqrt(chin1);
    const float inv_chin1 = 1.0 / chin1;

    // ---- Conformal metric components ----
    float gxx = val_dxx + ONE;
    float gyy = val_dyy + ONE;
    float gzz = val_dzz + ONE;
    float gxy = val_dxy;
    float gxz = val_dxz;
    float gyz = val_dyz;

    // ======================================================================
    // Stage 3: Shell coordinate-transformed first derivatives of 19 fields
    // ======================================================================

    // --- Lapse ---
    float Lapx, Lapy, Lapz;
    d_point_fderivs_shc_gw<GW>(ex, pex, Lap, &Lapx, &Lapy, &Lapz,
        crho, sigma, R, SYM, SYM, SYM, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    // --- betax ---
    float betaxx, betaxy, betaxz;
    d_point_fderivs_shc_gw<GW>(ex, pex, betax, &betaxx, &betaxy, &betaxz,
        crho, sigma, R, ANTI, SYM, SYM, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    // --- betay ---
    float betayx, betayy, betayz;
    d_point_fderivs_shc_gw<GW>(ex, pex, betay, &betayx, &betayy, &betayz,
        crho, sigma, R, SYM, ANTI, SYM, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    // --- betaz ---
    float betazx, betazy, betazz;
    d_point_fderivs_shc_gw<GW>(ex, pex, betaz, &betazx, &betazy, &betazz,
        crho, sigma, R, SYM, SYM, ANTI, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    // --- Conformal factor ---
    float chix, chiy, chiz;
    d_point_fderivs_shc_gw<GW>(ex, pex, chi, &chix, &chiy, &chiz,
        crho, sigma, R, SYM, SYM, SYM, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    // --- Conformal metric perturbation derivatives ---
    float gxxx, gxxy, gxxz;
    d_point_fderivs_shc_gw<GW>(ex, pex, dxx, &gxxx, &gxxy, &gxxz,
        crho, sigma, R, SYM, SYM, SYM, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    float gxyx, gxyy, gxyz;
    d_point_fderivs_shc_gw<GW>(ex, pex, dxy, &gxyx, &gxyy, &gxyz,
        crho, sigma, R, ANTI, ANTI, SYM, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    float gxzx, gxzy, gxzz;
    d_point_fderivs_shc_gw<GW>(ex, pex, dxz, &gxzx, &gxzy, &gxzz,
        crho, sigma, R, ANTI, SYM, ANTI, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    float gyyx, gyyy, gyyz;
    d_point_fderivs_shc_gw<GW>(ex, pex, dyy, &gyyx, &gyyy, &gyyz,
        crho, sigma, R, SYM, SYM, SYM, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    float gyzx, gyzy, gyzz;
    d_point_fderivs_shc_gw<GW>(ex, pex, dyz, &gyzx, &gyzy, &gyzz,
        crho, sigma, R, SYM, ANTI, ANTI, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    float gzzx, gzzy, gzzz;
    d_point_fderivs_shc_gw<GW>(ex, pex, dzz, &gzzx, &gzzy, &gzzz,
        crho, sigma, R, SYM, SYM, SYM, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    // --- Constraint damping scalars ---
    float Kpsix, Kpsiy, Kpsiz;
    d_point_fderivs_shc_gw<GW>(ex, pex, Kpsi, &Kpsix, &Kpsiy, &Kpsiz,
        crho, sigma, R, SYM, SYM, SYM, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    float Kphix, Kphiy, Kphiz;
    d_point_fderivs_shc_gw<GW>(ex, pex, Kphi, &Kphix, &Kphiy, &Kphiz,
        crho, sigma, R, SYM, SYM, SYM, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    // --- Electric field ---
    float Exx, Exy, Exz;
    d_point_fderivs_shc_gw<GW>(ex, pex, Ex, &Exx, &Exy, &Exz,
        crho, sigma, R, ANTI, SYM, SYM, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    float Eyx, Eyy, Eyz;
    d_point_fderivs_shc_gw<GW>(ex, pex, Ey, &Eyx, &Eyy, &Eyz,
        crho, sigma, R, SYM, ANTI, SYM, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    float Ezx, Ezy, Ezz;
    d_point_fderivs_shc_gw<GW>(ex, pex, Ez, &Ezx, &Ezy, &Ezz,
        crho, sigma, R, SYM, SYM, ANTI, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    // --- Magnetic field (axial vector symmetry: SYM,ANTI,ANTI etc.) ---
    float Bxx, Bxy, Bxz;
    d_point_fderivs_shc_gw<GW>(ex, pex, Bx, &Bxx, &Bxy, &Bxz,
        crho, sigma, R, SYM, ANTI, ANTI, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    float Byx, Byy, Byz;
    d_point_fderivs_shc_gw<GW>(ex, pex, By, &Byx, &Byy, &Byz,
        crho, sigma, R, ANTI, SYM, ANTI, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    float Bzx, Bzy, Bzz;
    d_point_fderivs_shc_gw<GW>(ex, pex, Bz, &Bzx, &Bzy, &Bzz,
        crho, sigma, R, ANTI, ANTI, SYM, symmetry, ONOFF, sst,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        i, j, k);

    // ======================================================================
    // Stage 4: Physical metric reconstruction (same as Cartesian)
    // ======================================================================

    gxx /= chin1;
    gxy /= chin1;
    gxz /= chin1;
    gyy /= chin1;
    gyz /= chin1;
    gzz /= chin1;

    gxxx = (gxxx - gxx * chix) * inv_chin1;
    gxxy = (gxxy - gxx * chiy) * inv_chin1;
    gxxz = (gxxz - gxx * chiz) * inv_chin1;

    gxyx = (gxyx - gxy * chix) * inv_chin1;
    gxyy = (gxyy - gxy * chiy) * inv_chin1;
    gxyz = (gxyz - gxy * chiz) * inv_chin1;

    gxzx = (gxzx - gxz * chix) * inv_chin1;
    gxzy = (gxzy - gxz * chiy) * inv_chin1;
    gxzz = (gxzz - gxz * chiz) * inv_chin1;

    gyyx = (gyyx - gyy * chix) * inv_chin1;
    gyyy = (gyyy - gyy * chiy) * inv_chin1;
    gyyz = (gyyz - gyy * chiz) * inv_chin1;

    gyzx = (gyzx - gyz * chix) * inv_chin1;
    gyzy = (gyzy - gyz * chiy) * inv_chin1;
    gyzz = (gyzz - gyz * chiz) * inv_chin1;

    gzzx = (gzzx - gzz * chix) * inv_chin1;
    gzzy = (gzzy - gzz * chiy) * inv_chin1;
    gzzz = (gzzz - gzz * chiz) * inv_chin1;

    // Inverse physical metric
    const float det = gxx * gyy * gzz
        + gxy * gyz * gxz
        + gxz * gxy * gyz
        - gxz * gyy * gxz
        - gxy * gxy * gzz
        - gxx * gyz * gyz;
    const float inv_det = 1.0 / det;

    const float gupxx = (gyy * gzz - gyz * gyz) * inv_det;
    const float gupxy = -(gxy * gzz - gyz * gxz) * inv_det;
    const float gupxz = (gxy * gyz - gyy * gxz) * inv_det;
    const float gupyy = (gxx * gzz - gxz * gxz) * inv_det;
    const float gupyz = -(gxx * gyz - gxy * gxz) * inv_det;
    const float gupzz = (gxx * gyy - gxy * gxy) * inv_det;

    // ======================================================================
    // Stage 5: RHS source computation
    // ======================================================================

    float val_Ex_rhs, val_Ey_rhs, val_Ez_rhs;
    float val_Bx_rhs, val_By_rhs, val_Bz_rhs;
    float val_Kpsi_rhs, val_Kphi_rhs;

    // --- Ex_rhs ---
    val_Ex_rhs = alpn1 * val_trK * val_Ex
        - (val_Ex * betaxx + val_Ey * betaxy + val_Ez * betaxz)
        - FOUR_PI * alpn1 * val_Jx
        - alpn1 * (gupxx * Kpsix + gupxy * Kpsiy + gupxz * Kpsiz)
        + chi3o2 * (
            ((gxz * val_Bx + gyz * val_By + gzz * val_Bz) * Lapy
                + alpn1 * (gxz * Bxy + gyz * Byy + gzz * Bzy)
                + alpn1 * (val_Bx * gxzy + val_By * gyzy + val_Bz * gzzy))
          - ((gxy * val_Bx + gyy * val_By + gyz * val_Bz) * Lapz
                + alpn1 * (gxy * Bxz + gyy * Byz + gyz * Bzz)
                + alpn1 * (val_Bx * gxyz + val_By * gyyz + val_Bz * gyzz))
        );

    // --- Ey_rhs ---
    val_Ey_rhs = alpn1 * val_trK * val_Ey
        - (val_Ex * betayx + val_Ey * betayy + val_Ez * betayz)
        - FOUR_PI * alpn1 * val_Jy
        - alpn1 * (gupxy * Kpsix + gupyy * Kpsiy + gupyz * Kpsiz)
        + chi3o2 * (
            ((gxx * val_Bx + gxy * val_By + gxz * val_Bz) * Lapz
                + alpn1 * (gxx * Bxz + gxy * Byz + gxz * Bzz)
                + alpn1 * (val_Bx * gxxz + val_By * gxyz + val_Bz * gxzz))
          - ((gxz * val_Bx + gyz * val_By + gzz * val_Bz) * Lapx
                + alpn1 * (gxz * Bxx + gyz * Byx + gzz * Bzx)
                + alpn1 * (val_Bx * gxzx + val_By * gyzx + val_Bz * gzzx))
        );

    // --- Ez_rhs ---
    val_Ez_rhs = alpn1 * val_trK * val_Ez
        - (val_Ex * betazx + val_Ey * betazy + val_Ez * betazz)
        - FOUR_PI * alpn1 * val_Jz
        - alpn1 * (gupxz * Kpsix + gupyz * Kpsiy + gupzz * Kpsiz)
        + chi3o2 * (
            ((gxy * val_Bx + gyy * val_By + gyz * val_Bz) * Lapx
                + alpn1 * (gxy * Bxx + gyy * Byx + gyz * Bzx)
                + alpn1 * (val_Bx * gxyx + val_By * gyyx + val_Bz * gyzx))
          - ((gxx * val_Bx + gxy * val_By + gxz * val_Bz) * Lapy
                + alpn1 * (gxx * Bxy + gxy * Byy + gxz * Bzy)
                + alpn1 * (val_Bx * gxxy + val_By * gxyy + val_Bz * gxzy))
        );

    // --- Bx_rhs ---
    val_Bx_rhs = alpn1 * val_trK * val_Bx
        - (val_Bx * betaxx + val_By * betaxy + val_Bz * betaxz)
        - alpn1 * (gupxx * Kphix + gupxy * Kphiy + gupxz * Kphiz)
        - chi3o2 * (
            ((gxz * val_Ex + gyz * val_Ey + gzz * val_Ez) * Lapy
                + alpn1 * (gxz * Exy + gyz * Eyy + gzz * Ezy)
                + alpn1 * (val_Ex * gxzy + val_Ey * gyzy + val_Ez * gzzy))
          - ((gxy * val_Ex + gyy * val_Ey + gyz * val_Ez) * Lapz
                + alpn1 * (gxy * Exz + gyy * Eyz + gyz * Ezz)
                + alpn1 * (val_Ex * gxyz + val_Ey * gyyz + val_Ez * gyzz))
        );

    // --- By_rhs ---
    val_By_rhs = alpn1 * val_trK * val_By
        - (val_Bx * betayx + val_By * betayy + val_Bz * betayz)
        - alpn1 * (gupxy * Kphix + gupyy * Kphiy + gupyz * Kphiz)
        - chi3o2 * (
            ((gxx * val_Ex + gxy * val_Ey + gxz * val_Ez) * Lapz
                + alpn1 * (gxx * Exz + gxy * Eyz + gxz * Ezz)
                + alpn1 * (val_Ex * gxxz + val_Ey * gxyz + val_Ez * gxzz))
          - ((gxz * val_Ex + gyz * val_Ey + gzz * val_Ez) * Lapx
                + alpn1 * (gxz * Exx + gyz * Eyx + gzz * Ezx)
                + alpn1 * (val_Ex * gxzx + val_Ey * gyzx + val_Ez * gzzx))
        );

    // --- Bz_rhs ---
    val_Bz_rhs = alpn1 * val_trK * val_Bz
        - (val_Bx * betazx + val_By * betazy + val_Bz * betazz)
        - alpn1 * (gupxz * Kphix + gupyz * Kphiy + gupzz * Kphiz)
        - chi3o2 * (
            ((gxy * val_Ex + gyy * val_Ey + gyz * val_Ez) * Lapx
                + alpn1 * (gxy * Exx + gyy * Eyx + gyz * Ezx)
                + alpn1 * (val_Ex * gxyx + val_Ey * gyyx + val_Ez * gyzx))
          - ((gxx * val_Ex + gxy * val_Ey + gxz * val_Ez) * Lapy
                + alpn1 * (gxx * Exy + gxy * Eyy + gxz * Ezy)
                + alpn1 * (val_Ex * gxxy + val_Ey * gxyy + val_Ez * gxzy))
        );

    // --- Kpsi_rhs ---
    val_Kpsi_rhs = FOUR * PI * alpn1 * val_qchar
        - alpn1 * KAPPA * val_Kpsi
        - alpn1 * (Exx + Eyy + Ezz
            - F3o2 * inv_chin1 * (chix * val_Ex + chiy * val_Ey + chiz * val_Ez));

    // --- Kphi_rhs ---
    val_Kphi_rhs = -alpn1 * KAPPA * val_Kphi
        - alpn1 * (Bxx + Byy + Bzz
            - F3o2 * inv_chin1 * (chix * val_Bx + chiy * val_By + chiz * val_Bz));

    // ======================================================================
    // Stage 6: Advection (direct) + Kreiss-Oliger dissipation (shell)
    // ======================================================================

    // Advection: f_rhs += betax*fx + betay*fy + betaz*fz
    val_Kpsi_rhs += val_betax * Kpsix + val_betay * Kpsiy + val_betaz * Kpsiz;
    val_Kphi_rhs += val_betax * Kphix + val_betay * Kphiy + val_betaz * Kphiz;

    val_Ex_rhs += val_betax * Exx + val_betay * Exy + val_betaz * Exz;
    val_Ey_rhs += val_betax * Eyx + val_betay * Eyy + val_betaz * Eyz;
    val_Ez_rhs += val_betax * Ezx + val_betay * Ezy + val_betaz * Ezz;

    val_Bx_rhs += val_betax * Bxx + val_betay * Bxy + val_betaz * Bxz;
    val_By_rhs += val_betax * Byx + val_betay * Byy + val_betaz * Byz;
    val_Bz_rhs += val_betax * Bzx + val_betay * Bzy + val_betaz * Bzz;

    // Kreiss-Oliger dissipation
    if (eps > 0.0) {
        val_Kpsi_rhs += d_kodis_sh_point<GW>(ex, pex, Kpsi,
            crho, sigma, R, SYM, SYM, SYM, symmetry, eps, sst, i, j, k);

        val_Kphi_rhs += d_kodis_sh_point<GW>(ex, pex, Kphi,
            crho, sigma, R, SYM, SYM, SYM, symmetry, eps, sst, i, j, k);

        val_Ex_rhs += d_kodis_sh_point<GW>(ex, pex, Ex,
            crho, sigma, R, ANTI, SYM, SYM, symmetry, eps, sst, i, j, k);

        val_Ey_rhs += d_kodis_sh_point<GW>(ex, pex, Ey,
            crho, sigma, R, SYM, ANTI, SYM, symmetry, eps, sst, i, j, k);

        val_Ez_rhs += d_kodis_sh_point<GW>(ex, pex, Ez,
            crho, sigma, R, SYM, SYM, ANTI, symmetry, eps, sst, i, j, k);

        val_Bx_rhs += d_kodis_sh_point<GW>(ex, pex, Bx,
            crho, sigma, R, SYM, ANTI, ANTI, symmetry, eps, sst, i, j, k);

        val_By_rhs += d_kodis_sh_point<GW>(ex, pex, By,
            crho, sigma, R, ANTI, SYM, ANTI, symmetry, eps, sst, i, j, k);

        val_Bz_rhs += d_kodis_sh_point<GW>(ex, pex, Bz,
            crho, sigma, R, ANTI, ANTI, SYM, symmetry, eps, sst, i, j, k);
    }

    // ======================================================================
    // Stage 7: Stress-energy tensor
    // ======================================================================

    // --- rho ---
    const float val_rho = (
        gxx * (val_Ex * val_Ex + val_Bx * val_Bx)
        + gyy * (val_Ey * val_Ey + val_By * val_By)
        + gzz * (val_Ez * val_Ez + val_Bz * val_Bz)
        + TWO * (
            gxy * (val_Ex * val_Ey + val_Bx * val_By)
            + gxz * (val_Ex * val_Ez + val_Bx * val_Bz)
            + gyz * (val_Ey * val_Ez + val_By * val_Bz)
        )
    ) / (EIT * PI);

    // --- Sx, Sy, Sz (Poynting vector) ---
    const float val_Sx = (val_Ey * val_Bz - val_Ez * val_By) / (FOUR * PI * chi3o2);
    const float val_Sy = (val_Ez * val_Bx - val_Ex * val_Bz) / (FOUR * PI * chi3o2);
    const float val_Sz = (val_Ex * val_By - val_Ey * val_Bx) / (FOUR * PI * chi3o2);

    // --- Lowered-index electric field (physical metric) ---
    const float lEx = gxx * val_Ex + gxy * val_Ey + gxz * val_Ez;
    const float lEy = gxy * val_Ex + gyy * val_Ey + gyz * val_Ez;
    const float lEz = gxz * val_Ex + gyz * val_Ey + gzz * val_Ez;

    // --- Lowered-index magnetic field (physical metric) ---
    const float lBx = gxx * val_Bx + gxy * val_By + gxz * val_Bz;
    const float lBy = gxy * val_Bx + gyy * val_By + gyz * val_Bz;
    const float lBz = gxz * val_Bx + gyz * val_By + gzz * val_Bz;

    // --- Stress tensor S_ij ---
    const float val_Sxx = val_rho * gxx - (lEx * lEx + lBx * lBx) / (FOUR * PI);
    const float val_Sxy = val_rho * gxy - (lEx * lEy + lBx * lBy) / (FOUR * PI);
    const float val_Sxz = val_rho * gxz - (lEx * lEz + lBx * lBz) / (FOUR * PI);
    const float val_Syy = val_rho * gyy - (lEy * lEy + lBy * lBy) / (FOUR * PI);
    const float val_Syz = val_rho * gyz - (lEy * lEz + lBy * lBz) / (FOUR * PI);
    const float val_Szz = val_rho * gzz - (lEz * lEz + lBz * lBz) / (FOUR * PI);

    // ======================================================================
    // Write outputs
    // ======================================================================
    Ex_rhs[idx]   = val_Ex_rhs;
    Ey_rhs[idx]   = val_Ey_rhs;
    Ez_rhs[idx]   = val_Ez_rhs;
    Bx_rhs[idx]   = val_Bx_rhs;
    By_rhs[idx]   = val_By_rhs;
    Bz_rhs[idx]   = val_Bz_rhs;
    Kpsi_rhs[idx] = val_Kpsi_rhs;
    Kphi_rhs[idx] = val_Kphi_rhs;

    rho[idx] = val_rho;
    Sx[idx]  = val_Sx;
    Sy[idx]  = val_Sy;
    Sz[idx]  = val_Sz;
    Sxx[idx] = val_Sxx;
    Sxy[idx] = val_Sxy;
    Sxz[idx] = val_Sxz;
    Syy[idx] = val_Syy;
    Syz[idx] = val_Syz;
    Szz[idx] = val_Szz;

    (void)lev;
}

// ============================================================================
// Host launch: Cartesian variant
// ============================================================================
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
) {
    const dim3 block(8, 8, 4);
    const dim3 grid(
        (ex[0] + block.x - 1) / block.x,
        (ex[1] + block.y - 1) / block.y,
        (ex[2] + block.z - 1) / block.z
    );

    empart_rhs_kernel<ghost_width><<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2],
        pex[0], pex[1], pex[2],
        symmetry, lev, eps,
        X, Y, Z,
        chi, Jx, Jy, Jz, qchar,
        dxx, dxy, dxz, dyy, dyz, dzz,
        Lap, betax, betay, betaz, trK,
        Ex, Ey, Ez, Bx, By, Bz, Kpsi, Kphi,
        Ex_rhs, Ey_rhs, Ez_rhs,
        Bx_rhs, By_rhs, Bz_rhs,
        Kpsi_rhs, Kphi_rhs,
        rho, Sx, Sy, Sz,
        Sxx, Sxy, Sxz,
        Syy, Syz, Szz
    );

    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Host launch: Shell variant
// ============================================================================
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
) {
    const dim3 block(8, 8, 4);
    const dim3 grid(
        (ex[0] + block.x - 1) / block.x,
        (ex[1] + block.y - 1) / block.y,
        (ex[2] + block.z - 1) / block.z
    );

    empart_rhs_ss_kernel<ghost_width><<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2],
        pex[0], pex[1], pex[2],
        symmetry, lev, sst, eps,
        crho, sigma, R,
        drhodx, drhody, drhodz,
        dsigmadx, dsigmady, dsigmadz,
        dRdx, dRdy, dRdz,
        chi, Jx, Jy, Jz, qchar,
        dxx, dxy, dxz, dyy, dyz, dzz,
        Lap, betax, betay, betaz, trK,
        Ex, Ey, Ez, Bx, By, Bz, Kpsi, Kphi,
        Ex_rhs, Ey_rhs, Ez_rhs,
        Bx_rhs, By_rhs, Bz_rhs,
        Kpsi_rhs, Kphi_rhs,
        rho, Sx, Sy, Sz,
        Sxx, Sxy, Sxz,
        Syy, Syz, Szz
    );

    CUDA_CHECK(cudaGetLastError());
}
