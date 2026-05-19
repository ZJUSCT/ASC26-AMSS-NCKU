#ifndef ADM_RICCI_GAMMA_GPU_CUH
#define ADM_RICCI_GAMMA_GPU_CUH

#include "diff_new_gpu.cuh"
#include "diff_new_sh_gpu.cuh"

// ============================================================
// Device helper functions ported from getnp4old.f90
// ============================================================

// Kind 1 (Christoffel symbol of the first kind, lowered)
// ass_Gam_ijk = 0.5 * (g_ij,k + g_ki,j - g_jk,i)
__device__ __forceinline__ void d_kind1_connection(
    float gxxx, float gxyx, float gxzx, float gyyx, float gyzx, float gzzx,
    float gxxy, float gxyy, float gxzy, float gyyy, float gyzy, float gzzy,
    float gxxz, float gxyz, float gxzz, float gyyz, float gyzz, float gzzz,
    float& ass_Gamxxx, float& ass_Gamxxy, float& ass_Gamxxz,
    float& ass_Gamxyy, float& ass_Gamxyz, float& ass_Gamxzz,
    float& ass_Gamyxx, float& ass_Gamyxy, float& ass_Gamyxz,
    float& ass_Gamyyy, float& ass_Gamyyz, float& ass_Gamyzz,
    float& ass_Gamzxx, float& ass_Gamzxy, float& ass_Gamzxz,
    float& ass_Gamzyy, float& ass_Gamzyz, float& ass_Gamzzz
) {
    const float HLF = 0.5;

    ass_Gamxxx = HLF * (gxxx);
    ass_Gamyxx = HLF * (gxyx + gxyx - gxxy);
    ass_Gamzxx = HLF * (gxzx + gxzx - gxxz);
    ass_Gamxyy = HLF * (gxyy + gxyy - gyyx);
    ass_Gamyyy = HLF * (gyyy);
    ass_Gamzyy = HLF * (gyzy + gyzy - gyyz);
    ass_Gamxzz = HLF * (gxzz + gxzz - gzzx);
    ass_Gamyzz = HLF * (gyzz + gyzz - gzzy);
    ass_Gamzzz = HLF * (gzzz);
    ass_Gamxxy = HLF * (gxxy + gxyx - gxyx);
    ass_Gamyxy = HLF * (gxyy + gyyx - gxyy);
    ass_Gamzxy = HLF * (gxzy + gyzx - gxyz);
    ass_Gamxxz = HLF * (gxxz + gxzx - gxzx);
    ass_Gamyxz = HLF * (gxyz + gyzx - gxzy);
    ass_Gamzxz = HLF * (gxzz + gzzx - gxzz);
    ass_Gamxyz = HLF * (gxyz + gxzy - gyzx);
    ass_Gamyyz = HLF * (gyyz + gyzy - gyzy);
    ass_Gamzyz = HLF * (gyzz + gzzy - gyzz);
}

// Kind 2 (Christoffel symbol of the second kind)
// Gam^i_jk = gup^il * ass_Gam_ljk
__device__ __forceinline__ void d_kind2_connection(
    float gupxx, float gupxy, float gupxz, float gupyy, float gupyz, float gupzz,
    float ass_Gamxxx, float ass_Gamxxy, float ass_Gamxxz,
    float ass_Gamxyy, float ass_Gamxyz, float ass_Gamxzz,
    float ass_Gamyxx, float ass_Gamyxy, float ass_Gamyxz,
    float ass_Gamyyy, float ass_Gamyyz, float ass_Gamyzz,
    float ass_Gamzxx, float ass_Gamzxy, float ass_Gamzxz,
    float ass_Gamzyy, float ass_Gamzyz, float ass_Gamzzz,
    float& Gamxxx, float& Gamxxy, float& Gamxxz,
    float& Gamxyy, float& Gamxyz, float& Gamxzz,
    float& Gamyxx, float& Gamyxy, float& Gamyxz,
    float& Gamyyy, float& Gamyyz, float& Gamyzz,
    float& Gamzxx, float& Gamzxy, float& Gamzxz,
    float& Gamzyy, float& Gamzyz, float& Gamzzz
) {
    Gamxxx = gupxx * ass_Gamxxx + gupxy * ass_Gamyxx + gupxz * ass_Gamzxx;
    Gamxxy = gupxx * ass_Gamxxy + gupxy * ass_Gamyxy + gupxz * ass_Gamzxy;
    Gamxxz = gupxx * ass_Gamxxz + gupxy * ass_Gamyxz + gupxz * ass_Gamzxz;
    Gamxyy = gupxx * ass_Gamxyy + gupxy * ass_Gamyyy + gupxz * ass_Gamzyy;
    Gamxyz = gupxx * ass_Gamxyz + gupxy * ass_Gamyyz + gupxz * ass_Gamzyz;
    Gamxzz = gupxx * ass_Gamxzz + gupxy * ass_Gamyzz + gupxz * ass_Gamzzz;

    Gamyxx = gupxy * ass_Gamxxx + gupyy * ass_Gamyxx + gupyz * ass_Gamzxx;
    Gamyxy = gupxy * ass_Gamxxy + gupyy * ass_Gamyxy + gupyz * ass_Gamzxy;
    Gamyxz = gupxy * ass_Gamxxz + gupyy * ass_Gamyxz + gupyz * ass_Gamzxz;
    Gamyyy = gupxy * ass_Gamxyy + gupyy * ass_Gamyyy + gupyz * ass_Gamzyy;
    Gamyyz = gupxy * ass_Gamxyz + gupyy * ass_Gamyyz + gupyz * ass_Gamzyz;
    Gamyzz = gupxy * ass_Gamxzz + gupyy * ass_Gamyzz + gupyz * ass_Gamzzz;

    Gamzxx = gupxz * ass_Gamxxx + gupyz * ass_Gamyxx + gupzz * ass_Gamzxx;
    Gamzxy = gupxz * ass_Gamxxy + gupyz * ass_Gamyxy + gupzz * ass_Gamzxy;
    Gamzxz = gupxz * ass_Gamxxz + gupyz * ass_Gamyxz + gupzz * ass_Gamzxz;
    Gamzyy = gupxz * ass_Gamxyy + gupyz * ass_Gamyyy + gupzz * ass_Gamzyy;
    Gamzyz = gupxz * ass_Gamxyz + gupyz * ass_Gamyyz + gupzz * ass_Gamzyz;
    Gamzzz = gupxz * ass_Gamxzz + gupyz * ass_Gamyzz + gupzz * ass_Gamzzz;
}

// ADM Riemann tensor (independent components for 3D)
__device__ __forceinline__ void d_adm_riemann(
    float gxxxx, float gxxxy, float gxxxz, float gxxyy, float gxxyz, float gxxzz,
    float gxyxx, float gxyxy, float gxyxz, float gxyyy, float gxyyz, float gxyzz,
    float gxzxx, float gxzxy, float gxzxz, float gxzyy, float gxzyz, float gxzzz,
    float gyyxx, float gyyxy, float gyyxz, float gyyyy, float gyyyz, float gyyzz,
    float gyzxx, float gyzxy, float gyzxz, float gyzyy, float gyzyz, float gyzzz,
    float gzzxx, float gzzxy, float gzzxz, float gzzyy, float gzzyz, float gzzzz,
    float Gamxxx, float Gamxxy, float Gamxxz,
    float Gamxyy, float Gamxyz, float Gamxzz,
    float Gamyxx, float Gamyxy, float Gamyxz,
    float Gamyyy, float Gamyyz, float Gamyzz,
    float Gamzxx, float Gamzxy, float Gamzxz,
    float Gamzyy, float Gamzyz, float Gamzzz,
    float ass_Gamxxx, float ass_Gamxxy, float ass_Gamxxz,
    float ass_Gamxyy, float ass_Gamxyz, float ass_Gamxzz,
    float ass_Gamyxx, float ass_Gamyxy, float ass_Gamyxz,
    float ass_Gamyyy, float ass_Gamyyz, float ass_Gamyzz,
    float ass_Gamzxx, float ass_Gamzxy, float ass_Gamzxz,
    float ass_Gamzyy, float ass_Gamzyz, float ass_Gamzzz,
    float& Rxyxy, float& Rxyxz, float& Rxyyz,
    float& Rxzxz, float& Rxzyz, float& Ryzyz
) {
    const float HLF = 0.5;

    Rxyxy = HLF * (gxyxy + gxyxy - gxxyy - gyyxx)
          + (ass_Gamxxy * Gamxxy + ass_Gamyxy * Gamyxy + ass_Gamzxy * Gamzxy)
          - (ass_Gamxyy * Gamxxx + ass_Gamyyy * Gamyxx + ass_Gamzyy * Gamzxx);

    Rxyxz = HLF * (gxzxy + gxyxz - gxxyz - gyzxx)
          + (ass_Gamxxy * Gamxxz + ass_Gamyxy * Gamyxz + ass_Gamzxy * Gamzxz)
          - (ass_Gamxyz * Gamxxx + ass_Gamyyz * Gamyxx + ass_Gamzyz * Gamzxx);

    Rxyyz = HLF * (gxzyy + gyyxz - gxyyz - gyzxy)
          + (ass_Gamxyy * Gamxxz + ass_Gamyyy * Gamyxz + ass_Gamzyy * Gamzxz)
          - (ass_Gamxyz * Gamxxy + ass_Gamyyz * Gamyxy + ass_Gamzyz * Gamzxy);

    Rxzxz = HLF * (gxzxz + gxzxz - gxxzz - gzzxx)
          + (ass_Gamxxz * Gamxxz + ass_Gamyxz * Gamyxz + ass_Gamzxz * Gamzxz)
          - (ass_Gamxzz * Gamxxx + ass_Gamyzz * Gamyxx + ass_Gamzzz * Gamzxx);

    Rxzyz = HLF * (gxzyz + gyzxz - gxyzz - gzzxy)
          + (ass_Gamxyz * Gamxxz + ass_Gamyyz * Gamyxz + ass_Gamzyz * Gamzxz)
          - (ass_Gamxzz * Gamxxy + ass_Gamyzz * Gamyxy + ass_Gamzzz * Gamzxy);

    Ryzyz = HLF * (gyzyz + gyzyz - gyyzz - gzzyy)
          + (ass_Gamxyz * Gamxyz + ass_Gamyyz * Gamyyz + ass_Gamzyz * Gamzyz)
          - (ass_Gamxzz * Gamxyy + ass_Gamyzz * Gamyyy + ass_Gamzzz * Gamzyy);
}

// ADM Ricci tensor: R_ij = gup^kl * R_ikjl
__device__ __forceinline__ void d_adm_ricci(
    float gupxx, float gupxy, float gupxz,
    float gupyy, float gupyz, float gupzz,
    float Rxyxy, float Rxyxz, float Rxyyz,
    float Rxzxz, float Rxzyz, float Ryzyz,
    float& Rxx, float& Rxy, float& Rxz,
    float& Ryy, float& Ryz, float& Rzz
) {
    Rxx = gupyy * Rxyxy + gupyz * Rxyxz + gupyz * Rxyxz + gupzz * Rxzxz;
    Rxy = -gupxy * Rxyxy + gupyz * Rxyyz - gupxz * Rxyxz + gupzz * Rxzyz;
    Rxz = -gupxy * Rxyxz - gupyy * Rxyyz - gupxz * Rxzxz - gupyz * Rxzyz;
    Ryy = gupxx * Rxyxy - gupxz * Rxyyz - gupxz * Rxyyz + gupzz * Ryzyz;
    Ryz = gupxx * Rxyxz + gupxy * Rxyyz - gupxz * Rxzyz - gupyz * Ryzyz;
    Rzz = gupxx * Rxzxz + gupxy * Rxzyz + gupxy * Rxzyz + gupyy * Ryzyz;
}

// ============================================================
// Inline device function: compute Christoffel symbols and Ricci
// tensor from metric arrays at a single grid point.
// The metric arrays use the convention: dxx = gxx - 1 (tilde metric).
// Works with any metric arrays (BSSN physical or ADM).
// ============================================================
template<int GW>
__device__ __forceinline__ void d_adm_ricci_gamma_point(
    const int ex[3], const int pex[3],
    int i, int j, int k, size_t idx,
    const float* X, const float* Y, const float* Z,
    const float* dxx, const float* gxy, const float* gxz,
    const float* dyy, const float* gyz, const float* dzz,
    float& Gamxxx, float& Gamxxy, float& Gamxxz,
    float& Gamxyy, float& Gamxyz, float& Gamxzz,
    float& Gamyxx, float& Gamyxy, float& Gamyxz,
    float& Gamyyy, float& Gamyyz, float& Gamyzz,
    float& Gamzxx, float& Gamzxy, float& Gamzxz,
    float& Gamzyy, float& Gamzyz, float& Gamzzz,
    float& Rxx, float& Rxy, float& Rxz,
    float& Ryy, float& Ryz, float& Rzz,
    int symmetry
) {
    const float SYM = 1.0;
    const float ANTI = -1.0;
    const float ONE = 1.0;

    // First derivatives of metric (using d_fderivs_point_gw with padded arrays)
    float gxxx, gxxy, gxxz;
    d_fderivs_point_gw<GW>(ex, pex, dxx, &gxxx, &gxxy, &gxxz, X, Y, Z, SYM,  SYM,  SYM,  symmetry, 0, i, j, k);

    float gxyx, gxyy, gxyz;
    d_fderivs_point_gw<GW>(ex, pex, gxy, &gxyx, &gxyy, &gxyz, X, Y, Z, ANTI, ANTI, SYM,  symmetry, 0, i, j, k);

    float gxzx, gxzy, gxzz;
    d_fderivs_point_gw<GW>(ex, pex, gxz, &gxzx, &gxzy, &gxzz, X, Y, Z, ANTI, SYM,  ANTI, symmetry, 0, i, j, k);

    float gyyx, gyyy, gyyz;
    d_fderivs_point_gw<GW>(ex, pex, dyy, &gyyx, &gyyy, &gyyz, X, Y, Z, SYM,  SYM,  SYM,  symmetry, 0, i, j, k);

    float gyzx, gyzy, gyzz;
    d_fderivs_point_gw<GW>(ex, pex, gyz, &gyzx, &gyzy, &gyzz, X, Y, Z, SYM,  ANTI, ANTI, symmetry, 0, i, j, k);

    float gzzx, gzzy, gzzz;
    d_fderivs_point_gw<GW>(ex, pex, dzz, &gzzx, &gzzy, &gzzz, X, Y, Z, SYM,  SYM,  SYM,  symmetry, 0, i, j, k);

    // Kind 1 connection (Christoffel of first kind)
    float ass_Gamxxx, ass_Gamxxy, ass_Gamxxz;
    float ass_Gamxyy, ass_Gamxyz, ass_Gamxzz;
    float ass_Gamyxx, ass_Gamyxy, ass_Gamyxz;
    float ass_Gamyyy, ass_Gamyyz, ass_Gamyzz;
    float ass_Gamzxx, ass_Gamzxy, ass_Gamzxz;
    float ass_Gamzyy, ass_Gamzyz, ass_Gamzzz;

    d_kind1_connection(
        gxxx, gxyx, gxzx, gyyx, gyzx, gzzx,
        gxxy, gxyy, gxzy, gyyy, gyzy, gzzy,
        gxxz, gxyz, gxzz, gyyz, gyzz, gzzz,
        ass_Gamxxx, ass_Gamxxy, ass_Gamxxz,
        ass_Gamxyy, ass_Gamxyz, ass_Gamxzz,
        ass_Gamyxx, ass_Gamyxy, ass_Gamyxz,
        ass_Gamyyy, ass_Gamyyz, ass_Gamyzz,
        ass_Gamzxx, ass_Gamzxy, ass_Gamzxz,
        ass_Gamzyy, ass_Gamzyz, ass_Gamzzz
    );

    // Load physical metric at this point: g_phys = dxx + 1
    float l_gxx = dxx[idx] + ONE;
    float l_gyy = dyy[idx] + ONE;
    float l_gzz = dzz[idx] + ONE;
    float l_gxy = gxy[idx];
    float l_gxz = gxz[idx];
    float l_gyz = gyz[idx];

    float detG = l_gxx * l_gyy * l_gzz + l_gxy * l_gyz * l_gxz + l_gxz * l_gxy * l_gyz
                - l_gxz * l_gyy * l_gxz - l_gxy * l_gxy * l_gzz - l_gxx * l_gyz * l_gyz;

    float gupxx =  (l_gyy * l_gzz - l_gyz * l_gyz) / detG;
    float gupxy = -(l_gxy * l_gzz - l_gyz * l_gxz) / detG;
    float gupxz =  (l_gxy * l_gyz - l_gyy * l_gxz) / detG;
    float gupyy =  (l_gxx * l_gzz - l_gxz * l_gxz) / detG;
    float gupyz = -(l_gxx * l_gyz - l_gxy * l_gxz) / detG;
    float gupzz =  (l_gxx * l_gyy - l_gxy * l_gxy) / detG;

    // Kind 2 connection (Christoffel of second kind)
    d_kind2_connection(
        gupxx, gupxy, gupxz, gupyy, gupyz, gupzz,
        ass_Gamxxx, ass_Gamxxy, ass_Gamxxz,
        ass_Gamxyy, ass_Gamxyz, ass_Gamxzz,
        ass_Gamyxx, ass_Gamyxy, ass_Gamyxz,
        ass_Gamyyy, ass_Gamyyz, ass_Gamyzz,
        ass_Gamzxx, ass_Gamzxy, ass_Gamzxz,
        ass_Gamzyy, ass_Gamzyz, ass_Gamzzz,
        Gamxxx, Gamxxy, Gamxxz,
        Gamxyy, Gamxyz, Gamxzz,
        Gamyxx, Gamyxy, Gamyxz,
        Gamyyy, Gamyyz, Gamyzz,
        Gamzxx, Gamzxy, Gamzxz,
        Gamzyy, Gamzyz, Gamzzz
    );

    // Second derivatives of metric
    float gxxxx, gxxxy, gxxxz, gxxyy, gxxyz, gxxzz;
    d_fdderivs_point_gw<GW>(ex, pex, dxx, &gxxxx, &gxxxy, &gxxxz, &gxxyy, &gxxyz, &gxxzz, X, Y, Z, SYM,  SYM,  SYM,  symmetry, 0, i, j, k);

    float gxyxx, gxyxy, gxyxz, gxyyy, gxyyz, gxyzz;
    d_fdderivs_point_gw<GW>(ex, pex, gxy, &gxyxx, &gxyxy, &gxyxz, &gxyyy, &gxyyz, &gxyzz, X, Y, Z, ANTI, ANTI, SYM,  symmetry, 0, i, j, k);

    float gxzxx, gxzxy, gxzxz, gxzyy, gxzyz, gxzzz;
    d_fdderivs_point_gw<GW>(ex, pex, gxz, &gxzxx, &gxzxy, &gxzxz, &gxzyy, &gxzyz, &gxzzz, X, Y, Z, ANTI, SYM,  ANTI, symmetry, 0, i, j, k);

    float gyyxx, gyyxy, gyyxz, gyyyy, gyyyz, gyyzz;
    d_fdderivs_point_gw<GW>(ex, pex, dyy, &gyyxx, &gyyxy, &gyyxz, &gyyyy, &gyyyz, &gyyzz, X, Y, Z, SYM,  SYM,  SYM,  symmetry, 0, i, j, k);

    float gyzxx, gyzxy, gyzxz, gyzyy, gyzyz, gyzzz;
    d_fdderivs_point_gw<GW>(ex, pex, gyz, &gyzxx, &gyzxy, &gyzxz, &gyzyy, &gyzyz, &gyzzz, X, Y, Z, SYM,  ANTI, ANTI, symmetry, 0, i, j, k);

    float gzzxx, gzzxy, gzzxz, gzzyy, gzzyz, gzzzz;
    d_fdderivs_point_gw<GW>(ex, pex, dzz, &gzzxx, &gzzxy, &gzzxz, &gzzyy, &gzzyz, &gzzzz, X, Y, Z, SYM,  SYM,  SYM,  symmetry, 0, i, j, k);

    // Riemann tensor
    float Rxyxy, Rxyxz, Rxyyz, Rxzxz, Rxzyz, Ryzyz;
    d_adm_riemann(
        gxxxx, gxxxy, gxxxz, gxxyy, gxxyz, gxxzz,
        gxyxx, gxyxy, gxyxz, gxyyy, gxyyz, gxyzz,
        gxzxx, gxzxy, gxzxz, gxzyy, gxzyz, gxzzz,
        gyyxx, gyyxy, gyyxz, gyyyy, gyyyz, gyyzz,
        gyzxx, gyzxy, gyzxz, gyzyy, gyzyz, gyzzz,
        gzzxx, gzzxy, gzzxz, gzzyy, gzzyz, gzzzz,
        Gamxxx, Gamxxy, Gamxxz, Gamxyy, Gamxyz, Gamxzz,
        Gamyxx, Gamyxy, Gamyxz, Gamyyy, Gamyyz, Gamyzz,
        Gamzxx, Gamzxy, Gamzxz, Gamzyy, Gamzyz, Gamzzz,
        ass_Gamxxx, ass_Gamxxy, ass_Gamxxz,
        ass_Gamxyy, ass_Gamxyz, ass_Gamxzz,
        ass_Gamyxx, ass_Gamyxy, ass_Gamyxz,
        ass_Gamyyy, ass_Gamyyz, ass_Gamyzz,
        ass_Gamzxx, ass_Gamzxy, ass_Gamzxz,
        ass_Gamzyy, ass_Gamzyz, ass_Gamzzz,
        Rxyxy, Rxyxz, Rxyyz, Rxzxz, Rxzyz, Ryzyz
    );

    // Ricci tensor
    d_adm_ricci(
        gupxx, gupxy, gupxz, gupyy, gupyz, gupzz,
        Rxyxy, Rxyxz, Rxyyz, Rxzxz, Rxzyz, Ryzyz,
        Rxx, Rxy, Rxz, Ryy, Ryz, Rzz
    );
}

// ============================================================
// Shell variant: compute Christoffel and Ricci at one point
// using shell-coordinate derivatives (crho, sigma, R).
// ============================================================
template<int GW>
__device__ __forceinline__ void d_adm_ricci_gamma_point_ss(
    const int ex[3], const int pex[3],
    int i, int j, int k, size_t idx,
    const float* crho, const float* sigma, const float* Rcoord,
    const float* dxx, const float* gxy, const float* gxz,
    const float* dyy, const float* gyz, const float* dzz,
    float& Gamxxx, float& Gamxxy, float& Gamxxz,
    float& Gamxyy, float& Gamxyz, float& Gamxzz,
    float& Gamyxx, float& Gamyxy, float& Gamyxz,
    float& Gamyyy, float& Gamyyz, float& Gamyzz,
    float& Gamzxx, float& Gamzxy, float& Gamzxz,
    float& Gamzyy, float& Gamzyz, float& Gamzzz,
    float& Rxx, float& Rxy, float& Rxz,
    float& Ryy, float& Ryz, float& Rzz,
    int symmetry, int sst
) {
    const float SYM = 1.0;
    const float ANTI = -1.0;
    const float ONE = 1.0;

    // First derivatives using shell stencil
    float gxxx, gxxy, gxxz;
    d_fderivs_sh_point_gw<GW>(ex, pex, dxx, &gxxx, &gxxy, &gxxz, crho, sigma, Rcoord,
                               SYM, SYM, SYM, symmetry, 0, sst, i, j, k);

    float gxyx, gxyy, gxyz;
    d_fderivs_sh_point_gw<GW>(ex, pex, gxy, &gxyx, &gxyy, &gxyz, crho, sigma, Rcoord,
                               ANTI, ANTI, SYM, symmetry, 0, sst, i, j, k);

    float gxzx, gxzy, gxzz;
    d_fderivs_sh_point_gw<GW>(ex, pex, gxz, &gxzx, &gxzy, &gxzz, crho, sigma, Rcoord,
                               ANTI, SYM, ANTI, symmetry, 0, sst, i, j, k);

    float gyyx, gyyy, gyyz;
    d_fderivs_sh_point_gw<GW>(ex, pex, dyy, &gyyx, &gyyy, &gyyz, crho, sigma, Rcoord,
                               SYM, SYM, SYM, symmetry, 0, sst, i, j, k);

    float gyzx, gyzy, gyzz;
    d_fderivs_sh_point_gw<GW>(ex, pex, gyz, &gyzx, &gyzy, &gyzz, crho, sigma, Rcoord,
                               SYM, ANTI, ANTI, symmetry, 0, sst, i, j, k);

    float gzzx, gzzy, gzzz;
    d_fderivs_sh_point_gw<GW>(ex, pex, dzz, &gzzx, &gzzy, &gzzz, crho, sigma, Rcoord,
                               SYM, SYM, SYM, symmetry, 0, sst, i, j, k);

    // Kind 1 connection (same algebra)
    float ass_Gamxxx, ass_Gamxxy, ass_Gamxxz;
    float ass_Gamxyy, ass_Gamxyz, ass_Gamxzz;
    float ass_Gamyxx, ass_Gamyxy, ass_Gamyxz;
    float ass_Gamyyy, ass_Gamyyz, ass_Gamyzz;
    float ass_Gamzxx, ass_Gamzxy, ass_Gamzxz;
    float ass_Gamzyy, ass_Gamzyz, ass_Gamzzz;

    d_kind1_connection(
        gxxx, gxyx, gxzx, gyyx, gyzx, gzzx,
        gxxy, gxyy, gxzy, gyyy, gyzy, gzzy,
        gxxz, gxyz, gxzz, gyyz, gyzz, gzzz,
        ass_Gamxxx, ass_Gamxxy, ass_Gamxxz,
        ass_Gamxyy, ass_Gamxyz, ass_Gamxzz,
        ass_Gamyxx, ass_Gamyxy, ass_Gamyxz,
        ass_Gamyyy, ass_Gamyyz, ass_Gamyzz,
        ass_Gamzxx, ass_Gamzxy, ass_Gamzxz,
        ass_Gamzyy, ass_Gamzyz, ass_Gamzzz
    );

    // Metric and inverse
    float l_gxx = dxx[idx] + ONE;
    float l_gyy = dyy[idx] + ONE;
    float l_gzz = dzz[idx] + ONE;
    float l_gxy = gxy[idx];
    float l_gxz = gxz[idx];
    float l_gyz = gyz[idx];

    float detG = l_gxx * l_gyy * l_gzz + l_gxy * l_gyz * l_gxz + l_gxz * l_gxy * l_gyz
                - l_gxz * l_gyy * l_gxz - l_gxy * l_gxy * l_gzz - l_gxx * l_gyz * l_gyz;

    float gupxx =  (l_gyy * l_gzz - l_gyz * l_gyz) / detG;
    float gupxy = -(l_gxy * l_gzz - l_gyz * l_gxz) / detG;
    float gupxz =  (l_gxy * l_gyz - l_gyy * l_gxz) / detG;
    float gupyy =  (l_gxx * l_gzz - l_gxz * l_gxz) / detG;
    float gupyz = -(l_gxx * l_gyz - l_gxy * l_gxz) / detG;
    float gupzz =  (l_gxx * l_gyy - l_gxy * l_gxy) / detG;

    // Kind 2 connection
    d_kind2_connection(
        gupxx, gupxy, gupxz, gupyy, gupyz, gupzz,
        ass_Gamxxx, ass_Gamxxy, ass_Gamxxz,
        ass_Gamxyy, ass_Gamxyz, ass_Gamxzz,
        ass_Gamyxx, ass_Gamyxy, ass_Gamyxz,
        ass_Gamyyy, ass_Gamyyz, ass_Gamyzz,
        ass_Gamzxx, ass_Gamzxy, ass_Gamzxz,
        ass_Gamzyy, ass_Gamzyz, ass_Gamzzz,
        Gamxxx, Gamxxy, Gamxxz,
        Gamxyy, Gamxyz, Gamxzz,
        Gamyxx, Gamyxy, Gamyxz,
        Gamyyy, Gamyyz, Gamyzz,
        Gamzxx, Gamzxy, Gamzxz,
        Gamzyy, Gamzyz, Gamzzz
    );

    // Second derivatives using shell stencil
    float gxxxx, gxxxy, gxxxz, gxxyy, gxxyz, gxxzz;
    d_fdderivs_sh_point_gw<GW>(ex, pex, dxx,
        &gxxxx, &gxxxy, &gxxxz, &gxxyy, &gxxyz, &gxxzz,
        crho, sigma, Rcoord,
        SYM, SYM, SYM, symmetry, 0, sst, i, j, k);

    float gxyxx, gxyxy, gxyxz, gxyyy, gxyyz, gxyzz;
    d_fdderivs_sh_point_gw<GW>(ex, pex, gxy,
        &gxyxx, &gxyxy, &gxyxz, &gxyyy, &gxyyz, &gxyzz,
        crho, sigma, Rcoord,
        ANTI, ANTI, SYM, symmetry, 0, sst, i, j, k);

    float gxzxx, gxzxy, gxzxz, gxzyy, gxzyz, gxzzz;
    d_fdderivs_sh_point_gw<GW>(ex, pex, gxz,
        &gxzxx, &gxzxy, &gxzxz, &gxzyy, &gxzyz, &gxzzz,
        crho, sigma, Rcoord,
        ANTI, SYM, ANTI, symmetry, 0, sst, i, j, k);

    float gyyxx, gyyxy, gyyxz, gyyyy, gyyyz, gyyzz;
    d_fdderivs_sh_point_gw<GW>(ex, pex, dyy,
        &gyyxx, &gyyxy, &gyyxz, &gyyyy, &gyyyz, &gyyzz,
        crho, sigma, Rcoord,
        SYM, SYM, SYM, symmetry, 0, sst, i, j, k);

    float gyzxx, gyzxy, gyzxz, gyzyy, gyzyz, gyzzz;
    d_fdderivs_sh_point_gw<GW>(ex, pex, gyz,
        &gyzxx, &gyzxy, &gyzxz, &gyzyy, &gyzyz, &gyzzz,
        crho, sigma, Rcoord,
        SYM, ANTI, ANTI, symmetry, 0, sst, i, j, k);

    float gzzxx, gzzxy, gzzxz, gzzyy, gzzyz, gzzzz;
    d_fdderivs_sh_point_gw<GW>(ex, pex, dzz,
        &gzzxx, &gzzxy, &gzzxz, &gzzyy, &gzzyz, &gzzzz,
        crho, sigma, Rcoord,
        SYM, SYM, SYM, symmetry, 0, sst, i, j, k);

    // Riemann
    float Rxyxy, Rxyxz, Rxyyz, Rxzxz, Rxzyz, Ryzyz;
    d_adm_riemann(
        gxxxx, gxxxy, gxxxz, gxxyy, gxxyz, gxxzz,
        gxyxx, gxyxy, gxyxz, gxyyy, gxyyz, gxyzz,
        gxzxx, gxzxy, gxzxz, gxzyy, gxzyz, gxzzz,
        gyyxx, gyyxy, gyyxz, gyyyy, gyyyz, gyyzz,
        gyzxx, gyzxy, gyzxz, gyzyy, gyzyz, gyzzz,
        gzzxx, gzzxy, gzzxz, gzzyy, gzzyz, gzzzz,
        Gamxxx, Gamxxy, Gamxxz, Gamxyy, Gamxyz, Gamxzz,
        Gamyxx, Gamyxy, Gamyxz, Gamyyy, Gamyyz, Gamyzz,
        Gamzxx, Gamzxy, Gamzxz, Gamzyy, Gamzyz, Gamzzz,
        ass_Gamxxx, ass_Gamxxy, ass_Gamxxz,
        ass_Gamxyy, ass_Gamxyz, ass_Gamxzz,
        ass_Gamyxx, ass_Gamyxy, ass_Gamyxz,
        ass_Gamyyy, ass_Gamyyz, ass_Gamyzz,
        ass_Gamzxx, ass_Gamzxy, ass_Gamzxz,
        ass_Gamzyy, ass_Gamzyz, ass_Gamzzz,
        Rxyxy, Rxyxz, Rxyyz, Rxzxz, Rxzyz, Ryzyz
    );

    // Ricci
    d_adm_ricci(
        gupxx, gupxy, gupxz, gupyy, gupyz, gupzz,
        Rxyxy, Rxyxz, Rxyyz, Rxzxz, Rxzyz, Ryzyz,
        Rxx, Rxy, Rxz, Ryy, Ryz, Rzz
    );
}

#endif // ADM_RICCI_GAMMA_GPU_CUH
