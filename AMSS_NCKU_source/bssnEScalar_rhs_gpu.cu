#include "macrodef.h"
#include "bssn_rhs.h"
#include "scalar_rhs.h"
#include "bssnEScalar_rhs_gpu.cuh"

#include "bssn_rhs_gpu.cuh"
#include "diff_new_gpu.cuh"
#include "diff_new_sh_gpu.cuh"
#include "kodiss_gpu.cuh"
#include "kodiss_sh_gpu.cuh"
#include "lopsidediff_gpu.cuh"
#include "point_diff_new_sh_gpu.cuh"
#include "ricci_gamma.h"
#include "bssn_constraint.h"

#include <cuda_runtime.h>

// Forward declaration of smem-tiled advection kernel (defined in bssn_rhs_gpu.cu)
template<int GW>
__global__ void bssn_advection_dissipation_smem_kernel(
    const int ex0, const int ex1, const int ex2,
    const int pex0, const int pex1, const int pex2,
    const int symmetry, const int lev, const double eps,
    const double* __restrict__ X, const double* __restrict__ Y, const double* __restrict__ Z,
    const double* __restrict__ betax, const double* __restrict__ betay, const double* __restrict__ betaz,
    const double* __restrict__ dxx, const double* __restrict__ gxy, const double* __restrict__ gxz,
    const double* __restrict__ dyy, const double* __restrict__ gyz, const double* __restrict__ dzz,
    const double* __restrict__ Axx, const double* __restrict__ Axy, const double* __restrict__ Axz,
    const double* __restrict__ Ayy, const double* __restrict__ Ayz, const double* __restrict__ Azz,
    const double* __restrict__ chi, const double* __restrict__ trK,
    const double* __restrict__ Gamx, const double* __restrict__ Gamy, const double* __restrict__ Gamz,
    const double* __restrict__ Lap,
    const double* __restrict__ dtSfx, const double* __restrict__ dtSfy, const double* __restrict__ dtSfz,
    double* __restrict__ gxx_rhs, double* __restrict__ gxy_rhs, double* __restrict__ gxz_rhs,
    double* __restrict__ gyy_rhs, double* __restrict__ gyz_rhs, double* __restrict__ gzz_rhs,
    double* __restrict__ Axx_rhs, double* __restrict__ Axy_rhs, double* __restrict__ Axz_rhs,
    double* __restrict__ Ayy_rhs, double* __restrict__ Ayz_rhs, double* __restrict__ Azz_rhs,
    double* __restrict__ chi_rhs, double* __restrict__ trK_rhs,
    double* __restrict__ Gamx_rhs, double* __restrict__ Gamy_rhs, double* __restrict__ Gamz_rhs,
    double* __restrict__ Lap_rhs,
    double* __restrict__ betax_rhs, double* __restrict__ betay_rhs, double* __restrict__ betaz_rhs,
    double* __restrict__ dtSfx_rhs, double* __restrict__ dtSfy_rhs, double* __restrict__ dtSfz_rhs,
    const double* __restrict__ Sphi, const double* __restrict__ Spi,
    double* __restrict__ Sphi_rhs, double* __restrict__ Spi_rhs
);

// BH data globals (defined in transpbh.C, used by fused eval kernel)
extern int BHN;
extern double Mass[3];
extern double PBH[9];

// Gauge constants (matching bssn_rhs_gpu.cu)
constexpr double FF = 0.75;
constexpr double eta = 2.0;

extern "C" {
#ifdef fortran1
void set_escalar_parameter(double&, double&, double&, double&, double&);
#endif
#ifdef fortran2
void SET_ESCALAR_PARAMETER(double&, double&, double&, double&, double&);
#endif
#ifdef fortran3
void set_escalar_parameter_(double&, double&, double&, double&, double&);
#endif
}

static inline void load_escalar_parameters(double& a2, double& phi0, double& r0, double& sigma0, double& l2)
{
#ifdef fortran1
    set_escalar_parameter(a2, phi0, r0, sigma0, l2);
#endif
#ifdef fortran2
    SET_ESCALAR_PARAMETER(a2, phi0, r0, sigma0, l2);
#endif
#ifdef fortran3
    set_escalar_parameter_(a2, phi0, r0, sigma0, l2);
#endif
}

template<int GW>
__global__ void scalar_rhs_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1, int pex2,
    const double* __restrict__ X, const double* __restrict__ Y, const double* __restrict__ Z,
    const double* __restrict__ Sphi, const double* __restrict__ Spi,
    double* __restrict__ Sphi_rhs, double* __restrict__ Spi_rhs,
    int symmetry, int lev, double eps)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    const int idx = IDX3D_PAD(i, j, k, pex0, pex1);
    const int ex[3] = {ex0, ex1, ex2};
    const int pex[3] = {pex0, pex1, pex2};

    double fxx, fxy, fxz, fyy, fyz, fzz;
    d_fdderivs_point_gw<GW>(ex, pex, Sphi, &fxx, &fxy, &fxz, &fyy, &fyz, &fzz,
                            X, Y, Z, 1.0, 1.0, 1.0, symmetry, 0, i, j, k);

    double rhs_phi = Spi[idx];
    double rhs_pi = fxx + fyy + fzz;
    if (eps > 0.0) {
        rhs_phi += d_kodis_point<GW>(ex, pex, Sphi, X, Y, Z, 1.0, 1.0, 1.0, symmetry, eps, i, j, k);
        rhs_pi += d_kodis_point<GW>(ex, pex, Spi, X, Y, Z, 1.0, 1.0, 1.0, symmetry, eps, i, j, k);
    }
    Sphi_rhs[idx] = rhs_phi;
    Spi_rhs[idx] = rhs_pi;
}

template<int GW>
__global__ void scalar_rhs_ss_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1, int pex2,
    const double* __restrict__ crho, const double* __restrict__ sigma, const double* __restrict__ R,
    const double* __restrict__ drhodx, const double* __restrict__ drhody, const double* __restrict__ drhodz,
    const double* __restrict__ dsigmadx, const double* __restrict__ dsigmady, const double* __restrict__ dsigmadz,
    const double* __restrict__ dRdx, const double* __restrict__ dRdy, const double* __restrict__ dRdz,
    const double* __restrict__ drhodxx, const double* __restrict__ drhodxy, const double* __restrict__ drhodxz,
    const double* __restrict__ drhodyy, const double* __restrict__ drhodyz, const double* __restrict__ drhodzz,
    const double* __restrict__ dsigmadxx, const double* __restrict__ dsigmadxy, const double* __restrict__ dsigmadxz,
    const double* __restrict__ dsigmadyy, const double* __restrict__ dsigmadyz, const double* __restrict__ dsigmadzz,
    const double* __restrict__ dRdxx, const double* __restrict__ dRdxy, const double* __restrict__ dRdxz,
    const double* __restrict__ dRdyy, const double* __restrict__ dRdyz, const double* __restrict__ dRdzz,
    const double* __restrict__ Sphi, const double* __restrict__ Spi,
    double* __restrict__ Sphi_rhs, double* __restrict__ Spi_rhs,
    int symmetry, int lev, double eps, int sst)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    const int idx = IDX3D_PAD(i, j, k, pex0, pex1);
    const int ex[3] = {ex0, ex1, ex2};
    const int pex[3] = {pex0, pex1, pex2};

    double fxx, fxy, fxz, fyy, fyz, fzz;
    d_point_fdderivs_shc_gw<GW>(ex, pex, Sphi, &fxx, &fxy, &fxz, &fyy, &fyz, &fzz,
                                crho, sigma, R, 1.0, 1.0, 1.0, symmetry, 0, sst,
                                drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
                                drhodxx, drhodxy, drhodxz, drhodyy, drhodyz, drhodzz,
                                dsigmadxx, dsigmadxy, dsigmadxz, dsigmadyy, dsigmadyz, dsigmadzz,
                                dRdxx, dRdxy, dRdxz, dRdyy, dRdyz, dRdzz, i, j, k);

    double rhs_phi = Spi[idx];
    double rhs_pi = fxx + fyy + fzz;
    if (eps > 0.0) {
        rhs_phi += d_kodis_sh_point<GW>(ex, pex, Sphi, crho, sigma, R, 1.0, 1.0, 1.0, symmetry, eps, sst, i, j, k);
        rhs_pi += d_kodis_sh_point<GW>(ex, pex, Spi, crho, sigma, R, 1.0, 1.0, 1.0, symmetry, eps, sst, i, j, k);
    }
    Sphi_rhs[idx] = rhs_phi;
    Spi_rhs[idx] = rhs_pi;
}

template<int GW>
__launch_bounds__(256, 2)
__global__ void escalar_matter_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1, int pex2,
    const double* __restrict__ X, const double* __restrict__ Y, const double* __restrict__ Z,
    const double* __restrict__ chi, const double* __restrict__ trK,
    const double* __restrict__ dxx, const double* __restrict__ gxy, const double* __restrict__ gxz,
    const double* __restrict__ dyy, const double* __restrict__ gyz, const double* __restrict__ dzz,
    const double* __restrict__ Gamx, const double* __restrict__ Gamy, const double* __restrict__ Gamz,
    const double* __restrict__ Lap,
    const double* __restrict__ Sphi, const double* __restrict__ Spi,
    double* __restrict__ Sphi_rhs, double* __restrict__ Spi_rhs,
    double* __restrict__ rho, double* __restrict__ Sx, double* __restrict__ Sy, double* __restrict__ Sz,
    double* __restrict__ Sxx, double* __restrict__ Sxy, double* __restrict__ Sxz,
    double* __restrict__ Syy, double* __restrict__ Syz, double* __restrict__ Szz,
    double a2, int symmetry, int lev)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    int pdims[3] = {pex0, pex1, pex2};
    double dX = X[1] - X[0]; double dY = Y[1] - Y[0]; double dZ = Z[1] - Z[0];

    int imax = ex0 - 1; int jmax = ex1 - 1; int kmax = ex2 - 1;
    int imin = 0, jmin = 0, kmin = 0;
    constexpr int ORD = GW - 1;
    if (symmetry > 0 && fabs(Z[0]) < dZ) kmin = -ORD;
    if (symmetry > 1 && fabs(X[0]) < dX) imin = -ORD;
    if (symmetry > 1 && fabs(Y[0]) < dY) jmin = -ORD;

    int block_i = blockIdx.x * blockDim.x;
    int block_j = blockIdx.y * blockDim.y;
    int block_k = blockIdx.z * blockDim.z;

    bool is_valid = (i < ex0 && j < ex1 && k < ex2);
    int idx = is_valid ? IDX3D_PAD(i, j, k, pex0, pex1) : 0;

    // Shared memory: 3 tiles for chi, Lap, Sphi
    extern __shared__ double smem_raw[];
    double (*smem3)[TileParams<GW>::Z][TileParams<GW>::Y][TileParams<GW>::X] =
        reinterpret_cast<double(*)[TileParams<GW>::Z][TileParams<GW>::Y][TileParams<GW>::X]>(smem_raw);

    // Load chi + Lap + Sphi into shared memory
    load_3_fields_to_smem<GW>(smem3, chi, Lap, Sphi, pdims, block_i, block_j, block_k);
    __syncthreads();

    if (!is_valid) return;

    // Compute derivatives from shared memory
    double chix, chiy, chiz;
    double lapx, lapy, lapz;
    double kx, ky, kz;
    double fxx, fxy, fxz, fyy, fyz, fzz;

    compute_first_derivs_smem<GW>(smem3[0], &chix, &chiy, &chiz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
    compute_first_derivs_smem<GW>(smem3[1], &lapx, &lapy, &lapz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
    compute_all_derivs_smem<GW>(smem3[2], &kx, &ky, &kz, &fxx, &fxy, &fxz, &fyy, &fyz, &fzz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);

    const double gxx = dxx[idx] + 1.0;
    const double gyy = dyy[idx] + 1.0;
    const double gzz = dzz[idx] + 1.0;
    double gupxx, gupxy, gupxz, gupyy, gupyz, gupzz;
    d_inverse_metric(gxx, gxy[idx], gxz[idx], gyy, gyz[idx], gzz, gupxx, gupxy, gupxz, gupyy, gupyz, gupzz);

    const double alpn1 = Lap[idx] + 1.0;
    const double chin1 = chi[idx] + 1.0;
    const double inv_chin1 = 1.0 / chin1;

    const double grad_term = gupxx * fxx + gupyy * fyy + gupzz * fzz
                           + 2.0 * (gupxy * fxy + gupxz * fxz + gupyz * fyz);
    const double gamma_grad =
        (Gamx[idx] + 0.5 * inv_chin1 * (gupxx * chix + gupxy * chiy + gupxz * chiz)) * kx +
        (Gamy[idx] + 0.5 * inv_chin1 * (gupxy * chix + gupyy * chiy + gupyz * chiz)) * ky +
        (Gamz[idx] + 0.5 * inv_chin1 * (gupxz * chix + gupyz * chiy + gupzz * chiz)) * kz;
    const double lapse_grad =
        gupxx * lapx * kx + gupxy * lapx * ky + gupxz * lapx * kz +
        gupxy * lapy * kx + gupyy * lapy * ky + gupyz * lapy * kz +
        gupxz * lapz * kx + gupyz * lapz * ky + gupzz * lapz * kz;

    double V, dVdSphi;
    d_frpotential(Sphi[idx], a2, V, dVdSphi);

    Sphi_rhs[idx] = alpn1 * Spi[idx];
    Spi_rhs[idx] = (alpn1 * (grad_term - gamma_grad) + lapse_grad) * chin1
                 + alpn1 * (trK[idx] * Spi[idx] - dVdSphi);

    const double grad_energy = chin1 * (0.5 * (gupxx * kx * kx + gupyy * ky * ky + gupzz * kz * kz)
                             + gupxy * kx * ky + gupxz * kx * kz + gupyz * ky * kz);
    const double spi = Spi[idx];
    const double local_rho = grad_energy + 0.5 * spi * spi + V;
    const double press_part = (local_rho - spi * spi) / chin1;

    rho[idx] = local_rho;
    Sx[idx] = -spi * kx;
    Sy[idx] = -spi * ky;
    Sz[idx] = -spi * kz;
    Sxx[idx] = kx * kx - press_part * gxx;
    Sxy[idx] = kx * ky - press_part * gxy[idx];
    Sxz[idx] = kx * kz - press_part * gxz[idx];
    Syy[idx] = ky * ky - press_part * gyy;
    Syz[idx] = ky * kz - press_part * gyz[idx];
    Szz[idx] = kz * kz - press_part * gzz;
}

// Fused kernel: escalar_matter + bssn_rhs_eval.
// Computes scalar field matter sources in registers and uses them inline
// for BSSN eval, eliminating 1 kernel launch and 10 global memory round-trips.
template<int GW, int GAUGE_PARAM>
__launch_bounds__(256, 1)
__global__ void bssn_rhs_eval_escalar_kernel(
    const int ex0, const int ex1, const int ex2,
    const int pex0, const int pex1, const int pex2,
    const int symmetry, const int lev,
    const int BHN,
    const double Porg1, const double Porg2, const double Porg3,
    const double Porg4, const double Porg5, const double Porg6,
    const double Mass1, const double Mass2,
    const double* __restrict__ X, const double* __restrict__ Y, const double* __restrict__ Z,
    const double* __restrict__ chi, const double* __restrict__ trK,
    const double* __restrict__ dxx, const double* __restrict__ gxy, const double* __restrict__ gxz,
    const double* __restrict__ dyy, const double* __restrict__ gyz, const double* __restrict__ dzz,
    const double* __restrict__ Axx, const double* __restrict__ Axy, const double* __restrict__ Axz,
    const double* __restrict__ Ayy, const double* __restrict__ Ayz, const double* __restrict__ Azz,
    const double* __restrict__ Gamx, const double* __restrict__ Gamy, const double* __restrict__ Gamz,
    const double* __restrict__ Lap,
    const double* __restrict__ betax, const double* __restrict__ betay, const double* __restrict__ betaz,
    const double* __restrict__ dtSfx, const double* __restrict__ dtSfy, const double* __restrict__ dtSfz,
    const double* __restrict__ Sphi, const double* __restrict__ Spi,
    double* __restrict__ Sphi_rhs_out, double* __restrict__ Spi_rhs_out,
    double* __restrict__ rho, double* __restrict__ Sx, double* __restrict__ Sy, double* __restrict__ Sz,
    double* __restrict__ Sxx, double* __restrict__ Sxy, double* __restrict__ Sxz,
    double* __restrict__ Syy, double* __restrict__ Syz, double* __restrict__ Szz,
    const double* __restrict__ Gamxxx_in, const double* __restrict__ Gamxxy_in, const double* __restrict__ Gamxxz_in,
    const double* __restrict__ Gamxyy_in, const double* __restrict__ Gamxyz_in, const double* __restrict__ Gamxzz_in,
    const double* __restrict__ Gamyxx_in, const double* __restrict__ Gamyxy_in, const double* __restrict__ Gamyxz_in,
    const double* __restrict__ Gamyyy_in, const double* __restrict__ Gamyyz_in, const double* __restrict__ Gamyzz_in,
    const double* __restrict__ Gamzxx_in, const double* __restrict__ Gamzxy_in, const double* __restrict__ Gamzxz_in,
    const double* __restrict__ Gamzyy_in, const double* __restrict__ Gamzyz_in, const double* __restrict__ Gamzzz_in,
    const double* __restrict__ Rxx_in, const double* __restrict__ Rxy_in, const double* __restrict__ Rxz_in,
    const double* __restrict__ Ryy_in, const double* __restrict__ Ryz_in, const double* __restrict__ Rzz_in,
    double* __restrict__ chi_rhs, double* __restrict__ trK_rhs,
    double* __restrict__ gxx_rhs, double* __restrict__ gxy_rhs, double* __restrict__ gxz_rhs,
    double* __restrict__ gyy_rhs, double* __restrict__ gyz_rhs, double* __restrict__ gzz_rhs,
    double* __restrict__ Axx_rhs, double* __restrict__ Axy_rhs, double* __restrict__ Axz_rhs,
    double* __restrict__ Ayy_rhs, double* __restrict__ Ayz_rhs, double* __restrict__ Azz_rhs,
    double* __restrict__ Gamx_rhs, double* __restrict__ Gamy_rhs, double* __restrict__ Gamz_rhs,
    double* __restrict__ Lap_rhs,
    double* __restrict__ betax_rhs, double* __restrict__ betay_rhs, double* __restrict__ betaz_rhs,
    double* __restrict__ dtSfx_rhs, double* __restrict__ dtSfy_rhs, double* __restrict__ dtSfz_rhs,
    double a2)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    int pdims[3] = {pex0, pex1, pex2};
    double dX = X[1] - X[0]; double dY = Y[1] - Y[0]; double dZ = Z[1] - Z[0];

    int imax = ex0 - 1; int jmax = ex1 - 1; int kmax = ex2 - 1;
    int imin = 0, jmin = 0, kmin = 0;
    constexpr int ORD = GW - 1;
    if (symmetry > 0 && fabs(Z[0]) < dZ) kmin = -ORD;
    if (symmetry > 1 && fabs(X[0]) < dX) imin = -ORD;
    if (symmetry > 1 && fabs(Y[0]) < dY) jmin = -ORD;

    int block_i = blockIdx.x * blockDim.x;
    int block_j = blockIdx.y * blockDim.y;
    int block_k = blockIdx.z * blockDim.z;

    extern __shared__ double smem_raw[];
    double (*smem3)[TileParams<GW>::Z][TileParams<GW>::Y][TileParams<GW>::X] =
        reinterpret_cast<double(*)[TileParams<GW>::Z][TileParams<GW>::Y][TileParams<GW>::X]>(smem_raw);

    // =========================================================================
    // Batch 1: chi, Lap, Sphi → derivatives (needed for matter + BSSN eval)
    // =========================================================================
    load_3_fields_to_smem<GW>(smem3, chi, Lap, Sphi, pdims, block_i, block_j, block_k);
    __syncthreads();

    double chix, chiy, chiz, chixx, chixy, chixz, chiyy, chiyz, chizz;
    compute_all_derivs_smem<GW>(smem3[0], &chix, &chiy, &chiz, &chixx, &chixy, &chixz, &chiyy, &chiyz, &chizz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);

    double Lapx, Lapy, Lapz, fxx_Lap, fxy_Lap, fxz_Lap, fyy_Lap, fyz_Lap, fzz_Lap;
    compute_all_derivs_smem<GW>(smem3[1], &Lapx, &Lapy, &Lapz, &fxx_Lap, &fxy_Lap, &fxz_Lap, &fyy_Lap, &fyz_Lap, &fzz_Lap, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);

    double kx, ky, kz, fxx, fxy, fxz, fyy, fyz, fzz;
    compute_all_derivs_smem<GW>(smem3[2], &kx, &ky, &kz, &fxx, &fxy, &fxz, &fyy, &fyz, &fzz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);

    __syncthreads();

    // =========================================================================
    // Batch 2: betax, betay, betaz → derivatives
    // =========================================================================
    load_3_fields_to_smem<GW>(smem3, betax, betay, betaz, pdims, block_i, block_j, block_k);
    __syncthreads();

    double betaxx, betaxy, betaxz, bx_gxxx, bx_gxyx, bx_gxzx, bx_gyyx, bx_gyzx, bx_gzzx;
    compute_all_derivs_smem<GW>(smem3[0], &betaxx, &betaxy, &betaxz, &bx_gxxx, &bx_gxyx, &bx_gxzx, &bx_gyyx, &bx_gyzx, &bx_gzzx, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);

    double betayx, betayy, betayz, by_gxxy, by_gxyy, by_gxzy, by_gyyy, by_gyzy, by_gzzy;
    compute_all_derivs_smem<GW>(smem3[1], &betayx, &betayy, &betayz, &by_gxxy, &by_gxyy, &by_gxzy, &by_gyyy, &by_gyzy, &by_gzzy, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);

    double betazx, betazy, betazz, bz_gxxz, bz_gxyz, bz_gxzz, bz_gyyz, bz_gyzz, bz_gzzz;
    compute_all_derivs_smem<GW>(smem3[2], &betazx, &betazy, &betazz, &bz_gxxz, &bz_gxyz, &bz_gxzz, &bz_gyyz, &bz_gyzz, &bz_gzzz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);

    __syncthreads();

    // =========================================================================
    // Batch 3: trK only → first derivatives
    // =========================================================================
    load_3_fields_to_smem<GW>(smem3, trK, trK, trK, pdims, block_i, block_j, block_k);
    __syncthreads();

    double Kx, Ky, Kz;
    compute_first_derivs_smem<GW>(smem3[0], &Kx, &Ky, &Kz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);

    // =========================================================================
    // Validity check + point values
    // =========================================================================
    if (i >= ex0 || j >= ex1 || k >= ex2) return;
    int idx = IDX3D_PAD(i, j, k, pex0, pex1);

    const double ONE = 1.0; const double TWO = 2.0; const double F1o3 = 1.0 / 3.0; const double F2o3 = 2.0 / 3.0;
    const double F3o2 = 1.5; const double HALF = 0.5; const double EIGHT = 8.0; const double FOUR = 4.0; const double F16 = 16.0; const double PI = M_PI;

    double val_Lap = Lap[idx]; double val_chi = chi[idx]; double val_trK = trK[idx];
    double alpn1 = val_Lap + ONE; double chin1 = val_chi + ONE;
    double inv_chin1 = 1.0 / chin1;

    double l_gxx = dxx[idx] + ONE; double l_gxy = gxy[idx]; double l_gxz = gxz[idx];
    double l_gyy = dyy[idx] + ONE; double l_gyz = gyz[idx]; double l_gzz = dzz[idx] + ONE;
    double l_Axx = Axx[idx]; double l_Axy = Axy[idx]; double l_Axz = Axz[idx];
    double l_Ayy = Ayy[idx]; double l_Ayz = Ayz[idx]; double l_Azz = Azz[idx];

    double det = l_gxx * l_gyy * l_gzz + TWO * l_gxy * l_gyz * l_gxz - l_gxz * l_gyy * l_gxz - l_gxx * l_gyz * l_gyz - l_gzz * l_gxy * l_gxy;
    double inv_det = 1.0 / det;

    double gupxx = (l_gyy * l_gzz - l_gyz * l_gyz) * inv_det;
    double gupxy = (l_gyz * l_gxz - l_gxy * l_gzz) * inv_det;
    double gupxz = (l_gxy * l_gyz - l_gyy * l_gxz) * inv_det;
    double gupyy = (l_gxx * l_gzz - l_gxz * l_gxz) * inv_det;
    double gupyz = (l_gxy * l_gxz - l_gxx * l_gyz) * inv_det;
    double gupzz = (l_gxx * l_gyy - l_gxy * l_gxy) * inv_det;

    // =========================================================================
    // EScalar matter sources in registers
    // =========================================================================
    double grad_term = gupxx * fxx + gupyy * fyy + gupzz * fzz
                     + 2.0 * (gupxy * fxy + gupxz * fxz + gupyz * fyz);
    double gamma_grad =
        (Gamx[idx] + HALF * inv_chin1 * (gupxx * chix + gupxy * chiy + gupxz * chiz)) * kx +
        (Gamy[idx] + HALF * inv_chin1 * (gupxy * chix + gupyy * chiy + gupyz * chiz)) * ky +
        (Gamz[idx] + HALF * inv_chin1 * (gupxz * chix + gupyz * chiy + gupzz * chiz)) * kz;
    double lapse_grad =
        gupxx * Lapx * kx + gupxy * Lapx * ky + gupxz * Lapx * kz +
        gupxy * Lapy * kx + gupyy * Lapy * ky + gupyz * Lapy * kz +
        gupxz * Lapz * kx + gupyz * Lapz * ky + gupzz * Lapz * kz;

    double V, dVdSphi;
    d_frpotential(Sphi[idx], a2, V, dVdSphi);

    double spi = Spi[idx];
    double Sphi_rhs_val = alpn1 * spi;
    double Spi_rhs_val = (alpn1 * (grad_term - gamma_grad) + lapse_grad) * chin1
                       + alpn1 * (val_trK * spi - dVdSphi);

    double grad_energy = chin1 * (HALF * (gupxx * kx * kx + gupyy * ky * ky + gupzz * kz * kz)
                         + gupxy * kx * ky + gupxz * kx * kz + gupyz * ky * kz);
    double local_rho = grad_energy + HALF * spi * spi + V;
    double press_part = (local_rho - spi * spi) / chin1;

    double local_Sx = -spi * kx;
    double local_Sy = -spi * ky;
    double local_Sz = -spi * kz;
    double local_Sxx = kx * kx - press_part * l_gxx;
    double local_Sxy = kx * ky - press_part * l_gxy;
    double local_Sxz = kx * kz - press_part * l_gxz;
    double local_Syy = ky * ky - press_part * l_gyy;
    double local_Syz = ky * kz - press_part * l_gyz;
    double local_Szz = kz * kz - press_part * l_gzz;

    // =========================================================================
    // BSSN eval (using register-based matter sources)
    // =========================================================================
    double div_beta = betaxx + betayy + betazz;

    chi_rhs[idx] = F2o3 * chin1 * (alpn1 * val_trK - div_beta);

    gxx_rhs[idx] = -TWO * alpn1 * l_Axx - F2o3 * l_gxx * div_beta + TWO * (l_gxx * betaxx + l_gxy * betayx + l_gxz * betazx);
    gyy_rhs[idx] = -TWO * alpn1 * l_Ayy - F2o3 * l_gyy * div_beta + TWO * (l_gxy * betaxy + l_gyy * betayy + l_gyz * betazy);
    gzz_rhs[idx] = -TWO * alpn1 * l_Azz - F2o3 * l_gzz * div_beta + TWO * (l_gxz * betaxz + l_gyz * betayz + l_gzz * betazz);
    gxy_rhs[idx] = -TWO * alpn1 * l_Axy + F1o3 * l_gxy * div_beta + l_gxx * betaxy + l_gxz * betazy + l_gyy * betayx + l_gyz * betazx - l_gxy * betazz;
    gyz_rhs[idx] = -TWO * alpn1 * l_Ayz + F1o3 * l_gyz * div_beta + l_gxy * betaxz + l_gyy * betayz + l_gxz * betaxy + l_gzz * betazy - l_gyz * betaxx;
    gxz_rhs[idx] = -TWO * alpn1 * l_Axz + F1o3 * l_gxz * div_beta + l_gxx * betaxz + l_gxy * betayz + l_gyz * betayx + l_gzz * betazx - l_gxz * betayy;

    double fxx_beta = bx_gxxx + by_gxyy + bz_gxzz;
    double fxy_beta = bx_gxyx + by_gyyy + bz_gyzz;
    double fxz_beta = bx_gxzx + by_gyzy + bz_gzzz;
    double partial_Gamx = F1o3 * (gupxx * fxx_beta + gupxy * fxy_beta + gupxz * fxz_beta)
        + gupxx * bx_gxxx + gupyy * bx_gyyx + gupzz * bx_gzzx
        + TWO * (gupxy * bx_gxyx + gupxz * bx_gxzx + gupyz * bx_gyzx);
    double partial_Gamy = F1o3 * (gupxy * fxx_beta + gupyy * fxy_beta + gupyz * fxz_beta)
        + gupxx * by_gxxy + gupyy * by_gyyy + gupzz * by_gzzy
        + TWO * (gupxy * by_gxyy + gupxz * by_gxzy + gupyz * by_gyzy);
    double partial_Gamz = F1o3 * (gupxz * fxx_beta + gupyz * fxy_beta + gupzz * fxz_beta)
        + gupxx * bz_gxxz + gupyy * bz_gyyz + gupzz * bz_gzzz
        + TWO * (gupxy * bz_gxyz + gupxz * bz_gxzz + gupyz * bz_gyzz);

    double Au_d_xx = gupxx * l_Axx + gupxy * l_Axy + gupxz * l_Axz;
    double Au_d_xy = gupxx * l_Axy + gupxy * l_Ayy + gupxz * l_Ayz;
    double Au_d_xz = gupxx * l_Axz + gupxy * l_Ayz + gupxz * l_Azz;
    double Au_d_yx = gupxy * l_Axx + gupyy * l_Axy + gupyz * l_Axz;
    double Au_d_yy = gupxy * l_Axy + gupyy * l_Ayy + gupyz * l_Ayz;
    double Au_d_yz = gupxy * l_Axz + gupyy * l_Ayz + gupyz * l_Azz;
    double Au_d_zx = gupxz * l_Axx + gupyz * l_Axy + gupzz * l_Axz;
    double Au_d_zy = gupxz * l_Axy + gupyz * l_Ayy + gupzz * l_Ayz;
    double Au_d_zz = gupxz * l_Axz + gupyz * l_Ayz + gupzz * l_Azz;

    double Aup_xx = Au_d_xx * gupxx + Au_d_xy * gupxy + Au_d_xz * gupxz;
    double Aup_xy = Au_d_xx * gupxy + Au_d_xy * gupyy + Au_d_xz * gupyz;
    double Aup_xz = Au_d_xx * gupxz + Au_d_xy * gupyz + Au_d_xz * gupzz;
    double Aup_yy = Au_d_yx * gupxy + Au_d_yy * gupyy + Au_d_yz * gupyz;
    double Aup_yz = Au_d_yx * gupxz + Au_d_yy * gupyz + Au_d_yz * gupzz;
    double Aup_zz = Au_d_zx * gupxz + Au_d_zy * gupyz + Au_d_zz * gupzz;

    double term_xx = l_Axx * Au_d_xx + l_Axy * Au_d_yx + l_Axz * Au_d_zx;
    double term_xy = l_Axx * Au_d_xy + l_Axy * Au_d_yy + l_Axz * Au_d_zy;
    double term_xz = l_Axx * Au_d_xz + l_Axy * Au_d_yz + l_Axz * Au_d_zz;
    double term_yy = l_Axy * Au_d_xy + l_Ayy * Au_d_yy + l_Ayz * Au_d_zy;
    double term_yz = l_Axy * Au_d_xz + l_Ayy * Au_d_yz + l_Ayz * Au_d_zz;
    double term_zz = l_Axz * Au_d_xz + l_Ayz * Au_d_yz + l_Azz * Au_d_zz;

    const double l_Gamxxx = Gamxxx_in[idx]; const double l_Gamxxy = Gamxxy_in[idx]; const double l_Gamxxz = Gamxxz_in[idx];
    const double l_Gamxyy = Gamxyy_in[idx]; const double l_Gamxyz = Gamxyz_in[idx]; const double l_Gamxzz = Gamxzz_in[idx];
    const double l_Gamyxx = Gamyxx_in[idx]; const double l_Gamyxy = Gamyxy_in[idx]; const double l_Gamyxz = Gamyxz_in[idx];
    const double l_Gamyyy = Gamyyy_in[idx]; const double l_Gamyyz = Gamyyz_in[idx]; const double l_Gamyzz = Gamyzz_in[idx];
    const double l_Gamzxx = Gamzxx_in[idx]; const double l_Gamzxy = Gamzxy_in[idx]; const double l_Gamzxz = Gamzxz_in[idx];
    const double l_Gamzyy = Gamzyy_in[idx]; const double l_Gamzyz = Gamzyz_in[idx]; const double l_Gamzzz = Gamzzz_in[idx];

    double l_Rxx = Rxx_in[idx]; double l_Rxy = Rxy_in[idx]; double l_Rxz = Rxz_in[idx];
    double l_Ryy = Ryy_in[idx]; double l_Ryz = Ryz_in[idx]; double l_Rzz = Rzz_in[idx];

    double val_Gamx_rhs = - TWO * (Lapx * Aup_xx + Lapy * Aup_xy + Lapz * Aup_xz) +
        TWO * alpn1 * (-F3o2 * inv_chin1 * (chix * Aup_xx + chiy * Aup_xy + chiz * Aup_xz) - gupxx * (F2o3 * Kx + EIGHT * PI * local_Sx) - gupxy * (F2o3 * Ky + EIGHT * PI * local_Sy) - gupxz * (F2o3 * Kz + EIGHT * PI * local_Sz) +
        l_Gamxxx * Aup_xx + l_Gamxyy * Aup_yy + l_Gamxzz * Aup_zz + TWO * (l_Gamxxy * Aup_xy + l_Gamxxz * Aup_xz + l_Gamxyz * Aup_yz));

    double val_Gamy_rhs = - TWO * (Lapx * Aup_xy + Lapy * Aup_yy + Lapz * Aup_yz) +
        TWO * alpn1 * (-F3o2 * inv_chin1 * (chix * Aup_xy + chiy * Aup_yy + chiz * Aup_yz) - gupxy * (F2o3 * Kx + EIGHT * PI * local_Sx) - gupyy * (F2o3 * Ky + EIGHT * PI * local_Sy) - gupyz * (F2o3 * Kz + EIGHT * PI * local_Sz) +
        l_Gamyxx * Aup_xx + l_Gamyyy * Aup_yy + l_Gamyzz * Aup_zz + TWO * (l_Gamyxy * Aup_xy + l_Gamyxz * Aup_xz + l_Gamyyz * Aup_yz));

    double val_Gamz_rhs = - TWO * (Lapx * Aup_xz + Lapy * Aup_yz + Lapz * Aup_zz) +
        TWO * alpn1 * (-F3o2 * inv_chin1 * (chix * Aup_xz + chiy * Aup_yz + chiz * Aup_zz) - gupxz * (F2o3 * Kx + EIGHT * PI * local_Sx) - gupyz * (F2o3 * Ky + EIGHT * PI * local_Sy) - gupzz * (F2o3 * Kz + EIGHT * PI * local_Sz) +
        l_Gamzxx * Aup_xx + l_Gamzyy * Aup_yy + l_Gamzzz * Aup_zz + TWO * (l_Gamzxy * Aup_xy + l_Gamzxz * Aup_xz + l_Gamzyz * Aup_yz));

    double Gamxa = gupxx * l_Gamxxx + gupyy * l_Gamxyy + gupzz * l_Gamxzz + TWO * (gupxy * l_Gamxxy + gupxz * l_Gamxxz + gupyz * l_Gamxyz);
    double Gamya = gupxx * l_Gamyxx + gupyy * l_Gamyyy + gupzz * l_Gamyzz + TWO * (gupxy * l_Gamyxy + gupxz * l_Gamyxz + gupyz * l_Gamyyz);
    double Gamza = gupxx * l_Gamzxx + gupyy * l_Gamzyy + gupzz * l_Gamzzz + TWO * (gupxy * l_Gamzxy + gupxz * l_Gamzxz + gupyz * l_Gamzyz);

    val_Gamx_rhs += partial_Gamx + F2o3 * Gamxa * div_beta - (Gamxa * betaxx + Gamya * betaxy + Gamza * betaxz);
    val_Gamy_rhs += partial_Gamy + F2o3 * Gamya * div_beta - (Gamxa * betayx + Gamya * betayy + Gamza * betayz);
    val_Gamz_rhs += partial_Gamz + F2o3 * Gamza * div_beta - (Gamxa * betazx + Gamya * betazy + Gamza * betazz);

    double fxx_chi = chixx - l_Gamxxx * chix - l_Gamyxx * chiy - l_Gamzxx * chiz;
    double fxy_chi = chixy - l_Gamxxy * chix - l_Gamyxy * chiy - l_Gamzxy * chiz;
    double fxz_chi = chixz - l_Gamxxz * chix - l_Gamyxz * chiy - l_Gamzxz * chiz;
    double fyy_chi = chiyy - l_Gamxyy * chix - l_Gamyyy * chiy - l_Gamzyy * chiz;
    double fyz_chi = chiyz - l_Gamxyz * chix - l_Gamyyz * chiy - l_Gamzyz * chiz;
    double fzz_chi = chizz - l_Gamxzz * chix - l_Gamyzz * chiy - l_Gamzzz * chiz;

    double f_scalar = gupxx * (fxx_chi - F3o2*inv_chin1 * chix * chix) + gupyy * (fyy_chi - F3o2*inv_chin1 * chiy * chiy) + gupzz * (fzz_chi - F3o2*inv_chin1 * chiz * chiz) +
                      TWO * (gupxy * (fxy_chi - F3o2*inv_chin1 * chix * chiy) + gupxz * (fxz_chi - F3o2*inv_chin1 * chix * chiz) + gupyz * (fyz_chi - F3o2*inv_chin1 * chiy * chiz));

    l_Rxx += (fxx_chi - chix*chix*inv_chin1*HALF + l_gxx * f_scalar)*inv_chin1*HALF;
    l_Ryy += (fyy_chi - chiy*chiy*inv_chin1*HALF + l_gyy * f_scalar)*inv_chin1*HALF;
    l_Rzz += (fzz_chi - chiz*chiz*inv_chin1*HALF + l_gzz * f_scalar)*inv_chin1*HALF;
    l_Rxy += (fxy_chi - chix*chiy*inv_chin1*HALF + l_gxy * f_scalar)*inv_chin1*HALF;
    l_Rxz += (fxz_chi - chix*chiz*inv_chin1*HALF + l_gxz * f_scalar)*inv_chin1*HALF;
    l_Ryz += (fyz_chi - chiy*chiz*inv_chin1*HALF + l_gyz * f_scalar)*inv_chin1*HALF;

    double D2_Lap_xx = fxx_Lap - l_Gamxxx*Lapx - l_Gamyxx*Lapy - l_Gamzxx*Lapz;
    double D2_Lap_yy = fyy_Lap - l_Gamxyy*Lapx - l_Gamyyy*Lapy - l_Gamzyy*Lapz;
    double D2_Lap_zz = fzz_Lap - l_Gamxzz*Lapx - l_Gamyzz*Lapy - l_Gamzzz*Lapz;
    double D2_Lap_xy = fxy_Lap - l_Gamxxy*Lapx - l_Gamyxy*Lapy - l_Gamzxy*Lapz;
    double D2_Lap_xz = fxz_Lap - l_Gamxxz*Lapx - l_Gamyxz*Lapy - l_Gamzxz*Lapz;
    double D2_Lap_yz = fyz_Lap - l_Gamxyz*Lapx - l_Gamyyz*Lapy - l_Gamzyz*Lapz;

    double gx_phy = (gupxx * chix + gupxy * chiy + gupxz * chiz) * inv_chin1;
    double gy_phy = (gupxy * chix + gupyy * chiy + gupyz * chiz) * inv_chin1;
    double gz_phy = (gupxz * chix + gupyz * chiy + gupzz * chiz) * inv_chin1;
    double chi_dot_Lap = gx_phy * Lapx + gy_phy * Lapy + gz_phy * Lapz;

    double fxx_Lap_phy = D2_Lap_xx + (chix * Lapx) * inv_chin1 - HALF * l_gxx * chi_dot_Lap;
    double fyy_Lap_phy = D2_Lap_yy + (chiy * Lapy) * inv_chin1 - HALF * l_gyy * chi_dot_Lap;
    double fzz_Lap_phy = D2_Lap_zz + (chiz * Lapz) * inv_chin1 - HALF * l_gzz * chi_dot_Lap;
    double fxy_Lap_phy = D2_Lap_xy + HALF * (chix * Lapy + chiy * Lapx) * inv_chin1 - HALF * l_gxy * chi_dot_Lap;
    double fxz_Lap_phy = D2_Lap_xz + HALF * (chix * Lapz + chiz * Lapx) * inv_chin1 - HALF * l_gxz * chi_dot_Lap;
    double fyz_Lap_phy = D2_Lap_yz + HALF * (chiy * Lapz + chiz * Lapy) * inv_chin1 - HALF * l_gyz * chi_dot_Lap;

    double conf_trK_rhs = gupxx * D2_Lap_xx + gupyy * D2_Lap_yy + gupzz * D2_Lap_zz + TWO * (gupxy * D2_Lap_xy + gupxz * D2_Lap_xz + gupyz * D2_Lap_yz);
    double trK_rhs_val = conf_trK_rhs - HALF * chi_dot_Lap;

    double S = chin1 * (gupxx * local_Sxx + gupyy * local_Syy + gupzz * local_Szz + TWO * (gupxy * local_Sxy + gupxz * local_Sxz + gupyz * local_Syz));

    double trA2 = l_Axx * Aup_xx + l_Ayy * Aup_yy + l_Azz * Aup_zz + TWO * (l_Axy * Aup_xy + l_Axz * Aup_xz + l_Ayz * Aup_yz);

    double f = F2o3 * val_trK * val_trK - trA2 - F16*PI*local_rho + EIGHT*PI*S;
    double f_trace = -F1o3 * (trK_rhs_val + alpn1*inv_chin1 * f);

    double src_xx = alpn1 * (l_Rxx - EIGHT*PI*local_Sxx) - fxx_Lap_phy;
    double src_yy = alpn1 * (l_Ryy - EIGHT*PI*local_Syy) - fyy_Lap_phy;
    double src_zz = alpn1 * (l_Rzz - EIGHT*PI*local_Szz) - fzz_Lap_phy;
    double src_xy = alpn1 * (l_Rxy - EIGHT*PI*local_Sxy) - fxy_Lap_phy;
    double src_xz = alpn1 * (l_Rxz - EIGHT*PI*local_Sxz) - fxz_Lap_phy;
    double src_yz = alpn1 * (l_Ryz - EIGHT*PI*local_Syz) - fyz_Lap_phy;

    Axx_rhs[idx] = chin1 * (src_xx - l_gxx * f_trace) + alpn1 * (val_trK * l_Axx - TWO * term_xx) + TWO * (l_Axx * betaxx + l_Axy * betayx + l_Axz * betazx) - F2o3 * l_Axx * div_beta;
    Ayy_rhs[idx] = chin1 * (src_yy - l_gyy * f_trace) + alpn1 * (val_trK * l_Ayy - TWO * term_yy) + TWO * (l_Axy * betaxy + l_Ayy * betayy + l_Ayz * betazy) - F2o3 * l_Ayy * div_beta;
    Azz_rhs[idx] = chin1 * (src_zz - l_gzz * f_trace) + alpn1 * (val_trK * l_Azz - TWO * term_zz) + TWO * (l_Axz * betaxz + l_Ayz * betayz + l_Azz * betazz) - F2o3 * l_Azz * div_beta;

    Axy_rhs[idx] = chin1 * (src_xy - l_gxy * f_trace) + alpn1 * (val_trK * l_Axy - TWO * term_xy) + l_Axx * betaxy + l_Axz * betazy + l_Ayy * betayx + l_Ayz * betazx - l_Axy * betazz + F1o3 * l_Axy * div_beta;
    Ayz_rhs[idx] = chin1 * (src_yz - l_gyz * f_trace) + alpn1 * (val_trK * l_Ayz - TWO * term_yz) + l_Axy * betaxz + l_Ayy * betayz + l_Axz * betaxy + l_Azz * betazy - l_Ayz * betaxx + F1o3 * l_Ayz * div_beta;
    Axz_rhs[idx] = chin1 * (src_xz - l_gxz * f_trace) + alpn1 * (val_trK * l_Axz - TWO * term_xz) + l_Axx * betaxz + l_Axy * betayz + l_Ayz * betayx + l_Azz * betazx - l_Axz * betayy + F1o3 * l_Axz * div_beta;

    trK_rhs[idx] = -chin1 * trK_rhs_val + alpn1 * (F1o3 * val_trK * val_trK + trA2 + 4.0 * PI * (local_rho + S));

    Lap_rhs[idx] = -TWO * alpn1 * val_trK;

    if constexpr (GAUGE_PARAM == 0) {
        betax_rhs[idx] = FF * dtSfx[idx];
        betay_rhs[idx] = FF * dtSfy[idx];
        betaz_rhs[idx] = FF * dtSfz[idx];
        dtSfx_rhs[idx] = val_Gamx_rhs - eta * dtSfx[idx];
        dtSfy_rhs[idx] = val_Gamy_rhs - eta * dtSfy[idx];
        dtSfz_rhs[idx] = val_Gamz_rhs - eta * dtSfz[idx];
    } else if constexpr (GAUGE_PARAM == 1) {
        betax_rhs[idx] = Gamx[idx] - eta * betax[idx];
        betay_rhs[idx] = Gamy[idx] - eta * betay[idx];
        betaz_rhs[idx] = Gamz[idx] - eta * betaz[idx];
        dtSfx_rhs[idx] = 0.0;
        dtSfy_rhs[idx] = 0.0;
        dtSfz_rhs[idx] = 0.0;
    } else if constexpr (GAUGE_PARAM == 2 || GAUGE_PARAM == 3) {
        betax_rhs[idx] = FF * dtSfx[idx];
        betay_rhs[idx] = FF * dtSfy[idx];
        betaz_rhs[idx] = FF * dtSfz[idx];
        double reta = gupxx * chix*chix + gupyy * chiy*chiy + gupzz * chiz*chiz
                     + TWO * (gupxy * chix*chiy + gupxz * chix*chiz + gupyz * chiy*chiz);
        if constexpr (GAUGE_PARAM == 2) {
            double sq = sqrt(chin1);
            reta = 1.31 / 2.0 * sqrt(reta / chin1) / ((1.0 - sq) * (1.0 - sq));
        } else {
            reta = 1.31 / 2.0 * sqrt(reta / chin1) / ((1.0 - chin1) * (1.0 - chin1));
        }
        dtSfx_rhs[idx] = val_Gamx_rhs - reta * dtSfx[idx];
        dtSfy_rhs[idx] = val_Gamy_rhs - reta * dtSfy[idx];
        dtSfz_rhs[idx] = val_Gamz_rhs - reta * dtSfz[idx];
    } else if constexpr (GAUGE_PARAM == 4 || GAUGE_PARAM == 5) {
        double reta = gupxx * chix*chix + gupyy * chiy*chiy + gupzz * chiz*chiz
                     + TWO * (gupxy * chix*chiy + gupxz * chix*chiz + gupyz * chiy*chiz);
        if constexpr (GAUGE_PARAM == 4) {
            double sq = sqrt(chin1);
            reta = 1.31 / 2.0 * sqrt(reta / chin1) / ((1.0 - sq) * (1.0 - sq));
        } else {
            reta = 1.31 / 2.0 * sqrt(reta / chin1) / ((1.0 - chin1) * (1.0 - chin1));
        }
        betax_rhs[idx] = FF * Gamx[idx] - reta * betax[idx];
        betay_rhs[idx] = FF * Gamy[idx] - reta * betay[idx];
        betaz_rhs[idx] = FF * Gamz[idx] - reta * betaz[idx];
        dtSfx_rhs[idx] = 0.0;
        dtSfy_rhs[idx] = 0.0;
        dtSfz_rhs[idx] = 0.0;
    } else if constexpr (GAUGE_PARAM == 6 || GAUGE_PARAM == 7) {
        betax_rhs[idx] = FF * dtSfx[idx];
        betay_rhs[idx] = FF * dtSfy[idx];
        betaz_rhs[idx] = FF * dtSfz[idx];
        double reta = eta;
        if (BHN == 2) {
            double M = Mass1 + Mass2;
            double A = 2.0 / M;
            double w1 = 12.0, w2 = 12.0;
            double C1 = 1.0 / Mass1 - A;
            double C2 = 1.0 / Mass2 - A;
            double sep2 = (Porg1-Porg4)*(Porg1-Porg4) + (Porg2-Porg5)*(Porg2-Porg5) + (Porg3-Porg6)*(Porg3-Porg6);
            double r1 = ((Porg1-X[i])*(Porg1-X[i]) + (Porg2-Y[j])*(Porg2-Y[j]) + (Porg3-Z[k])*(Porg3-Z[k])) / sep2;
            double r2 = ((Porg4-X[i])*(Porg4-X[i]) + (Porg5-Y[j])*(Porg5-Y[j]) + (Porg6-Z[k])*(Porg6-Z[k])) / sep2;
            if constexpr (GAUGE_PARAM == 6) {
                reta = A + C1 / (1.0 + w1 * r1) + C2 / (1.0 + w2 * r2);
            } else {
                reta = A + C1 * exp(-w1 * r1) + C2 * exp(-w2 * r2);
            }
        }
        dtSfx_rhs[idx] = val_Gamx_rhs - reta * dtSfx[idx];
        dtSfy_rhs[idx] = val_Gamy_rhs - reta * dtSfy[idx];
        dtSfz_rhs[idx] = val_Gamz_rhs - reta * dtSfz[idx];
    }

    Gamx_rhs[idx] = val_Gamx_rhs; Gamy_rhs[idx] = val_Gamy_rhs; Gamz_rhs[idx] = val_Gamz_rhs;

    // Write matter sources to global (for constraints kernel)
    rho[idx] = local_rho;
    Sx[idx] = local_Sx; Sy[idx] = local_Sy; Sz[idx] = local_Sz;
    Sxx[idx] = local_Sxx; Sxy[idx] = local_Sxy; Sxz[idx] = local_Sxz;
    Syy[idx] = local_Syy; Syz[idx] = local_Syz; Szz[idx] = local_Szz;

    // Write scalar RHS
    Sphi_rhs_out[idx] = Sphi_rhs_val;
    Spi_rhs_out[idx] = Spi_rhs_val;
}

// ===========================================================================
// Fully fused: Ricci + EScalar matter + BSSN eval in a single kernel.
// Computes Ricci/Gamma intermediates + matter sources in registers,
// eliminating 13 matter field round-trips and 24 Ricci field round-trips.
// ===========================================================================
template<int GW, int GAUGE_PARAM>
__launch_bounds__(256, 1)
__global__ void bssn_ricci_eval_escalar_fused_kernel(
    const int ex0, const int ex1, const int ex2,
    const int pex0, const int pex1, const int pex2,
    const int symmetry, const int lev,
    const int BHN,
    const double Porg1, const double Porg2, const double Porg3,
    const double Porg4, const double Porg5, const double Porg6,
    const double Mass1, const double Mass2,
    const double* __restrict__ X, const double* __restrict__ Y, const double* __restrict__ Z,
    const double* __restrict__ chi, const double* __restrict__ trK,
    const double* __restrict__ dxx, const double* __restrict__ gxy, const double* __restrict__ gxz,
    const double* __restrict__ dyy, const double* __restrict__ gyz, const double* __restrict__ dzz,
    const double* __restrict__ Axx, const double* __restrict__ Axy, const double* __restrict__ Axz,
    const double* __restrict__ Ayy, const double* __restrict__ Ayz, const double* __restrict__ Azz,
    const double* __restrict__ Gamx, const double* __restrict__ Gamy, const double* __restrict__ Gamz,
    const double* __restrict__ Lap,
    const double* __restrict__ betax, const double* __restrict__ betay, const double* __restrict__ betaz,
    const double* __restrict__ dtSfx, const double* __restrict__ dtSfy, const double* __restrict__ dtSfz,
    const double* __restrict__ Sphi, const double* __restrict__ Spi,
    double* __restrict__ Sphi_rhs_out, double* __restrict__ Spi_rhs_out,
    double* __restrict__ rho_out, double* __restrict__ Sx_out, double* __restrict__ Sy_out, double* __restrict__ Sz_out,
    double* __restrict__ Sxx_out, double* __restrict__ Sxy_out, double* __restrict__ Sxz_out,
    double* __restrict__ Syy_out, double* __restrict__ Syz_out, double* __restrict__ Szz_out,
    double* __restrict__ Gamxxx_out, double* __restrict__ Gamxxy_out, double* __restrict__ Gamxxz_out,
    double* __restrict__ Gamxyy_out, double* __restrict__ Gamxyz_out, double* __restrict__ Gamxzz_out,
    double* __restrict__ Gamyxx_out, double* __restrict__ Gamyxy_out, double* __restrict__ Gamyxz_out,
    double* __restrict__ Gamyyy_out, double* __restrict__ Gamyyz_out, double* __restrict__ Gamyzz_out,
    double* __restrict__ Gamzxx_out, double* __restrict__ Gamzxy_out, double* __restrict__ Gamzxz_out,
    double* __restrict__ Gamzyy_out, double* __restrict__ Gamzyz_out, double* __restrict__ Gamzzz_out,
    double* __restrict__ Rxx_out, double* __restrict__ Rxy_out, double* __restrict__ Rxz_out,
    double* __restrict__ Ryy_out, double* __restrict__ Ryz_out, double* __restrict__ Rzz_out,
    double* __restrict__ chi_rhs, double* __restrict__ trK_rhs,
    double* __restrict__ gxx_rhs, double* __restrict__ gxy_rhs, double* __restrict__ gxz_rhs,
    double* __restrict__ gyy_rhs, double* __restrict__ gyz_rhs, double* __restrict__ gzz_rhs,
    double* __restrict__ Axx_rhs, double* __restrict__ Axy_rhs, double* __restrict__ Axz_rhs,
    double* __restrict__ Ayy_rhs, double* __restrict__ Ayz_rhs, double* __restrict__ Azz_rhs,
    double* __restrict__ Gamx_rhs, double* __restrict__ Gamy_rhs, double* __restrict__ Gamz_rhs,
    double* __restrict__ Lap_rhs,
    double* __restrict__ betax_rhs, double* __restrict__ betay_rhs, double* __restrict__ betaz_rhs,
    double* __restrict__ dtSfx_rhs, double* __restrict__ dtSfy_rhs, double* __restrict__ dtSfz_rhs,
    double a2, const int co
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    int pdims[3] = {pex0, pex1, pex2};
    double dX = X[1] - X[0]; double dY = Y[1] - Y[0]; double dZ = Z[1] - Z[0];

    int imax = ex0 - 1; int jmax = ex1 - 1; int kmax = ex2 - 1;
    int imin = 0, jmin = 0, kmin = 0;
    constexpr int ORD = GW - 1;
    if (symmetry > 0 && fabs(Z[0]) < dZ) kmin = -ORD;
    if (symmetry > 1 && fabs(X[0]) < dX) imin = -ORD;
    if (symmetry > 1 && fabs(Y[0]) < dY) jmin = -ORD;

    int block_i = blockIdx.x * blockDim.x;
    int block_j = blockIdx.y * blockDim.y;
    int block_k = blockIdx.z * blockDim.z;

    bool is_valid = (i < ex0 && j < ex1 && k < ex2);
    int idx = is_valid ? IDX3D_PAD(i, j, k, pex0, pex1) : 0;

    const double HALF = 0.5; const double TWO = 2.0; const double ONE = 1.0;

    // =========================================================================
    // RICCI PART: inverse metric + 3 smem batches + Christoffel/Ricci assembly
    // (IDENTICAL to bssn_ricci_eval_fused_kernel)
    // =========================================================================
    double l_gxx = 0, l_gxy = 0, l_gxz = 0, l_gyy = 0, l_gyz = 0, l_gzz = 0;
    double gupxx = 0, gupxy = 0, gupxz = 0, gupyy = 0, gupyz = 0, gupzz = 0;

    if (is_valid) {
        l_gxx = dxx[idx] + ONE; l_gxy = gxy[idx];       l_gxz = gxz[idx];
        l_gyy = dyy[idx] + ONE; l_gyz = gyz[idx];       l_gzz = dzz[idx] + ONE;
        double det = l_gxx * l_gyy * l_gzz + TWO * l_gxy * l_gyz * l_gxz - l_gxz * l_gyy * l_gxz - l_gxx * l_gyz * l_gyz - l_gzz * l_gxy * l_gxy;
        double inv_det = 1.0 / det;
        gupxx = (l_gyy * l_gzz - l_gyz * l_gyz) * inv_det;
        gupxy = (l_gyz * l_gxz - l_gxy * l_gzz) * inv_det;
        gupxz = (l_gxy * l_gyz - l_gyy * l_gxz) * inv_det;
        gupyy = (l_gxx * l_gzz - l_gxz * l_gxz) * inv_det;
        gupyz = (l_gxy * l_gxz - l_gxx * l_gyz) * inv_det;
        gupzz = (l_gxx * l_gyy - l_gxy * l_gxy) * inv_det;
    }

    extern __shared__ double smem_raw[];
    double (*smem3)[TileParams<GW>::Z][TileParams<GW>::Y][TileParams<GW>::X] =
        reinterpret_cast<double(*)[TileParams<GW>::Z][TileParams<GW>::Y][TileParams<GW>::X]>(smem_raw);

    // --- Ricci Batch 1: dxx, gxy, gxz ---
    load_3_fields_to_smem<GW>(smem3, dxx, gxy, gxz, pdims, block_i, block_j, block_k);
    __syncthreads();

    double dgxx_x, dgxx_y, dgxx_z, contract_xx = 0;
    { double d2_xx, d2_xy, d2_xz, d2_yy, d2_yz, d2_zz;
      compute_all_derivs_smem<GW>(smem3[0], &dgxx_x, &dgxx_y, &dgxx_z, &d2_xx, &d2_xy, &d2_xz, &d2_yy, &d2_yz, &d2_zz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
      if (is_valid) contract_xx = gupxx * d2_xx + gupyy * d2_yy + gupzz * d2_zz + (gupxy * d2_xy + gupxz * d2_xz + gupyz * d2_yz) * TWO; }
    double dgxy_x, dgxy_y, dgxy_z, contract_xy = 0;
    { double d2_xx, d2_xy, d2_xz, d2_yy, d2_yz, d2_zz;
      compute_all_derivs_smem<GW>(smem3[1], &dgxy_x, &dgxy_y, &dgxy_z, &d2_xx, &d2_xy, &d2_xz, &d2_yy, &d2_yz, &d2_zz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
      if (is_valid) contract_xy = gupxx * d2_xx + gupyy * d2_yy + gupzz * d2_zz + (gupxy * d2_xy + gupxz * d2_xz + gupyz * d2_yz) * TWO; }
    double dgxz_x, dgxz_y, dgxz_z, contract_xz = 0;
    { double d2_xx, d2_xy, d2_xz, d2_yy, d2_yz, d2_zz;
      compute_all_derivs_smem<GW>(smem3[2], &dgxz_x, &dgxz_y, &dgxz_z, &d2_xx, &d2_xy, &d2_xz, &d2_yy, &d2_yz, &d2_zz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
      if (is_valid) contract_xz = gupxx * d2_xx + gupyy * d2_yy + gupzz * d2_zz + (gupxy * d2_xy + gupxz * d2_xz + gupyz * d2_yz) * TWO; }
    __syncthreads();

    // --- Ricci Batch 2: dyy, gyz, dzz ---
    load_3_fields_to_smem<GW>(smem3, dyy, gyz, dzz, pdims, block_i, block_j, block_k);
    __syncthreads();

    double dgyy_x, dgyy_y, dgyy_z, contract_yy = 0;
    { double d2_xx, d2_xy, d2_xz, d2_yy, d2_yz, d2_zz;
      compute_all_derivs_smem<GW>(smem3[0], &dgyy_x, &dgyy_y, &dgyy_z, &d2_xx, &d2_xy, &d2_xz, &d2_yy, &d2_yz, &d2_zz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
      if (is_valid) contract_yy = gupxx * d2_xx + gupyy * d2_yy + gupzz * d2_zz + (gupxy * d2_xy + gupxz * d2_xz + gupyz * d2_yz) * TWO; }
    double dgyz_x, dgyz_y, dgyz_z, contract_yz = 0;
    { double d2_xx, d2_xy, d2_xz, d2_yy, d2_yz, d2_zz;
      compute_all_derivs_smem<GW>(smem3[1], &dgyz_x, &dgyz_y, &dgyz_z, &d2_xx, &d2_xy, &d2_xz, &d2_yy, &d2_yz, &d2_zz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
      if (is_valid) contract_yz = gupxx * d2_xx + gupyy * d2_yy + gupzz * d2_zz + (gupxy * d2_xy + gupxz * d2_xz + gupyz * d2_yz) * TWO; }
    double dgzz_x, dgzz_y, dgzz_z, contract_zz = 0;
    { double d2_xx, d2_xy, d2_xz, d2_yy, d2_yz, d2_zz;
      compute_all_derivs_smem<GW>(smem3[2], &dgzz_x, &dgzz_y, &dgzz_z, &d2_xx, &d2_xy, &d2_xz, &d2_yy, &d2_yz, &d2_zz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
      if (is_valid) contract_zz = gupxx * d2_xx + gupyy * d2_yy + gupzz * d2_zz + (gupxy * d2_xy + gupxz * d2_xz + gupyz * d2_yz) * TWO; }
    __syncthreads();

    // --- Ricci Batch 3: Gamx, Gamy, Gamz ---
    load_3_fields_to_smem<GW>(smem3, Gamx, Gamy, Gamz, pdims, block_i, block_j, block_k);
    __syncthreads();

    double dGamxx, dGamxy, dGamxz;
    compute_first_derivs_smem<GW>(smem3[0], &dGamxx, &dGamxy, &dGamxz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
    double dGamyx, dGamyy, dGamyz;
    compute_first_derivs_smem<GW>(smem3[1], &dGamyx, &dGamyy, &dGamyz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
    double dGamzx, dGamzy, dGamzz;
    compute_first_derivs_smem<GW>(smem3[2], &dGamzx, &dGamzy, &dGamzz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
    __syncthreads();

    // --- Christoffel + Ricci assembly ---
    double G1_xxx = HALF * dgxx_x;  double G1_xxy = HALF * dgxx_y;  double G1_xxz = HALF * dgxx_z;
    double G1_xyy = HALF * (TWO * dgxy_y - dgyy_x); double G1_xyz = HALF * (dgxy_z + dgxz_y - dgyz_x); double G1_xzz = HALF * (TWO * dgxz_z - dgzz_x);
    double G1_yxx = HALF * (TWO * dgxy_x - dgxx_y); double G1_yxy = HALF * dgyy_x;  double G1_yxz = HALF * (dgxy_z + dgyz_x - dgxz_y);
    double G1_yyy = HALF * dgyy_y;  double G1_yyz = HALF * dgyy_z;  double G1_yzz = HALF * (TWO * dgyz_z - dgzz_y);
    double G1_zxx = HALF * (TWO * dgxz_x - dgxx_z); double G1_zxy = HALF * (dgxz_y + dgyz_x - dgxy_z); double G1_zxz = HALF * dgzz_x;
    double G1_zyy = HALF * (TWO * dgyz_y - dgyy_z); double G1_zyz = HALF * dgzz_y;  double G1_zzz = HALF * dgzz_z;

    double G2_xxx = gupxx*G1_xxx + gupxy*G1_yxx + gupxz*G1_zxx; double G2_xxy = gupxx*G1_xxy + gupxy*G1_yxy + gupxz*G1_zxy;
    double G2_xxz = gupxx*G1_xxz + gupxy*G1_yxz + gupxz*G1_zxz; double G2_xyy = gupxx*G1_xyy + gupxy*G1_yyy + gupxz*G1_zyy;
    double G2_xyz = gupxx*G1_xyz + gupxy*G1_yyz + gupxz*G1_zyz; double G2_xzz = gupxx*G1_xzz + gupxy*G1_yzz + gupxz*G1_zzz;
    double G2_yxx = gupxy*G1_xxx + gupyy*G1_yxx + gupyz*G1_zxx; double G2_yxy = gupxy*G1_xxy + gupyy*G1_yxy + gupyz*G1_zxy;
    double G2_yxz = gupxy*G1_xxz + gupyy*G1_yxz + gupyz*G1_zxz; double G2_yyy = gupxy*G1_xyy + gupyy*G1_yyy + gupyz*G1_zyy;
    double G2_yyz = gupxy*G1_xyz + gupyy*G1_yyz + gupyz*G1_zyz; double G2_yzz = gupxy*G1_xzz + gupyy*G1_yzz + gupyz*G1_zzz;
    double G2_zxx = gupxz*G1_xxx + gupyz*G1_yxx + gupzz*G1_zxx; double G2_zxy = gupxz*G1_xxy + gupyz*G1_yxy + gupzz*G1_zxy;
    double G2_zxz = gupxz*G1_xxz + gupyz*G1_yxz + gupzz*G1_zxz; double G2_zyy = gupxz*G1_xyy + gupyz*G1_yyy + gupzz*G1_zyy;
    double G2_zyz = gupxz*G1_xyz + gupyz*G1_yyz + gupzz*G1_zyz; double G2_zzz = gupxz*G1_xzz + gupyz*G1_yzz + gupzz*G1_zzz;

    double Gamxa = gupxx*G2_xxx + gupyy*G2_xyy + gupzz*G2_xzz + TWO*(gupxy*G2_xxy + gupxz*G2_xxz + gupyz*G2_xyz);
    double Gamya = gupxx*G2_yxx + gupyy*G2_yyy + gupzz*G2_yzz + TWO*(gupxy*G2_yxy + gupxz*G2_yxz + gupyz*G2_yyz);
    double Gamza = gupxx*G2_zxx + gupyy*G2_zyy + gupzz*G2_zzz + TWO*(gupxy*G2_zxy + gupxz*G2_zxz + gupyz*G2_zyz);

    double l_Rxx = 0, l_Rxy = 0, l_Rxz = 0, l_Ryy = 0, l_Ryz = 0, l_Rzz = 0;
    if (is_valid) {
        l_Rxx = -HALF*contract_xx + l_gxx*dGamxx + l_gxy*dGamyx + l_gxz*dGamzx + Gamxa*G1_xxx + Gamya*G1_xxy + Gamza*G1_xxz +
            gupxx*(TWO*(G2_xxx*G1_xxx+G2_yxx*G1_xxy+G2_zxx*G1_xxz)+G2_xxx*G1_xxx+G2_yxx*G1_yxx+G2_zxx*G1_zxx) +
            gupxy*(TWO*(G2_xxx*G1_xxy+G2_yxx*G1_xyy+G2_zxx*G1_xyz+G2_xxy*G1_xxx+G2_yxy*G1_xxy+G2_zxy*G1_xxz)+G2_xxy*G1_xxx+G2_yxy*G1_yxx+G2_zxy*G1_zxx+G2_xxx*G1_xxy+G2_yxx*G1_yxy+G2_zxx*G1_zxy) +
            gupxz*(TWO*(G2_xxx*G1_xxz+G2_yxx*G1_xyz+G2_zxx*G1_xzz+G2_xxz*G1_xxx+G2_yxz*G1_xxy+G2_zxz*G1_xxz)+G2_xxz*G1_xxx+G2_yxz*G1_yxx+G2_zxz*G1_zxx+G2_xxx*G1_xxz+G2_yxx*G1_yxz+G2_zxx*G1_zxz) +
            gupyy*(TWO*(G2_xxy*G1_xxy+G2_yxy*G1_xyy+G2_zxy*G1_xyz)+G2_xxy*G1_xxy+G2_yxy*G1_yxy+G2_zxy*G1_zxy) +
            gupyz*(TWO*(G2_xxy*G1_xxz+G2_yxy*G1_xyz+G2_zxy*G1_xzz+G2_xxz*G1_xxy+G2_yxz*G1_xyy+G2_zxz*G1_xyz)+G2_xxz*G1_xxy+G2_yxz*G1_yxy+G2_zxz*G1_zxy+G2_xxy*G1_xxz+G2_yxy*G1_yxz+G2_zxy*G1_zxz) +
            gupzz*(TWO*(G2_xxz*G1_xxz+G2_yxz*G1_xyz+G2_zxz*G1_xzz)+G2_xxz*G1_xxz+G2_yxz*G1_yxz+G2_zxz*G1_zxz);
        l_Ryy = -HALF*contract_yy + l_gxy*dGamxy + l_gyy*dGamyy + l_gyz*dGamzy + Gamxa*G1_yxy + Gamya*G1_yyy + Gamza*G1_yyz +
            gupxx*(TWO*(G2_xxy*G1_yxx+G2_yxy*G1_yxy+G2_zxy*G1_yxz)+G2_xxy*G1_xxy+G2_yxy*G1_yxy+G2_zxy*G1_zxy) +
            gupxy*(TWO*(G2_xxy*G1_yxy+G2_yxy*G1_yyy+G2_zxy*G1_yyz+G2_xyy*G1_yxx+G2_yyy*G1_yxy+G2_zyy*G1_yxz)+G2_xyy*G1_xxy+G2_yyy*G1_yxy+G2_zyy*G1_zxy+G2_xxy*G1_xyy+G2_yxy*G1_yyy+G2_zxy*G1_zyy) +
            gupxz*(TWO*(G2_xxy*G1_yxz+G2_yxy*G1_yyz+G2_zxy*G1_yzz+G2_xyz*G1_yxx+G2_yyz*G1_yxy+G2_zyz*G1_yxz)+G2_xyz*G1_xxy+G2_yyz*G1_yxy+G2_zyz*G1_zxy+G2_xxy*G1_xyz+G2_yxy*G1_yyz+G2_zxy*G1_zyz) +
            gupyy*(TWO*(G2_xyy*G1_yxy+G2_yyy*G1_yyy+G2_zyy*G1_yyz)+G2_xyy*G1_xyy+G2_yyy*G1_yyy+G2_zyy*G1_zyy) +
            gupyz*(TWO*(G2_xyy*G1_yxz+G2_yyy*G1_yyz+G2_zyy*G1_yzz+G2_xyz*G1_yxy+G2_yyz*G1_yyy+G2_zyz*G1_yyz)+G2_xyz*G1_xyy+G2_yyz*G1_yyy+G2_zyz*G1_zyy+G2_xyy*G1_xyz+G2_yyy*G1_yyz+G2_zyy*G1_zyz) +
            gupzz*(TWO*(G2_xyz*G1_yxz+G2_yyz*G1_yyz+G2_zyz*G1_yzz)+G2_xyz*G1_xyz+G2_yyz*G1_yyz+G2_zyz*G1_zyz);
        l_Rzz = -HALF*contract_zz + l_gxz*dGamxz + l_gyz*dGamyz + l_gzz*dGamzz + Gamxa*G1_zxz + Gamya*G1_zyz + Gamza*G1_zzz +
            gupxx*(TWO*(G2_xxz*G1_zxx+G2_yxz*G1_zxy+G2_zxz*G1_zxz)+G2_xxz*G1_xxz+G2_yxz*G1_yxz+G2_zxz*G1_zxz) +
            gupxy*(TWO*(G2_xxz*G1_zxy+G2_yxz*G1_zyy+G2_zxz*G1_zyz+G2_xyz*G1_zxx+G2_yyz*G1_zxy+G2_zyz*G1_zxz)+G2_xyz*G1_xxz+G2_yyz*G1_yxz+G2_zyz*G1_zxz+G2_xxz*G1_xyz+G2_yxz*G1_yyz+G2_zxz*G1_zyz) +
            gupxz*(TWO*(G2_xxz*G1_zxz+G2_yxz*G1_zyz+G2_zxz*G1_zzz+G2_xzz*G1_zxx+G2_yzz*G1_zxy+G2_zzz*G1_zxz)+G2_xzz*G1_xxz+G2_yzz*G1_yxz+G2_zzz*G1_zxz+G2_xxz*G1_xzz+G2_yxz*G1_yzz+G2_zxz*G1_zzz) +
            gupyy*(TWO*(G2_xyz*G1_zxy+G2_yyz*G1_zyy+G2_zyz*G1_zyz)+G2_xyz*G1_xyz+G2_yyz*G1_yyz+G2_zyz*G1_zyz) +
            gupyz*(TWO*(G2_xyz*G1_zxz+G2_yyz*G1_zyz+G2_zyz*G1_zzz+G2_xzz*G1_zxy+G2_yzz*G1_zyy+G2_zzz*G1_zyz)+G2_xzz*G1_xyz+G2_yzz*G1_yyy+G2_zzz*G1_zyz+G2_xyz*G1_xzz+G2_yyz*G1_yzz+G2_zyz*G1_zzz) +
            gupzz*(TWO*(G2_xzz*G1_zxz+G2_yzz*G1_zyz+G2_zzz*G1_zzz)+G2_xzz*G1_xzz+G2_yzz*G1_yzz+G2_zzz*G1_zzz);
        l_Rxy = HALF*(-contract_xy + l_gxx*dGamxy + l_gxy*dGamyy + l_gxz*dGamzy + l_gxy*dGamxx + l_gyy*dGamyx + l_gyz*dGamzx + Gamxa*G1_xxy + Gamya*G1_xyy + Gamza*G1_xyz + Gamxa*G1_yxx + Gamya*G1_yxy + Gamza*G1_yxz) +
            gupxx*(G2_xxx*G1_yxx+G2_yxx*G1_yxy+G2_zxx*G1_yxz+G2_xxy*G1_xxx+G2_yxy*G1_xxy+G2_zxy*G1_xxz+G2_xxx*G1_xxy+G2_yxx*G1_yxy+G2_zxx*G1_zxy) +
            gupxy*(G2_xxx*G1_yxy+G2_yxx*G1_yyy+G2_zxx*G1_yyz+G2_xxy*G1_xxy+G2_yxy*G1_xyy+G2_zxy*G1_xyz+G2_xxy*G1_xxy+G2_yxy*G1_yxy+G2_zxy*G1_zxy+G2_xxy*G1_yxx+G2_yxy*G1_yxy+G2_zxy*G1_yxz+G2_xyy*G1_xxx+G2_yyy*G1_xxy+G2_zyy*G1_xxz+G2_xxx*G1_xyy+G2_yxx*G1_yyy+G2_zxx*G1_zyy) +
            gupxz*(G2_xxx*G1_yxz+G2_yxx*G1_yyz+G2_zxx*G1_yzz+G2_xxy*G1_xxz+G2_yxy*G1_xyz+G2_zxy*G1_xzz+G2_xxz*G1_xxy+G2_yxz*G1_yxy+G2_zxz*G1_zxy+G2_xxz*G1_yxx+G2_yxz*G1_yxy+G2_zxz*G1_yxz+G2_xyz*G1_xxx+G2_yyz*G1_xxy+G2_zyz*G1_xxz+G2_xxx*G1_xyz+G2_yxx*G1_yyz+G2_zxx*G1_zyz) +
            gupyy*(G2_xxy*G1_yxy+G2_yxy*G1_yyy+G2_zxy*G1_yyz+G2_xyy*G1_xxy+G2_yyy*G1_xyy+G2_zyy*G1_xyz+G2_xxy*G1_xyy+G2_yxy*G1_yyy+G2_zxy*G1_zyy) +
            gupyz*(G2_xxy*G1_yxz+G2_yxy*G1_yyz+G2_zxy*G1_yzz+G2_xyy*G1_xxz+G2_yyy*G1_xyz+G2_zyy*G1_xzz+G2_xxz*G1_xyy+G2_yxz*G1_yyy+G2_zxz*G1_zyy+G2_xxz*G1_yxy+G2_yxz*G1_yyy+G2_zxz*G1_yyz+G2_xyz*G1_xxy+G2_yyz*G1_xyy+G2_zyz*G1_xyz+G2_xxy*G1_xyz+G2_yxy*G1_yyz+G2_zxy*G1_zyz) +
            gupzz*(G2_xxz*G1_yxz+G2_yxz*G1_yyz+G2_zxz*G1_yzz+G2_xyz*G1_xxz+G2_yyz*G1_xyz+G2_zyz*G1_xzz+G2_xxz*G1_xyz+G2_yxz*G1_yyz+G2_zxz*G1_zyz);
        l_Rxz = HALF*(-contract_xz + l_gxx*dGamxz + l_gxy*dGamyz + l_gxz*dGamzz + l_gxz*dGamxx + l_gyz*dGamyx + l_gzz*dGamzx + Gamxa*G1_xxz + Gamya*G1_xyz + Gamza*G1_xzz + Gamxa*G1_zxx + Gamya*G1_zxy + Gamza*G1_zxz) +
            gupxx*(G2_xxx*G1_zxx+G2_yxx*G1_zxy+G2_zxx*G1_zxz+G2_xxz*G1_xxx+G2_yxz*G1_xxy+G2_zxz*G1_xxz+G2_xxx*G1_xxz+G2_yxx*G1_yxz+G2_zxx*G1_zxz) +
            gupxy*(G2_xxx*G1_zxy+G2_yxx*G1_zyy+G2_zxx*G1_zyz+G2_xxz*G1_xxy+G2_yxz*G1_xyy+G2_zxz*G1_xyz+G2_xxy*G1_xxz+G2_yxy*G1_yxz+G2_zxy*G1_zxz+G2_xxy*G1_zxx+G2_yxy*G1_zxy+G2_zxy*G1_zxz+G2_xyz*G1_xxx+G2_yyz*G1_xxy+G2_zyz*G1_xxz+G2_xxx*G1_xyz+G2_yxx*G1_yyz+G2_zxx*G1_zyz) +
            gupxz*(G2_xxx*G1_zxz+G2_yxx*G1_zyz+G2_zxx*G1_zzz+G2_xxz*G1_xxz+G2_yxz*G1_xyz+G2_zxz*G1_xzz+G2_xxz*G1_xxz+G2_yxz*G1_yxz+G2_zxz*G1_zxz+G2_xxz*G1_zxx+G2_yxz*G1_zxy+G2_zxz*G1_zxz+G2_xzz*G1_xxx+G2_yzz*G1_xxy+G2_zzz*G1_xxz+G2_xxx*G1_xzz+G2_yxx*G1_yzz+G2_zxx*G1_zzz) +
            gupyy*(G2_xxy*G1_zxy+G2_yxy*G1_zyy+G2_zxy*G1_zyz+G2_xyz*G1_xxy+G2_yyz*G1_xyy+G2_zyz*G1_xyz+G2_xxy*G1_xyz+G2_yxy*G1_yyz+G2_zxy*G1_zyz) +
            gupyz*(G2_xxy*G1_zxz+G2_yxy*G1_zyz+G2_zxy*G1_zzz+G2_xyz*G1_xxz+G2_yyz*G1_xyz+G2_zyz*G1_xzz+G2_xxz*G1_xyz+G2_yxz*G1_yyz+G2_zxz*G1_zyz+G2_xxz*G1_zxy+G2_yxz*G1_zyy+G2_zxz*G1_zyz+G2_xzz*G1_xxy+G2_yzz*G1_xyy+G2_zzz*G1_xyz+G2_xxy*G1_xzz+G2_yxy*G1_yzz+G2_zxy*G1_zzz) +
            gupzz*(G2_xxz*G1_zxz+G2_yxz*G1_zyz+G2_zxz*G1_zzz+G2_xzz*G1_xxz+G2_yzz*G1_xyz+G2_zzz*G1_xzz+G2_xxz*G1_xzz+G2_yxz*G1_yzz+G2_zxz*G1_zzz);
        l_Ryz = HALF*(-contract_yz + l_gxy*dGamxz + l_gyy*dGamyz + l_gyz*dGamzz + l_gxz*dGamxy + l_gyz*dGamyy + l_gzz*dGamzy + Gamxa*G1_yxz + Gamya*G1_yyz + Gamza*G1_yzz + Gamxa*G1_zxy + Gamya*G1_zyy + Gamza*G1_zyz) +
            gupxx*(G2_xxy*G1_zxx+G2_yxy*G1_zxy+G2_zxy*G1_zxz+G2_xxz*G1_yxx+G2_yxz*G1_yxy+G2_zxz*G1_yxz+G2_xxy*G1_xxz+G2_yxy*G1_yxz+G2_zxy*G1_zxz) +
            gupxy*(G2_xxy*G1_zxy+G2_yxy*G1_zyy+G2_zxy*G1_zyz+G2_xxz*G1_yxy+G2_yxz*G1_yyy+G2_zxz*G1_yyz+G2_xyy*G1_xxz+G2_yyy*G1_yxz+G2_zyy*G1_zxz+G2_xyy*G1_zxx+G2_yyy*G1_zxy+G2_zyy*G1_zxz+G2_xyz*G1_yxx+G2_yyz*G1_yxy+G2_zyz*G1_yxz+G2_xxy*G1_xyz+G2_yxy*G1_yyz+G2_zxy*G1_zyz) +
            gupxz*(G2_xxy*G1_zxz+G2_yxy*G1_zyz+G2_zxy*G1_zzz+G2_xxz*G1_yxz+G2_yxz*G1_yyz+G2_zxz*G1_yzz+G2_xyz*G1_xxz+G2_yyz*G1_yxz+G2_zyz*G1_zxz+G2_xyz*G1_zxx+G2_yyz*G1_zxy+G2_zyz*G1_zxz+G2_xzz*G1_yxx+G2_yzz*G1_yxy+G2_zzz*G1_yxz+G2_xxy*G1_xzz+G2_yxy*G1_yzz+G2_zxy*G1_zzz) +
            gupyy*(G2_xyy*G1_zxy+G2_yyy*G1_zyy+G2_zyy*G1_zyz+G2_xyz*G1_yxy+G2_yyz*G1_yyy+G2_zyz*G1_yyz+G2_xyy*G1_xyz+G2_yyy*G1_yyz+G2_zyy*G1_zyz) +
            gupyz*(G2_xyy*G1_zxz+G2_yyy*G1_zyz+G2_zyy*G1_zzz+G2_xyz*G1_yxz+G2_yyz*G1_yyz+G2_zyz*G1_yzz+G2_xyz*G1_xyz+G2_yyz*G1_yyz+G2_zyz*G1_zyz+G2_xyz*G1_zxy+G2_yyz*G1_zyy+G2_zyz*G1_zyz+G2_xzz*G1_yxy+G2_yzz*G1_yyy+G2_zzz*G1_yyz+G2_xyy*G1_xzz+G2_yyy*G1_yzz+G2_zyy*G1_zzz) +
            gupzz*(G2_xyz*G1_zxz+G2_yyz*G1_zyz+G2_zyz*G1_zzz+G2_xzz*G1_yxz+G2_yzz*G1_yyz+G2_zzz*G1_yzz+G2_xyz*G1_xzz+G2_yyz*G1_yzz+G2_zyz*G1_zzz);

        if (co == 0) {
            Gamxxx_out[idx] = G2_xxx; Gamxxy_out[idx] = G2_xxy; Gamxxz_out[idx] = G2_xxz;
            Gamxyy_out[idx] = G2_xyy; Gamxyz_out[idx] = G2_xyz; Gamxzz_out[idx] = G2_xzz;
            Gamyxx_out[idx] = G2_yxx; Gamyxy_out[idx] = G2_yxy; Gamyxz_out[idx] = G2_yxz;
            Gamyyy_out[idx] = G2_yyy; Gamyyz_out[idx] = G2_yyz; Gamyzz_out[idx] = G2_yzz;
            Gamzxx_out[idx] = G2_zxx; Gamzxy_out[idx] = G2_zxy; Gamzxz_out[idx] = G2_zxz;
            Gamzyy_out[idx] = G2_zyy; Gamzyz_out[idx] = G2_zyz; Gamzzz_out[idx] = G2_zzz;
            Rxx_out[idx] = l_Rxx; Rxy_out[idx] = l_Rxy; Rxz_out[idx] = l_Rxz;
            Ryy_out[idx] = l_Ryy; Ryz_out[idx] = l_Ryz; Rzz_out[idx] = l_Rzz;
        }
    }

    // =========================================================================
    // EVAL PART: beta batch + Lap/chi/Sphi batch + trK batch + matter inline
    // =========================================================================

    // --- Eval Batch 4: betax, betay, betaz ---
    load_3_fields_to_smem<GW>(smem3, betax, betay, betaz, pdims, block_i, block_j, block_k);
    __syncthreads();

    double betaxx, betaxy, betaxz, bx_gxxx, bx_gxyx, bx_gxzx, bx_gyyx, bx_gyzx, bx_gzzx;
    compute_all_derivs_smem<GW>(smem3[0], &betaxx, &betaxy, &betaxz, &bx_gxxx, &bx_gxyx, &bx_gxzx, &bx_gyyx, &bx_gyzx, &bx_gzzx, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
    double betayx, betayy, betayz, by_gxxy, by_gxyy, by_gxzy, by_gyyy, by_gyzy, by_gzzy;
    compute_all_derivs_smem<GW>(smem3[1], &betayx, &betayy, &betayz, &by_gxxy, &by_gxyy, &by_gxzy, &by_gyyy, &by_gyzy, &by_gzzy, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
    double betazx, betazy, betazz, bz_gxxz, bz_gxyz, bz_gxzz, bz_gyyz, bz_gyzz, bz_gzzz;
    compute_all_derivs_smem<GW>(smem3[2], &betazx, &betazy, &betazz, &bz_gxxz, &bz_gxyz, &bz_gxzz, &bz_gyyz, &bz_gyzz, &bz_gzzz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
    __syncthreads();

    // --- Eval Batch 5: Lap, chi, Sphi (replaces trK with Sphi for matter) ---
    load_3_fields_to_smem<GW>(smem3, Lap, chi, Sphi, pdims, block_i, block_j, block_k);
    __syncthreads();

    double Lapx, Lapy, Lapz, fxx_Lap, fxy_Lap, fxz_Lap, fyy_Lap, fyz_Lap, fzz_Lap;
    compute_all_derivs_smem<GW>(smem3[0], &Lapx, &Lapy, &Lapz, &fxx_Lap, &fxy_Lap, &fxz_Lap, &fyy_Lap, &fyz_Lap, &fzz_Lap, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
    double chix, chiy, chiz, chixx, chixy, chixz, chiyy, chiyz, chizz;
    compute_all_derivs_smem<GW>(smem3[1], &chix, &chiy, &chiz, &chixx, &chixy, &chixz, &chiyy, &chiyz, &chizz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
    // Sphi derivatives for matter computation
    double spx, spy, spz, sfxx, sfxy, sfxz, sfyy, sfyz, sfzz;
    compute_all_derivs_smem<GW>(smem3[2], &spx, &spy, &spz, &sfxx, &sfxy, &sfxz, &sfyy, &sfyz, &sfzz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);
    __syncthreads();

    // --- Eval Batch 6: trK (first derivatives only) ---
    load_3_fields_to_smem<GW>(smem3, trK, trK, trK, pdims, block_i, block_j, block_k);
    __syncthreads();
    double Kx, Ky, Kz;
    compute_first_derivs_smem<GW>(smem3[0], &Kx, &Ky, &Kz, dX, dY, dZ, i, j, k, imin, jmin, kmin, imax, jmax, kmax);

    // =========================================================================
    // Validity check
    // =========================================================================
    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    const double F1o3 = 1.0 / 3.0; const double F2o3 = 2.0 / 3.0;
    const double F3o2 = 1.5; const double EIGHT = 8.0; const double FOUR = 4.0; const double F16 = 16.0; const double PI = M_PI;

    double val_Lap = Lap[idx]; double val_chi = chi[idx]; double val_trK = trK[idx];
    double alpn1 = val_Lap + ONE; double chin1 = val_chi + ONE;
    double inv_chin1 = 1.0 / chin1;

    double l_Axx = Axx[idx]; double l_Axy = Axy[idx]; double l_Axz = Axz[idx];
    double l_Ayy = Ayy[idx]; double l_Ayz = Ayz[idx]; double l_Azz = Azz[idx];

    // =========================================================================
    // EScalar matter sources in registers (from Sphi/Spi derivs)
    // =========================================================================
    double grad_term = gupxx * sfxx + gupyy * sfyy + gupzz * sfzz
                     + TWO * (gupxy * sfxy + gupxz * sfxz + gupyz * sfyz);
    double gamma_grad =
        (Gamx[idx] + HALF * inv_chin1 * (gupxx * spx + gupxy * spy + gupxz * spz)) * spx +
        (Gamy[idx] + HALF * inv_chin1 * (gupxy * spx + gupyy * spy + gupyz * spz)) * spy +
        (Gamz[idx] + HALF * inv_chin1 * (gupxz * spx + gupyz * spy + gupzz * spz)) * spz;
    double lapse_grad =
        gupxx * Lapx * spx + gupxy * Lapx * spy + gupxz * Lapx * spz +
        gupxy * Lapy * spx + gupyy * Lapy * spy + gupyz * Lapy * spz +
        gupxz * Lapz * spx + gupyz * Lapz * spy + gupzz * Lapz * spz;

    double V, dVdSphi;
    d_frpotential(Sphi[idx], a2, V, dVdSphi);

    double spi = Spi[idx];
    double Sphi_rhs_val = alpn1 * spi;
    double Spi_rhs_val = (alpn1 * (grad_term - gamma_grad) + lapse_grad) * chin1
                       + alpn1 * (val_trK * spi - dVdSphi);

    double grad_energy = chin1 * (HALF * (gupxx * spx * spx + gupyy * spy * spy + gupzz * spz * spz)
                         + gupxy * spx * spy + gupxz * spx * spz + gupyz * spy * spz);
    double local_rho = grad_energy + HALF * spi * spi + V;
    double press_part = (local_rho - spi * spi) / chin1;

    double local_Sx = -spi * spx;
    double local_Sy = -spi * spy;
    double local_Sz = -spi * spz;
    double local_Sxx = spx * spx - press_part * l_gxx;
    double local_Sxy = spx * spy - press_part * l_gxy;
    double local_Sxz = spx * spz - press_part * l_gxz;
    double local_Syy = spy * spy - press_part * l_gyy;
    double local_Syz = spy * spz - press_part * l_gyz;
    double local_Szz = spz * spz - press_part * l_gzz;

    // Write scalar RHS
    Sphi_rhs_out[idx] = Sphi_rhs_val;
    Spi_rhs_out[idx] = Spi_rhs_val;

    // Write matter sources to global only when co==0 (for constraints kernel)
    if (co == 0) {
        rho_out[idx] = local_rho;
        Sx_out[idx] = local_Sx; Sy_out[idx] = local_Sy; Sz_out[idx] = local_Sz;
        Sxx_out[idx] = local_Sxx; Sxy_out[idx] = local_Sxy; Sxz_out[idx] = local_Sxz;
        Syy_out[idx] = local_Syy; Syz_out[idx] = local_Syz; Szz_out[idx] = local_Szz;
    }

    // =========================================================================
    // BSSN eval assembly (uses register-based matter sources + register-based Ricci)
    // =========================================================================
    double div_beta = betaxx + betayy + betazz;

    chi_rhs[idx] = F2o3 * chin1 * (alpn1 * val_trK - div_beta);

    gxx_rhs[idx] = -TWO * alpn1 * l_Axx - F2o3 * l_gxx * div_beta + TWO * (l_gxx * betaxx + l_gxy * betayx + l_gxz * betazx);
    gyy_rhs[idx] = -TWO * alpn1 * l_Ayy - F2o3 * l_gyy * div_beta + TWO * (l_gxy * betaxy + l_gyy * betayy + l_gyz * betazy);
    gzz_rhs[idx] = -TWO * alpn1 * l_Azz - F2o3 * l_gzz * div_beta + TWO * (l_gxz * betaxz + l_gyz * betayz + l_gzz * betazz);
    gxy_rhs[idx] = -TWO * alpn1 * l_Axy + F1o3 * l_gxy * div_beta + l_gxx * betaxy + l_gxz * betazy + l_gyy * betayx + l_gyz * betazx - l_gxy * betazz;
    gyz_rhs[idx] = -TWO * alpn1 * l_Ayz + F1o3 * l_gyz * div_beta + l_gxy * betaxz + l_gyy * betayz + l_gxz * betaxy + l_gzz * betazy - l_gyz * betaxx;
    gxz_rhs[idx] = -TWO * alpn1 * l_Axz + F1o3 * l_gxz * div_beta + l_gxx * betaxz + l_gxy * betayz + l_gyz * betayx + l_gzz * betazx - l_gxz * betayy;

    double fxx_beta = bx_gxxx + by_gxyy + bz_gxzz;
    double fxy_beta = bx_gxyx + by_gyyy + bz_gyzz;
    double fxz_beta = bx_gxzx + by_gyzy + bz_gzzz;
    double partial_Gamx = F1o3*(gupxx*fxx_beta + gupxy*fxy_beta + gupxz*fxz_beta) + gupxx*bx_gxxx + gupyy*bx_gyyx + gupzz*bx_gzzx + TWO*(gupxy*bx_gxyx + gupxz*bx_gxzx + gupyz*bx_gyzx);
    double partial_Gamy = F1o3*(gupxy*fxx_beta + gupyy*fxy_beta + gupyz*fxz_beta) + gupxx*by_gxxy + gupyy*by_gyyy + gupzz*by_gzzy + TWO*(gupxy*by_gxyy + gupxz*by_gxzy + gupyz*by_gyzy);
    double partial_Gamz = F1o3*(gupxz*fxx_beta + gupyz*fxy_beta + gupzz*fxz_beta) + gupxx*bz_gxxz + gupyy*bz_gyyz + gupzz*bz_gzzz + TWO*(gupxy*bz_gxyz + gupxz*bz_gxzz + gupyz*bz_gyzz);

    double Au_d_xx = gupxx*l_Axx + gupxy*l_Axy + gupxz*l_Axz; double Au_d_xy = gupxx*l_Axy + gupxy*l_Ayy + gupxz*l_Ayz; double Au_d_xz = gupxx*l_Axz + gupxy*l_Ayz + gupxz*l_Azz;
    double Au_d_yx = gupxy*l_Axx + gupyy*l_Axy + gupyz*l_Axz; double Au_d_yy = gupxy*l_Axy + gupyy*l_Ayy + gupyz*l_Ayz; double Au_d_yz = gupxy*l_Axz + gupyy*l_Ayz + gupyz*l_Azz;
    double Au_d_zx = gupxz*l_Axx + gupyz*l_Axy + gupzz*l_Axz; double Au_d_zy = gupxz*l_Axy + gupyz*l_Ayy + gupzz*l_Ayz; double Au_d_zz = gupxz*l_Axz + gupyz*l_Ayz + gupzz*l_Azz;

    double Aup_xx = Au_d_xx*gupxx + Au_d_xy*gupxy + Au_d_xz*gupxz; double Aup_xy = Au_d_xx*gupxy + Au_d_xy*gupyy + Au_d_xz*gupyz; double Aup_xz = Au_d_xx*gupxz + Au_d_xy*gupyz + Au_d_xz*gupzz;
    double Aup_yy = Au_d_yx*gupxy + Au_d_yy*gupyy + Au_d_yz*gupyz; double Aup_yz = Au_d_yx*gupxz + Au_d_yy*gupyz + Au_d_yz*gupzz; double Aup_zz = Au_d_zx*gupxz + Au_d_zy*gupyz + Au_d_zz*gupzz;

    double term_xx = l_Axx*Au_d_xx + l_Axy*Au_d_yx + l_Axz*Au_d_zx; double term_xy = l_Axx*Au_d_xy + l_Axy*Au_d_yy + l_Axz*Au_d_zy;
    double term_xz = l_Axx*Au_d_xz + l_Axy*Au_d_yz + l_Axz*Au_d_zz; double term_yy = l_Axy*Au_d_xy + l_Ayy*Au_d_yy + l_Ayz*Au_d_zy;
    double term_yz = l_Axy*Au_d_xz + l_Ayy*Au_d_yz + l_Ayz*Au_d_zz; double term_zz = l_Axz*Au_d_xz + l_Ayz*Au_d_yz + l_Azz*Au_d_zz;

    // Use G2 values directly as Gam (no global memory read)
    double val_Gamx_rhs = -TWO*(Lapx*Aup_xx + Lapy*Aup_xy + Lapz*Aup_xz) +
        TWO*alpn1*(-F3o2*inv_chin1*(chix*Aup_xx + chiy*Aup_xy + chiz*Aup_xz) - gupxx*(F2o3*Kx + EIGHT*PI*local_Sx) - gupxy*(F2o3*Ky + EIGHT*PI*local_Sy) - gupxz*(F2o3*Kz + EIGHT*PI*local_Sz) +
        G2_xxx*Aup_xx + G2_xyy*Aup_yy + G2_xzz*Aup_zz + TWO*(G2_xxy*Aup_xy + G2_xxz*Aup_xz + G2_xyz*Aup_yz));
    double val_Gamy_rhs = -TWO*(Lapx*Aup_xy + Lapy*Aup_yy + Lapz*Aup_yz) +
        TWO*alpn1*(-F3o2*inv_chin1*(chix*Aup_xy + chiy*Aup_yy + chiz*Aup_yz) - gupxy*(F2o3*Kx + EIGHT*PI*local_Sx) - gupyy*(F2o3*Ky + EIGHT*PI*local_Sy) - gupyz*(F2o3*Kz + EIGHT*PI*local_Sz) +
        G2_yxx*Aup_xx + G2_yyy*Aup_yy + G2_yzz*Aup_zz + TWO*(G2_yxy*Aup_xy + G2_yxz*Aup_xz + G2_yyz*Aup_yz));
    double val_Gamz_rhs = -TWO*(Lapx*Aup_xz + Lapy*Aup_yz + Lapz*Aup_zz) +
        TWO*alpn1*(-F3o2*inv_chin1*(chix*Aup_xz + chiy*Aup_yz + chiz*Aup_zz) - gupxz*(F2o3*Kx + EIGHT*PI*local_Sx) - gupyz*(F2o3*Ky + EIGHT*PI*local_Sy) - gupzz*(F2o3*Kz + EIGHT*PI*local_Sz) +
        G2_zxx*Aup_xx + G2_zyy*Aup_yy + G2_zzz*Aup_zz + TWO*(G2_zxy*Aup_xy + G2_zxz*Aup_xz + G2_zyz*Aup_yz));

    val_Gamx_rhs += partial_Gamx + F2o3*Gamxa*div_beta - (Gamxa*betaxx + Gamya*betaxy + Gamza*betaxz);
    val_Gamy_rhs += partial_Gamy + F2o3*Gamya*div_beta - (Gamxa*betayx + Gamya*betayy + Gamza*betayz);
    val_Gamz_rhs += partial_Gamz + F2o3*Gamza*div_beta - (Gamxa*betazx + Gamya*betazy + Gamza*betazz);

    double fxx = chixx - G2_xxx*chix - G2_yxx*chiy - G2_zxx*chiz;
    double fxy = chixy - G2_xxy*chix - G2_yxy*chiy - G2_zxy*chiz;
    double fxz = chixz - G2_xxz*chix - G2_yxz*chiy - G2_zxz*chiz;
    double fyy = chiyy - G2_xyy*chix - G2_yyy*chiy - G2_zyy*chiz;
    double fyz = chiyz - G2_xyz*chix - G2_yyz*chiy - G2_zyz*chiz;
    double fzz = chizz - G2_xzz*chix - G2_yzz*chiy - G2_zzz*chiz;

    double f_scalar = gupxx*(fxx - F3o2*inv_chin1*chix*chix) + gupyy*(fyy - F3o2*inv_chin1*chiy*chiy) + gupzz*(fzz - F3o2*inv_chin1*chiz*chiz) +
        TWO*(gupxy*(fxy - F3o2*inv_chin1*chix*chiy) + gupxz*(fxz - F3o2*inv_chin1*chix*chiz) + gupyz*(fyz - F3o2*inv_chin1*chiy*chiz));

    l_Rxx += (fxx - chix*chix*inv_chin1*HALF + l_gxx*f_scalar)*inv_chin1*HALF;
    l_Ryy += (fyy - chiy*chiy*inv_chin1*HALF + l_gyy*f_scalar)*inv_chin1*HALF;
    l_Rzz += (fzz - chiz*chiz*inv_chin1*HALF + l_gzz*f_scalar)*inv_chin1*HALF;
    l_Rxy += (fxy - chix*chiy*inv_chin1*HALF + l_gxy*f_scalar)*inv_chin1*HALF;
    l_Rxz += (fxz - chix*chiz*inv_chin1*HALF + l_gxz*f_scalar)*inv_chin1*HALF;
    l_Ryz += (fyz - chiy*chiz*inv_chin1*HALF + l_gyz*f_scalar)*inv_chin1*HALF;

    double gx_phy = (gupxx*chix + gupxy*chiy + gupxz*chiz)*inv_chin1;
    double gy_phy = (gupxy*chix + gupyy*chiy + gupyz*chiz)*inv_chin1;
    double gz_phy = (gupxz*chix + gupyz*chiy + gupzz*chiz)*inv_chin1;
    double chi_dot_Lap = gx_phy*Lapx + gy_phy*Lapy + gz_phy*Lapz;

    double D2_Lap_xx = fxx_Lap - G2_xxx*Lapx - G2_yxx*Lapy - G2_zxx*Lapz;
    double D2_Lap_yy = fyy_Lap - G2_xyy*Lapx - G2_yyy*Lapy - G2_zyy*Lapz;
    double D2_Lap_zz = fzz_Lap - G2_xzz*Lapx - G2_yzz*Lapy - G2_zzz*Lapz;
    double D2_Lap_xy = fxy_Lap - G2_xxy*Lapx - G2_yxy*Lapy - G2_zxy*Lapz;
    double D2_Lap_xz = fxz_Lap - G2_xxz*Lapx - G2_yxz*Lapy - G2_zxz*Lapz;
    double D2_Lap_yz = fyz_Lap - G2_xyz*Lapx - G2_yyz*Lapy - G2_zyz*Lapz;

    double fxx_Lap_phy = D2_Lap_xx + (chix*Lapx)*inv_chin1 - HALF*l_gxx*chi_dot_Lap;
    double fyy_Lap_phy = D2_Lap_yy + (chiy*Lapy)*inv_chin1 - HALF*l_gyy*chi_dot_Lap;
    double fzz_Lap_phy = D2_Lap_zz + (chiz*Lapz)*inv_chin1 - HALF*l_gzz*chi_dot_Lap;
    double fxy_Lap_phy = D2_Lap_xy + HALF*(chix*Lapy + chiy*Lapx)*inv_chin1 - HALF*l_gxy*chi_dot_Lap;
    double fxz_Lap_phy = D2_Lap_xz + HALF*(chix*Lapz + chiz*Lapx)*inv_chin1 - HALF*l_gxz*chi_dot_Lap;
    double fyz_Lap_phy = D2_Lap_yz + HALF*(chiy*Lapz + chiz*Lapy)*inv_chin1 - HALF*l_gyz*chi_dot_Lap;

    double conf_trK_rhs = gupxx*D2_Lap_xx + gupyy*D2_Lap_yy + gupzz*D2_Lap_zz + TWO*(gupxy*D2_Lap_xy + gupxz*D2_Lap_xz + gupyz*D2_Lap_yz);
    double trK_rhs_val = conf_trK_rhs - HALF*chi_dot_Lap;

    double S = chin1*(gupxx*local_Sxx + gupyy*local_Syy + gupzz*local_Szz + TWO*(gupxy*local_Sxy + gupxz*local_Sxz + gupyz*local_Syz));
    double trA2 = l_Axx*Aup_xx + l_Ayy*Aup_yy + l_Azz*Aup_zz + TWO*(l_Axy*Aup_xy + l_Axz*Aup_xz + l_Ayz*Aup_yz);

    double f = F2o3*val_trK*val_trK - trA2 - F16*PI*local_rho + EIGHT*PI*S;
    double f_trace = -F1o3*(trK_rhs_val + alpn1*inv_chin1*f);

    double src_xx = alpn1*(l_Rxx - EIGHT*PI*local_Sxx) - fxx_Lap_phy;
    double src_yy = alpn1*(l_Ryy - EIGHT*PI*local_Syy) - fyy_Lap_phy;
    double src_zz = alpn1*(l_Rzz - EIGHT*PI*local_Szz) - fzz_Lap_phy;
    double src_xy = alpn1*(l_Rxy - EIGHT*PI*local_Sxy) - fxy_Lap_phy;
    double src_xz = alpn1*(l_Rxz - EIGHT*PI*local_Sxz) - fxz_Lap_phy;
    double src_yz = alpn1*(l_Ryz - EIGHT*PI*local_Syz) - fyz_Lap_phy;

    Axx_rhs[idx] = chin1*(src_xx - l_gxx*f_trace) + alpn1*(val_trK*l_Axx - TWO*term_xx) + TWO*(l_Axx*betaxx + l_Axy*betayx + l_Axz*betazx) - F2o3*l_Axx*div_beta;
    Ayy_rhs[idx] = chin1*(src_yy - l_gyy*f_trace) + alpn1*(val_trK*l_Ayy - TWO*term_yy) + TWO*(l_Axy*betaxy + l_Ayy*betayy + l_Ayz*betazy) - F2o3*l_Ayy*div_beta;
    Azz_rhs[idx] = chin1*(src_zz - l_gzz*f_trace) + alpn1*(val_trK*l_Azz - TWO*term_zz) + TWO*(l_Axz*betaxz + l_Ayz*betayz + l_Azz*betazz) - F2o3*l_Azz*div_beta;
    Axy_rhs[idx] = chin1*(src_xy - l_gxy*f_trace) + alpn1*(val_trK*l_Axy - TWO*term_xy) + l_Axx*betaxy + l_Axz*betazy + l_Ayy*betayx + l_Ayz*betazx - l_Axy*betazz + F1o3*l_Axy*div_beta;
    Ayz_rhs[idx] = chin1*(src_yz - l_gyz*f_trace) + alpn1*(val_trK*l_Ayz - TWO*term_yz) + l_Axy*betaxz + l_Ayy*betayz + l_Axz*betaxy + l_Azz*betazy - l_Ayz*betaxx + F1o3*l_Ayz*div_beta;
    Axz_rhs[idx] = chin1*(src_xz - l_gxz*f_trace) + alpn1*(val_trK*l_Axz - TWO*term_xz) + l_Axx*betaxz + l_Axy*betayz + l_Ayz*betayx + l_Azz*betazx - l_Axz*betayy + F1o3*l_Axz*div_beta;

    trK_rhs[idx] = -chin1*trK_rhs_val + alpn1*(F1o3*val_trK*val_trK + trA2 + FOUR*PI*(local_rho + S));
    Lap_rhs[idx] = -TWO*alpn1*val_trK;

    if constexpr (GAUGE_PARAM == 0) {
        betax_rhs[idx] = FF * dtSfx[idx]; betay_rhs[idx] = FF * dtSfy[idx]; betaz_rhs[idx] = FF * dtSfz[idx];
        dtSfx_rhs[idx] = val_Gamx_rhs - eta * dtSfx[idx]; dtSfy_rhs[idx] = val_Gamy_rhs - eta * dtSfy[idx]; dtSfz_rhs[idx] = val_Gamz_rhs - eta * dtSfz[idx];
    } else if constexpr (GAUGE_PARAM == 1) {
        betax_rhs[idx] = Gamx[idx] - eta*betax[idx]; betay_rhs[idx] = Gamy[idx] - eta*betay[idx]; betaz_rhs[idx] = Gamz[idx] - eta*betaz[idx];
        dtSfx_rhs[idx] = 0.0; dtSfy_rhs[idx] = 0.0; dtSfz_rhs[idx] = 0.0;
    } else if constexpr (GAUGE_PARAM == 2 || GAUGE_PARAM == 3) {
        betax_rhs[idx] = FF*dtSfx[idx]; betay_rhs[idx] = FF*dtSfy[idx]; betaz_rhs[idx] = FF*dtSfz[idx];
        double reta = gupxx*chix*chix + gupyy*chiy*chiy + gupzz*chiz*chiz + TWO*(gupxy*chix*chiy + gupxz*chix*chiz + gupyz*chiy*chiz);
        if constexpr (GAUGE_PARAM == 2) { double sq = sqrt(chin1); reta = 1.31/2.0*sqrt(reta/chin1)/((1.0-sq)*(1.0-sq)); }
        else { reta = 1.31/2.0*sqrt(reta/chin1)/((1.0-chin1)*(1.0-chin1)); }
        dtSfx_rhs[idx] = val_Gamx_rhs - reta*dtSfx[idx]; dtSfy_rhs[idx] = val_Gamy_rhs - reta*dtSfy[idx]; dtSfz_rhs[idx] = val_Gamz_rhs - reta*dtSfz[idx];
    } else if constexpr (GAUGE_PARAM == 6 || GAUGE_PARAM == 7) {
        betax_rhs[idx] = FF*dtSfx[idx]; betay_rhs[idx] = FF*dtSfy[idx]; betaz_rhs[idx] = FF*dtSfz[idx];
        double reta = eta;
        if (BHN == 2) {
            double M = Mass1 + Mass2; double A = 2.0/M; double w1 = 12.0, w2 = 12.0;
            double C1 = 1.0/Mass1 - A; double C2 = 1.0/Mass2 - A;
            double sep2 = (Porg1-Porg4)*(Porg1-Porg4) + (Porg2-Porg5)*(Porg2-Porg5) + (Porg3-Porg6)*(Porg3-Porg6);
            double r1 = ((Porg1-X[i])*(Porg1-X[i]) + (Porg2-Y[j])*(Porg2-Y[j]) + (Porg3-Z[k])*(Porg3-Z[k]))/sep2;
            double r2 = ((Porg4-X[i])*(Porg4-X[i]) + (Porg5-Y[j])*(Porg5-Y[j]) + (Porg6-Z[k])*(Porg6-Z[k]))/sep2;
            if constexpr (GAUGE_PARAM == 6) { reta = A + C1/(1.0+w1*r1) + C2/(1.0+w2*r2); }
            else { reta = A + C1*exp(-w1*r1) + C2*exp(-w2*r2); }
        }
        dtSfx_rhs[idx] = val_Gamx_rhs - reta*dtSfx[idx]; dtSfy_rhs[idx] = val_Gamy_rhs - reta*dtSfy[idx]; dtSfz_rhs[idx] = val_Gamz_rhs - reta*dtSfz[idx];
    }
    Gamx_rhs[idx] = val_Gamx_rhs; Gamy_rhs[idx] = val_Gamy_rhs; Gamz_rhs[idx] = val_Gamz_rhs;
}

template<int GW>
__global__ void escalar_scalar_advect_ko_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1, int pex2,
    const double* __restrict__ X, const double* __restrict__ Y, const double* __restrict__ Z,
    const double* __restrict__ betax, const double* __restrict__ betay, const double* __restrict__ betaz,
    const double* __restrict__ Sphi, const double* __restrict__ Spi,
    double* __restrict__ Sphi_rhs, double* __restrict__ Spi_rhs,
    int symmetry, double eps)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;
    const int idx = IDX3D_PAD(i, j, k, pex0, pex1);
    const int ex[3] = {ex0, ex1, ex2};
    const int pex[3] = {pex0, pex1, pex2};

    Sphi_rhs[idx] += d_lopsided_point<GW>(ex, pex, Sphi, betax, betay, betaz, X, Y, Z, symmetry, 1.0, 1.0, 1.0, i, j, k);
    Spi_rhs[idx] += d_lopsided_point<GW>(ex, pex, Spi, betax, betay, betaz, X, Y, Z, symmetry, 1.0, 1.0, 1.0, i, j, k);
    if (eps > 0.0) {
        Sphi_rhs[idx] += d_kodis_point<GW>(ex, pex, Sphi, X, Y, Z, 1.0, 1.0, 1.0, symmetry, eps, i, j, k);
        Spi_rhs[idx] += d_kodis_point<GW>(ex, pex, Spi, X, Y, Z, 1.0, 1.0, 1.0, symmetry, eps, i, j, k);
    }
}

template<int GW>
__global__ void escalar_matter_ss_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1, int pex2,
    const double* __restrict__ crho, const double* __restrict__ sigma, const double* __restrict__ R,
    const double* __restrict__ drhodx, const double* __restrict__ drhody, const double* __restrict__ drhodz,
    const double* __restrict__ dsigmadx, const double* __restrict__ dsigmady, const double* __restrict__ dsigmadz,
    const double* __restrict__ dRdx, const double* __restrict__ dRdy, const double* __restrict__ dRdz,
    const double* __restrict__ drhodxx, const double* __restrict__ drhodxy, const double* __restrict__ drhodxz,
    const double* __restrict__ drhodyy, const double* __restrict__ drhodyz, const double* __restrict__ drhodzz,
    const double* __restrict__ dsigmadxx, const double* __restrict__ dsigmadxy, const double* __restrict__ dsigmadxz,
    const double* __restrict__ dsigmadyy, const double* __restrict__ dsigmadyz, const double* __restrict__ dsigmadzz,
    const double* __restrict__ dRdxx, const double* __restrict__ dRdxy, const double* __restrict__ dRdxz,
    const double* __restrict__ dRdyy, const double* __restrict__ dRdyz, const double* __restrict__ dRdzz,
    const double* __restrict__ chi, const double* __restrict__ trK,
    const double* __restrict__ dxx, const double* __restrict__ gxy, const double* __restrict__ gxz,
    const double* __restrict__ dyy, const double* __restrict__ gyz, const double* __restrict__ dzz,
    const double* __restrict__ Gamx, const double* __restrict__ Gamy, const double* __restrict__ Gamz,
    const double* __restrict__ Lap,
    const double* __restrict__ Sphi, const double* __restrict__ Spi,
    double* __restrict__ Sphi_rhs, double* __restrict__ Spi_rhs,
    double* __restrict__ rho, double* __restrict__ Sx, double* __restrict__ Sy, double* __restrict__ Sz,
    double* __restrict__ Sxx, double* __restrict__ Sxy, double* __restrict__ Sxz,
    double* __restrict__ Syy, double* __restrict__ Syz, double* __restrict__ Szz,
    double a2, int symmetry, int lev, int sst)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    const int idx = IDX3D_PAD(i, j, k, pex0, pex1);
    const int ex[3] = {ex0, ex1, ex2};
    const int pex[3] = {pex0, pex1, pex2};

    double chix, chiy, chiz, lapx, lapy, lapz, kx, ky, kz;
    double fxx, fxy, fxz, fyy, fyz, fzz;

#define SHC_FDER(F,S1,S2,S3,FX,FY,FZ) \
    d_point_fderivs_shc_gw<GW>(ex, pex, F, FX, FY, FZ, crho, sigma, R, S1, S2, S3, symmetry, 0, sst, \
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz, i, j, k)
#define SHC_FDDER(F,S1,S2,S3,FXX,FXY,FXZ,FYY,FYZ,FZZ) \
    d_point_fdderivs_shc_gw<GW>(ex, pex, F, FXX, FXY, FXZ, FYY, FYZ, FZZ, crho, sigma, R, S1, S2, S3, symmetry, 0, sst, \
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz, \
        drhodxx, drhodxy, drhodxz, drhodyy, drhodyz, drhodzz, \
        dsigmadxx, dsigmadxy, dsigmadxz, dsigmadyy, dsigmadyz, dsigmadzz, \
        dRdxx, dRdxy, dRdxz, dRdyy, dRdyz, dRdzz, i, j, k)

    SHC_FDER(chi, 1.0, 1.0, 1.0, &chix, &chiy, &chiz);
    SHC_FDER(Lap, 1.0, 1.0, 1.0, &lapx, &lapy, &lapz);
    SHC_FDER(Sphi, 1.0, 1.0, 1.0, &kx, &ky, &kz);
    SHC_FDDER(Sphi, 1.0, 1.0, 1.0, &fxx, &fxy, &fxz, &fyy, &fyz, &fzz);

    const double gxx = dxx[idx] + 1.0;
    const double gyy = dyy[idx] + 1.0;
    const double gzz = dzz[idx] + 1.0;
    double gupxx, gupxy, gupxz, gupyy, gupyz, gupzz;
    d_inverse_metric(gxx, gxy[idx], gxz[idx], gyy, gyz[idx], gzz, gupxx, gupxy, gupxz, gupyy, gupyz, gupzz);

    const double alpn1 = Lap[idx] + 1.0;
    const double chin1 = chi[idx] + 1.0;
    const double inv_chin1 = 1.0 / chin1;

    const double grad_term = gupxx * fxx + gupyy * fyy + gupzz * fzz
                           + 2.0 * (gupxy * fxy + gupxz * fxz + gupyz * fyz);
    const double gamma_grad =
        (Gamx[idx] + 0.5 * inv_chin1 * (gupxx * chix + gupxy * chiy + gupxz * chiz)) * kx +
        (Gamy[idx] + 0.5 * inv_chin1 * (gupxy * chix + gupyy * chiy + gupyz * chiz)) * ky +
        (Gamz[idx] + 0.5 * inv_chin1 * (gupxz * chix + gupyz * chiy + gupzz * chiz)) * kz;
    const double lapse_grad =
        gupxx * lapx * kx + gupxy * lapx * ky + gupxz * lapx * kz +
        gupxy * lapy * kx + gupyy * lapy * ky + gupyz * lapy * kz +
        gupxz * lapz * kx + gupyz * lapz * ky + gupzz * lapz * kz;

    double V, dVdSphi;
    d_frpotential(Sphi[idx], a2, V, dVdSphi);

    Sphi_rhs[idx] = alpn1 * Spi[idx];
    Spi_rhs[idx] = (alpn1 * (grad_term - gamma_grad) + lapse_grad) * chin1
                 + alpn1 * (trK[idx] * Spi[idx] - dVdSphi);

    const double spi = Spi[idx];
    const double local_rho = chin1 * (0.5 * (gupxx * kx * kx + gupyy * ky * ky + gupzz * kz * kz)
                           + gupxy * kx * ky + gupxz * kx * kz + gupyz * ky * kz)
                           + 0.5 * spi * spi + V;
    const double press_part = (local_rho - spi * spi) / chin1;

    rho[idx] = local_rho;
    Sx[idx] = -spi * kx; Sy[idx] = -spi * ky; Sz[idx] = -spi * kz;
    Sxx[idx] = kx * kx - press_part * gxx;
    Sxy[idx] = kx * ky - press_part * gxy[idx];
    Sxz[idx] = kx * kz - press_part * gxz[idx];
    Syy[idx] = ky * ky - press_part * gyy;
    Syz[idx] = ky * kz - press_part * gyz[idx];
    Szz[idx] = kz * kz - press_part * gzz;

#undef SHC_FDER
#undef SHC_FDDER
}

template<int GW>
__global__ void bssn_escalar_ss_eval_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1, int pex2,
    const double* __restrict__ crho, const double* __restrict__ sigma, const double* __restrict__ Rcoord,
    const double* __restrict__ drhodx, const double* __restrict__ drhody, const double* __restrict__ drhodz,
    const double* __restrict__ dsigmadx, const double* __restrict__ dsigmady, const double* __restrict__ dsigmadz,
    const double* __restrict__ dRdx, const double* __restrict__ dRdy, const double* __restrict__ dRdz,
    const double* __restrict__ drhodxx, const double* __restrict__ drhodxy, const double* __restrict__ drhodxz,
    const double* __restrict__ drhodyy, const double* __restrict__ drhodyz, const double* __restrict__ drhodzz,
    const double* __restrict__ dsigmadxx, const double* __restrict__ dsigmadxy, const double* __restrict__ dsigmadxz,
    const double* __restrict__ dsigmadyy, const double* __restrict__ dsigmadyz, const double* __restrict__ dsigmadzz,
    const double* __restrict__ dRdxx, const double* __restrict__ dRdxy, const double* __restrict__ dRdxz,
    const double* __restrict__ dRdyy, const double* __restrict__ dRdyz, const double* __restrict__ dRdzz,
    const double* __restrict__ chi, const double* __restrict__ trK,
    const double* __restrict__ dxx, const double* __restrict__ gxy, const double* __restrict__ gxz,
    const double* __restrict__ dyy, const double* __restrict__ gyz, const double* __restrict__ dzz,
    const double* __restrict__ Axx, const double* __restrict__ Axy, const double* __restrict__ Axz,
    const double* __restrict__ Ayy, const double* __restrict__ Ayz, const double* __restrict__ Azz,
    const double* __restrict__ Gamx, const double* __restrict__ Gamy, const double* __restrict__ Gamz,
    const double* __restrict__ Lap,
    const double* __restrict__ betax, const double* __restrict__ betay, const double* __restrict__ betaz,
    const double* __restrict__ dtSfx, const double* __restrict__ dtSfy, const double* __restrict__ dtSfz,
    const double* __restrict__ rho, const double* __restrict__ Sx, const double* __restrict__ Sy, const double* __restrict__ Sz,
    const double* __restrict__ Sxx, const double* __restrict__ Sxy, const double* __restrict__ Sxz,
    const double* __restrict__ Syy, const double* __restrict__ Syz, const double* __restrict__ Szz,
    const double* __restrict__ Gamxxx, const double* __restrict__ Gamxxy, const double* __restrict__ Gamxxz,
    const double* __restrict__ Gamxyy, const double* __restrict__ Gamxyz, const double* __restrict__ Gamxzz,
    const double* __restrict__ Gamyxx, const double* __restrict__ Gamyxy, const double* __restrict__ Gamyxz,
    const double* __restrict__ Gamyyy, const double* __restrict__ Gamyyz, const double* __restrict__ Gamyzz,
    const double* __restrict__ Gamzxx, const double* __restrict__ Gamzxy, const double* __restrict__ Gamzxz,
    const double* __restrict__ Gamzyy, const double* __restrict__ Gamzyz, const double* __restrict__ Gamzzz,
    const double* __restrict__ Rxx, const double* __restrict__ Rxy, const double* __restrict__ Rxz,
    const double* __restrict__ Ryy, const double* __restrict__ Ryz, const double* __restrict__ Rzz,
    double* __restrict__ chi_rhs, double* __restrict__ trK_rhs,
    double* __restrict__ gxx_rhs, double* __restrict__ gxy_rhs, double* __restrict__ gxz_rhs,
    double* __restrict__ gyy_rhs, double* __restrict__ gyz_rhs, double* __restrict__ gzz_rhs,
    double* __restrict__ Axx_rhs, double* __restrict__ Axy_rhs, double* __restrict__ Axz_rhs,
    double* __restrict__ Ayy_rhs, double* __restrict__ Ayz_rhs, double* __restrict__ Azz_rhs,
    double* __restrict__ Gamx_rhs, double* __restrict__ Gamy_rhs, double* __restrict__ Gamz_rhs,
    double* __restrict__ Lap_rhs,
    double* __restrict__ betax_rhs, double* __restrict__ betay_rhs, double* __restrict__ betaz_rhs,
    double* __restrict__ dtSfx_rhs, double* __restrict__ dtSfy_rhs, double* __restrict__ dtSfz_rhs,
    int symmetry, int lev, int sst)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;
    const int idx = IDX3D_PAD(i, j, k, pex0, pex1);
    const int ex[3] = {ex0, ex1, ex2};
    const int pex[3] = {pex0, pex1, pex2};

#define SHC_FDER(F,S1,S2,S3,FX,FY,FZ) \
    d_point_fderivs_shc_gw<GW>(ex, pex, F, FX, FY, FZ, crho, sigma, Rcoord, S1, S2, S3, symmetry, 0, sst, \
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz, i, j, k)
#define SHC_FDDER(F,S1,S2,S3,FXX,FXY,FXZ,FYY,FYZ,FZZ) \
    d_point_fdderivs_shc_gw<GW>(ex, pex, F, FXX, FXY, FXZ, FYY, FYZ, FZZ, crho, sigma, Rcoord, S1, S2, S3, symmetry, 0, sst, \
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz, \
        drhodxx, drhodxy, drhodxz, drhodyy, drhodyz, drhodzz, \
        dsigmadxx, dsigmadxy, dsigmadxz, dsigmadyy, dsigmadyz, dsigmadzz, \
        dRdxx, dRdxy, dRdxz, dRdyy, dRdyz, dRdzz, i, j, k)

    double betaxx, betaxy, betaxz, betayx, betayy, betayz, betazx, betazy, betazz;
    double bx_xx, bx_xy, bx_xz, bx_yy, bx_yz, bx_zz;
    double by_xx, by_xy, by_xz, by_yy, by_yz, by_zz;
    double bz_xx, bz_xy, bz_xz, bz_yy, bz_yz, bz_zz;
    SHC_FDDER(betax, -1.0, 1.0, 1.0, &bx_xx, &bx_xy, &bx_xz, &bx_yy, &bx_yz, &bx_zz);
    SHC_FDDER(betay, 1.0, -1.0, 1.0, &by_xx, &by_xy, &by_xz, &by_yy, &by_yz, &by_zz);
    SHC_FDDER(betaz, 1.0, 1.0, -1.0, &bz_xx, &bz_xy, &bz_xz, &bz_yy, &bz_yz, &bz_zz);
    SHC_FDER(betax, -1.0, 1.0, 1.0, &betaxx, &betaxy, &betaxz);
    SHC_FDER(betay, 1.0, -1.0, 1.0, &betayx, &betayy, &betayz);
    SHC_FDER(betaz, 1.0, 1.0, -1.0, &betazx, &betazy, &betazz);

    double chix, chiy, chiz, Lapx, Lapy, Lapz, Kx, Ky, Kz;
    double Lapxx, Lapxy, Lapxz, Lapyy, Lapyz, Lapzz;
    SHC_FDER(chi, 1.0, 1.0, 1.0, &chix, &chiy, &chiz);
    SHC_FDDER(Lap, 1.0, 1.0, 1.0, &Lapxx, &Lapxy, &Lapxz, &Lapyy, &Lapyz, &Lapzz);
    SHC_FDER(Lap, 1.0, 1.0, 1.0, &Lapx, &Lapy, &Lapz);
    SHC_FDER(trK, 1.0, 1.0, 1.0, &Kx, &Ky, &Kz);

    double gxxx, gxxy, gxxz, gxyx, gxyy, gxyz_m, gxzx, gxzy, gxzz_m;
    double gyyx, gyyy, gyyz, gyzx, gyzy, gyzz_m, gzzx, gzzy, gzzz_m;
    SHC_FDER(dxx, 1.0, 1.0, 1.0, &gxxx, &gxxy, &gxxz);
    SHC_FDER(gxy, -1.0, -1.0, 1.0, &gxyx, &gxyy, &gxyz_m);
    SHC_FDER(gxz, -1.0, 1.0, -1.0, &gxzx, &gxzy, &gxzz_m);
    SHC_FDER(dyy, 1.0, 1.0, 1.0, &gyyx, &gyyy, &gyyz);
    SHC_FDER(gyz, 1.0, -1.0, -1.0, &gyzx, &gyzy, &gyzz_m);
    SHC_FDER(dzz, 1.0, 1.0, 1.0, &gzzx, &gzzy, &gzzz_m);

    const double l_gxx = dxx[idx] + 1.0, l_gxy = gxy[idx], l_gxz = gxz[idx];
    const double l_gyy = dyy[idx] + 1.0, l_gyz = gyz[idx], l_gzz = dzz[idx] + 1.0;
    double gupxx, gupxy, gupxz, gupyy, gupyz, gupzz;
    d_inverse_metric(l_gxx, l_gxy, l_gxz, l_gyy, l_gyz, l_gzz, gupxx, gupxy, gupxz, gupyy, gupyz, gupzz);

    const double alpn1 = Lap[idx] + 1.0;
    const double chin1 = chi[idx] + 1.0;
    const double inv_chin1 = 1.0 / chin1;
    const double div_beta = betaxx + betayy + betazz;
    const double val_trK = trK[idx];

    chi_rhs[idx] = ESC_F2o3 * chin1 * (alpn1 * val_trK - div_beta);

    const double l_Axx = Axx[idx], l_Axy = Axy[idx], l_Axz = Axz[idx];
    const double l_Ayy = Ayy[idx], l_Ayz = Ayz[idx], l_Azz = Azz[idx];
    gxx_rhs[idx] = -2.0 * alpn1 * l_Axx - ESC_F2o3 * l_gxx * div_beta + 2.0 * (l_gxx * betaxx + l_gxy * betayx + l_gxz * betazx);
    gyy_rhs[idx] = -2.0 * alpn1 * l_Ayy - ESC_F2o3 * l_gyy * div_beta + 2.0 * (l_gxy * betaxy + l_gyy * betayy + l_gyz * betazy);
    gzz_rhs[idx] = -2.0 * alpn1 * l_Azz - ESC_F2o3 * l_gzz * div_beta + 2.0 * (l_gxz * betaxz + l_gyz * betayz + l_gzz * betazz);
    gxy_rhs[idx] = -2.0 * alpn1 * l_Axy + ESC_F1o3 * l_gxy * div_beta + l_gxx * betaxy + l_gxz * betazy + l_gyy * betayx + l_gyz * betazx - l_gxy * betazz;
    gyz_rhs[idx] = -2.0 * alpn1 * l_Ayz + ESC_F1o3 * l_gyz * div_beta + l_gxy * betaxz + l_gyy * betayz + l_gxz * betaxy + l_gzz * betazy - l_gyz * betaxx;
    gxz_rhs[idx] = -2.0 * alpn1 * l_Axz + ESC_F1o3 * l_gxz * div_beta + l_gxx * betaxz + l_gxy * betayz + l_gyz * betayx + l_gzz * betazx - l_gxz * betayy;

    const double cGxxx = 0.5 * (gupxx * gxxx + gupxy * (2.0 * gxyx - gxxy) + gupxz * (2.0 * gxzx - gxxz));
    const double cGyxx = 0.5 * (gupxy * gxxx + gupyy * (2.0 * gxyx - gxxy) + gupyz * (2.0 * gxzx - gxxz));
    const double cGzxx = 0.5 * (gupxz * gxxx + gupyz * (2.0 * gxyx - gxxy) + gupzz * (2.0 * gxzx - gxxz));
    const double cGxyy = 0.5 * (gupxx * (2.0 * gxyy - gyyx) + gupxy * gyyy + gupxz * (2.0 * gyzy - gyyz));
    const double cGyyy = 0.5 * (gupxy * (2.0 * gxyy - gyyx) + gupyy * gyyy + gupyz * (2.0 * gyzy - gyyz));
    const double cGzyy = 0.5 * (gupxz * (2.0 * gxyy - gyyx) + gupyz * gyyy + gupzz * (2.0 * gyzy - gyyz));
    const double cGxzz = 0.5 * (gupxx * (2.0 * gxzz_m - gzzx) + gupxy * (2.0 * gyzz_m - gzzy) + gupxz * gzzz_m);
    const double cGyzz = 0.5 * (gupxy * (2.0 * gxzz_m - gzzx) + gupyy * (2.0 * gyzz_m - gzzy) + gupyz * gzzz_m);
    const double cGzzz = 0.5 * (gupxz * (2.0 * gxzz_m - gzzx) + gupyz * (2.0 * gyzz_m - gzzy) + gupzz * gzzz_m);
    const double cGxxy = 0.5 * (gupxx * gxxy + gupxy * gyyx + gupxz * (gxzy + gyzx - gxyz_m));
    const double cGyxy = 0.5 * (gupxy * gxxy + gupyy * gyyx + gupyz * (gxzy + gyzx - gxyz_m));
    const double cGzxy = 0.5 * (gupxz * gxxy + gupyz * gyyx + gupzz * (gxzy + gyzx - gxyz_m));
    const double cGxxz = 0.5 * (gupxx * gxxz + gupxy * (gxyz_m + gyzx - gxzy) + gupxz * gzzx);
    const double cGyxz = 0.5 * (gupxy * gxxz + gupyy * (gxyz_m + gyzx - gxzy) + gupyz * gzzx);
    const double cGzxz = 0.5 * (gupxz * gxxz + gupyz * (gxyz_m + gyzx - gxzy) + gupzz * gzzx);
    const double cGxyz = 0.5 * (gupxx * (gxyz_m + gxzy - gyzx) + gupxy * gyyz + gupxz * gzzy);
    const double cGyyz = 0.5 * (gupxy * (gxyz_m + gxzy - gyzx) + gupyy * gyyz + gupyz * gzzy);
    const double cGzyz = 0.5 * (gupxz * (gxyz_m + gxzy - gyzx) + gupyz * gyyz + gupzz * gzzy);

    const double pGxxx = Gamxxx[idx], pGxxy = Gamxxy[idx], pGxxz = Gamxxz[idx];
    const double pGxyy = Gamxyy[idx], pGxyz = Gamxyz[idx], pGxzz = Gamxzz[idx];
    const double pGyxx = Gamyxx[idx], pGyxy = Gamyxy[idx], pGyxz = Gamyxz[idx];
    const double pGyyy = Gamyyy[idx], pGyyz = Gamyyz[idx], pGyzz = Gamyzz[idx];
    const double pGzxx = Gamzxx[idx], pGzxy = Gamzxy[idx], pGzxz = Gamzxz[idx];
    const double pGzyy = Gamzyy[idx], pGzyz = Gamzyz[idx], pGzzz = Gamzzz[idx];

    const double D2a_xx = Lapxx - pGxxx * Lapx - pGyxx * Lapy - pGzxx * Lapz;
    const double D2a_xy = Lapxy - pGxxy * Lapx - pGyxy * Lapy - pGzxy * Lapz;
    const double D2a_xz = Lapxz - pGxxz * Lapx - pGyxz * Lapy - pGzxz * Lapz;
    const double D2a_yy = Lapyy - pGxyy * Lapx - pGyyy * Lapy - pGzyy * Lapz;
    const double D2a_yz = Lapyz - pGxyz * Lapx - pGyyz * Lapy - pGzyz * Lapz;
    const double D2a_zz = Lapzz - pGxzz * Lapx - pGyzz * Lapy - pGzzz * Lapz;
    const double trD2a = gupxx * D2a_xx + gupyy * D2a_yy + gupzz * D2a_zz + 2.0 * (gupxy * D2a_xy + gupxz * D2a_xz + gupyz * D2a_yz);

    const double Au_xx = gupxx * l_Axx + gupxy * l_Axy + gupxz * l_Axz;
    const double Au_xy = gupxx * l_Axy + gupxy * l_Ayy + gupxz * l_Ayz;
    const double Au_xz = gupxx * l_Axz + gupxy * l_Ayz + gupxz * l_Azz;
    const double Au_yx = gupxy * l_Axx + gupyy * l_Axy + gupyz * l_Axz;
    const double Au_yy = gupxy * l_Axy + gupyy * l_Ayy + gupyz * l_Ayz;
    const double Au_yz = gupxy * l_Axz + gupyy * l_Ayz + gupyz * l_Azz;
    const double Au_zx = gupxz * l_Axx + gupyz * l_Axy + gupzz * l_Axz;
    const double Au_zy = gupxz * l_Axy + gupyz * l_Ayy + gupzz * l_Ayz;
    const double Au_zz = gupxz * l_Axz + gupyz * l_Ayz + gupzz * l_Azz;

    const double A2_xx = l_Axx * Au_xx + l_Axy * Au_yx + l_Axz * Au_zx;
    const double A2_xy = l_Axx * Au_xy + l_Axy * Au_yy + l_Axz * Au_zy;
    const double A2_xz = l_Axx * Au_xz + l_Axy * Au_yz + l_Axz * Au_zz;
    const double A2_yy = l_Axy * Au_xy + l_Ayy * Au_yy + l_Ayz * Au_zy;
    const double A2_yz = l_Axy * Au_xz + l_Ayy * Au_yz + l_Ayz * Au_zz;
    const double A2_zz = l_Axz * Au_xz + l_Ayz * Au_yz + l_Azz * Au_zz;
    const double trA2 = gupxx * A2_xx + gupyy * A2_yy + gupzz * A2_zz
        + 2.0 * (gupxy * A2_xy + gupxz * A2_xz + gupyz * A2_yz);

    const double s_trace = chin1 * (gupxx * Sxx[idx] + gupyy * Syy[idx] + gupzz * Szz[idx] + 2.0 * (gupxy * Sxy[idx] + gupxz * Sxz[idx] + gupyz * Syz[idx]));
    const double src_xx = alpn1 * (Rxx[idx] - ESC_EIGHT * M_PI * Sxx[idx]) - D2a_xx;
    const double src_xy = alpn1 * (Rxy[idx] - ESC_EIGHT * M_PI * Sxy[idx]) - D2a_xy;
    const double src_xz = alpn1 * (Rxz[idx] - ESC_EIGHT * M_PI * Sxz[idx]) - D2a_xz;
    const double src_yy = alpn1 * (Ryy[idx] - ESC_EIGHT * M_PI * Syy[idx]) - D2a_yy;
    const double src_yz = alpn1 * (Ryz[idx] - ESC_EIGHT * M_PI * Syz[idx]) - D2a_yz;
    const double src_zz = alpn1 * (Rzz[idx] - ESC_EIGHT * M_PI * Szz[idx]) - D2a_zz;
    const double tf_trace = ESC_F1o3 * (gupxx * src_xx + gupyy * src_yy + gupzz * src_zz + 2.0 * (gupxy * src_xy + gupxz * src_xz + gupyz * src_yz));

    Axx_rhs[idx] = chin1 * (src_xx - l_gxx * tf_trace) + alpn1 * (val_trK * l_Axx - 2.0 * A2_xx) + 2.0 * (l_Axx * betaxx + l_Axy * betayx + l_Axz * betazx) - ESC_F2o3 * l_Axx * div_beta;
    Axy_rhs[idx] = chin1 * (src_xy - l_gxy * tf_trace) + alpn1 * (val_trK * l_Axy - 2.0 * A2_xy) + l_Axx * betaxy + l_Axz * betazy + l_Ayy * betayx + l_Ayz * betazx + ESC_F1o3 * l_Axy * div_beta - l_Axy * betazz;
    Axz_rhs[idx] = chin1 * (src_xz - l_gxz * tf_trace) + alpn1 * (val_trK * l_Axz - 2.0 * A2_xz) + l_Axx * betaxz + l_Axy * betayz + l_Ayz * betayx + l_Azz * betazx + ESC_F1o3 * l_Axz * div_beta - l_Axz * betayy;
    Ayy_rhs[idx] = chin1 * (src_yy - l_gyy * tf_trace) + alpn1 * (val_trK * l_Ayy - 2.0 * A2_yy) + 2.0 * (l_Axy * betaxy + l_Ayy * betayy + l_Ayz * betazy) - ESC_F2o3 * l_Ayy * div_beta;
    Ayz_rhs[idx] = chin1 * (src_yz - l_gyz * tf_trace) + alpn1 * (val_trK * l_Ayz - 2.0 * A2_yz) + l_Axy * betaxz + l_Ayy * betayz + l_Axz * betaxy + l_Azz * betazy + ESC_F1o3 * l_Ayz * div_beta - l_Ayz * betaxx;
    Azz_rhs[idx] = chin1 * (src_zz - l_gzz * tf_trace) + alpn1 * (val_trK * l_Azz - 2.0 * A2_zz) + 2.0 * (l_Axz * betaxz + l_Ayz * betayz + l_Azz * betazz) - ESC_F2o3 * l_Azz * div_beta;

    trK_rhs[idx] = -chin1 * trD2a + alpn1 * (ESC_F1o3 * val_trK * val_trK + trA2 + ESC_FOUR_PI * (rho[idx] + s_trace));
    Lap_rhs[idx] = -2.0 * alpn1 * val_trK;

    const double Aup_xx = gupxx * gupxx * l_Axx + gupxy * gupxy * l_Ayy + gupxz * gupxz * l_Azz
        + 2.0 * (gupxx * gupxy * l_Axy + gupxx * gupxz * l_Axz + gupxy * gupxz * l_Ayz);
    const double Aup_yy = gupxy * gupxy * l_Axx + gupyy * gupyy * l_Ayy + gupyz * gupyz * l_Azz
        + 2.0 * (gupxy * gupyy * l_Axy + gupxy * gupyz * l_Axz + gupyy * gupyz * l_Ayz);
    const double Aup_zz = gupxz * gupxz * l_Axx + gupyz * gupyz * l_Ayy + gupzz * gupzz * l_Azz
        + 2.0 * (gupxz * gupyz * l_Axy + gupxz * gupzz * l_Axz + gupyz * gupzz * l_Ayz);
    const double Aup_xy = gupxx * gupxy * l_Axx + gupxy * gupyy * l_Ayy + gupxz * gupyz * l_Azz
        + (gupxx * gupyy + gupxy * gupxy) * l_Axy
        + (gupxx * gupyz + gupxz * gupxy) * l_Axz
        + (gupxy * gupyz + gupxz * gupyy) * l_Ayz;
    const double Aup_xz = gupxx * gupxz * l_Axx + gupxy * gupyz * l_Ayy + gupxz * gupzz * l_Azz
        + (gupxx * gupyz + gupxy * gupxz) * l_Axy
        + (gupxx * gupzz + gupxz * gupxz) * l_Axz
        + (gupxy * gupzz + gupxz * gupyz) * l_Ayz;
    const double Aup_yz = gupxy * gupxz * l_Axx + gupyy * gupyz * l_Ayy + gupyz * gupzz * l_Azz
        + (gupxy * gupyz + gupyy * gupxz) * l_Axy
        + (gupxy * gupzz + gupyz * gupxz) * l_Axz
        + (gupyy * gupzz + gupyz * gupyz) * l_Ayz;
    const double Gamxa = gupxx * cGxxx + gupyy * cGxyy + gupzz * cGxzz + 2.0 * (gupxy * cGxxy + gupxz * cGxxz + gupyz * cGxyz);
    const double Gamya = gupxx * cGyxx + gupyy * cGyyy + gupzz * cGyzz + 2.0 * (gupxy * cGyxy + gupxz * cGyxz + gupyz * cGyyz);
    const double Gamza = gupxx * cGzxx + gupyy * cGzyy + gupzz * cGzzz + 2.0 * (gupxy * cGzxy + gupxz * cGzxz + gupyz * cGzyz);
    const double fxx_beta = bx_xx + by_xy + bz_xz;
    const double fxy_beta = bx_xy + by_yy + bz_yz;
    const double fxz_beta = bx_xz + by_yz + bz_zz;
    const double partial_Gamx = ESC_F1o3 * (gupxx * fxx_beta + gupxy * fxy_beta + gupxz * fxz_beta)
        + gupxx * bx_xx + gupyy * bx_yy + gupzz * bx_zz
        + 2.0 * (gupxy * bx_xy + gupxz * bx_xz + gupyz * bx_yz);
    const double partial_Gamy = ESC_F1o3 * (gupxy * fxx_beta + gupyy * fxy_beta + gupyz * fxz_beta)
        + gupxx * by_xx + gupyy * by_yy + gupzz * by_zz
        + 2.0 * (gupxy * by_xy + gupxz * by_xz + gupyz * by_yz);
    const double partial_Gamz = ESC_F1o3 * (gupxz * fxx_beta + gupyz * fxy_beta + gupzz * fxz_beta)
        + gupxx * bz_xx + gupyy * bz_yy + gupzz * bz_zz
        + 2.0 * (gupxy * bz_xy + gupxz * bz_xz + gupyz * bz_yz);

    double gxrhs = -2.0 * (Lapx * Aup_xx + Lapy * Aup_xy + Lapz * Aup_xz)
        + 2.0 * alpn1 * (-ESC_F3o2 * inv_chin1 * (chix * Aup_xx + chiy * Aup_xy + chiz * Aup_xz)
        - gupxx * (ESC_F2o3 * Kx + ESC_EIGHT * M_PI * Sx[idx])
        - gupxy * (ESC_F2o3 * Ky + ESC_EIGHT * M_PI * Sy[idx])
        - gupxz * (ESC_F2o3 * Kz + ESC_EIGHT * M_PI * Sz[idx])
        + cGxxx * Aup_xx + cGxyy * Aup_yy + cGxzz * Aup_zz + 2.0 * (cGxxy * Aup_xy + cGxxz * Aup_xz + cGxyz * Aup_yz));
    double gyrhs = -2.0 * (Lapx * Aup_xy + Lapy * Aup_yy + Lapz * Aup_yz)
        + 2.0 * alpn1 * (-ESC_F3o2 * inv_chin1 * (chix * Aup_xy + chiy * Aup_yy + chiz * Aup_yz)
        - gupxy * (ESC_F2o3 * Kx + ESC_EIGHT * M_PI * Sx[idx])
        - gupyy * (ESC_F2o3 * Ky + ESC_EIGHT * M_PI * Sy[idx])
        - gupyz * (ESC_F2o3 * Kz + ESC_EIGHT * M_PI * Sz[idx])
        + cGyxx * Aup_xx + cGyyy * Aup_yy + cGyzz * Aup_zz + 2.0 * (cGyxy * Aup_xy + cGyxz * Aup_xz + cGyyz * Aup_yz));
    double gzrhs = -2.0 * (Lapx * Aup_xz + Lapy * Aup_yz + Lapz * Aup_zz)
        + 2.0 * alpn1 * (-ESC_F3o2 * inv_chin1 * (chix * Aup_xz + chiy * Aup_yz + chiz * Aup_zz)
        - gupxz * (ESC_F2o3 * Kx + ESC_EIGHT * M_PI * Sx[idx])
        - gupyz * (ESC_F2o3 * Ky + ESC_EIGHT * M_PI * Sy[idx])
        - gupzz * (ESC_F2o3 * Kz + ESC_EIGHT * M_PI * Sz[idx])
        + cGzxx * Aup_xx + cGzyy * Aup_yy + cGzzz * Aup_zz + 2.0 * (cGzxy * Aup_xy + cGzxz * Aup_xz + cGzyz * Aup_yz));
    gxrhs += ESC_F2o3 * Gamxa * div_beta - (Gamxa * betaxx + Gamya * betaxy + Gamza * betaxz)
          + partial_Gamx;
    gyrhs += ESC_F2o3 * Gamya * div_beta - (Gamxa * betayx + Gamya * betayy + Gamza * betayz)
          + partial_Gamy;
    gzrhs += ESC_F2o3 * Gamza * div_beta - (Gamxa * betazx + Gamya * betazy + Gamza * betazz)
          + partial_Gamz;
    Gamx_rhs[idx] = gxrhs; Gamy_rhs[idx] = gyrhs; Gamz_rhs[idx] = gzrhs;

    betax_rhs[idx] = ESC_FF * dtSfx[idx];
    betay_rhs[idx] = ESC_FF * dtSfy[idx];
    betaz_rhs[idx] = ESC_FF * dtSfz[idx];
    dtSfx_rhs[idx] = gxrhs - ESC_ETA * dtSfx[idx];
    dtSfy_rhs[idx] = gyrhs - ESC_ETA * dtSfy[idx];
    dtSfz_rhs[idx] = gzrhs - ESC_ETA * dtSfz[idx];

#undef SHC_FDER
#undef SHC_FDDER
}

template<int GW>
__global__ void bssn_escalar_ss_advect_ko_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1, int pex2,
    const double* __restrict__ crho, const double* __restrict__ sigma, const double* __restrict__ Rcoord,
    const double* __restrict__ drhodx, const double* __restrict__ drhody, const double* __restrict__ drhodz,
    const double* __restrict__ dsigmadx, const double* __restrict__ dsigmady, const double* __restrict__ dsigmadz,
    const double* __restrict__ dRdx, const double* __restrict__ dRdy, const double* __restrict__ dRdz,
    const double* __restrict__ betax, const double* __restrict__ betay, const double* __restrict__ betaz,
    const double* __restrict__ f, double* __restrict__ f_rhs,
    double sym1, double sym2, double sym3, int symmetry, int lev, double eps, int sst)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;
    const int idx = IDX3D_PAD(i, j, k, pex0, pex1);
    const int ex[3] = {ex0, ex1, ex2};
    const int pex[3] = {pex0, pex1, pex2};
    double fx, fy, fz;
    d_point_fderivs_shc_gw<GW>(ex, pex, f, &fx, &fy, &fz, crho, sigma, Rcoord,
                               sym1, sym2, sym3, symmetry, 0, sst,
                               drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz, i, j, k);
    f_rhs[idx] += betax[idx] * fx + betay[idx] * fy + betaz[idx] * fz;
    if (eps > 0.0) {
        f_rhs[idx] += d_kodis_sh_point<GW>(ex, pex, f, crho, sigma, Rcoord, sym1, sym2, sym3, symmetry, eps, sst, i, j, k);
    }
}

static inline void scalar_grid(int* ex, dim3& grid, dim3& block)
{
    block = dim3(8, 8, 4);
    grid = dim3((ex[0] + block.x - 1) / block.x,
                (ex[1] + block.y - 1) / block.y,
                (ex[2] + block.z - 1) / block.z);
}

static inline void scalar_advect_grid(int* ex, dim3& grid, dim3& block)
{
    block = dim3(32, 8, 1);
    grid = dim3((ex[0] + block.x - 1) / block.x,
                (ex[1] + block.y - 1) / block.y,
                (ex[2] + block.z - 1) / block.z);
}

void gpu_compute_rhs_scalar_launch(cudaStream_t& stream, int* ex, int* pex, double,
                                   double* X, double* Y, double* Z,
                                   double* Sphi, double* Spi,
                                   double* Sphi_rhs, double* Spi_rhs,
                                   int symmetry, int lev, double eps)
{
    dim3 grid, block;
    scalar_grid(ex, grid, block);
    scalar_rhs_kernel<ghost_width><<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2], pex[0], pex[1], pex[2],
        X, Y, Z, Sphi, Spi, Sphi_rhs, Spi_rhs, symmetry, lev, eps);
}

void gpu_compute_rhs_scalar_ss_launch(cudaStream_t& stream, int* ex, int* pex, double,
                                      double* crho, double* sigma, double* R,
                                      double*, double*, double*,
                                      double* drhodx, double* drhody, double* drhodz,
                                      double* dsigmadx, double* dsigmady, double* dsigmadz,
                                      double* dRdx, double* dRdy, double* dRdz,
                                      double* drhodxx, double* drhodxy, double* drhodxz,
                                      double* drhodyy, double* drhodyz, double* drhodzz,
                                      double* dsigmadxx, double* dsigmadxy, double* dsigmadxz,
                                      double* dsigmadyy, double* dsigmadyz, double* dsigmadzz,
                                      double* dRdxx, double* dRdxy, double* dRdxz,
                                      double* dRdyy, double* dRdyz, double* dRdzz,
                                      double* Sphi, double* Spi,
                                      double* Sphi_rhs, double* Spi_rhs,
                                      int symmetry, int lev, double eps, int sst)
{
    dim3 grid, block;
    scalar_grid(ex, grid, block);
    scalar_rhs_ss_kernel<ghost_width><<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2], pex[0], pex[1], pex[2],
        crho, sigma, R,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        drhodxx, drhodxy, drhodxz, drhodyy, drhodyz, drhodzz,
        dsigmadxx, dsigmadxy, dsigmadxz, dsigmadyy, dsigmadyz, dsigmadzz,
        dRdxx, dRdxy, dRdxz, dRdyy, dRdyz, dRdzz,
        Sphi, Spi, Sphi_rhs, Spi_rhs, symmetry, lev, eps, sst);
}

void gpu_compute_rhs_bssn_escalar_launch(
    cudaStream_t &stream, int* ex, int* pex, double T, double* X, double* Y, double* Z,
    double* chi, double* trK,
    double* dxx, double* gxy, double* gxz, double* dyy, double* gyz, double* dzz,
    double* Axx, double* Axy, double* Axz, double* Ayy, double* Ayz, double* Azz,
    double* Gamx, double* Gamy, double* Gamz, double* Lap,
    double* betax, double* betay, double* betaz,
    double* dtSfx, double* dtSfy, double* dtSfz,
    double* Sphi, double* Spi,
    double* chi_rhs, double* trK_rhs,
    double* gxx_rhs, double* gxy_rhs, double* gxz_rhs, double* gyy_rhs, double* gyz_rhs, double* gzz_rhs,
    double* Axx_rhs, double* Axy_rhs, double* Axz_rhs, double* Ayy_rhs, double* Ayz_rhs, double* Azz_rhs,
    double* Gamx_rhs, double* Gamy_rhs, double* Gamz_rhs, double* Lap_rhs,
    double* betax_rhs, double* betay_rhs, double* betaz_rhs,
    double* dtSfx_rhs, double* dtSfy_rhs, double* dtSfz_rhs,
    double* Sphi_rhs, double* Spi_rhs,
    double* rho, double* Sx, double* Sy, double* Sz,
    double* Sxx, double* Sxy, double* Sxz, double* Syy, double* Syz, double* Szz,
    double* Gamxxx, double* Gamxxy, double* Gamxxz, double* Gamxyy, double* Gamxyz, double* Gamxzz,
    double* Gamyxx, double* Gamyxy, double* Gamyxz, double* Gamyyy, double* Gamyyz, double* Gamyzz,
    double* Gamzxx, double* Gamzxy, double* Gamzxz, double* Gamzyy, double* Gamzyz, double* Gamzzz,
    double* Rxx, double* Rxy, double* Rxz, double* Ryy, double* Ryz, double* Rzz,
    double* ham_Res, double* movx_Res, double* movy_Res, double* movz_Res,
    double* Gmx_Res, double* Gmy_Res, double* Gmz_Res,
    int symmetry, int lev, double eps, int co)
{
    double a2, phi0, r0, sigma0, l2;
    load_escalar_parameters(a2, phi0, r0, sigma0, l2);

    constexpr int smem_size = 3 * TileParams<ghost_width>::SIZE * sizeof(double);
    dim3 grid, block;
    scalar_grid(ex, grid, block);

    // 1. FUSED ricci + matter + eval kernel (eliminates 37 intermediate field round-trips)
    {
        static bool smem_attr_fused = false;
        if (!smem_attr_fused) {
            cudaFuncSetAttribute(bssn_ricci_eval_escalar_fused_kernel<ghost_width, GAUGE>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
            smem_attr_fused = true;
        }
        bssn_ricci_eval_escalar_fused_kernel<ghost_width, GAUGE><<<grid, block, smem_size, stream>>>(
            ex[0], ex[1], ex[2], pex[0], pex[1], pex[2],
            symmetry, lev,
            BHN, PBH[0], PBH[1], PBH[2], PBH[3], PBH[4], PBH[5],
            Mass[0], Mass[1],
            X, Y, Z, chi, trK, dxx, gxy, gxz, dyy, gyz, dzz,
            Axx, Axy, Axz, Ayy, Ayz, Azz, Gamx, Gamy, Gamz, Lap,
            betax, betay, betaz, dtSfx, dtSfy, dtSfz,
            Sphi, Spi, Sphi_rhs, Spi_rhs,
            rho, Sx, Sy, Sz, Sxx, Sxy, Sxz, Syy, Syz, Szz,
            Gamxxx, Gamxxy, Gamxxz, Gamxyy, Gamxyz, Gamxzz,
            Gamyxx, Gamyxy, Gamyxz, Gamyyy, Gamyyz, Gamyzz,
            Gamzxx, Gamzxy, Gamzxz, Gamzyy, Gamzyz, Gamzzz,
            Rxx, Rxy, Rxz, Ryy, Ryz, Rzz,
            chi_rhs, trK_rhs, gxx_rhs, gxy_rhs, gxz_rhs, gyy_rhs, gyz_rhs, gzz_rhs,
            Axx_rhs, Axy_rhs, Axz_rhs, Ayy_rhs, Ayz_rhs, Azz_rhs,
            Gamx_rhs, Gamy_rhs, Gamz_rhs, Lap_rhs,
            betax_rhs, betay_rhs, betaz_rhs,
            dtSfx_rhs, dtSfy_rhs, dtSfz_rhs,
            a2, co);
    }
    { cudaError_t e=cudaGetLastError(); if(e!=cudaSuccess){fprintf(stderr,"LAUNCH FAIL [ricci-eval-escalar-fused]: %s (%s:%d)\n",cudaGetErrorString(e),__FILE__,__LINE__);MPI_Abort(MPI_COMM_WORLD,1);}}

    // 2. Advection (smem-tiled, fused with scalar advect+KO)
    {
        dim3 block_adv(32, 8, 1);
        dim3 grid_adv(
            (ex[0] + block_adv.x - 1) / block_adv.x,
            (ex[1] + block_adv.y - 1) / block_adv.y,
            (ex[2] + block_adv.z - 1) / block_adv.z
        );
        constexpr int esc_adv_max_dist = (ghost_width >= 4) ? 5 : ghost_width;
        constexpr size_t esc_adv_smem = AdvTileParams<esc_adv_max_dist>::SIZE * sizeof(double);
        static bool esc_adv_attr = false;
        if (!esc_adv_attr) {
            cudaFuncSetAttribute(bssn_advection_dissipation_smem_kernel<ghost_width>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, esc_adv_smem);
            esc_adv_attr = true;
        }
        bssn_advection_dissipation_smem_kernel<ghost_width><<<grid_adv, block_adv, esc_adv_smem, stream>>>(
            ex[0], ex[1], ex[2], pex[0], pex[1], pex[2], symmetry, lev, eps, X, Y, Z,
            betax, betay, betaz, dxx, gxy, gxz, dyy, gyz, dzz,
            Axx, Axy, Axz, Ayy, Ayz, Azz, chi, trK, Gamx, Gamy, Gamz, Lap, dtSfx, dtSfy, dtSfz,
            gxx_rhs, gxy_rhs, gxz_rhs, gyy_rhs, gyz_rhs, gzz_rhs,
            Axx_rhs, Axy_rhs, Axz_rhs, Ayy_rhs, Ayz_rhs, Azz_rhs,
            chi_rhs, trK_rhs, Gamx_rhs, Gamy_rhs, Gamz_rhs, Lap_rhs,
            betax_rhs, betay_rhs, betaz_rhs, dtSfx_rhs, dtSfy_rhs, dtSfz_rhs,
            Sphi, Spi, Sphi_rhs, Spi_rhs);
        { cudaError_t e=cudaGetLastError(); if(e!=cudaSuccess){fprintf(stderr,"LAUNCH FAIL [advection-escalar-smem]: %s (%s:%d)\n",cudaGetErrorString(e),__FILE__,__LINE__);MPI_Abort(MPI_COMM_WORLD,1);}}
    }

    // 3. Constraints (via wrapper, predictor only)
    if (co == 0) {
        gpu_compute_constraints_only_launch(
            stream, ex, pex, T, X, Y, Z, chi, trK, dxx, gxy, gxz, dyy, gyz, dzz,
            Axx, Axy, Axz, Ayy, Ayz, Azz, Gamx, Gamy, Gamz, Lap, betax, betay, betaz,
            dtSfx, dtSfy, dtSfz, chi_rhs, trK_rhs, gxx_rhs, gxy_rhs, gxz_rhs, gyy_rhs, gyz_rhs, gzz_rhs,
            Axx_rhs, Axy_rhs, Axz_rhs, Ayy_rhs, Ayz_rhs, Azz_rhs, Gamx_rhs, Gamy_rhs, Gamz_rhs, Lap_rhs,
            betax_rhs, betay_rhs, betaz_rhs, dtSfx_rhs, dtSfy_rhs, dtSfz_rhs,
            rho, Sx, Sy, Sz, Sxx, Sxy, Sxz, Syy, Syz, Szz,
            Gamxxx, Gamxxy, Gamxxz, Gamxyy, Gamxyz, Gamxzz, Gamyxx, Gamyxy, Gamyxz,
            Gamyyy, Gamyyz, Gamyzz, Gamzxx, Gamzxy, Gamzxz, Gamzyy, Gamzyz, Gamzzz,
            Rxx, Rxy, Rxz, Ryy, Ryz, Rzz, ham_Res, movx_Res, movy_Res, movz_Res,
            Gmx_Res, Gmy_Res, Gmz_Res, symmetry, lev, eps, co);
    }
}

void gpu_compute_rhs_bssn_escalar_ss_launch(
    cudaStream_t &stream, int* ex, int* pex, double,
    double* crho, double* sigma, double* R,
    double* X, double* Y, double* Z,
    double* drhodx, double* drhody, double* drhodz,
    double* dsigmadx, double* dsigmady, double* dsigmadz,
    double* dRdx, double* dRdy, double* dRdz,
    double* drhodxx, double* drhodxy, double* drhodxz,
    double* drhodyy, double* drhodyz, double* drhodzz,
    double* dsigmadxx, double* dsigmadxy, double* dsigmadxz,
    double* dsigmadyy, double* dsigmadyz, double* dsigmadzz,
    double* dRdxx, double* dRdxy, double* dRdxz,
    double* dRdyy, double* dRdyz, double* dRdzz,
    double* chi, double* trK,
    double* dxx, double* gxy, double* gxz, double* dyy, double* gyz, double* dzz,
    double* Axx, double* Axy, double* Axz, double* Ayy, double* Ayz, double* Azz,
    double* Gamx, double* Gamy, double* Gamz, double* Lap,
    double* betax, double* betay, double* betaz,
    double* dtSfx, double* dtSfy, double* dtSfz,
    double* Sphi, double* Spi,
    double* chi_rhs, double* trK_rhs,
    double* gxx_rhs, double* gxy_rhs, double* gxz_rhs, double* gyy_rhs, double* gyz_rhs, double* gzz_rhs,
    double* Axx_rhs, double* Axy_rhs, double* Axz_rhs, double* Ayy_rhs, double* Ayz_rhs, double* Azz_rhs,
    double* Gamx_rhs, double* Gamy_rhs, double* Gamz_rhs, double* Lap_rhs,
    double* betax_rhs, double* betay_rhs, double* betaz_rhs,
    double* dtSfx_rhs, double* dtSfy_rhs, double* dtSfz_rhs,
    double* Sphi_rhs, double* Spi_rhs,
    double* rho, double* Sx, double* Sy, double* Sz,
    double* Sxx, double* Sxy, double* Sxz, double* Syy, double* Syz, double* Szz,
    double* Gamxxx, double* Gamxxy, double* Gamxxz, double* Gamxyy, double* Gamxyz, double* Gamxzz,
    double* Gamyxx, double* Gamyxy, double* Gamyxz, double* Gamyyy, double* Gamyyz, double* Gamyzz,
    double* Gamzxx, double* Gamzxy, double* Gamzxz, double* Gamzyy, double* Gamzyz, double* Gamzzz,
    double* Rxx, double* Rxy, double* Rxz, double* Ryy, double* Ryz, double* Rzz,
    double* ham_Res, double* movx_Res, double* movy_Res, double* movz_Res,
    double* Gmx_Res, double* Gmy_Res, double* Gmz_Res,
    int symmetry, int lev, double eps, int sst, int co)
{
    dim3 grid, block;
    scalar_grid(ex, grid, block);
    double a2, phi0, r0, sigma0, l2;
    load_escalar_parameters(a2, phi0, r0, sigma0, l2);

    escalar_matter_ss_kernel<ghost_width><<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2], pex[0], pex[1], pex[2],
        crho, sigma, R,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        drhodxx, drhodxy, drhodxz, drhodyy, drhodyz, drhodzz,
        dsigmadxx, dsigmadxy, dsigmadxz, dsigmadyy, dsigmadyz, dsigmadzz,
        dRdxx, dRdxy, dRdxz, dRdyy, dRdyz, dRdzz,
        chi, trK, dxx, gxy, gxz, dyy, gyz, dzz, Gamx, Gamy, Gamz, Lap,
        Sphi, Spi, Sphi_rhs, Spi_rhs, rho, Sx, Sy, Sz, Sxx, Sxy, Sxz, Syy, Syz, Szz,
        a2, symmetry, lev, sst);

    gpu_ricci_gamma_ss_launch(
        stream, ex, pex, crho, sigma, R, chi,
        dxx, gxy, gxz, dyy, gyz, dzz, Gamx, Gamy, Gamz,
        Gamxxx, Gamxxy, Gamxxz, Gamxyy, Gamxyz, Gamxzz,
        Gamyxx, Gamyxy, Gamyxz, Gamyyy, Gamyyz, Gamyzz,
        Gamzxx, Gamzxy, Gamzxz, Gamzyy, Gamzyz, Gamzzz,
        Rxx, Rxy, Rxz, Ryy, Ryz, Rzz, symmetry, sst);

    bssn_escalar_ss_eval_kernel<ghost_width><<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2], pex[0], pex[1], pex[2],
        crho, sigma, R,
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
        drhodxx, drhodxy, drhodxz, drhodyy, drhodyz, drhodzz,
        dsigmadxx, dsigmadxy, dsigmadxz, dsigmadyy, dsigmadyz, dsigmadzz,
        dRdxx, dRdxy, dRdxz, dRdyy, dRdyz, dRdzz,
        chi, trK, dxx, gxy, gxz, dyy, gyz, dzz,
        Axx, Axy, Axz, Ayy, Ayz, Azz, Gamx, Gamy, Gamz, Lap,
        betax, betay, betaz, dtSfx, dtSfy, dtSfz,
        rho, Sx, Sy, Sz, Sxx, Sxy, Sxz, Syy, Syz, Szz,
        Gamxxx, Gamxxy, Gamxxz, Gamxyy, Gamxyz, Gamxzz,
        Gamyxx, Gamyxy, Gamyxz, Gamyyy, Gamyyz, Gamyzz,
        Gamzxx, Gamzxy, Gamzxz, Gamzyy, Gamzyz, Gamzzz,
        Rxx, Rxy, Rxz, Ryy, Ryz, Rzz,
        chi_rhs, trK_rhs, gxx_rhs, gxy_rhs, gxz_rhs, gyy_rhs, gyz_rhs, gzz_rhs,
        Axx_rhs, Axy_rhs, Axz_rhs, Ayy_rhs, Ayz_rhs, Azz_rhs,
        Gamx_rhs, Gamy_rhs, Gamz_rhs, Lap_rhs,
        betax_rhs, betay_rhs, betaz_rhs, dtSfx_rhs, dtSfy_rhs, dtSfz_rhs,
        symmetry, lev, sst);

#define LAUNCH_SH_ADV(F, RHS, SX, SY, SZ) \
    bssn_escalar_ss_advect_ko_kernel<ghost_width><<<grid, block, 0, stream>>>( \
        ex[0], ex[1], ex[2], pex[0], pex[1], pex[2], crho, sigma, R, \
        drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz, \
        betax, betay, betaz, F, RHS, SX, SY, SZ, symmetry, lev, eps, sst)

    LAUNCH_SH_ADV(chi, chi_rhs, 1.0, 1.0, 1.0);
    LAUNCH_SH_ADV(trK, trK_rhs, 1.0, 1.0, 1.0);
    LAUNCH_SH_ADV(dxx, gxx_rhs, 1.0, 1.0, 1.0);
    LAUNCH_SH_ADV(gxy, gxy_rhs, -1.0, -1.0, 1.0);
    LAUNCH_SH_ADV(gxz, gxz_rhs, -1.0, 1.0, -1.0);
    LAUNCH_SH_ADV(dyy, gyy_rhs, 1.0, 1.0, 1.0);
    LAUNCH_SH_ADV(gyz, gyz_rhs, 1.0, -1.0, -1.0);
    LAUNCH_SH_ADV(dzz, gzz_rhs, 1.0, 1.0, 1.0);
    LAUNCH_SH_ADV(Axx, Axx_rhs, 1.0, 1.0, 1.0);
    LAUNCH_SH_ADV(Axy, Axy_rhs, -1.0, -1.0, 1.0);
    LAUNCH_SH_ADV(Axz, Axz_rhs, -1.0, 1.0, -1.0);
    LAUNCH_SH_ADV(Ayy, Ayy_rhs, 1.0, 1.0, 1.0);
    LAUNCH_SH_ADV(Ayz, Ayz_rhs, 1.0, -1.0, -1.0);
    LAUNCH_SH_ADV(Azz, Azz_rhs, 1.0, 1.0, 1.0);
    LAUNCH_SH_ADV(Gamx, Gamx_rhs, -1.0, 1.0, 1.0);
    LAUNCH_SH_ADV(Gamy, Gamy_rhs, 1.0, -1.0, 1.0);
    LAUNCH_SH_ADV(Gamz, Gamz_rhs, 1.0, 1.0, -1.0);
    LAUNCH_SH_ADV(Lap, Lap_rhs, 1.0, 1.0, 1.0);
    LAUNCH_SH_ADV(betax, betax_rhs, -1.0, 1.0, 1.0);
    LAUNCH_SH_ADV(betay, betay_rhs, 1.0, -1.0, 1.0);
    LAUNCH_SH_ADV(betaz, betaz_rhs, 1.0, 1.0, -1.0);
    LAUNCH_SH_ADV(dtSfx, dtSfx_rhs, -1.0, 1.0, 1.0);
    LAUNCH_SH_ADV(dtSfy, dtSfy_rhs, 1.0, -1.0, 1.0);
    LAUNCH_SH_ADV(dtSfz, dtSfz_rhs, 1.0, 1.0, -1.0);
    LAUNCH_SH_ADV(Sphi, Sphi_rhs, 1.0, 1.0, 1.0);
    LAUNCH_SH_ADV(Spi, Spi_rhs, 1.0, 1.0, 1.0);
#undef LAUNCH_SH_ADV

    if (co == 0) {
        gpu_constraint_bssn_ss_launch(
            stream, ex, pex, crho, sigma, R, X, Y, Z,
            drhodx, drhody, drhodz, dsigmadx, dsigmady, dsigmadz, dRdx, dRdy, dRdz,
            drhodxx, drhodxy, drhodxz, drhodyy, drhodyz, drhodzz,
            dsigmadxx, dsigmadxy, dsigmadxz, dsigmadyy, dsigmadyz, dsigmadzz,
            dRdxx, dRdxy, dRdxz, dRdyy, dRdyz, dRdzz,
            chi, trK, dxx, gxy, gxz, dyy, gyz, dzz,
            Axx, Axy, Axz, Ayy, Ayz, Azz, Gamx, Gamy, Gamz,
            Lap, dtSfx, dtSfy, dtSfz, rho, Sx, Sy, Sz,
            Gamxxx, Gamxxy, Gamxxz, Gamxyy, Gamxyz, Gamxzz,
            Gamyxx, Gamyxy, Gamyxz, Gamyyy, Gamyyz, Gamyzz,
            Gamzxx, Gamzxy, Gamzxz, Gamzyy, Gamzyz, Gamzzz,
            Rxx, Rxy, Rxz, Ryy, Ryz, Rzz,
            ham_Res, movx_Res, movy_Res, movz_Res, Gmx_Res, Gmy_Res, Gmz_Res,
            symmetry, lev, sst);
    }
}
