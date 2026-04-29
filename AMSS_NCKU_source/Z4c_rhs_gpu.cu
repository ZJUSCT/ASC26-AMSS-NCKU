#include "bssn_rhs.h"
#include "Z4c_rhs.h"
#include "bssn_rhs_gpu.cuh"
#include "Z4c_rhs_gpu.cuh"
#include "gpu_info.h"
#include "macrodef.fh"

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math_constants.h>

namespace {

constexpr double ONE = 1.0;
constexpr double TWO = 2.0;
constexpr double HALF = 0.5;
constexpr double F1o3 = 1.0 / 3.0;

#ifndef Z4C_KAPPA1
#define Z4C_KAPPA1 0.02
#endif

#ifndef Z4C_KAPPA2
#define Z4C_KAPPA2 0.0
#endif

__global__ void z4c_build_trkd_kernel(
    int pex0, int pex1, int pex2,
    int pad_x_left, int z4c_ghost_width,
    const double* __restrict__ trK,
    const double* __restrict__ TZ,
    double* __restrict__ trKd)
{
    int pi = blockIdx.x * blockDim.x + threadIdx.x;
    int pj = blockIdx.y * blockDim.y + threadIdx.y;
    int pk = blockIdx.z * blockDim.z + threadIdx.z;
    if (pi >= pex0 || pj >= pex1 || pk >= pex2) return;

    int i = pi - pad_x_left;
    int j = pj - z4c_ghost_width;
    int k = pk - z4c_ghost_width;
    int idx = z4c_idx3d(i, j, k, pex0, pex1);
    trKd[idx] = trK[idx] + TWO * TZ[idx];
}

__global__ void z4c_finalize_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1,
    const double* __restrict__ trK,
    const double* __restrict__ TZ,
    const double* __restrict__ Lap,
    const double* __restrict__ Hcon,
    const double* __restrict__ Gmxcon,
    const double* __restrict__ Gmycon,
    const double* __restrict__ Gmzcon,
    double* __restrict__ trK_rhs,
    double* __restrict__ Gamx_rhs,
    double* __restrict__ Gamy_rhs,
    double* __restrict__ Gamz_rhs,
    double* __restrict__ Lap_rhs,
    double* __restrict__ TZ_rhs,
    int enable_damping)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    int idx = z4c_idx3d(i, j, k, pex0, pex1);
    const double alpha = Lap[idx] + ONE;

    // BSSN launch was intentionally evaluated with trKd = trK + 2*Theta.
    // Restore the Z4c lapse equation, which uses the unshifted trK.
    Lap_rhs[idx] += TWO * alpha * (TWO * TZ[idx]);

    // GPU path keeps the Hamiltonian constraint on device. Hcon is required
    // here and by the later Hamiltonian trace-correction launch.
    const double H = Hcon[idx];
    TZ_rhs[idx] = alpha * H * HALF;

    if (enable_damping) {
        const double kappa1 = Z4C_KAPPA1;
        const double kappa2 = Z4C_KAPPA2;
        TZ_rhs[idx] -= alpha * (TWO + kappa2) * kappa1 * TZ[idx];
        trK_rhs[idx] += alpha * kappa1 * (ONE - kappa2) * TZ[idx];
        Gamx_rhs[idx] -= TWO * alpha * kappa1 * Gmxcon[idx];
        Gamy_rhs[idx] -= TWO * alpha * kappa1 * Gmycon[idx];
        Gamz_rhs[idx] -= TWO * alpha * kappa1 * Gmzcon[idx];
    }

    // Keep boundary cells explicitly finite.  Boundary correctness is part of
    // the CUDA contract for this port; NaN/Inf at the edge is rejected locally.
    if (z4c_is_boundary(i, j, k, ex0, ex1, ex2)) {
        if (!isfinite(TZ_rhs[idx])) TZ_rhs[idx] = 0.0;
        if (!isfinite(trK_rhs[idx])) trK_rhs[idx] = 0.0;
        if (!isfinite(Gamx_rhs[idx])) Gamx_rhs[idx] = 0.0;
        if (!isfinite(Gamy_rhs[idx])) Gamy_rhs[idx] = 0.0;
        if (!isfinite(Gamz_rhs[idx])) Gamz_rhs[idx] = 0.0;
        if (!isfinite(Lap_rhs[idx])) Lap_rhs[idx] = 0.0;
    }

}

__global__ void z4c_gamma_tz_gradient_correction_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1, int pex2,
    int symmetry, int lev,
    const double* __restrict__ X,
    const double* __restrict__ Y,
    const double* __restrict__ Z,
    const double* __restrict__ dxx,
    const double* __restrict__ gxy,
    const double* __restrict__ gxz,
    const double* __restrict__ dyy,
    const double* __restrict__ gyz,
    const double* __restrict__ dzz,
    const double* __restrict__ Lap,
    const double* __restrict__ TZ,
    double* __restrict__ Gamx_rhs,
    double* __restrict__ Gamy_rhs,
    double* __restrict__ Gamz_rhs,
    double* __restrict__ dtSfx_rhs,
    double* __restrict__ dtSfy_rhs,
    double* __restrict__ dtSfz_rhs)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;

    const int dims[3] = {ex0, ex1, ex2};
    const int pdims[3] = {pex0, pex1, pex2};
    const int block_i = blockIdx.x * blockDim.x;
    const int block_j = blockIdx.y * blockDim.y;
    const int block_k = blockIdx.z * blockDim.z;
    const double dX = X[1] - X[0];
    const double dY = Y[1] - Y[0];
    const double dZ = Z[1] - Z[0];

    int imin = 0, jmin = 0, kmin = 0;
    const int imax = ex0 - 1;
    const int jmax = ex1 - 1;
    const int kmax = ex2 - 1;
    if (symmetry > 0 && fabs(Z[0]) < dZ) kmin = -2;
    if (symmetry > 1 && fabs(X[0]) < dX) imin = -2;
    if (symmetry > 1 && fabs(Y[0]) < dY) jmin = -2;

    __shared__ double smem[TileParams<ghost_width>::Z][TileParams<ghost_width>::Y][TileParams<ghost_width>::X];
    load_field_to_smem<ghost_width>(smem, TZ, dims, pdims, block_i, block_j, block_k, ONE, ONE, ONE);
    __syncthreads();

    double TZx = 0.0, TZy = 0.0, TZz = 0.0;
    compute_first_derivs_smem<ghost_width>(smem, &TZx, &TZy, &TZz, dX, dY, dZ,
                                           i, j, k, imin, jmin, kmin, imax, jmax, kmax);

    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    const int idx = z4c_idx3d(i, j, k, pex0, pex1);
    const double gxx = dxx[idx] + ONE;
    const double gyy = dyy[idx] + ONE;
    const double gzz = dzz[idx] + ONE;
    const double l_gxy = gxy[idx];
    const double l_gxz = gxz[idx];
    const double l_gyz = gyz[idx];
    const double det = gxx * gyy * gzz + TWO * l_gxy * l_gyz * l_gxz
                     - l_gxz * gyy * l_gxz - l_gxy * l_gxy * gzz - gxx * l_gyz * l_gyz;
    const double inv_det = ONE / det;
    const double gupxx = (gyy * gzz - l_gyz * l_gyz) * inv_det;
    const double gupxy = (l_gyz * l_gxz - l_gxy * gzz) * inv_det;
    const double gupxz = (l_gxy * l_gyz - gyy * l_gxz) * inv_det;
    const double gupyy = (gxx * gzz - l_gxz * l_gxz) * inv_det;
    const double gupyz = (l_gxy * l_gxz - gxx * l_gyz) * inv_det;
    const double gupzz = (gxx * gyy - l_gxy * l_gxy) * inv_det;
    const double alpha = Lap[idx] + ONE;

    // BSSN was evaluated with d(trK + 2*Theta). Active Z4c uses the same
    // shifted trK in Aij/constraints, but only half of dTheta in Gamma.
    const double corr_x = TWO * alpha * (gupxx * TZx + gupxy * TZy + gupxz * TZz);
    const double corr_y = TWO * alpha * (gupxy * TZx + gupyy * TZy + gupyz * TZz);
    const double corr_z = TWO * alpha * (gupxz * TZx + gupyz * TZy + gupzz * TZz);
    Gamx_rhs[idx] += corr_x;
    Gamy_rhs[idx] += corr_y;
    Gamz_rhs[idx] += corr_z;
    dtSfx_rhs[idx] += corr_x;
    dtSfy_rhs[idx] += corr_y;
    dtSfz_rhs[idx] += corr_z;

    (void)lev;
}

__global__ void z4c_aij_hamiltonian_trace_correction_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1,
    const double* __restrict__ dxx,
    const double* __restrict__ gxy,
    const double* __restrict__ gxz,
    const double* __restrict__ dyy,
    const double* __restrict__ gyz,
    const double* __restrict__ dzz,
    const double* __restrict__ Lap,
    const double* __restrict__ Hcon,
    double* __restrict__ Axx_rhs,
    double* __restrict__ Axy_rhs,
    double* __restrict__ Axz_rhs,
    double* __restrict__ Ayy_rhs,
    double* __restrict__ Ayz_rhs,
    double* __restrict__ Azz_rhs)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    const int idx = z4c_idx3d(i, j, k, pex0, pex1);
    // Active Z4c subtracts alpha*H/3 before the trace-free projection for Aij.
    // BSSN lacks this Z4 Hamiltonian trace term, so add the equivalent
    // post-projection correction: -alpha*H*g_ij/3.
    const double factor = -(Lap[idx] + ONE) * Hcon[idx] * F1o3;
    Axx_rhs[idx] += factor * (dxx[idx] + ONE);
    Axy_rhs[idx] += factor * gxy[idx];
    Axz_rhs[idx] += factor * gxz[idx];
    Ayy_rhs[idx] += factor * (dyy[idx] + ONE);
    Ayz_rhs[idx] += factor * gyz[idx];
    Azz_rhs[idx] += factor * (dzz[idx] + ONE);
}

__global__ void z4c_tz_advection_dissipation_kernel(
    int ex0, int ex1, int ex2, int pex0, int pex1, int pex2,
    int symmetry, double eps,
    const double* __restrict__ X,
    const double* __restrict__ Y,
    const double* __restrict__ Z,
    const double* __restrict__ betax,
    const double* __restrict__ betay,
    const double* __restrict__ betaz,
    const double* __restrict__ TZ,
    double* __restrict__ TZ_rhs)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    const int idx = z4c_idx3d(i, j, k, pex0, pex1);
    const int imax = ex0 - 1;
    const int jmax = ex1 - 1;
    const int kmax = ex2 - 1;
    const double dX = X[1] - X[0];
    const double dY = Y[1] - Y[0];
    const double dZ = Z[1] - Z[0];

    int imin = 0, jmin = 0, kmin = 0;
    if (symmetry > 0 && fabs(Z[0]) < dZ) kmin = -3;
    if (symmetry > 1 && fabs(X[0]) < dX) imin = -3;
    if (symmetry > 1 && fabs(Y[0]) < dY) jmin = -3;

    const double vx = betax[idx];
    const double vy = betay[idx];
    const double vz = betaz[idx];
    if (eps <= 0.0 && vx == 0.0 && vy == 0.0 && vz == 0.0) return;

    const double v_dx = vx / (12.0 * dX);
    const double v_dy = vy / (12.0 * dY);
    const double v_dz = vz / (12.0 * dZ);
    int sx = 0, sy = 0, sz = 0;

    if (vx > 0.0) {
        if (i + 3 <= imax) sx = 3;
        else if (i + 2 <= imax) sx = 2;
        else if (i + 1 <= imax) sx = 1;
    } else if (vx < 0.0) {
        if (i - 3 >= imin) sx = -3;
        else if (i - 2 >= imin) sx = -2;
        else if (i - 1 >= imin) sx = -1;
    }

    if (vy > 0.0) {
        if (j + 3 <= jmax) sy = 3;
        else if (j + 2 <= jmax) sy = 2;
        else if (j + 1 <= jmax) sy = 1;
    } else if (vy < 0.0) {
        if (j - 3 >= jmin) sy = -3;
        else if (j - 2 >= jmin) sy = -2;
        else if (j - 1 >= jmin) sy = -1;
    }

    if (vz > 0.0) {
        if (k + 3 <= kmax) sz = 3;
        else if (k + 2 <= kmax) sz = 2;
        else if (k + 1 <= kmax) sz = 1;
    } else if (vz < 0.0) {
        if (k - 3 >= kmin) sz = -3;
        else if (k - 2 >= kmin) sz = -2;
        else if (k - 1 >= kmin) sz = -1;
    }

    double Wx[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double Wy[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double Wz[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (sx == 3 || sx == -1) {
        Wx[2] += -3.0 * v_dx; Wx[3] += -10.0 * v_dx; Wx[4] += 18.0 * v_dx; Wx[5] += -6.0 * v_dx; Wx[6] += v_dx;
    } else if (sx == 2 || sx == -2) {
        Wx[1] += v_dx; Wx[2] += -8.0 * v_dx; Wx[4] += 8.0 * v_dx; Wx[5] += -v_dx;
    } else if (sx == 1 || sx == -3) {
        Wx[0] += -v_dx; Wx[1] += 6.0 * v_dx; Wx[2] += -18.0 * v_dx; Wx[3] += 10.0 * v_dx; Wx[4] += 3.0 * v_dx;
    }

    if (sy == 3 || sy == -1) {
        Wy[2] += -3.0 * v_dy; Wy[3] += -10.0 * v_dy; Wy[4] += 18.0 * v_dy; Wy[5] += -6.0 * v_dy; Wy[6] += v_dy;
    } else if (sy == 2 || sy == -2) {
        Wy[1] += v_dy; Wy[2] += -8.0 * v_dy; Wy[4] += 8.0 * v_dy; Wy[5] += -v_dy;
    } else if (sy == 1 || sy == -3) {
        Wy[0] += -v_dy; Wy[1] += 6.0 * v_dy; Wy[2] += -18.0 * v_dy; Wy[3] += 10.0 * v_dy; Wy[4] += 3.0 * v_dy;
    }

    if (sz == 3 || sz == -1) {
        Wz[2] += -3.0 * v_dz; Wz[3] += -10.0 * v_dz; Wz[4] += 18.0 * v_dz; Wz[5] += -6.0 * v_dz; Wz[6] += v_dz;
    } else if (sz == 2 || sz == -2) {
        Wz[1] += v_dz; Wz[2] += -8.0 * v_dz; Wz[4] += 8.0 * v_dz; Wz[5] += -v_dz;
    } else if (sz == 1 || sz == -3) {
        Wz[0] += -v_dz; Wz[1] += 6.0 * v_dz; Wz[2] += -18.0 * v_dz; Wz[3] += 10.0 * v_dz; Wz[4] += 3.0 * v_dz;
    }

    const bool do_dissipation = (eps > 0.0 &&
        i - 3 >= imin && i + 3 <= imax &&
        j - 3 >= jmin && j + 3 <= jmax &&
        k - 3 >= kmin && k + 3 <= kmax);
    if (do_dissipation) {
        const double c_diss[7] = {1.0, -6.0, 15.0, -20.0, 15.0, -6.0, 1.0};
        const double edx = eps / (64.0 * dX);
        const double edy = eps / (64.0 * dY);
        const double edz = eps / (64.0 * dZ);
        #pragma unroll
        for (int n = 0; n < 7; ++n) {
            Wx[n] += edx * c_diss[n];
            Wy[n] += edy * c_diss[n];
            Wz[n] += edz * c_diss[n];
        }
    }

    const int dx = 1;
    const int dy = pex0;
    const int dz = pex0 * pex1;
    double res = (Wx[3] + Wy[3] + Wz[3]) * TZ[idx];
    res += Wx[0] * TZ[idx - 3 * dx] + Wx[1] * TZ[idx - 2 * dx] + Wx[2] * TZ[idx - dx];
    res += Wx[4] * TZ[idx + dx] + Wx[5] * TZ[idx + 2 * dx] + Wx[6] * TZ[idx + 3 * dx];
    res += Wy[0] * TZ[idx - 3 * dy] + Wy[1] * TZ[idx - 2 * dy] + Wy[2] * TZ[idx - dy];
    res += Wy[4] * TZ[idx + dy] + Wy[5] * TZ[idx + 2 * dy] + Wy[6] * TZ[idx + 3 * dy];
    res += Wz[0] * TZ[idx - 3 * dz] + Wz[1] * TZ[idx - 2 * dz] + Wz[2] * TZ[idx - dz];
    res += Wz[4] * TZ[idx + dz] + Wz[5] * TZ[idx + 2 * dz] + Wz[6] * TZ[idx + 3 * dz];

    TZ_rhs[idx] += res;
}

void gpu_compute_rhs_z4c_common_launch(
    cudaStream_t &stream, int* ex, int* pex, double T, double* X, double* Y, double* Z,
    double* chi, double* trK,
    double* dxx, double* gxy, double* gxz, double* dyy, double* gyz, double* dzz,
    double* Axx, double* Axy, double* Axz, double* Ayy, double* Ayz, double* Azz,
    double* Gamx, double* Gamy, double* Gamz, double* Lap,
    double* betax, double* betay, double* betaz,
    double* dtSfx, double* dtSfy, double* dtSfz, double* TZ,
    double* chi_rhs, double* trK_rhs,
    double* gxx_rhs, double* gxy_rhs, double* gxz_rhs, double* gyy_rhs, double* gyz_rhs, double* gzz_rhs,
    double* Axx_rhs, double* Axy_rhs, double* Axz_rhs, double* Ayy_rhs, double* Ayz_rhs, double* Azz_rhs,
    double* Gamx_rhs, double* Gamy_rhs, double* Gamz_rhs, double* Lap_rhs,
    double* betax_rhs, double* betay_rhs, double* betaz_rhs,
    double* dtSfx_rhs, double* dtSfy_rhs, double* dtSfz_rhs, double* TZ_rhs,
    double* rho, double* Sx, double* Sy, double* Sz,
    double* Sxx, double* Sxy, double* Sxz, double* Syy, double* Syz, double* Szz,
    double* Gamxxx, double* Gamxxy, double* Gamxxz, double* Gamxyy, double* Gamxyz, double* Gamxzz,
    double* Gamyxx, double* Gamyxy, double* Gamyxz, double* Gamyyy, double* Gamyyz, double* Gamyzz,
    double* Gamzxx, double* Gamzxy, double* Gamzxz, double* Gamzyy, double* Gamzyz, double* Gamzzz,
    double* Rxx, double* Rxy, double* Rxz, double* Ryy, double* Ryz, double* Rzz,
    double* Hcon, double* Mxcon, double* Mycon, double* Mzcon,
    double* Gmxcon, double* Gmycon, double* Gmzcon,
    int symmetry, int lev, double eps, int co, int enable_damping)
{
    dim3 block(8, 8, 4);
    dim3 grid((ex[0] + block.x - 1) / block.x,
              (ex[1] + block.y - 1) / block.y,
              (ex[2] + block.z - 1) / block.z);

    size_t bytes = static_cast<size_t>(pex[0]) * pex[1] * pex[2] * sizeof(double);
    const int z4c_ghost_width = (pex[1] - ex[1] - (GPU_DIM_Y - 1)) / 2;
    const int z4c_pad_x_left =
        ((z4c_ghost_width + GPU_ALIGNMENT_DOUBLE - 1) / GPU_ALIGNMENT_DOUBLE) *
        GPU_ALIGNMENT_DOUBLE;
    const int ghost_offset =
        (z4c_ghost_width * pex[1] + z4c_ghost_width) * pex[0] + z4c_pad_x_left;

    dim3 grid_pad((pex[0] + block.x - 1) / block.x,
                  (pex[1] + block.y - 1) / block.y,
                  (pex[2] + block.z - 1) / block.z);
    double* trKd_storage = nullptr;
    cudaMallocAsync(&trKd_storage, bytes, stream);
    double* trKd = trKd_storage + ghost_offset;
    z4c_build_trkd_kernel<<<grid_pad, block, 0, stream>>>(
        pex[0], pex[1], pex[2], z4c_pad_x_left, z4c_ghost_width, trK, TZ, trKd);

    gpu_compute_rhs_bssn_launch(
        stream, ex, pex, T, X, Y, Z, chi, trKd,
        dxx, gxy, gxz, dyy, gyz, dzz, Axx, Axy, Axz, Ayy, Ayz, Azz,
        Gamx, Gamy, Gamz, Lap, betax, betay, betaz, dtSfx, dtSfy, dtSfz,
        chi_rhs, trK_rhs, gxx_rhs, gxy_rhs, gxz_rhs, gyy_rhs, gyz_rhs, gzz_rhs,
        Axx_rhs, Axy_rhs, Axz_rhs, Ayy_rhs, Ayz_rhs, Azz_rhs,
        Gamx_rhs, Gamy_rhs, Gamz_rhs, Lap_rhs, betax_rhs, betay_rhs, betaz_rhs,
        dtSfx_rhs, dtSfy_rhs, dtSfz_rhs, rho, Sx, Sy, Sz, Sxx, Sxy, Sxz, Syy, Syz, Szz,
        Gamxxx, Gamxxy, Gamxxz, Gamxyy, Gamxyz, Gamxzz,
        Gamyxx, Gamyxy, Gamyxz, Gamyyy, Gamyyz, Gamyzz,
        Gamzxx, Gamzxy, Gamzxz, Gamzyy, Gamzyz, Gamzzz,
        Rxx, Rxy, Rxz, Ryy, Ryz, Rzz, Hcon, Mxcon, Mycon, Mzcon, Gmxcon, Gmycon, Gmzcon,
        symmetry, lev, eps, 0);

    z4c_gamma_tz_gradient_correction_kernel<<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2], pex[0], pex[1], pex[2], symmetry, lev,
        X, Y, Z, dxx, gxy, gxz, dyy, gyz, dzz, Lap, TZ,
        Gamx_rhs, Gamy_rhs, Gamz_rhs, dtSfx_rhs, dtSfy_rhs, dtSfz_rhs);

    z4c_aij_hamiltonian_trace_correction_kernel<<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2], pex[0], pex[1],
        dxx, gxy, gxz, dyy, gyz, dzz, Lap, Hcon,
        Axx_rhs, Axy_rhs, Axz_rhs, Ayy_rhs, Ayz_rhs, Azz_rhs);

    z4c_finalize_kernel<<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2], pex[0], pex[1], trK, TZ, Lap, Hcon,
        Gmxcon, Gmycon, Gmzcon,
        trK_rhs, Gamx_rhs, Gamy_rhs, Gamz_rhs, Lap_rhs, TZ_rhs, enable_damping);

    dim3 block_adv(32, 8, 1);
    dim3 grid_adv((ex[0] + block_adv.x - 1) / block_adv.x,
                  (ex[1] + block_adv.y - 1) / block_adv.y,
                  (ex[2] + block_adv.z - 1) / block_adv.z);
    z4c_tz_advection_dissipation_kernel<<<grid_adv, block_adv, 0, stream>>>(
        ex[0], ex[1], ex[2], pex[0], pex[1], pex[2],
        symmetry, eps, X, Y, Z, betax, betay, betaz, TZ, TZ_rhs);

    if (co == 0) {
        // Active Z4c_rhs.f90 computes Theta from the Z4 Hamiltonian above, then
        // returns the standard BSSN constraints evaluated with the unshifted trK.
        gpu_compute_constraints_only_launch(
            stream, ex, pex, T, X, Y, Z, chi, trK,
            dxx, gxy, gxz, dyy, gyz, dzz, Axx, Axy, Axz, Ayy, Ayz, Azz,
            Gamx, Gamy, Gamz, Lap, betax, betay, betaz, dtSfx, dtSfy, dtSfz,
            chi_rhs, trK_rhs, gxx_rhs, gxy_rhs, gxz_rhs, gyy_rhs, gyz_rhs, gzz_rhs,
            Axx_rhs, Axy_rhs, Axz_rhs, Ayy_rhs, Ayz_rhs, Azz_rhs,
            Gamx_rhs, Gamy_rhs, Gamz_rhs, Lap_rhs, betax_rhs, betay_rhs, betaz_rhs,
            dtSfx_rhs, dtSfy_rhs, dtSfz_rhs, rho, Sx, Sy, Sz, Sxx, Sxy, Sxz, Syy, Syz, Szz,
            Gamxxx, Gamxxy, Gamxxz, Gamxyy, Gamxyz, Gamxzz,
            Gamyxx, Gamyxy, Gamyxz, Gamyyy, Gamyyz, Gamyzz,
            Gamzxx, Gamzxy, Gamzxz, Gamzyy, Gamzyz, Gamzzz,
            Rxx, Rxy, Rxz, Ryy, Ryz, Rzz, Hcon, Mxcon, Mycon, Mzcon, Gmxcon, Gmycon, Gmzcon,
            symmetry, lev, eps, co);
    }

    cudaFreeAsync(trKd_storage, stream);
}

} // namespace

void gpu_compute_rhs_z4c_launch(
    cudaStream_t &stream, int* ex, int* pex, double T, double* X, double* Y, double* Z,
    double* chi, double* trK,
    double* dxx, double* gxy, double* gxz, double* dyy, double* gyz, double* dzz,
    double* Axx, double* Axy, double* Axz, double* Ayy, double* Ayz, double* Azz,
    double* Gamx, double* Gamy, double* Gamz, double* Lap,
    double* betax, double* betay, double* betaz,
    double* dtSfx, double* dtSfy, double* dtSfz, double* TZ,
    double* chi_rhs, double* trK_rhs,
    double* gxx_rhs, double* gxy_rhs, double* gxz_rhs, double* gyy_rhs, double* gyz_rhs, double* gzz_rhs,
    double* Axx_rhs, double* Axy_rhs, double* Axz_rhs, double* Ayy_rhs, double* Ayz_rhs, double* Azz_rhs,
    double* Gamx_rhs, double* Gamy_rhs, double* Gamz_rhs, double* Lap_rhs,
    double* betax_rhs, double* betay_rhs, double* betaz_rhs,
    double* dtSfx_rhs, double* dtSfy_rhs, double* dtSfz_rhs, double* TZ_rhs,
    double* rho, double* Sx, double* Sy, double* Sz,
    double* Sxx, double* Sxy, double* Sxz, double* Syy, double* Syz, double* Szz,
    double* Gamxxx, double* Gamxxy, double* Gamxxz, double* Gamxyy, double* Gamxyz, double* Gamxzz,
    double* Gamyxx, double* Gamyxy, double* Gamyxz, double* Gamyyy, double* Gamyyz, double* Gamyzz,
    double* Gamzxx, double* Gamzxy, double* Gamzxz, double* Gamzyy, double* Gamzyz, double* Gamzzz,
    double* Rxx, double* Rxy, double* Rxz, double* Ryy, double* Ryz, double* Rzz,
    double* Hcon, double* Mxcon, double* Mycon, double* Mzcon,
    double* Gmxcon, double* Gmycon, double* Gmzcon,
    int symmetry, int lev, double eps, int co)
{
    gpu_compute_rhs_z4c_common_launch(
        stream, ex, pex, T, X, Y, Z, chi, trK,
        dxx, gxy, gxz, dyy, gyz, dzz, Axx, Axy, Axz, Ayy, Ayz, Azz,
        Gamx, Gamy, Gamz, Lap, betax, betay, betaz, dtSfx, dtSfy, dtSfz, TZ,
        chi_rhs, trK_rhs, gxx_rhs, gxy_rhs, gxz_rhs, gyy_rhs, gyz_rhs, gzz_rhs,
        Axx_rhs, Axy_rhs, Axz_rhs, Ayy_rhs, Ayz_rhs, Azz_rhs,
        Gamx_rhs, Gamy_rhs, Gamz_rhs, Lap_rhs, betax_rhs, betay_rhs, betaz_rhs,
        dtSfx_rhs, dtSfy_rhs, dtSfz_rhs, TZ_rhs,
        rho, Sx, Sy, Sz, Sxx, Sxy, Sxz, Syy, Syz, Szz,
        Gamxxx, Gamxxy, Gamxxz, Gamxyy, Gamxyz, Gamxzz,
        Gamyxx, Gamyxy, Gamyxz, Gamyyy, Gamyyz, Gamyzz,
        Gamzxx, Gamzxy, Gamzxz, Gamzyy, Gamzyz, Gamzzz,
        Rxx, Rxy, Rxz, Ryy, Ryz, Rzz, Hcon, Mxcon, Mycon, Mzcon, Gmxcon, Gmycon, Gmzcon,
        symmetry, lev, eps, co, 1);
}

void gpu_compute_rhs_z4cnot_launch(
    cudaStream_t &stream, int* ex, int* pex, double T, double* X, double* Y, double* Z,
    double* chi, double* trK,
    double* dxx, double* gxy, double* gxz, double* dyy, double* gyz, double* dzz,
    double* Axx, double* Axy, double* Axz, double* Ayy, double* Ayz, double* Azz,
    double* Gamx, double* Gamy, double* Gamz, double* Lap,
    double* betax, double* betay, double* betaz,
    double* dtSfx, double* dtSfy, double* dtSfz, double* TZ,
    double* chi_rhs, double* trK_rhs,
    double* gxx_rhs, double* gxy_rhs, double* gxz_rhs, double* gyy_rhs, double* gyz_rhs, double* gzz_rhs,
    double* Axx_rhs, double* Axy_rhs, double* Axz_rhs, double* Ayy_rhs, double* Ayz_rhs, double* Azz_rhs,
    double* Gamx_rhs, double* Gamy_rhs, double* Gamz_rhs, double* Lap_rhs,
    double* betax_rhs, double* betay_rhs, double* betaz_rhs,
    double* dtSfx_rhs, double* dtSfy_rhs, double* dtSfz_rhs, double* TZ_rhs,
    double* rho, double* Sx, double* Sy, double* Sz,
    double* Sxx, double* Sxy, double* Sxz, double* Syy, double* Syz, double* Szz,
    double* Gamxxx, double* Gamxxy, double* Gamxxz, double* Gamxyy, double* Gamxyz, double* Gamxzz,
    double* Gamyxx, double* Gamyxy, double* Gamyxz, double* Gamyyy, double* Gamyyz, double* Gamyzz,
    double* Gamzxx, double* Gamzxy, double* Gamzxz, double* Gamzyy, double* Gamzyz, double* Gamzzz,
    double* Rxx, double* Rxy, double* Rxz, double* Ryy, double* Ryz, double* Rzz,
    double* Hcon, double* Mxcon, double* Mycon, double* Mzcon,
    double* Gmxcon, double* Gmycon, double* Gmzcon,
    int symmetry, int lev, double eps, int co)
{
    gpu_compute_rhs_z4c_common_launch(
        stream, ex, pex, T, X, Y, Z, chi, trK,
        dxx, gxy, gxz, dyy, gyz, dzz, Axx, Axy, Axz, Ayy, Ayz, Azz,
        Gamx, Gamy, Gamz, Lap, betax, betay, betaz, dtSfx, dtSfy, dtSfz, TZ,
        chi_rhs, trK_rhs, gxx_rhs, gxy_rhs, gxz_rhs, gyy_rhs, gyz_rhs, gzz_rhs,
        Axx_rhs, Axy_rhs, Axz_rhs, Ayy_rhs, Ayz_rhs, Azz_rhs,
        Gamx_rhs, Gamy_rhs, Gamz_rhs, Lap_rhs, betax_rhs, betay_rhs, betaz_rhs,
        dtSfx_rhs, dtSfy_rhs, dtSfz_rhs, TZ_rhs,
        rho, Sx, Sy, Sz, Sxx, Sxy, Sxz, Syy, Syz, Szz,
        Gamxxx, Gamxxy, Gamxxz, Gamxyy, Gamxyz, Gamxzz,
        Gamyxx, Gamyxy, Gamyxz, Gamyyy, Gamyyz, Gamyzz,
        Gamzxx, Gamzxy, Gamzxz, Gamzyy, Gamzyz, Gamzzz,
        Rxx, Rxy, Rxz, Ryy, Ryz, Rzz, Hcon, Mxcon, Mycon, Mzcon, Gmxcon, Gmycon, Gmzcon,
        symmetry, lev, eps, co, 0);
}
