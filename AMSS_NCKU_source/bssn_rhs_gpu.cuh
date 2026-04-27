#ifndef BSSN_RHS_GPU_CUH
#define BSSN_RHS_GPU_CUH

#include "fmisc_gpu.cuh"
#include <cuda_pipeline.h>

constexpr int DIMX = 8;
constexpr int DIMY = 8;
constexpr int DIMZ = 4;
constexpr int BLOCK_SIZE = DIMX * DIMY * DIMZ;

// ============================================================
// TileParams<GW>: compile-time tile geometry parameterized on
// ghost width (valid values 2-5, corresponding to 2nd-8th order).
// ============================================================
template<int GW>
struct TileParams {
    static_assert(GW >= 2 && GW <= 5, "GW must be between 2 and 5");
    static constexpr int HALO = GW - 1;
    static constexpr int X = DIMX + 2 * HALO;
    static constexpr int Y = DIMY + 2 * HALO;
    static constexpr int Z = DIMZ + 2 * HALO;
    static constexpr int XY = X * Y;
    static constexpr int SIZE = X * Y * Z;
};

// ============================================================
// Shared-memory load helpers (templated on GW)
// ============================================================

template<int GW>
__device__ __forceinline__ void load_3_fields_to_smem(
    double smem[3][TileParams<GW>::Z][TileParams<GW>::Y][TileParams<GW>::X],
    const double* fA, const double* fB, const double* fC,
    const int pex[3], int block_i, int block_j, int block_k
) {
    constexpr int HALO = GW - 1;
    constexpr int TX = TileParams<GW>::X;
    constexpr int TXY = TileParams<GW>::XY;
    constexpr int TSZ = TileParams<GW>::SIZE;

    int tid = threadIdx.z * blockDim.y * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;
    for (int idx = tid; idx < TSZ; idx += BLOCK_SIZE) {
        int loc_k = idx / TXY;
        int rem   = idx % TXY;
        int loc_j = rem / TX;
        int loc_i = rem % TX;

        int glob_i = block_i + loc_i - HALO;
        int glob_j = block_j + loc_j - HALO;
        int glob_k = block_k + loc_k - HALO;

        int gm_idx = (glob_k * pex[1] + glob_j) * pex[0] + glob_i;
        smem[0][loc_k][loc_j][loc_i] = fA[gm_idx];
        smem[1][loc_k][loc_j][loc_i] = fB[gm_idx];
        smem[2][loc_k][loc_j][loc_i] = fC[gm_idx];
    }
}

template<int GW>
__device__ __forceinline__ void load_field_to_smem(
    double smem[TileParams<GW>::Z][TileParams<GW>::Y][TileParams<GW>::X],
    const double* f,
    const int ex[3], const int pex[3],
    int block_i, int block_j, int block_k,
    double SYM1, double SYM2, double SYM3
) {
    constexpr int HALO = GW - 1;
    constexpr int TX = TileParams<GW>::X;
    constexpr int TXY = TileParams<GW>::XY;
    constexpr int TSZ = TileParams<GW>::SIZE;

    int tid = threadIdx.z * blockDim.y * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;
    for (int idx = tid; idx < TSZ; idx += BLOCK_SIZE) {
        int loc_k = idx / TXY;
        int rem   = idx % TXY;
        int loc_j = rem / TX;
        int loc_i = rem % TX;

        int glob_i = block_i + loc_i - HALO;
        int glob_j = block_j + loc_j - HALO;
        int glob_k = block_k + loc_k - HALO;

        smem[loc_k][loc_j][loc_i] = f[(glob_k * pex[1] + glob_j) * pex[0] + glob_i];
    }
}

// ============================================================
// compute_all_derivs_smem<GW>
//   Computes all first and second derivatives from shared memory.
//   Uses if-constexpr cascade: 8th -> 6th -> 4th -> 2nd order.
//   GW=3 produces EXACTLY the same code as the old non-templated
//   version (zero regression).
// ============================================================
template<int GW>
__device__ __forceinline__ void compute_all_derivs_smem(
    const double smem[TileParams<GW>::Z][TileParams<GW>::Y][TileParams<GW>::X],
    double* fx, double* fy, double* fz,
    double* fxx, double* fxy, double* fxz,
    double* fyy, double* fyz, double* fzz,
    double dX, double dY, double dZ,
    int i, int j, int k,
    int imin, int jmin, int kmin,
    int imax, int jmax, int kmax
) {
    constexpr int HALO = GW - 1;

    *fx = 0.0; *fy = 0.0; *fz = 0.0;
    *fxx = 0.0; *fyy = 0.0; *fzz = 0.0;
    *fxy = 0.0; *fxz = 0.0; *fyz = 0.0;

    if (i >= imax || j >= jmax || k >= kmax) return;

    int c_i = threadIdx.x + HALO;
    int c_j = threadIdx.y + HALO;
    int c_k = threadIdx.z + HALO;

    auto fh = [&](int di, int dj, int dk) -> double {
        return smem[c_k + dk][c_j + dj][c_i + di];
    };

    // ---------- 8th order (GW >= 5) ----------
    // 1st deriv: (3*f[-4] -32*f[-3] +168*f[-2] -672*f[-1] +672*f[+1] -168*f[+2] +32*f[+3] -3*f[+4]) / 840h
    // 2nd deriv: (-9*f[-4] +128*f[-3] -1008*f[-2] +8064*f[-1] -14350*f[0] +8064*f[+1] -1008*f[+2] +128*f[+3] -9*f[+4]) / 5040h^2
    // Cross derivs: outer product of 1st-deriv stencil coefficients, divided by denom^2 * h_a * h_b
    if constexpr (GW >= 5) {
        bool fit_8th = (i + 4 <= imax && i - 4 >= imin &&
                        j + 4 <= jmax && j - 4 >= jmin &&
                        k + 4 <= kmax && k - 4 >= kmin);
        if (fit_8th) {
            const double d840dx = 1.0 / 840.0 / dX;
            const double d840dy = 1.0 / 840.0 / dY;
            const double d840dz = 1.0 / 840.0 / dZ;

            *fx = d840dx * (  3.0*fh(-4,0,0) - 32.0*fh(-3,0,0) + 168.0*fh(-2,0,0) - 672.0*fh(-1,0,0)
                            + 672.0*fh( 1,0,0) - 168.0*fh( 2,0,0) +  32.0*fh( 3,0,0) -   3.0*fh(4,0,0));
            *fy = d840dy * (  3.0*fh(0,-4,0) - 32.0*fh(0,-3,0) + 168.0*fh(0,-2,0) - 672.0*fh(0,-1,0)
                            + 672.0*fh(0, 1,0) - 168.0*fh(0, 2,0) +  32.0*fh(0, 3,0) -   3.0*fh(0,4,0));
            *fz = d840dz * (  3.0*fh(0,0,-4) - 32.0*fh(0,0,-3) + 168.0*fh(0,0,-2) - 672.0*fh(0,0,-1)
                            + 672.0*fh(0,0, 1) - 168.0*fh(0,0, 2) +  32.0*fh(0,0, 3) -   3.0*fh(0,0,4));

            const double Edxdx = 1.0 / 5040.0 / (dX * dX);
            const double Edydy = 1.0 / 5040.0 / (dY * dY);
            const double Edzdz = 1.0 / 5040.0 / (dZ * dZ);

            *fxx = Edxdx * (- 9.0*fh(-4,0,0) + 128.0*fh(-3,0,0) - 1008.0*fh(-2,0,0) + 8064.0*fh(-1,0,0) - 14350.0*fh(0,0,0)
                            + 8064.0*fh( 1,0,0) - 1008.0*fh( 2,0,0) +  128.0*fh( 3,0,0) -    9.0*fh(4,0,0));
            *fyy = Edydy * (- 9.0*fh(0,-4,0) + 128.0*fh(0,-3,0) - 1008.0*fh(0,-2,0) + 8064.0*fh(0,-1,0) - 14350.0*fh(0,0,0)
                            + 8064.0*fh(0, 1,0) - 1008.0*fh(0, 2,0) +  128.0*fh(0, 3,0) -    9.0*fh(0,4,0));
            *fzz = Edzdz * (- 9.0*fh(0,0,-4) + 128.0*fh(0,0,-3) - 1008.0*fh(0,0,-2) + 8064.0*fh(0,0,-1) - 14350.0*fh(0,0,0)
                            + 8064.0*fh(0,0, 1) - 1008.0*fh(0,0, 2) +  128.0*fh(0,0, 3) -    9.0*fh(0,0,4));

            // Cross derivatives: outer product of 8th-order 1st-deriv stencil [-4,-3,-2,-1,+1,+2,+3,+4]
            // c = {3, -32, 168, -672, 672, -168, 32, -3}, denom = 840
            // Cross prefactor = 1/(840*840) * 1/(h_a*h_b)
            const double Edxdy = 1.0 / 705600.0 / (dX * dY);
            const double Edxdz = 1.0 / 705600.0 / (dX * dZ);
            const double Edydz = 1.0 / 705600.0 / (dY * dZ);

            // fxy: outer product of x-stencil (rows) x y-stencil (cols)
            *fxy = Edxdy * (
                // y offset -4: c_y = 3
                  3.0*(  3.0*fh(-4,-4,0) - 32.0*fh(-3,-4,0) + 168.0*fh(-2,-4,0) - 672.0*fh(-1,-4,0)
                      + 672.0*fh( 1,-4,0) - 168.0*fh( 2,-4,0) +  32.0*fh( 3,-4,0) -   3.0*fh(4,-4,0))
                // y offset -3: c_y = -32
              - 32.0*(  3.0*fh(-4,-3,0) - 32.0*fh(-3,-3,0) + 168.0*fh(-2,-3,0) - 672.0*fh(-1,-3,0)
                      + 672.0*fh( 1,-3,0) - 168.0*fh( 2,-3,0) +  32.0*fh( 3,-3,0) -   3.0*fh(4,-3,0))
                // y offset -2: c_y = 168
              + 168.0*(  3.0*fh(-4,-2,0) - 32.0*fh(-3,-2,0) + 168.0*fh(-2,-2,0) - 672.0*fh(-1,-2,0)
                      + 672.0*fh( 1,-2,0) - 168.0*fh( 2,-2,0) +  32.0*fh( 3,-2,0) -   3.0*fh(4,-2,0))
                // y offset -1: c_y = -672
              - 672.0*(  3.0*fh(-4,-1,0) - 32.0*fh(-3,-1,0) + 168.0*fh(-2,-1,0) - 672.0*fh(-1,-1,0)
                      + 672.0*fh( 1,-1,0) - 168.0*fh( 2,-1,0) +  32.0*fh( 3,-1,0) -   3.0*fh(4,-1,0))
                // y offset +1: c_y = 672
              + 672.0*(  3.0*fh(-4, 1,0) - 32.0*fh(-3, 1,0) + 168.0*fh(-2, 1,0) - 672.0*fh(-1, 1,0)
                      + 672.0*fh( 1, 1,0) - 168.0*fh( 2, 1,0) +  32.0*fh( 3, 1,0) -   3.0*fh(4, 1,0))
                // y offset +2: c_y = -168
              - 168.0*(  3.0*fh(-4, 2,0) - 32.0*fh(-3, 2,0) + 168.0*fh(-2, 2,0) - 672.0*fh(-1, 2,0)
                      + 672.0*fh( 1, 2,0) - 168.0*fh( 2, 2,0) +  32.0*fh( 3, 2,0) -   3.0*fh(4, 2,0))
                // y offset +3: c_y = 32
              +  32.0*(  3.0*fh(-4, 3,0) - 32.0*fh(-3, 3,0) + 168.0*fh(-2, 3,0) - 672.0*fh(-1, 3,0)
                      + 672.0*fh( 1, 3,0) - 168.0*fh( 2, 3,0) +  32.0*fh( 3, 3,0) -   3.0*fh(4, 3,0))
                // y offset +4: c_y = -3
              -   3.0*(  3.0*fh(-4, 4,0) - 32.0*fh(-3, 4,0) + 168.0*fh(-2, 4,0) - 672.0*fh(-1, 4,0)
                      + 672.0*fh( 1, 4,0) - 168.0*fh( 2, 4,0) +  32.0*fh( 3, 4,0) -   3.0*fh(4, 4,0))
            );

            // fxz: outer product of x-stencil (rows) x z-stencil (cols)
            *fxz = Edxdz * (
                  3.0*(  3.0*fh(-4,0,-4) - 32.0*fh(-3,0,-4) + 168.0*fh(-2,0,-4) - 672.0*fh(-1,0,-4)
                      + 672.0*fh( 1,0,-4) - 168.0*fh( 2,0,-4) +  32.0*fh( 3,0,-4) -   3.0*fh(4,0,-4))
              - 32.0*(  3.0*fh(-4,0,-3) - 32.0*fh(-3,0,-3) + 168.0*fh(-2,0,-3) - 672.0*fh(-1,0,-3)
                      + 672.0*fh( 1,0,-3) - 168.0*fh( 2,0,-3) +  32.0*fh( 3,0,-3) -   3.0*fh(4,0,-3))
              + 168.0*(  3.0*fh(-4,0,-2) - 32.0*fh(-3,0,-2) + 168.0*fh(-2,0,-2) - 672.0*fh(-1,0,-2)
                      + 672.0*fh( 1,0,-2) - 168.0*fh( 2,0,-2) +  32.0*fh( 3,0,-2) -   3.0*fh(4,0,-2))
              - 672.0*(  3.0*fh(-4,0,-1) - 32.0*fh(-3,0,-1) + 168.0*fh(-2,0,-1) - 672.0*fh(-1,0,-1)
                      + 672.0*fh( 1,0,-1) - 168.0*fh( 2,0,-1) +  32.0*fh( 3,0,-1) -   3.0*fh(4,0,-1))
              + 672.0*(  3.0*fh(-4,0, 1) - 32.0*fh(-3,0, 1) + 168.0*fh(-2,0, 1) - 672.0*fh(-1,0, 1)
                      + 672.0*fh( 1,0, 1) - 168.0*fh( 2,0, 1) +  32.0*fh( 3,0, 1) -   3.0*fh(4,0, 1))
              - 168.0*(  3.0*fh(-4,0, 2) - 32.0*fh(-3,0, 2) + 168.0*fh(-2,0, 2) - 672.0*fh(-1,0, 2)
                      + 672.0*fh( 1,0, 2) - 168.0*fh( 2,0, 2) +  32.0*fh( 3,0, 2) -   3.0*fh(4,0, 2))
              +  32.0*(  3.0*fh(-4,0, 3) - 32.0*fh(-3,0, 3) + 168.0*fh(-2,0, 3) - 672.0*fh(-1,0, 3)
                      + 672.0*fh( 1,0, 3) - 168.0*fh( 2,0, 3) +  32.0*fh( 3,0, 3) -   3.0*fh(4,0, 3))
              -   3.0*(  3.0*fh(-4,0, 4) - 32.0*fh(-3,0, 4) + 168.0*fh(-2,0, 4) - 672.0*fh(-1,0, 4)
                      + 672.0*fh( 1,0, 4) - 168.0*fh( 2,0, 4) +  32.0*fh( 3,0, 4) -   3.0*fh(4,0, 4))
            );

            // fyz: outer product of y-stencil (rows) x z-stencil (cols)
            *fyz = Edydz * (
                  3.0*(  3.0*fh(0,-4,-4) - 32.0*fh(0,-3,-4) + 168.0*fh(0,-2,-4) - 672.0*fh(0,-1,-4)
                      + 672.0*fh(0, 1,-4) - 168.0*fh(0, 2,-4) +  32.0*fh(0, 3,-4) -   3.0*fh(0,4,-4))
              - 32.0*(  3.0*fh(0,-4,-3) - 32.0*fh(0,-3,-3) + 168.0*fh(0,-2,-3) - 672.0*fh(0,-1,-3)
                      + 672.0*fh(0, 1,-3) - 168.0*fh(0, 2,-3) +  32.0*fh(0, 3,-3) -   3.0*fh(0,4,-3))
              + 168.0*(  3.0*fh(0,-4,-2) - 32.0*fh(0,-3,-2) + 168.0*fh(0,-2,-2) - 672.0*fh(0,-1,-2)
                      + 672.0*fh(0, 1,-2) - 168.0*fh(0, 2,-2) +  32.0*fh(0, 3,-2) -   3.0*fh(0,4,-2))
              - 672.0*(  3.0*fh(0,-4,-1) - 32.0*fh(0,-3,-1) + 168.0*fh(0,-2,-1) - 672.0*fh(0,-1,-1)
                      + 672.0*fh(0, 1,-1) - 168.0*fh(0, 2,-1) +  32.0*fh(0, 3,-1) -   3.0*fh(0,4,-1))
              + 672.0*(  3.0*fh(0,-4, 1) - 32.0*fh(0,-3, 1) + 168.0*fh(0,-2, 1) - 672.0*fh(0,-1, 1)
                      + 672.0*fh(0, 1, 1) - 168.0*fh(0, 2, 1) +  32.0*fh(0, 3, 1) -   3.0*fh(0,4, 1))
              - 168.0*(  3.0*fh(0,-4, 2) - 32.0*fh(0,-3, 2) + 168.0*fh(0,-2, 2) - 672.0*fh(0,-1, 2)
                      + 672.0*fh(0, 1, 2) - 168.0*fh(0, 2, 2) +  32.0*fh(0, 3, 2) -   3.0*fh(0,4, 2))
              +  32.0*(  3.0*fh(0,-4, 3) - 32.0*fh(0,-3, 3) + 168.0*fh(0,-2, 3) - 672.0*fh(0,-1, 3)
                      + 672.0*fh(0, 1, 3) - 168.0*fh(0, 2, 3) +  32.0*fh(0, 3, 3) -   3.0*fh(0,4, 3))
              -   3.0*(  3.0*fh(0,-4, 4) - 32.0*fh(0,-3, 4) + 168.0*fh(0,-2, 4) - 672.0*fh(0,-1, 4)
                      + 672.0*fh(0, 1, 4) - 168.0*fh(0, 2, 4) +  32.0*fh(0, 3, 4) -   3.0*fh(0,4, 4))
            );

            return;
        }
    }

    // ---------- 6th order (GW >= 4) ----------
    // 1st deriv: (-f[-3] +9*f[-2] -45*f[-1] +45*f[+1] -9*f[+2] +f[+3]) / 60h
    // 2nd deriv: (2*f[-3] -27*f[-2] +270*f[-1] -490*f[0] +270*f[+1] -27*f[+2] +2*f[+3]) / 180h^2
    // Cross derivs: outer product of 1st-deriv stencil [-3,-2,-1,+1,+2,+3]
    // c = {-1, 9, -45, 45, -9, 1}, denom = 60
    if constexpr (GW >= 4) {
        bool fit_6th = (i + 3 <= imax && i - 3 >= imin &&
                        j + 3 <= jmax && j - 3 >= jmin &&
                        k + 3 <= kmax && k - 3 >= kmin);
        if (fit_6th) {
            const double d60dx = 1.0 / 60.0 / dX;
            const double d60dy = 1.0 / 60.0 / dY;
            const double d60dz = 1.0 / 60.0 / dZ;

            *fx = d60dx * (-fh(-3,0,0) +  9.0*fh(-2,0,0) - 45.0*fh(-1,0,0)
                           + 45.0*fh( 1,0,0) -  9.0*fh( 2,0,0) +      fh( 3,0,0));
            *fy = d60dy * (-fh(0,-3,0) +  9.0*fh(0,-2,0) - 45.0*fh(0,-1,0)
                           + 45.0*fh(0, 1,0) -  9.0*fh(0, 2,0) +      fh(0, 3,0));
            *fz = d60dz * (-fh(0,0,-3) +  9.0*fh(0,0,-2) - 45.0*fh(0,0,-1)
                           + 45.0*fh(0,0, 1) -  9.0*fh(0,0, 2) +      fh(0,0, 3));

            const double Xdxdx = 1.0 / 180.0 / (dX * dX);
            const double Xdydy = 1.0 / 180.0 / (dY * dY);
            const double Xdzdz = 1.0 / 180.0 / (dZ * dZ);

            *fxx = Xdxdx * ( 2.0*fh(-3,0,0) - 27.0*fh(-2,0,0) + 270.0*fh(-1,0,0) - 490.0*fh(0,0,0)
                            + 270.0*fh( 1,0,0) - 27.0*fh( 2,0,0) +   2.0*fh( 3,0,0));
            *fyy = Xdydy * ( 2.0*fh(0,-3,0) - 27.0*fh(0,-2,0) + 270.0*fh(0,-1,0) - 490.0*fh(0,0,0)
                            + 270.0*fh(0, 1,0) - 27.0*fh(0, 2,0) +   2.0*fh(0, 3,0));
            *fzz = Xdzdz * ( 2.0*fh(0,0,-3) - 27.0*fh(0,0,-2) + 270.0*fh(0,0,-1) - 490.0*fh(0,0,0)
                            + 270.0*fh(0,0, 1) - 27.0*fh(0,0, 2) +   2.0*fh(0,0, 3));

            // Cross derivatives: outer product of 6th-order 1st-deriv stencil
            // c = {-1, 9, -45, 45, -9, 1}, denom = 60
            // Cross prefactor = 1/(60*60) * 1/(h_a*h_b)
            const double Xdxdy = 1.0 / 3600.0 / (dX * dY);
            const double Xdxdz = 1.0 / 3600.0 / (dX * dZ);
            const double Xdydz = 1.0 / 3600.0 / (dY * dZ);

            // fxy: outer product of x-stencil (rows) x y-stencil (cols)
            *fxy = Xdxdy * (
                // y offset -3: c_y = -1
                  -1.0*(-fh(-3,-3,0) +  9.0*fh(-2,-3,0) - 45.0*fh(-1,-3,0)
                        + 45.0*fh( 1,-3,0) -  9.0*fh( 2,-3,0) +      fh( 3,-3,0))
                // y offset -2: c_y = 9
                +  9.0*(-fh(-3,-2,0) +  9.0*fh(-2,-2,0) - 45.0*fh(-1,-2,0)
                        + 45.0*fh( 1,-2,0) -  9.0*fh( 2,-2,0) +      fh( 3,-2,0))
                // y offset -1: c_y = -45
                - 45.0*(-fh(-3,-1,0) +  9.0*fh(-2,-1,0) - 45.0*fh(-1,-1,0)
                        + 45.0*fh( 1,-1,0) -  9.0*fh( 2,-1,0) +      fh( 3,-1,0))
                // y offset +1: c_y = 45
                + 45.0*(-fh(-3, 1,0) +  9.0*fh(-2, 1,0) - 45.0*fh(-1, 1,0)
                        + 45.0*fh( 1, 1,0) -  9.0*fh( 2, 1,0) +      fh( 3, 1,0))
                // y offset +2: c_y = -9
                -  9.0*(-fh(-3, 2,0) +  9.0*fh(-2, 2,0) - 45.0*fh(-1, 2,0)
                        + 45.0*fh( 1, 2,0) -  9.0*fh( 2, 2,0) +      fh( 3, 2,0))
                // y offset +3: c_y = 1
                +     1.0*(-fh(-3, 3,0) +  9.0*fh(-2, 3,0) - 45.0*fh(-1, 3,0)
                        + 45.0*fh( 1, 3,0) -  9.0*fh( 2, 3,0) +      fh( 3, 3,0))
            );

            // fxz: outer product of x-stencil (rows) x z-stencil (cols)
            *fxz = Xdxdz * (
                  -1.0*(-fh(-3,0,-3) +  9.0*fh(-2,0,-3) - 45.0*fh(-1,0,-3)
                        + 45.0*fh( 1,0,-3) -  9.0*fh( 2,0,-3) +      fh( 3,0,-3))
                +  9.0*(-fh(-3,0,-2) +  9.0*fh(-2,0,-2) - 45.0*fh(-1,0,-2)
                        + 45.0*fh( 1,0,-2) -  9.0*fh( 2,0,-2) +      fh( 3,0,-2))
                - 45.0*(-fh(-3,0,-1) +  9.0*fh(-2,0,-1) - 45.0*fh(-1,0,-1)
                        + 45.0*fh( 1,0,-1) -  9.0*fh( 2,0,-1) +      fh( 3,0,-1))
                + 45.0*(-fh(-3,0, 1) +  9.0*fh(-2,0, 1) - 45.0*fh(-1,0, 1)
                        + 45.0*fh( 1,0, 1) -  9.0*fh( 2,0, 1) +      fh( 3,0, 1))
                -  9.0*(-fh(-3,0, 2) +  9.0*fh(-2,0, 2) - 45.0*fh(-1,0, 2)
                        + 45.0*fh( 1,0, 2) -  9.0*fh( 2,0, 2) +      fh( 3,0, 2))
                +     1.0*(-fh(-3,0, 3) +  9.0*fh(-2,0, 3) - 45.0*fh(-1,0, 3)
                        + 45.0*fh( 1,0, 3) -  9.0*fh( 2,0, 3) +      fh( 3,0, 3))
            );

            // fyz: outer product of y-stencil (rows) x z-stencil (cols)
            *fyz = Xdydz * (
                  -1.0*(-fh(0,-3,-3) +  9.0*fh(0,-2,-3) - 45.0*fh(0,-1,-3)
                        + 45.0*fh(0, 1,-3) -  9.0*fh(0, 2,-3) +      fh(0, 3,-3))
                +  9.0*(-fh(0,-3,-2) +  9.0*fh(0,-2,-2) - 45.0*fh(0,-1,-2)
                        + 45.0*fh(0, 1,-2) -  9.0*fh(0, 2,-2) +      fh(0, 3,-2))
                - 45.0*(-fh(0,-3,-1) +  9.0*fh(0,-2,-1) - 45.0*fh(0,-1,-1)
                        + 45.0*fh(0, 1,-1) -  9.0*fh(0, 2,-1) +      fh(0, 3,-1))
                + 45.0*(-fh(0,-3, 1) +  9.0*fh(0,-2, 1) - 45.0*fh(0,-1, 1)
                        + 45.0*fh(0, 1, 1) -  9.0*fh(0, 2, 1) +      fh(0, 3, 1))
                -  9.0*(-fh(0,-3, 2) +  9.0*fh(0,-2, 2) - 45.0*fh(0,-1, 2)
                        + 45.0*fh(0, 1, 2) -  9.0*fh(0, 2, 2) +      fh(0, 3, 2))
                +     1.0*(-fh(0,-3, 3) +  9.0*fh(0,-2, 3) - 45.0*fh(0,-1, 3)
                        + 45.0*fh(0, 1, 3) -  9.0*fh(0, 2, 3) +      fh(0, 3, 3))
            );

            return;
        }
    }

    // ---------- 4th order (GW >= 3) ----------
    // This is the original code -- kept EXACTLY as-is for GW=3 zero-regression.
    if constexpr (GW >= 3) {
        bool fit_4th = (i + 2 <= imax && i - 2 >= imin && j + 2 <= jmax && j - 2 >= jmin && k + 2 <= kmax && k - 2 >= kmin);
        if (fit_4th) {
            const double d12dx = 1.0 / 12.0 / dX;
            const double d12dy = 1.0 / 12.0 / dY;
            const double d12dz = 1.0 / 12.0 / dZ;

            const double Fdxdx = (1.0 / 12.0) / (dX * dX);
            const double Fdydy = (1.0 / 12.0) / (dY * dY);
            const double Fdzdz = (1.0 / 12.0) / (dZ * dZ);
            const double Fdxdy = (1.0 / 144.0) / (dX * dY);
            const double Fdxdz = (1.0 / 144.0) / (dX * dZ);
            const double Fdydz = (1.0 / 144.0) / (dY * dZ);

            *fx = d12dx * (fh(-2,0,0) - 8.0*fh(-1,0,0) + 8.0*fh(1,0,0) - fh(2,0,0));
            *fy = d12dy * (fh(0,-2,0) - 8.0*fh(0,-1,0) + 8.0*fh(0,1,0) - fh(0,2,0));
            *fz = d12dz * (fh(0,0,-2) - 8.0*fh(0,0,-1) + 8.0*fh(0,0,1) - fh(0,0,2));

            *fxx = Fdxdx * (-fh(-2,0,0) + 16.0*fh(-1,0,0) - 30.0*fh(0,0,0) - fh(2,0,0) + 16.0*fh(1,0,0));
            *fyy = Fdydy * (-fh(0,-2,0) + 16.0*fh(0,-1,0) - 30.0*fh(0,0,0) - fh(0,2,0) + 16.0*fh(0,1,0));
            *fzz = Fdzdz * (-fh(0,0,-2) + 16.0*fh(0,0,-1) - 30.0*fh(0,0,0) - fh(0,0,2) + 16.0*fh(0,0,1));

            *fxy = Fdxdy * (    (fh(-2,-2,0) - 8.0*fh(-1,-2,0) + 8.0*fh(1,-2,0) - fh(2,-2,0))
                            -8.0*(fh(-2,-1,0) - 8.0*fh(-1,-1,0) + 8.0*fh(1,-1,0) - fh(2,-1,0))
                            +8.0*(fh(-2, 1,0) - 8.0*fh(-1, 1,0) + 8.0*fh(1, 1,0) - fh(2, 1,0))
                            -   (fh(-2, 2,0) - 8.0*fh(-1, 2,0) + 8.0*fh(1, 2,0) - fh(2, 2,0)) );
            *fxz = Fdxdz * (    (fh(-2,0,-2) - 8.0*fh(-1,0,-2) + 8.0*fh(1,0,-2) - fh(2,0,-2))
                            -8.0*(fh(-2,0,-1) - 8.0*fh(-1,0,-1) + 8.0*fh(1,0,-1) - fh(2,0,-1))
                            +8.0*(fh(-2,0, 1) - 8.0*fh(-1,0, 1) + 8.0*fh(1,0, 1) - fh(2,0, 1))
                            -   (fh(-2,0, 2) - 8.0*fh(-1,0, 2) + 8.0*fh(1,0, 2) - fh(2,0, 2)) );
            *fyz = Fdydz * (    (fh(0,-2,-2) - 8.0*fh(0,-1,-2) + 8.0*fh(0,1,-2) - fh(0,2,-2))
                            -8.0*(fh(0,-2,-1) - 8.0*fh(0,-1,-1) + 8.0*fh(0,1,-1) - fh(0,2,-1))
                            +8.0*(fh(0,-2, 1) - 8.0*fh(0,-1, 1) + 8.0*fh(0,1, 1) - fh(0,2, 1))
                            -   (fh(0,-2, 2) - 8.0*fh(0,-1, 2) + 8.0*fh(0,1, 2) - fh(0,2, 2)) );

            return;
        }
    }

    // ---------- 2nd order (always, fallback) ----------
    {
        bool fit_2nd = (i + 1 <= imax && i - 1 >= imin && j + 1 <= jmax && j - 1 >= jmin && k + 1 <= kmax && k - 1 >= kmin);

        const double d2dx = 1.0 / 2.0 / dX;
        const double d2dy = 1.0 / 2.0 / dY;
        const double d2dz = 1.0 / 2.0 / dZ;

        const double Sdxdx = 1.0 / (dX * dX);
        const double Sdydy = 1.0 / (dY * dY);
        const double Sdzdz = 1.0 / (dZ * dZ);
        const double Sdxdy = 0.25 / (dX * dY);
        const double Sdxdz = 0.25 / (dX * dZ);
        const double Sdydz = 0.25 / (dY * dZ);

        if (fit_2nd) {
            *fx = d2dx * (-fh(-1,0,0) + fh(1,0,0));
            *fy = d2dy * (-fh(0,-1,0) + fh(0,1,0));
            *fz = d2dz * (-fh(0,0,-1) + fh(0,0,1));

            *fxx = Sdxdx * (fh(-1,0,0) - 2.0*fh(0,0,0) + fh(1,0,0));
            *fyy = Sdydy * (fh(0,-1,0) - 2.0*fh(0,0,0) + fh(0,1,0));
            *fzz = Sdzdz * (fh(0,0,-1) - 2.0*fh(0,0,0) + fh(0,0,1));

            *fxy = Sdxdy * (fh(-1,-1,0) - fh(1,-1,0) - fh(-1,1,0) + fh(1,1,0));
            *fxz = Sdxdz * (fh(-1,0,-1) - fh(1,0,-1) - fh(-1,0,1) + fh(1,0,1));
            *fyz = Sdydz * (fh(0,-1,-1) - fh(0,1,-1) - fh(0,-1,1) + fh(0,1,1));
        }
    }
}

// ============================================================
// compute_first_derivs_smem<GW>
//   Computes only first derivatives (fx, fy, fz) from shared memory.
//   Same cascade: 8th -> 6th -> 4th -> 2nd order.
// ============================================================
template<int GW>
__device__ __forceinline__ void compute_first_derivs_smem(
    const double smem[TileParams<GW>::Z][TileParams<GW>::Y][TileParams<GW>::X],
    double* fx, double* fy, double* fz,
    double dX, double dY, double dZ,
    int i, int j, int k,
    int imin, int jmin, int kmin,
    int imax, int jmax, int kmax
) {
    constexpr int HALO = GW - 1;

    *fx = 0.0; *fy = 0.0; *fz = 0.0;

    if (i >= imax || j >= jmax || k >= kmax) return;

    int c_i = threadIdx.x + HALO;
    int c_j = threadIdx.y + HALO;
    int c_k = threadIdx.z + HALO;

    auto fh = [&](int di, int dj, int dk) -> double {
        return smem[c_k + dk][c_j + dj][c_i + di];
    };

    // ---------- 8th order (GW >= 5) ----------
    if constexpr (GW >= 5) {
        bool fit_8th = (i + 4 <= imax && i - 4 >= imin &&
                        j + 4 <= jmax && j - 4 >= jmin &&
                        k + 4 <= kmax && k - 4 >= kmin);
        if (fit_8th) {
            const double d840dx = 1.0 / 840.0 / dX;
            const double d840dy = 1.0 / 840.0 / dY;
            const double d840dz = 1.0 / 840.0 / dZ;

            *fx = d840dx * (  3.0*fh(-4,0,0) - 32.0*fh(-3,0,0) + 168.0*fh(-2,0,0) - 672.0*fh(-1,0,0)
                            + 672.0*fh( 1,0,0) - 168.0*fh( 2,0,0) +  32.0*fh( 3,0,0) -   3.0*fh(4,0,0));
            *fy = d840dy * (  3.0*fh(0,-4,0) - 32.0*fh(0,-3,0) + 168.0*fh(0,-2,0) - 672.0*fh(0,-1,0)
                            + 672.0*fh(0, 1,0) - 168.0*fh(0, 2,0) +  32.0*fh(0, 3,0) -   3.0*fh(0,4,0));
            *fz = d840dz * (  3.0*fh(0,0,-4) - 32.0*fh(0,0,-3) + 168.0*fh(0,0,-2) - 672.0*fh(0,0,-1)
                            + 672.0*fh(0,0, 1) - 168.0*fh(0,0, 2) +  32.0*fh(0,0, 3) -   3.0*fh(0,0,4));
            return;
        }
    }

    // ---------- 6th order (GW >= 4) ----------
    if constexpr (GW >= 4) {
        bool fit_6th = (i + 3 <= imax && i - 3 >= imin &&
                        j + 3 <= jmax && j - 3 >= jmin &&
                        k + 3 <= kmax && k - 3 >= kmin);
        if (fit_6th) {
            const double d60dx = 1.0 / 60.0 / dX;
            const double d60dy = 1.0 / 60.0 / dY;
            const double d60dz = 1.0 / 60.0 / dZ;

            *fx = d60dx * (-fh(-3,0,0) +  9.0*fh(-2,0,0) - 45.0*fh(-1,0,0)
                           + 45.0*fh( 1,0,0) -  9.0*fh( 2,0,0) +      fh( 3,0,0));
            *fy = d60dy * (-fh(0,-3,0) +  9.0*fh(0,-2,0) - 45.0*fh(0,-1,0)
                           + 45.0*fh(0, 1,0) -  9.0*fh(0, 2,0) +      fh(0, 3,0));
            *fz = d60dz * (-fh(0,0,-3) +  9.0*fh(0,0,-2) - 45.0*fh(0,0,-1)
                           + 45.0*fh(0,0, 1) -  9.0*fh(0,0, 2) +      fh(0,0, 3));
            return;
        }
    }

    // ---------- 4th order (GW >= 3) ----------
    if constexpr (GW >= 3) {
        bool fit_4th = (i + 2 <= imax && i - 2 >= imin && j + 2 <= jmax && j - 2 >= jmin && k + 2 <= kmax && k - 2 >= kmin);
        if (fit_4th) {
            const double d12dx = 1.0 / 12.0 / dX;
            const double d12dy = 1.0 / 12.0 / dY;
            const double d12dz = 1.0 / 12.0 / dZ;

            *fx = d12dx * (fh(-2,0,0) - 8.0*fh(-1,0,0) + 8.0*fh(1,0,0) - fh(2,0,0));
            *fy = d12dy * (fh(0,-2,0) - 8.0*fh(0,-1,0) + 8.0*fh(0,1,0) - fh(0,2,0));
            *fz = d12dz * (fh(0,0,-2) - 8.0*fh(0,0,-1) + 8.0*fh(0,0,1) - fh(0,0,2));
            return;
        }
    }

    // ---------- 2nd order (always, fallback) ----------
    {
        bool fit_2nd = (i + 1 <= imax && i - 1 >= imin && j + 1 <= jmax && j - 1 >= jmin && k + 1 <= kmax && k - 1 >= kmin);

        const double d2dx = 1.0 / 2.0 / dX;
        const double d2dy = 1.0 / 2.0 / dY;
        const double d2dz = 1.0 / 2.0 / dZ;

        if (fit_2nd) {
            *fx = d2dx * (-fh(-1,0,0) + fh(1,0,0));
            *fy = d2dy * (-fh(0,-1,0) + fh(0,1,0));
            *fz = d2dz * (-fh(0,0,-1) + fh(0,0,1));
        }
    }
}

#endif // BSSN_RHS_GPU_CUH
