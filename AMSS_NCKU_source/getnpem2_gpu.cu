#include "getnpem2.h"

#include <cmath>
#include <cuda_runtime.h>
#include "macrodef.h"
#include "getnpem2_gpu.cuh"

// ---------------------------------------------------------
// Device function definitions are in getnpem2_gpu.cuh.
// ---------------------------------------------------------

// ---------------------------------------------------------
// getnpem2 kernel: compute Phi2 over 3D grid
// ---------------------------------------------------------
template<int TETRAD>
__global__ void getnpem2_kernel(
    int ex0, int ex1, int ex2,
    int pex0, int pex1, int pex2,
    const double* X, const double* Y, const double* Z,
    const double* chi,
    const double* dxx, const double* gxy, const double* gxz,
    const double* dyy, const double* gyz, const double* dzz,
    const double* Ex, const double* Ey, const double* Ez,
    const double* Bx, const double* By, const double* Bz,
    double* Rphi2, double* Iphi2,
    int symmetry
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    size_t idx = i + j * pex0 + k * (size_t)pex0 * pex1;

    double l_X = X[idx];
    double l_Y = Y[idx];
    double l_Z = Z[idx];

    double l_Rphi2, l_Iphi2;

    d_getnpem2_point<TETRAD>(
        l_X, l_Y, l_Z,
        chi[idx],
        dxx[idx], gxy[idx], gxz[idx],
        dyy[idx], gyz[idx], dzz[idx],
        Ex[idx], Ey[idx], Ez[idx],
        Bx[idx], By[idx], Bz[idx],
        l_Rphi2, l_Iphi2
    );

    Rphi2[idx] = l_Rphi2;
    Iphi2[idx] = l_Iphi2;
}

// ---------------------------------------------------------
// getnpem1 kernel: compute Phi1 over 3D grid
// ---------------------------------------------------------
template<int TETRAD>
__global__ void getnpem1_kernel(
    int ex0, int ex1, int ex2,
    int pex0, int pex1, int pex2,
    const double* X, const double* Y, const double* Z,
    const double* chi,
    const double* dxx, const double* gxy, const double* gxz,
    const double* dyy, const double* gyz, const double* dzz,
    const double* Ex, const double* Ey, const double* Ez,
    const double* Bx, const double* By, const double* Bz,
    double* Rphi1, double* Iphi1,
    int symmetry
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    size_t idx = i + j * pex0 + k * (size_t)pex0 * pex1;

    double l_X = X[idx];
    double l_Y = Y[idx];
    double l_Z = Z[idx];

    double l_Rphi1, l_Iphi1;

    d_getnpem1_point<TETRAD>(
        l_X, l_Y, l_Z,
        chi[idx],
        dxx[idx], gxy[idx], gxz[idx],
        dyy[idx], gyz[idx], dzz[idx],
        Ex[idx], Ey[idx], Ez[idx],
        Bx[idx], By[idx], Bz[idx],
        l_Rphi1, l_Iphi1
    );

    Rphi1[idx] = l_Rphi1;
    Iphi1[idx] = l_Iphi1;
}

// ---------------------------------------------------------
// Host launch wrapper: getnpem2 (Phi2)
// Dispatches on compile-time tetradtype macro.
// ---------------------------------------------------------
void gpu_getnpem2_launch(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const double* d_X, const double* d_Y, const double* d_Z,
    const double* d_chi,
    const double* d_dxx, const double* d_gxy, const double* d_gxz,
    const double* d_dyy, const double* d_gyz, const double* d_dzz,
    const double* d_Ex, const double* d_Ey, const double* d_Ez,
    const double* d_Bx, const double* d_By, const double* d_Bz,
    double* d_Rphi2, double* d_Iphi2,
    int symmetry
) {
    dim3 blockDim(8, 8, 4);
    dim3 gridDim(
        (ex[0] + blockDim.x - 1) / blockDim.x,
        (ex[1] + blockDim.y - 1) / blockDim.y,
        (ex[2] + blockDim.z - 1) / blockDim.z
    );

    if constexpr (tetradtype == 0) {
        getnpem2_kernel<0><<<gridDim, blockDim, 0, stream>>>(
            ex[0], ex[1], ex[2],
            pex[0], pex[1], pex[2],
            d_X, d_Y, d_Z,
            d_chi,
            d_dxx, d_gxy, d_gxz, d_dyy, d_gyz, d_dzz,
            d_Ex, d_Ey, d_Ez, d_Bx, d_By, d_Bz,
            d_Rphi2, d_Iphi2,
            symmetry
        );
    } else if constexpr (tetradtype == 1) {
        getnpem2_kernel<1><<<gridDim, blockDim, 0, stream>>>(
            ex[0], ex[1], ex[2],
            pex[0], pex[1], pex[2],
            d_X, d_Y, d_Z,
            d_chi,
            d_dxx, d_gxy, d_gxz, d_dyy, d_gyz, d_dzz,
            d_Ex, d_Ey, d_Ez, d_Bx, d_By, d_Bz,
            d_Rphi2, d_Iphi2,
            symmetry
        );
    } else {
        getnpem2_kernel<2><<<gridDim, blockDim, 0, stream>>>(
            ex[0], ex[1], ex[2],
            pex[0], pex[1], pex[2],
            d_X, d_Y, d_Z,
            d_chi,
            d_dxx, d_gxy, d_gxz, d_dyy, d_gyz, d_dzz,
            d_Ex, d_Ey, d_Ez, d_Bx, d_By, d_Bz,
            d_Rphi2, d_Iphi2,
            symmetry
        );
    }
}

// ---------------------------------------------------------
// Host launch wrapper: getnpem1 (Phi1)
// Dispatches on compile-time tetradtype macro.
// ---------------------------------------------------------
void gpu_getnpem1_launch(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const double* d_X, const double* d_Y, const double* d_Z,
    const double* d_chi,
    const double* d_dxx, const double* d_gxy, const double* d_gxz,
    const double* d_dyy, const double* d_gyz, const double* d_dzz,
    const double* d_Ex, const double* d_Ey, const double* d_Ez,
    const double* d_Bx, const double* d_By, const double* d_Bz,
    double* d_Rphi1, double* d_Iphi1,
    int symmetry
) {
    dim3 blockDim(8, 8, 4);
    dim3 gridDim(
        (ex[0] + blockDim.x - 1) / blockDim.x,
        (ex[1] + blockDim.y - 1) / blockDim.y,
        (ex[2] + blockDim.z - 1) / blockDim.z
    );

    if constexpr (tetradtype == 0) {
        getnpem1_kernel<0><<<gridDim, blockDim, 0, stream>>>(
            ex[0], ex[1], ex[2],
            pex[0], pex[1], pex[2],
            d_X, d_Y, d_Z,
            d_chi,
            d_dxx, d_gxy, d_gxz, d_dyy, d_gyz, d_dzz,
            d_Ex, d_Ey, d_Ez, d_Bx, d_By, d_Bz,
            d_Rphi1, d_Iphi1,
            symmetry
        );
    } else if constexpr (tetradtype == 1) {
        getnpem1_kernel<1><<<gridDim, blockDim, 0, stream>>>(
            ex[0], ex[1], ex[2],
            pex[0], pex[1], pex[2],
            d_X, d_Y, d_Z,
            d_chi,
            d_dxx, d_gxy, d_gxz, d_dyy, d_gyz, d_dzz,
            d_Ex, d_Ey, d_Ez, d_Bx, d_By, d_Bz,
            d_Rphi1, d_Iphi1,
            symmetry
        );
    } else {
        getnpem1_kernel<2><<<gridDim, blockDim, 0, stream>>>(
            ex[0], ex[1], ex[2],
            pex[0], pex[1], pex[2],
            d_X, d_Y, d_Z,
            d_chi,
            d_dxx, d_gxy, d_gxz, d_dyy, d_gyz, d_dzz,
            d_Ex, d_Ey, d_Ez, d_Bx, d_By, d_Bz,
            d_Rphi1, d_Iphi1,
            symmetry
        );
    }
}
