#include "adm_ricci_gamma_gpu.cuh"
#include "gpu_common.cuh"
#include "macrodef.fh"

#include <cuda_runtime.h>

// ============================================================
// Standalone kernel: compute Ricci tensor and Christoffel
// symbols for ADM variables at every grid point.
// ============================================================
template<int GW, bool Shell>
__global__ void adm_ricci_gamma_kernel(
    int ex0, int ex1, int ex2,
    int pex0, int pex1, int pex2,
    const float* __restrict__ crho,
    const float* __restrict__ sigma,
    const float* __restrict__ Rcoord,
    const float* __restrict__ X, const float* __restrict__ Y, const float* __restrict__ Z,
    const float* __restrict__ dxx, const float* __restrict__ gxy, const float* __restrict__ gxz,
    const float* __restrict__ dyy, const float* __restrict__ gyz, const float* __restrict__ dzz,
    float* __restrict__ Gamxxx, float* __restrict__ Gamxxy, float* __restrict__ Gamxxz,
    float* __restrict__ Gamxyy, float* __restrict__ Gamxyz, float* __restrict__ Gamxzz,
    float* __restrict__ Gamyxx, float* __restrict__ Gamyxy, float* __restrict__ Gamyxz,
    float* __restrict__ Gamyyy, float* __restrict__ Gamyyz, float* __restrict__ Gamyzz,
    float* __restrict__ Gamzxx, float* __restrict__ Gamzxy, float* __restrict__ Gamzxz,
    float* __restrict__ Gamzyy, float* __restrict__ Gamzyz, float* __restrict__ Gamzzz,
    float* __restrict__ Rxx, float* __restrict__ Rxy, float* __restrict__ Rxz,
    float* __restrict__ Ryy, float* __restrict__ Ryz, float* __restrict__ Rzz,
    int symmetry, int sst)
{
    const int n = ex0 * ex1 * ex2;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    int i, j, k;
    linear_to_ijk(tid, ex0, ex1, i, j, k);

    const int ex[3] = {ex0, ex1, ex2};
    const int pex[3] = {pex0, pex1, pex2};
    const size_t id = static_cast<size_t>(i) + static_cast<size_t>(pex0) *
        (static_cast<size_t>(j) + static_cast<size_t>(pex1) * static_cast<size_t>(k));

    float l_Gamxxx, l_Gamxxy, l_Gamxxz;
    float l_Gamxyy, l_Gamxyz, l_Gamxzz;
    float l_Gamyxx, l_Gamyxy, l_Gamyxz;
    float l_Gamyyy, l_Gamyyz, l_Gamyzz;
    float l_Gamzxx, l_Gamzxy, l_Gamzxz;
    float l_Gamzyy, l_Gamzyz, l_Gamzzz;
    float l_Rxx, l_Rxy, l_Rxz, l_Ryy, l_Ryz, l_Rzz;

    if constexpr (Shell) {
        d_adm_ricci_gamma_point_ss<GW>(
            ex, pex, i, j, k, id,
            crho, sigma, Rcoord,
            dxx, gxy, gxz, dyy, gyz, dzz,
            l_Gamxxx, l_Gamxxy, l_Gamxxz,
            l_Gamxyy, l_Gamxyz, l_Gamxzz,
            l_Gamyxx, l_Gamyxy, l_Gamyxz,
            l_Gamyyy, l_Gamyyz, l_Gamyzz,
            l_Gamzxx, l_Gamzxy, l_Gamzxz,
            l_Gamzyy, l_Gamzyz, l_Gamzzz,
            l_Rxx, l_Rxy, l_Rxz, l_Ryy, l_Ryz, l_Rzz,
            symmetry, sst);
    } else {
        d_adm_ricci_gamma_point<GW>(
            ex, pex, i, j, k, id,
            X, Y, Z,
            dxx, gxy, gxz, dyy, gyz, dzz,
            l_Gamxxx, l_Gamxxy, l_Gamxxz,
            l_Gamxyy, l_Gamxyz, l_Gamxzz,
            l_Gamyxx, l_Gamyxy, l_Gamyxz,
            l_Gamyyy, l_Gamyyz, l_Gamyzz,
            l_Gamzxx, l_Gamzxy, l_Gamzxz,
            l_Gamzyy, l_Gamzyz, l_Gamzzz,
            l_Rxx, l_Rxy, l_Rxz, l_Ryy, l_Ryz, l_Rzz,
            symmetry);
    }

    // Store results
    Gamxxx[id] = l_Gamxxx; Gamxxy[id] = l_Gamxxy; Gamxxz[id] = l_Gamxxz;
    Gamxyy[id] = l_Gamxyy; Gamxyz[id] = l_Gamxyz; Gamxzz[id] = l_Gamxzz;
    Gamyxx[id] = l_Gamyxx; Gamyxy[id] = l_Gamyxy; Gamyxz[id] = l_Gamyxz;
    Gamyyy[id] = l_Gamyyy; Gamyyz[id] = l_Gamyyz; Gamyzz[id] = l_Gamyzz;
    Gamzxx[id] = l_Gamzxx; Gamzxy[id] = l_Gamzxy; Gamzxz[id] = l_Gamzxz;
    Gamzyy[id] = l_Gamzyy; Gamzyz[id] = l_Gamzyz; Gamzzz[id] = l_Gamzzz;
    Rxx[id] = l_Rxx; Rxy[id] = l_Rxy; Rxz[id] = l_Rxz;
    Ryy[id] = l_Ryy; Ryz[id] = l_Ryz; Rzz[id] = l_Rzz;
}

// ============================================================
// Host launch helpers
// ============================================================
template<bool Shell>
void launch_adm_ricci_gamma(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const float* crho, const float* sigma, const float* Rcoord,
    const float* X, const float* Y, const float* Z,
    const float* dxx, const float* gxy, const float* gxz,
    const float* dyy, const float* gyz, const float* dzz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz,
    float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz,
    float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz,
    float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz,
    float* Ryy, float* Ryz, float* Rzz,
    int symmetry, int sst)
{
    const int n = ex[0] * ex[1] * ex[2];
    const int block = 256;
    const int grid = (n + block - 1) / block;
    adm_ricci_gamma_kernel<ghost_width, Shell><<<grid, block, 0, stream>>>(
        ex[0], ex[1], ex[2], pex[0], pex[1], pex[2],
        crho, sigma, Rcoord, X, Y, Z,
        dxx, gxy, gxz, dyy, gyz, dzz,
        Gamxxx, Gamxxy, Gamxxz, Gamxyy, Gamxyz, Gamxzz,
        Gamyxx, Gamyxy, Gamyxz, Gamyyy, Gamyyz, Gamyzz,
        Gamzxx, Gamzxy, Gamzxz, Gamzyy, Gamzyz, Gamzzz,
        Rxx, Rxy, Rxz, Ryy, Ryz, Rzz,
        symmetry, sst);
}

// Explicit template instantiation macro
#ifndef INSTANTIATE_SHELL_VARIANTS
#define INSTANTIATE_ADM_RICCI_GAMMA_LAUNCH(CartShell) \
template void launch_adm_ricci_gamma<CartShell>( \
    cudaStream_t, int[3], int[3], \
    const float*, const float*, const float*, \
    const float*, const float*, const float*, \
    const float*, const float*, const float*, \
    const float*, const float*, const float*, \
    float*, float*, float*, float*, float*, float*, \
    float*, float*, float*, float*, float*, float*, \
    float*, float*, float*, float*, float*, float*, \
    float*, float*, float*, float*, float*, float*, \
    int, int);
#else
#define INSTANTIATE_ADM_RICCI_GAMMA_LAUNCH(CartShell)
#endif

INSTANTIATE_ADM_RICCI_GAMMA_LAUNCH(false)
INSTANTIATE_ADM_RICCI_GAMMA_LAUNCH(true)

// C-linkage wrappers
extern "C" void gpu_adm_ricci_gamma_launch(
    cudaStream_t stream, int ex[3], int pex[3],
    float* X, float* Y, float* Z,
    float* dxx, float* gxy, float* gxz,
    float* dyy, float* gyz, float* dzz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz,
    float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz,
    float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz,
    float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz,
    float* Ryy, float* Ryz, float* Rzz,
    int symmetry)
{
    launch_adm_ricci_gamma<false>(stream, ex, pex,
        nullptr, nullptr, nullptr, X, Y, Z,
        dxx, gxy, gxz, dyy, gyz, dzz,
        Gamxxx, Gamxxy, Gamxxz, Gamxyy, Gamxyz, Gamxzz,
        Gamyxx, Gamyxy, Gamyxz, Gamyyy, Gamyyz, Gamyzz,
        Gamzxx, Gamzxy, Gamzxz, Gamzyy, Gamzyz, Gamzzz,
        Rxx, Rxy, Rxz, Ryy, Ryz, Rzz,
        symmetry, 0);
}

extern "C" void gpu_adm_ricci_gamma_ss_launch(
    cudaStream_t stream, int ex[3], int pex[3],
    float* crho, float* sigma, float* Rcoord,
    float* dxx, float* gxy, float* gxz,
    float* dyy, float* gyz, float* dzz,
    float* Gamxxx, float* Gamxxy, float* Gamxxz,
    float* Gamxyy, float* Gamxyz, float* Gamxzz,
    float* Gamyxx, float* Gamyxy, float* Gamyxz,
    float* Gamyyy, float* Gamyyz, float* Gamyzz,
    float* Gamzxx, float* Gamzxy, float* Gamzxz,
    float* Gamzyy, float* Gamzyz, float* Gamzzz,
    float* Rxx, float* Rxy, float* Rxz,
    float* Ryy, float* Ryz, float* Rzz,
    int symmetry, int sst)
{
    launch_adm_ricci_gamma<true>(stream, ex, pex,
        crho, sigma, Rcoord, nullptr, nullptr, nullptr,
        dxx, gxy, gxz, dyy, gyz, dzz,
        Gamxxx, Gamxxy, Gamxxz, Gamxyy, Gamxyz, Gamxzz,
        Gamyxx, Gamyxy, Gamyxz, Gamyyy, Gamyyz, Gamyzz,
        Gamzxx, Gamzxy, Gamzxz, Gamzyy, Gamzyz, Gamzzz,
        Rxx, Rxy, Rxz, Ryy, Ryz, Rzz,
        symmetry, sst);
}
