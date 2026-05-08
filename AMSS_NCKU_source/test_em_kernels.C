// ===========================================================================
// test_em_kernels.C — Standalone accuracy test for EM GPU kernels
//
// Compares GPU kernel output against CPU Fortran equivalents.
// Must be linked against compiled .o files from the GPU build.
//
// IMPORTANT: GW must match the build's ghost_width (defined in macrodef.fh):
//   ghost_width = 2  (2nd-order)
//   ghost_width = 3  (4th-order)
//   ghost_width = 4  (6th-order, CURRENT DEFAULT)
//   ghost_width = 5  (8th-order)
//
// Compilation example:
//   mpicxx -DUSE_GPU -I/path/to/AMSS_NCKU_source \
//          -o test_em_kernels test_em_kernels.C \
//          empart_gpu.o getnpem2_gpu.o bssnEM_gpu_class.o \
//          empart.o getnpem2.o ... \
//          -L/usr/local/cuda/lib64 -lcudart -lstdc++ -lgfortran
// ===========================================================================

#include <cstdio>
#include <cmath>
#include <cstdlib>

#include <cuda_runtime.h>

#ifndef USE_GPU
#define USE_GPU
#endif

#include "empart.h"
#include "getnpem2.h"

// ===========================================================================
// CUDA error-checking macro
// ===========================================================================
#define CUDA_CHECK(call) do {                                       \
    cudaError_t err = call;                                         \
    if (err != cudaSuccess) {                                       \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err));                           \
        exit(1);                                                    \
    }                                                               \
} while (0)

// ===========================================================================
// Grid parameters — MUST match the build's ghost_width from macrodef.fh.
//   ghost_width = 2  (2nd-order)
//   ghost_width = 3  (4th-order)
//   ghost_width = 4  (6th-order) <-- current build default
//   ghost_width = 5  (8th-order)
//
// The ghost_width is generated from Finite_Diffenence_Method in AMSS_NCKU_Input.py
// and written to macrodef.fh by generate_macrodef.py at build time.
// Check the generated GW/macrodef.fh for the active value.
// ===========================================================================
static const int GW = 4;

// Tolerance for floating-point comparison (double precision)
static const double TOL = 1e-12;

// ===========================================================================
// fill_test_data — fill all grid arrays with smooth analytic functions
// (sin/cos products) over the full padded domain including ghost zones.
// ===========================================================================
static void fill_test_data(int ex[3],
                           double *X, double *Y, double *Z,
                           double *chi,
                           double *gxx0, double *gxy0, double *gxz0,
                           double *gyy0, double *gyz0, double *gzz0,
                           double *Lap0,
                           double *Sfx0, double *Sfy0, double *Sfz0,
                           double *trK0,
                           double *Ex0, double *Ey0, double *Ez0,
                           double *Bx0, double *By0, double *Bz0,
                           double *Kpsi0, double *Kphi0,
                           double *Jx, double *Jy, double *Jz, double *qchar)
{
    double dx = 0.1;
    for (int k = 0; k < ex[2]; k++) {
        for (int j = 0; j < ex[1]; j++) {
            for (int i = 0; i < ex[0]; i++) {
                int idx = i + j * ex[0] + k * ex[0] * ex[1];
                double x = (i - GW) * dx;
                double y = (j - GW) * dx;
                double z = (k - GW) * dx;

                X[idx] = x;
                Y[idx] = y;
                Z[idx] = z;

                chi[idx] = 1.0 + 0.01 * sin(x) * cos(y);

                gxx0[idx] = 0.0;  gxy0[idx] = 0.0;  gxz0[idx] = 0.0;
                gyy0[idx] = 0.0;  gyz0[idx] = 0.0;  gzz0[idx] = 0.0;

                Lap0[idx] = 1.0;

                Sfx0[idx] = 0.0;  Sfy0[idx] = 0.0;  Sfz0[idx] = 0.0;
                trK0[idx] = 0.0;

                Ex0[idx] = sin(y) * cos(z);
                Ey0[idx] = cos(x) * sin(z);
                Ez0[idx] = sin(x) * cos(y);

                Bx0[idx] = cos(y) * sin(z);
                By0[idx] = sin(x) * cos(z);
                Bz0[idx] = cos(x) * sin(y);

                Kpsi0[idx] = 0.0;
                Kphi0[idx] = 0.0;

                Jx[idx]   = 0.0;  Jy[idx]   = 0.0;
                Jz[idx]   = 0.0;  qchar[idx] = 0.0;
            }
        }
    }
}

// ===========================================================================
// compare_field — compare GPU vs CPU for a single field (interior only)
// Returns 1 if max absolute difference exceeds tolerance, 0 otherwise.
// ===========================================================================
static int compare_field(const char *name,
                         const double *gpu, const double *cpu,
                         int ex[3], double tol)
{
    double maxdiff = 0.0;
    int interior_count = 0;
    for (int k = GW; k < ex[2] - GW; k++) {
        for (int j = GW; j < ex[1] - GW; j++) {
            for (int i = GW; i < ex[0] - GW; i++) {
                int idx = i + j * ex[0] + k * ex[0] * ex[1];
                double d = fabs(gpu[idx] - cpu[idx]);
                if (d > maxdiff) maxdiff = d;
                interior_count++;
            }
        }
    }
    int fail = (maxdiff > tol) ? 1 : 0;
    printf("  max|D%-14s|= %#.2e  [%s]  (interior=%d)\n",
           name, maxdiff, fail ? "FAIL" : "PASS", interior_count);
    return fail;
}

// ===========================================================================
// Test 1: EM RHS (compute_rhs_empart)
// Compares gpu_compute_rhs_empart_launch vs f_compute_rhs_empart.
// ===========================================================================
static int test_em_rhs()
{
    printf("[1/4] EM RHS (compute_rhs_empart)\n");

    int ex[3]  = {8 + 2*GW, 8 + 2*GW, 8 + 2*GW};
    int pex[3] = {ex[0], ex[1], ex[2]};
    int n = ex[0] * ex[1] * ex[2];

    // ---- allocate host input arrays ----
    double *X    = new double[n];
    double *Y    = new double[n];
    double *Z    = new double[n];
    double *chi  = new double[n];
    double *gxx0 = new double[n];  double *gxy0 = new double[n];  double *gxz0 = new double[n];
    double *gyy0 = new double[n];  double *gyz0 = new double[n];  double *gzz0 = new double[n];
    double *Lap0 = new double[n];
    double *Sfx0 = new double[n];  double *Sfy0 = new double[n];  double *Sfz0 = new double[n];
    double *trK0 = new double[n];
    double *Ex0  = new double[n];  double *Ey0  = new double[n];  double *Ez0  = new double[n];
    double *Bx0  = new double[n];  double *By0  = new double[n];  double *Bz0  = new double[n];
    double *Kpsi0 = new double[n]; double *Kphi0 = new double[n];
    double *Jx   = new double[n];  double *Jy   = new double[n];
    double *Jz   = new double[n];  double *qchar = new double[n];

    fill_test_data(ex, X, Y, Z, chi,
                   gxx0, gxy0, gxz0, gyy0, gyz0, gzz0,
                   Lap0, Sfx0, Sfy0, Sfz0, trK0,
                   Ex0, Ey0, Ez0, Bx0, By0, Bz0, Kpsi0, Kphi0,
                   Jx, Jy, Jz, qchar);

    // ---- allocate GPU memory ----
    size_t nb = n * sizeof(double);
    double *d_X, *d_Y, *d_Z;
    double *d_chi, *d_Jx, *d_Jy, *d_Jz, *d_qchar;
    double *d_gxx0, *d_gxy0, *d_gxz0, *d_gyy0, *d_gyz0, *d_gzz0;
    double *d_Lap0, *d_Sfx0, *d_Sfy0, *d_Sfz0, *d_trK0;
    double *d_Ex0, *d_Ey0, *d_Ez0, *d_Bx0, *d_By0, *d_Bz0;
    double *d_Kpsi0, *d_Kphi0;
    double *d_Ex_rhs, *d_Ey_rhs, *d_Ez_rhs;
    double *d_Bx_rhs, *d_By_rhs, *d_Bz_rhs;
    double *d_Kpsi_rhs, *d_Kphi_rhs;
    double *d_rho, *d_Sx, *d_Sy, *d_Sz;
    double *d_Sxx, *d_Sxy, *d_Sxz, *d_Syy, *d_Syz, *d_Szz;

    CUDA_CHECK(cudaMalloc(&d_X,    nb));
    CUDA_CHECK(cudaMalloc(&d_Y,    nb));
    CUDA_CHECK(cudaMalloc(&d_Z,    nb));
    CUDA_CHECK(cudaMalloc(&d_chi,  nb));
    CUDA_CHECK(cudaMalloc(&d_Jx,   nb));
    CUDA_CHECK(cudaMalloc(&d_Jy,   nb));
    CUDA_CHECK(cudaMalloc(&d_Jz,   nb));
    CUDA_CHECK(cudaMalloc(&d_qchar, nb));
    CUDA_CHECK(cudaMalloc(&d_gxx0, nb));
    CUDA_CHECK(cudaMalloc(&d_gxy0, nb));
    CUDA_CHECK(cudaMalloc(&d_gxz0, nb));
    CUDA_CHECK(cudaMalloc(&d_gyy0, nb));
    CUDA_CHECK(cudaMalloc(&d_gyz0, nb));
    CUDA_CHECK(cudaMalloc(&d_gzz0, nb));
    CUDA_CHECK(cudaMalloc(&d_Lap0, nb));
    CUDA_CHECK(cudaMalloc(&d_Sfx0, nb));
    CUDA_CHECK(cudaMalloc(&d_Sfy0, nb));
    CUDA_CHECK(cudaMalloc(&d_Sfz0, nb));
    CUDA_CHECK(cudaMalloc(&d_trK0, nb));
    CUDA_CHECK(cudaMalloc(&d_Ex0,  nb));
    CUDA_CHECK(cudaMalloc(&d_Ey0,  nb));
    CUDA_CHECK(cudaMalloc(&d_Ez0,  nb));
    CUDA_CHECK(cudaMalloc(&d_Bx0,  nb));
    CUDA_CHECK(cudaMalloc(&d_By0,  nb));
    CUDA_CHECK(cudaMalloc(&d_Bz0,  nb));
    CUDA_CHECK(cudaMalloc(&d_Kpsi0, nb));
    CUDA_CHECK(cudaMalloc(&d_Kphi0, nb));
    CUDA_CHECK(cudaMalloc(&d_Ex_rhs,   nb));
    CUDA_CHECK(cudaMalloc(&d_Ey_rhs,   nb));
    CUDA_CHECK(cudaMalloc(&d_Ez_rhs,   nb));
    CUDA_CHECK(cudaMalloc(&d_Bx_rhs,   nb));
    CUDA_CHECK(cudaMalloc(&d_By_rhs,   nb));
    CUDA_CHECK(cudaMalloc(&d_Bz_rhs,   nb));
    CUDA_CHECK(cudaMalloc(&d_Kpsi_rhs, nb));
    CUDA_CHECK(cudaMalloc(&d_Kphi_rhs, nb));
    CUDA_CHECK(cudaMalloc(&d_rho,  nb));
    CUDA_CHECK(cudaMalloc(&d_Sx,   nb));
    CUDA_CHECK(cudaMalloc(&d_Sy,   nb));
    CUDA_CHECK(cudaMalloc(&d_Sz,   nb));
    CUDA_CHECK(cudaMalloc(&d_Sxx,  nb));
    CUDA_CHECK(cudaMalloc(&d_Sxy,  nb));
    CUDA_CHECK(cudaMalloc(&d_Sxz,  nb));
    CUDA_CHECK(cudaMalloc(&d_Syy,  nb));
    CUDA_CHECK(cudaMalloc(&d_Syz,  nb));
    CUDA_CHECK(cudaMalloc(&d_Szz,  nb));

    // ---- copy inputs to GPU ----
    cudaStream_t stream = 0;
    CUDA_CHECK(cudaMemcpy(d_X,    X,    nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Y,    Y,    nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Z,    Z,    nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_chi,  chi,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Jx,   Jx,   nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Jy,   Jy,   nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Jz,   Jz,   nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qchar, qchar, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gxx0, gxx0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gxy0, gxy0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gxz0, gxz0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gyy0, gyy0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gyz0, gyz0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gzz0, gzz0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Lap0, Lap0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Sfx0, Sfx0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Sfy0, Sfy0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Sfz0, Sfz0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_trK0, trK0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ex0,  Ex0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ey0,  Ey0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ez0,  Ez0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bx0,  Bx0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_By0,  By0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bz0,  Bz0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Kpsi0, Kpsi0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Kphi0, Kphi0, nb, cudaMemcpyHostToDevice));

    // ---- run GPU kernel ----
    // GPU parameter order (from empart.h):
    //   stream, ex, pex, X,Y,Z, chi, Jx,Jy,Jz,qchar,
    //   gxx,gxy,gxz,gyy,gyz,gzz, Lap, Sfx,Sfy,Sfz,trK,
    //   Ex,Ey,Ez,Bx,By,Bz, Kpsi,Kphi,
    //   Ex_rhs,Ey_rhs,Ez_rhs, Bx_rhs,By_rhs,Bz_rhs, Kpsi_rhs,Kphi_rhs,
    //   rho,Sx,Sy,Sz, Sxx,Sxy,Sxz,Syy,Syz,Szz,
    //   symmetry, lev, eps
    gpu_compute_rhs_empart_launch(
        stream, ex, pex,
        d_X, d_Y, d_Z,
        d_chi, d_Jx, d_Jy, d_Jz, d_qchar,
        d_gxx0, d_gxy0, d_gxz0, d_gyy0, d_gyz0, d_gzz0,
        d_Lap0, d_Sfx0, d_Sfy0, d_Sfz0, d_trK0,
        d_Ex0, d_Ey0, d_Ez0, d_Bx0, d_By0, d_Bz0,
        d_Kpsi0, d_Kphi0,
        d_Ex_rhs, d_Ey_rhs, d_Ez_rhs,
        d_Bx_rhs, d_By_rhs, d_Bz_rhs,
        d_Kpsi_rhs, d_Kphi_rhs,
        d_rho, d_Sx, d_Sy, d_Sz,
        d_Sxx, d_Sxy, d_Sxz,
        d_Syy, d_Syz, d_Szz,
        0 /*symmetry*/, 0 /*lev*/, 0.0 /*eps*/);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- copy GPU outputs back to host ----
    double *gpu_Ex_rhs   = new double[n];
    double *gpu_Ey_rhs   = new double[n];
    double *gpu_Ez_rhs   = new double[n];
    double *gpu_Bx_rhs   = new double[n];
    double *gpu_By_rhs   = new double[n];
    double *gpu_Bz_rhs   = new double[n];
    double *gpu_Kpsi_rhs = new double[n];
    double *gpu_Kphi_rhs = new double[n];
    double *gpu_rho = new double[n];
    double *gpu_Sx  = new double[n];
    double *gpu_Sy  = new double[n];
    double *gpu_Sz  = new double[n];
    double *gpu_Sxx = new double[n];
    double *gpu_Sxy = new double[n];
    double *gpu_Sxz = new double[n];
    double *gpu_Syy = new double[n];
    double *gpu_Syz = new double[n];
    double *gpu_Szz = new double[n];

    CUDA_CHECK(cudaMemcpy(gpu_Ex_rhs,   d_Ex_rhs,   nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Ey_rhs,   d_Ey_rhs,   nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Ez_rhs,   d_Ez_rhs,   nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Bx_rhs,   d_Bx_rhs,   nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_By_rhs,   d_By_rhs,   nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Bz_rhs,   d_Bz_rhs,   nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Kpsi_rhs, d_Kpsi_rhs, nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Kphi_rhs, d_Kphi_rhs, nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_rho, d_rho, nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Sx,  d_Sx,  nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Sy,  d_Sy,  nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Sz,  d_Sz,  nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Sxx, d_Sxx, nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Sxy, d_Sxy, nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Sxz, d_Sxz, nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Syy, d_Syy, nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Syz, d_Syz, nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Szz, d_Szz, nb, cudaMemcpyDeviceToHost));

    // ---- run CPU Fortran function ----
    // CPU parameter order (from empart.h / bssnEM_class.C:857-876):
    //   ex, X,Y,Z, chi, gxx,gxy,gxz,gyy,gyz,gzz,
    //   Lap, Sfx,Sfy,Sfz,trK,
    //   Ex,Ey,Ez,Bx,By,Bz, Kpsi,Kphi, Jx,Jy,Jz,qchar,
    //   Ex_rhs,Ey_rhs,Ez_rhs, Bx_rhs,By_rhs,Bz_rhs, Kpsi_rhs,Kphi_rhs,
    //   rho,Sx,Sy,Sz, Sxx,Sxy,Sxz,Syy,Syz,Szz,
    //   symmetry, lev, ndeps (references)
    double *cpu_Ex_rhs   = new double[n];
    double *cpu_Ey_rhs   = new double[n];
    double *cpu_Ez_rhs   = new double[n];
    double *cpu_Bx_rhs   = new double[n];
    double *cpu_By_rhs   = new double[n];
    double *cpu_Bz_rhs   = new double[n];
    double *cpu_Kpsi_rhs = new double[n];
    double *cpu_Kphi_rhs = new double[n];
    double *cpu_rho = new double[n];
    double *cpu_Sx  = new double[n];
    double *cpu_Sy  = new double[n];
    double *cpu_Sz  = new double[n];
    double *cpu_Sxx = new double[n];
    double *cpu_Sxy = new double[n];
    double *cpu_Sxz = new double[n];
    double *cpu_Syy = new double[n];
    double *cpu_Syz = new double[n];
    double *cpu_Szz = new double[n];

    int    sym_ref = 0;
    int    lev_ref = 0;
    double ndeps_ref = 0.0;

    int ret = f_compute_rhs_empart(
        ex, X, Y, Z,
        chi,
        gxx0, gxy0, gxz0, gyy0, gyz0, gzz0,
        Lap0,
        Sfx0, Sfy0, Sfz0,
        trK0,
        Ex0, Ey0, Ez0, Bx0, By0, Bz0, Kpsi0, Kphi0,
        Jx, Jy, Jz, qchar,
        cpu_Ex_rhs, cpu_Ey_rhs, cpu_Ez_rhs,
        cpu_Bx_rhs, cpu_By_rhs, cpu_Bz_rhs,
        cpu_Kpsi_rhs, cpu_Kphi_rhs,
        cpu_rho, cpu_Sx, cpu_Sy, cpu_Sz,
        cpu_Sxx, cpu_Sxy, cpu_Sxz,
        cpu_Syy, cpu_Syz, cpu_Szz,
        sym_ref, lev_ref, ndeps_ref);

    printf("  CPU f_compute_rhs_empart ret=%d\n", ret);

    // ---- compare (interior only) ----
    int fails = 0;
    fails += compare_field("Ex_rhs",   gpu_Ex_rhs,   cpu_Ex_rhs,   ex, TOL);
    fails += compare_field("Ey_rhs",   gpu_Ey_rhs,   cpu_Ey_rhs,   ex, TOL);
    fails += compare_field("Ez_rhs",   gpu_Ez_rhs,   cpu_Ez_rhs,   ex, TOL);
    fails += compare_field("Bx_rhs",   gpu_Bx_rhs,   cpu_Bx_rhs,   ex, TOL);
    fails += compare_field("By_rhs",   gpu_By_rhs,   cpu_By_rhs,   ex, TOL);
    fails += compare_field("Bz_rhs",   gpu_Bz_rhs,   cpu_Bz_rhs,   ex, TOL);
    fails += compare_field("Kpsi_rhs", gpu_Kpsi_rhs, cpu_Kpsi_rhs, ex, TOL);
    fails += compare_field("Kphi_rhs", gpu_Kphi_rhs, cpu_Kphi_rhs, ex, TOL);
    fails += compare_field("rho",      gpu_rho,      cpu_rho,      ex, TOL);
    fails += compare_field("Sx",       gpu_Sx,       cpu_Sx,       ex, TOL);
    fails += compare_field("Sy",       gpu_Sy,       cpu_Sy,       ex, TOL);
    fails += compare_field("Sz",       gpu_Sz,       cpu_Sz,       ex, TOL);
    fails += compare_field("Sxx",      gpu_Sxx,      cpu_Sxx,      ex, TOL);
    fails += compare_field("Sxy",      gpu_Sxy,      cpu_Sxy,      ex, TOL);
    fails += compare_field("Sxz",      gpu_Sxz,      cpu_Sxz,      ex, TOL);
    fails += compare_field("Syy",      gpu_Syy,      cpu_Syy,      ex, TOL);
    fails += compare_field("Syz",      gpu_Syz,      cpu_Syz,      ex, TOL);
    fails += compare_field("Szz",      gpu_Szz,      cpu_Szz,      ex, TOL);

    // ---- cleanup ----
    delete[] X;    delete[] Y;    delete[] Z;
    delete[] chi;
    delete[] gxx0; delete[] gxy0; delete[] gxz0;
    delete[] gyy0; delete[] gyz0; delete[] gzz0;
    delete[] Lap0;
    delete[] Sfx0; delete[] Sfy0; delete[] Sfz0; delete[] trK0;
    delete[] Ex0;  delete[] Ey0;  delete[] Ez0;
    delete[] Bx0;  delete[] By0;  delete[] Bz0;
    delete[] Kpsi0; delete[] Kphi0;
    delete[] Jx;   delete[] Jy;   delete[] Jz;   delete[] qchar;

    delete[] gpu_Ex_rhs;   delete[] gpu_Ey_rhs;   delete[] gpu_Ez_rhs;
    delete[] gpu_Bx_rhs;   delete[] gpu_By_rhs;   delete[] gpu_Bz_rhs;
    delete[] gpu_Kpsi_rhs; delete[] gpu_Kphi_rhs;
    delete[] gpu_rho;
    delete[] gpu_Sx;  delete[] gpu_Sy;  delete[] gpu_Sz;
    delete[] gpu_Sxx; delete[] gpu_Sxy; delete[] gpu_Sxz;
    delete[] gpu_Syy; delete[] gpu_Syz; delete[] gpu_Szz;

    delete[] cpu_Ex_rhs;   delete[] cpu_Ey_rhs;   delete[] cpu_Ez_rhs;
    delete[] cpu_Bx_rhs;   delete[] cpu_By_rhs;   delete[] cpu_Bz_rhs;
    delete[] cpu_Kpsi_rhs; delete[] cpu_Kphi_rhs;
    delete[] cpu_rho;
    delete[] cpu_Sx;  delete[] cpu_Sy;  delete[] cpu_Sz;
    delete[] cpu_Sxx; delete[] cpu_Sxy; delete[] cpu_Sxz;
    delete[] cpu_Syy; delete[] cpu_Syz; delete[] cpu_Szz;

    CUDA_CHECK(cudaFree(d_X));    CUDA_CHECK(cudaFree(d_Y));    CUDA_CHECK(cudaFree(d_Z));
    CUDA_CHECK(cudaFree(d_chi));  CUDA_CHECK(cudaFree(d_Jx));   CUDA_CHECK(cudaFree(d_Jy));
    CUDA_CHECK(cudaFree(d_Jz));   CUDA_CHECK(cudaFree(d_qchar));
    CUDA_CHECK(cudaFree(d_gxx0)); CUDA_CHECK(cudaFree(d_gxy0)); CUDA_CHECK(cudaFree(d_gxz0));
    CUDA_CHECK(cudaFree(d_gyy0)); CUDA_CHECK(cudaFree(d_gyz0)); CUDA_CHECK(cudaFree(d_gzz0));
    CUDA_CHECK(cudaFree(d_Lap0));
    CUDA_CHECK(cudaFree(d_Sfx0)); CUDA_CHECK(cudaFree(d_Sfy0)); CUDA_CHECK(cudaFree(d_Sfz0));
    CUDA_CHECK(cudaFree(d_trK0));
    CUDA_CHECK(cudaFree(d_Ex0));  CUDA_CHECK(cudaFree(d_Ey0));  CUDA_CHECK(cudaFree(d_Ez0));
    CUDA_CHECK(cudaFree(d_Bx0));  CUDA_CHECK(cudaFree(d_By0));  CUDA_CHECK(cudaFree(d_Bz0));
    CUDA_CHECK(cudaFree(d_Kpsi0)); CUDA_CHECK(cudaFree(d_Kphi0));
    CUDA_CHECK(cudaFree(d_Ex_rhs));   CUDA_CHECK(cudaFree(d_Ey_rhs));
    CUDA_CHECK(cudaFree(d_Ez_rhs));   CUDA_CHECK(cudaFree(d_Bx_rhs));
    CUDA_CHECK(cudaFree(d_By_rhs));   CUDA_CHECK(cudaFree(d_Bz_rhs));
    CUDA_CHECK(cudaFree(d_Kpsi_rhs)); CUDA_CHECK(cudaFree(d_Kphi_rhs));
    CUDA_CHECK(cudaFree(d_rho));
    CUDA_CHECK(cudaFree(d_Sx));   CUDA_CHECK(cudaFree(d_Sy));   CUDA_CHECK(cudaFree(d_Sz));
    CUDA_CHECK(cudaFree(d_Sxx));  CUDA_CHECK(cudaFree(d_Sxy));  CUDA_CHECK(cudaFree(d_Sxz));
    CUDA_CHECK(cudaFree(d_Syy));  CUDA_CHECK(cudaFree(d_Syz));  CUDA_CHECK(cudaFree(d_Szz));

    return fails;
}

// ===========================================================================
// Test 2: EM Symmetry Boundary
// The GPU symmetry BD kernel applies parity reflection to ghost zones.
// There is no CPU Fortran equivalent for this operation, so we verify the
// parity rules directly by comparing ghost-zone values against reflected
// interior values.
//
// Parity rules (from empart_gpu.cu:1200-1202):
//   Ex:   ANTI in x, SYM  in y, SYM  in z
//   Ey:   SYM  in x, ANTI in y, SYM  in z
//   Ez:   SYM  in x, SYM  in y, ANTI in z
//   Bx:   SYM  in x, ANTI in y, ANTI in z
//   By:   ANTI in x, SYM  in y, ANTI in z
//   Bz:   ANTI in x, ANTI in y, SYM  in z
//   Kpsi: SYM  in x, SYM  in y, SYM  in z
//   Kphi: SYM  in x, SYM  in y, SYM  in z
//
// Reflection formula (without Vertex): ri = -i-1 for i<0
// ===========================================================================
static int test_em_symmetry_bd()
{
    printf("[2/4] EM Symmetry BD (apply_symmetry_bd_empart)\n");

    int ex[3]  = {8 + 2*GW, 8 + 2*GW, 8 + 2*GW};
    int pex[3] = {ex[0], ex[1], ex[2]};
    int n = ex[0] * ex[1] * ex[2];

    // ---- allocate and fill host arrays ----
    double *Ex   = new double[n];
    double *Ey   = new double[n];
    double *Ez   = new double[n];
    double *Bx   = new double[n];
    double *By   = new double[n];
    double *Bz   = new double[n];
    double *Kpsi = new double[n];
    double *Kphi = new double[n];

    double dx = 0.1;
    for (int k = 0; k < ex[2]; k++) {
        for (int j = 0; j < ex[1]; j++) {
            for (int i = 0; i < ex[0]; i++) {
                int idx = i + j * ex[0] + k * ex[0] * ex[1];
                double x = (i - GW) * dx;
                double y = (j - GW) * dx;
                double z = (k - GW) * dx;

                Ex[idx]   = sin(y) * cos(z) + 1.0;
                Ey[idx]   = cos(x) * sin(z) + 1.0;
                Ez[idx]   = sin(x) * cos(y) + 1.0;
                Bx[idx]   = cos(y) * sin(z) + 2.0;
                By[idx]   = sin(x) * cos(z) + 2.0;
                Bz[idx]   = cos(x) * sin(y) + 2.0;
                Kpsi[idx] = sin(x) * cos(y) + 3.0;
                Kphi[idx] = cos(x) * sin(y) + 3.0;
            }
        }
    }

    // ---- allocate GPU memory and copy ----
    size_t nb = n * sizeof(double);
    double *d_Ex, *d_Ey, *d_Ez, *d_Bx, *d_By, *d_Bz, *d_Kpsi, *d_Kphi;
    CUDA_CHECK(cudaMalloc(&d_Ex,   nb)); CUDA_CHECK(cudaMalloc(&d_Ey,   nb));
    CUDA_CHECK(cudaMalloc(&d_Ez,   nb)); CUDA_CHECK(cudaMalloc(&d_Bx,   nb));
    CUDA_CHECK(cudaMalloc(&d_By,   nb)); CUDA_CHECK(cudaMalloc(&d_Bz,   nb));
    CUDA_CHECK(cudaMalloc(&d_Kpsi, nb)); CUDA_CHECK(cudaMalloc(&d_Kphi, nb));

    cudaStream_t stream = 0;
    CUDA_CHECK(cudaMemcpy(d_Ex,   Ex,   nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ey,   Ey,   nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ez,   Ez,   nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bx,   Bx,   nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_By,   By,   nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bz,   Bz,   nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Kpsi, Kpsi, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Kphi, Kphi, nb, cudaMemcpyHostToDevice));

    // ---- run GPU symmetry BD ----
    gpu_apply_symmetry_bd_empart_launch(
        stream,
        ex[0], ex[1], ex[2], pex[0], pex[1], pex[2],
        d_Ex, d_Ey, d_Ez,
        d_Bx, d_By, d_Bz,
        d_Kpsi, d_Kphi);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- copy results back ----
    CUDA_CHECK(cudaMemcpy(Ex,   d_Ex,   nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Ey,   d_Ey,   nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Ez,   d_Ez,   nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Bx,   d_Bx,   nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(By,   d_By,   nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Bz,   d_Bz,   nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Kpsi, d_Kpsi, nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Kphi, d_Kphi, nb, cudaMemcpyDeviceToHost));

    // ---- verify parity rules for ghost zones ----
    // Check only the lower-z face (k < GW in padded index) as a representative
    // sample. The kernel applies symmetry to all 6 faces; checking one face
    // provides a strong correctness signal.
    //
    // For each ghost point at logical k<0 (padded k < GW), the reflected
    // source is at logical rk = -k-1 (padded = GW + (-k-1) = GW - k - 1).
    // Skipping the Vertex case (standard in this codebase).
    //
    // The parity factor depends on which dimensions are negative:
    //   fx = (i < GW) ? -1.0 : 1.0,  etc.

    struct {
        const char *name;
        double *data;
        // parity multipliers: x_anti, y_anti, z_anti
        // true = anti-symmetric (flip sign), false = symmetric
        bool x_anti, y_anti, z_anti;
    } fields[] = {
        {"Ex",   Ex,   true,  false, false},
        {"Ey",   Ey,   false, true,  false},
        {"Ez",   Ez,   false, false, true },
        {"Bx",   Bx,   false, true,  true },
        {"By",   By,   true,  false, true },
        {"Bz",   Bz,   true,  true,  false},
        {"Kpsi", Kpsi, false, false, false},
        {"Kphi", Kphi, false, false, false},
    };
    const int nfields = sizeof(fields) / sizeof(fields[0]);

    int fails = 0;
    for (int f = 0; f < nfields; f++) {
        double maxerr = 0.0;
        int checked = 0;

        // Check ghost zone at lower z-face: k < GW, i,j in [GW, ex-GW)
        for (int k = 0; k < GW; k++) {
            int rk_raw = GW - k - 1;  // reflected raw index (Cell: ri=-i-1): padded_source = GW + rk_raw
            for (int j = GW; j < ex[1] - GW; j++) {
                for (int i = GW; i < ex[0] - GW; i++) {
                    int gidx = i + j * ex[0] + k * ex[0] * ex[1];
                    int sidx = i + j * ex[0] + (rk_raw + GW) * ex[0] * ex[1];

                    // Only k is negative (k < GW), so only z_anti matters
                    double factor = fields[f].z_anti ? -1.0 : 1.0;
                    double expected = fields[f].data[sidx] * factor;
                    double diff = fabs(fields[f].data[gidx] - expected);
                    if (diff > maxerr) maxerr = diff;
                    checked++;
                }
            }
        }

        printf("  max|D%-14s|= %#.2e  [%s]  (checked=%d, z-face ghost)\n",
               fields[f].name, maxerr, (maxerr > TOL) ? "FAIL" : "PASS", checked);
        if (maxerr > TOL) fails++;
    }

    // ---- cleanup ----
    delete[] Ex; delete[] Ey; delete[] Ez;
    delete[] Bx; delete[] By; delete[] Bz;
    delete[] Kpsi; delete[] Kphi;
    CUDA_CHECK(cudaFree(d_Ex));   CUDA_CHECK(cudaFree(d_Ey));
    CUDA_CHECK(cudaFree(d_Ez));   CUDA_CHECK(cudaFree(d_Bx));
    CUDA_CHECK(cudaFree(d_By));   CUDA_CHECK(cudaFree(d_Bz));
    CUDA_CHECK(cudaFree(d_Kpsi)); CUDA_CHECK(cudaFree(d_Kphi));

    return fails;
}

// ===========================================================================
// fill_np_test_data — fill arrays needed for NP scalar tests.
// Uses the same analytic functions as fill_test_data, omitting fields
// not needed for NP scalars.
// ===========================================================================
static void fill_np_test_data(int ex[3],
                              double *X, double *Y, double *Z,
                              double *chi,
                              double *gxx0, double *gxy0, double *gxz0,
                              double *gyy0, double *gyz0, double *gzz0,
                              double *Ex0, double *Ey0, double *Ez0,
                              double *Bx0, double *By0, double *Bz0)
{
    double dx = 0.1;
    for (int k = 0; k < ex[2]; k++) {
        for (int j = 0; j < ex[1]; j++) {
            for (int i = 0; i < ex[0]; i++) {
                int idx = i + j * ex[0] + k * ex[0] * ex[1];
                double x = (i - GW) * dx;
                double y = (j - GW) * dx;
                double z = (k - GW) * dx;

                X[idx] = x;
                Y[idx] = y;
                Z[idx] = z;

                chi[idx] = 1.0 + 0.01 * sin(x) * cos(y);

                gxx0[idx] = 0.0;  gxy0[idx] = 0.0;  gxz0[idx] = 0.0;
                gyy0[idx] = 0.0;  gyz0[idx] = 0.0;  gzz0[idx] = 0.0;

                Ex0[idx] = sin(y) * cos(z);
                Ey0[idx] = cos(x) * sin(z);
                Ez0[idx] = sin(x) * cos(y);

                Bx0[idx] = cos(y) * sin(z);
                By0[idx] = sin(x) * cos(z);
                Bz0[idx] = cos(x) * sin(y);
            }
        }
    }
}

// ===========================================================================
// Test 3: NP scalar Phi2 (gpu_getnpem2_launch vs f_getnpem2)
// ===========================================================================
static int test_np_phi2()
{
    printf("[3/4] NP scalar Phi2 (getnpem2)\n");

    int ex[3]  = {8 + 2*GW, 8 + 2*GW, 8 + 2*GW};
    int pex[3] = {ex[0], ex[1], ex[2]};
    int n = ex[0] * ex[1] * ex[2];

    // ---- allocate host arrays ----
    double *X    = new double[n];
    double *Y    = new double[n];
    double *Z    = new double[n];
    double *chi  = new double[n];
    double *gxx0 = new double[n]; double *gxy0 = new double[n]; double *gxz0 = new double[n];
    double *gyy0 = new double[n]; double *gyz0 = new double[n]; double *gzz0 = new double[n];
    double *Ex0  = new double[n]; double *Ey0  = new double[n]; double *Ez0  = new double[n];
    double *Bx0  = new double[n]; double *By0  = new double[n]; double *Bz0  = new double[n];

    fill_np_test_data(ex, X, Y, Z, chi,
                      gxx0, gxy0, gxz0, gyy0, gyz0, gzz0,
                      Ex0, Ey0, Ez0, Bx0, By0, Bz0);

    // ---- allocate GPU memory and copy inputs ----
    size_t nb = n * sizeof(double);
    double *d_X, *d_Y, *d_Z, *d_chi;
    double *d_gxx0, *d_gxy0, *d_gxz0, *d_gyy0, *d_gyz0, *d_gzz0;
    double *d_Ex0, *d_Ey0, *d_Ez0, *d_Bx0, *d_By0, *d_Bz0;
    double *d_Rphi2, *d_Iphi2;

    CUDA_CHECK(cudaMalloc(&d_X,  nb)); CUDA_CHECK(cudaMalloc(&d_Y,  nb));
    CUDA_CHECK(cudaMalloc(&d_Z,  nb)); CUDA_CHECK(cudaMalloc(&d_chi, nb));
    CUDA_CHECK(cudaMalloc(&d_gxx0, nb)); CUDA_CHECK(cudaMalloc(&d_gxy0, nb));
    CUDA_CHECK(cudaMalloc(&d_gxz0, nb)); CUDA_CHECK(cudaMalloc(&d_gyy0, nb));
    CUDA_CHECK(cudaMalloc(&d_gyz0, nb)); CUDA_CHECK(cudaMalloc(&d_gzz0, nb));
    CUDA_CHECK(cudaMalloc(&d_Ex0, nb)); CUDA_CHECK(cudaMalloc(&d_Ey0, nb));
    CUDA_CHECK(cudaMalloc(&d_Ez0, nb)); CUDA_CHECK(cudaMalloc(&d_Bx0, nb));
    CUDA_CHECK(cudaMalloc(&d_By0, nb)); CUDA_CHECK(cudaMalloc(&d_Bz0, nb));
    CUDA_CHECK(cudaMalloc(&d_Rphi2, nb)); CUDA_CHECK(cudaMalloc(&d_Iphi2, nb));

    cudaStream_t stream = 0;
    CUDA_CHECK(cudaMemcpy(d_X,    X,    nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Y,    Y,    nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Z,    Z,    nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_chi,  chi,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gxx0, gxx0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gxy0, gxy0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gxz0, gxz0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gyy0, gyy0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gyz0, gyz0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gzz0, gzz0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ex0,  Ex0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ey0,  Ey0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ez0,  Ez0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bx0,  Bx0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_By0,  By0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bz0,  Bz0,  nb, cudaMemcpyHostToDevice));

    // ---- run GPU kernel ----
    // GPU parameter order (from getnpem2.h):
    //   stream, ex, pex, X,Y,Z, chi,
    //   gxx,gxy,gxz,gyy,gyz,gzz,
    //   Ex,Ey,Ez,Bx,By,Bz,
    //   Rphi2, Iphi2, symmetry
    gpu_getnpem2_launch(
        stream, ex, pex,
        d_X, d_Y, d_Z, d_chi,
        d_gxx0, d_gxy0, d_gxz0, d_gyy0, d_gyz0, d_gzz0,
        d_Ex0, d_Ey0, d_Ez0, d_Bx0, d_By0, d_Bz0,
        d_Rphi2, d_Iphi2,
        0 /*symmetry*/);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- copy GPU outputs back ----
    double *gpu_Rphi2 = new double[n];
    double *gpu_Iphi2 = new double[n];
    CUDA_CHECK(cudaMemcpy(gpu_Rphi2, d_Rphi2, nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Iphi2, d_Iphi2, nb, cudaMemcpyDeviceToHost));

    // ---- run CPU Fortran function ----
    // CPU parameter order (from getnpem2.h / bssnEM_class.C:1884-1891):
    //   ex, X,Y,Z, chi, gxx,gxy,gxz,gyy,gyz,gzz,
    //   Ex,Ey,Ez,Bx,By,Bz,
    //   Rphi2, Iphi2, symmetry (reference)
    double *cpu_Rphi2 = new double[n];
    double *cpu_Iphi2 = new double[n];
    int sym_ref = 0;

    f_getnpem2(ex, X, Y, Z,
               chi,
               gxx0, gxy0, gxz0, gyy0, gyz0, gzz0,
               Ex0, Ey0, Ez0, Bx0, By0, Bz0,
               cpu_Rphi2, cpu_Iphi2,
               sym_ref);

    // ---- compare (interior only) ----
    int fails = 0;
    fails += compare_field("Rphi2", gpu_Rphi2, cpu_Rphi2, ex, TOL);
    fails += compare_field("Iphi2", gpu_Iphi2, cpu_Iphi2, ex, TOL);

    // ---- cleanup ----
    delete[] X; delete[] Y; delete[] Z; delete[] chi;
    delete[] gxx0; delete[] gxy0; delete[] gxz0;
    delete[] gyy0; delete[] gyz0; delete[] gzz0;
    delete[] Ex0;  delete[] Ey0;  delete[] Ez0;
    delete[] Bx0;  delete[] By0;  delete[] Bz0;
    delete[] gpu_Rphi2; delete[] gpu_Iphi2;
    delete[] cpu_Rphi2; delete[] cpu_Iphi2;

    CUDA_CHECK(cudaFree(d_X));  CUDA_CHECK(cudaFree(d_Y));  CUDA_CHECK(cudaFree(d_Z));
    CUDA_CHECK(cudaFree(d_chi));
    CUDA_CHECK(cudaFree(d_gxx0)); CUDA_CHECK(cudaFree(d_gxy0)); CUDA_CHECK(cudaFree(d_gxz0));
    CUDA_CHECK(cudaFree(d_gyy0)); CUDA_CHECK(cudaFree(d_gyz0)); CUDA_CHECK(cudaFree(d_gzz0));
    CUDA_CHECK(cudaFree(d_Ex0)); CUDA_CHECK(cudaFree(d_Ey0)); CUDA_CHECK(cudaFree(d_Ez0));
    CUDA_CHECK(cudaFree(d_Bx0)); CUDA_CHECK(cudaFree(d_By0)); CUDA_CHECK(cudaFree(d_Bz0));
    CUDA_CHECK(cudaFree(d_Rphi2)); CUDA_CHECK(cudaFree(d_Iphi2));

    return fails;
}

// ===========================================================================
// Test 4: NP scalar Phi1 (gpu_getnpem1_launch vs f_getnpem1)
// ===========================================================================
static int test_np_phi1()
{
    printf("[4/4] NP scalar Phi1 (getnpem1)\n");

    int ex[3]  = {8 + 2*GW, 8 + 2*GW, 8 + 2*GW};
    int pex[3] = {ex[0], ex[1], ex[2]};
    int n = ex[0] * ex[1] * ex[2];

    // ---- allocate host arrays ----
    double *X    = new double[n];
    double *Y    = new double[n];
    double *Z    = new double[n];
    double *chi  = new double[n];
    double *gxx0 = new double[n]; double *gxy0 = new double[n]; double *gxz0 = new double[n];
    double *gyy0 = new double[n]; double *gyz0 = new double[n]; double *gzz0 = new double[n];
    double *Ex0  = new double[n]; double *Ey0  = new double[n]; double *Ez0  = new double[n];
    double *Bx0  = new double[n]; double *By0  = new double[n]; double *Bz0  = new double[n];

    fill_np_test_data(ex, X, Y, Z, chi,
                      gxx0, gxy0, gxz0, gyy0, gyz0, gzz0,
                      Ex0, Ey0, Ez0, Bx0, By0, Bz0);

    // ---- allocate GPU memory and copy inputs ----
    size_t nb = n * sizeof(double);
    double *d_X, *d_Y, *d_Z, *d_chi;
    double *d_gxx0, *d_gxy0, *d_gxz0, *d_gyy0, *d_gyz0, *d_gzz0;
    double *d_Ex0, *d_Ey0, *d_Ez0, *d_Bx0, *d_By0, *d_Bz0;
    double *d_Rphi1, *d_Iphi1;

    CUDA_CHECK(cudaMalloc(&d_X,  nb)); CUDA_CHECK(cudaMalloc(&d_Y,  nb));
    CUDA_CHECK(cudaMalloc(&d_Z,  nb)); CUDA_CHECK(cudaMalloc(&d_chi, nb));
    CUDA_CHECK(cudaMalloc(&d_gxx0, nb)); CUDA_CHECK(cudaMalloc(&d_gxy0, nb));
    CUDA_CHECK(cudaMalloc(&d_gxz0, nb)); CUDA_CHECK(cudaMalloc(&d_gyy0, nb));
    CUDA_CHECK(cudaMalloc(&d_gyz0, nb)); CUDA_CHECK(cudaMalloc(&d_gzz0, nb));
    CUDA_CHECK(cudaMalloc(&d_Ex0, nb)); CUDA_CHECK(cudaMalloc(&d_Ey0, nb));
    CUDA_CHECK(cudaMalloc(&d_Ez0, nb)); CUDA_CHECK(cudaMalloc(&d_Bx0, nb));
    CUDA_CHECK(cudaMalloc(&d_By0, nb)); CUDA_CHECK(cudaMalloc(&d_Bz0, nb));
    CUDA_CHECK(cudaMalloc(&d_Rphi1, nb)); CUDA_CHECK(cudaMalloc(&d_Iphi1, nb));

    cudaStream_t stream = 0;
    CUDA_CHECK(cudaMemcpy(d_X,    X,    nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Y,    Y,    nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Z,    Z,    nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_chi,  chi,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gxx0, gxx0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gxy0, gxy0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gxz0, gxz0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gyy0, gyy0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gyz0, gyz0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gzz0, gzz0, nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ex0,  Ex0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ey0,  Ey0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ez0,  Ez0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bx0,  Bx0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_By0,  By0,  nb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bz0,  Bz0,  nb, cudaMemcpyHostToDevice));

    // ---- run GPU kernel ----
    gpu_getnpem1_launch(
        stream, ex, pex,
        d_X, d_Y, d_Z, d_chi,
        d_gxx0, d_gxy0, d_gxz0, d_gyy0, d_gyz0, d_gzz0,
        d_Ex0, d_Ey0, d_Ez0, d_Bx0, d_By0, d_Bz0,
        d_Rphi1, d_Iphi1,
        0 /*symmetry*/);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- copy GPU outputs back ----
    double *gpu_Rphi1 = new double[n];
    double *gpu_Iphi1 = new double[n];
    CUDA_CHECK(cudaMemcpy(gpu_Rphi1, d_Rphi1, nb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_Iphi1, d_Iphi1, nb, cudaMemcpyDeviceToHost));

    // ---- run CPU Fortran function ----
    double *cpu_Rphi1 = new double[n];
    double *cpu_Iphi1 = new double[n];
    int sym_ref = 0;

    f_getnpem1(ex, X, Y, Z,
               chi,
               gxx0, gxy0, gxz0, gyy0, gyz0, gzz0,
               Ex0, Ey0, Ez0, Bx0, By0, Bz0,
               cpu_Rphi1, cpu_Iphi1,
               sym_ref);

    // ---- compare (interior only) ----
    int fails = 0;
    fails += compare_field("Rphi1", gpu_Rphi1, cpu_Rphi1, ex, TOL);
    fails += compare_field("Iphi1", gpu_Iphi1, cpu_Iphi1, ex, TOL);

    // ---- cleanup ----
    delete[] X; delete[] Y; delete[] Z; delete[] chi;
    delete[] gxx0; delete[] gxy0; delete[] gxz0;
    delete[] gyy0; delete[] gyz0; delete[] gzz0;
    delete[] Ex0;  delete[] Ey0;  delete[] Ez0;
    delete[] Bx0;  delete[] By0;  delete[] Bz0;
    delete[] gpu_Rphi1; delete[] gpu_Iphi1;
    delete[] cpu_Rphi1; delete[] cpu_Iphi1;

    CUDA_CHECK(cudaFree(d_X));  CUDA_CHECK(cudaFree(d_Y));  CUDA_CHECK(cudaFree(d_Z));
    CUDA_CHECK(cudaFree(d_chi));
    CUDA_CHECK(cudaFree(d_gxx0)); CUDA_CHECK(cudaFree(d_gxy0)); CUDA_CHECK(cudaFree(d_gxz0));
    CUDA_CHECK(cudaFree(d_gyy0)); CUDA_CHECK(cudaFree(d_gyz0)); CUDA_CHECK(cudaFree(d_gzz0));
    CUDA_CHECK(cudaFree(d_Ex0)); CUDA_CHECK(cudaFree(d_Ey0)); CUDA_CHECK(cudaFree(d_Ez0));
    CUDA_CHECK(cudaFree(d_Bx0)); CUDA_CHECK(cudaFree(d_By0)); CUDA_CHECK(cudaFree(d_Bz0));
    CUDA_CHECK(cudaFree(d_Rphi1)); CUDA_CHECK(cudaFree(d_Iphi1));

    return fails;
}

// ===========================================================================
// main
// ===========================================================================
int main()
{
    int ex[3] = {8 + 2*GW, 8 + 2*GW, 8 + 2*GW};
    int interior_size = (ex[0] - 2*GW) * (ex[1] - 2*GW) * (ex[2] - 2*GW);

    printf("=== EM GPU Kernel Accuracy Test ===\n");
    printf("Grid: %dx%dx%d, interior: %dx%dx%d, GW=%d, tol=%.0e\n\n",
           ex[0], ex[1], ex[2],
           ex[0]-2*GW, ex[1]-2*GW, ex[2]-2*GW,
           GW, TOL);

    int total_fails = 0;
    total_fails += test_em_rhs();
    printf("\n");
    total_fails += test_em_symmetry_bd();
    printf("\n");
    total_fails += test_np_phi2();
    printf("\n");
    total_fails += test_np_phi1();
    printf("\n");

    if (total_fails == 0) {
        printf("RESULT: ALL PASS (tolerance=%.0e)\n", TOL);
    } else {
        printf("RESULT: %d FAILURES (tolerance=%.0e)\n", total_fails, TOL);
    }

    return (total_fails == 0) ? 0 : 1;
}
