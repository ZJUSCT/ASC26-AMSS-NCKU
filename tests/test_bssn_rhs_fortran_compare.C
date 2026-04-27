// test_bssn_rhs_fortran_compare.C
// Compares GPU BSSN RHS pipeline (4 kernels) against Fortran reference.
// Both compute the same BSSN evolution equations on identical physical data.
// Agreement expected to ~1e-10 or better for interior points.

#include <cuda_runtime.h>
#include "bssn_rhs.h"
#include "macrodef.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ----------------------------------------------------------------
// fortran3 convention: lowercase with trailing underscore
// The header bssn_rhs.h already #defines f_compute_rhs_bssn to
// compute_rhs_bssn_ when fortran3 is active, so we use the macro.
// ----------------------------------------------------------------

// setpbh is defined in transpbh.C which will be linked into the test.
extern void setpbh(int iBHN, double **iPBH, double *iMass, int rBHN);

// ----------------------------------------------------------------
// Constants
// ----------------------------------------------------------------
static const int GW      = ghost_width;   // 3 for 4th-order stencils
static const int NX      = 12;
static const int NY      = 12;
static const int NZ      = 12;
static const int PNX     = 16;            // padded, multiple of 8, >= NX+2*GW
static const int PNY     = 16;
static const int PNZ     = 16;
static const double DX   = 0.1;
static const double PERT = 0.01;          // eps perturbation amplitude

// Number of RHS output fields we compare
static const int NCOMPARE = 24;

// ----------------------------------------------------------------
// Indexing macros
// ----------------------------------------------------------------
// Fortran-style 1-indexed, column-major, exact-size array
#define IDX3_F(i, j, k) ((i-1) + NX * ((j-1) + NY * (k-1)))

// GPU-style 0-indexed, column-major, padded array
#define IDX3_GPU(i, j, k) ((i) + PNX * ((j) + PNY * (k)))

// ----------------------------------------------------------------
// Helper: analytic initial data generator
// Produces small perturbations of flat space for all BSSN fields.
// Physical coordinates: x = (i - ex/2) * dx
//   Fortran: i in [1..NX]    ->  x = (i-1 - NX/2) * DX
//   GPU:     i in [0..PNX-1] ->  x = (i   - NX/2) * DX
// ----------------------------------------------------------------

// Compute physical x-coordinate from a Fortran 1-indexed position
static inline double phys_x_f(int i) { return (i - 1 - NX / 2.0) * DX; }
static inline double phys_y_f(int j) { return (j - 1 - NY / 2.0) * DX; }
static inline double phys_z_f(int k) { return (k - 1 - NZ / 2.0) * DX; }

// Compute physical x-coordinate from a GPU 0-indexed position
static inline double phys_x_g(int i) { return (i - NX / 2.0) * DX; }
static inline double phys_y_g(int j) { return (j - NY / 2.0) * DX; }
static inline double phys_z_g(int k) { return (k - NZ / 2.0) * DX; }

// ----------------------------------------------------------------
// Field-initialization routines
// Note: The GPU stores dxx = gxx_conformal - 1.0 (perturbation from flat).
//       The Fortran receives dxx which it internally adds 1 to.
//       Both systems use the same representation: dxx = gxx - delta_xx.
// ----------------------------------------------------------------

static void init_field_chi(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double x = phys_x_f(i), y = phys_y_f(j), z = phys_z_f(k);
        double val = PERT * sin(x) * cos(y) * exp(-z * z);
        f_f[IDX3_F(i, j, k)] = val;
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double x = phys_x_g(i), y = phys_y_g(j), z = phys_z_g(k);
        double val = PERT * sin(x) * cos(y) * exp(-z * z);
        f_g[IDX3_GPU(i, j, k)] = val;
    }
}

static void init_field_trK(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double x = phys_x_f(i), y = phys_y_f(j), z = phys_z_f(k);
        f_f[IDX3_F(i, j, k)] = PERT * cos(x) * sin(y) * exp(-z * z);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double x = phys_x_g(i), y = phys_y_g(j), z = phys_z_g(k);
        f_g[IDX3_GPU(i, j, k)] = PERT * cos(x) * sin(y) * exp(-z * z);
    }
}

// Conformal metric perturbation fields: dxx, dyy, dzz (diagonal, = gij-1)
static void init_field_dxx(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double x = phys_x_f(i), y = phys_y_f(j);
        f_f[IDX3_F(i, j, k)] = PERT * sin(x + y);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double x = phys_x_g(i), y = phys_y_g(j);
        f_g[IDX3_GPU(i, j, k)] = PERT * sin(x + y);
    }
}

static void init_field_dyy(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double y = phys_y_f(j), z = phys_z_f(k);
        f_f[IDX3_F(i, j, k)] = PERT * cos(y + z);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double y = phys_y_g(j), z = phys_z_g(k);
        f_g[IDX3_GPU(i, j, k)] = PERT * cos(y + z);
    }
}

static void init_field_dzz(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double z = phys_z_f(k), x = phys_x_f(i);
        f_f[IDX3_F(i, j, k)] = PERT * sin(z + x);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double z = phys_z_g(k), x = phys_x_g(i);
        f_g[IDX3_GPU(i, j, k)] = PERT * sin(z + x);
    }
}

// Off-diagonal conformal metric: gxy, gxz, gyz (these are the actual off-diag values)
static void init_field_gxy(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double x = phys_x_f(i), y = phys_y_f(j);
        f_f[IDX3_F(i, j, k)] = PERT * 0.1 * sin(x * y);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double x = phys_x_g(i), y = phys_y_g(j);
        f_g[IDX3_GPU(i, j, k)] = PERT * 0.1 * sin(x * y);
    }
}

static void init_field_gxz(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double x = phys_x_f(i), z = phys_z_f(k);
        f_f[IDX3_F(i, j, k)] = PERT * 0.1 * cos(x * z);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double x = phys_x_g(i), z = phys_z_g(k);
        f_g[IDX3_GPU(i, j, k)] = PERT * 0.1 * cos(x * z);
    }
}

static void init_field_gyz(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double y = phys_y_f(j), z = phys_z_f(k);
        f_f[IDX3_F(i, j, k)] = PERT * 0.1 * sin(y * z);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double y = phys_y_g(j), z = phys_z_g(k);
        f_g[IDX3_GPU(i, j, k)] = PERT * 0.1 * sin(y * z);
    }
}

// Traceless extrinsic curvature: Aij
static void init_field_Axx(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double x = phys_x_f(i);
        f_f[IDX3_F(i, j, k)] = PERT * sin(x);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double x = phys_x_g(i);
        f_g[IDX3_GPU(i, j, k)] = PERT * sin(x);
    }
}

static void init_field_Ayy(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double y = phys_y_f(j);
        f_f[IDX3_F(i, j, k)] = PERT * cos(y);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double y = phys_y_g(j);
        f_g[IDX3_GPU(i, j, k)] = PERT * cos(y);
    }
}

static void init_field_Azz(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double z = phys_z_f(k);
        f_f[IDX3_F(i, j, k)] = PERT * sin(z);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double z = phys_z_g(k);
        f_g[IDX3_GPU(i, j, k)] = PERT * sin(z);
    }
}

static void init_field_Axy(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double x = phys_x_f(i), y = phys_y_f(j);
        f_f[IDX3_F(i, j, k)] = PERT * cos(x) * sin(y);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double x = phys_x_g(i), y = phys_y_g(j);
        f_g[IDX3_GPU(i, j, k)] = PERT * cos(x) * sin(y);
    }
}

static void init_field_Axz(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double x = phys_x_f(i), z = phys_z_f(k);
        f_f[IDX3_F(i, j, k)] = PERT * sin(x) * cos(z);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double x = phys_x_g(i), z = phys_z_g(k);
        f_g[IDX3_GPU(i, j, k)] = PERT * sin(x) * cos(z);
    }
}

static void init_field_Ayz(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double y = phys_y_f(j), z = phys_z_f(k);
        f_f[IDX3_F(i, j, k)] = PERT * cos(y) * sin(z);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double y = phys_y_g(j), z = phys_z_g(k);
        f_g[IDX3_GPU(i, j, k)] = PERT * cos(y) * sin(z);
    }
}

// Conformal connection functions: Gam_i
static void init_field_Gamx(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double x = phys_x_f(i);
        f_f[IDX3_F(i, j, k)] = PERT * x;
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double x = phys_x_g(i);
        f_g[IDX3_GPU(i, j, k)] = PERT * x;
    }
}

static void init_field_Gamy(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double y = phys_y_f(j);
        f_f[IDX3_F(i, j, k)] = PERT * y;
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double y = phys_y_g(j);
        f_g[IDX3_GPU(i, j, k)] = PERT * y;
    }
}

static void init_field_Gamz(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double z = phys_z_f(k);
        f_f[IDX3_F(i, j, k)] = PERT * z;
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double z = phys_z_g(k);
        f_g[IDX3_GPU(i, j, k)] = PERT * z;
    }
}

// Lapse perturbation: Lap (stored as alpha-1 internally, like dxx)
// The Fortran stores Lap and computes alpn1 = Lap + 1.
// The GPU kernel reads Lap and adds 1.
static void init_field_Lap(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double x = phys_x_f(i);
        f_f[IDX3_F(i, j, k)] = PERT * cos(x);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double x = phys_x_g(i);
        f_g[IDX3_GPU(i, j, k)] = PERT * cos(x);
    }
}

// Shift vectors: betax, betay, betaz
static void init_field_betax(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double x = phys_x_f(i), y = phys_y_f(j);
        f_f[IDX3_F(i, j, k)] = PERT * sin(x) * cos(y);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double x = phys_x_g(i), y = phys_y_g(j);
        f_g[IDX3_GPU(i, j, k)] = PERT * sin(x) * cos(y);
    }
}

static void init_field_betay(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double y = phys_y_f(j), z = phys_z_f(k);
        f_f[IDX3_F(i, j, k)] = PERT * cos(y) * sin(z);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double y = phys_y_g(j), z = phys_z_g(k);
        f_g[IDX3_GPU(i, j, k)] = PERT * cos(y) * sin(z);
    }
}

static void init_field_betaz(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double z = phys_z_f(k), x = phys_x_f(i);
        f_f[IDX3_F(i, j, k)] = PERT * sin(z) * cos(x);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double z = phys_z_g(k), x = phys_x_g(i);
        f_g[IDX3_GPU(i, j, k)] = PERT * sin(z) * cos(x);
    }
}

// Shift velocity: dtSfx, dtSfy, dtSfz
static void init_field_dtSfx(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double x = phys_x_f(i);
        f_f[IDX3_F(i, j, k)] = PERT * 0.5 * sin(x);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double x = phys_x_g(i);
        f_g[IDX3_GPU(i, j, k)] = PERT * 0.5 * sin(x);
    }
}

static void init_field_dtSfy(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double y = phys_y_f(j);
        f_f[IDX3_F(i, j, k)] = PERT * 0.5 * cos(y);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double y = phys_y_g(j);
        f_g[IDX3_GPU(i, j, k)] = PERT * 0.5 * cos(y);
    }
}

static void init_field_dtSfz(double *f_f, double *f_g) {
    for (int k = 1; k <= NZ; k++)
    for (int j = 1; j <= NY; j++)
    for (int i = 1; i <= NX; i++) {
        double z = phys_z_f(k);
        f_f[IDX3_F(i, j, k)] = PERT * 0.5 * sin(z);
    }
    for (int k = 0; k < PNZ; k++)
    for (int j = 0; j < PNY; j++)
    for (int i = 0; i < PNX; i++) {
        double z = phys_z_g(k);
        f_g[IDX3_GPU(i, j, k)] = PERT * 0.5 * sin(z);
    }
}

// Zero-fill helper (used for matter sources and output arrays)
static void zero_array(double *f_f, int n_f, double *f_g, int n_g) {
    memset(f_f, 0, n_f * sizeof(double));
    memset(f_g, 0, n_g * sizeof(double));
}

// Coordinate arrays (1D): Fortran uses size ex[0], GPU uses size pex[0]
static void init_coords(double *Xf, double *Yf, double *Zf,
                        double *Xg, double *Yg, double *Zg) {
    for (int i = 0; i < NX; i++)
        Xf[i] = phys_x_f(i + 1);   // Fortran 1-indexed
    for (int j = 0; j < NY; j++)
        Yf[j] = phys_y_f(j + 1);
    for (int k = 0; k < NZ; k++)
        Zf[k] = phys_z_f(k + 1);

    for (int i = 0; i < PNX; i++)
        Xg[i] = phys_x_g(i);       // GPU 0-indexed
    for (int j = 0; j < PNY; j++)
        Yg[j] = phys_y_g(j);
    for (int k = 0; k < PNZ; k++)
        Zg[k] = phys_z_g(k);
}

// ----------------------------------------------------------------
// Comparison helper
// Compares interior points, skipping ghost_width boundary layers.
// For Fortran: interior is i in [GW+1 .. NX-GW], same for j,k
// For GPU:     interior is i in [GW   .. NX-1-GW], same for j,k
// The physical points match because Fortran i <-> GPU (i-1).
// Returns max absolute error.
// ----------------------------------------------------------------
struct FieldError {
    const char *name;
    double max_err;
};

static double compare_interior(const double *fortran_arr,
                               const double *gpu_arr,
                               int gw) {
    double max_err = 0.0;
    for (int k = gw; k < NZ - gw; k++)
    for (int j = gw; j < NY - gw; j++)
    for (int i = gw; i < NX - gw; i++) {
        // Fortran index: (i+1, j+1, k+1) in 1-based
        int fi = (i) + NX * ((j) + NY * (k));
        // GPU index: (i, j, k) in 0-based padded
        int gi = i + PNX * (j + PNY * k);
        double err = fabs(fortran_arr[fi] - gpu_arr[gi]);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

// ----------------------------------------------------------------
// Macro: allocate a Fortran-sized and GPU-padded host array pair
// ----------------------------------------------------------------
#define ALLOC_PAIR(name)                                \
    double *name##_f = (double*)calloc(fsize, sizeof(double));  \
    double *name##_g = (double*)calloc(gsize, sizeof(double));  \
    double *d_##name = NULL;

#define CUDA_ALLOC(name)                                \
    cudaMalloc(&d_##name, gsize * sizeof(double));

#define CUDA_H2D(name)                                  \
    cudaMemcpy(d_##name, name##_g, gsize * sizeof(double), cudaMemcpyHostToDevice);

#define CUDA_D2H(name)                                  \
    cudaMemcpy(name##_g, d_##name, gsize * sizeof(double), cudaMemcpyDeviceToHost);

#define CUDA_FREE(name) cudaFree(d_##name);

#define FREE_PAIR(name) free(name##_f); free(name##_g);

// ----------------------------------------------------------------
// Main test driver
// ----------------------------------------------------------------
int main() {
    // Initialize BH data: two black holes for GAUGE 6/7 compatibility
    // The Fortran GAUGE 6/7 requires BHN==2 (uses uninitialized reta otherwise)
    double bh_mass[2] = {1.0, 1.5};
    double *bh_pos[2];
    double bh_p0[3] = {0.2, 0.1, 0.0};
    double bh_p1[3] = {-0.2, -0.1, 0.0};
    bh_pos[0] = bh_p0;
    bh_pos[1] = bh_p1;
    setpbh(2, bh_pos, bh_mass, 2);

    // Array sizes
    const int fsize = NX * NY * NZ;
    const int gsize = PNX * PNY * PNZ;

    printf("=== BSSN RHS Fortran-GPU Comparison Test ===\n");
    printf("GAUGE=%d, ghost_width=%d\n", GAUGE, ghost_width);
    printf("Grid: ex={%d,%d,%d}, pex={%d,%d,%d}\n\n",
           NX, NY, NZ, PNX, PNY, PNZ);

    // ---- Allocate coordinate arrays ----
    double *Xf = (double*)malloc(NX * sizeof(double));
    double *Yf = (double*)malloc(NY * sizeof(double));
    double *Zf = (double*)malloc(NZ * sizeof(double));
    double *Xg_host = (double*)malloc(PNX * sizeof(double));
    double *Yg_host = (double*)malloc(PNY * sizeof(double));
    double *Zg_host = (double*)malloc(PNZ * sizeof(double));

    init_coords(Xf, Yf, Zf, Xg_host, Yg_host, Zg_host);

    // GPU device coordinate arrays (1D)
    double *d_X, *d_Y, *d_Z;
    cudaMalloc(&d_X, PNX * sizeof(double));
    cudaMalloc(&d_Y, PNY * sizeof(double));
    cudaMalloc(&d_Z, PNZ * sizeof(double));
    cudaMemcpy(d_X, Xg_host, PNX * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Y, Yg_host, PNY * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Z, Zg_host, PNZ * sizeof(double), cudaMemcpyHostToDevice);

    // ---- Allocate all BSSN input fields ----
    ALLOC_PAIR(chi);      ALLOC_PAIR(trK);
    ALLOC_PAIR(dxx);      ALLOC_PAIR(gxy);      ALLOC_PAIR(gxz);
    ALLOC_PAIR(dyy);      ALLOC_PAIR(gyz);      ALLOC_PAIR(dzz);
    ALLOC_PAIR(Axx);      ALLOC_PAIR(Axy);      ALLOC_PAIR(Axz);
    ALLOC_PAIR(Ayy);      ALLOC_PAIR(Ayz);      ALLOC_PAIR(Azz);
    ALLOC_PAIR(Gamx);     ALLOC_PAIR(Gamy);     ALLOC_PAIR(Gamz);
    ALLOC_PAIR(Lap);
    ALLOC_PAIR(betax);    ALLOC_PAIR(betay);    ALLOC_PAIR(betaz);
    ALLOC_PAIR(dtSfx);    ALLOC_PAIR(dtSfy);    ALLOC_PAIR(dtSfz);

    // ---- Allocate output RHS arrays ----
    ALLOC_PAIR(chi_rhs);  ALLOC_PAIR(trK_rhs);
    ALLOC_PAIR(gxx_rhs);  ALLOC_PAIR(gxy_rhs);  ALLOC_PAIR(gxz_rhs);
    ALLOC_PAIR(gyy_rhs);  ALLOC_PAIR(gyz_rhs);  ALLOC_PAIR(gzz_rhs);
    ALLOC_PAIR(Axx_rhs);  ALLOC_PAIR(Axy_rhs);  ALLOC_PAIR(Axz_rhs);
    ALLOC_PAIR(Ayy_rhs);  ALLOC_PAIR(Ayz_rhs);  ALLOC_PAIR(Azz_rhs);
    ALLOC_PAIR(Gamx_rhs); ALLOC_PAIR(Gamy_rhs); ALLOC_PAIR(Gamz_rhs);
    ALLOC_PAIR(Lap_rhs);
    ALLOC_PAIR(betax_rhs); ALLOC_PAIR(betay_rhs); ALLOC_PAIR(betaz_rhs);
    ALLOC_PAIR(dtSfx_rhs); ALLOC_PAIR(dtSfy_rhs); ALLOC_PAIR(dtSfz_rhs);

    // ---- Allocate matter source arrays (all zero for vacuum) ----
    ALLOC_PAIR(rho);  ALLOC_PAIR(Sx);   ALLOC_PAIR(Sy);   ALLOC_PAIR(Sz);
    ALLOC_PAIR(Sxx);  ALLOC_PAIR(Sxy);  ALLOC_PAIR(Sxz);
    ALLOC_PAIR(Syy);  ALLOC_PAIR(Syz);  ALLOC_PAIR(Szz);

    // ---- Allocate scratch output arrays (Christoffel, Ricci, constraints) ----
    // These are computed by both sides but not compared in this test.
    ALLOC_PAIR(Gamxxx); ALLOC_PAIR(Gamxxy); ALLOC_PAIR(Gamxxz);
    ALLOC_PAIR(Gamxyy); ALLOC_PAIR(Gamxyz); ALLOC_PAIR(Gamxzz);
    ALLOC_PAIR(Gamyxx); ALLOC_PAIR(Gamyxy); ALLOC_PAIR(Gamyxz);
    ALLOC_PAIR(Gamyyy); ALLOC_PAIR(Gamyyz); ALLOC_PAIR(Gamyzz);
    ALLOC_PAIR(Gamzxx); ALLOC_PAIR(Gamzxy); ALLOC_PAIR(Gamzxz);
    ALLOC_PAIR(Gamzyy); ALLOC_PAIR(Gamzyz); ALLOC_PAIR(Gamzzz);

    ALLOC_PAIR(Rxx); ALLOC_PAIR(Rxy); ALLOC_PAIR(Rxz);
    ALLOC_PAIR(Ryy); ALLOC_PAIR(Ryz); ALLOC_PAIR(Rzz);

    ALLOC_PAIR(ham_Res); ALLOC_PAIR(movx_Res); ALLOC_PAIR(movy_Res);
    ALLOC_PAIR(movz_Res);
    ALLOC_PAIR(Gmx_Res); ALLOC_PAIR(Gmy_Res); ALLOC_PAIR(Gmz_Res);

    // ---- Initialize input fields with analytic perturbations ----
    init_field_chi(chi_f, chi_g);
    init_field_trK(trK_f, trK_g);
    init_field_dxx(dxx_f, dxx_g);
    init_field_dyy(dyy_f, dyy_g);
    init_field_dzz(dzz_f, dzz_g);
    init_field_gxy(gxy_f, gxy_g);
    init_field_gxz(gxz_f, gxz_g);
    init_field_gyz(gyz_f, gyz_g);
    init_field_Axx(Axx_f, Axx_g);
    init_field_Ayy(Ayy_f, Ayy_g);
    init_field_Azz(Azz_f, Azz_g);
    init_field_Axy(Axy_f, Axy_g);
    init_field_Axz(Axz_f, Axz_g);
    init_field_Ayz(Ayz_f, Ayz_g);
    init_field_Gamx(Gamx_f, Gamx_g);
    init_field_Gamy(Gamy_f, Gamy_g);
    init_field_Gamz(Gamz_f, Gamz_g);
    init_field_Lap(Lap_f, Lap_g);
    init_field_betax(betax_f, betax_g);
    init_field_betay(betay_f, betay_g);
    init_field_betaz(betaz_f, betaz_g);
    init_field_dtSfx(dtSfx_f, dtSfx_g);
    init_field_dtSfy(dtSfy_f, dtSfy_g);
    init_field_dtSfz(dtSfz_f, dtSfz_g);

    // Matter sources: all zero (vacuum)
    zero_array(rho_f, fsize, rho_g, gsize);
    zero_array(Sx_f, fsize, Sx_g, gsize);
    zero_array(Sy_f, fsize, Sy_g, gsize);
    zero_array(Sz_f, fsize, Sz_g, gsize);
    zero_array(Sxx_f, fsize, Sxx_g, gsize);
    zero_array(Sxy_f, fsize, Sxy_g, gsize);
    zero_array(Sxz_f, fsize, Sxz_g, gsize);
    zero_array(Syy_f, fsize, Syy_g, gsize);
    zero_array(Syz_f, fsize, Syz_g, gsize);
    zero_array(Szz_f, fsize, Szz_g, gsize);

    // ---- Allocate GPU device arrays for all fields ----
    // Input fields
    CUDA_ALLOC(chi);  CUDA_ALLOC(trK);
    CUDA_ALLOC(dxx);  CUDA_ALLOC(gxy);  CUDA_ALLOC(gxz);
    CUDA_ALLOC(dyy);  CUDA_ALLOC(gyz);  CUDA_ALLOC(dzz);
    CUDA_ALLOC(Axx);  CUDA_ALLOC(Axy);  CUDA_ALLOC(Axz);
    CUDA_ALLOC(Ayy);  CUDA_ALLOC(Ayz);  CUDA_ALLOC(Azz);
    CUDA_ALLOC(Gamx); CUDA_ALLOC(Gamy); CUDA_ALLOC(Gamz);
    CUDA_ALLOC(Lap);
    CUDA_ALLOC(betax); CUDA_ALLOC(betay); CUDA_ALLOC(betaz);
    CUDA_ALLOC(dtSfx); CUDA_ALLOC(dtSfy); CUDA_ALLOC(dtSfz);

    // Output RHS
    CUDA_ALLOC(chi_rhs);  CUDA_ALLOC(trK_rhs);
    CUDA_ALLOC(gxx_rhs);  CUDA_ALLOC(gxy_rhs);  CUDA_ALLOC(gxz_rhs);
    CUDA_ALLOC(gyy_rhs);  CUDA_ALLOC(gyz_rhs);  CUDA_ALLOC(gzz_rhs);
    CUDA_ALLOC(Axx_rhs);  CUDA_ALLOC(Axy_rhs);  CUDA_ALLOC(Axz_rhs);
    CUDA_ALLOC(Ayy_rhs);  CUDA_ALLOC(Ayz_rhs);  CUDA_ALLOC(Azz_rhs);
    CUDA_ALLOC(Gamx_rhs); CUDA_ALLOC(Gamy_rhs); CUDA_ALLOC(Gamz_rhs);
    CUDA_ALLOC(Lap_rhs);
    CUDA_ALLOC(betax_rhs); CUDA_ALLOC(betay_rhs); CUDA_ALLOC(betaz_rhs);
    CUDA_ALLOC(dtSfx_rhs); CUDA_ALLOC(dtSfy_rhs); CUDA_ALLOC(dtSfz_rhs);

    // Matter
    CUDA_ALLOC(rho);  CUDA_ALLOC(Sx);   CUDA_ALLOC(Sy);   CUDA_ALLOC(Sz);
    CUDA_ALLOC(Sxx);  CUDA_ALLOC(Sxy);  CUDA_ALLOC(Sxz);
    CUDA_ALLOC(Syy);  CUDA_ALLOC(Syz);  CUDA_ALLOC(Szz);

    // Christoffel, Ricci, constraints
    CUDA_ALLOC(Gamxxx); CUDA_ALLOC(Gamxxy); CUDA_ALLOC(Gamxxz);
    CUDA_ALLOC(Gamxyy); CUDA_ALLOC(Gamxyz); CUDA_ALLOC(Gamxzz);
    CUDA_ALLOC(Gamyxx); CUDA_ALLOC(Gamyxy); CUDA_ALLOC(Gamyxz);
    CUDA_ALLOC(Gamyyy); CUDA_ALLOC(Gamyyz); CUDA_ALLOC(Gamyzz);
    CUDA_ALLOC(Gamzxx); CUDA_ALLOC(Gamzxy); CUDA_ALLOC(Gamzxz);
    CUDA_ALLOC(Gamzyy); CUDA_ALLOC(Gamzyz); CUDA_ALLOC(Gamzzz);
    CUDA_ALLOC(Rxx);    CUDA_ALLOC(Rxy);    CUDA_ALLOC(Rxz);
    CUDA_ALLOC(Ryy);    CUDA_ALLOC(Ryz);    CUDA_ALLOC(Rzz);
    CUDA_ALLOC(ham_Res); CUDA_ALLOC(movx_Res); CUDA_ALLOC(movy_Res);
    CUDA_ALLOC(movz_Res);
    CUDA_ALLOC(Gmx_Res); CUDA_ALLOC(Gmy_Res); CUDA_ALLOC(Gmz_Res);

    // ---- Copy input data to device ----
    CUDA_H2D(chi);  CUDA_H2D(trK);
    CUDA_H2D(dxx);  CUDA_H2D(gxy);  CUDA_H2D(gxz);
    CUDA_H2D(dyy);  CUDA_H2D(gyz);  CUDA_H2D(dzz);
    CUDA_H2D(Axx);  CUDA_H2D(Axy);  CUDA_H2D(Axz);
    CUDA_H2D(Ayy);  CUDA_H2D(Ayz);  CUDA_H2D(Azz);
    CUDA_H2D(Gamx); CUDA_H2D(Gamy); CUDA_H2D(Gamz);
    CUDA_H2D(Lap);
    CUDA_H2D(betax); CUDA_H2D(betay); CUDA_H2D(betaz);
    CUDA_H2D(dtSfx); CUDA_H2D(dtSfy); CUDA_H2D(dtSfz);
    CUDA_H2D(rho);  CUDA_H2D(Sx);   CUDA_H2D(Sy);   CUDA_H2D(Sz);
    CUDA_H2D(Sxx);  CUDA_H2D(Sxy);  CUDA_H2D(Sxz);
    CUDA_H2D(Syy);  CUDA_H2D(Syz);  CUDA_H2D(Szz);

    // ---- Create CUDA stream ----
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // ---- Call GPU BSSN RHS pipeline ----
    int ex_arr[3] = {NX, NY, NZ};
    int pex_arr[3] = {PNX, PNY, PNZ};
    double T = 0.0;

    gpu_compute_rhs_bssn_launch(
        stream, ex_arr, pex_arr, T, d_X, d_Y, d_Z,
        d_chi, d_trK,
        d_dxx, d_gxy, d_gxz, d_dyy, d_gyz, d_dzz,
        d_Axx, d_Axy, d_Axz, d_Ayy, d_Ayz, d_Azz,
        d_Gamx, d_Gamy, d_Gamz, d_Lap,
        d_betax, d_betay, d_betaz,
        d_dtSfx, d_dtSfy, d_dtSfz,
        d_chi_rhs, d_trK_rhs,
        d_gxx_rhs, d_gxy_rhs, d_gxz_rhs, d_gyy_rhs, d_gyz_rhs, d_gzz_rhs,
        d_Axx_rhs, d_Axy_rhs, d_Axz_rhs, d_Ayy_rhs, d_Ayz_rhs, d_Azz_rhs,
        d_Gamx_rhs, d_Gamy_rhs, d_Gamz_rhs, d_Lap_rhs,
        d_betax_rhs, d_betay_rhs, d_betaz_rhs,
        d_dtSfx_rhs, d_dtSfy_rhs, d_dtSfz_rhs,
        d_rho, d_Sx, d_Sy, d_Sz,
        d_Sxx, d_Sxy, d_Sxz, d_Syy, d_Syz, d_Szz,
        d_Gamxxx, d_Gamxxy, d_Gamxxz, d_Gamxyy, d_Gamxyz, d_Gamxzz,
        d_Gamyxx, d_Gamyxy, d_Gamyxz, d_Gamyyy, d_Gamyyz, d_Gamyzz,
        d_Gamzxx, d_Gamzxy, d_Gamzxz, d_Gamzyy, d_Gamzyz, d_Gamzzz,
        d_Rxx, d_Rxy, d_Rxz, d_Ryy, d_Ryz, d_Rzz,
        d_ham_Res, d_movx_Res, d_movy_Res, d_movz_Res,
        d_Gmx_Res, d_Gmy_Res, d_Gmz_Res,
        /*symmetry=*/0, /*lev=*/0, /*eps=*/0.1, /*co=*/0
    );

    cudaStreamSynchronize(stream);

    // Check for GPU errors
    cudaError_t gpu_err = cudaGetLastError();
    if (gpu_err != cudaSuccess) {
        printf("GPU kernel launch FAILED: %s\n", cudaGetErrorString(gpu_err));
        return 1;
    }

    // ---- Copy GPU results back to host ----
    CUDA_D2H(chi_rhs);  CUDA_D2H(trK_rhs);
    CUDA_D2H(gxx_rhs);  CUDA_D2H(gxy_rhs);  CUDA_D2H(gxz_rhs);
    CUDA_D2H(gyy_rhs);  CUDA_D2H(gyz_rhs);  CUDA_D2H(gzz_rhs);
    CUDA_D2H(Axx_rhs);  CUDA_D2H(Axy_rhs);  CUDA_D2H(Axz_rhs);
    CUDA_D2H(Ayy_rhs);  CUDA_D2H(Ayz_rhs);  CUDA_D2H(Azz_rhs);
    CUDA_D2H(Gamx_rhs); CUDA_D2H(Gamy_rhs); CUDA_D2H(Gamz_rhs);
    CUDA_D2H(Lap_rhs);
    CUDA_D2H(betax_rhs); CUDA_D2H(betay_rhs); CUDA_D2H(betaz_rhs);
    CUDA_D2H(dtSfx_rhs); CUDA_D2H(dtSfy_rhs); CUDA_D2H(dtSfz_rhs);

    // ---- Make backup copies of Fortran inout fields before calling Fortran ----
    // The Fortran declares chi, dxx, dyy, dzz, Lap, betax, betay, betaz as
    // intent(inout). Make copies so we can restore if needed.
    double *chi_f_copy    = (double*)malloc(fsize * sizeof(double));
    double *dxx_f_copy    = (double*)malloc(fsize * sizeof(double));
    double *dyy_f_copy    = (double*)malloc(fsize * sizeof(double));
    double *dzz_f_copy    = (double*)malloc(fsize * sizeof(double));
    double *Lap_f_copy    = (double*)malloc(fsize * sizeof(double));
    double *betax_f_copy  = (double*)malloc(fsize * sizeof(double));
    double *betay_f_copy  = (double*)malloc(fsize * sizeof(double));
    double *betaz_f_copy  = (double*)malloc(fsize * sizeof(double));
    // Also constraints are inout
    double *ham_f_copy    = (double*)malloc(fsize * sizeof(double));
    double *movx_f_copy   = (double*)malloc(fsize * sizeof(double));
    double *movy_f_copy   = (double*)malloc(fsize * sizeof(double));
    double *movz_f_copy   = (double*)malloc(fsize * sizeof(double));
    double *Gmx_f_copy    = (double*)malloc(fsize * sizeof(double));
    double *Gmy_f_copy    = (double*)malloc(fsize * sizeof(double));
    double *Gmz_f_copy    = (double*)malloc(fsize * sizeof(double));

    memcpy(chi_f_copy,   chi_f,   fsize * sizeof(double));
    memcpy(dxx_f_copy,   dxx_f,   fsize * sizeof(double));
    memcpy(dyy_f_copy,   dyy_f,   fsize * sizeof(double));
    memcpy(dzz_f_copy,   dzz_f,   fsize * sizeof(double));
    memcpy(Lap_f_copy,   Lap_f,   fsize * sizeof(double));
    memcpy(betax_f_copy, betax_f, fsize * sizeof(double));
    memcpy(betay_f_copy, betay_f, fsize * sizeof(double));
    memcpy(betaz_f_copy, betaz_f, fsize * sizeof(double));
    memcpy(ham_f_copy,   ham_Res_f, fsize * sizeof(double));
    memcpy(movx_f_copy,  movx_Res_f, fsize * sizeof(double));
    memcpy(movy_f_copy,  movy_Res_f, fsize * sizeof(double));
    memcpy(movz_f_copy,  movz_Res_f, fsize * sizeof(double));
    memcpy(Gmx_f_copy,   Gmx_Res_f, fsize * sizeof(double));
    memcpy(Gmy_f_copy,   Gmy_Res_f, fsize * sizeof(double));
    memcpy(Gmz_f_copy,   Gmz_Res_f, fsize * sizeof(double));

    // ---- Call Fortran reference ----
    int Symmetry = 0, Lev = 0, co = 0;
    double eps_f = 0.1;

    f_compute_rhs_bssn(
        ex_arr, T, Xf, Yf, Zf,
        chi_f, trK_f,
        dxx_f, gxy_f, gxz_f, dyy_f, gyz_f, dzz_f,
        Axx_f, Axy_f, Axz_f, Ayy_f, Ayz_f, Azz_f,
        Gamx_f, Gamy_f, Gamz_f,
        Lap_f, betax_f, betay_f, betaz_f,
        dtSfx_f, dtSfy_f, dtSfz_f,
        // outputs:
        chi_rhs_f, trK_rhs_f,
        gxx_rhs_f, gxy_rhs_f, gxz_rhs_f, gyy_rhs_f, gyz_rhs_f, gzz_rhs_f,
        Axx_rhs_f, Axy_rhs_f, Axz_rhs_f, Ayy_rhs_f, Ayz_rhs_f, Azz_rhs_f,
        Gamx_rhs_f, Gamy_rhs_f, Gamz_rhs_f,
        Lap_rhs_f, betax_rhs_f, betay_rhs_f, betaz_rhs_f,
        dtSfx_rhs_f, dtSfy_rhs_f, dtSfz_rhs_f,
        // matter:
        rho_f, Sx_f, Sy_f, Sz_f,
        Sxx_f, Sxy_f, Sxz_f, Syy_f, Syz_f, Szz_f,
        // Christoffel:
        Gamxxx_f, Gamxxy_f, Gamxxz_f, Gamxyy_f, Gamxyz_f, Gamxzz_f,
        Gamyxx_f, Gamyxy_f, Gamyxz_f, Gamyyy_f, Gamyyz_f, Gamyzz_f,
        Gamzxx_f, Gamzxy_f, Gamzxz_f, Gamzyy_f, Gamzyz_f, Gamzzz_f,
        // Ricci:
        Rxx_f, Rxy_f, Rxz_f, Ryy_f, Ryz_f, Rzz_f,
        // constraints:
        ham_Res_f, movx_Res_f, movy_Res_f, movz_Res_f,
        Gmx_Res_f, Gmy_Res_f, Gmz_Res_f,
        Symmetry, Lev, eps_f, co
    );

    // ---- Compare results ----
    printf("Field-by-field max errors (interior points only, skip ghost_width=%d boundary):\n",
           ghost_width);

    FieldError errors[NCOMPARE] = {
        {"chi_rhs",   0.0},
        {"trK_rhs",   0.0},
        {"gxx_rhs",   0.0},
        {"gxy_rhs",   0.0},
        {"gxz_rhs",   0.0},
        {"gyy_rhs",   0.0},
        {"gyz_rhs",   0.0},
        {"gzz_rhs",   0.0},
        {"Axx_rhs",   0.0},
        {"Axy_rhs",   0.0},
        {"Axz_rhs",   0.0},
        {"Ayy_rhs",   0.0},
        {"Ayz_rhs",   0.0},
        {"Azz_rhs",   0.0},
        {"Gamx_rhs",  0.0},
        {"Gamy_rhs",  0.0},
        {"Gamz_rhs",  0.0},
        {"Lap_rhs",   0.0},
        {"betax_rhs", 0.0},
        {"betay_rhs", 0.0},
        {"betaz_rhs", 0.0},
        {"dtSfx_rhs", 0.0},
        {"dtSfy_rhs", 0.0},
        {"dtSfz_rhs", 0.0},
    };

    const double *fort_arrays[NCOMPARE] = {
        chi_rhs_f, trK_rhs_f,
        gxx_rhs_f, gxy_rhs_f, gxz_rhs_f, gyy_rhs_f, gyz_rhs_f, gzz_rhs_f,
        Axx_rhs_f, Axy_rhs_f, Axz_rhs_f, Ayy_rhs_f, Ayz_rhs_f, Azz_rhs_f,
        Gamx_rhs_f, Gamy_rhs_f, Gamz_rhs_f,
        Lap_rhs_f, betax_rhs_f, betay_rhs_f, betaz_rhs_f,
        dtSfx_rhs_f, dtSfy_rhs_f, dtSfz_rhs_f,
    };

    const double *gpu_arrays[NCOMPARE] = {
        chi_rhs_g, trK_rhs_g,
        gxx_rhs_g, gxy_rhs_g, gxz_rhs_g, gyy_rhs_g, gyz_rhs_g, gzz_rhs_g,
        Axx_rhs_g, Axy_rhs_g, Axz_rhs_g, Ayy_rhs_g, Ayz_rhs_g, Azz_rhs_g,
        Gamx_rhs_g, Gamy_rhs_g, Gamz_rhs_g,
        Lap_rhs_g, betax_rhs_g, betay_rhs_g, betaz_rhs_g,
        dtSfx_rhs_g, dtSfy_rhs_g, dtSfz_rhs_g,
    };

    double overall_max = 0.0;
    int n_pass = 0, n_pass_star = 0, n_fail = 0;

    for (int f = 0; f < NCOMPARE; f++) {
        errors[f].max_err = compare_interior(fort_arrays[f], gpu_arrays[f],
                                             ghost_width);
        if (errors[f].max_err > overall_max)
            overall_max = errors[f].max_err;

        const char *status;
        if (errors[f].max_err < 1e-10) {
            status = "PASS";
            n_pass++;
        } else if (errors[f].max_err < 1e-6) {
            status = "PASS*";
            n_pass_star++;
        } else {
            status = "FAIL";
            n_fail++;
        }

        printf("  %-12s %12.2e  [%s]\n", errors[f].name, errors[f].max_err, status);
    }

    printf("\nOverall: %d fields, max_err = %.2e  [%s]  "
           "(%d PASS, %d PASS*, %d FAIL)\n",
           NCOMPARE, overall_max,
           (n_fail > 0) ? "FAIL"
                        : (n_pass_star > 0) ? "PASS*" : "PASS",
           n_pass, n_pass_star, n_fail);

    // ---- Cleanup ----
    cudaStreamDestroy(stream);

    // Free GPU device memory
    cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Z);
    CUDA_FREE(chi);  CUDA_FREE(trK);
    CUDA_FREE(dxx);  CUDA_FREE(gxy);  CUDA_FREE(gxz);
    CUDA_FREE(dyy);  CUDA_FREE(gyz);  CUDA_FREE(dzz);
    CUDA_FREE(Axx);  CUDA_FREE(Axy);  CUDA_FREE(Axz);
    CUDA_FREE(Ayy);  CUDA_FREE(Ayz);  CUDA_FREE(Azz);
    CUDA_FREE(Gamx); CUDA_FREE(Gamy); CUDA_FREE(Gamz);
    CUDA_FREE(Lap);
    CUDA_FREE(betax); CUDA_FREE(betay); CUDA_FREE(betaz);
    CUDA_FREE(dtSfx); CUDA_FREE(dtSfy); CUDA_FREE(dtSfz);
    CUDA_FREE(chi_rhs);  CUDA_FREE(trK_rhs);
    CUDA_FREE(gxx_rhs);  CUDA_FREE(gxy_rhs);  CUDA_FREE(gxz_rhs);
    CUDA_FREE(gyy_rhs);  CUDA_FREE(gyz_rhs);  CUDA_FREE(gzz_rhs);
    CUDA_FREE(Axx_rhs);  CUDA_FREE(Axy_rhs);  CUDA_FREE(Axz_rhs);
    CUDA_FREE(Ayy_rhs);  CUDA_FREE(Ayz_rhs);  CUDA_FREE(Azz_rhs);
    CUDA_FREE(Gamx_rhs); CUDA_FREE(Gamy_rhs); CUDA_FREE(Gamz_rhs);
    CUDA_FREE(Lap_rhs);
    CUDA_FREE(betax_rhs); CUDA_FREE(betay_rhs); CUDA_FREE(betaz_rhs);
    CUDA_FREE(dtSfx_rhs); CUDA_FREE(dtSfy_rhs); CUDA_FREE(dtSfz_rhs);
    CUDA_FREE(rho);  CUDA_FREE(Sx);   CUDA_FREE(Sy);   CUDA_FREE(Sz);
    CUDA_FREE(Sxx);  CUDA_FREE(Sxy);  CUDA_FREE(Sxz);
    CUDA_FREE(Syy);  CUDA_FREE(Syz);  CUDA_FREE(Szz);
    CUDA_FREE(Gamxxx); CUDA_FREE(Gamxxy); CUDA_FREE(Gamxxz);
    CUDA_FREE(Gamxyy); CUDA_FREE(Gamxyz); CUDA_FREE(Gamxzz);
    CUDA_FREE(Gamyxx); CUDA_FREE(Gamyxy); CUDA_FREE(Gamyxz);
    CUDA_FREE(Gamyyy); CUDA_FREE(Gamyyz); CUDA_FREE(Gamyzz);
    CUDA_FREE(Gamzxx); CUDA_FREE(Gamzxy); CUDA_FREE(Gamzxz);
    CUDA_FREE(Gamzyy); CUDA_FREE(Gamzyz); CUDA_FREE(Gamzzz);
    CUDA_FREE(Rxx);    CUDA_FREE(Rxy);    CUDA_FREE(Rxz);
    CUDA_FREE(Ryy);    CUDA_FREE(Ryz);    CUDA_FREE(Rzz);
    CUDA_FREE(ham_Res); CUDA_FREE(movx_Res); CUDA_FREE(movy_Res);
    CUDA_FREE(movz_Res);
    CUDA_FREE(Gmx_Res); CUDA_FREE(Gmy_Res); CUDA_FREE(Gmz_Res);

    // Free host memory
    free(Xf); free(Yf); free(Zf);
    free(Xg_host); free(Yg_host); free(Zg_host);

    FREE_PAIR(chi);      FREE_PAIR(trK);
    FREE_PAIR(dxx);      FREE_PAIR(gxy);      FREE_PAIR(gxz);
    FREE_PAIR(dyy);      FREE_PAIR(gyz);      FREE_PAIR(dzz);
    FREE_PAIR(Axx);      FREE_PAIR(Axy);      FREE_PAIR(Axz);
    FREE_PAIR(Ayy);      FREE_PAIR(Ayz);      FREE_PAIR(Azz);
    FREE_PAIR(Gamx);     FREE_PAIR(Gamy);     FREE_PAIR(Gamz);
    FREE_PAIR(Lap);
    FREE_PAIR(betax);    FREE_PAIR(betay);    FREE_PAIR(betaz);
    FREE_PAIR(dtSfx);    FREE_PAIR(dtSfy);    FREE_PAIR(dtSfz);
    FREE_PAIR(chi_rhs);  FREE_PAIR(trK_rhs);
    FREE_PAIR(gxx_rhs);  FREE_PAIR(gxy_rhs);  FREE_PAIR(gxz_rhs);
    FREE_PAIR(gyy_rhs);  FREE_PAIR(gyz_rhs);  FREE_PAIR(gzz_rhs);
    FREE_PAIR(Axx_rhs);  FREE_PAIR(Axy_rhs);  FREE_PAIR(Axz_rhs);
    FREE_PAIR(Ayy_rhs);  FREE_PAIR(Ayz_rhs);  FREE_PAIR(Azz_rhs);
    FREE_PAIR(Gamx_rhs); FREE_PAIR(Gamy_rhs); FREE_PAIR(Gamz_rhs);
    FREE_PAIR(Lap_rhs);
    FREE_PAIR(betax_rhs); FREE_PAIR(betay_rhs); FREE_PAIR(betaz_rhs);
    FREE_PAIR(dtSfx_rhs); FREE_PAIR(dtSfy_rhs); FREE_PAIR(dtSfz_rhs);
    FREE_PAIR(rho);  FREE_PAIR(Sx);   FREE_PAIR(Sy);   FREE_PAIR(Sz);
    FREE_PAIR(Sxx);  FREE_PAIR(Sxy);  FREE_PAIR(Sxz);
    FREE_PAIR(Syy);  FREE_PAIR(Syz);  FREE_PAIR(Szz);
    FREE_PAIR(Gamxxx); FREE_PAIR(Gamxxy); FREE_PAIR(Gamxxz);
    FREE_PAIR(Gamxyy); FREE_PAIR(Gamxyz); FREE_PAIR(Gamxzz);
    FREE_PAIR(Gamyxx); FREE_PAIR(Gamyxy); FREE_PAIR(Gamyxz);
    FREE_PAIR(Gamyyy); FREE_PAIR(Gamyyz); FREE_PAIR(Gamyzz);
    FREE_PAIR(Gamzxx); FREE_PAIR(Gamzxy); FREE_PAIR(Gamzxz);
    FREE_PAIR(Gamzyy); FREE_PAIR(Gamzyz); FREE_PAIR(Gamzzz);
    FREE_PAIR(Rxx); FREE_PAIR(Rxy); FREE_PAIR(Rxz);
    FREE_PAIR(Ryy); FREE_PAIR(Ryz); FREE_PAIR(Rzz);
    FREE_PAIR(ham_Res); FREE_PAIR(movx_Res); FREE_PAIR(movy_Res);
    FREE_PAIR(movz_Res);
    FREE_PAIR(Gmx_Res); FREE_PAIR(Gmy_Res); FREE_PAIR(Gmz_Res);

    // Free backup copies
    free(chi_f_copy);   free(dxx_f_copy);   free(dyy_f_copy); free(dzz_f_copy);
    free(Lap_f_copy);   free(betax_f_copy); free(betay_f_copy); free(betaz_f_copy);
    free(ham_f_copy);   free(movx_f_copy);  free(movy_f_copy);  free(movz_f_copy);
    free(Gmx_f_copy);   free(Gmy_f_copy);   free(Gmz_f_copy);

    return (overall_max < 1e-6) ? 0 : 1;
}
