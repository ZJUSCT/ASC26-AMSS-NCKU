#include "getnpem2.h"

#include <cmath>
#include <cuda_runtime.h>
#include "macrodef.h"

// ---------------------------------------------------------
// Device helper: metric inversion, tetrad initialization,
// and Gram-Schmidt orthonormalization.
// Shared by both Phi2 and Phi1 computation.
// ---------------------------------------------------------
template<int TETRAD>
__device__ __forceinline__ void d_setup_em_tetrad(
    float X, float Y, float Z,
    float dxx, float gxy, float gxz, float dyy, float gyz, float dzz,
    float chi,
    float& vx, float& vy, float& vz,
    float& ux, float& uy, float& uz,
    float& wx, float& wy, float& wz,
    float& gupxx, float& gupxy, float& gupxz,
    float& gupyy, float& gupyz, float& gupzz
)
{
    const float ZEO = 0.0;
    const float ONE = 1.0;
    const float TWO = 2.0;
    const float TINYRR = 1e-14;

    // Physical metric
    float l_gxx = dxx + ONE;
    float l_gyy = dyy + ONE;
    float l_gzz = dzz + ONE;
    float l_gxy = gxy;
    float l_gxz = gxz;
    float l_gyz = gyz;

    float chipn1 = chi + ONE;
    float f = ONE / chipn1;

    // Metric inversion
    float detG = l_gxx * l_gyy * l_gzz + l_gxy * l_gyz * l_gxz + l_gxz * l_gxy * l_gyz -
                  l_gxz * l_gyy * l_gxz - l_gxy * l_gxy * l_gzz - l_gxx * l_gyz * l_gyz;

    gupxx =  (l_gyy * l_gzz - l_gyz * l_gyz) / detG;
    gupxy = -(l_gxy * l_gzz - l_gyz * l_gxz) / detG;
    gupxz =  (l_gxy * l_gyz - l_gyy * l_gxz) / detG;
    gupyy =  (l_gxx * l_gzz - l_gxz * l_gxz) / detG;
    gupyz = -(l_gxx * l_gyz - l_gxy * l_gxz) / detG;
    gupzz =  (l_gxx * l_gyy - l_gxy * l_gxy) / detG;

    // Initialize tetrad vectors
    // v: radial direction, u: phi direction, w: theta direction
    if (fabs(X) < TINYRR && fabs(Y) < TINYRR && fabs(Z) < TINYRR) {
        vx = TINYRR; vy = TINYRR; vz = TINYRR;
    } else {
        vx = X; vy = Y; vz = Z;
    }

    if (fabs(X) < TINYRR && fabs(Y) < TINYRR) {
        ux = -TINYRR; uy = TINYRR; uz = ZEO;
        wx = TINYRR * Z; wy = TINYRR * Z; wz = -TWO * TINYRR * TINYRR;
    } else {
        ux = -Y; uy = X; uz = ZEO;
        wx = X * Z; wy = Y * Z; wz = -(X * X + Y * Y);
    }

    // Gram-Schmidt orthonormalization (order depends on tetradtype)
    if constexpr (TETRAD == 2) {
        // Raise v with inverse metric, then same GS as TETRAD=0
        float fxt = vx, fyt = vy, fzt = vz;
        vx = gupxx * fxt + gupxy * fyt + gupxz * fzt;
        vy = gupxy * fxt + gupyy * fyt + gupyz * fzt;
        vz = gupxz * fxt + gupyz * fyt + gupzz * fzt;

        float temp;
        temp = l_gxx*vx*vx + l_gyy*vy*vy + l_gzz*vz*vz + (l_gxy*vx*vy + l_gxz*vx*vz + l_gyz*vy*vz)*TWO;
        temp = sqrt(temp*f);
        vx /= temp; vy /= temp; vz /= temp;

        temp = l_gxx*vx*ux + l_gxy*vx*uy + l_gxz*vx*uz +
               l_gxy*vy*ux + l_gyy*vy*uy + l_gyz*vy*uz +
               l_gxz*vz*ux + l_gyz*vz*uy + l_gzz*vz*uz;
        temp *= f;
        ux -= temp*vx; uy -= temp*vy; uz -= temp*vz;

        temp = l_gxx*ux*ux + l_gyy*uy*uy + l_gzz*uz*uz + (l_gxy*ux*uy + l_gxz*ux*uz + l_gyz*uy*uz)*TWO;
        temp = sqrt(temp*f);
        ux /= temp; uy /= temp; uz /= temp;

        temp = l_gxx*vx*wx + l_gxy*vx*wy + l_gxz*vx*wz +
               l_gxy*vy*wx + l_gyy*vy*wy + l_gyz*vy*wz +
               l_gxz*vz*wx + l_gyz*vz*wy + l_gzz*vz*wz;
        temp *= f;
        wx -= temp*vx; wy -= temp*vy; wz -= temp*vz;

        temp = l_gxx*ux*wx + l_gxy*ux*wy + l_gxz*ux*wz +
               l_gxy*uy*wx + l_gyy*uy*wy + l_gyz*uy*wz +
               l_gxz*uz*wx + l_gyz*uz*wy + l_gzz*uz*wz;
        temp *= f;
        wx -= temp*ux; wy -= temp*uy; wz -= temp*uz;

        temp = l_gxx*wx*wx + l_gyy*wy*wy + l_gzz*wz*wz + (l_gxy*wx*wy + l_gxz*wx*wz + l_gyz*wy*wz)*TWO;
        temp = sqrt(temp*f);
        wx /= temp; wy /= temp; wz /= temp;

    } else if constexpr (TETRAD == 0) {
        // Normalize v, project out v from u, normalize u,
        // project out v/u from w, normalize w
        float temp;
        temp = l_gxx*vx*vx + l_gyy*vy*vy + l_gzz*vz*vz + (l_gxy*vx*vy + l_gxz*vx*vz + l_gyz*vy*vz)*TWO;
        temp = sqrt(temp*f);
        vx /= temp; vy /= temp; vz /= temp;

        temp = l_gxx*vx*ux + l_gxy*vx*uy + l_gxz*vx*uz +
               l_gxy*vy*ux + l_gyy*vy*uy + l_gyz*vy*uz +
               l_gxz*vz*ux + l_gyz*vz*uy + l_gzz*vz*uz;
        temp *= f;
        ux -= temp*vx; uy -= temp*vy; uz -= temp*vz;

        temp = l_gxx*ux*ux + l_gyy*uy*uy + l_gzz*uz*uz + (l_gxy*ux*uy + l_gxz*ux*uz + l_gyz*uy*uz)*TWO;
        temp = sqrt(temp*f);
        ux /= temp; uy /= temp; uz /= temp;

        temp = l_gxx*vx*wx + l_gxy*vx*wy + l_gxz*vx*wz +
               l_gxy*vy*wx + l_gyy*vy*wy + l_gyz*vy*wz +
               l_gxz*vz*wx + l_gyz*vz*wy + l_gzz*vz*wz;
        temp *= f;
        wx -= temp*vx; wy -= temp*vy; wz -= temp*vz;

        temp = l_gxx*ux*wx + l_gxy*ux*wy + l_gxz*ux*wz +
               l_gxy*uy*wx + l_gyy*uy*wy + l_gyz*uy*wz +
               l_gxz*uz*wx + l_gyz*uz*wy + l_gzz*uz*wz;
        temp *= f;
        wx -= temp*ux; wy -= temp*uy; wz -= temp*uz;

        temp = l_gxx*wx*wx + l_gyy*wy*wy + l_gzz*wz*wz + (l_gxy*wx*wy + l_gxz*wx*wz + l_gyz*wy*wz)*TWO;
        temp = sqrt(temp*f);
        wx /= temp; wy /= temp; wz /= temp;

    } else if constexpr (TETRAD == 1) {
        // Normalize w, project out w from u, normalize u,
        // project out w/u from v, normalize v
        float temp;

        temp = l_gxx*wx*wx + l_gyy*wy*wy + l_gzz*wz*wz + (l_gxy*wx*wy + l_gxz*wx*wz + l_gyz*wy*wz)*TWO;
        temp = sqrt(temp*f);
        wx /= temp; wy /= temp; wz /= temp;

        temp = l_gxx*wx*ux + l_gxy*wx*uy + l_gxz*wx*uz +
               l_gxy*wy*ux + l_gyy*wy*uy + l_gyz*wy*uz +
               l_gxz*wz*ux + l_gyz*wz*uy + l_gzz*wz*uz;
        temp *= f;
        ux -= temp*wx; uy -= temp*wy; uz -= temp*wz;

        temp = l_gxx*ux*ux + l_gyy*uy*uy + l_gzz*uz*uz + (l_gxy*ux*uy + l_gxz*ux*uz + l_gyz*uy*uz)*TWO;
        temp = sqrt(temp*f);
        ux /= temp; uy /= temp; uz /= temp;

        temp = l_gxx*vx*wx + l_gxy*vx*wy + l_gxz*vx*wz +
               l_gxy*vy*wx + l_gyy*vy*wy + l_gyz*vy*wz +
               l_gxz*vz*wx + l_gyz*vz*wy + l_gzz*vz*wz;
        temp *= f;
        vx -= temp*wx; vy -= temp*wy; vz -= temp*wz;

        temp = l_gxx*ux*vx + l_gxy*ux*vy + l_gxz*ux*vz +
               l_gxy*uy*vx + l_gyy*uy*vy + l_gyz*uy*vz +
               l_gxz*uz*vx + l_gyz*uz*vy + l_gzz*uz*vz;
        temp *= f;
        vx -= temp*ux; vy -= temp*uy; vz -= temp*uz;

        temp = l_gxx*vx*vx + l_gyy*vy*vy + l_gzz*vz*vz + (l_gxy*vx*vy + l_gxz*vx*vz + l_gyz*vy*vz)*TWO;
        temp = sqrt(temp*f);
        vx /= temp; vy /= temp; vz /= temp;
    }
}

// ---------------------------------------------------------
// Device point functions for Phi2 computation
// ---------------------------------------------------------
template<int TETRAD>
__device__ __forceinline__ void d_getnpem2_point(
    float X, float Y, float Z,
    float chi,
    float dxx, float gxy, float gxz, float dyy, float gyz, float dzz,
    float Ex, float Ey, float Ez,
    float Bx, float By, float Bz,
    float& Rphi2, float& Iphi2
)
{
    const float ONE = 1.0;

    float vx, vy, vz, ux, uy, uz, wx, wy, wz;
    float gupxx, gupxy, gupxz, gupyy, gupyz, gupzz;

    d_setup_em_tetrad<TETRAD>(
        X, Y, Z,
        dxx, gxy, gxz, dyy, gyz, dzz,
        chi,
        vx, vy, vz, ux, uy, uz, wx, wy, wz,
        gupxx, gupxy, gupxz, gupyy, gupyz, gupzz
    );

    float chipn1 = chi + ONE;

    // Physical metric (for lowering E)
    float l_gxx = dxx + ONE;
    float l_gyy = dyy + ONE;
    float l_gzz = dzz + ONE;
    float l_gxy = gxy;
    float l_gxz = gxz;
    float l_gyz = gyz;

    // Lower E with physical metric, scale by chipn1
    float HEx = (l_gxx*Ex + l_gxy*Ey + l_gxz*Ez) * chipn1;
    float HEy = (l_gxy*Ex + l_gyy*Ey + l_gyz*Ez) * chipn1;
    float HEz = (l_gxz*Ex + l_gyz*Ey + l_gzz*Ez) * chipn1;

    // f = chipn1^(-3/2) for EM field scaling
    float t = sqrt(ONE / chipn1);
    float f_em = t * t * t;

    // HB = f * (v x B)
    float HBx = (vy*Bz - vz*By) * f_em;
    float HBy = (vz*Bx - vx*Bz) * f_em;
    float HBz = (vx*By - vy*Bx) * f_em;

    // Difference: HE - HB
    float dx = HEx - HBx;
    float dy = HEy - HBy;
    float dz = HEz - HBz;

    if constexpr (TETRAD == 1) {
        // Sperhake convention: m = (w + i*u)/sqrt(2)
        // Real part: (HE-HB) dot w
        Rphi2 = dx*wx + dy*wy + dz*wz;
        // Imaginary part: -(HE-HB) dot u
        Iphi2 = -(dx*ux + dy*uy + dz*uz);
    } else {
        // Frans convention (TETRAD 0,2): m = (u - i*w)/sqrt(2)
        // Real part: (HE-HB) dot u
        Rphi2 = dx*ux + dy*uy + dz*uz;
        // Imaginary part: (HE-HB) dot w
        Iphi2 = dx*wx + dy*wy + dz*wz;
    }

    Rphi2 /= 2.0;
    Iphi2 /= 2.0;
}

// ---------------------------------------------------------
// Device point function for Phi1 computation
// ---------------------------------------------------------
template<int TETRAD>
__device__ __forceinline__ void d_getnpem1_point(
    float X, float Y, float Z,
    float chi,
    float dxx, float gxy, float gxz, float dyy, float gyz, float dzz,
    float Ex, float Ey, float Ez,
    float Bx, float By, float Bz,
    float& Rphi1, float& Iphi1
)
{
    const float ONE = 1.0;

    float vx, vy, vz, ux, uy, uz, wx, wy, wz;
    float gupxx, gupxy, gupxz, gupyy, gupyz, gupzz;

    d_setup_em_tetrad<TETRAD>(
        X, Y, Z,
        dxx, gxy, gxz, dyy, gyz, dzz,
        chi,
        vx, vy, vz, ux, uy, uz, wx, wy, wz,
        gupxx, gupxy, gupxz, gupyy, gupyz, gupzz
    );

    float chipn1 = chi + ONE;

    // Physical metric (for lowering E)
    float l_gxx = dxx + ONE;
    float l_gyy = dyy + ONE;
    float l_gzz = dzz + ONE;
    float l_gxy = gxy;
    float l_gxz = gxz;
    float l_gyz = gyz;

    // Lower E with physical metric, scale by chipn1
    float HEx = (l_gxx*Ex + l_gxy*Ey + l_gxz*Ez) * chipn1;
    float HEy = (l_gxy*Ex + l_gyy*Ey + l_gyz*Ez) * chipn1;
    float HEz = (l_gxz*Ex + l_gyz*Ey + l_gzz*Ez) * chipn1;

    // Real part: HE dot v
    Rphi1 = HEx*vx + HEy*vy + HEz*vz;

    // f = chipn1^(-3/2) for EM field scaling
    float t = sqrt(ONE / chipn1);
    float f_em = t * t * t;

    // HB = f * (u x w)
    float HBx = (uy*wz - uz*wy) * f_em;
    float HBy = (uz*wx - ux*wz) * f_em;
    float HBz = (ux*wy - uy*wx) * f_em;

    // Imaginary part: HB dot B
    Iphi1 = HBx*Bx + HBy*By + HBz*Bz;

    Rphi1 /= 2.0;
    Iphi1 /= 2.0;
}

// ---------------------------------------------------------
// getnpem2 kernel: compute Phi2 over 3D grid
// ---------------------------------------------------------
template<int TETRAD>
__global__ void getnpem2_kernel(
    int ex0, int ex1, int ex2,
    int pex0, int pex1, int pex2,
    const float* X, const float* Y, const float* Z,
    const float* chi,
    const float* dxx, const float* gxy, const float* gxz,
    const float* dyy, const float* gyz, const float* dzz,
    const float* Ex, const float* Ey, const float* Ez,
    const float* Bx, const float* By, const float* Bz,
    float* Rphi2, float* Iphi2,
    int symmetry
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    size_t idx = i + j * pex0 + k * (size_t)pex0 * pex1;

    float l_X = X[idx];
    float l_Y = Y[idx];
    float l_Z = Z[idx];

    float l_Rphi2, l_Iphi2;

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
    const float* X, const float* Y, const float* Z,
    const float* chi,
    const float* dxx, const float* gxy, const float* gxz,
    const float* dyy, const float* gyz, const float* dzz,
    const float* Ex, const float* Ey, const float* Ez,
    const float* Bx, const float* By, const float* Bz,
    float* Rphi1, float* Iphi1,
    int symmetry
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= ex0 || j >= ex1 || k >= ex2) return;

    size_t idx = i + j * pex0 + k * (size_t)pex0 * pex1;

    float l_X = X[idx];
    float l_Y = Y[idx];
    float l_Z = Z[idx];

    float l_Rphi1, l_Iphi1;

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
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_chi,
    const float* d_dxx, const float* d_gxy, const float* d_gxz,
    const float* d_dyy, const float* d_gyz, const float* d_dzz,
    const float* d_Ex, const float* d_Ey, const float* d_Ez,
    const float* d_Bx, const float* d_By, const float* d_Bz,
    float* d_Rphi2, float* d_Iphi2,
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
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_chi,
    const float* d_dxx, const float* d_gxy, const float* d_gxz,
    const float* d_dyy, const float* d_gyz, const float* d_dzz,
    const float* d_Ex, const float* d_Ey, const float* d_Ez,
    const float* d_Bx, const float* d_By, const float* d_Bz,
    float* d_Rphi1, float* d_Iphi1,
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
