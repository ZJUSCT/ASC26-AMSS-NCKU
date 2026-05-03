#ifndef GETNPEM2_GPU_CUH
#define GETNPEM2_GPU_CUH

#include <cuda_runtime.h>
#include <cmath>
#include "macrodef.h"

// ---------------------------------------------------------
// Device helper: metric inversion, tetrad initialization,
// and Gram-Schmidt orthonormalization.
// Shared by both Phi2 and Phi1 computation.
// ---------------------------------------------------------
template<int TETRAD>
__device__ __forceinline__ void d_setup_em_tetrad(
    double X, double Y, double Z,
    double dxx, double gxy, double gxz, double dyy, double gyz, double dzz,
    double chi,
    double& vx, double& vy, double& vz,
    double& ux, double& uy, double& uz,
    double& wx, double& wy, double& wz,
    double& gupxx, double& gupxy, double& gupxz,
    double& gupyy, double& gupyz, double& gupzz
)
{
    const double ZEO = 0.0;
    const double ONE = 1.0;
    const double TWO = 2.0;
    const double TINYRR = 1e-14;

    // Physical metric
    double l_gxx = dxx + ONE;
    double l_gyy = dyy + ONE;
    double l_gzz = dzz + ONE;
    double l_gxy = gxy;
    double l_gxz = gxz;
    double l_gyz = gyz;

    double chipn1 = chi + ONE;
    double f = ONE / chipn1;

    // Metric inversion
    double detG = l_gxx * l_gyy * l_gzz + l_gxy * l_gyz * l_gxz + l_gxz * l_gxy * l_gyz -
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
        double fxt = vx, fyt = vy, fzt = vz;
        vx = gupxx * fxt + gupxy * fyt + gupxz * fzt;
        vy = gupxy * fxt + gupyy * fyt + gupyz * fzt;
        vz = gupxz * fxt + gupyz * fyt + gupzz * fzt;

        double temp;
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
        double temp;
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
        double temp;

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
    double X, double Y, double Z,
    double chi,
    double dxx, double gxy, double gxz, double dyy, double gyz, double dzz,
    double Ex, double Ey, double Ez,
    double Bx, double By, double Bz,
    double& Rphi2, double& Iphi2
)
{
    const double ONE = 1.0;

    double vx, vy, vz, ux, uy, uz, wx, wy, wz;
    double gupxx, gupxy, gupxz, gupyy, gupyz, gupzz;

    d_setup_em_tetrad<TETRAD>(
        X, Y, Z,
        dxx, gxy, gxz, dyy, gyz, dzz,
        chi,
        vx, vy, vz, ux, uy, uz, wx, wy, wz,
        gupxx, gupxy, gupxz, gupyy, gupyz, gupzz
    );

    double chipn1 = chi + ONE;

    // Physical metric (for lowering E)
    double l_gxx = dxx + ONE;
    double l_gyy = dyy + ONE;
    double l_gzz = dzz + ONE;
    double l_gxy = gxy;
    double l_gxz = gxz;
    double l_gyz = gyz;

    // Lower E with physical metric, scale by chipn1
    double HEx = (l_gxx*Ex + l_gxy*Ey + l_gxz*Ez) * chipn1;
    double HEy = (l_gxy*Ex + l_gyy*Ey + l_gyz*Ez) * chipn1;
    double HEz = (l_gxz*Ex + l_gyz*Ey + l_gzz*Ez) * chipn1;

    // f = chipn1^(-3/2) for EM field scaling
    double t = sqrt(ONE / chipn1);
    double f_em = t * t * t;

    // HB = f * (v x B)
    double HBx = (vy*Bz - vz*By) * f_em;
    double HBy = (vz*Bx - vx*Bz) * f_em;
    double HBz = (vx*By - vy*Bx) * f_em;

    // Difference: HE - HB
    double dx = HEx - HBx;
    double dy = HEy - HBy;
    double dz = HEz - HBz;

    if constexpr (TETRAD == 1) {
        // Sperhake convention: m = (w + i*u)/sqrt(2)
        Rphi2 = dx*wx + dy*wy + dz*wz;
        Iphi2 = -(dx*ux + dy*uy + dz*uz);
    } else {
        // Frans convention (TETRAD 0,2): m = (u - i*w)/sqrt(2)
        Rphi2 = dx*ux + dy*uy + dz*uz;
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
    double X, double Y, double Z,
    double chi,
    double dxx, double gxy, double gxz, double dyy, double gyz, double dzz,
    double Ex, double Ey, double Ez,
    double Bx, double By, double Bz,
    double& Rphi1, double& Iphi1
)
{
    const double ONE = 1.0;

    double vx, vy, vz, ux, uy, uz, wx, wy, wz;
    double gupxx, gupxy, gupxz, gupyy, gupyz, gupzz;

    d_setup_em_tetrad<TETRAD>(
        X, Y, Z,
        dxx, gxy, gxz, dyy, gyz, dzz,
        chi,
        vx, vy, vz, ux, uy, uz, wx, wy, wz,
        gupxx, gupxy, gupxz, gupyy, gupyz, gupzz
    );

    double chipn1 = chi + ONE;

    // Physical metric (for lowering E)
    double l_gxx = dxx + ONE;
    double l_gyy = dyy + ONE;
    double l_gzz = dzz + ONE;
    double l_gxy = gxy;
    double l_gxz = gxz;
    double l_gyz = gyz;

    // Lower E with physical metric, scale by chipn1
    double HEx = (l_gxx*Ex + l_gxy*Ey + l_gxz*Ez) * chipn1;
    double HEy = (l_gxy*Ex + l_gyy*Ey + l_gyz*Ez) * chipn1;
    double HEz = (l_gxz*Ex + l_gyz*Ey + l_gzz*Ez) * chipn1;

    // Real part: HE dot v
    Rphi1 = HEx*vx + HEy*vy + HEz*vz;

    // f = chipn1^(-3/2) for EM field scaling
    double t = sqrt(ONE / chipn1);
    double f_em = t * t * t;

    // HB = f * (u x w)
    double HBx = (uy*wz - uz*wy) * f_em;
    double HBy = (uz*wx - ux*wz) * f_em;
    double HBz = (ux*wy - uy*wx) * f_em;

    // Imaginary part: HB dot B
    Iphi1 = HBx*Bx + HBy*By + HBz*Bz;

    Rphi1 /= 2.0;
    Iphi1 /= 2.0;
}

#endif /* GETNPEM2_GPU_CUH */
