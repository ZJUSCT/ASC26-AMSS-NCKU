#ifndef GETNPEM2_GPU_CUH
#define GETNPEM2_GPU_CUH

#include <cmath>

__device__ inline void getnpem2_point_device(
    double X, double Y, double Z,
    double chi, double dxx, double gxy, double gxz, double dyy, double gyz, double dzz,
    double Ex, double Ey, double Ez, double Bx, double By, double Bz,
    double &Rphi2, double &Iphi2
) {
    const double TINYRR = 1.0e-14;

    double gxx = dxx + 1.0;
    double gyy = dyy + 1.0;
    double gzz = dzz + 1.0;
    double chipn1 = chi + 1.0;

    // invert tilted metric
    double gupzz_denom = gxx * gyy * gzz + gxy * gyz * gxz + gxz * gxy * gyz -
                         gxz * gyy * gxz - gxy * gxy * gzz - gxx * gyz * gyz;
    double gupxx =  (gyy * gzz - gyz * gyz) / gupzz_denom;
    double gupxy = -(gxy * gzz - gyz * gxz) / gupzz_denom;
    double gupxz =  (gxy * gyz - gyy * gxz) / gupzz_denom;
    double gupyy =  (gxx * gzz - gxz * gxz) / gupzz_denom;
    double gupyz = -(gxx * gyz - gxy * gxz) / gupzz_denom;
    double gupzz =  (gxx * gyy - gxy * gxy) / gupzz_denom;

    // initialize U, V, W vectors (tetradtype == 2)
    double vx, vy, vz, ux, uy, uz, wx, wy, wz;

    if (fabs(X) < TINYRR && fabs(Y) < TINYRR && fabs(Z) < TINYRR) {
        vx = TINYRR; vy = TINYRR; vz = TINYRR;
    } else {
        vx = X; vy = Y; vz = Z;
    }

    if (fabs(X) < TINYRR && fabs(Y) < TINYRR) {
        ux = -TINYRR; uy = TINYRR; uz = 0.0;
        wx = TINYRR * Z; wy = TINYRR * Z; wz = -2.0 * TINYRR * TINYRR;
    } else {
        ux = -Y; uy = X; uz = 0.0;
        wx = X * Z; wy = Y * Z; wz = -(X * X + Y * Y);
    }

    // tetradtype 2: raise v first
    double fx = vx, fy = vy, fz = vz;
    vx = gupxx * fx + gupxy * fy + gupxz * fz;
    vy = gupxy * fx + gupyy * fy + gupyz * fz;
    vz = gupxz * fx + gupyz * fy + gupzz * fz;

    double f = 1.0 / chipn1;

    // normalize v
    fx = gxx * vx * vx + gyy * vy * vy + gzz * vz * vz +
         (gxy * vx * vy + gxz * vx * vz + gyz * vy * vz) * 2.0;
    fx = sqrt(fx * f);
    vx /= fx; vy /= fx; vz /= fx;

    // orthogonalize u w.r.t. v
    fx = gxx * vx * ux + gxy * vx * uy + gxz * vx * uz +
         gxy * vy * ux + gyy * vy * uy + gyz * vy * uz +
         gxz * vz * ux + gyz * vz * uy + gzz * vz * uz;
    fx *= f;
    ux -= fx * vx; uy -= fx * vy; uz -= fx * vz;

    // normalize u
    fx = gxx * ux * ux + gyy * uy * uy + gzz * uz * uz +
         (gxy * ux * uy + gxz * ux * uz + gyz * uy * uz) * 2.0;
    fx = sqrt(fx * f);
    ux /= fx; uy /= fx; uz /= fx;

    // orthogonalize w w.r.t. v
    fx = gxx * vx * wx + gxy * vx * wy + gxz * vx * wz +
         gxy * vy * wx + gyy * vy * wy + gyz * vy * wz +
         gxz * vz * wx + gyz * vz * wy + gzz * vz * wz;
    fx *= f;
    wx -= fx * vx; wy -= fx * vy; wz -= fx * vz;

    // orthogonalize w w.r.t. u
    fx = gxx * ux * wx + gxy * ux * wy + gxz * ux * wz +
         gxy * uy * wx + gyy * uy * wy + gyz * uy * wz +
         gxz * uz * wx + gyz * uz * wy + gzz * uz * wz;
    fx *= f;
    wx -= fx * ux; wy -= fx * uy; wz -= fx * uz;

    // normalize w
    fx = gxx * wx * wx + gyy * wy * wy + gzz * wz * wz +
         (gxy * wx * wy + gxz * wx * wz + gyz * wy * wz) * 2.0;
    fx = sqrt(fx * f);
    wx /= fx; wy /= fx; wz /= fx;

    // E_i (lower index with metric, raised by chipn1)
    double HEx = (gxx * Ex + gxy * Ey + gxz * Ez) * chipn1;
    double HEy = (gxy * Ex + gyy * Ey + gyz * Ez) * chipn1;
    double HEz = (gxz * Ex + gyz * Ey + gzz * Ez) * chipn1;

    // sqrt(gamma) * r x B
    f = sqrt(f);
    double f3 = f * f * f; // f^3

    // sqrt(gamma) * r x B
    double HBx = (vy * Bz - vz * By) * f3;
    double HBy = (vz * Bx - vx * Bz) * f3;
    double HBz = (vx * By - vy * Bx) * f3;

    // m = (phi - i theta)/sqrt(2) (tetradtype != 1)
    // real part: (HEx-HBx)*ux + (HEy-HBy)*uy + (HEz-HBz)*uz
    Rphi2 =  (HEx - HBx) * ux + (HEy - HBy) * uy + (HEz - HBz) * uz;
    // imaginary part: (HEx-HBx)*wx + (HEy-HBy)*wy + (HEz-HBz)*wz
    Iphi2 =  (HEx - HBx) * wx + (HEy - HBy) * wy + (HEz - HBz) * wz;

    Rphi2 *= 0.5;
    Iphi2 *= 0.5;
}

#endif /* GETNPEM2_GPU_CUH */
