#ifndef GETNPEM2_GPU_CUH
#define GETNPEM2_GPU_CUH

#include <cmath>

__device__ inline void getnpem2_point_device(
    float X, float Y, float Z,
    float chi, float dxx, float gxy, float gxz, float dyy, float gyz, float dzz,
    float Ex, float Ey, float Ez, float Bx, float By, float Bz,
    float &Rphi2, float &Iphi2
) {
    const float TINYRR = 1.0e-14;

    float gxx = dxx + 1.0;
    float gyy = dyy + 1.0;
    float gzz = dzz + 1.0;
    float chipn1 = chi + 1.0;

    // invert tilted metric
    float gupzz_denom = gxx * gyy * gzz + gxy * gyz * gxz + gxz * gxy * gyz -
                         gxz * gyy * gxz - gxy * gxy * gzz - gxx * gyz * gyz;
    float gupxx =  (gyy * gzz - gyz * gyz) / gupzz_denom;
    float gupxy = -(gxy * gzz - gyz * gxz) / gupzz_denom;
    float gupxz =  (gxy * gyz - gyy * gxz) / gupzz_denom;
    float gupyy =  (gxx * gzz - gxz * gxz) / gupzz_denom;
    float gupyz = -(gxx * gyz - gxy * gxz) / gupzz_denom;
    float gupzz =  (gxx * gyy - gxy * gxy) / gupzz_denom;

    // initialize U, V, W vectors (tetradtype == 2)
    float vx, vy, vz, ux, uy, uz, wx, wy, wz;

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
    float fx = vx, fy = vy, fz = vz;
    vx = gupxx * fx + gupxy * fy + gupxz * fz;
    vy = gupxy * fx + gupyy * fy + gupyz * fz;
    vz = gupxz * fx + gupyz * fy + gupzz * fz;

    float f = 1.0 / chipn1;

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
    float HEx = (gxx * Ex + gxy * Ey + gxz * Ez) * chipn1;
    float HEy = (gxy * Ex + gyy * Ey + gyz * Ez) * chipn1;
    float HEz = (gxz * Ex + gyz * Ey + gzz * Ez) * chipn1;

    // sqrt(gamma) * r x B
    f = sqrt(f);
    float f3 = f * f * f; // f^3

    // sqrt(gamma) * r x B
    float HBx = (vy * Bz - vz * By) * f3;
    float HBy = (vz * Bx - vx * Bz) * f3;
    float HBz = (vx * By - vy * Bx) * f3;

    // m = (phi - i theta)/sqrt(2) (tetradtype != 1)
    // real part: (HEx-HBx)*ux + (HEy-HBy)*uy + (HEz-HBz)*uz
    Rphi2 =  (HEx - HBx) * ux + (HEy - HBy) * uy + (HEz - HBz) * uz;
    // imaginary part: (HEx-HBx)*wx + (HEy-HBy)*wy + (HEz-HBz)*wz
    Iphi2 =  (HEx - HBx) * wx + (HEy - HBy) * wy + (HEz - HBz) * wz;

    Rphi2 *= 0.5;
    Iphi2 *= 0.5;
}

#endif /* GETNPEM2_GPU_CUH */
