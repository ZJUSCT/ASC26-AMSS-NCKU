#ifndef SHELLFUNCTIONS_GPU_CUH
#define SHELLFUNCTIONS_GPU_CUH

#include <cmath>

// ============================================================
// Shell coordinate parameters (Cartesian identity)
// ============================================================

__device__ __forceinline__
void d_shellcordpar(float &A, float &B, float &r0, float &eps)
{
    A   = 1.0;
    B   = 0.0;
    r0  = 0.0;
    eps = 1.0;
}

// ============================================================
// Coordinate mapping: R -> Cartesian r
// ============================================================

__device__ __forceinline__
float d_getcartr_scalar(float R_val)
{
    float A, B, r0, eps;
    d_shellcordpar(A, B, r0, eps);
    float f = R_val + B;
    float AAsq = A * A;
    float BBsq = B * B;
    float AAe  = AAsq - BBsq / eps;
    return r0 + (A * f - B * sqrt(AAsq + (f * f - BBsq) / eps)) / AAe;
}

// ============================================================
// dR / d(cartesian r)
// ============================================================

__device__ __forceinline__
float d_getdRdcartr_scalar(float R_val, float cartr_val)
{
    (void)R_val;
    float A, B, r0, eps;
    d_shellcordpar(A, B, r0, eps);
    float cmr = cartr_val - r0;
    return A + B * cmr / sqrt(eps * eps + eps * cmr * cmr);
}

// ============================================================
// d^2 R / d(cartesian r)^2
// ============================================================

__device__ __forceinline__
float d_getdRdcartrcartr_scalar(float R_val, float cartr_val)
{
    (void)R_val;
    float A, B, r0, eps;
    d_shellcordpar(A, B, r0, eps);
    float cmr = cartr_val - r0;
    float den = sqrt(eps + cmr * cmr);
    return B * sqrt(eps) / (den * den * den);
}

// ============================================================
// Face coordinate getters: (rho, sigma, R) -> (x, y, z)
// ============================================================

__device__ __forceinline__
void d_zp_getxyz(float rho_val, float sigma_val, float R_val,
                 float &x, float &y, float &z)
{
    float cartr   = d_getcartr_scalar(R_val);
    float tgrho   = tan(rho_val);
    float tgsigma = tan(sigma_val);
    float invden  = 1.0 / sqrt(1.0 + tgrho * tgrho + tgsigma * tgsigma);
    z = cartr * invden;
    x = z * tgrho;
    y = z * tgsigma;
}

__device__ __forceinline__
void d_zm_getxyz(float rho_val, float sigma_val, float R_val,
                 float &x, float &y, float &z)
{
    float cartr   = d_getcartr_scalar(R_val);
    float tgrho   = tan(rho_val);
    float tgsigma = tan(sigma_val);
    float invden  = 1.0 / sqrt(1.0 + tgrho * tgrho + tgsigma * tgsigma);
    z = -cartr * invden;
    x = z * tgrho;
    y = z * tgsigma;
}

__device__ __forceinline__
void d_yp_getxyz(float rho_val, float sigma_val, float R_val,
                 float &x, float &y, float &z)
{
    float cartr   = d_getcartr_scalar(R_val);
    float tgrho   = tan(rho_val);
    float tgsigma = tan(sigma_val);
    float invden  = 1.0 / sqrt(1.0 + tgrho * tgrho + tgsigma * tgsigma);
    y = cartr * invden;
    x = y * tgrho;
    z = y * tgsigma;
}

__device__ __forceinline__
void d_ym_getxyz(float rho_val, float sigma_val, float R_val,
                 float &x, float &y, float &z)
{
    float cartr   = d_getcartr_scalar(R_val);
    float tgrho   = tan(rho_val);
    float tgsigma = tan(sigma_val);
    float invden  = 1.0 / sqrt(1.0 + tgrho * tgrho + tgsigma * tgsigma);
    y = -cartr * invden;
    x = y * tgrho;
    z = y * tgsigma;
}

__device__ __forceinline__
void d_xp_getxyz(float rho_val, float sigma_val, float R_val,
                 float &x, float &y, float &z)
{
    float cartr   = d_getcartr_scalar(R_val);
    float tgrho   = tan(rho_val);
    float tgsigma = tan(sigma_val);
    float invden  = 1.0 / sqrt(1.0 + tgrho * tgrho + tgsigma * tgsigma);
    x = cartr * invden;
    y = x * tgrho;
    z = x * tgsigma;
}

__device__ __forceinline__
void d_xm_getxyz(float rho_val, float sigma_val, float R_val,
                 float &x, float &y, float &z)
{
    float cartr   = d_getcartr_scalar(R_val);
    float tgrho   = tan(rho_val);
    float tgsigma = tan(sigma_val);
    float invden  = 1.0 / sqrt(1.0 + tgrho * tgrho + tgsigma * tgsigma);
    x = -cartr * invden;
    y = x * tgrho;
    z = x * tgsigma;
}

// ============================================================
// Common helper: second derivatives of R w.r.t. Cartesian coords
// ============================================================

__device__ __forceinline__
void d_compute_dR_second_derivs(
    float x, float y, float z,
    float srt, float dRdcartr, float dRdcartrcartr,
    float &dRdxx, float &dRdxy, float &dRdxz,
    float &dRdyy, float &dRdyz, float &dRdzz)
{
    float srt2 = srt * srt;
    float srt3 = srt2 * srt;
    dRdxx = dRdcartrcartr * x * x / srt2 + dRdcartr * (y * y + z * z) / srt3;
    dRdxy = dRdcartrcartr * x * y / srt2 - dRdcartr * (x * y) / srt3;
    dRdxz = dRdcartrcartr * x * z / srt2 - dRdcartr * (x * z) / srt3;
    dRdyy = dRdcartrcartr * y * y / srt2 + dRdcartr * (x * x + z * z) / srt3;
    dRdyz = dRdcartrcartr * y * z / srt2 - dRdcartr * (y * z) / srt3;
    dRdzz = dRdcartrcartr * z * z / srt2 + dRdcartr * (x * x + y * y) / srt3;
}

// ============================================================
// Jacobian for xp / xm faces
// ============================================================

__device__ __forceinline__
void d_xpm_getjacobian(
    float x, float y, float z, float R_val,
    float &drhodx,  float &drhody,  float &drhodz,
    float &dsigmadx, float &dsigmady, float &dsigmadz,
    float &dRdx,     float &dRdy,     float &dRdz,
    float &drhodxx,  float &drhodxy,  float &drhodxz,
    float &drhodyy,  float &drhodyz,  float &drhodzz,
    float &dsigmadxx, float &dsigmadxy, float &dsigmadxz,
    float &dsigmadyy, float &dsigmadyz, float &dsigmadzz,
    float &dRdxx,    float &dRdxy,    float &dRdxz,
    float &dRdyy,    float &dRdyz,    float &dRdzz)
{
    float cartr_val = d_getcartr_scalar(R_val);
    float dRdcartr     = d_getdRdcartr_scalar(R_val, cartr_val);
    float dRdcartrcartr = d_getdRdcartrcartr_scalar(R_val, cartr_val);

    float xxyy = x * x + y * y;
    float xxzz = x * x + z * z;
    float srt  = sqrt(xxyy + z * z);

    dRdx = x / srt * dRdcartr;
    dRdy = y / srt * dRdcartr;
    dRdz = z / srt * dRdcartr;

    drhodx  = -y / xxyy;
    drhody  =  x / xxyy;
    drhodz  = 0.0;
    dsigmadx = -z / xxzz;
    dsigmady = 0.0;
    dsigmadz =  x / xxzz;

    d_compute_dR_second_derivs(x, y, z, srt, dRdcartr, dRdcartrcartr,
                               dRdxx, dRdxy, dRdxz, dRdyy, dRdyz, dRdzz);

    float xxyy2 = xxyy * xxyy;
    float xxzz2 = xxzz * xxzz;

    drhodxx  =  2.0 * x * y / xxyy2;
    drhodxy  = (-x * x + y * y) / xxyy2;
    drhodxz  = 0.0;
    drhodyy  = -drhodxx;
    drhodyz  = 0.0;
    drhodzz  = 0.0;

    dsigmadxx =  2.0 * x * z / xxzz2;
    dsigmadxy = 0.0;
    dsigmadxz = (-x * x + z * z) / xxzz2;
    dsigmadyy = 0.0;
    dsigmadyz = 0.0;
    dsigmadzz = -dsigmadxx;
}

// ============================================================
// Jacobian for yp / ym faces
// ============================================================

__device__ __forceinline__
void d_ypm_getjacobian(
    float x, float y, float z, float R_val,
    float &drhodx,  float &drhody,  float &drhodz,
    float &dsigmadx, float &dsigmady, float &dsigmadz,
    float &dRdx,     float &dRdy,     float &dRdz,
    float &drhodxx,  float &drhodxy,  float &drhodxz,
    float &drhodyy,  float &drhodyz,  float &drhodzz,
    float &dsigmadxx, float &dsigmadxy, float &dsigmadxz,
    float &dsigmadyy, float &dsigmadyz, float &dsigmadzz,
    float &dRdxx,    float &dRdxy,    float &dRdxz,
    float &dRdyy,    float &dRdyz,    float &dRdzz)
{
    float cartr_val = d_getcartr_scalar(R_val);
    float dRdcartr     = d_getdRdcartr_scalar(R_val, cartr_val);
    float dRdcartrcartr = d_getdRdcartrcartr_scalar(R_val, cartr_val);

    float xxyy = x * x + y * y;
    float yyzz = y * y + z * z;
    float srt  = sqrt(xxyy + z * z);

    dRdx = x / srt * dRdcartr;
    dRdy = y / srt * dRdcartr;
    dRdz = z / srt * dRdcartr;

    drhodx  =  y / xxyy;
    drhody  = -x / xxyy;
    drhodz  = 0.0;
    dsigmadx = 0.0;
    dsigmady = -z / yyzz;
    dsigmadz =  y / yyzz;

    d_compute_dR_second_derivs(x, y, z, srt, dRdcartr, dRdcartrcartr,
                               dRdxx, dRdxy, dRdxz, dRdyy, dRdyz, dRdzz);

    float xxyy2 = xxyy * xxyy;
    float yyzz2 = yyzz * yyzz;

    drhodxx  = -2.0 * x * y / xxyy2;
    drhodxy  = (x * x - y * y) / xxyy2;
    drhodxz  = 0.0;
    drhodyy  = -drhodxx;
    drhodyz  = 0.0;
    drhodzz  = 0.0;

    dsigmadxx = 0.0;
    dsigmadxy = 0.0;
    dsigmadxz = 0.0;
    dsigmadyy =  2.0 * y * z / yyzz2;
    dsigmadyz = (-y * y + z * z) / yyzz2;
    dsigmadzz = -dsigmadyy;
}

// ============================================================
// Jacobian for zp / zm faces
// ============================================================

__device__ __forceinline__
void d_zpm_getjacobian(
    float x, float y, float z, float R_val,
    float &drhodx,  float &drhody,  float &drhodz,
    float &dsigmadx, float &dsigmady, float &dsigmadz,
    float &dRdx,     float &dRdy,     float &dRdz,
    float &drhodxx,  float &drhodxy,  float &drhodxz,
    float &drhodyy,  float &drhodyz,  float &drhodzz,
    float &dsigmadxx, float &dsigmadxy, float &dsigmadxz,
    float &dsigmadyy, float &dsigmadyz, float &dsigmadzz,
    float &dRdxx,    float &dRdxy,    float &dRdxz,
    float &dRdyy,    float &dRdyz,    float &dRdzz)
{
    float cartr_val = d_getcartr_scalar(R_val);
    float dRdcartr     = d_getdRdcartr_scalar(R_val, cartr_val);
    float dRdcartrcartr = d_getdRdcartrcartr_scalar(R_val, cartr_val);

    float xxzz = x * x + z * z;
    float yyzz = y * y + z * z;
    float srt  = sqrt(xxzz + y * y);

    dRdx = x / srt * dRdcartr;
    dRdy = y / srt * dRdcartr;
    dRdz = z / srt * dRdcartr;

    drhodx  =  z / xxzz;
    drhody  = 0.0;
    drhodz  = -x / xxzz;
    dsigmadx = 0.0;
    dsigmady =  z / yyzz;
    dsigmadz = -y / yyzz;

    d_compute_dR_second_derivs(x, y, z, srt, dRdcartr, dRdcartrcartr,
                               dRdxx, dRdxy, dRdxz, dRdyy, dRdyz, dRdzz);

    float xxzz2 = xxzz * xxzz;
    float yyzz2 = yyzz * yyzz;

    drhodxx  = -2.0 * x * z / xxzz2;
    drhodxy  = 0.0;
    drhodxz  = (x * x - z * z) / xxzz2;
    drhodyy  = 0.0;
    drhodyz  = 0.0;
    drhodzz  = -drhodxx;

    dsigmadxx = 0.0;
    dsigmadxy = 0.0;
    dsigmadxz = 0.0;
    dsigmadyy = -2.0 * y * z / yyzz2;
    dsigmadyz = (y * y - z * z) / yyzz2;
    dsigmadzz = -dsigmadyy;
}

#endif // SHELLFUNCTIONS_GPU_CUH
