
#ifndef CPBC_H
#define CPBC_H

#include <cuda_runtime.h>

#ifdef fortran1
#define f_david_milton_extroplate_ss david_milton_extroplate_ss
#define f_david_milton_cpbc_ss david_milton_cpbc_ss
#endif
#ifdef fortran2
#define f_david_milton_extroplate_ss DAVID_MILTON_EXTROPLATE_SS
#define f_david_milton_cpbc_ss DAVID_MILTON_CPBC_SS
#endif
#ifdef fortran3
#define f_david_milton_extroplate_ss david_milton_extroplate_ss_
#define f_david_milton_cpbc_ss david_milton_cpbc_ss_
#endif
extern "C"
{
	int f_david_milton_extroplate_ss(int *, float *, float *, float *,								   // ex,crho,sigma,R
									 float *, float *, float *,										   // TZ, chi, trK
									 float *, float *, float *, float *, float *, float *,		   // gij
									 float *, float *, float *, float *, float *, float *,		   // Aij
									 float *, float *, float *,										   // Gam
									 float *, float *, float *, float *, float *, float *, float *, // Gauge
									 float &, float &);
} // zmin,zmax

// GPU launch functions
void gpu_david_milton_cpbc_ss_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    float *crho, float *sigma, float *R,
    float *x, float *y, float *z,
    float *drhodx, float *drhody, float *drhodz,
    float *dsigmadx, float *dsigmady, float *dsigmadz,
    float *dRdx, float *dRdy, float *dRdz,
    float *drhodxx, float *drhodxy, float *drhodxz, float *drhodyy, float *drhodyz, float *drhodzz,
    float *dsigmadxx, float *dsigmadxy, float *dsigmadxz, float *dsigmadyy, float *dsigmadyz, float *dsigmadzz,
    float *dRdxx, float *dRdxy, float *dRdxz, float *dRdyy, float *dRdyz, float *dRdzz,
    float xmin, float ymin, float zmin, float xmax, float ymax, float zmax,
    float *TZ, float *chi, float *trK,
    float *dxx, float *gxy, float *gxz, float *dyy, float *gyz, float *dzz,
    float *Axx, float *Axy, float *Axz, float *Ayy, float *Ayz, float *Azz,
    float *Gamx, float *Gamy, float *Gamz,
    float *Lap, float *betax, float *betay, float *betaz,
    float *dtSfx, float *dtSfy, float *dtSfz,
    float *TZ_rhs, float *chi_rhs, float *trK_rhs,
    float *gxx_rhs, float *gxy_rhs, float *gxz_rhs,
    float *gyy_rhs, float *gyz_rhs, float *gzz_rhs,
    float *Axx_rhs, float *Axy_rhs, float *Axz_rhs,
    float *Ayy_rhs, float *Ayz_rhs, float *Azz_rhs,
    float *Gamx_rhs, float *Gamy_rhs, float *Gamz_rhs,
    float *Lap_rhs, float *betax_rhs, float *betay_rhs, float *betaz_rhs,
    float *dtSfx_rhs, float *dtSfy_rhs, float *dtSfz_rhs,
    float *pGamxxx, float *pGamxxy, float *pGamxxz,
    float *pGamxyy, float *pGamxyz, float *pGamxzz,
    float *pGamyxx, float *pGamyxy, float *pGamyxz,
    float *pGamyyy, float *pGamyyz, float *pGamyzz,
    float *pGamzxx, float *pGamzxy, float *pGamzxz,
    float *pGamzyy, float *pGamzyz, float *pGamzzz,
    float *Rxx, float *Rxy, float *Rxz,
    float *Ryy, float *Ryz, float *Rzz,
    float *Gmxcon, float *Gmycon, float *Gmzcon,
    int Symmetry, float eps, int sst,
    bool has_outer);

void gpu_david_milton_extroplate_ss_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    float *crho, float *sigma, float *R,
    float *TZ, float *chi, float *trK,
    float *dxx, float *gxy, float *gxz,
    float *dyy, float *gyz, float *dzz,
    float *Axx, float *Axy, float *Axz,
    float *Ayy, float *Ayz, float *Azz,
    float *Gmx, float *Gmy, float *Gmz,
    float *Lap, float *betax, float *betay, float *betaz,
    float *dtSfx, float *dtSfy, float *dtSfz,
    float zmin, float zmax,
    bool has_outer);

extern "C"
{
	int f_david_milton_cpbc_ss(int *, float *, float *, float *,									 // ex,crho,sigma,R
							   float *, float *, float *,										 // x,y,z
							   float *, float *, float *,										 // drhodx,drhody,drhodz
							   float *, float *, float *,										 // dsigmadx,dsigmady,dsigmadz
							   float *, float *, float *,										 // dRdx,dRdy,dRdz
							   float *, float *, float *, float *, float *, float *,			 // drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz
							   float *, float *, float *, float *, float *, float *,			 // dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz
							   float *, float *, float *, float *, float *, float *,			 // dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz
							   float &, float &, float &, float &, float &, float &,			 // xmin,ymin,zmin,xmax,ymax,zmax
							   float *, float *, float *,										 // TZ,chi, trK
							   float *, float *, float *, float *, float *, float *,			 // gij
							   float *, float *, float *, float *, float *, float *,			 // Aij
							   float *, float *, float *,										 // Gam
							   float *, float *, float *, float *, float *, float *, float *, // Gauge
							   float *, float *, float *,										 // TZ, chi, trK
							   float *, float *, float *, float *, float *, float *,			 // gij
							   float *, float *, float *, float *, float *, float *,			 // Aij
							   float *, float *, float *,										 // Gam
							   float *, float *, float *, float *, float *, float *, float *, // Gauge
							   float *, float *, float *, float *, float *, float *,			 // Christoffel
							   float *, float *, float *, float *, float *, float *,			 // Christoffel
							   float *, float *, float *, float *, float *, float *,			 // Christoffel
							   float *, float *, float *, float *, float *, float *,			 // Ricci
							   float *, float *, float *,										 // Gama constraint
							   int &, float &, int &);
} // Symmetry, eps, sst
#endif /* CPBC_H */
