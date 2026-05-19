
#ifndef SCALAR_RHS_H
#define SCALAR_RHS_H

#include <cuda_runtime_api.h>

#ifdef fortran1
#define f_compute_rhs_scalar compute_rhs_scalar
#define f_compute_rhs_scalar_ss compute_rhs_scalar_ss
#endif
#ifdef fortran2
#define f_compute_rhs_scalar COMPUTE_RHS_SCALAR
#define f_compute_rhs_scalar_ss COMPUTE_RHS_SCALAR_SS
#endif
#ifdef fortran3
#define f_compute_rhs_scalar compute_rhs_scalar_
#define f_compute_rhs_scalar_ss compute_rhs_scalar_ss_
#endif
extern "C"
{
	int f_compute_rhs_scalar(int *, float &, float *, float *, float *, // ex,T,X,Y,Z
							 float *, float *,							// Sphi,Spi
							 float *, float *,							// Sphi_rhs,Spi_rhs
							 int &, int &, float &);
}

extern "C"
{
	int f_compute_rhs_scalar_ss(int *, float &, float *, float *, float *,				// ex,T,rho,sigma,R
								float *, float *, float *,								// X,Y,Z
								float *, float *, float *,								// drhodx,drhody,drhodz
								float *, float *, float *,								// dsigmadx,dsigmady,dsigmadz
								float *, float *, float *,								// dRdx,dRdy,dRdz
								float *, float *, float *, float *, float *, float *, // drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz
								float *, float *, float *, float *, float *, float *, // dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz
								float *, float *, float *, float *, float *, float *, // dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz
								float *, float *,											// Sphi,Spi
								float *, float *,											// Sphi_rhs,Spi_rhs
								int &, int &, float &, int &);
}

void gpu_compute_rhs_scalar_launch(cudaStream_t& stream, int* ex, int* pex, float T,
								   float* X, float* Y, float* Z,
								   float* Sphi, float* Spi,
								   float* Sphi_rhs, float* Spi_rhs,
								   int symmetry, int lev, float eps);

void gpu_compute_rhs_scalar_ss_launch(cudaStream_t& stream, int* ex, int* pex, float T,
									  float* crho, float* sigma, float* R,
									  float* x, float* y, float* z,
									  float* drhodx, float* drhody, float* drhodz,
									  float* dsigmadx, float* dsigmady, float* dsigmadz,
									  float* dRdx, float* dRdy, float* dRdz,
									  float* drhodxx, float* drhodxy, float* drhodxz,
									  float* drhodyy, float* drhodyz, float* drhodzz,
									  float* dsigmadxx, float* dsigmadxy, float* dsigmadxz,
									  float* dsigmadyy, float* dsigmadyz, float* dsigmadzz,
									  float* dRdxx, float* dRdxy, float* dRdxz,
									  float* dRdyy, float* dRdyz, float* dRdzz,
									  float* Sphi, float* Spi,
									  float* Sphi_rhs, float* Spi_rhs,
									  int symmetry, int lev, float eps, int sst);
#endif /* SCALAR_RHS_H */
