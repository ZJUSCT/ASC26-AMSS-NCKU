
#ifndef DERIVATIVES
#define DERIVATIVES

#ifdef fortran1
#define f_fderivs fderivs
#define f_fderivs_sh fderivs_sh
#define f_fderivs_shc fderivs_shc
#define f_fdderivs_shc fdderivs_shc
#define f_fdderivs fdderivs
#endif
#ifdef fortran2
#define f_fderivs FDERIVS
#define f_fderivs_sh FDERIVS_SH
#define f_fderivs_shc FDERIVS_SHC
#define f_fdderivs_shc FDDERIVS_SHC
#define f_fdderivs FDDERIVS
#endif
#ifdef fortran3
#define f_fderivs fderivs_
#define f_fderivs_sh fderivs_sh_
#define f_fderivs_shc fderivs_shc_
#define f_fdderivs_shc fdderivs_shc_
#define f_fdderivs fdderivs_
#endif

extern "C"
{
	void f_fderivs(int *, float *,
				   float *, float *, float *,
				   float *, float *, float *,
				   float &, float &, float &, int &, int &);
}

extern "C"
{
	void f_fderivs_sh(int *, float *,
					  float *, float *, float *,
					  float *, float *, float *,
					  float &, float &, float &, int &, int &, int &);
}

extern "C"
{
	void f_fderivs_shc(int *, float *,
					   float *, float *, float *,
					   float *, float *, float *,
					   float &, float &, float &, int &, int &, int &,
					   float *, float *, float *,
					   float *, float *, float *,
					   float *, float *, float *);
}

extern "C"
{
	void f_fdderivs_shc(int *, float *,
						float *, float *, float *, float *, float *, float *,
						float *, float *, float *,
						float &, float &, float &, int &, int &, int &,
						float *, float *, float *,
						float *, float *, float *,
						float *, float *, float *,
						float *, float *, float *, float *, float *, float *,
						float *, float *, float *, float *, float *, float *,
						float *, float *, float *, float *, float *, float *);
}

extern "C"
{
	void f_fdderivs(int *, float *,
					float *, float *, float *, float *, float *, float *,
					float *, float *, float *,
					float &, float &, float &, int &, int &);
}

#ifdef __CUDACC__
#include <cuda_runtime.h>
// GPU launch functions for shell coordinate derivatives and KO dissipation
void gpu_fderivs_sh_launch(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const float* f,
    float* fx, float* fy, float* fz,
    const float* X, const float* Y, const float* Z,
    float SYM1, float SYM2, float SYM3,
    int symmetry, int onoff, int sst);

void gpu_fdderivs_sh_launch(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const float* f,
    float* fxx, float* fxy, float* fxz,
    float* fyy, float* fyz, float* fzz,
    const float* X, const float* Y, const float* Z,
    float SYM1, float SYM2, float SYM3,
    int symmetry, int onoff, int sst);

void gpu_kodis_sh_launch(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const float* f,
    float* f_rhs,
    const float* X, const float* Y, const float* Z,
    float SYM1, float SYM2, float SYM3,
    int symmetry, float eps, int sst);

void gpu_kodis_shor_launch(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const float* f,
    float* f_rhs,
    const float* X, const float* Y, const float* Z,
    float SYM1, float SYM2, float SYM3,
    int symmetry, float eps, int sst);

void gpu_kodis_shcr_launch(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const float* f,
    float* f_rhs,
    const float* X, const float* Y, const float* Z,
    float SYM1, float SYM2, float SYM3,
    int symmetry, float eps, int sst);

void gpu_kodis_sh_new_launch(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const float* f,
    float* f_rhs,
    const float* X, const float* Y, const float* Z,
    float SYM1, float SYM2, float SYM3,
    int symmetry, float eps, int sst);
#endif /* __CUDACC__ */

#endif /* DERIVATIVES */
