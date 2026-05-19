
#ifndef ENFORCE_ALGEBRA_H
#define ENFORCE_ALGEBRA_H

#ifdef fortran1
#define f_enforce_ag enforce_ag
#define f_enforce_ga enforce_ga
#endif
#ifdef fortran2
#define f_enforce_ag ENFORCE_AG
#define f_enforce_ga ENFORCE_GA
#endif
#ifdef fortran3
#define f_enforce_ag enforce_ag_
#define f_enforce_ga enforce_ga_
#endif

extern "C"
{
	void f_enforce_ag(int *,
					  float *, float *, float *, float *, float *, float *,
					  float *, float *, float *, float *, float *, float *);
}
extern "C"
{
	void f_enforce_ga(int *,
					  float *, float *, float *, float *, float *, float *,
					  float *, float *, float *, float *, float *, float *);
}

void gpu_enforce_ga_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    float* d_dxx, float* d_gxy, float* d_gxz,
    float* d_dyy, float* d_gyz, float* d_dzz,
    float* d_Axx, float* d_Axy, float* d_Axz,
    float* d_Ayy, float* d_Ayz, float* d_Azz
);

void gpu_enforce_ag_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    float* d_dxx, float* d_gxy, float* d_gxz,
    float* d_dyy, float* d_gyz, float* d_dzz,
    float* d_Axx, float* d_Axy, float* d_Axz,
    float* d_Ayy, float* d_Ayz, float* d_Azz
);

#endif /* ENFORCE_ALGEBRA_H */
