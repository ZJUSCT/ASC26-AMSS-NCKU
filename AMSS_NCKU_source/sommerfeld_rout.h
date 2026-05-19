
#ifndef SOMMERFELD_ROUT_H
#define SOMMERFELD_ROUT_H

#ifdef fortran1
#define f_sommerfeld_rout sommerfeld_rout
#define f_sommerfeld_routbam sommerfeld_routbam
#define f_sommerfeld_routbam_ss sommerfeld_routbam_ss
#define f_falloff_ss falloff_ss
#endif
#ifdef fortran2
#define f_sommerfeld_rout SOMMERFELD_ROUT
#define f_sommerfeld_rout SOMMERFELD_ROUTBAM
#define f_sommerfeld_rout_ss SOMMERFELD_ROUTBAM_SS
#define f_falloff_ss FALLOFF_SS
#endif
#ifdef fortran3
#define f_sommerfeld_rout sommerfeld_rout_
#define f_sommerfeld_routbam sommerfeld_routbam_
#define f_sommerfeld_routbam_ss sommerfeld_routbam_ss_
#define f_falloff_ss falloff_ss_
#endif

extern "C"
{
	void f_sommerfeld_rout(int *, float *, float *, float *,
						   float &, float &, float &, float &, float &, float &, float &, float *,
						   float *, float *, float *, float *,
						   int &, int &);
}

extern "C"
{
	void f_sommerfeld_routbam(int *, float *, float *, float *,
							  float &, float &, float &, float &, float &, float &, float *,
							  float *, float &, float *, int &);
}

extern "C"
{
	void f_sommerfeld_routbam_ss(int *, float *, float *, float *,
								 float &, float &, float &, float &, float &, float &, float *,
								 float *, float &, float *, int &);
}

extern "C"
{
	void f_falloff_ss(int *, float *, float *, float *,
					  float &, float &, float &, float &, float &, float &, float *,
					  int &, float *, int &);
}

#include <cuda_runtime.h>

void gpu_sommerfeld_rout_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    float xmin, float ymin, float zmin,
    float xmax, float ymax, float zmax,
    float dT, const float* d_chi0, const float* d_Lap0,
    const float* d_f0, float* d_f, const float SoA[3],
    int Symmetry, int precor
);

void gpu_sommerfeld_routbam_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    float xmin, float ymin, float zmin,
    float xmax, float ymax, float zmax,
    float* d_f_rhs, const float* d_f0,
    float velocity, const float SoA[3], int Symmetry
);

#include "gpu_fusion.h"

void gpu_fused_sommerfeld_rout_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    float xmin, float ymin, float zmin,
    float xmax, float ymax, float zmax,
    float dT, const float* d_chi0, const float* d_Lap0,
    FusedSommerfeldVars vars,
    int Symmetry, int precor
);

void gpu_fused_sommerfeld_routbam_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    float xmin, float ymin, float zmin,
    float xmax, float ymax, float zmax,
    FusedSommerfeldVars vars, int Symmetry
);

void gpu_sommerfeld_routbam_ss_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    float xmin, float ymin, float zmin,
    float xmax, float ymax, float zmax,
    float* d_f_rhs, const float* d_f0,
    float velocity, const float SoA[3], int Symmetry
);

void gpu_fused_sommerfeld_routbam_ss_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    float xmin, float ymin, float zmin,
    float xmax, float ymax, float zmax,
    FusedSommerfeldVars vars, int Symmetry
);

#endif /* SOMMERFELD_ROUT_H */
