
#ifndef PROLONGRESTRICT_H
#define PROLONGRESTRICT_H

#ifdef fortran1
#define f_prolong3 prolong3
#define f_prolongmix3 prolongmix3
#define f_prolongcopy3 prolongcopy3
#define f_restrict3 restrict3
#endif

#ifdef fortran2
#define f_prolong3 PROLONG3
#define f_prolongmix3 PROLONGMIX3
#define f_prolongcopy3 PROLONGCOPY3
#define f_restrict3 RESTRICT3
#endif

#ifdef fortran3
#define f_prolong3 prolong3_
#define f_prolongmix3 prolongmix3_
#define f_prolongcopy3 prolongcopy3_
#define f_restrict3 restrict3_
#endif

extern "C"
{
	int f_prolong3(int &, float *, float *, int *, float *,
				   float *, float *, int *, float *,
				   float *, float *, float *, int &);
}

extern "C"
{
	void f_restrict3(int &, float *, float *, int *, float *,
					 float *, float *, int *, float *,
					 float *, float *, float *, int &);
}

extern "C"
{
	int f_prolongmix3(int &, float *, float *, int *, float *,
					  float *, float *, int *, float *,
					  float *, float *, float *, int &,
					  float *, float *);
}

extern "C"
{
	int f_prolongcopy3(int &, float *, float *, int *, float *,
					   float *, float *, int *, float *,
					   float *, float *, float *, int &);
}

#include "gpu_fusion.h"

void gpu_prolong3_launch(
    cudaStream_t stream,
    const float* d_src_c, float* d_dst_f,
    const float* llbc, const float* uubc, const int* extc, const int* pextc,
    const float* llbf, const float* uubf, const int* extf, const int* pextf,
    const float* llbt, const float* uubt,
    const float* SoA, int Symmetry
);

void gpu_restrict3_launch(
    cudaStream_t stream,
    const float* d_src_f, float* d_dst_c,
    const float* llbc, const float* uubc, const int* extc, const int* pextc,
    const float* llbf, const float* uubf, const int* extf, const int* pextf,
    const float* llbt, const float* uubt,
    const float* SoA, int Symmetry
);

void gpu_fused_prolong3_launch(
    cudaStream_t stream,
    FusedVars vars, float* d_dst_1d,
    const float* llbc, const float* uubc, const int* extc, const int* pextc,
    const float* llbf, const float* uubf, const int* extf,
    const float* llbt, const float* uubt,
    int Symmetry
);

void gpu_fused_restrict3_launch(
    cudaStream_t stream,
    FusedVars vars, float* d_dst_1d,
    const float* llbc, const float* uubc, const int* extc,
    const float* llbf, const float* uubf, const int* extf, const int* pextf,
    const float* llbt, const float* uubt,
    int Symmetry
);

void gpu_prolongcopy3_launch(
    cudaStream_t stream,
    const float* d_src_c, float* d_dst_f,
    const float* llbc, const float* uubc, const int* extc, const int* pextc,
    const float* llbf, const float* uubf, const int* extf, const int* pextf,
    const float* llbt, const float* uubt,
    const float* SoA, int Symmetry
);

void gpu_prolongmix3_launch(
    cudaStream_t stream,
    const float* d_src_f, const float* d_src_i, float* d_dst_f,
    const float* llbc, const float* uubc,
    const float* llbf, const float* uubf, const int* extf, const int* pextf,
    const int* exti,
    const float* llbp, const float* uubp,
    const float* illb, const float* iuub,
    const float* SoA, int Symmetry
);

#endif /* PROLONGRESTRICT_H */
