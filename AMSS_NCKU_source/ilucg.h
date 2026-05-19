
#ifndef ILUCG_H
#define ILUCG_H

#ifdef fortran1
#define f_ilucg ilucg
#endif
#ifdef fortran2
#define f_ilucg ILUCG
#endif
#ifdef fortran3
#define f_ilucg ilucg_
#endif

extern "C"
{
	void f_ilucg(const int &N,
				 const int *IA, const int *JA, const float *A,
				 const float *B, float *X,
				 int *ITEMP, float *RTEMP,
				 const float &EPS, const int &ITER, int &ISTATUS);
}

#endif /* ILUCG_H */
