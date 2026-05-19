
#ifndef FADMQUANTITES_H
#define FADMQUANTITES_H

#ifdef fortran1
#define f_admmass_bssn admmass_bssn
#define f_admmass_bssn_ss admmass_bssn_ss
#define f_admmomentum_bssn admmomentum_bssn
#endif
#ifdef fortran2
#define f_admmass_bssn ADMMASS_BSSN
#define f_admmass_bssn_ss ADMMASS_BSSN_SS
#define f_admmomentum_bssn ADMMOMENTUM_BSSN
#endif
#ifdef fortran3
#define f_admmass_bssn admmass_bssn_
#define f_admmass_bssn_ss admmass_bssn_ss_
#define f_admmomentum_bssn admmomentum_bssn_
#endif

extern "C"
{
	void f_admmass_bssn(int *, float *, float *, float *,
						float *, float *,
						float *, float *, float *, float *, float *, float *,
						float *, float *, float *, float *, float *, float *,
						float *, float *, float *,
						float *, float *, float *,
						int &);
}

extern "C"
{
	void f_admmass_bssn_ss(int *, float *, float *, float *,
						   float *, float *, float *,
						   float *, float *, float *,
						   float *, float *, float *,
						   float *, float *, float *,
						   float *, float *, float *, float *, float *, float *,
						   float *, float *, float *, float *, float *, float *,
						   float *, float *, float *, float *, float *, float *,
						   float *, float *,
						   float *, float *, float *, float *, float *, float *,
						   float *, float *, float *, float *, float *, float *,
						   float *, float *, float *,
						   float *, float *, float *,
						   int &, int &);
}

extern "C"
{
	void f_admmomentum_bssn(int *, float *, float *, float *,
							float *, float *,
							float *, float *, float *, float *, float *, float *,
							float *, float *, float *, float *, float *, float *,
							float *, float *, float *,
							float *, float *, float *,
							float *, float *, float *, float *, float *, float *);
}

void gpu_admmass_bssn_launch(
    cudaStream_t stream, const int ext[3], const int pext[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* chi, const float* trK,
    const float* dxx, const float* gxy, const float* gxz,
    const float* dyy, const float* gyz, const float* dzz,
    const float* Axx, const float* Axy, const float* Axz,
    const float* Ayy, const float* Ayz, const float* Azz,
    const float* Gamx, const float* Gamy, const float* Gamz,
    float* massx, float* massy, float* massz,
    int symmetry
);

void gpu_admmomentum_bssn_launch(
    cudaStream_t stream, const int ext[3], const int pext[3],
    const float* chi, const float* trK,
    const float* dxx, const float* gxy, const float* gxz,
    const float* dyy, const float* gyz, const float* dzz,
    const float* Axx, const float* Axy, const float* Axz,
    const float* Ayy, const float* Ayz, const float* Azz,
    float* pxx, float* pxy, float* pxz,
    float* pyy, float* pyz, float* pzz
);

#endif /* FADMQUANTITES_H */
