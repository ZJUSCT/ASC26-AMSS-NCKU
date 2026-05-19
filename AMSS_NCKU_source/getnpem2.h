
#ifndef GETNPEM2_H
#define GETNPEM2_H

#ifdef fortran1
#define f_getnpem2 getnpem2
#define f_getnpem2_point getnpem2_point
#define f_getnpem1_point getnpem1_point
#define f_getnpem2_ss getnpem2_ss
#define f_getnpem1 getnpem1
#define f_getnpem1_ss getnpem1_ss
#endif
#ifdef fortran2
#define f_getnpem2 GETNPEM2
#define f_getnpem2_point GETNPEM2_POINT
#define f_getnpem1_point GETNPEM1_POINT
#define f_getnpem2_ss GETNPEM2_SS
#define f_getnpem1 GETNPEM1
#define f_getnpem1_ss GETNPEM1_SS
#endif
#ifdef fortran3
#define f_getnpem2 getnpem2_
#define f_getnpem2_point getnpem2_point_
#define f_getnpem1_point getnpem1_point_
#define f_getnpem2_ss getnpem2_ss_
#define f_getnpem1 getnpem1_
#define f_getnpem1_ss getnpem1_ss_
#endif

extern "C"
{
        void f_getnpem2(int *, float *, float *, float *,
                        float *, float *, float *, float *, float *, float *, float *,
                        float *, float *, float *, float *, float *, float *,
                        float *, float *, int &);
}

extern "C"
{
        void f_getnpem2_point(float &, float &, float &,
                              float &, float &, float &, float &, float &, float &, float &,
                              float &, float &, float &, float &, float &, float &,
                              float &, float &);
}

extern "C"
{
        void f_getnpem2_ss(int *, float *, float *, float *, float *, float *, float *,
                           float *, float *, float *,
                           float *, float *, float *,
                           float *, float *, float *,
                           float *, float *, float *, float *, float *, float *,
                           float *, float *, float *, float *, float *, float *,
                           float *, float *, float *, float *, float *, float *,
                           float *, float *, float *, float *, float *, float *, float *,
                           float *, float *, float *, float *, float *, float *,
                           float *, float *, int &, int &);
}

extern "C"
{
        void f_getnpem1(int *, float *, float *, float *,
                        float *, float *, float *, float *, float *, float *, float *,
                        float *, float *, float *, float *, float *, float *,
                        float *, float *, int &);
}

extern "C"
{
        void f_getnpem1_ss(int *, float *, float *, float *, float *, float *, float *,
                           float *, float *, float *,
                           float *, float *, float *,
                           float *, float *, float *,
                           float *, float *, float *, float *, float *, float *,
                           float *, float *, float *, float *, float *, float *,
                           float *, float *, float *, float *, float *, float *,
                           float *, float *, float *, float *, float *, float *, float *,
                           float *, float *, float *, float *, float *, float *,
                           float *, float *, int &, int &);
}

extern "C"
{
        void f_getnpem1_point(float &, float &, float &,
                              float &, float &, float &, float &, float &, float &, float &,
                              float &, float &, float &, float &, float &, float &,
                              float &, float &);
}

// GPU launch wrappers for EM Newman-Penrose scalars
void gpu_getnpem2_launch(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_chi,
    const float* d_dxx, const float* d_gxy, const float* d_gxz,
    const float* d_dyy, const float* d_gyz, const float* d_dzz,
    const float* d_Ex, const float* d_Ey, const float* d_Ez,
    const float* d_Bx, const float* d_By, const float* d_Bz,
    float* d_Rphi2, float* d_Iphi2,
    int symmetry
);

void gpu_getnpem1_launch(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_chi,
    const float* d_dxx, const float* d_gxy, const float* d_gxz,
    const float* d_dyy, const float* d_gyz, const float* d_dzz,
    const float* d_Ex, const float* d_Ey, const float* d_Ez,
    const float* d_Bx, const float* d_By, const float* d_Bz,
    float* d_Rphi1, float* d_Iphi1,
    int symmetry
);

#endif /* GETNPEM2_H */
