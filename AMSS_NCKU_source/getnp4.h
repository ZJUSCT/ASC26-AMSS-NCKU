
#ifndef GETNP4_H
#define GETNP4_H

#ifdef fortran1
#define f_getnp4old getnp4old
#define f_getnp4oldscalar getnp4oldscalar
#define f_getnp4oldscalar_ss getnp4oldscalar_ss
#define f_getnp4 getnp4
#define f_getnp4_point getnp4_point
#define f_getnp4_ss getnp4_ss
#define f_getnp4old_ss getnp4old_ss
#define f_getnp4scalar getnp4scalar
#define f_getnp4scalar_ss getnp4scalar_ss
#endif
#ifdef fortran2
#define f_getnp4 GETNP4
#define f_getnp4_point GETNP4_POINT
#define f_getnp4 GETNP4OLD
#define f_getnp4scalar GETNP4OLDSCALAR
#define f_getnp4_ss GETNP4_SS
#define f_getnp4old_ss GETNP4OLD_SS
#define f_getnp4oldscalar_ss GETNP4OLDSCALAR_SS
#define f_getnp4scalar GETNP4SCALAR
#define f_getnp4scalar_ss GETNP4SCALAR_SS
#endif
#ifdef fortran3
#define f_getnp4old getnp4old_
#define f_getnp4_point getnp4_point_
#define f_getnp4oldscalar getnp4oldscalar_
#define f_getnp4oldscalar_ss getnp4oldscalar_ss_
#define f_getnp4 getnp4_
#define f_getnp4_ss getnp4_ss_
#define f_getnp4old_ss getnp4old_ss_
#define f_getnp4scalar getnp4scalar_
#define f_getnp4scalar_ss getnp4scalar_ss_
#endif

extern "C"
{
        void f_getnp4old(int *, float *, float *, float *,
                         float *, float *,
                         float *, float *, float *, float *, float *, float *,
                         float *, float *, float *, float *, float *, float *,
                         float *, float *, float *,
                         float *, float *, float *, float *,
                         float *, float *, int &);
}

extern "C"
{
        void f_getnp4old_ss(int *, float *, float *, float *, float *, float *, float *,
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
                            float *, float *, float *, float *,
                            float *, float *, int &, int &);
}

extern "C"
{
        void f_getnp4oldscalar(int *, float *, float *, float *,
                               float *, float *, float *,
                               float *, float *, float *, float *, float *, float *,
                               float *, float *, float *, float *, float *, float *,
                               float *, float *, float *,
                               float *, float *, float *, float *,
                               float *, float *, int &);
}

extern "C"
{
        void f_getnp4oldscalar_ss(int *, float *, float *, float *, float *, float *, float *,
                                  float *, float *, float *,
                                  float *, float *, float *,
                                  float *, float *, float *,
                                  float *, float *, float *, float *, float *, float *,
                                  float *, float *, float *, float *, float *, float *,
                                  float *, float *, float *, float *, float *, float *,
                                  float *, float *, float *,
                                  float *, float *, float *, float *, float *, float *,
                                  float *, float *, float *, float *, float *, float *,
                                  float *, float *, float *,
                                  float *, float *, float *, float *,
                                  float *, float *, int &, int &);
}

extern "C"
{
        void f_getnp4(int *, float *, float *, float *,
                      float *, float *,
                      float *, float *, float *, float *, float *, float *,
                      float *, float *, float *, float *, float *, float *,
                      float *, float *, float *, float *, float *, float *,
                      float *, float *, float *, float *, float *, float *,
                      float *, float *, float *, float *, float *, float *,
                      float *, float *, float *, float *, float *, float *,
                      float *, float *, int &);
}

extern "C"
{
        void f_getnp4_point(float &, float &, float &,                               // XYZ
                            float &, float &,                                         // chi,trK
                            float &, float &, float &, float &, float &, float &, // gamma_ij
                            float &, float &, float &, float &, float &, float &, // A_ij
                            float &, float &, float &,                               // chi_i
                            float &, float &, float &,                               // trK_i
                            float &, float &, float &,                               // A_ijk
                            float &, float &, float &,
                            float &, float &, float &,
                            float &, float &, float &,
                            float &, float &, float &,
                            float &, float &, float &,
                            float &, float &, float &, float &, float &, float &, // Gam_ijk
                            float &, float &, float &, float &, float &, float &,
                            float &, float &, float &, float &, float &, float &,
                            float &, float &, float &, float &, float &, float &, // R_ij
                            float &, float &);
}

extern "C"
{
        void f_getnp4_ss(int *, float *, float *, float *, float *, float *, float *,
                         float *, float *, float *,
                         float *, float *, float *,
                         float *, float *, float *,
                         float *, float *, float *, float *, float *, float *,
                         float *, float *, float *, float *, float *, float *,
                         float *, float *, float *, float *, float *, float *,
                         float *, float *,
                         float *, float *, float *, float *, float *, float *,
                         float *, float *, float *, float *, float *, float *,
                         float *, float *, float *, float *, float *, float *,
                         float *, float *, float *, float *, float *, float *,
                         float *, float *, float *, float *, float *, float *,
                         float *, float *, float *, float *, float *, float *,
                         float *, float *, int &, int &);
}

extern "C"
{
        void f_getnp4scalar(int *, float *, float *, float *,
                            float *, float *, float *,
                            float *, float *, float *, float *, float *, float *,
                            float *, float *, float *, float *, float *, float *,
                            float *, float *, float *, float *, float *, float *,
                            float *, float *, float *, float *, float *, float *,
                            float *, float *, float *, float *, float *, float *,
                            float *, float *, float *, float *, float *, float *,
                            float *, float *, int &);
}

extern "C"
{
        void f_getnp4scalar_ss(int *, float *, float *, float *, float *, float *, float *,
                               float *, float *, float *,
                               float *, float *, float *,
                               float *, float *, float *,
                               float *, float *, float *, float *, float *, float *,
                               float *, float *, float *, float *, float *, float *,
                               float *, float *, float *, float *, float *, float *,
                               float *, float *, float *,
                               float *, float *, float *, float *, float *, float *,
                               float *, float *, float *, float *, float *, float *,
                               float *, float *, float *, float *, float *, float *,
                               float *, float *, float *, float *, float *, float *,
                               float *, float *, float *, float *, float *, float *,
                               float *, float *, float *, float *, float *, float *,
                               float *, float *, int &, int &);
}

// GPU launch function (backward-compatible: GW=3, tetradtype=2)
void gpu_getnp4_launch(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_chi, const float* d_trK,
    const float* d_dxx, const float* d_gxy, const float* d_gxz,
    const float* d_dyy, const float* d_gyz, const float* d_dzz,
    const float* d_Axx, const float* d_Axy, const float* d_Axz,
    const float* d_Ayy, const float* d_Ayz, const float* d_Azz,
    const float* d_Gamxxx, const float* d_Gamxxy, const float* d_Gamxxz,
    const float* d_Gamxyy, const float* d_Gamxyz, const float* d_Gamxzz,
    const float* d_Gamyxx, const float* d_Gamyxy, const float* d_Gamyxz,
    const float* d_Gamyyy, const float* d_Gamyyz, const float* d_Gamyzz,
    const float* d_Gamzxx, const float* d_Gamzxy, const float* d_Gamzxz,
    const float* d_Gamzyy, const float* d_Gamzyz, const float* d_Gamzzz,
    const float* d_Rxx, const float* d_Rxy, const float* d_Rxz,
    const float* d_Ryy, const float* d_Ryz, const float* d_Rzz,
    float* d_Rpsi4, float* d_Ipsi4,
    int symmetry
);

// Template GPU launch function: configurable GW and tetradtype
template<int GW, int TETRAD>
void gpu_getnp4_launch_impl(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_chi, const float* d_trK,
    const float* d_dxx, const float* d_gxy, const float* d_gxz,
    const float* d_dyy, const float* d_gyz, const float* d_dzz,
    const float* d_Axx, const float* d_Axy, const float* d_Axz,
    const float* d_Ayy, const float* d_Ayz, const float* d_Azz,
    const float* d_Gamxxx, const float* d_Gamxxy, const float* d_Gamxxz,
    const float* d_Gamxyy, const float* d_Gamxyz, const float* d_Gamxzz,
    const float* d_Gamyxx, const float* d_Gamyxy, const float* d_Gamyxz,
    const float* d_Gamyyy, const float* d_Gamyyz, const float* d_Gamyzz,
    const float* d_Gamzxx, const float* d_Gamzxy, const float* d_Gamzxz,
    const float* d_Gamzyy, const float* d_Gamzyz, const float* d_Gamzzz,
    const float* d_Rxx, const float* d_Rxy, const float* d_Rxz,
    const float* d_Ryy, const float* d_Ryz, const float* d_Rzz,
    float* d_Rpsi4, float* d_Ipsi4,
    int symmetry
);

// Scalar-field Psi4 GPU launch (wraps getnp4 + scalar rescaling)
template<int GW, int TETRAD>
void gpu_getnp4scalar_launch_impl(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_chi, const float* d_trK, const float* d_Sphi,
    const float* d_dxx, const float* d_gxy, const float* d_gxz,
    const float* d_dyy, const float* d_gyz, const float* d_dzz,
    const float* d_Axx, const float* d_Axy, const float* d_Axz,
    const float* d_Ayy, const float* d_Ayz, const float* d_Azz,
    const float* d_Gamxxx, const float* d_Gamxxy, const float* d_Gamxxz,
    const float* d_Gamxyy, const float* d_Gamxyz, const float* d_Gamxzz,
    const float* d_Gamyxx, const float* d_Gamyxy, const float* d_Gamyxz,
    const float* d_Gamyyy, const float* d_Gamyyz, const float* d_Gamyzz,
    const float* d_Gamzxx, const float* d_Gamzxy, const float* d_Gamzxz,
    const float* d_Gamzyy, const float* d_Gamzyz, const float* d_Gamzzz,
    const float* d_Rxx, const float* d_Rxy, const float* d_Rxz,
    const float* d_Ryy, const float* d_Ryz, const float* d_Rzz,
    float* d_Rpsi4, float* d_Ipsi4,
    int symmetry
);

// Backward-compatible wrapper (GW=ghost_width, TETRAD=tetradtype via macros)
void gpu_getnp4scalar_launch(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_chi, const float* d_trK, const float* d_Sphi,
    const float* d_dxx, const float* d_gxy, const float* d_gxz,
    const float* d_dyy, const float* d_gyz, const float* d_dzz,
    const float* d_Axx, const float* d_Axy, const float* d_Axz,
    const float* d_Ayy, const float* d_Ayz, const float* d_Azz,
    const float* d_Gamxxx, const float* d_Gamxxy, const float* d_Gamxxz,
    const float* d_Gamxyy, const float* d_Gamxyz, const float* d_Gamxzz,
    const float* d_Gamyxx, const float* d_Gamyxy, const float* d_Gamyxz,
    const float* d_Gamyyy, const float* d_Gamyyz, const float* d_Gamyzz,
    const float* d_Gamzxx, const float* d_Gamzxy, const float* d_Gamzxz,
    const float* d_Gamzyy, const float* d_Gamzyz, const float* d_Gamzzz,
    const float* d_Rxx, const float* d_Rxy, const float* d_Rxz,
    const float* d_Ryy, const float* d_Ryz, const float* d_Rzz,
    float* d_Rpsi4, float* d_Ipsi4,
    int symmetry
);

// ABV preprocessing: BSSN -> ADM -> Christoffel + Ricci
template<int GW>
void gpu_bssn2adm_ricci_launch(
    cudaStream_t stream,
    int ex[3], int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_chi, const float* d_trK,
    const float* d_dxx, const float* d_gxy, const float* d_gxz,
    const float* d_dyy, const float* d_gyz, const float* d_dzz,
    const float* d_Axx, const float* d_Axy, const float* d_Axz,
    const float* d_Ayy, const float* d_Ayz, const float* d_Azz,
    float* d_Gamxxx, float* d_Gamxxy, float* d_Gamxxz,
    float* d_Gamxyy, float* d_Gamxyz, float* d_Gamxzz,
    float* d_Gamyxx, float* d_Gamyxy, float* d_Gamyxz,
    float* d_Gamyyy, float* d_Gamyyz, float* d_Gamyzz,
    float* d_Gamzxx, float* d_Gamzxy, float* d_Gamzxz,
    float* d_Gamzyy, float* d_Gamzyz, float* d_Gamzzz,
    float* d_Rxx, float* d_Rxy, float* d_Rxz,
    float* d_Ryy, float* d_Ryz, float* d_Rzz,
    float* d_temp_adm_dxx, float* d_temp_adm_gxy, float* d_temp_adm_gxz,
    float* d_temp_adm_dyy, float* d_temp_adm_gyz, float* d_temp_adm_dzz,
    int symmetry
);

#endif /* GETNP4_H */
