
#ifndef TWO_PUNCTURES_H
#define TWO_PUNCTURES_H

#define StencilSize 19
#define N_PlaneRelax 1
#define NRELAX 200
#define Step_Relax 1

#define Pi 3.14159265358979323846264338328
#define Pih 1.57079632679489661923132169164 /* Pi/2*/
#define Piq 0.78539816339744830961566084582 /* Pi/4*/

#define TINY 1.0e-20

class TwoPunctures
{
public:
       typedef struct DERIVS
       {
              float *d0, *d1, *d2, *d3, *d11, *d12, *d13, *d22, *d23, *d33;
       } derivs;

       float *F;
       derivs u, v;

private:
       float par_m_plus, par_m_minus, par_b;
       float par_P_plus[3], par_P_minus[3];
       float par_S_plus[3], par_S_minus[3];

       int npoints_A, npoints_B, npoints_phi;

       float target_M_plus, target_M_minus;
       
       float admMass;

       float adm_tol;

       float Newton_tol;
       int Newton_maxit;

       int ntotal;

       struct parameters
       {
              int nvar, n1, n2, n3;
              float b;
       };

public:
       TwoPunctures(float mp, float mm, float b, float P_plusx, float P_plusy, float P_plusz,
                    float S_plusx, float S_plusy, float S_plusz,
                    float P_minusx, float P_minusy, float P_minusz,
                    float S_minusx, float S_minusy, float S_minusz,
                    int nA, int nB, int nphi,
                    float Mp, float Mm, float admtol, float Newtontol,
                    int Newtonmaxit);
       ~TwoPunctures();

       void Solve();
       void set_initial_guess(derivs v);
       int index(int i, int j, int k, int l, int a, int b, int c, int d);
       int *ivector(long nl, long nh);
       float *dvector(long nl, long nh);
       int **imatrix(long nrl, long nrh, long ncl, long nch);
       float **dmatrix(long nrl, long nrh, long ncl, long nch);
       float ***d3tensor(long nrl, long nrh, long ncl, long nch, long ndl, long ndh);
       void free_ivector(int *v, long nl, long nh);
       void free_dvector(float *v, long nl, long nh);
       void free_imatrix(int **m, long nrl, long nrh, long ncl, long nch);
       void free_dmatrix(float **m, long nrl, long nrh, long ncl, long nch);
       void free_d3tensor(float ***t, long nrl, long nrh, long ncl, long nch,
                          long ndl, long ndh);
       int minimum2(int i, int j);
       int minimum3(int i, int j, int k);
       int maximum2(int i, int j);
       int maximum3(int i, int j, int k);
       int pow_int(int mantisse, int exponent);
       void chebft_Zeros(float u[], int n, int inv);
       void chebft_Extremes(float u[], int n, int inv);
       void chder(float *c, float *cder, int n);
       float chebev(float a, float b, float c[], int m, float x);
       void fourft(float *u, int N, int inv);
       void fourder(float u[], float du[], int N);
       void fourder2(float u[], float d2u[], int N);
       float fourev(float *u, int N, float x);
       float norm1(float *v, int n);
       float norm2(float *v, int n);
       float scalarproduct(float *v, float *w, int n);
       float PunctIntPolAtArbitPosition(int ivar, int nvar, int n1,
                                         int n2, int n3, derivs v, float x, float y,
                                         float z);
       float PunctEvalAtArbitPosition(float *v, int ivar, float A, float B, float phi,
                                       int nvar, int n1, int n2, int n3);
       void AB_To_XR(int nvar, float A, float B, float *X, float *R,
                     derivs U);
       void C_To_c(int nvar, float X, float R, float *x, float *r,
                   derivs U);
       void rx3_To_xyz(int nvar, float x, float r, float phi,
                       float *y, float *z, derivs U);
       void Derivatives_AB3(int nvar, int n1, int n2, int n3, derivs v);
       void Newton(int const nvar, int const n1, int const n2, int const n3,
                   derivs v, float const tol, int const itmax);
       void F_of_v(int nvar, int n1, int n2, int n3, derivs v, float *F,
                   derivs u);
       float norm_inf(float const *F, int const ntotal);
       int bicgstab(int const nvar, int const n1, int const n2, int const n3,
                    derivs v, derivs dv, int const itmax, float const tol,
                    float *normres);
       void allocate_derivs(derivs *v, int n);
       void free_derivs(derivs *v, int n);
       int Index(int ivar, int i, int j, int k, int nvar, int n1, int n2, int n3);
       void NonLinEquations(float rho_adm, float A, float B, float X, float R, float x, float r, float phi,
                            float y, float z, derivs U, float *values);
       float BY_KKofxyz(float x, float y, float z);
       void SetMatrix_JFD(int nvar, int n1, int n2, int n3, derivs u, int *ncols, int **cols, float **Matrix);
       void J_times_dv(int nvar, int n1, int n2, int n3, derivs dv, float *Jdv, derivs u);
       void relax(float *dv, int const nvar, int const n1, int const n2, int const n3,
                  float const *rhs, int const *ncols, int **cols, float **JFD);
       void LineRelax_be(float *dv,
                         int const i, int const k, int const nvar,
                         int const n1, int const n2, int const n3,
                         float const *rhs, int const *ncols, int **cols,
                         float **JFD);
       void JFD_times_dv(int i, int j, int k, int nvar, int n1, int n2,
                         int n3, derivs dv, derivs u, float *values);
       void LinEquations(float A, float B, float X, float R,
                         float x, float r, float phi,
                         float y, float z, derivs dU, derivs U, float *values);
       void LineRelax_al(float *dv,
                         int const j, int const k, int const nvar,
                         int const n1, int const n2, int const n3,
                         float const *rhs, int const *ncols,
                         int **cols, float **JFD);
       void ThomasAlgorithm(int N, float *b, float *a, float *c, float *x, float *q);
       void Save(char *fname);
       // provided by Vasileios Paschalidis (vpaschal@illinois.edu)
       float Spec_IntPolABphiFast(parameters par, float *v, int ivar, float A, float B, float phi);
       float Spec_IntPolFast(parameters par, int ivar, float *v, float x, float y, float z);
       void SpecCoef(parameters par, int ivar, float *v, float *cf);
};

#endif /* TWO_PUNCTURES_H */
