#ifndef AMSS_CUDA_RELAX_H
#define AMSS_CUDA_RELAX_H
// Exact eight-pass original line relaxation in FP64, including the historical
// omission of i=0 from the first even-k pass. Compile CUDA with --fmad=false.
// Accepts the original nearest-neighbor 19-point JFD stencil only: the eight
// colors do not make arbitrary sparse matrices independent. nvar must be one
// and nphi even, as in the production TwoPuncture initial-data problem.
class CudaRelax {
public:
    CudaRelax();
    ~CudaRelax();
    CudaRelax(const CudaRelax&) = delete;
    CudaRelax& operator=(const CudaRelax&) = delete;
    void setup(int nvar, int n1, int n2, int n3, const int* ncols,
               int** cols, double** matrix);
    // Retains the caller's initial guess. Does not implicitly zero dv.
    void apply(const double* rhs, double* dv, int sweeps);
private:
    struct Impl;
    Impl* impl_;
};
#endif
