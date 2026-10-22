#ifndef AMSS_MINI_AMG_CUDA_H
#define AMSS_MINI_AMG_CUDA_H

// Optional CUDA implementation of the handwritten AMG, not official HYPRE.
// Borrowed setup views are copied before create returns. All arithmetic is FP64.
// AMSS_TP_AMG_GPUS=2 opts into a finest-row partition across two visible devices
// with bidirectional P2P; coarse levels remain on the setup device. Default: 1.
// The experimental two-device path requires at least two hierarchy levels.
struct MiniAMGCudaCSR {
    int rows;
    int columns;
    const int* row;
    const int* col;
    const double* value;
    const double* inverse_diagonal;
};
struct MiniAMGCudaLevel {
    MiniAMGCudaCSR A, P, R;
};
struct MiniAMGCuda;
MiniAMGCuda* mini_amg_cuda_create(const MiniAMGCudaLevel* levels, int count,
                                 int sweeps, int relax_type);
void mini_amg_cuda_apply(MiniAMGCuda* amg, const double* rhs, double* solution);
void mini_amg_cuda_destroy(MiniAMGCuda* amg) noexcept;

#endif
