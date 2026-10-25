#ifndef AMSS_CUDA_SPECTRAL_H
#define AMSS_CUDA_SPECTRAL_H

// Optional FP64 backend for precisely the three Derivatives_AB3 passes.
// Owns its device buffers and host-generated transform tables; no global state.
// CUDA errors are reported by exception. Requested CUDA never silently falls back.
// AMSS_TP_SPECTRAL_GPUS=1 (default) uses the current CUDA device; =2 shares
// each derivative evaluation between it and the next visible device. Two-card
// exchange uses portable pinned host memory, without requiring peer access.
// A change in dimensions, current device, or requested GPU count rebuilds the
// instance's resources. apply() is synchronous and restores the caller's device.
class CudaSpectral {
public:
    struct JacobianParameters {
        double b, mass_plus, mass_minus;
        double momentum_plus[3], momentum_minus[3];
        double spin_plus[3], spin_minus[3];
    };

    CudaSpectral();
    ~CudaSpectral();
    CudaSpectral(const CudaSpectral&) = delete;
    CudaSpectral& operator=(const CudaSpectral&) = delete;
    void apply(int nvar, int n1, int n2, int n3, const double* d0,
               double* d1, double* d2, double* d3, double* d11,
               double* d12, double* d13, double* d22, double* d23, double* d33);

    // Optional fused physical Jacobian, currently nvar == 1 and one GPU only.
    // Call prepare for EVERY linear system, after F_of_v has produced its u0.
    // It owns all cached data: no background/parameter pointer is retained.
    // Geometry depends on dimensions, b, P and S; the potential is refreshed
    // unconditionally from the current background and BOTH bare masses.
    void prepare_jacobian(int nvar, int n1, int n2, int n3,
                          const double* background_u0,
                          const JacobianParameters& parameters);
    // Uploads one vector, evaluates the original coordinate formulas on the
    // device, and downloads one Jdv vector. Exact d0 == Jdv alias is allowed.
    // Preparation must match the current dimensions/device/GPU count. A
    // resource replacement by apply(), or ANY failed Jacobian call, invalidates
    // the preparation. Errors never fall back to the CPU. Both calls are
    // synchronous, drain failed work, and restore the caller's CUDA device.
    void apply_jacobian(int nvar, int n1, int n2, int n3,
                        const double* d0, double* Jdv);
private:
    struct Impl;
    Impl* impl_;
};
#endif
