#ifndef AMSS_CPU_JACOBIAN_CACHE_H
#define AMSS_CPU_JACOBIAN_CACHE_H

#include <memory>

// CPU point operator only: derivatives still come from the existing spectral
// implementation. A prepared q belongs to one current physical background.
class CpuJacobianCache {
public:
    struct Parameters {
        double b = 0, mass_plus = 0, mass_minus = 0;
        double momentum_plus[3] = {}, momentum_minus[3] = {};
        double spin_plus[3] = {}, spin_minus[3] = {};
    };
    struct Fields {
        const double *d0, *d1, *d2, *d3, *d11, *d12, *d13, *d22, *d23, *d33;
    };
    CpuJacobianCache();
    ~CpuJacobianCache();
    CpuJacobianCache(const CpuJacobianCache&) = delete;
    CpuJacobianCache& operator=(const CpuJacobianCache&) = delete;

    static void validate_shape(int nvar, int na, int nb, int np);
    static void validate_fields(const Fields& fields, double* output);
    // Returns whether geometry was rebuilt. Always refreshes every q value,
    // including when background has the same address as the preceding call.
    bool prepare(int nvar, int na, int nb, int np, const double* physical_u,
                 const Parameters& parameters);
    void apply(int nvar, int na, int nb, int np, const Fields& fields, double* output) const;
    void invalidate() noexcept;
    void reset() noexcept;
    bool ready() const noexcept;
    unsigned long long preparations() const noexcept;
    unsigned long long geometry_builds() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool ready_ = false;
    unsigned long long preparations_ = 0, geometry_builds_ = 0;
};

#endif
