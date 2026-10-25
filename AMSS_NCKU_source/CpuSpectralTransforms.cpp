#include "CpuSpectralTransforms.h"

#include <fftw3.h>
#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace {

// Keep the mutex alive through thread-local destruction and process shutdown.
// FFTW documents only execute (and its new-array variants) as thread safe.
std::mutex& fftw_mutex() {
    static std::mutex* const mutex = new std::mutex;
    return *mutex;
}

struct ChebyshevPlan {
    double* input = nullptr;
    double* output = nullptr;
    fftw_plan forward = nullptr;
    fftw_plan inverse = nullptr;

    explicit ChebyshevPlan(int n) {
        std::lock_guard<std::mutex> lock(fftw_mutex());
        input = fftw_alloc_real(static_cast<size_t>(n));
        output = fftw_alloc_real(static_cast<size_t>(n));
        if (input && output) {
            forward = fftw_plan_r2r_1d(n, input, output, FFTW_REDFT10, FFTW_ESTIMATE);
            inverse = fftw_plan_r2r_1d(n, input, output, FFTW_REDFT01, FFTW_ESTIMATE);
        }
        if (!input || !output || !forward || !inverse) {
            release();
            throw std::runtime_error("CPU spectral: cannot allocate/plan Chebyshev transform");
        }
    }
    void release() noexcept {
        if (forward) fftw_destroy_plan(forward);
        if (inverse) fftw_destroy_plan(inverse);
        if (input) fftw_free(input);
        if (output) fftw_free(output);
        forward = inverse = nullptr;
        input = output = nullptr;
    }
    ~ChebyshevPlan() {
        std::lock_guard<std::mutex> lock(fftw_mutex());
        release();
    }
    ChebyshevPlan(const ChebyshevPlan&) = delete;
    ChebyshevPlan& operator=(const ChebyshevPlan&) = delete;
};

struct FourierPlan {
    double* real = nullptr;
    fftw_complex* complex = nullptr;
    fftw_plan forward = nullptr;
    fftw_plan inverse = nullptr;

    explicit FourierPlan(int n) {
        std::lock_guard<std::mutex> lock(fftw_mutex());
        real = fftw_alloc_real(static_cast<size_t>(n));
        complex = fftw_alloc_complex(static_cast<size_t>(n / 2 + 1));
        if (real && complex) {
            forward = fftw_plan_dft_r2c_1d(n, real, complex, FFTW_ESTIMATE);
            inverse = fftw_plan_dft_c2r_1d(n, complex, real, FFTW_ESTIMATE);
        }
        if (!real || !complex || !forward || !inverse) {
            release();
            throw std::runtime_error("CPU spectral: cannot allocate/plan Fourier transform");
        }
    }
    void release() noexcept {
        if (forward) fftw_destroy_plan(forward);
        if (inverse) fftw_destroy_plan(inverse);
        if (real) fftw_free(real);
        if (complex) fftw_free(complex);
        forward = inverse = nullptr;
        real = nullptr;
        complex = nullptr;
    }
    ~FourierPlan() {
        std::lock_guard<std::mutex> lock(fftw_mutex());
        release();
    }
    FourierPlan(const FourierPlan&) = delete;
    FourierPlan& operator=(const FourierPlan&) = delete;
};

template<class Plan> Plan& cached_plan(int n) {
    thread_local std::map<int, std::unique_ptr<Plan>> plans;
    auto found = plans.find(n);
    if (found == plans.end()) {
        std::unique_ptr<Plan> fresh(new Plan(n));
        found = plans.emplace(n, std::move(fresh)).first;
    }
    return *found->second;
}

void validate(double* u, int n, int inv, bool fourier) {
    if (!u || n < 1 || (inv != 0 && inv != 1) || (fourier && (n < 2 || n % 2)))
        throw std::invalid_argument("CPU spectral: invalid pointer, length, or direction");
}

} // namespace

void CpuSpectralTransforms::cheb_zeros(double* u, int n, int inv) {
    validate(u, n, inv, false);
    ChebyshevPlan& plan = cached_plan<ChebyshevPlan>(n);
    if (inv == 0) {
        std::copy(u, u + n, plan.input);
        fftw_execute(plan.forward);
        const double scale = 1.0 / n;
        for (int j = 0; j < n; ++j)
            u[j] = (j % 2 ? -scale : scale) * plan.output[j];
    } else {
        for (int j = 0; j < n; ++j) plan.input[j] = j % 2 ? -u[j] : u[j];
        fftw_execute(plan.inverse);
        for (int j = 0; j < n; ++j) u[j] = 0.5 * plan.output[j];
    }
}

void CpuSpectralTransforms::fourier(double* u, int n, int inv) {
    validate(u, n, inv, true);
    FourierPlan& plan = cached_plan<FourierPlan>(n);
    const int half = n / 2;
    if (inv == 0) {
        std::copy(u, u + n, plan.real);
        fftw_execute(plan.forward);
        const double scale = 2.0 / n;
        for (int k = 0; k <= half; ++k) u[k] = scale * plan.complex[k][0];
        for (int k = 1; k < half; ++k) u[half + k] = -scale * plan.complex[k][1];
    } else {
        for (int k = 0; k <= half; ++k) {
            plan.complex[k][0] = 0.5 * u[k];
            plan.complex[k][1] = k == 0 || k == half ? 0.0 : -0.5 * u[half + k];
        }
        // c2r already sums both conjugate frequencies. Its unnormalized output
        // is exactly a0/2 + aNyq*(-1)^j/2 + sum(a*cos + b*sin).
        fftw_execute(plan.inverse);
        std::copy(plan.real, plan.real + n, u);
    }
}
