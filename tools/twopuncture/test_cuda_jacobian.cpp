// Link with the frozen baseline-src/TwoPunctures.C and matching header, NOT
// with the optimized/Jacobian-dispatch implementation under test. Use the
// baseline include directory first, then AMSS_NCKU_source and CUDA headers.
// Component reference: -ffp-contract=off; CudaSpectral.cu: --fmad=false.
// Production residual-oracle compilation and tolerances remain unchanged.
#include "TwoPunctures.h"
#include "CudaSpectral.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(AMSS_ENABLE_CUDA_SPECTRAL) || defined(AMSS_ENABLE_MINIHYPRE)
#error "Build the Jacobian test against the original CPU reference without optimized feature macros"
#endif

namespace {
using Parameters = CudaSpectral::JacobianParameters;
constexpr double scaled_tolerance = 2e-10; // Same component budget as spectral derivatives.

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
template<class Function> void rejected(Function function, const char* description) {
    bool failed = false;
    try { function(); }
    catch (const std::invalid_argument&) { failed = true; }
    catch (const std::logic_error&) { failed = true; }
    // Runtime CUDA failures are not evidence that validation worked.
    if (!failed) throw std::runtime_error(std::string("accepted invalid state: ") + description);
}

struct SavedGpuCount {
    bool present;
    std::string previous;
    SavedGpuCount() : present(std::getenv("AMSS_TP_SPECTRAL_GPUS") != nullptr),
        previous(present ? std::getenv("AMSS_TP_SPECTRAL_GPUS") : "") {}
    static void set(const char* value) {
#ifdef _WIN32
        if (_putenv_s("AMSS_TP_SPECTRAL_GPUS", value))
#else
        if (setenv("AMSS_TP_SPECTRAL_GPUS", value, 1))
#endif
            throw std::runtime_error("cannot set spectral GPU count");
    }
    ~SavedGpuCount() {
#ifdef _WIN32
        _putenv_s("AMSS_TP_SPECTRAL_GPUS", previous.c_str());
#else
        if (present) setenv("AMSS_TP_SPECTRAL_GPUS", previous.c_str(), 1);
        else unsetenv("AMSS_TP_SPECTRAL_GPUS");
#endif
    }
};
struct SavedDevice {
    int previous;
    SavedDevice() { cuda_check(cudaGetDevice(&previous), "get saved device"); }
    ~SavedDevice() { cudaSetDevice(previous); }
};

struct Fields {
    std::vector<std::vector<double>> storage;
    TwoPunctures::derivs d;
    explicit Fields(int n) : storage(10, std::vector<double>(n, 0.0)) {
        d = {storage[0].data(), storage[1].data(), storage[2].data(), storage[3].data(),
             storage[4].data(), storage[5].data(), storage[6].data(), storage[7].data(),
             storage[8].data(), storage[9].data()};
    }
    void derivatives(CudaSpectral& cuda, int a, int b, int p) {
        cuda.apply(1, a, b, p, d.d0, d.d1, d.d2, d.d3,
                   d.d11, d.d12, d.d13, d.d22, d.d23, d.d33);
    }
};

Parameters parameters() {
    Parameters p{};
    p.b = 1.5; p.mass_plus = 0.55; p.mass_minus = 0.45;
    // Nonzero P and S are essential: BY_KK=0 would hide stale background q.
    p.momentum_plus[0] = 0.12; p.momentum_plus[1] = -0.07; p.momentum_plus[2] = 0.05;
    p.momentum_minus[0] = -0.09; p.momentum_minus[1] = 0.04; p.momentum_minus[2] = 0.06;
    p.spin_plus[0] = 0.03; p.spin_plus[1] = 0.08; p.spin_plus[2] = -0.04;
    p.spin_minus[0] = -0.02; p.spin_minus[1] = 0.05; p.spin_minus[2] = 0.07;
    return p;
}

std::unique_ptr<TwoPunctures> cpu_reference(const Parameters& p, int a, int b, int phi) {
    return std::unique_ptr<TwoPunctures>(new TwoPunctures(
        p.mass_plus, p.mass_minus, p.b,
        p.momentum_plus[0], p.momentum_plus[1], p.momentum_plus[2],
        p.spin_plus[0], p.spin_plus[1], p.spin_plus[2],
        p.momentum_minus[0], p.momentum_minus[1], p.momentum_minus[2],
        p.spin_minus[0], p.spin_minus[1], p.spin_minus[2],
        a, b, phi, 0.5, 0.5, 1e-8, 5e-12, 50));
}

std::vector<double> input(int na, int nb, int np, bool random, bool zero = false) {
    std::vector<double> result(size_t(na) * nb * np);
    std::mt19937_64 generator(7193);
    std::uniform_real_distribution<double> distribution(-0.01, 0.01);
    for (int k = 0; k < np; ++k)
        for (int j = 0; j < nb; ++j)
            for (int i = 0; i < na; ++i) {
                const double a = -std::cos(Pih * (2 * i + 1) / na);
                const double b = -std::cos(Pih * (2 * j + 1) / nb);
                const double phi = 2. * Pi * k / np;
                result[i + na * (j + nb * k)] = zero ? 0.0 : random ? distribution(generator)
                    : 0.02 * (a*a*a + b*b + std::sin(phi) + a*b*std::cos(phi)
                              + 0.3*std::cos((np / 2) * phi));
            }
    return result;
}
std::vector<double> background(int n) {
    std::vector<double> result(n);
    for (int i = 0; i < n; ++i) result[i] = 0.02 + 0.01 * std::sin(0.03 * i);
    return result;
}

std::vector<double> check(CudaSpectral& cuda, const Parameters& p,
                          int na, int nb, int np, const std::vector<double>& u0,
                          const std::vector<double>& values, const char* label,
                          bool prepare = true, bool alias = false) {
    const int n = na * nb * np;
    require(int(values.size()) == n && int(u0.size()) == n, "test fixture size mismatch");
    const auto reference = cpu_reference(p, na, nb, np);
    Fields cpu(n), bg(n);
    std::copy(values.begin(), values.end(), cpu.d.d0);
    std::copy(u0.begin(), u0.end(), bg.d.d0);
    // Deliberately nonzero irrelevant background fields: only U0 enters J.
    for (int f = 1; f < 10; ++f)
        std::fill(bg.storage[f].begin(), bg.storage[f].end(), 0.25 * f);
    std::vector<double> expected(n), actual(n), immutable(values);
    reference->J_times_dv(1, na, nb, np, cpu.d, expected.data(), bg.d);
    int before = -1, after = -1;
    cuda_check(cudaGetDevice(&before), "get device before Jacobian");
    if (prepare) cuda.prepare_jacobian(1, na, nb, np, u0.data(), p);
    if (alias) {
        actual = values;
        cuda.apply_jacobian(1, na, nb, np, actual.data(), actual.data());
    } else {
        cuda.apply_jacobian(1, na, nb, np, immutable.data(), actual.data());
        require(std::memcmp(values.data(), immutable.data(), size_t(n)*sizeof(double)) == 0,
                "Jacobian modified its input");
    }
    cuda_check(cudaGetDevice(&after), "get device after Jacobian");
    require(before == after, "Jacobian changed caller device");
    double absolute = 0, scaled = 0, relative = 0, max_expected = 0;
    for (int i = 0; i < n; ++i) {
        require(std::isfinite(expected[i]) && std::isfinite(actual[i]), "nonfinite Jacobian result");
        const double delta = std::abs(actual[i] - expected[i]);
        absolute = std::max(absolute, delta);
        scaled = std::max(scaled, delta / (1. + std::abs(expected[i])));
        if (std::abs(expected[i]) > 1e-14)
            relative = std::max(relative, delta / std::abs(expected[i]));
        max_expected = std::max(max_expected, std::abs(expected[i]));
    }
    std::printf("CUDA_JACOBIAN_CHECK case=%s dims=%d,%d,%d prepared=%d alias=%d max_abs=%.17g max_scaled=%.17g max_relative_above_1e-14=%.17g reference_linf=%.17g scaled_limit=%.17g\n",
                label, na, nb, np, int(prepare), int(alias), absolute, scaled, relative,
                max_expected, scaled_tolerance);
    require(scaled <= scaled_tolerance, "Jacobian disagrees with original CPU J");
    if (max_expected == 0) require(absolute == 0, "zero Jacobian input did not produce zero");
    return actual;
}

void expect_changed(const std::vector<double>& before, const std::vector<double>& after) {
    double delta = 0;
    for (size_t i = 0; i < before.size(); ++i)
        delta = std::max(delta, std::abs(before[i] - after[i]));
    require(delta > 1e-12, "cache-change fixture does not measurably affect J");
}

void check_refresh(CudaSpectral& cuda) {
    const int a = 7, b = 5, phi = 6, n = a*b*phi;
    const Parameters base = parameters();
    auto u0 = background(n);
    const auto values = input(a, b, phi, false);
    const auto original = check(cuda, base, a, b, phi, u0, values, "initial");
    check(cuda, base, a, b, phi, u0, values, "reused", false);
    check(cuda, base, a, b, phi, u0, values, "in_place", false, true);
    for (double& v : u0) v += 0.1; // same address, changed values
    expect_changed(original, check(cuda, base, a, b, phi, u0, values, "same_pointer_new_background"));
    // The old host background allocation may now be overwritten/freed: the
    // prepared potential must own its values, not retain the caller's pointer.
    auto expected_background = u0;
    std::fill(u0.begin(), u0.end(), 999.0);
    check(cuda, base, a, b, phi, expected_background, values, "owned_background", false);
    u0 = background(n);
    for (int field = 0; field < 15; ++field) {
        Parameters changed = base;
        const char* names[] = {"b", "mass_plus", "mass_minus", "Pplus0", "Pplus1", "Pplus2",
                               "Pminus0", "Pminus1", "Pminus2", "Splus0", "Splus1", "Splus2",
                               "Sminus0", "Sminus1", "Sminus2"};
        double* fields[] = {&changed.b, &changed.mass_plus, &changed.mass_minus,
            &changed.momentum_plus[0], &changed.momentum_plus[1], &changed.momentum_plus[2],
            &changed.momentum_minus[0], &changed.momentum_minus[1], &changed.momentum_minus[2],
            &changed.spin_plus[0], &changed.spin_plus[1], &changed.spin_plus[2],
            &changed.spin_minus[0], &changed.spin_minus[1], &changed.spin_minus[2]};
        *fields[field] += 0.15;
        expect_changed(original, check(cuda, changed, a, b, phi, u0, values, names[field]));
        check(cuda, base, a, b, phi, u0, values, "restored_parameters");
    }
    // Generic derivatives on the SAME resource do not alter the background.
    Fields derivatives(n);
    std::copy(values.begin(), values.end(), derivatives.d.d0);
    derivatives.derivatives(cuda, a, b, phi);
    check(cuda, base, a, b, phi, u0, values, "after_generic_derivatives", false);
}

void check_invalid_states(CudaSpectral& cuda) {
    const Parameters p = parameters();
    const int a = 7, b = 5, phi = 6, n = a*b*phi;
    const auto u0 = background(n), values = input(a, b, phi, true);
    std::vector<double> output(n);
    auto apply = [&] { cuda.apply_jacobian(1, a, b, phi, values.data(), output.data()); };
    auto prepare = [&] { cuda.prepare_jacobian(1, a, b, phi, u0.data(), p); };
    CudaSpectral unprepared;
    rejected([&] { unprepared.apply_jacobian(1, a, b, phi, values.data(), output.data()); }, "unprepared");
    prepare();
    rejected([&] { cuda.apply_jacobian(1, a+1, b, phi, values.data(), output.data()); }, "changed dimensions");
    rejected(apply, "failed call must invalidate old background");
    prepare();
    Fields other(3*4*8);
    other.derivatives(cuda, 3, 4, 8);
    rejected(apply, "generic resource replacement must invalidate background");

    for (int field = 0; field < 6; ++field) {
        prepare();
        rejected([&] {
            if (field == 0) cuda.prepare_jacobian(2, a, b, phi, u0.data(), p);
            if (field == 1) cuda.prepare_jacobian(1, a, b, 3, u0.data(), p);
            if (field == 2) cuda.prepare_jacobian(1, 1, b, phi, u0.data(), p);
            if (field == 3) cuda.prepare_jacobian(1, 513, b, phi, u0.data(), p);
            if (field == 4) cuda.prepare_jacobian(1, a, b, phi, nullptr, p);
            if (field == 5) cuda.apply_jacobian(1, a, b, phi, values.data(), nullptr);
        }, "invalid dimensions/null pointer");
        rejected(apply, "failed validation retained stale preparation");
    }
    for (int field = 0; field < 5; ++field) {
        prepare();
        Parameters invalid = p;
        auto bad_background = u0;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        if (field == 0) invalid.b = 0;
        if (field == 1) invalid.mass_plus = nan;
        if (field == 2) invalid.momentum_minus[1] = nan;
        if (field == 3) invalid.spin_plus[2] = nan;
        if (field == 4) bad_background[3] = nan;
        rejected([&] { cuda.prepare_jacobian(1, a, b, phi, bad_background.data(), invalid); }, "nonfinite parameters/background");
        rejected(apply, "failed prepare retained stale preparation");
    }
    SavedGpuCount saved;
    const char* invalid_counts[] = {"2", "0", "3", "two", ""};
    for (const char* count : invalid_counts) {
        SavedGpuCount::set("1"); prepare(); SavedGpuCount::set(count);
        rejected(apply, "unsupported device count");
        SavedGpuCount::set("1"); rejected(apply, "device-count failure retained preparation");
    }
    check(cuda, p, a, b, phi, u0, values, "recovered_after_rejections");
    std::puts("CUDA_JACOBIAN_INVALIDATION_PASS");
}

void check_device_change(CudaSpectral& cuda) {
    SavedDevice saved;
    int count = 0;
    cuda_check(cudaGetDeviceCount(&count), "count devices for explicit device test");
    require(count >= 2, "--devices requires two available CUDA devices");
    const int a = 7, b = 5, phi = 6, n = a*b*phi;
    const auto p = parameters();
    const auto u0 = background(n), values = input(a, b, phi, false);
    std::vector<double> output(n);
    check(cuda, p, a, b, phi, u0, values, "first_device");
    const int other = (saved.previous + 1) % count;
    cuda_check(cudaSetDevice(other), "select other device");
    rejected([&] { cuda.apply_jacobian(1, a, b, phi, values.data(), output.data()); }, "device changed");
    int current = -1;
    cuda_check(cudaGetDevice(&current), "device after rejected switch");
    require(current == other, "failed Jacobian changed caller device");
    check(cuda, p, a, b, phi, u0, values, "second_device");
    cuda_check(cudaSetDevice(saved.previous), "return to first device");
    rejected([&] { cuda.apply_jacobian(1, a, b, phi, values.data(), output.data()); }, "returned device needs prepare");
    check(cuda, p, a, b, phi, u0, values, "restored_device");
    std::puts("CUDA_JACOBIAN_DEVICE_SWITCH_PASS");
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool devices = argc == 2 && std::strcmp(argv[1], "--devices") == 0;
        if (argc > 1 && !devices) throw std::invalid_argument("usage: test_cuda_jacobian [--devices]");
        SavedGpuCount saved;
        SavedGpuCount::set("1");
        CudaSpectral cuda;
        check_refresh(cuda);
        check_invalid_states(cuda);
        const auto p = parameters();
        const int shapes[][3] = {{9,6,10}, {50,50,26}, {2,2,2}, {512,2,2}, {2,512,2}, {2,2,512}};
        for (const auto& shape : shapes) {
            const int a = shape[0], b = shape[1], phi = shape[2], n = a*b*phi;
            const auto u0 = background(n);
            check(cuda, p, a, b, phi, u0, input(a,b,phi,false), "smooth");
            check(cuda, p, a, b, phi, u0, input(a,b,phi,true), "random", false);
            check(cuda, p, a, b, phi, u0, input(a,b,phi,false,true), "zero", false);
        }
        {
            CudaSpectral independent;
            check(independent, p, 7,5,6, background(7*5*6), input(7,5,6,false), "independent_instance");
        }
        // The surviving instance's prepared context must remain intact.
        check(cuda, p, 2,2,512, background(2*2*512), input(2,2,512,true), "after_other_destructor", false);
        if (devices) check_device_change(cuda);
        std::puts("CUDA_JACOBIAN_TEST_PASS");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "CUDA_JACOBIAN_TEST_FAIL: %s\n", error.what());
        return 1;
    }
}
