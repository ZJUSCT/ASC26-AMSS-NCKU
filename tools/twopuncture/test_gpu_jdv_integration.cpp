// Production-class dispatch/lifetime test. Compile THIS file and the current
// TwoPunctures.C with identical production feature macros, and link the same
// MiniAMG/CUDA objects as TwoPunctureABE. Do not link baseline-src here.
// This is an integration regression, not an independent numerical oracle;
// test_cuda_jacobian separately checks the frozen original CPU J implementation.
#include "TwoPunctures.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(AMSS_ENABLE_CUDA_SPECTRAL) || !defined(AMSS_ENABLE_MINIHYPRE)
#error "Use the production CUDA spectral and MiniAMG feature macros for this integration test"
#endif

namespace {
constexpr int na = 7, nb = 5, np = 6, count = na * nb * np;
constexpr double comparison_tolerance = 2e-10;
constexpr double residual_tolerance = 5e-12;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Environment {
    struct Entry { std::string key, value; bool present; };
    std::vector<Entry> saved;
    static void assign(const char* key, const char* value) {
#ifdef _WIN32
        const std::string assignment = std::string(key) + "=" + value;
        if (_putenv(assignment.c_str()))
#else
        if (setenv(key, value, 1))
#endif
            throw std::runtime_error(std::string("cannot set ") + key);
    }
    void set(const char* key, const char* value) {
        const auto found = std::find_if(saved.begin(), saved.end(),
            [&](const Entry& entry) { return entry.key == key; });
        if (found == saved.end()) {
            const char* previous = std::getenv(key);
            saved.push_back({key, previous ? previous : "", previous != nullptr});
        }
        assign(key, value);
    }
    ~Environment() {
        for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
#ifdef _WIN32
            const std::string assignment = it->key + "=" + it->value;
            _putenv(assignment.c_str());
#else
            if (it->present) setenv(it->key.c_str(), it->value.c_str(), 1);
            else unsetenv(it->key.c_str());
#endif
        }
    }
    void mode(bool gpu) {
        set("AMSS_TP_SPECTRAL_BACKEND", gpu ? "cuda" : "cpu");
        set("AMSS_TP_GPU_JDV", gpu ? "1" : "0");
    }
};

struct Fields {
    std::vector<std::vector<double>> storage;
    TwoPunctures::derivs d;
    Fields() : storage(10, std::vector<double>(count, 0.0)) {
        d = {storage[0].data(), storage[1].data(), storage[2].data(), storage[3].data(),
             storage[4].data(), storage[5].data(), storage[6].data(), storage[7].data(),
             storage[8].data(), storage[9].data()};
    }
    Fields(const Fields&) = delete;
    Fields& operator=(const Fields&) = delete;
};

std::unique_ptr<TwoPunctures> solver() {
    // Positive bare masses avoid the outer ADM-target iteration in this tiny
    // lifecycle test. Nonzero P and S ensure that background changes affect q.
    return std::unique_ptr<TwoPunctures>(new TwoPunctures(
        0.55, 0.45, 1.5,
        0.12, -0.07, 0.05, 0.03, 0.08, -0.04,
        -0.09, 0.04, 0.06, -0.02, 0.05, 0.07,
        na, nb, np, 0.5, 0.5, 1e-8, residual_tolerance, 20));
}

std::vector<double> vector_values(double phase = 0) {
    std::vector<double> result(count);
    for (int k = 0; k < np; ++k)
        for (int j = 0; j < nb; ++j)
            for (int i = 0; i < na; ++i) {
                const double a = -std::cos(Pih * (2*i+1) / na);
                const double b = -std::cos(Pih * (2*j+1) / nb);
                const double phi = 2. * Pi * k / np;
                result[i + na*(j + nb*k)] = 0.02 *
                    (a*a*a + b*b + std::sin(phi+phase) + a*b*std::cos(phi)
                     + 0.3*std::cos((np/2)*phi));
            }
    return result;
}

void fill_background(Fields& fields, double shift) {
    for (int i = 0; i < count; ++i) fields.d.d0[i] = shift + 0.01*std::sin(0.03*i);
    for (int field = 1; field < 10; ++field)
        std::fill(fields.storage[field].begin(), fields.storage[field].end(), 0.15*field);
}

double difference(const double* a, const double* b) {
    double result = 0;
    for (int i = 0; i < count; ++i) result = std::max(result, std::abs(a[i]-b[i]));
    return result;
}

void compare_arrays(const double* expected, const double* actual, const char* label) {
    double absolute = 0, scaled = 0, relative = 0;
    for (int i = 0; i < count; ++i) {
        require(std::isfinite(expected[i]) && std::isfinite(actual[i]), "nonfinite integration result");
        const double delta = std::abs(expected[i]-actual[i]);
        absolute = std::max(absolute, delta);
        scaled = std::max(scaled, delta/(1.+std::abs(expected[i])));
        if (std::abs(expected[i]) > 1e-14)
            relative = std::max(relative, delta/std::abs(expected[i]));
    }
    std::printf("GPU_JDV_INTEGRATION_CHECK case=%s dims=%d,%d,%d max_abs=%.17g max_scaled=%.17g max_relative_above_1e-14=%.17g scaled_limit=%.17g\n",
                label, na, nb, np, absolute, scaled, relative, comparison_tolerance);
    require(scaled <= comparison_tolerance, "production CPU/GPU integration mismatch");
}

std::vector<double> compare_j(TwoPunctures& cpu, TwoPunctures& gpu,
                              const std::vector<double>& values,
                              TwoPunctures::derivs cpu_background,
                              TwoPunctures::derivs gpu_background,
                              const char* label) {
    Fields cpu_dv, gpu_dv;
    std::copy(values.begin(), values.end(), cpu_dv.d.d0);
    std::copy(values.begin(), values.end(), gpu_dv.d.d0);
    std::vector<double> expected(count), actual(count);
    const std::vector<double> old_cpu_background(cpu_background.d0, cpu_background.d0+count);
    const std::vector<double> old_gpu_background(gpu_background.d0, gpu_background.d0+count);
    cpu.J_times_dv(1, na, nb, np, cpu_dv.d, expected.data(), cpu_background);
    gpu.J_times_dv(1, na, nb, np, gpu_dv.d, actual.data(), gpu_background);
    require(std::memcmp(cpu_dv.d.d0, values.data(), count*sizeof(double)) == 0 &&
            std::memcmp(gpu_dv.d.d0, values.data(), count*sizeof(double)) == 0,
            "J modified d0 input");
    require(std::memcmp(cpu_background.d0, old_cpu_background.data(), count*sizeof(double)) == 0 &&
            std::memcmp(gpu_background.d0, old_gpu_background.data(), count*sizeof(double)) == 0,
            "J modified its physical background");
    compare_arrays(expected.data(), actual.data(), label);
    return actual;
}

void from_f(TwoPunctures& cpu, TwoPunctures& gpu) {
    Fields cpu_v, gpu_v, cpu_u, gpu_u;
    const auto values = vector_values(0.4);
    std::copy(values.begin(), values.end(), cpu_v.d.d0);
    std::copy(values.begin(), values.end(), gpu_v.d.d0);
    std::vector<double> cpu_f(count), gpu_f(count);
    cpu.F_of_v(1, na, nb, np, cpu_v.d, cpu_f.data(), cpu_u.d);
    gpu.F_of_v(1, na, nb, np, gpu_v.d, gpu_f.data(), gpu_u.d);
    compare_arrays(cpu_f.data(), gpu_f.data(), "F_of_v_before_public_J");
    for (int k = 0; k < np; ++k)
        for (int j = 0; j < nb; ++j)
            for (int i = 0; i < na; ++i) {
                const int index = i + na*(j + nb*k);
                const double expected = (-std::cos(Pih*(2*i+1)/na)-1.0)*values[index];
                require(cpu_u.d.d0[index] == expected && gpu_u.d.d0[index] == expected,
                        "F fixture did not produce physical u=(A-1)v");
            }
    compare_j(cpu, gpu, vector_values(-0.3), cpu_u.d, gpu_u.d, "physical_background_from_F");
    for (int i = 0; i < count; ++i) {
        cpu_u.d.d0[i] += 0.2;
        gpu_u.d.d0[i] += 0.2;
    }
    compare_j(cpu, gpu, vector_values(-0.3), cpu_u.d, gpu_u.d, "F_background_modified_in_place");
}

void full_solve_then_j(TwoPunctures& cpu, TwoPunctures& gpu) {
    std::puts("GPU_JDV_INTEGRATION_TINY_SOLVE_BEGIN");
    cpu.Solve();
    gpu.Solve();
    double cpu_residual = 0, gpu_residual = 0;
    for (int i = 0; i < count; ++i) {
        require(std::isfinite(cpu.F[i]) && std::isfinite(gpu.F[i]), "nonfinite tiny Solve residual");
        cpu_residual = std::max(cpu_residual, std::abs(cpu.F[i]));
        gpu_residual = std::max(gpu_residual, std::abs(gpu.F[i]));
    }
    require(cpu_residual <= residual_tolerance && gpu_residual <= residual_tolerance,
            "tiny Solve failed original residual tolerance");
    compare_arrays(cpu.v.d0, gpu.v.d0, "tiny_Solve_final_v");
    // Each Solve has exited its last BiCGStab scope and updated the final u.
    // A public J must refresh from that final field, not the prior Newton q.
    const auto values = vector_values(-0.6);
    compare_j(cpu, gpu, values, cpu.u, gpu.u, "public_J_after_Solve");
    const double* cpu_address = cpu.u.d0;
    const double* gpu_address = gpu.u.d0;
    for (int i = 0; i < count; ++i) {
        cpu.u.d0[i] += 0.3;
        gpu.u.d0[i] += 0.3;
    }
    require(cpu.u.d0 == cpu_address && gpu.u.d0 == gpu_address, "fixture changed the background address");
    compare_j(cpu, gpu, values, cpu.u, gpu.u, "public_J_after_Solve_same_address_changed");
    compare_j(cpu, gpu, values, cpu.u, gpu.u, "public_J_after_Solve_repeated");
    std::printf("GPU_JDV_INTEGRATION_TINY_SOLVE_PASS cpu_residual=%.17g gpu_residual=%.17g\n",
                cpu_residual, gpu_residual);
}
} // namespace

int main(int argc, char**) {
    try {
        if (argc != 1) throw std::invalid_argument("usage: test_gpu_jdv_integration");
        Environment environment;
        environment.set("AMSS_TP_PRECONDITIONER", "mini");
        environment.set("AMSS_TP_PARDISO", "0");
        environment.set("AMSS_TP_AMG_BACKEND", "cpu");
        environment.set("AMSS_TP_RELAX_BACKEND", "cpu");
        environment.set("AMSS_TP_AMG_GPUS", "1");
        environment.set("AMSS_TP_SPECTRAL_GPUS", "1");
        environment.set("AMSS_TP_AMG_CPU_MODE", "serial");
        environment.set("AMSS_TP_AMG_SETUP_MODE", "legacy");
        environment.set("AMSS_TP_AMG_COARSE", "lu");
        environment.set("AMSS_TP_AMG_CPU_FUSION", "0");
        environment.set("AMSS_TP_AMG_CPU_PROFILE", "0");
        environment.set("AMSS_TP_AMG_CYCLES", "2");
        environment.set("AMSS_TP_AMG_CPU_COLOR_POLICY", "conservative");
        environment.set("AMSS_TP_AMG_REFRESH_INTERVAL", "0");
        environment.set("AMSS_TP_INTERPOLATION", "legacy");
        environment.mode(false);
        auto cpu = solver();
        environment.mode(true);
        auto gpu = solver();
        // Both objects capture their backend choices in their constructors.
        // Flip the ambient choices afterwards to exercise that contract.
        environment.mode(false);
        Fields shared, distinct;
        fill_background(shared, 0.02);
        fill_background(distinct, 0.18);
        const auto values = vector_values();
        const auto first = compare_j(*cpu, *gpu, values, shared.d, shared.d, "public_J_before_Solve");
        const double* address = shared.d.d0;
        for (int i = 0; i < count; ++i) shared.d.d0[i] += 0.12;
        require(shared.d.d0 == address, "in-place fixture changed its address");
        const auto changed = compare_j(*cpu, *gpu, values, shared.d, shared.d, "same_address_changed_background");
        require(difference(first.data(), changed.data()) > 1e-12,
                "background-change fixture does not measurably change J");
        const auto repeated = compare_j(*cpu, *gpu, values, shared.d, shared.d, "same_address_repeated_background");
        require(difference(changed.data(), repeated.data()) == 0, "repeated public J is not deterministic");
        require(distinct.d.d0 != shared.d.d0, "different-pointer fixture aliases");
        compare_j(*cpu, *gpu, values, distinct.d, distinct.d, "different_background_pointer");
        environment.mode(true);
        compare_j(*cpu, *gpu, values, shared.d, shared.d, "constructor_options_retained");
        from_f(*cpu, *gpu);
        full_solve_then_j(*cpu, *gpu);
        std::puts("GPU_JDV_INTEGRATION_TEST_PASS independent_oracle=test_cuda_jacobian");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "GPU_JDV_INTEGRATION_TEST_FAIL: %s\n", error.what());
        return 1;
    }
}
