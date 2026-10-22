// Link this test with the ORIGINAL CPU TwoPunctures.C and CudaSpectral.o.
// The reference must not contain the CUDA dispatch under test.
#include "TwoPunctures.h"
#include "CudaSpectral.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct Fields {
    std::vector<std::vector<double>> values;
    TwoPunctures::derivs d;
    explicit Fields(int count) : values(10, std::vector<double>(count, 0.0)) {
        d = {values[0].data(), values[1].data(), values[2].data(), values[3].data(),
             values[4].data(), values[5].data(), values[6].data(), values[7].data(),
             values[8].data(), values[9].data()};
    }
    void apply(CudaSpectral& cuda, int nv, int na, int nb, int np) {
        cuda.apply(nv, na, nb, np, d.d0, d.d1, d.d2, d.d3, d.d11,
                   d.d12, d.d13, d.d22, d.d23, d.d33);
    }
};

// The ordinary component test obeys AMSS_TP_SPECTRAL_GPUS. --dual additionally
// checks resource replacement and exact agreement while toggling 1 -> 2 -> 1.
// It deliberately fails (rather than skips) when two devices are unavailable.
struct SavedGpuCount {
    bool present;
    std::string old_value;
    SavedGpuCount() : present(std::getenv("AMSS_TP_SPECTRAL_GPUS") != nullptr),
                      old_value(present ? std::getenv("AMSS_TP_SPECTRAL_GPUS") : "") {}
    static void set(const char* value) {
#ifdef _WIN32
        const std::string assignment = std::string("AMSS_TP_SPECTRAL_GPUS=") + value;
        if (_putenv(assignment.c_str())) throw std::runtime_error("cannot select spectral GPU count");
#else
        if (setenv("AMSS_TP_SPECTRAL_GPUS", value, 1))
            throw std::runtime_error("cannot select spectral GPU count");
#endif
    }
    ~SavedGpuCount() {
#ifdef _WIN32
        const std::string assignment = std::string("AMSS_TP_SPECTRAL_GPUS=") + old_value;
        _putenv(assignment.c_str());
#else
        if (present) setenv("AMSS_TP_SPECTRAL_GPUS", old_value.c_str(), 1);
        else unsetenv("AMSS_TP_SPECTRAL_GPUS");
#endif
    }
};

void check_device_count_switch(CudaSpectral& cuda) {
    SavedGpuCount saved;
    // 105 Fourier lines split unevenly; each phi slab has three planes.
    const int nv = 3, na = 7, nb = 5, np = 6, count = nv * na * nb * np;
    Fields one(count), two(count);
    for (int repetition = 0; repetition < 2; ++repetition) {
        for (int i = 0; i < count; ++i) {
            const double value = std::sin(0.17 * (i + 1) * (repetition + 1));
            one.values[0][i] = two.values[0][i] = value;
        }
        SavedGpuCount::set("1");
        one.apply(cuda, nv, na, nb, np);
        SavedGpuCount::set("2");
        two.apply(cuda, nv, na, nb, np);
        for (int field = 0; field < 10; ++field)
            if (std::memcmp(one.values[field].data(), two.values[field].data(),
                            size_t(count) * sizeof(double)) != 0)
                throw std::runtime_error("one/two-device spectral results differ");
        // Same dimensions, new input, same dual workspace: no stale slab reuse.
        for (int i = 0; i < count; ++i) one.values[0][i] = two.values[0][i] = 0.0;
        two.apply(cuda, nv, na, nb, np);
        SavedGpuCount::set("1");
        one.apply(cuda, nv, na, nb, np);
        for (int field = 0; field < 10; ++field)
            if (std::memcmp(one.values[field].data(), two.values[field].data(),
                            size_t(count) * sizeof(double)) != 0)
                throw std::runtime_error("dual-device reset/reuse changed spectral results");
    }
    std::puts("CUDA_SPECTRAL_DUAL_SWITCH_PASS sequence=1,2,2,1 bitwise_equal=1");
}

void check(CudaSpectral& cuda, int nv, int na, int nb, int np, bool random) {
    TwoPunctures reference(0.5, 0.5, 5.0, 0., 0., 0., 0., 0., 0.,
                           0., 0., 0., 0., 0., 0., na, nb, np,
                           0.5, 0.5, 1e-8, 5e-12, 50);
    Fields cpu(nv * na * nb * np), gpu(nv * na * nb * np);
    std::mt19937_64 gen(8813);
    std::uniform_real_distribution<double> dist(-0.01, 0.01);
    for (int k = 0; k < np; ++k)
        for (int j = 0; j < nb; ++j)
            for (int i = 0; i < na; ++i)
                for (int q = 0; q < nv; ++q) {
                    const int idx = q + nv * (i + na * (j + nb * k));
                    const double x = -std::cos(Pih * (2 * i + 1) / na);
                    const double y = -std::cos(Pih * (2 * j + 1) / nb);
                    const double phi = 2. * Pi * k / np;
                    cpu.d.d0[idx] = random ? dist(gen) : (q + 1) *
                        (x * x * x + y * y + std::sin(phi) + x * y * std::cos(phi)
                         + 0.3 * std::cos((np / 2) * phi));
                }
    gpu.values[0] = cpu.values[0];
    // Vector assignment may reallocate; update the one pointer it owns.
    gpu.d.d0 = gpu.values[0].data();
    reference.Derivatives_AB3(nv, na, nb, np, cpu.d);
    gpu.apply(cuda, nv, na, nb, np);
    double absolute = 0., scaled = 0., analytic = 0., cpu_analytic = 0.;
    for (int field = 1; field < 10; ++field)
        for (size_t i = 0; i < cpu.values[field].size(); ++i) {
            const double expected = cpu.values[field][i], actual = gpu.values[field][i];
            if (!std::isfinite(actual)) throw std::runtime_error("nonfinite CUDA derivative");
            absolute = std::max(absolute, std::abs(actual - expected));
            scaled = std::max(scaled, std::abs(actual - expected) / (1. + std::abs(expected)));
        }
    if (cpu.values[0] != gpu.values[0]) throw std::runtime_error("input modified");
    if (!random)
        for (int k = 0; k < np; ++k)
            for (int j = 0; j < nb; ++j)
                for (int i = 0; i < na; ++i)
                    for (int q = 0; q < nv; ++q) {
                        const int idx = q + nv * (i + na * (j + nb * k));
                        const double x = -std::cos(Pih * (2 * i + 1) / na);
                        const double y = -std::cos(Pih * (2 * j + 1) / nb);
                        const double phi = 2. * Pi * k / np, m = np / 2;
                        const double expected[] = {0., 3*x*x+y*std::cos(phi),
                            2*y+x*std::cos(phi), std::cos(phi)-x*y*std::sin(phi),
                            6*x, std::cos(phi), -y*std::sin(phi), 2.,
                            -x*std::sin(phi), -std::sin(phi)-x*y*std::cos(phi)-0.3*m*m*std::cos(m*phi)};
                        for (int field = 1; field < 10; ++field) {
                            analytic = std::max(analytic,
                                std::abs(gpu.values[field][idx] - (q + 1) * expected[field]));
                            cpu_analytic = std::max(cpu_analytic,
                                std::abs(cpu.values[field][idx] - (q + 1) * expected[field]));
                        }
                    }
    std::printf("CUDA_SPECTRAL_CHECK nvar=%d dims=%d,%d,%d random=%d max_abs=%.17g max_scaled=%.17g analytic=%.17g cpu_analytic=%.17g\n",
                nv, na, nb, np, int(random), absolute, scaled, analytic, cpu_analytic);
    if (scaled > 2e-10 || (!random && analytic > 5e-8))
        throw std::runtime_error("CUDA spectral derivative mismatch");
}

int main(int argc, char** argv) {
    try {
        const bool dual = argc == 2 && std::strcmp(argv[1], "--dual") == 0;
        if (argc > 1 && !dual) throw std::invalid_argument("usage: test_cuda_spectral [--dual]");
        CudaSpectral first;
        check(first, 2, 7, 6, 8, false);
        check(first, 3, 9, 5, 10, true);
        {
            CudaSpectral independent;
            check(independent, 1, 50, 50, 26, true);
            check(first, 1, 50, 50, 26, false);
        }
        check(first, 1, 6, 5, 8, false);
        check(first, 1, 2, 2, 2, true);
        check(first, 1, 512, 2, 2, true);
        check(first, 1, 2, 512, 2, true);
        check(first, 1, 2, 2, 512, true);
        bool rejected = false;
        Fields invalid(100);
        try { invalid.apply(first, 1, 5, 5, 3); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("odd Fourier grid was accepted");
        {
            SavedGpuCount saved;
            const char* invalid_counts[] = {"0", "3", "", "two"};
            for (const char* value : invalid_counts) {
                SavedGpuCount::set(value);
                rejected = false;
                try { invalid.apply(first, 1, 2, 2, 2); }
                catch (const std::invalid_argument&) { rejected = true; }
                if (!rejected) throw std::runtime_error("invalid GPU count was accepted");
            }
        }
        if (dual) check_device_count_switch(first);
        std::puts("CUDA_SPECTRAL_TEST_PASS");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "CUDA_SPECTRAL_TEST_FAIL: %s\n", error.what());
        return 1;
    }
}
