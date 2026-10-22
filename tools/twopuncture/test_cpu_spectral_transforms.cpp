// Standalone CPU test; link only CpuSpectralTransforms.cpp, serial FFTW, pthread.
// References below use the original direct formulas, not FFTW transforms.
#include "CpuSpectralTransforms.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
const double pi = 3.141592653589793238462643383279502884;
struct Check {
    std::string name;
    int n;
    double absolute, scaled, limit;
};

std::vector<double> direct_cheb(const std::vector<double>& input, int inv) {
    const int n = static_cast<int>(input.size());
    std::vector<double> output(n);
    const double pion = pi / n;
    if (!inv) {
        int sign = 1;
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k) sum += input[k] * std::cos(pion * j * (k + 0.5));
            output[j] = (2.0 / n) * sum * sign;
            sign = -sign;
        }
    } else {
        for (int j = 0; j < n; ++j) {
            double sum = -0.5 * input[0];
            int sign = 1;
            for (int k = 0; k < n; ++k) {
                sum += input[k] * std::cos(pion * (j + 0.5) * k) * sign;
                sign = -sign;
            }
            output[j] = sum;
        }
    }
    return output;
}

std::vector<double> direct_fourier(const std::vector<double>& input, int inv) {
    const int n = static_cast<int>(input.size()), half = n / 2;
    const double fac = 1.0 / half, pi_fac = pi * fac;
    std::vector<double> output(n, 0.0);
    if (!inv) {
        for (int l = 0; l <= half; ++l) {
            const double x1 = pi_fac * l;
            for (int k = 0; k < n; ++k) {
                const double x = x1 * k;
                output[l] += fac * input[k] * std::cos(x);
                if (l > 0 && l < half) output[half + l] += fac * input[k] * std::sin(x);
            }
        }
    } else {
        int sign = 1;
        for (int k = 0; k < n; ++k) {
            output[k] = 0.5 * (input[0] + input[half] * sign);
            const double x1 = pi_fac * k;
            for (int l = 1; l < half; ++l) {
                const double x = x1 * l;
                output[k] += input[l] * std::cos(x) + input[half + l] * std::sin(x);
            }
            sign = -sign;
        }
    }
    return output;
}

void compare(std::vector<Check>& checks, const std::string& name,
             const std::vector<double>& actual, const std::vector<double>& expected,
             bool roundtrip = false) {
    if (actual.size() != expected.size()) throw std::runtime_error("test size mismatch");
    double absolute = 0.0, reference = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]))
            throw std::runtime_error(name + ": nonfinite result");
        absolute = std::max(absolute, std::abs(actual[i] - expected[i]));
        reference = std::max(reference, std::abs(expected[i]));
    }
    // Direct trigonometric sums accumulate rounding error; roundtrips avoid
    // that reference error and have a stricter independent tolerance.
    const double limit = roundtrip ? 2e-13 * (1.0 + reference) : 1e-12 + 5e-13 * reference;
    checks.push_back({name, static_cast<int>(actual.size()), absolute, absolute/(1.0+reference), limit});
    if (absolute > limit) throw std::runtime_error(name + ": transform mismatch");
}

std::vector<double> fixture(int n, int kind, int seed) {
    std::vector<double> result(n);
    for (int i = 0; i < n; ++i) {
        if (kind == 0) result[i] = 1.25;
        else if (kind == 1) result[i] = i == (n / 3) ? -2.75 : 0.0;
        else if (kind == 2) result[i] = (i % 2 ? -1.0 : 1.0) * (1.0 + 0.002*i);
        else result[i] = std::sin(0.173*(i+1)*(seed+1)) + 0.4*std::cos(0.311*i) + 0.001*i;
    }
    return result;
}

void check_length(std::vector<Check>& checks, int n, bool fourier, int seed) {
    for (int kind = 0; kind < 4; ++kind) {
        const auto input = fixture(n, kind, seed);
        const std::string prefix = std::string(fourier ? "fourier" : "cheb") + "_fixture" + std::to_string(kind);
        for (int inv = 0; inv <= 1; ++inv) {
            auto actual = input;
            const auto expected = fourier ? direct_fourier(input, inv) : direct_cheb(input, inv);
            if (fourier) CpuSpectralTransforms::fourier(actual.data(), n, inv);
            else CpuSpectralTransforms::cheb_zeros(actual.data(), n, inv);
            compare(checks, prefix + (inv ? "_inverse" : "_forward"), actual, expected);
            // Repeated execution must not depend on scratch left by another direction.
            auto again = input;
            if (fourier) CpuSpectralTransforms::fourier(again.data(), n, inv);
            else CpuSpectralTransforms::cheb_zeros(again.data(), n, inv);
            compare(checks, prefix + (inv ? "_inverse_repeat" : "_forward_repeat"), again, actual, true);
        }
        auto recovered = input;
        if (fourier) {
            CpuSpectralTransforms::fourier(recovered.data(), n, 0);
            CpuSpectralTransforms::fourier(recovered.data(), n, 1);
        } else {
            CpuSpectralTransforms::cheb_zeros(recovered.data(), n, 0);
            CpuSpectralTransforms::cheb_zeros(recovered.data(), n, 1);
        }
        compare(checks, prefix + "_roundtrip", recovered, input, true);
    }
}

void known_modes(std::vector<Check>& checks) {
    for (int n : {1, 2, 7, 16, 50}) {
        for (int mode : {0, n / 2, n - 1}) {
            std::vector<double> values(n), expected(n, 0.0);
            for (int j = 0; j < n; ++j) {
                const double x = -std::cos(pi * (j + 0.5) / n);
                double t0 = 1.0, t1 = x;
                for (int k = 2; k <= mode; ++k) { const double t = 2*x*t1-t0; t0=t1; t1=t; }
                values[j] = mode == 0 ? t0 : t1;
            }
            expected[mode] = mode == 0 ? 2.0 : 1.0;
            CpuSpectralTransforms::cheb_zeros(values.data(), n, 0);
            compare(checks, "cheb_T" + std::to_string(mode), values, expected);
        }
    }
    for (int n : {2, 4, 6, 26, 64}) {
        const int half = n / 2;
        for (int mode : {0, half / 2, half}) {
            std::vector<double> values(n), expected(n, 0.0);
            for (int j = 0; j < n; ++j) values[j] = std::cos(2*pi*mode*j/n);
            expected[mode] = mode == 0 || mode == half ? 2.0 : 1.0;
            CpuSpectralTransforms::fourier(values.data(), n, 0);
            compare(checks, "fourier_cos" + std::to_string(mode), values, expected);
        }
        if (half > 1) {
            std::vector<double> values(n), expected(n, 0.0);
            for (int j = 0; j < n; ++j) values[j] = std::sin(2*pi*j/n);
            expected[half + 1] = 1.0;
            CpuSpectralTransforms::fourier(values.data(), n, 0);
            compare(checks, "fourier_positive_sine", values, expected);
        }
    }
}

void invalid_arguments() {
    using Transform = void (*)(double*, int, int);
    int rejected = 0;
    for (Transform transform : {&CpuSpectralTransforms::cheb_zeros, &CpuSpectralTransforms::fourier}) {
        for (const auto& item : std::vector<std::pair<int,int>>{{0,0},{-1,0},{2,-1},{2,2}}) {
            double input[2] = {7.0, -3.0};
            try { transform(input, item.first, item.second); }
            catch (const std::invalid_argument&) { ++rejected; }
            if (input[0] != 7.0 || input[1] != -3.0) throw std::runtime_error("invalid call changed input");
        }
        try { transform(nullptr, 2, 0); }
        catch (const std::invalid_argument&) { ++rejected; }
    }
    for (int n : {1,3}) {
        double input[3] = {7.0,-3.0,5.0};
        try { CpuSpectralTransforms::fourier(input,n,0); }
        catch (const std::invalid_argument&) { ++rejected; }
        if (input[0]!=7.0 || input[1]!=-3.0 || input[2]!=5.0)
            throw std::runtime_error("invalid Fourier length changed input");
    }
    if (rejected != 12) throw std::runtime_error("invalid transform argument was accepted");
    std::printf("CPU_SPECTRAL_INVALID rejected=%d expected=12\n", rejected);
}

void concurrent_planning(std::vector<Check>& checks) {
    // New lengths per thread exercise simultaneous planner use; a second round
    // also checks thread-local destruction and recreation. No threaded FFTW.
    for (int round = 0; round < 2; ++round) {
        std::atomic<int> waiting{0};
        std::atomic<bool> start{false};
        std::exception_ptr failures[2];
        std::vector<Check> local[2];
        auto worker = [&](int id) {
            ++waiting;
            while (!start.load()) std::this_thread::yield();
            try {
                for (int pass = 0; pass < 3; ++pass) {
                    check_length(local[id], 37+2*id, false, round+pass+id);
                    check_length(local[id], 38+4*id, true, round+pass+id);
                    check_length(local[id], 23, false, round+pass+id);
                    check_length(local[id], 46, true, round+pass+id);
                }
            } catch (...) { failures[id] = std::current_exception(); }
        };
        std::thread first(worker,0);
        std::thread second;
        try { second = std::thread(worker,1); }
        catch (...) { start = true; first.join(); throw; }
        while (waiting.load() != 2) std::this_thread::yield();
        start = true;
        first.join(); second.join();
        for (int id = 0; id < 2; ++id) {
            checks.insert(checks.end(),local[id].begin(),local[id].end());
            if (failures[id]) std::rethrow_exception(failures[id]);
        }
    }
    std::puts("CPU_SPECTRAL_CONCURRENCY threads=2 rounds=2 fftw_threads=1");
}
} // namespace

int main() {
    std::vector<Check> checks;
    try {
        invalid_arguments();
        known_modes(checks);
        for (int n : {1,2,3,4,5,7,8,9,13,16,25,32,50,64,65,100,127,128,257})
            check_length(checks,n,false,1);
        for (int n : {2,4,6,8,10,14,16,26,32,50,64,100,128,256})
            check_length(checks,n,true,2);
        concurrent_planning(checks);
        double maximum_absolute = 0.0, maximum_scaled = 0.0;
        for (const auto& check : checks) {
            maximum_absolute = std::max(maximum_absolute,check.absolute);
            maximum_scaled = std::max(maximum_scaled,check.scaled);
            std::printf("CPU_SPECTRAL_CHECK case=%s n=%d abs=%.17g scaled=%.17g limit=%.17g status=PASS\n",
                        check.name.c_str(),check.n,check.absolute,check.scaled,check.limit);
        }
        std::printf("CPU_SPECTRAL_TRANSFORMS_PASS checks=%zu max_abs=%.17g max_scaled=%.17g\n",
                    checks.size(),maximum_absolute,maximum_scaled);
        return 0;
    } catch (const std::exception& error) {
        if (!checks.empty()) {
            const auto& check=checks.back();
            std::fprintf(stderr,"CPU_SPECTRAL_LAST_CHECK case=%s n=%d abs=%.17g scaled=%.17g limit=%.17g\n",
                         check.name.c_str(),check.n,check.absolute,check.scaled,check.limit);
        }
        std::fprintf(stderr,"CPU_SPECTRAL_TRANSFORMS_FAIL %s\n",error.what());
        return 1;
    }
}
