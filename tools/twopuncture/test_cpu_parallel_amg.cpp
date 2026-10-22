// CPU AMG correctness checks through the public local HYPRE compatibility API.
// No TwoPunctures/evolution executable is invoked. Example, from repo root:
/* g++ -std=c++14 -O2 -fopenmp -I AMSS_NCKU_source \
     tools/twopuncture/test_cpu_parallel_amg.cpp AMSS_NCKU_source/minihypre.cpp \
     -o test_cpu_parallel_amg */
// ./test_cpu_parallel_amg                 # requires the new mode/log contract
// ./test_cpu_parallel_amg --serial-reference  # also works with the old shim
// ./test_cpu_parallel_amg --fusion-serial # new fusion/profile checks without OpenMP
// Fixed two-cycle outputs may differ between lexicographic and colored GS.
// Only setup-preserving and same-order thread comparisons require bitwise equality.
#include "HYPRE.h"
#include "TinyCoarseLU.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#include <io.h>
#if defined(__MINGW32__) && defined(__STRICT_ANSI__)
// The older MinGW headers hide these CRT declarations in strict C++ mode.
extern "C" int _putenv(const char*);
extern "C" int _fileno(FILE*);
#endif
#define TP_DUP _dup
#define TP_DUP2 _dup2
#define TP_CLOSE _close
#define TP_FILENO _fileno
#else
#include <unistd.h>
#define TP_DUP dup
#define TP_DUP2 dup2
#define TP_CLOSE close
#define TP_FILENO fileno
#endif

namespace {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
void check(int status) { require(status == 0, "HYPRE compatibility API failed"); }
void environment(const char* key, const char* value) {
#ifdef _WIN32
    require(_putenv((std::string(key) + "=" + value).c_str()) == 0, "cannot set test environment");
#else
    require(setenv(key, value, 1) == 0, "cannot set test environment");
#endif
}
void threads(int count) {
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(count);
    int actual = 0;
#pragma omp parallel
    {
#pragma omp single
        actual = omp_get_num_threads();
    }
    require(actual == count, "OpenMP runtime did not create the requested thread count");
#else
    require(count == 1, "parallel checks require compilation with -fopenmp");
#endif
}
void mode(const char* cpu, const char* setup, const char* coarse, int count,
          const char* fusion = "0", const char* profile = "0") {
    environment("AMSS_TP_AMG_BACKEND", "cpu");
    environment("AMSS_TP_AMG_CPU_MODE", cpu);
    environment("AMSS_TP_AMG_SETUP_MODE", setup);
    environment("AMSS_TP_AMG_COARSE", coarse);
    environment("AMSS_TP_AMG_CPU_FUSION", fusion);
    environment("AMSS_TP_AMG_CPU_PROFILE", profile);
    threads(count);
}

// Capture and replay the solver's actual diagnostic records. Without checking
// these, an old shim that ignores new environment keys could falsely pass.
class CaptureStdout {
    FILE* temporary_ = nullptr;
    int saved_ = -1;
    void restore() noexcept {
        if (saved_ >= 0) {
            std::fflush(stdout);
            TP_DUP2(saved_, TP_FILENO(stdout));
            TP_CLOSE(saved_);
            saved_ = -1;
        }
    }
public:
    CaptureStdout() {
        std::fflush(stdout);
        temporary_ = std::tmpfile();
        require(temporary_ != nullptr, "cannot create temporary diagnostic capture");
        saved_ = TP_DUP(TP_FILENO(stdout));
        if (saved_ < 0 || TP_DUP2(TP_FILENO(temporary_), TP_FILENO(stdout)) < 0) {
            restore(); std::fclose(temporary_); temporary_ = nullptr;
            throw std::runtime_error("cannot redirect diagnostic output");
        }
    }
    ~CaptureStdout() { restore(); if (temporary_) std::fclose(temporary_); }
    std::string finish() {
        restore();
        std::rewind(temporary_);
        std::string text;
        char buffer[4096];
        while (const size_t count = std::fread(buffer, 1, sizeof(buffer), temporary_))
            text.append(buffer, count);
        require(!std::ferror(temporary_), "cannot read solver diagnostics");
        std::cout << text << std::flush;
        return text;
    }
};

struct Matrix {
    int n = 0;
    std::vector<int> row{0}, col;
    std::vector<double> value;
};
Matrix band(int n, bool upper_only, int reach) {
    Matrix a; a.n = n;
    for (int r = 0; r < n; ++r) {
        std::map<int, double> entries;
        double magnitude = 0;
        for (int offset = 1; offset <= reach; offset += 2) {
            if (!upper_only && r >= offset) entries[r-offset] = -0.37 / offset;
            if (r+offset < n) entries[r+offset] = -0.61 / offset;
        }
        for (const auto& entry : entries) magnitude += std::abs(entry.second);
        entries[r] = magnitude + 1.25 + 0.01 * (r % 7);
        for (const auto& entry : entries) {
            a.col.push_back(entry.first); a.value.push_back(entry.second);
        }
        a.row.push_back(static_cast<int>(a.col.size()));
    }
    return a;
}
Matrix directed_pairs(int n) {
    Matrix a; a.n = n;
    for (int r = 0; r < n; ++r) {
        std::map<int, double> entries;
        const int partner = r ^ 1;
        // Opposite coefficients cancel in numerical A+A^T, but remain two
        // dependencies in the structural union used for graph coloring.
        if (partner < n) entries[partner] = (r % 2 ? -0.37 : 0.37);
        // Weak upper-only edges join the even rows. They do not affect the
        // strong graph's pair coarsening, but MUST affect the GS color graph.
        if (r % 2 == 0 && r+2 < n) entries[r+2] = -0.07;
        double magnitude = 0;
        for (const auto& item : entries) magnitude += std::abs(item.second);
        entries[r] = magnitude + 1.25;
        for (const auto& item : entries) { a.col.push_back(item.first); a.value.push_back(item.second); }
        a.row.push_back(static_cast<int>(a.col.size()));
    }
    return a;
}
Matrix from_dense(const std::vector<std::vector<double>>& dense, bool duplicate = false) {
    Matrix a; a.n = static_cast<int>(dense.size());
    for (int r = 0; r < a.n; ++r) {
        require(dense[r].size() == dense.size(), "dense matrix must be square");
        for (int c = 0; c < a.n; ++c) if (dense[r][c] != 0) {
            a.col.push_back(c); a.value.push_back(dense[r][c] * (duplicate ? 0.5 : 1.0));
            if (duplicate) { a.col.push_back(c); a.value.push_back(dense[r][c] * 0.5); }
        }
        a.row.push_back(static_cast<int>(a.col.size()));
    }
    return a;
}
std::vector<double> signal(int n, double phase) {
    std::vector<double> out(n);
    for (int i = 0; i < n; ++i) out[i] = std::sin(0.017*i+phase) + 0.2*std::cos(0.13*i);
    return out;
}
std::vector<double> multiply(const Matrix& a, const std::vector<double>& x) {
    std::vector<double> result(a.n);
    for (int r = 0; r < a.n; ++r) {
        long double sum = 0;
        for (int p = a.row[r]; p < a.row[r+1]; ++p)
            sum += static_cast<long double>(a.value[p]) * x[a.col[p]];
        result[r] = static_cast<double>(sum);
    }
    return result;
}
double infinity(const std::vector<double>& x) {
    double norm = 0;
    for (double value : x) { require(std::isfinite(value), "nonfinite vector"); norm = std::max(norm, std::abs(value)); }
    return norm;
}
double difference(const std::vector<double>& a, const std::vector<double>& b) {
    require(a.size() == b.size(), "vector size mismatch");
    double error = 0;
    for (size_t i = 0; i < a.size(); ++i) error = std::max(error, std::abs(a[i]-b[i]));
    return error;
}
void bitwise(const std::vector<double>& a, const std::vector<double>& b, const char* message) {
    require(a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()*sizeof(double)) == 0, message);
}
double backward_error(const Matrix& a, const std::vector<double>& x, const std::vector<double>& b) {
    const auto ax = multiply(a, x);
    double matrix_norm = 0;
    for (int r = 0; r < a.n; ++r) {
        double row_sum = 0;
        for (int p = a.row[r]; p < a.row[r+1]; ++p) row_sum += std::abs(a.value[p]);
        matrix_norm = std::max(matrix_norm, row_sum);
    }
    const double denominator = matrix_norm*infinity(x)+infinity(b);
    return denominator ? difference(ax, b)/denominator : difference(ax, b);
}
void accurate(const Matrix& a, const std::vector<double>& x, const std::vector<double>& b,
              const std::vector<double>& expected) {
    require(backward_error(a, x, b) <= 5e-13, "independent backward residual exceeds tolerance");
    require(difference(x, expected) <= 5e-11*std::max(1.0, infinity(expected)), "known solution differs");
}

std::map<std::string, std::string> fields(const std::string& line) {
    std::map<std::string, std::string> values;
    std::istringstream tokens(line);
    std::string token;
    tokens >> token;
    while (tokens >> token) {
        const auto equals = token.find('=');
        if (equals != std::string::npos) values[token.substr(0, equals)] = token.substr(equals+1);
    }
    return values;
}
void diagnostics(const std::string& text, const char* cpu, const char* setup,
                 const char* coarse, const Matrix& a, bool active, bool old_reference = false,
                 const char* fusion = "0", const char* profile = "0") {
    require(text.find("MINIAMG_BACKEND backend=cpu_") != std::string::npos, "actual CPU backend not logged");
    if (old_reference) return;
    bool options = false, finest = false, optimization = false;
    std::istringstream input(text); std::string line;
    while (std::getline(input, line)) {
        if (line.find("MINIAMG_CPU_OPTIMIZATION ") == 0) {
            const auto item = fields(line);
            require(item.at("fusion") == fusion && item.at("profile") == profile,
                    "actual CPU fusion/profiling settings differ");
            optimization = true;
        }
        if (line.find("MINIAMG_CPU_OPTIONS ") == 0) {
            const auto item = fields(line);
            require(item.at("cpu_mode") == cpu && item.at("setup_mode") == setup && item.at("coarse") == coarse,
                    "actual CPU setup/smoother/coarse settings differ");
            options = true;
        }
        if (line.find("MINIAMG_LEVEL ") == 0) {
            const auto item = fields(line);
            if (item.at("level") != "0") continue;
            require(std::stoi(item.at("rows")) == a.n && std::stoull(item.at("nnz")) == a.value.size(),
                    "finest level differs from test matrix");
            if (std::string(coarse) == "lu" && item.at("coarsest") == "1") {
                require(item.at("smoother") == "lu", "small API matrix did not use direct coarse LU");
            } else if (active) {
                const int colors = std::stoi(item.at("colors"));
                require(item.at("smoother") == "multicolor" && colors == 2,
                        "test failed to activate the expected two-color GS path");
                require(a.n >= 4096 && a.n >= 256*colors && a.value.size() >= 16384u*colors,
                        "parallel test does not meet production thresholds");
            } else {
                require(item.at("smoother") == "lexicographic_gs", "unexpected fine-level smoother");
            }
            finest = true;
        }
    }
    require(options && finest && optimization,
            "new mode/actual-level diagnostics missing; ignored options cannot pass");
}

class API {
    HYPRE_IJMatrix matrix_ = nullptr;
    HYPRE_IJVector rhs_ = nullptr, x_ = nullptr;
    HYPRE_Solver solver_ = nullptr;
    HYPRE_ParCSRMatrix par_matrix_ = nullptr;
    HYPRE_ParVector par_rhs_ = nullptr, par_x_ = nullptr;
    std::vector<int> indices_;
    void clear() noexcept {
        if (solver_) HYPRE_BoomerAMGDestroy(solver_);
        solver_ = nullptr;
        if (rhs_) HYPRE_IJVectorDestroy(rhs_);
        rhs_ = nullptr;
        if (x_) HYPRE_IJVectorDestroy(x_);
        x_ = nullptr;
        if (matrix_) HYPRE_IJMatrixDestroy(matrix_);
        matrix_ = nullptr;
    }
public:
    std::string log;
    API(const API&) = delete;
    API& operator=(const API&) = delete;
    explicit API(const Matrix& a) : indices_(a.n) {
        try {
            std::iota(indices_.begin(), indices_.end(), 0);
            check(HYPRE_IJMatrixCreate(AMSS_MINIHYPRE_COMM_SELF, 0, a.n-1, 0, a.n-1, &matrix_));
            check(HYPRE_IJMatrixSetObjectType(matrix_, HYPRE_PARCSR));
            check(HYPRE_IJMatrixInitialize(matrix_));
            for (int r = 0; r < a.n; ++r) {
                const int count = a.row[r+1]-a.row[r];
                check(HYPRE_IJMatrixSetValues(matrix_, 1, &count, &r, a.col.data()+a.row[r], a.value.data()+a.row[r]));
            }
            check(HYPRE_IJMatrixAssemble(matrix_));
            check(HYPRE_IJMatrixGetObject(matrix_, &par_matrix_));
            std::vector<double> zero(a.n, 0.0);
            for (auto target : {&rhs_, &x_}) {
                check(HYPRE_IJVectorCreate(AMSS_MINIHYPRE_COMM_SELF, 0, a.n-1, target));
                check(HYPRE_IJVectorSetObjectType(*target, HYPRE_PARCSR));
                check(HYPRE_IJVectorInitialize(*target));
                check(HYPRE_IJVectorSetValues(*target, a.n, indices_.data(), zero.data()));
                check(HYPRE_IJVectorAssemble(*target));
            }
            check(HYPRE_IJVectorGetObject(rhs_, &par_rhs_));
            check(HYPRE_IJVectorGetObject(x_, &par_x_));
            check(HYPRE_BoomerAMGCreate(&solver_));
            check(HYPRE_BoomerAMGSetCoarsenType(solver_, 6));
            check(HYPRE_BoomerAMGSetRelaxType(solver_, 3));
            check(HYPRE_BoomerAMGSetNumSweeps(solver_, 2));
            check(HYPRE_BoomerAMGSetStrongThreshold(solver_, 0.25));
            check(HYPRE_BoomerAMGSetMaxIter(solver_, 2));
            check(HYPRE_BoomerAMGSetTol(solver_, 0.0));
            CaptureStdout capture;
            check(HYPRE_BoomerAMGSetup(solver_, par_matrix_, par_rhs_, par_x_));
            log = capture.finish();
        } catch (...) { clear(); throw; }
    }
    ~API() { clear(); }
    std::string close() {
        CaptureStdout capture;
        clear();
        return capture.finish();
    }
    std::string setup_again() {
        CaptureStdout capture;
        check(HYPRE_BoomerAMGSetup(solver_, par_matrix_, par_rhs_, par_x_));
        log = capture.finish();
        return log;
    }
    std::vector<double> apply(const std::vector<double>& b) {
        require(b.size() == indices_.size(), "API rhs dimension mismatch");
        std::vector<double> out(b.size(), std::numeric_limits<double>::quiet_NaN());
        check(HYPRE_IJVectorSetValues(rhs_, static_cast<int>(b.size()), indices_.data(), b.data()));
        check(HYPRE_IJVectorSetValues(x_, static_cast<int>(b.size()), indices_.data(), out.data()));
        check(HYPRE_BoomerAMGSolve(solver_, par_matrix_, par_rhs_, par_x_));
        check(HYPRE_IJVectorGetValues(x_, static_cast<int>(b.size()), indices_.data(), out.data()));
        infinity(out);
        return out;
    }
};

void exercise_rhs(API& amg, int n, const std::vector<double>& expected_f,
                  const std::vector<double>& expected_g) {
    const auto f = signal(n, 0.2), g = signal(n, -0.7);
    for (int repeat = 0; repeat < 3; ++repeat) {
        bitwise(amg.apply(f), expected_f, "repeated rhs or thread count changed fixed-cycle output");
        const auto zero = amg.apply(std::vector<double>(n, 0.0));
        require(infinity(zero) == 0, "zero rhs retained previous solution");
        bitwise(amg.apply(g), expected_g, "second rhs or thread count changed fixed-cycle output");
    }
    std::vector<double> b(n), expected(n);
    for (int i = 0; i < n; ++i) { b[i] = 1.7*f[i]-0.4*g[i]; expected[i] = 1.7*expected_f[i]-0.4*expected_g[i]; }
    require(difference(amg.apply(b), expected) <= 5e-13*std::max(1.0, infinity(expected)),
            "fixed preconditioner lost linearity");
}

// An independent outer correction iteration checks the original input matrix,
// rather than accepting identical but incorrect outputs from two thread counts.
void known_solution(API& amg, const Matrix& a) {
    const auto expected = signal(a.n, 0.41), b = multiply(a, expected);
    std::vector<double> x(a.n, 0.0);
    int count = 0;
    for (; count < 30; ++count) {
        auto residual = multiply(a, x);
        for (int i = 0; i < a.n; ++i) residual[i] = b[i]-residual[i];
        if (infinity(residual) <= 2e-13*std::max(1.0, infinity(b))) break;
        const auto correction = amg.apply(residual);
        for (int i = 0; i < a.n; ++i) x[i] += correction[i];
    }
    accurate(a, x, b, expected);
    std::cout << "CPU_AMG_KNOWN_SOLUTION rows=" << a.n << " corrections=" << count
              << " backward_error=" << backward_error(a, x, b) << '\n';
}

void check_case(const Matrix& a, bool active, bool reference_only) {
    std::cout << "CPU_AMG_TEST_CASE rows=" << a.n << " nnz=" << a.value.size() << '\n';
    mode("serial", "legacy", "gs", 1);
    API baseline(a);
    diagnostics(baseline.log, "serial", "legacy", "gs", a, false, reference_only);
    const auto f = signal(a.n, 0.2), g = signal(a.n, -0.7);
    const auto af = baseline.apply(f), ag = baseline.apply(g);
    exercise_rhs(baseline, a.n, af, ag);
    known_solution(baseline, a);
    if (reference_only) return;
    {
        mode("serial", "legacy", "gs", 1, "1");
        API fused(a);
        diagnostics(fused.log, "serial", "legacy", "gs", a, false, false, "1");
        exercise_rhs(fused, a.n, af, ag);
        bitwise(baseline.apply(f), af, "fused instance changed live legacy instance");
        require(fused.close().find("MINIAMG_CPU_PROFILE_") == std::string::npos,
                "profiling-off emitted timing records");
    }
    {
        mode("serial", "omp", "gs", 4);
        API setup_parallel(a);
        diagnostics(setup_parallel.log, "serial", "omp", "gs", a, false);
        bitwise(setup_parallel.apply(f), af, "OpenMP setup changed lexicographic preconditioner bits");
        bitwise(setup_parallel.apply(g), ag, "OpenMP setup changed RAP/interpolation accumulation order");
        exercise_rhs(setup_parallel, a.n, af, ag);
    }
    mode("multicolor", "omp", "gs", 1);
    API colored(a);
    diagnostics(colored.log, "multicolor", "omp", "gs", a, active);
    const auto cf = colored.apply(f), cg = colored.apply(g);
    exercise_rhs(colored, a.n, cf, cg);
    known_solution(colored, a);
    for (int count : {1, 2, 4}) {
        mode("multicolor", "omp", "gs", count);
        API other(a);
        diagnostics(other.log, "multicolor", "omp", "gs", a, active);
        exercise_rhs(other, a.n, cf, cg);
        exercise_rhs(colored, a.n, cf, cg);
        bitwise(baseline.apply(f), af, "another live mode/instance contaminated serial reference");
        mode("multicolor", "omp", "gs", count, "1");
        API fused(a);
        diagnostics(fused.log, "multicolor", "omp", "gs", a, active, false, "1");
        exercise_rhs(fused, a.n, cf, cg);
        exercise_rhs(other, a.n, cf, cg);
        bitwise(baseline.apply(f), af, "fused parallel instance contaminated serial reference");
    }
    bitwise(baseline.apply(f), af, "destroying another hierarchy corrupted reference");
    std::cout << "CPU_AMG_CASE pass=1 rows=" << a.n << " setup_bitwise=1 thread_bitwise=1"
                 " fusion_bitwise=1 threads=1,2,4 active_multicolor=" << active
              << " zero_rhs=1 repeated_rhs=1\n";
}

void fusion_with_lu() {
    // A multilevel nonsymmetric system exercises all three fused operations,
    // followed by a real LU bottom solve (a tiny coarse-only test would not).
    const auto a = band(4097, false, 7);
    const auto f = signal(a.n, 0.2), g = signal(a.n, -0.7);
    for (const char* cpu : {"serial", "multicolor"}) {
        const bool active = std::strcmp(cpu, "multicolor") == 0;
        mode(cpu, "omp", "lu", 1);
        API legacy(a);
        diagnostics(legacy.log, cpu, "omp", "lu", a, active);
        require(legacy.log.find("smoother=lu") != std::string::npos,
                "multilevel fusion test did not reach a LU bottom solve");
        const auto af = legacy.apply(f), ag = legacy.apply(g);
        for (int count : {1, 2, 4}) {
            mode(cpu, "omp", "lu", count, "1");
            API fused(a);
            diagnostics(fused.log, cpu, "omp", "lu", a, active, false, "1");
            exercise_rhs(fused, a.n, af, ag);
            exercise_rhs(legacy, a.n, af, ag);
            if (count == 4) known_solution(fused, a);
        }
    }
    std::cout << "CPU_AMG_FUSION_LU pass=1 rows=4097 threads=1,2,4"
                 " serial_and_multicolor=1 multilevel=1 bitwise=1\n";
}

void profile_records(const std::string& text, unsigned long long expected_calls) {
    bool total_found = false;
    double total = 0, accounted = 0;
    std::map<int, std::map<std::string, unsigned long long>> phases;
    std::istringstream input(text); std::string line;
    for (; std::getline(input, line);) {
        if (line.find("MINIAMG_CPU_PROFILE_TOTAL ") == 0) {
            require(!total_found, "duplicate per-instance profile total");
            const auto item = fields(line);
            require(std::stoull(item.at("apply_calls")) == expected_calls &&
                    std::stoull(item.at("initial_zero_calls")) == expected_calls,
                    "profile apply/reset counts differ");
            total = std::stod(item.at("seconds"));
            accounted += std::stod(item.at("initial_zero_seconds"));
            // Some supported runtimes expose a coarse steady-clock tick; a
            // tiny component apply may legitimately round to zero seconds.
            require(std::isfinite(total) && total >= 0 && std::isfinite(accounted) && accounted >= 0,
                    "invalid profile total time");
            total_found = true;
        }
        if (line.find("MINIAMG_CPU_PROFILE_LEVEL ") == 0) {
            const auto item = fields(line);
            const int level = std::stoi(item.at("level"));
            const std::string phase = item.at("phase");
            require(!phases[level].count(phase), "duplicate level/phase timing");
            phases[level][phase] = std::stoull(item.at("calls"));
            const double seconds = std::stod(item.at("seconds"));
            require(std::isfinite(seconds) && seconds >= 0, "invalid per-phase profile time");
            accounted += seconds;
        }
    }
    require(total_found && phases.size() > 1, "missing multilevel CPU profile");
    int coarse_levels = 0;
    for (const auto& level : phases) {
        const auto& item = level.second;
        require(item.size() == 6, "missing CPU profile phase");
        const bool coarse = item.at("coarse") != 0;
        if (coarse) ++coarse_levels;
        require(item.at("coarse") == (coarse ? 2*expected_calls : 0), "incorrect coarse call count");
        for (const char* phase : {"pre_smooth", "residual", "restrict", "prolong", "post_smooth"})
            require(item.at(phase) == (coarse ? 0 : 2*expected_calls), "incorrect V-cycle phase count");
    }
    require(coarse_levels == 1 && accounted <= total + 1e-7,
            "profile phases include recursive time or missing bottom solve");
}

void fusion_profile_and_options() {
    const auto a = band(127, false, 7);
    const auto f = signal(a.n, 0.2), g = signal(a.n, -0.7);
    mode("serial", "legacy", "gs", 1);
    API reference(a);
    const auto af = reference.apply(f), ag = reference.apply(g);
    require(reference.close().find("MINIAMG_CPU_PROFILE_") == std::string::npos,
            "profiling-off emitted timing records");
    for (const char* fusion : {"0", "1"}) {
        mode("serial", "legacy", "gs", 1, fusion, "1");
        API profiled(a);
        diagnostics(profiled.log, "serial", "legacy", "gs", a, false, false, fusion, "1");
        bitwise(profiled.apply(f), af, "profiling changed first RHS output");
        bitwise(profiled.apply(g), ag, "profiling changed second RHS output");
        profile_records(profiled.setup_again(), 2);
        bitwise(profiled.apply(f), af, "setup-again retained stale fused/profile state");
        profile_records(profiled.close(), 1);
        require(profiled.close().empty(), "closed hierarchy emitted profile twice");
    }
    for (const char* key : {"AMSS_TP_AMG_CPU_FUSION", "AMSS_TP_AMG_CPU_PROFILE"}) {
        for (const char* value : {"", "2", "true", "-1"}) {
            mode("serial", "legacy", "gs", 1);
            environment(key, value);
            bool rejected = false;
            try { API invalid(a); }
            catch (const std::invalid_argument& error) {
                rejected = std::string(error.what()).find(key) != std::string::npos;
            }
#ifdef _WIN32
            // _putenv("key=") removes the variable on Windows, unlike POSIX.
            if (std::strlen(value) == 0) continue;
#endif
            require(rejected, std::string("invalid optimization option accepted: ") + key);
        }
        mode("serial", "legacy", "gs", 1);
        environment("AMSS_TP_AMG_BACKEND", "cuda");
        environment(key, "1");
        bool rejected = false;
        try { API invalid(a); }
        catch (const std::invalid_argument& error) {
            rejected = std::string(error.what()).find(key) != std::string::npos;
        }
        require(rejected, "CPU-only optimization silently accepted for CUDA backend");
    }
    mode("serial", "legacy", "gs", 1);
    std::cout << "CPU_AMG_FUSION_PROFILE pass=1 bitwise=1 phase_counts=1 setup_again=1"
                 " default_off=1 strict_options=1 cuda_rejected=1\n";
}

void fusion_serial() {
    fusion_profile_and_options();
    for (int n : {127, 4097}) {
        const auto a = band(n, false, 7);
        const auto f = signal(n, 0.2), g = signal(n, -0.7);
        for (const char* coarse : {"gs", "lu"}) {
            mode("serial", "legacy", coarse, 1);
            API legacy(a);
            const auto af = legacy.apply(f), ag = legacy.apply(g);
            mode("serial", "legacy", coarse, 1, "1");
            API fused(a);
            diagnostics(fused.log, "serial", "legacy", coarse, a, false, false, "1");
            exercise_rhs(fused, n, af, ag);
            exercise_rhs(legacy, n, af, ag);
            known_solution(fused, a);
        }
    }
    std::cout << "CPU_AMG_FUSION_SERIAL pass=1 bitwise=1 coarse=gs,lu"
                 " zero_rhs=1 repeated_rhs=1 multi_instance=1\n";
}

void direct_solutions(MiniAMGCoarseLU& lu, const Matrix& a) {
    lu.setup(a.n, a.row.data(), a.col.data(), a.value.data());
    require(lu.ready(), "LU setup did not become ready");
    const auto first = signal(a.n, 0.2), first_b = multiply(a, first);
    std::vector<double> saved;
    for (double phase : {0.2, -0.7, 0.0, 0.2}) {
        const auto expected = phase == 0 ? std::vector<double>(a.n, 0.0) : signal(a.n, phase);
        const auto b = multiply(a, expected);
        std::vector<double> result(a.n, std::numeric_limits<double>::quiet_NaN());
        lu.solve(b.data(), result.data());
        accurate(a, result, b, expected);
        auto alias = b;
        lu.solve(alias.data(), alias.data());
        bitwise(alias, result, "exact RHS/output aliasing changed LU answer");
        if (phase == 0.2) {
            if (saved.empty()) saved = result;
            else bitwise(result, saved, "repeated LU rhs changed answer");
        }
    }
    std::vector<double> result(a.n);
    lu.solve(first_b.data(), result.data());
    accurate(a, result, first_b, first);
}
void coarse_lu(bool reference_only) {
    // Requires swaps at both k=0 and k=1; the second swap must move stored L.
    const auto pivot = from_dense({{0,2,1},{1,0,3},{2,3,4}}, true);
    std::vector<std::vector<double>> dense(320, std::vector<double>(320));
    for (int r = 0; r < 320; ++r) {
        for (int j = 1; j <= 5; ++j) {
            int c = (r*17+j*43+11)%320;
            if (c != r) dense[r][c] += (j%2 ? -0.11 : 0.07) * j;
        }
        double magnitude = 0;
        for (double value : dense[r]) magnitude += std::abs(value);
        dense[r][r] = magnitude + 1.0;
    }
    const auto large = from_dense(dense);
    MiniAMGCoarseLU lu;
    double rhs = 1, result = 0;
    bool rejected = false;
    try { lu.solve(&rhs, &result); } catch (const std::logic_error&) { rejected = true; }
    require(rejected, "LU solve before setup was accepted");
    direct_solutions(lu, pivot);
    direct_solutions(lu, large);
    for (int bad = 0; bad < 3; ++bad) {
        direct_solutions(lu, pivot);
        Matrix invalid;
        if (bad == 0) invalid = from_dense({{1,2},{2,4}});
        if (bad == 1) { invalid = pivot; invalid.col[0] = invalid.n; }
        if (bad == 2) {
            const double huge = std::numeric_limits<double>::max();
            invalid = from_dense({{huge,huge},{-huge,huge}});
        }
        rejected = false;
        try { lu.setup(invalid.n, invalid.row.data(), invalid.col.data(), invalid.value.data()); }
        catch (const std::exception&) { rejected = true; }
        require(rejected && !lu.ready(), "failed LU setup retained an old ready factorization");
    }
    if (!reference_only) {
        // Use unique CSR entries for the public API's finest-level diagnostics.
        const auto api_matrix = from_dense({{0,2,1},{1,0,3},{2,3,4}});
        mode("serial", "legacy", "lu", 1);
        API api(api_matrix);
        diagnostics(api.log, "serial", "legacy", "lu", api_matrix, false);
        for (double phase : {0.2, -0.7, 0.0, 0.2}) {
            const auto expected = phase == 0 ? std::vector<double>(3, 0) : signal(3, phase);
            const auto b = multiply(api_matrix, expected);
            accurate(api_matrix, api.apply(b), b, expected);
        }
    }
    std::cout << "CPU_AMG_COARSE_LU pass=1 rows=3,320 multi_pivot=1 duplicate_columns=1"
                 " independent_residual=1 repeated_rhs=1 zero_rhs=1 alias=1 failure_clears_ready=1\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool reference_only = argc == 2 && std::strcmp(argv[1], "--serial-reference") == 0;
        const bool fusion_only = argc == 2 && std::strcmp(argv[1], "--fusion-serial") == 0;
        require(argc == 1 || reference_only || fusion_only,
                "usage: test_cpu_parallel_amg [--serial-reference|--fusion-serial]");
        if (fusion_only) { fusion_serial(); return 0; }
        coarse_lu(reference_only);
        if (!reference_only) fusion_profile_and_options();
        check_case(band(127, false, 1), false, reference_only);
        // Bipartite odd offsets give two colors with enough nnz/color even
        // at these sizes; unequal opposite coefficients make A nonsymmetric.
        check_case(band(4097, false, 7), true, reference_only);
        check_case(band(6500, false, 7), true, reference_only);
        // A strong pair skeleton ensures real coarsening. Upper-only weak
        // edges then require incoming neighbors in the full A+A^T color graph;
        // using only the strong graph would incorrectly give equal colors.
        check_case(directed_pairs(20001), true, reference_only);
        if (!reference_only) fusion_with_lu();
        std::cout << "CPU_PARALLEL_AMG pass=1 serial_reference_only=" << reference_only
                  << " actual_mode_logs=" << !reference_only
                  << " physical_initial_data_oracle=required_separately\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CPU_PARALLEL_AMG pass=0 error=" << error.what() << '\n';
        return 1;
    }
}
