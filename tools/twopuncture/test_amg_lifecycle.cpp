// Standalone ownership/linearity regression for the handwritten preconditioner.
// Example: c++ -std=c++14 -O2 -I AMSS_NCKU_source \
//   tools/twopuncture/test_amg_lifecycle.cpp \
//   AMSS_NCKU_source/MiniAMGPreconditioner.cpp AMSS_NCKU_source/minihypre.cpp \
//   -o test_amg_lifecycle && ./test_amg_lifecycle
#include "MiniAMGPreconditioner.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Matrix {
  int n;
  std::vector<int> count;
  std::vector<std::vector<int>> cols;
  std::vector<std::vector<double>> values;
  std::vector<int*> col_ptr;
  std::vector<double*> val_ptr;
  Matrix(int size, double diagonal)
      : n(size), count(n), cols(n), values(n), col_ptr(n), val_ptr(n) {
    for (int i = 0; i < n; ++i) {
      if (i > 0) { cols[i].push_back(i - 1); values[i].push_back(-1.0); }
      cols[i].push_back(i); values[i].push_back(diagonal + 0.03 * (i % 7));
      if (i + 1 < n) { cols[i].push_back(i + 1); values[i].push_back(-1.0); }
      count[i] = static_cast<int>(cols[i].size());
      col_ptr[i] = cols[i].data(); val_ptr[i] = values[i].data();
    }
  }
  void setup(MiniAMGPreconditioner& amg) {
    amg.setup(n, count.data(), col_ptr.data(), val_ptr.data());
  }
};

std::vector<double> rhs(int n, double phase) {
  std::vector<double> result(n);
  for (int i = 0; i < n; ++i)
    result[i] = std::sin(0.027 * i + phase) + 0.2 * std::cos(0.13 * i);
  return result;
}

std::vector<double> apply(MiniAMGPreconditioner& amg, const std::vector<double>& b) {
  // Poison the user output to detect dependence on an incoming guess or holes.
  std::vector<double> result(b.size(), std::numeric_limits<double>::quiet_NaN());
  amg.apply(b.data(), result.data());
  for (double value : result) require(std::isfinite(value), "non-finite output");
  return result;
}

double difference(const std::vector<double>& a, const std::vector<double>& b) {
  require(a.size() == b.size(), "size mismatch");
  double d = 0.0;
  for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
  return d;
}

void same(const std::vector<double>& a, const std::vector<double>& b, const char* message) {
  double scale = 1.0;
  for (double value : b) scale = std::max(scale, std::abs(value));
  require(difference(a, b) < 5e-13 * scale, message);
}
}

int main() {
  try {
    Matrix a(511, 2.8), b(257, 3.9), changed(511, 7.1);
    const auto f = rhs(a.n, 0.2), g = rhs(a.n, -0.7), fb = rhs(b.n, 0.5);
    MiniAMGPreconditioner first;
    require(!first.ready(), "new instance unexpectedly ready");
    bool rejected = false;
    try { apply(first, f); } catch (const std::logic_error&) { rejected = true; }
    require(rejected, "apply before setup was not rejected");
    a.setup(first);
    const auto af = apply(first, f);
    {
      MiniAMGPreconditioner other_size, same_size;
      b.setup(other_size);
      changed.setup(same_size);
      const auto bf = apply(other_size, fb);
      const auto cf = apply(same_size, f);
      require(difference(af, cf) > 1e-3, "changed matrix did not affect output");
      same(apply(first, f), af, "second instance contaminated first instance");
      same(apply(other_size, fb), bf, "same-size instance contaminated other size");
      same(apply(same_size, f), cf, "interleaved apply changed fixed preconditioner");
    }
    same(apply(first, f), af, "destroying another instance corrupted first instance");

    const auto ag = apply(first, g);
    std::vector<double> combination(a.n), expected(a.n);
    for (int i = 0; i < a.n; ++i) {
      combination[i] = 1.7 * f[i] - 0.4 * g[i];
      expected[i] = 1.7 * af[i] - 0.4 * ag[i];
    }
    same(apply(first, combination), expected, "preconditioner is not linear");
    same(apply(first, f), af, "previous rhs or solution leaked into next apply");
    const std::vector<double> zero(a.n, 0.0);
    same(apply(first, zero), zero, "zero rhs retained an old solution");

    first.reset();
    first.reset();
    require(!first.ready() && first.apply_count() == 0 && first.setup_seconds() == 0.0 &&
            first.apply_seconds() == 0.0, "reset did not clear readiness/statistics");
    changed.setup(first);
    MiniAMGPreconditioner fresh;
    changed.setup(fresh);
    same(apply(first, f), apply(fresh, f), "same-size reset reused stale matrix");
    b.setup(first); b.setup(fresh);
    same(apply(first, fb), apply(fresh, fb), "shrinking setup reused stale matrix");
    a.setup(first); a.setup(fresh);
    same(apply(first, f), apply(fresh, f), "growing setup reused stale matrix");
    same(apply(first, f), af, "rebuilding original matrix changed preconditioner");
    // Caller buffers can be reused/freed after setup; hierarchy must own a copy.
    for (auto& row : a.values) std::fill(row.begin(), row.end(), 0.0);
    same(apply(first, f), af, "hierarchy retained borrowed matrix values");
    std::cout << "AMG_LIFECYCLE pass=1 instances=3 sizes=511,257 "
                 "same_size_coefficients=2 reset=1 re_setup=1 linear=1 zero_guess=1\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "AMG_LIFECYCLE pass=0 error=" << error.what() << '\n';
    return 1;
  }
}
