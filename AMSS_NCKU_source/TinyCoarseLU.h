#ifndef AMSS_TINY_COARSE_LU_H
#define AMSS_TINY_COARSE_LU_H

// Optional CPU bottom solve for the handwritten AMG. A small pivoted dense LU
// is formed once during setup and reused. No BLAS/MKL dependency is required.
// This is an experimental change in preconditioner quality, not just a faster
// implementation of the previous five Gauss-Seidel sweeps.
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

class MiniAMGCoarseLU {
    int n_ = 0;
    std::vector<double> factors_;
    std::vector<int> pivots_;
public:
    bool ready() const noexcept { return n_ > 0; }

    void setup(int n, const int* rows, const int* columns, const double* values) {
        n_ = 0;
        factors_.clear();
        pivots_.clear();
        if (n < 1 || n > 512 || !rows || !columns || !values || rows[0] != 0)
            throw std::invalid_argument("MiniAMG coarse LU requires 1..512 valid CSR rows");
        std::vector<double> lu(static_cast<size_t>(n) * n, 0.0);
        std::vector<int> pivots(n);
        for (int i = 0; i < n; ++i) {
            if (rows[i] < 0 || rows[i+1] < rows[i])
                throw std::invalid_argument("MiniAMG coarse LU invalid CSR row pointers");
            for (int p = rows[i]; p < rows[i+1]; ++p) {
                if (columns[p] < 0 || columns[p] >= n || !std::isfinite(values[p]))
                    throw std::invalid_argument("MiniAMG coarse LU invalid CSR entry");
                lu[static_cast<size_t>(i)*n + columns[p]] += values[p];
            }
        }
        for (int k = 0; k < n; ++k) {
            int pivot = k;
            double largest = std::abs(lu[static_cast<size_t>(k)*n+k]);
            for (int i = k+1; i < n; ++i) {
                const double magnitude = std::abs(lu[static_cast<size_t>(i)*n+k]);
                if (magnitude > largest) { largest = magnitude; pivot = i; }
            }
            if (!std::isfinite(largest) || largest < std::numeric_limits<double>::min())
                throw std::runtime_error("MiniAMG coarse LU singular or nonfinite pivot");
            pivots[k] = pivot;
            if (pivot != k)
                for (int j = 0; j < n; ++j)
                    std::swap(lu[static_cast<size_t>(k)*n+j], lu[static_cast<size_t>(pivot)*n+j]);
            const double diagonal = lu[static_cast<size_t>(k)*n+k];
            for (int i = k+1; i < n; ++i) {
                double* row = lu.data() + static_cast<size_t>(i)*n;
                row[k] /= diagonal;
                for (int j = k+1; j < n; ++j)
                    row[j] -= row[k] * lu[static_cast<size_t>(k)*n+j];
            }
        }
        for (double value : lu)
            if (!std::isfinite(value))
                throw std::runtime_error("MiniAMG coarse LU nonfinite factor");
        factors_.swap(lu);
        pivots_.swap(pivots);
        n_ = n;
    }

    void solve(const double* rhs, double* result) const {
        if (!ready()) throw std::logic_error("MiniAMG coarse LU solve before setup");
        if (!rhs || !result) throw std::invalid_argument("MiniAMG coarse LU null vector");
        // Exact aliasing is supported; the API otherwise expects disjoint arrays.
        if (rhs != result) std::copy(rhs, rhs+n_, result);
        for (int k = 0; k < n_; ++k)
            if (pivots_[k] != k) std::swap(result[k], result[pivots_[k]]);
        for (int i = 0; i < n_; ++i)
            for (int j = 0; j < i; ++j)
                result[i] -= factors_[static_cast<size_t>(i)*n_+j] * result[j];
        for (int i = n_-1; i >= 0; --i) {
            for (int j = i+1; j < n_; ++j)
                result[i] -= factors_[static_cast<size_t>(i)*n_+j] * result[j];
            result[i] /= factors_[static_cast<size_t>(i)*n_+i];
            if (!std::isfinite(result[i]))
                throw std::runtime_error("MiniAMG coarse LU nonfinite solution");
        }
    }
};

#endif
