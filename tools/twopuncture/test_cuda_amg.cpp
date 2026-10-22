// Direct numerical check of FP64 CUDA V-cycles against an independent host
// implementation with the same multicolor ordering. Includes nonsymmetric
// edges, transfer operators, both coarse strategies, repeated/zero RHS, and
// multiple simultaneously live hierarchies. This is not a physical-solve gate;
// the separate original-operator residual oracle provides that check.
#include "MiniAMGCuda.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
struct Matrix {
    int rows = 0, columns = 0;
    std::vector<int> row, col;
    std::vector<double> values, inv;
    MiniAMGCudaCSR view() const {
        return {rows, columns, row.data(), col.data(), values.data(), inv.empty() ? nullptr : inv.data()};
    }
};
struct Level { Matrix A, P, R; };
Matrix matrix(int n, int reach = 1) {
    Matrix a; a.rows = a.columns = n; a.row.push_back(0); a.inv.resize(n);
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            double value = 0;
            if (c == r) value = 3.0 + 0.04 * (reach - 1) + 0.01 * (r % 9);
            if (c == r - 1) value = -0.7;
            if (c == r + 1) value = -1.1;
            const int distance = std::abs(c - r);
            if (distance > 1 && distance <= reach) value = -0.2 / distance;
            // Upper-only edges exercise coloring of the structural A+A^T.
            if ((r == 0 && c == 2) || (r == 2 && c == 5)) value = 0.13;
            if (value) { a.col.push_back(c); a.values.push_back(value); }
        }
        a.inv[r] = 1.0 / (3.0 + 0.04 * (reach - 1) + 0.01 * (r % 9));
        a.row.push_back(static_cast<int>(a.col.size()));
    }
    return a;
}
std::vector<Level> hierarchy(int n, bool two_levels, int reach = 1) {
    std::vector<Level> levels(two_levels ? 2 : 1);
    levels[0].A = matrix(n, reach);
    if (!two_levels) return levels;
    const int nc = (n + 1) / 2;
    levels[1].A = matrix(nc, reach);
    Matrix& p = levels[0].P; p.rows = n; p.columns = nc; p.row.push_back(0);
    for (int r = 0; r < n; ++r) {
        p.col.push_back(r / 2); p.values.push_back(1.0); p.row.push_back(r + 1);
    }
    Matrix& restriction = levels[0].R;
    restriction.rows = nc; restriction.columns = n; restriction.row.push_back(0);
    for (int r = 0; r < nc; ++r) {
        for (int c = 2 * r; c < std::min(n, 2 * r + 2); ++c) {
            restriction.col.push_back(c);
            restriction.values.push_back((2 * r + 1 < n) ? 0.5 : 1.0);
        }
        restriction.row.push_back(static_cast<int>(restriction.col.size()));
    }
    return levels;
}
std::vector<double> multiply(const Matrix& a, const std::vector<double>& x) {
    std::vector<double> result(a.rows);
    for (int r = 0; r < a.rows; ++r)
        for (int p = a.row[r]; p < a.row[r + 1]; ++p)
            result[r] += a.values[p] * x[a.col[p]];
    return result;
}
std::vector<std::vector<int>> colors(const Matrix& a) {
    // Dense adjacency is deliberately independent of the backend's sparse
    // incoming-neighbor implementation; these regression matrices are small.
    std::vector<std::vector<bool>> edges(a.rows, std::vector<bool>(a.rows));
    for (int r = 0; r < a.rows; ++r)
        for (int p = a.row[r]; p < a.row[r + 1]; ++p)
            if (a.col[p] != r) edges[r][a.col[p]] = edges[a.col[p]][r] = true;
    std::vector<int> assigned(a.rows, -1);
    std::vector<std::vector<int>> groups;
    for (int r = 0; r < a.rows; ++r) {
        std::vector<bool> used(a.rows, false);
        for (int c = 0; c < r; ++c) if (edges[r][c]) used[assigned[c]] = true;
        int selected = 0;
        while (used[selected]) ++selected;
        assigned[r] = selected;
        if (selected == static_cast<int>(groups.size())) groups.emplace_back();
        groups[selected].push_back(r);
    }
    return groups;
}
void row_gs(const Matrix& a, const std::vector<double>& rhs, std::vector<double>& u, int r) {
    double sum = rhs[r];
    for (int p = a.row[r]; p < a.row[r + 1]; ++p)
        if (a.col[p] != r) sum -= a.values[p] * u[a.col[p]];
    u[r] = sum * a.inv[r];
}
void smooth(const Matrix& a, const std::vector<double>& rhs,
            std::vector<double>& u, int count, bool serial) {
    const auto groups = colors(a);
    for (int s = 0; s < count; ++s) {
        if (serial) {
            for (int i = 0; i < a.rows; ++i) row_gs(a, rhs, u, (s % 2) ? a.rows - 1 - i : i);
        } else {
            for (size_t i = 0; i < groups.size(); ++i) {
                const auto& group = groups[(s % 2) ? groups.size() - 1 - i : i];
                for (int row : group) row_gs(a, rhs, u, row);
            }
        }
    }
}
void cycle(const std::vector<Level>& levels, int index,
           const std::vector<double>& rhs, std::vector<double>& u) {
    const Level& level = levels[index];
    if (index + 1 == static_cast<int>(levels.size())) {
        std::fill(u.begin(), u.end(), 0.0);
        smooth(level.A, rhs, u, 5, level.A.rows <= 64);
        return;
    }
    smooth(level.A, rhs, u, 2, false);
    auto residual = multiply(level.A, u);
    for (size_t i = 0; i < u.size(); ++i) residual[i] = rhs[i] - residual[i];
    const auto rc = multiply(level.R, residual);
    std::vector<double> uc(rc.size());
    cycle(levels, index + 1, rc, uc);
    const auto correction = multiply(level.P, uc);
    for (size_t i = 0; i < u.size(); ++i) u[i] += correction[i];
    smooth(level.A, rhs, u, 2, false);
}
using Device = std::unique_ptr<MiniAMGCuda, decltype(&mini_amg_cuda_destroy)>;
Device create(const std::vector<Level>& levels) {
    std::vector<MiniAMGCudaLevel> views(levels.size());
    for (size_t i = 0; i < levels.size(); ++i)
        views[i] = {levels[i].A.view(), levels[i].P.view(), levels[i].R.view()};
    return Device(mini_amg_cuda_create(views.data(), static_cast<int>(views.size()), 2, 3), mini_amg_cuda_destroy);
}
double check(Device& device, const std::vector<Level>& levels, double phase) {
    const int n = levels[0].A.rows;
    std::vector<double> rhs(n), expected(n, 0), result(n, std::numeric_limits<double>::quiet_NaN());
    for (int i = 0; i < n; ++i) rhs[i] = phase == 0.0 ? 0.0 : std::sin(0.07 * i + phase);
    cycle(levels, 0, rhs, expected); cycle(levels, 0, rhs, expected);
    mini_amg_cuda_apply(device.get(), rhs.data(), result.data());
    double error = 0.0, scale = 1.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(result[i])) throw std::runtime_error("non-finite CUDA result");
        error = std::max(error, std::abs(expected[i] - result[i]));
        scale = std::max(scale, std::abs(expected[i]));
    }
    if (error > 2e-13 * scale) throw std::runtime_error("CUDA result differs from host colored-GS V-cycle");
    return error;
}
}
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::strcmp(argv[1], "--multi-gpu") == 0) {
#ifdef _WIN32
            const int environment_error = _putenv("AMSS_TP_AMG_GPUS=2");
#else
            const int environment_error = setenv("AMSS_TP_AMG_GPUS", "2", 1);
#endif
            if (environment_error) throw std::runtime_error("cannot select two-device test");
            // Odd row counts exercise both sides of the ownership boundary.
            // The larger finest level follows the production scalar color
            // arithmetic while the smaller case exercises sparse colors.
            auto small = hierarchy(127, true), large = hierarchy(4097, true);
            auto first = create(small), second = create(large);
            double error = 0;
            for (double phase : {0.2, -0.7, 0.0, 0.2}) {
                error = std::max(error, check(first, small, phase));
                error = std::max(error, check(second, large, phase));
            }
            first.reset();
            error = std::max(error, check(second, large, 0.2));
            std::cout << "CUDA_AMG_MULTI_GPU_REFERENCE pass=1 max_abs=" << error
                      << " sizes=127,4097 instances=2 devices=2 disjoint_finest_rows=1 zero_rhs=1\n";
            return 0;
        }
        if (argc != 1) throw std::invalid_argument("usage: test_cuda_amg [--multi-gpu]");
        auto a = hierarchy(17, false), b = hierarchy(127, true), c = hierarchy(257, true);
        auto da = create(a), db = create(b), dc = create(c);
        // Production coarse matrices have roughly 80--100 entries per row,
        // many colors and incomplete row groups. Exercise both cooperative
        // dot-product widths against the independent serial host reference.
        auto dense32 = hierarchy(513, true, 40);
        auto dense8 = hierarchy(1031, false, 45);
        auto d32 = create(dense32), d8 = create(dense8);
        double error = 0;
        for (double phase : {0.2, -0.7, 0.0, 0.2}) {
            error = std::max(error, check(da, a, phase));
            error = std::max(error, check(db, b, phase));
            error = std::max(error, check(dc, c, phase));
            error = std::max(error, check(d32, dense32, phase));
            error = std::max(error, check(d8, dense8, phase));
        }
        db.reset();
        error = std::max(error, check(dc, c, 0.2));
        error = std::max(error, check(da, a, 0.2));
        std::cout << "CUDA_AMG_REFERENCE pass=1 max_abs=" << error
                  << " sizes=17,127,257,513,1031 instances=5 directed_edges=1 transfers=1 zero_rhs=1 long_rows=1\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CUDA_AMG_REFERENCE pass=0 error=" << error.what() << '\n';
        return 1;
    }
}
