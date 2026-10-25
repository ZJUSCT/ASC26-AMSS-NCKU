/* minihypre.cpp - Handwritten serial AMG with a small HYPRE API shim.
 *
 * Implements a serial algebraic multigrid (AMG) V-cycle preconditioner
 * This is NOT official HYPRE and does not reproduce all BoomerAMG semantics.
 * The compatibility setters retain the local solver configuration:
 *   coarsen_type = 6  (Falgout -> simplified to RS)
 *   relax_type   = 3  (symmetric Gauss-Seidel, forward+backward)
 *   num_sweeps   = 2
 *   strong_threshold = 0.25
 *   max_iter     = 2  (CPU cycles are fixed at setup by AMSS_TP_AMG_CYCLES)
 *   tol          = 0.0
 *
 * The default CPU path is serial, without an MPI dependency. Optional OpenMP
 * and CUDA paths use multicolor GS (a different GS order). CPU multicolor and
 * parallel RAP setup are independent opt-ins; neither changes the defaults.
 */

#include "HYPRE.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cfloat>
#include <vector>
#include <algorithm>
#include <utility>
#include <unordered_map>
#include <stdexcept>
#include <memory>
#include <exception>
#include <limits>
#include <string>
#include <array>
#include <chrono>
#include <cstdint>
#include "TinyCoarseLU.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef AMSS_ENABLE_CUDA_AMG
#include "MiniAMGCuda.h"
#endif

template<class Function>
static void cpu_rows(int n, bool parallel, const Function &work)
{
#ifdef _OPENMP
    if (parallel) {
#pragma omp parallel for schedule(static)
        for (int r = 0; r < n; ++r) work(r);
        return;
    }
#else
    (void)parallel;
#endif
    // Preserve the legacy serial path without entering a serialized OMP team.
    for (int r = 0; r < n; ++r) work(r);
}

/* =====================================================================
 *  CSR matrix (serial ParCSR = single local block)
 * ===================================================================== */
struct CSRMatrix
{
    int n;
    std::vector<int>    i;
    std::vector<int>    j;
    std::vector<double> a;
    std::vector<double> diag;      /* cached diagonal */
    std::vector<double> inv_diag;  /* cached 1/diagonal */

    void compute_diag(bool parallel = false)
    {
        diag.resize(n);
        inv_diag.resize(n);
        cpu_rows(n, parallel, [&](int r) {
            double d = 0.0;
            for (int p = i[r]; p < i[r + 1]; p++)
                if (j[p] == r) { d = a[p]; break; }
            diag[r] = d;
            inv_diag[r] = (std::abs(d) > 1e-30) ? 1.0 / d : 0.0;
        });
    }

    void matvec(const double *x, double *y, bool parallel = false) const
    {
        cpu_rows(n, parallel, [&](int r) {
            double s = 0.0;
            for (int p = i[r]; p < i[r + 1]; p++)
                s += a[p] * x[j[p]];
            y[r] = s;
        });
    }

    // Keep the same scalar dot-product order as matvec, then perform the
    // independent row operation before leaving the OpenMP worksharing loop.
    template<class Output>
    void matvec_rows(const double *x, bool parallel, const Output &output) const
    {
        cpu_rows(n, parallel, [&](int r) {
            double s = 0.0;
            for (int p = i[r]; p < i[r + 1]; p++)
                s += a[p] * x[j[p]];
#if FLT_EVAL_METHOD != 0
            // Match the legacy intermediate-vector store on x87/excess-
            // precision targets. SSE/AVX FP64 needs no extra rounding store.
            volatile double rounded = s;
            output(r, rounded);
#else
            output(r, s);
#endif
        });
    }
};

/* =====================================================================
 *  IJ layer objects (opaque wrappers)
 * ===================================================================== */
struct IJMatrixObj
{
    int n;
    int ilower, iupper;
    bool assembled;
    std::vector<std::vector<int>>    tmp_cols;
    std::vector<std::vector<double>> tmp_vals;
    CSRMatrix *csr;
};

struct IJVectorObj
{
    int n;
    int ilower, iupper;
    std::vector<double> data;
};

/* =====================================================================
 *  AMG level data
 * ===================================================================== */
struct AMGLevel
{
    CSRMatrix A;
    CSRMatrix P;
    CSRMatrix R;
    bool is_coarsest;
    int n_c;
    std::vector<int> color_offsets;
    std::vector<int> color_rows;
    bool multicolor = false;
    bool parallel_vectors = false;
};

struct AMGPhaseProfile
{
    double seconds = 0.0;
    unsigned long long calls = 0;
};

enum AMGPhase { PRE_SMOOTH, RESIDUAL, RESTRICT, PROLONG, POST_SMOOTH, COARSE, PHASE_COUNT };
using AMGLevelProfile = std::array<AMGPhaseProfile, PHASE_COUNT>;

// The disabled specialization contains no clock calls or stored state. Choose
// the specialization once per apply, so profiling-off has no per-phase timer.
template<bool Enabled> class AMGPhaseTimer;
template<> class AMGPhaseTimer<false>
{
public:
    explicit AMGPhaseTimer(AMGPhaseProfile &) noexcept {}
};
template<> class AMGPhaseTimer<true>
{
    AMGPhaseProfile &profile_;
    std::chrono::steady_clock::time_point start_;
public:
    explicit AMGPhaseTimer(AMGPhaseProfile &profile)
        : profile_(profile), start_(std::chrono::steady_clock::now()) {}
    ~AMGPhaseTimer()
    {
        profile_.seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start_).count();
        ++profile_.calls;
    }
};

struct BoomerAMGData
{
    std::vector<AMGLevel> levels;
    int coarsen_type;
    int relax_type;
    int num_sweeps;
    int max_iter;
    double tol;
    double strong_threshold;
    int min_coarse_size;
    bool setup_done;
    bool cpu_multicolor = false;
    bool parallel_setup = false;
    bool rap_spa = false;
    bool bounded_lu_depth = false;
    bool coarse_lu_requested = false;
    bool cpu_fusion = false;
    bool cpu_wide_colors = false;
    int cpu_cycles = 2;
    unsigned long long numeric_refreshes = 0;
    bool cpu_profile_enabled = false;
    AMGPhaseProfile cpu_apply_profile, cpu_initial_zero_profile;
    std::vector<AMGLevelProfile> cpu_level_profile;
    std::unique_ptr<MiniAMGCoarseLU> coarse_lu;
    /* Pre-allocated workspace for V-cycle (avoids per-call malloc) */
    std::vector<std::vector<double>> wk_r;    /* residual per level */
    std::vector<std::vector<double>> wk_Au;   /* A*u per level */
    std::vector<std::vector<double>> wk_rc;   /* coarse residual */
    std::vector<std::vector<double>> wk_uc;   /* coarse correction */
    std::vector<std::vector<double>> wk_corr; /* prolongation correction */
#ifdef AMSS_ENABLE_CUDA_AMG
    MiniAMGCuda* cuda = nullptr;
    ~BoomerAMGData() { mini_amg_cuda_destroy(cuda); }
#endif
};

static void report_cpu_profile(BoomerAMGData *amg)
{
    if (!amg || !amg->cpu_profile_enabled || !amg->cpu_apply_profile.calls) return;
    std::printf("MINIAMG_CPU_PROFILE_TOTAL apply_calls=%s seconds=%.9f initial_zero_seconds=%.9f initial_zero_calls=%s fusion=%d\n",
                std::to_string(amg->cpu_apply_profile.calls).c_str(), amg->cpu_apply_profile.seconds,
                amg->cpu_initial_zero_profile.seconds,
                std::to_string(amg->cpu_initial_zero_profile.calls).c_str(),
                static_cast<int>(amg->cpu_fusion));
    const char *names[PHASE_COUNT] = {
        "pre_smooth", "residual", "restrict", "prolong", "post_smooth", "coarse"
    };
    for (size_t lv = 0; lv < amg->cpu_level_profile.size(); ++lv)
        for (int phase = 0; phase < PHASE_COUNT; ++phase) {
            const AMGPhaseProfile &p = amg->cpu_level_profile[lv][phase];
            const CSRMatrix &a = amg->levels[lv].A;
            std::printf("MINIAMG_CPU_PROFILE_LEVEL level=%d rows=%d nnz=%d phase=%s seconds=%.9f calls=%s\n",
                        static_cast<int>(lv), a.n, a.i[a.n], names[phase], p.seconds,
                        std::to_string(p.calls).c_str());
        }
    amg->cpu_apply_profile = AMGPhaseProfile();
    amg->cpu_initial_zero_profile = AMGPhaseProfile();
    for (AMGLevelProfile &level : amg->cpu_level_profile) level = AMGLevelProfile();
}

/* =====================================================================
 *  Gauss-Seidel smoothing
 *  relax_type=3 = symmetric (forward then backward)
 * ===================================================================== */
/* Gauss-Seidel smoothing with cached diagonal and local pointer cache */
static void gs_forward(const CSRMatrix &A, const double *f, double *u)
{
    int n = A.n;
    const int *rowptr = A.i.data();
    const int *colidx = A.j.data();
    const double *vals = A.a.data();
    const double *inv = A.inv_diag.data();
    for (int i = 0; i < n; i++)
    {
        double sum = f[i];
        for (int p = rowptr[i]; p < rowptr[i + 1]; p++)
            if (colidx[p] != i)
                sum -= vals[p] * u[colidx[p]];
        u[i] = sum * inv[i];
    }
}

static void gs_backward(const CSRMatrix &A, const double *f, double *u)
{
    int n = A.n;
    const int *rowptr = A.i.data();
    const int *colidx = A.j.data();
    const double *vals = A.a.data();
    const double *inv = A.inv_diag.data();
    for (int i = n - 1; i >= 0; i--)
    {
        double sum = f[i];
        for (int p = rowptr[i]; p < rowptr[i + 1]; p++)
            if (colidx[p] != i)
                sum -= vals[p] * u[colidx[p]];
        u[i] = sum * inv[i];
    }
}

static void smooth(const CSRMatrix &A, const double *f, double *u,
                   int num_sweeps, int relax_type, double *tmp)
{
    (void)tmp; /* unused for GS */
    if (relax_type == 3)
    {
        for (int s = 0; s < num_sweeps; s++)
        {
            if (s % 2 == 0)
                gs_forward(A, f, u);
            else
                gs_backward(A, f, u);
        }
    }
    else
    {
        for (int s = 0; s < num_sweeps; s++)
            gs_forward(A, f, u);
    }
}

/* Greedy coloring of the structural union A + A^T. Weak, one-way and
 * explicitly zero entries are included: a strength-only graph is unsafe for
 * concurrent GS because a row can still read a same-color neighbor. */
static void color_cpu_level(AMGLevel &L, bool wide = false)
{
    const CSRMatrix &A = L.A;
    const int n = A.n;
    std::vector<std::vector<int>> incoming(n);
    for (int r = 0; r < n; ++r)
        for (int p = A.i[r]; p < A.i[r + 1]; ++p) {
            const int c = A.j[p];
            if (c < 0 || c >= n)
                throw std::runtime_error("MiniAMG CPU coloring: invalid column");
            if (c != r) incoming[c].push_back(r);
        }
    std::vector<int> colors(n, -1), seen(n, -1);
    int count = 0;
    for (int r = 0; r < n; ++r) {
        for (int p = A.i[r]; p < A.i[r + 1]; ++p) {
            const int c = colors[A.j[p]];
            if (c >= 0) seen[c] = r;
        }
        for (int other : incoming[r])
            if (colors[other] >= 0) seen[colors[other]] = r;
        int c = 0;
        while (seen[c] == r) ++c;
        colors[r] = c;
        count = std::max(count, c + 1);
    }
    for (int r = 0; r < n; ++r)
        for (int p = A.i[r]; p < A.i[r + 1]; ++p)
            if (A.j[p] != r && colors[r] == colors[A.j[p]])
                throw std::runtime_error("MiniAMG CPU coloring: dependent rows share a color");
    L.color_offsets.assign(count + 1, 0);
    for (int c : colors) ++L.color_offsets[c + 1];
    for (int c = 0; c < count; ++c)
        L.color_offsets[c + 1] += L.color_offsets[c];
    L.color_rows.resize(n);
    std::vector<int> next(L.color_offsets);
    for (int r = 0; r < n; ++r) L.color_rows[next[colors[r]]++] = r;
    // Fixed thresholds deliberately do not depend on the OpenMP team size.
    L.multicolor = n >= 4096 && static_cast<long long>(n) >= (wide ? 128LL : 256LL) * count &&
                   static_cast<long long>(A.a.size()) >= (wide ? 8192LL : 16384LL) * count;
}

static void smooth_level(const AMGLevel &L, const double *f, double *u,
                         int sweeps, int relax_type, double *tmp)
{
    if (!L.multicolor) {
        smooth(L.A, f, u, sweeps, relax_type, tmp);
        return;
    }
    const CSRMatrix &A = L.A;
    const int count = static_cast<int>(L.color_offsets.size()) - 1;
    // One team per smoothing operation, with a required barrier after every
    // color. Each row retains its original scalar dot-product order.
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        for (int s = 0; s < sweeps; ++s)
            for (int position = 0; position < count; ++position) {
                const int c = (relax_type == 3 && s % 2) ? count - 1 - position : position;
                const int first = L.color_offsets[c], last = L.color_offsets[c + 1];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int q = first; q < last; ++q) {
                    const int r = L.color_rows[q];
                    double sum = f[r];
                    for (int p = A.i[r]; p < A.i[r + 1]; ++p)
                        if (A.j[p] != r) sum -= A.a[p] * u[A.j[p]];
                    u[r] = sum * A.inv_diag[r];
                }
            }
    }
}

/* =====================================================================
 *  AMG setup: strength, coarsening, interpolation, RAP
 * ===================================================================== */

/* Compute strong connections using sparse adjacency (CSR format).
 * For each row i, find max off-diagonal |a_ij|, then mark j as strong
 * if |a_ij| >= threshold * max_off.
 * Returns: S_i (row pointers) and S_j (column indices) for the strong graph.
 */
static void compute_strong_connections(const CSRMatrix &A,
                                       double threshold,
                                       std::vector<int> &S_i,
                                       std::vector<int> &S_j)
{
    int n = A.n;
    S_i.resize(n + 1, 0);

    /* First pass: count strong connections per row */
    for (int i = 0; i < n; i++)
    {
        double max_off = 0.0;
        for (int p = A.i[i]; p < A.i[i + 1]; p++)
        {
            if (A.j[p] != i)
            {
                double v = std::abs(A.a[p]);
                if (v > max_off) max_off = v;
            }
        }
        double thresh = threshold * max_off;
        int count = 0;
        for (int p = A.i[i]; p < A.i[i + 1]; p++)
        {
            int j = A.j[p];
            if (j != i && std::abs(A.a[p]) >= thresh)
                count++;
        }
        S_i[i + 1] = S_i[i] + count;
    }

    int total = S_i[n];
    S_j.resize(total);

    /* Second pass: fill column indices */
    for (int i = 0; i < n; i++)
    {
        double max_off = 0.0;
        for (int p = A.i[i]; p < A.i[i + 1]; p++)
        {
            if (A.j[p] != i)
            {
                double v = std::abs(A.a[p]);
                if (v > max_off) max_off = v;
            }
        }
        double thresh = threshold * max_off;
        int idx = S_i[i];
        for (int p = A.i[i]; p < A.i[i + 1]; p++)
        {
            int j = A.j[p];
            if (j != i && std::abs(A.a[p]) >= thresh)
            {
                S_j[idx] = j;
                idx++;
            }
        }
    }
}

/* Ruge-Stuben coarsening using sparse strength graph + bucket priority queue.
 * O(n * max_degree) complexity.
 */
static void rs_coarsen(const CSRMatrix &A,
                       double threshold,
                       std::vector<int> &cf_split,
                       std::vector<int> &coarse_list)
{
    int n = A.n;
    if (n <= 2)
    {
        cf_split.assign(n, 1);
        coarse_list.clear();
        for (int i = 0; i < n; i++) coarse_list.push_back(i);
        return;
    }

    /* Build strong connection graph S (i -> j means j is strong neighbor of i) */
    std::vector<int> S_i, S_j;
    compute_strong_connections(A, threshold, S_i, S_j);

    /* Build reverse graph S^T (j -> i means i strongly depends on j) */
    std::vector<int> ST_i(n + 1, 0);
    for (int p = 0; p < (int)S_j.size(); p++)
        ST_i[S_j[p] + 1]++;
    for (int i = 0; i < n; i++)
        ST_i[i + 1] += ST_i[i];
    std::vector<int> ST_j(S_j.size());
    {
        std::vector<int> offset(n, 0);
        for (int i = 0; i < n; i++)
            for (int p = S_i[i]; p < S_i[i + 1]; p++)
            {
                int j = S_j[p];
                ST_j[ST_i[j] + offset[j]] = i;
                offset[j]++;
            }
    }

    /* Measure = number of nodes that strongly depend on i */
    std::vector<int> measure(n, 0);
    int max_measure = 0;
    for (int i = 0; i < n; i++)
    {
        measure[i] = ST_i[i + 1] - ST_i[i];
        if (measure[i] > max_measure) max_measure = measure[i];
    }

    /* Bucket-based priority queue: bucket[m] = list of undecided nodes with measure m */
    int num_buckets = max_measure + 1;
    std::vector<std::vector<int>> buckets(num_buckets);
    std::vector<int> node_bucket(n, -1); /* which bucket each node is in */
    std::vector<bool> in_bucket(n, false);

    for (int i = 0; i < n; i++)
    {
        buckets[measure[i]].push_back(i);
        node_bucket[i] = measure[i];
        in_bucket[i] = true;
    }

    cf_split.assign(n, -1);

    int current_max = max_measure;
    while (current_max >= 0)
    {
        /* Find a node in the highest non-empty bucket */
        while (current_max >= 0 && buckets[current_max].empty())
            current_max--;

        if (current_max < 0) break;

        /* Take a node from the current bucket */
        int best = buckets[current_max].back();
        buckets[current_max].pop_back();
        in_bucket[best] = false;

        if (cf_split[best] != -1) continue; /* already processed */

        /* Mark as coarse */
        cf_split[best] = 1;
        coarse_list.push_back(best);

        /* Mark its strong neighbors as fine */
        for (int p = S_i[best]; p < S_i[best + 1]; p++)
        {
            int j = S_j[p];
            if (cf_split[j] == -1)
            {
                cf_split[j] = 0;
                if (in_bucket[j])
                {
                    /* Remove from bucket (lazy deletion: mark as processed) */
                    in_bucket[j] = false;
                }
            }
        }

        /* Decrement measure of nodes that strongly depend on best */
        for (int p = ST_i[best]; p < ST_i[best + 1]; p++)
        {
            int j = ST_j[p];
            if (cf_split[j] == -1 && in_bucket[j])
            {
                /* Move to lower bucket */
                int old_m = node_bucket[j];
                int new_m = old_m - 1;
                if (new_m >= 0)
                {
                    /* Lazy: just update measure and add to new bucket */
                    measure[j] = new_m;
                    node_bucket[j] = new_m;
                    buckets[new_m].push_back(j);
                    /* Note: old entry remains in bucket[old_m] but in_bucket stays true
                     * and will be skipped when popped because cf_split is still -1
                     * but measure doesn't match. We need to check measure. */
                }
            }
        }
    }

    /* Remaining undecided become coarse */
    for (int i = 0; i < n; i++)
        if (cf_split[i] == -1)
        {
            cf_split[i] = 1;
            coarse_list.push_back(i);
        }
}
/* Build interpolation P with truncation to control RAP nnz growth.
 * Fine points interpolate from at most MAX_INTERP nearest strong coarse neighbors.
 */
static void build_interpolation(const CSRMatrix &A,
                               const std::vector<int> &cf_split,
                               const std::vector<int> &coarse_list,
                               CSRMatrix &P)
{
    const int MAX_INTERP = 4; /* max nonzeros per fine row in P */
    int n = A.n;
    int nc = (int)coarse_list.size();

    std::vector<int> coarse_map(n, -1);
    for (int c = 0; c < nc; c++)
        coarse_map[coarse_list[c]] = c;

    P.n = n;
    P.i.resize(n + 1, 0);

    for (int i = 0; i < n; i++)
    {
        if (cf_split[i] == 1)
        {
            P.i[i + 1] = P.i[i] + 1;
        }
        else
        {
            int count = 0;
            for (int p = A.i[i]; p < A.i[i + 1]; p++)
            {
                int j = A.j[p];
                if (coarse_map[j] >= 0 && j != i)
                    count++;
            }
            if (count == 0) count = 1;
            if (count > MAX_INTERP) count = MAX_INTERP;
            P.i[i + 1] = P.i[i] + count;
        }
    }

    int total_nnz = P.i[n];
    P.j.resize(total_nnz);
    P.a.resize(total_nnz);

    for (int i = 0; i < n; i++)
    {
        int idx = P.i[i];
        if (cf_split[i] == 1)
        {
            P.j[idx] = coarse_map[i];
            P.a[idx] = 1.0;
        }
        else
        {
            double diag = 0.0;
            for (int p = A.i[i]; p < A.i[i + 1]; p++)
            {
                if (A.j[p] == i) { diag = A.a[p]; break; }
            }
            if (std::abs(diag) < 1e-30) diag = 1.0;

            /* Collect strong coarse neighbors sorted by |a_ij| */
            std::vector<std::pair<double, int>> neighbors;
            for (int p = A.i[i]; p < A.i[i + 1]; p++)
            {
                int j = A.j[p];
                if (coarse_map[j] >= 0 && j != i)
                    neighbors.push_back(std::make_pair(std::abs(A.a[p]), j));
            }
            std::sort(neighbors.begin(), neighbors.end(), std::greater<std::pair<double,int>>());

            int keep = std::min((int)neighbors.size(), MAX_INTERP);
            if (keep == 0)
            {
                P.j[idx] = 0;
                P.a[idx] = 1.0;
            }
            else
            {
                double wsum = 0.0;
                for (int m = 0; m < keep; m++)
                {
                    int j = neighbors[m].second;
                    double val = 0.0;
                    for (int p = A.i[i]; p < A.i[i + 1]; p++)
                        if (A.j[p] == j) { val = A.a[p]; break; }
                    double w = -val / diag;
                    P.j[idx + m] = coarse_map[j];
                    P.a[idx + m] = w;
                    wsum += w;
                }
                /* Normalize so weights sum to 1 */
                if (std::abs(wsum) > 1e-30)
                    for (int m = 0; m < keep; m++)
                        P.a[idx + m] /= wsum;
            }
        }
    }
}
/* Build R = P^T (restriction) */
static void build_restriction(const CSRMatrix &P, CSRMatrix &R)
{
    int n = P.n;
    int nc = 0;
    for (int p = 0; p < (int)P.j.size(); p++)
        if (P.j[p] + 1 > nc) nc = P.j[p] + 1;

    R.n = nc;
    R.i.resize(nc + 1, 0);

    for (int p = 0; p < (int)P.j.size(); p++)
        R.i[P.j[p] + 1]++;
    for (int i = 0; i < nc; i++)
        R.i[i + 1] += R.i[i];

    int total = R.i[nc];
    R.j.resize(total);
    R.a.resize(total);

    std::vector<int> offset(nc, 0);
    for (int i = 0; i < n; i++)
    {
        for (int p = P.i[i]; p < P.i[i + 1]; p++)
        {
            int c = P.j[p];
            int idx = R.i[c] + offset[c];
            R.j[idx] = i;
            R.a[idx] = P.a[p];
            offset[c]++;
        }
    }
}

/* Compute RAP = R * A * P using flat arrays for efficiency.
 * For each coarse row c:
 *   RAP[c][kc] = sum over (j in R row c, col in A row j, kc in P row col)
 *               of R[c][j] * A[j][col] * P[col][kc]
 */
static void compute_rap(const CSRMatrix &R, const CSRMatrix &A,
                        const CSRMatrix &P, CSRMatrix &RAP, bool require_finite = false)
{
        int nc = R.n;
    RAP.n = nc;
    RAP.i.resize(nc + 1, 0);

    /* Use flat temporary arrays instead of vector<vector<pair>> */
    /* First pass: count nnz per coarse row */
    for (int c = 0; c < nc; c++)
    {
        /* Collect all (col, val) pairs for this row */
        std::vector<std::pair<int, double>> entries;
        entries.reserve(64);

        for (int rp = R.i[c]; rp < R.i[c + 1]; rp++)
        {
            int j = R.j[rp];
            double r_val = R.a[rp];

            for (int ap = A.i[j]; ap < A.i[j + 1]; ap++)
            {
                int col = A.j[ap];
                double a_val = A.a[ap];

                for (int pp = P.i[col]; pp < P.i[col + 1]; pp++)
                {
                    const double product = r_val * a_val * P.a[pp];
                    if (require_finite && !std::isfinite(product))
                        throw std::invalid_argument("MiniAMG refresh: nonfinite RAP product");
                    entries.push_back(std::make_pair(P.j[pp], product));
                }
            }
        }

        /* Sort and count unique columns */
        std::sort(entries.begin(), entries.end());
        int unique = 0;
        int prev = -1;
        for (size_t k = 0; k < entries.size(); k++)
        {
            if (entries[k].first != prev) unique++;
            prev = entries[k].first;
        }
        RAP.i[c + 1] = RAP.i[c] + unique;
    }

    int total = RAP.i[nc];
    RAP.j.resize(total);
    RAP.a.resize(total);

    /* Second pass: fill values */
    for (int c = 0; c < nc; c++)
    {
        std::vector<std::pair<int, double>> entries;
        entries.reserve(64);

        for (int rp = R.i[c]; rp < R.i[c + 1]; rp++)
        {
            int j = R.j[rp];
            double r_val = R.a[rp];

            for (int ap = A.i[j]; ap < A.i[j + 1]; ap++)
            {
                int col = A.j[ap];
                double a_val = A.a[ap];

                for (int pp = P.i[col]; pp < P.i[col + 1]; pp++)
                {
                    const double product = r_val * a_val * P.a[pp];
                    if (require_finite && !std::isfinite(product))
                        throw std::invalid_argument("MiniAMG refresh: nonfinite RAP product");
                    entries.push_back(std::make_pair(P.j[pp], product));
                }
            }
        }

        if (entries.empty()) continue;

        std::sort(entries.begin(), entries.end());
        int idx = RAP.i[c];
        int prev = entries[0].first - 1;
        double sum = 0.0;
        for (size_t k = 0; k < entries.size(); k++)
        {
            if (entries[k].first != prev)
            {
                if (idx > RAP.i[c])
                    RAP.a[idx - 1] = sum;
                RAP.j[idx] = entries[k].first;
                sum = entries[k].second;
                idx++;
                prev = entries[k].first;
            }
            else
            {
                sum += entries[k].second;
            }
        }
        RAP.a[idx - 1] = sum;
    }
}
/* Optional row-parallel RAP. Generate and sort each coarse row only once,
 * retaining the legacy pair<int,double> ordering and scalar accumulation.
 * Only compressed rows survive the parallel region, so temporary products
 * occupy one reusable buffer per worker rather than one buffer per row. */
static void compute_rap_omp(const CSRMatrix &R, const CSRMatrix &A,
                            const CSRMatrix &P, CSRMatrix &RAP, bool require_finite = false)
{
    const int nc = R.n;
    std::vector<std::vector<std::pair<int, double>>> rows(nc);
    std::exception_ptr failure;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<std::pair<int, double>> entries;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int c = 0; c < nc; ++c) {
            try {
                entries.clear();
                for (int rp = R.i[c]; rp < R.i[c + 1]; ++rp) {
                    const int j = R.j[rp];
                    const double r_val = R.a[rp];
                    for (int ap = A.i[j]; ap < A.i[j + 1]; ++ap) {
                        const int col = A.j[ap];
                        const double a_val = A.a[ap];
                        for (int pp = P.i[col]; pp < P.i[col + 1]; ++pp) {
                            const double product = r_val * a_val * P.a[pp];
                            if (require_finite && !std::isfinite(product))
                                throw std::invalid_argument("MiniAMG refresh: nonfinite RAP product");
                            entries.emplace_back(P.j[pp], product);
                        }
                    }
                }
                std::sort(entries.begin(), entries.end());
                size_t first = 0;
                while (first < entries.size()) {
                    const int col = entries[first].first;
                    double sum = entries[first].second;
                    size_t next = first + 1;
                    while (next < entries.size() && entries[next].first == col)
                        sum += entries[next++].second;
                    rows[c].emplace_back(col, sum);
                    first = next;
                }
            } catch (...) {
                // Exceptions cannot escape an OpenMP work-sharing region.
#ifdef _OPENMP
#pragma omp critical(miniamg_rap_failure)
#endif
                {
                    if (!failure) failure = std::current_exception();
                }
            }
        }
    }
    if (failure) std::rethrow_exception(failure);
    RAP.n = nc;
    RAP.i.assign(nc + 1, 0);
    size_t total = 0;
    for (int c = 0; c < nc; ++c) {
        total += rows[c].size();
        if (total > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::overflow_error("MiniAMG RAP exceeds the CSR index range");
        RAP.i[c + 1] = static_cast<int>(total);
    }
    RAP.j.resize(total);
    RAP.a.resize(total);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int c = 0; c < nc; ++c)
        for (size_t k = 0; k < rows[c].size(); ++k) {
            const size_t p = static_cast<size_t>(RAP.i[c]) + k;
            RAP.j[p] = rows[c][k].first;
            RAP.a[p] = rows[c][k].second;
        }
}

// Sort only unique nonnegative CSR column indices. The bounded small-row
// branch avoids radix histogram overhead; the general branch has at most four
// byte passes, independent of row length. Neither branch stores RAP products.
static void sort_spa_columns(std::vector<int>& columns, std::vector<int>& scratch)
{
    if (columns.size() <= 32) {
        for (size_t k = 1; k < columns.size(); ++k) {
            const int value = columns[k];
            size_t p = k;
            while (p && columns[p-1] > value) {
                columns[p] = columns[p-1]; --p;
            }
            columns[p] = value;
        }
        return;
    }
    const std::uint32_t largest = static_cast<std::uint32_t>(
        *std::max_element(columns.begin(), columns.end()));
    scratch.resize(columns.size());
    for (unsigned shift = 0; shift < 32 && (largest >> shift); shift += 8) {
        std::array<size_t, 256> offsets{};
        for (int col : columns) ++offsets[(static_cast<std::uint32_t>(col) >> shift) & 255u];
        size_t prefix = 0;
        for (size_t& count : offsets) {
            const size_t previous = count; count = prefix; prefix += previous;
        }
        for (int col : columns)
            scratch[offsets[(static_cast<std::uint32_t>(col) >> shift) & 255u]++] = col;
        columns.swap(scratch);
    }
}

// CPU sparse accumulator, deliberately independent of the OpenMP setup option.
// Work is O(T + nnz(RAP) + nc), where T counts the R*A*P scalar products.
// Workspace is one double and three int arrays of at most nc entries (20*nc
// bytes with the local int32 shim), plus a 256-entry radix histogram. Retained
// output is O(nnz(RAP)). No per-row O(nc) clear/scan and no product list occur.
// IMPORTANT: legacy sorts (column, value) before adding; this option adds in
// CSR traversal order. It preserves the mathematical matrix and every touched
// column, including exact zeros, but intentionally does not promise bitwise
// equality. There is no numerical dropping threshold or diagonal modification.
static void compute_rap_spa(const CSRMatrix &R, const CSRMatrix &A,
                            const CSRMatrix &P, CSRMatrix &RAP, bool require_finite = false)
{
    const int nc = R.n;
    std::vector<double> accumulator(nc);
    std::vector<int> stamp(nc, -1), touched, scratch;
    touched.reserve(nc); scratch.reserve(nc);
    RAP.n = nc;
    RAP.i.assign(static_cast<size_t>(nc) + 1, 0);
    RAP.j.clear(); RAP.a.clear();
    unsigned long long products = 0;
    for (int c = 0; c < nc; ++c) {
        touched.clear();
        for (int rp = R.i[c]; rp < R.i[c+1]; ++rp) {
            const int j = R.j[rp];
            const double r_value = R.a[rp];
            for (int ap = A.i[j]; ap < A.i[j+1]; ++ap) {
                const int col = A.j[ap];
                const double a_value = A.a[ap];
                for (int pp = P.i[col]; pp < P.i[col+1]; ++pp) {
                    const int target = P.j[pp];
                    const double product = r_value * a_value * P.a[pp];
                    if (require_finite && !std::isfinite(product))
                        throw std::invalid_argument("MiniAMG SPA: nonfinite RAP product");
                    ++products;
                    if (stamp[target] != c) {
                        stamp[target] = c;
                        accumulator[target] = product;
                        touched.push_back(target);
                    } else accumulator[target] += product;
                    if (require_finite && !std::isfinite(accumulator[target]))
                        throw std::invalid_argument("MiniAMG SPA: nonfinite RAP sum");
                }
            }
        }
        sort_spa_columns(touched, scratch);
        if (touched.size() > static_cast<size_t>(std::numeric_limits<int>::max()) - RAP.j.size())
            throw std::overflow_error("MiniAMG SPA RAP exceeds the CSR index range");
        for (int col : touched) {
            RAP.j.push_back(col);
            RAP.a.push_back(accumulator[col]);
        }
        RAP.i[c+1] = static_cast<int>(RAP.j.size());
    }
    std::printf("MINIAMG_RAP_WORK mode=spa input_rows=%d coarse_rows=%d input_nnz=%s products=%s output_nnz=%s accumulator_columns=%d dropped=0\n",
                A.n, nc, std::to_string(A.a.size()).c_str(), std::to_string(products).c_str(),
                std::to_string(RAP.a.size()).c_str(), nc);
}

static void report_amg_complexity(const BoomerAMGData* amg, const char* phase)
{
    unsigned long long total_rows = 0, total_nnz = 0;
    for (size_t lv = 0; lv < amg->levels.size(); ++lv) {
        const AMGLevel& level = amg->levels[lv];
        total_rows += static_cast<unsigned long long>(level.A.n);
        total_nnz += level.A.a.size();
        std::printf("MINIAMG_COMPLEXITY_LEVEL phase=%s level=%s rows=%d nnz=%s p_nnz=%s r_nnz=%s coarsest=%d\n",
                    phase, std::to_string(lv).c_str(), level.A.n,
                    std::to_string(level.A.a.size()).c_str(), std::to_string(level.P.a.size()).c_str(),
                    std::to_string(level.R.a.size()).c_str(), static_cast<int>(level.is_coarsest));
    }
    const CSRMatrix& fine = amg->levels.front().A;
    std::printf("MINIAMG_COMPLEXITY phase=%s levels=%s total_rows=%s total_nnz=%s grid_complexity=%.17g operator_complexity=%.17g\n",
                phase, std::to_string(amg->levels.size()).c_str(), std::to_string(total_rows).c_str(),
                std::to_string(total_nnz).c_str(), static_cast<double>(total_rows)/fine.n,
                fine.a.empty() ? 0.0 : static_cast<double>(total_nnz)/fine.a.size());
}

/* =====================================================================
 *  AMG V-cycle
 * ===================================================================== */
template<bool Profile>
static void amg_vcycle(BoomerAMGData *amg, int level,
                       const double *f, double *u)
{
    AMGLevel &L = amg->levels[level];
    AMGLevelProfile &profile = amg->cpu_level_profile[level];

    if (L.is_coarsest)
    {
        AMGPhaseTimer<Profile> timer(profile[COARSE]);
        if (amg->coarse_lu) {
            amg->coarse_lu->solve(f, u);
            return;
        }
        /* Iterative solve at coarsest level: GS sweeps */
        int n = L.A.n;
        for (int i = 0; i < n; i++) u[i] = 0.0;
        /* GS sweeps at coarsest level */
        smooth_level(L, f, u, 5, 3, amg->wk_Au[level].data());
        return;
    }

    int n = L.A.n;
    int nc = L.n_c;

    /* Pre-smoothing (use wk_Au as temp buffer for Jacobi) */
    {
        AMGPhaseTimer<Profile> timer(profile[PRE_SMOOTH]);
        smooth_level(L, f, u, amg->num_sweeps, amg->relax_type, amg->wk_Au[level].data());
    }

    /* Compute residual: r = f - A*u (use pre-allocated workspace) */
    double *r = amg->wk_r[level].data();
    double *Au = amg->wk_Au[level].data();
    {
        AMGPhaseTimer<Profile> timer(profile[RESIDUAL]);
        if (amg->cpu_fusion) {
            L.A.matvec_rows(u, L.parallel_vectors,
                           [&](int i, double sum) { r[i] = f[i] - sum; });
        } else {
            L.A.matvec(u, Au, L.parallel_vectors);
            cpu_rows(n, L.parallel_vectors, [&](int i) { r[i] = f[i] - Au[i]; });
        }
    }

    /* Restrict residual to coarse grid: r_c = R * r */
    double *rc = amg->wk_rc[level].data();
    double *uc = amg->wk_uc[level].data();
    {
        AMGPhaseTimer<Profile> timer(profile[RESTRICT]);
        if (amg->cpu_fusion) {
            L.R.matvec_rows(r, L.parallel_vectors && nc >= 4096,
                           [&](int i, double sum) { rc[i] = sum; uc[i] = 0.0; });
        } else {
            L.R.matvec(r, rc, L.parallel_vectors && nc >= 4096);
            cpu_rows(nc, L.parallel_vectors && nc >= 4096, [&](int i) { uc[i] = 0.0; });
        }
    }

    /* Recurse */
    amg_vcycle<Profile>(amg, level + 1, rc, uc);

    /* Prolong and correct: u += P * uc */
    double *correction = amg->wk_corr[level].data();
    {
        AMGPhaseTimer<Profile> timer(profile[PROLONG]);
        if (amg->cpu_fusion) {
            L.P.matvec_rows(uc, L.parallel_vectors,
                           [&](int i, double sum) { u[i] += sum; });
        } else {
            L.P.matvec(uc, correction, L.parallel_vectors);
            cpu_rows(n, L.parallel_vectors, [&](int i) { u[i] += correction[i]; });
        }
    }

    /* Post-smoothing */
    {
        AMGPhaseTimer<Profile> timer(profile[POST_SMOOTH]);
        smooth_level(L, f, u, amg->num_sweeps, amg->relax_type, amg->wk_Au[level].data());
    }
}

template<bool Profile>
static void cpu_apply(BoomerAMGData *amg, const double *b, double *x)
{
    AMGPhaseTimer<Profile> apply_timer(amg->cpu_apply_profile);
    {
        AMGPhaseTimer<Profile> zero_timer(amg->cpu_initial_zero_profile);
        std::fill(x, x + amg->levels[0].A.n, 0.0);
    }
    for (int iter = 0; iter < amg->cpu_cycles; ++iter) amg_vcycle<Profile>(amg, 0, b, x);
}

/* =====================================================================
 *  AMG Setup: build the multigrid hierarchy
 * ===================================================================== */
static bool selected_mode(const char *name, const char *default_value,
                          const char *alternative)
{
    const char *value = std::getenv(name);
    if (!value || std::strcmp(value, default_value) == 0) return false;
    if (std::strcmp(value, alternative) == 0) return true;
    throw std::invalid_argument(std::string(name) + " must be " + default_value + " or " + alternative);
}

static int selected_cpu_cycles()
{
    const char* value = std::getenv("AMSS_TP_AMG_CYCLES");
    if (!value || std::strcmp(value, "2") == 0) return 2;
    if (std::strcmp(value, "1") == 0) return 1;
    if (std::strcmp(value, "4") == 0) return 4;
    throw std::invalid_argument("AMSS_TP_AMG_CYCLES must be 1, 2, or 4");
}

static void amg_setup(BoomerAMGData *amg, const CSRMatrix &A0)
{
    report_cpu_profile(amg);
    amg->setup_done = false;
    amg->coarse_lu.reset();
    amg->cpu_multicolor = selected_mode("AMSS_TP_AMG_CPU_MODE", "serial", "multicolor");
    amg->parallel_setup = selected_mode("AMSS_TP_AMG_SETUP_MODE", "legacy", "omp");
    amg->rap_spa = selected_mode("AMSS_TP_AMG_RAP", "sort", "spa");
    amg->bounded_lu_depth = selected_mode("AMSS_TP_AMG_DEPTH", "legacy", "bounded_lu");
    amg->coarse_lu_requested = selected_mode("AMSS_TP_AMG_COARSE", "gs", "lu");
    amg->cpu_fusion = selected_mode("AMSS_TP_AMG_CPU_FUSION", "0", "1");
    amg->cpu_profile_enabled = selected_mode("AMSS_TP_AMG_CPU_PROFILE", "0", "1");
    amg->cpu_cycles = selected_cpu_cycles();
    amg->cpu_wide_colors = selected_mode("AMSS_TP_AMG_CPU_COLOR_POLICY", "conservative", "wide");
    amg->numeric_refreshes = 0;
#ifndef _OPENMP
    if (amg->cpu_multicolor || amg->parallel_setup)
        throw std::runtime_error("MiniAMG CPU parallel modes require an OpenMP build");
#endif
    const char* backend = std::getenv("AMSS_TP_AMG_BACKEND");
    const bool use_cuda = backend && std::strcmp(backend, "cuda") == 0;
    if (backend && std::strcmp(backend, "cpu") != 0 && !use_cuda)
        throw std::invalid_argument("AMSS_TP_AMG_BACKEND must be cpu or cuda");
    if (amg->bounded_lu_depth && (use_cuda || !amg->coarse_lu_requested))
        throw std::invalid_argument("AMSS_TP_AMG_DEPTH=bounded_lu requires the CPU backend and AMSS_TP_AMG_COARSE=lu");
    if (use_cuda && amg->coarse_lu_requested)
        throw std::invalid_argument("AMSS_TP_AMG_COARSE=lu supports only the CPU AMG backend");
    if (use_cuda && amg->rap_spa)
        throw std::invalid_argument("AMSS_TP_AMG_RAP=spa supports only the CPU AMG backend");
    if (use_cuda && (amg->cpu_fusion || amg->cpu_profile_enabled))
        throw std::invalid_argument("AMSS_TP_AMG_CPU_FUSION/AMSS_TP_AMG_CPU_PROFILE=1 supports only the CPU AMG backend");
    if (use_cuda && amg->cpu_cycles != 2)
        throw std::invalid_argument("CUDA AMG requires AMSS_TP_AMG_CYCLES=2");
    if (use_cuda && amg->cpu_wide_colors)
        throw std::invalid_argument("AMSS_TP_AMG_CPU_COLOR_POLICY=wide supports only the CPU AMG backend");
#ifdef AMSS_ENABLE_CUDA_AMG
    mini_amg_cuda_destroy(amg->cuda);
    amg->cuda = nullptr;
#else
    if (use_cuda)
        throw std::runtime_error("CUDA AMG requested but this binary lacks AMSS_ENABLE_CUDA_AMG");
#endif
    amg->levels.clear();
    amg->levels.push_back(AMGLevel());
    amg->levels[0].A = A0;
    amg->levels[0].A.compute_diag(amg->parallel_setup && A0.n >= 4096);
    amg->levels[0].is_coarsest = false;
    amg->levels[0].n_c = 0;

    int level = 0;
    // The opt-in extends an otherwise unchanged legacy hierarchy. In
    // particular, reaching <=512 before level 5 does NOT stop earlier than
    // legacy would. A formerly valid <=512 bottom therefore stays identical.
    const int max_levels = amg->bounded_lu_depth ? 31 : 5; // includes fine: 32 or 6
    const char* depth_stop_reason = amg->bounded_lu_depth ? "level_limit" : "legacy_limit";
    while (level < max_levels)
    {
        AMGLevel &L = amg->levels[level];
        int n = L.A.n;

        if (amg->bounded_lu_depth && level >= 5 && n <= 512) {
            L.is_coarsest = true;
            depth_stop_reason = "coarse_target";
            break;
        }

        if (n <= amg->min_coarse_size)
        {
            L.is_coarsest = true;
            depth_stop_reason = "min_coarse_size";
            break;
        }

        std::vector<int> cf_split, coarse_list;
        rs_coarsen(L.A, amg->strong_threshold, cf_split, coarse_list);

        int nc = (int)coarse_list.size();

        if (nc >= n * 0.7 || nc < 2)
        {
            L.is_coarsest = true;
            depth_stop_reason = "insufficient_coarsening";
            break;
        }

        build_interpolation(L.A, cf_split, coarse_list, L.P);
        build_restriction(L.P, L.R);

        AMGLevel coarse;
        if (amg->rap_spa) compute_rap_spa(L.R, L.A, L.P, coarse.A);
        else if (amg->parallel_setup) compute_rap_omp(L.R, L.A, L.P, coarse.A);
        else compute_rap(L.R, L.A, L.P, coarse.A);
        coarse.A.compute_diag(amg->parallel_setup && coarse.A.n >= 4096);
        coarse.is_coarsest = false;
        coarse.n_c = 0;

        L.n_c = nc;

        amg->levels.push_back(coarse);
        level++;
    }

    /* Mark the last level as coarsest */
    amg->levels.back().is_coarsest = true;
    // Check the last level too: it can have been constructed on the final
    // allowed pass without returning to the loop's stopping test.
    if (amg->bounded_lu_depth && level >= 5 && amg->levels.back().A.n <= 512)
        depth_stop_reason = "coarse_target";
    if (amg->coarse_lu_requested) {
        const CSRMatrix &coarse = amg->levels.back().A;
        if (coarse.n > 512) {
            std::printf("MINIAMG_DEPTH_FAILURE mode=%s max_levels=%d coarse_target=512 levels=%s rows=%d stop_reason=%s\n",
                        amg->bounded_lu_depth ? "bounded_lu" : "legacy", max_levels+1,
                        std::to_string(amg->levels.size()).c_str(), coarse.n, depth_stop_reason);
            throw std::invalid_argument("AMSS_TP_AMG_COARSE=lu requires a final coarse level of at most 512 rows");
        }
        amg->coarse_lu.reset(new MiniAMGCoarseLU);
        amg->coarse_lu->setup(coarse.n, coarse.i.data(), coarse.j.data(), coarse.a.data());
        if (!amg->coarse_lu->ready())
            throw std::runtime_error("MiniAMG coarse LU setup did not produce a factorization");
    }

    /* Pre-allocate V-cycle workspace */
    int nlevels = (int)amg->levels.size();
    amg->cpu_apply_profile = AMGPhaseProfile();
    amg->cpu_initial_zero_profile = AMGPhaseProfile();
    amg->cpu_level_profile.assign(nlevels, AMGLevelProfile());
    amg->wk_r.resize(nlevels);
    amg->wk_Au.resize(nlevels);
    amg->wk_rc.resize(nlevels);
    amg->wk_uc.resize(nlevels);
    amg->wk_corr.resize(nlevels);
    for (int lv = 0; lv < nlevels; lv++)
    {
        int n = amg->levels[lv].A.n;
        int nc = amg->levels[lv].n_c;
        if (nc <= 0) nc = 1;
        amg->wk_r[lv].resize(n);
        amg->wk_Au[lv].resize(n);
        amg->wk_rc[lv].resize(nc);
        amg->wk_uc[lv].resize(nc);
        amg->wk_corr[lv].resize(n);
        AMGLevel &L = amg->levels[lv];
        if (!use_cuda && amg->cpu_multicolor) color_cpu_level(L, amg->cpu_wide_colors);
        // The bottom solve remains the original five serial GS sweeps (or the
        // explicitly requested tiny LU), including early-stop coarse levels.
        if (L.is_coarsest) L.multicolor = false;
        L.parallel_vectors = !use_cuda && !L.is_coarsest && amg->cpu_multicolor && n >= 4096 &&
                             L.A.a.size() >= 16384;
    }

#ifdef AMSS_ENABLE_CUDA_AMG
    if (use_cuda) {
        std::vector<MiniAMGCudaLevel> views(nlevels);
        for (int lv = 0; lv < nlevels; ++lv) {
            const AMGLevel& L = amg->levels[lv];
            views[lv].A = {L.A.n, L.A.n, L.A.i.data(), L.A.j.data(),
                           L.A.a.data(), L.A.inv_diag.data()};
            if (!L.is_coarsest) {
                views[lv].P = {L.P.n, L.n_c, L.P.i.data(), L.P.j.data(), L.P.a.data(), nullptr};
                views[lv].R = {L.R.n, L.A.n, L.R.i.data(), L.R.j.data(), L.R.a.data(), nullptr};
            }
        }
        amg->cuda = mini_amg_cuda_create(views.data(), nlevels, amg->num_sweeps, amg->relax_type);
    }
#endif
    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif
    std::printf("MINIAMG_SETUP_OPTIONS setup_mode=%s coarse=%s max_threads=%d\n",
                amg->parallel_setup ? "omp" : "legacy",
                amg->coarse_lu_requested ? "lu" : "gs", max_threads);
    std::printf("MINIAMG_RAP_OPTIONS mode=%s sum_order=%s drop_tolerance=0 column_order=sorted\n",
                amg->rap_spa ? "spa" : "sort", amg->rap_spa ? "csr_traversal" : "value_sorted");
    std::printf("MINIAMG_DEPTH_OPTIONS mode=%s max_levels=%d coarse_target=512 extra_levels=%d stop_reason=%s\n",
                amg->bounded_lu_depth ? "bounded_lu" : "legacy", max_levels+1,
                std::max(0,static_cast<int>(amg->levels.size())-6), depth_stop_reason);
    report_amg_complexity(amg, "setup");
    std::printf("MINIAMG_CYCLE_OPTIONS cycles=%d zero_guess=1 backend=%s\n",
                amg->cpu_cycles, use_cuda ? "cuda" : "cpu");
    bool actual_multicolor = false;
    if (!use_cuda) {
        std::printf("MINIAMG_CPU_OPTIMIZATION fusion=%d profile=%d\n",
                    static_cast<int>(amg->cpu_fusion), static_cast<int>(amg->cpu_profile_enabled));
        std::printf("MINIAMG_CPU_COLOR_POLICY policy=%s min_rows=4096 min_rows_per_color=%d min_nnz_per_color=%d\n",
                    amg->cpu_wide_colors ? "wide" : "conservative",
                    amg->cpu_wide_colors ? 128 : 256, amg->cpu_wide_colors ? 8192 : 16384);
        std::printf("MINIAMG_CPU_OPTIONS cpu_mode=%s setup_mode=%s coarse=%s max_threads=%d\n",
                    amg->cpu_multicolor ? "multicolor" : "serial",
                    amg->parallel_setup ? "omp" : "legacy",
                    amg->coarse_lu_requested ? "lu" : "gs", max_threads);
        for (int lv = 0; lv < nlevels; ++lv) {
            const AMGLevel &L = amg->levels[lv];
            const bool lu = L.is_coarsest && amg->coarse_lu;
            actual_multicolor = actual_multicolor || (L.multicolor && !lu);
            std::printf("MINIAMG_LEVEL level=%d rows=%d nnz=%d colors=", lv, L.A.n, L.A.i[L.A.n]);
            if (L.color_offsets.empty()) std::printf("not_built");
            else std::printf("%d", static_cast<int>(L.color_offsets.size()) - 1);
            std::printf(" smoother=%s parallel_vectors=%d coarsest=%d\n",
                        lu ? "lu" : (L.multicolor ? "multicolor" : "lexicographic_gs"),
                        static_cast<int>(L.parallel_vectors), static_cast<int>(L.is_coarsest));
        }
    }
    std::printf("MINIAMG_BACKEND backend=%s\n", use_cuda ? "cuda_multicolor_gs" :
                (actual_multicolor ? "cpu_multicolor_gs" : "cpu_lexicographic_gs"));
    amg->setup_done = true;
}

static void validate_refresh_matrix(const CSRMatrix &a)
{
    if (a.n <= 0 || a.i.size() != size_t(a.n) + 1 || a.i[0] != 0 ||
        a.a.size() != a.j.size() || a.a.size() > size_t(std::numeric_limits<int>::max()) ||
        a.i.back() != static_cast<int>(a.a.size()))
        throw std::invalid_argument("MiniAMG refresh: invalid CSR dimensions");
    for (int row = 0; row < a.n; ++row) {
        if (a.i[row] < 0 || a.i[row] > a.i[row+1] || a.i[row+1] > a.i.back())
            throw std::invalid_argument("MiniAMG refresh: invalid CSR row pointers");
        for (int p = a.i[row]; p < a.i[row+1]; ++p)
            if (a.j[p] < 0 || a.j[p] >= a.n || !std::isfinite(a.a[p]))
                throw std::invalid_argument("MiniAMG refresh: invalid column or nonfinite value");
    }
}

// Local numeric refresh, NOT a public/official HYPRE feature. P/R and level
// dimensions stay fixed: no strength graph, RS splitting, or interpolation is
// recomputed. Stage all replacements before committing; failures still mark
// the solver unusable so a caller cannot accidentally apply its previous A.
static void amg_refresh(BoomerAMGData *amg, const CSRMatrix *a)
{
    const bool was_ready = amg->setup_done;
    amg->setup_done = false;
    report_cpu_profile(amg);
    if (!was_ready || amg->levels.empty())
        throw std::logic_error("MiniAMG refresh requires a successfully prepared hierarchy");
    if (selected_mode("AMSS_TP_AMG_RAP", "sort", "spa") != amg->rap_spa)
        throw std::invalid_argument("MiniAMG refresh requires the original AMSS_TP_AMG_RAP mode");
    if (selected_mode("AMSS_TP_AMG_DEPTH", "legacy", "bounded_lu") != amg->bounded_lu_depth)
        throw std::invalid_argument("MiniAMG refresh requires the original AMSS_TP_AMG_DEPTH mode");
#ifdef AMSS_ENABLE_CUDA_AMG
    if (amg->cuda)
        throw std::invalid_argument("MiniAMG numeric refresh supports only the CPU backend");
#endif
    if (!a) throw std::invalid_argument("MiniAMG refresh: null matrix");
    validate_refresh_matrix(*a);
    const CSRMatrix &fine = amg->levels[0].A;
    if (a->n != fine.n || a->i != fine.i || a->j != fine.j)
        throw std::invalid_argument("MiniAMG refresh requires the original fine CSR dimensions and pattern");
    const size_t count = amg->levels.size();
    std::vector<CSRMatrix> matrices(count);
    std::vector<AMGLevel> recolored(count);
    std::vector<bool> changed(count, false);
    matrices[0] = *a;
    int pattern_changes = 0;
    for (size_t lv = 0; lv < count; ++lv) {
        CSRMatrix &next = matrices[lv];
        const AMGLevel &old = amg->levels[lv];
        validate_refresh_matrix(next);
        if (next.n != old.A.n)
            throw std::runtime_error("MiniAMG refresh changed a frozen level dimension");
        next.compute_diag(amg->parallel_setup && next.n >= 4096);
        for (double diagonal : next.inv_diag)
            if (!std::isfinite(diagonal))
                throw std::invalid_argument("MiniAMG refresh produced a nonfinite inverse diagonal");
        changed[lv] = next.i != old.A.i || next.j != old.A.j;
        if (changed[lv]) {
            ++pattern_changes;
            if (amg->cpu_multicolor) {
                recolored[lv].A = next;
                color_cpu_level(recolored[lv], amg->cpu_wide_colors);
            }
        }
        if (lv + 1 < count) {
            if (amg->rap_spa) compute_rap_spa(old.R, next, old.P, matrices[lv+1], true);
            else if (amg->parallel_setup) compute_rap_omp(old.R, next, old.P, matrices[lv+1], true);
            else compute_rap(old.R, next, old.P, matrices[lv+1], true);
        }
    }
    std::unique_ptr<MiniAMGCoarseLU> lu;
    if (amg->coarse_lu_requested) {
        const CSRMatrix &bottom = matrices.back();
        lu.reset(new MiniAMGCoarseLU);
        lu->setup(bottom.n, bottom.i.data(), bottom.j.data(), bottom.a.data());
        if (!lu->ready()) throw std::runtime_error("MiniAMG refresh failed to prepare coarse LU");
    }
    for (size_t lv = 0; lv < count; ++lv) {
        AMGLevel &level = amg->levels[lv];
        std::swap(level.A, matrices[lv]);
        if (changed[lv] && amg->cpu_multicolor) {
            level.color_offsets.swap(recolored[lv].color_offsets);
            level.color_rows.swap(recolored[lv].color_rows);
            level.multicolor = !level.is_coarsest && recolored[lv].multicolor;
        }
        level.parallel_vectors = !level.is_coarsest && amg->cpu_multicolor &&
                                 level.A.n >= 4096 && level.A.a.size() >= 16384;
    }
    amg->coarse_lu.swap(lu);
    report_amg_complexity(amg, "refresh");
    amg->setup_done = true;
    ++amg->numeric_refreshes;
    std::printf("MINIAMG_REFRESH refresh=%s levels=%d transfers_reused=1 recoarsened=0 coarse_pattern_changes=%d cycles=%d\n",
                std::to_string(amg->numeric_refreshes).c_str(), static_cast<int>(count),
                pattern_changes, amg->cpu_cycles);
    for (size_t lv = 0; lv < count; ++lv) {
        const AMGLevel &level = amg->levels[lv];
        std::printf("MINIAMG_REFRESH_LEVEL level=%d rows=%d nnz=%d pattern_changed=%d colors_rebuilt=%d smoother=%s colors=",
                    static_cast<int>(lv), level.A.n, level.A.i.back(), static_cast<int>(changed[lv]),
                    static_cast<int>(changed[lv] && amg->cpu_multicolor),
                    level.is_coarsest && amg->coarse_lu ? "lu" :
                    (level.multicolor ? "multicolor" : "lexicographic_gs"));
        if (level.color_offsets.empty()) std::printf("not_built");
        else std::printf("%d", static_cast<int>(level.color_offsets.size()) - 1);
        std::printf(" parallel_vectors=%d coarsest=%d\n", static_cast<int>(level.parallel_vectors),
                    static_cast<int>(level.is_coarsest));
    }
}
/* =====================================================================
 *  IJ Matrix API implementation
 * ===================================================================== */
extern "C" {

int HYPRE_IJMatrixCreate(AMSS_HYPRE_COMM comm, int ilower, int iupper,
                         int jlower, int jupper, HYPRE_IJMatrix *matrix)
{
    (void)comm; (void)jlower; (void)jupper;
    IJMatrixObj *obj = new IJMatrixObj;
    obj->n = iupper - ilower + 1;
    obj->ilower = ilower;
    obj->iupper = iupper;
    obj->assembled = false;
    obj->tmp_cols.resize(obj->n);
    obj->tmp_vals.resize(obj->n);
    obj->csr = nullptr;
    *matrix = (HYPRE_IJMatrix)obj;
    return 0;
}

int HYPRE_IJMatrixSetObjectType(HYPRE_IJMatrix matrix, int type)
{
    (void)matrix; (void)type;
    return 0;
}

int HYPRE_IJMatrixInitialize(HYPRE_IJMatrix matrix)
{
    IJMatrixObj *obj = (IJMatrixObj *)matrix;
    for (int i = 0; i < obj->n; i++)
    {
        obj->tmp_cols[i].clear();
        obj->tmp_vals[i].clear();
    }
    return 0;
}

int HYPRE_IJMatrixSetValues(HYPRE_IJMatrix matrix, int nrows, const int *ncols,
                            const int *rows, const int *cols, const double *values)
{
    IJMatrixObj *obj = (IJMatrixObj *)matrix;
    int idx = 0;
    for (int r = 0; r < nrows; r++)
    {
        int row = rows[r] - obj->ilower;
        if (row < 0 || row >= obj->n) { idx += ncols[r]; continue; }
        for (int c = 0; c < ncols[r]; c++)
        {
            obj->tmp_cols[row].push_back(cols[idx]);
            obj->tmp_vals[row].push_back(values[idx]);
            idx++;
        }
    }
    return 0;
}

int HYPRE_IJMatrixAssemble(HYPRE_IJMatrix matrix)
{
    IJMatrixObj *obj = (IJMatrixObj *)matrix;
    CSRMatrix *csr = new CSRMatrix;
    csr->n = obj->n;
    csr->i.resize(obj->n + 1, 0);

    /* Use hash map for O(n) deduplication instead of O(n*nc^2) linear search */
    for (int r = 0; r < obj->n; r++)
    {
        std::unordered_map<int, double> acc;
        for (size_t k = 0; k < obj->tmp_cols[r].size(); k++)
            acc[obj->tmp_cols[r][k]] += obj->tmp_vals[r][k];
        csr->i[r + 1] = csr->i[r] + (int)acc.size();
    }

    int total = csr->i[obj->n];
    csr->j.resize(total);
    csr->a.resize(total);

    int pos = 0;
    for (int r = 0; r < obj->n; r++)
    {
        std::unordered_map<int, double> acc;
        for (size_t k = 0; k < obj->tmp_cols[r].size(); k++)
            acc[obj->tmp_cols[r][k]] += obj->tmp_vals[r][k];
        std::vector<std::pair<int, double>> entries(acc.begin(), acc.end());
        std::sort(entries.begin(), entries.end());
        for (size_t m = 0; m < entries.size(); m++)
        {
            csr->j[pos] = entries[m].first;
            csr->a[pos] = entries[m].second;
            pos++;
        }
    }

    obj->csr = csr;
    obj->assembled = true;
    return 0;
}

int HYPRE_IJMatrixGetObject(HYPRE_IJMatrix matrix, void **object)
{
    IJMatrixObj *obj = (IJMatrixObj *)matrix;
    *object = (void *)obj->csr;
    return 0;
}

int HYPRE_IJMatrixDestroy(HYPRE_IJMatrix matrix)
{
    IJMatrixObj *obj = (IJMatrixObj *)matrix;
    delete obj->csr;
    delete obj;
    return 0;
}

/* =====================================================================
 *  IJ Vector API implementation
 * ===================================================================== */
int HYPRE_IJVectorCreate(AMSS_HYPRE_COMM comm, int jlower, int jupper,
                         HYPRE_IJVector *vector)
{
    (void)comm;
    IJVectorObj *obj = new IJVectorObj;
    obj->n = jupper - jlower + 1;
    obj->ilower = jlower;
    obj->iupper = jupper;
    obj->data.assign(obj->n, 0.0);
    *vector = (HYPRE_IJVector)obj;
    return 0;
}

int HYPRE_IJVectorSetObjectType(HYPRE_IJVector vector, int type)
{
    (void)vector; (void)type;
    return 0;
}

int HYPRE_IJVectorInitialize(HYPRE_IJVector vector) { (void)vector; return 0; }

int HYPRE_IJVectorSetValues(HYPRE_IJVector vector, int nvalues,
                            const int *indices, const double *values)
{
    IJVectorObj *obj = (IJVectorObj *)vector;
    /* Fast path: sequential indices starting at ilower */
    if (nvalues > 0 && indices[0] == obj->ilower)
    {
        int seq = 1;
        for (int k = 1; k < nvalues && k < 16; k++)
        {
            if (indices[k] != indices[k-1] + 1) { seq = 0; break; }
        }
        if (seq && nvalues <= obj->n)
        {
            memcpy(obj->data.data(), values, nvalues * sizeof(double));
            return 0;
        }
    }
    /* General path */
    for (int k = 0; k < nvalues; k++)
    {
        int row = indices[k] - obj->ilower;
        if (row >= 0 && row < obj->n)
            obj->data[row] = values[k];
    }
    return 0;
}

int HYPRE_IJVectorGetValues(HYPRE_IJVector vector, int nvalues,
                            int *indices, double *values)
{
    IJVectorObj *obj = (IJVectorObj *)vector;
    /* Fast path: sequential indices starting at ilower */
    if (nvalues > 0 && indices[0] == obj->ilower)
    {
        int seq = 1;
        for (int k = 1; k < nvalues && k < 16; k++)
        {
            if (indices[k] != indices[k-1] + 1) { seq = 0; break; }
        }
        if (seq && nvalues <= obj->n)
        {
            memcpy(values, obj->data.data(), nvalues * sizeof(double));
            return 0;
        }
    }
    /* General path */
    for (int k = 0; k < nvalues; k++)
    {
        int row = indices[k] - obj->ilower;
        if (row >= 0 && row < obj->n)
            values[k] = obj->data[row];
        else
            values[k] = 0.0;
    }
    return 0;
}

int HYPRE_IJVectorAssemble(HYPRE_IJVector vector)
{
    (void)vector;
    return 0;
}

int HYPRE_IJVectorGetObject(HYPRE_IJVector vector, void **object)
{
    IJVectorObj *obj = (IJVectorObj *)vector;
    *object = (void *)obj->data.data();
    return 0;
}

int HYPRE_IJVectorDestroy(HYPRE_IJVector vector)
{
    IJVectorObj *obj = (IJVectorObj *)vector;
    delete obj;
    return 0;
}

/* =====================================================================
 *  BoomerAMG API implementation
 * ===================================================================== */
int HYPRE_BoomerAMGCreate(HYPRE_Solver *solver)
{
    BoomerAMGData *amg = new BoomerAMGData;
    amg->coarsen_type = 6;
    amg->relax_type = 3;
    amg->num_sweeps = 1;
    amg->max_iter = 20;
    amg->tol = 1e-7;
    amg->strong_threshold = 0.25;
    amg->min_coarse_size = 10;
    amg->setup_done = false;
    *solver = (HYPRE_Solver)amg;
    return 0;
}

int HYPRE_BoomerAMGDestroy(HYPRE_Solver solver)
{
    BoomerAMGData *amg = (BoomerAMGData *)solver;
    report_cpu_profile(amg);
    delete amg;
    return 0;
}

int HYPRE_BoomerAMGSetCoarsenType(HYPRE_Solver solver, int coarsen_type)
{
    BoomerAMGData *amg = (BoomerAMGData *)solver;
    amg->coarsen_type = coarsen_type;
    return 0;
}

int HYPRE_BoomerAMGSetRelaxType(HYPRE_Solver solver, int relax_type)
{
    BoomerAMGData *amg = (BoomerAMGData *)solver;
    amg->relax_type = relax_type;
    return 0;
}

int HYPRE_BoomerAMGSetNumSweeps(HYPRE_Solver solver, int num_sweeps)
{
    BoomerAMGData *amg = (BoomerAMGData *)solver;
    amg->num_sweeps = num_sweeps;
    return 0;
}

int HYPRE_BoomerAMGSetMaxIter(HYPRE_Solver solver, int max_iter)
{
    BoomerAMGData *amg = (BoomerAMGData *)solver;
    amg->max_iter = max_iter;
    return 0;
}

int HYPRE_BoomerAMGSetTol(HYPRE_Solver solver, double tol)
{
    BoomerAMGData *amg = (BoomerAMGData *)solver;
    amg->tol = tol;
    return 0;
}

int HYPRE_BoomerAMGSetStrongThreshold(HYPRE_Solver solver, double threshold)
{
    BoomerAMGData *amg = (BoomerAMGData *)solver;
    amg->strong_threshold = threshold;
    return 0;
}

int HYPRE_BoomerAMGSetup(HYPRE_Solver solver,
                         HYPRE_ParCSRMatrix A,
                         HYPRE_ParVector b,
                         HYPRE_ParVector x)
{
    (void)b; (void)x;
    BoomerAMGData *amg = (BoomerAMGData *)solver;
    CSRMatrix *Amat = (CSRMatrix *)A;
    amg_setup(amg, *Amat);
    return 0;
}

int HYPRE_BoomerAMGSolve(HYPRE_Solver solver,
                         HYPRE_ParCSRMatrix A,
                         HYPRE_ParVector b,
                         HYPRE_ParVector x)
{
    (void)A;
    BoomerAMGData *amg = (BoomerAMGData *)solver;
    if (!amg->setup_done)
        throw std::logic_error("MiniAMG solve requires a successful setup");
    double *bdata = (double *)b;
    double *xdata = (double *)x;

#ifdef AMSS_ENABLE_CUDA_AMG
    if (amg->cuda) {
        mini_amg_cuda_apply(amg->cuda, bdata, xdata);
        return 0;
    }
#endif
    if (amg->cpu_profile_enabled) cpu_apply<true>(amg, bdata, xdata);
    else cpu_apply<false>(amg, bdata, xdata);
    return 0;
}

int AMSS_MiniAMGRefresh(HYPRE_Solver solver, HYPRE_ParCSRMatrix matrix)
{
    if (!solver) throw std::invalid_argument("MiniAMG refresh: null solver");
    amg_refresh(static_cast<BoomerAMGData *>(solver), static_cast<CSRMatrix *>(matrix));
    return 0;
}

/* =====================================================================
 *  ParCSR BiCGSTAB (for hypre_gmres_amg_solve, which is never called
 *  in the TwoPunctures bicgstab path, but must link)
 * ===================================================================== */
struct BiCGSTABData
{
    AMSS_HYPRE_COMM comm;
    int max_iter;
    double tol;
    int logging;
    HYPRE_PtrToParSolverFcn precond_solve;
    HYPRE_PtrToParSolverFcn precond_setup;
    HYPRE_Solver precond_solver;
    HYPRE_ParCSRMatrix A;
};

int HYPRE_ParCSRBiCGSTABCreate(AMSS_HYPRE_COMM comm, HYPRE_Solver *solver)
{
    BiCGSTABData *data = new BiCGSTABData;
    data->comm = comm;
    data->max_iter = 100;
    data->tol = 1e-6;
    data->logging = 0;
    data->precond_solve = nullptr;
    data->precond_setup = nullptr;
    data->precond_solver = nullptr;
    data->A = nullptr;
    *solver = (HYPRE_Solver)data;
    return 0;
}

int HYPRE_ParCSRBiCGSTABDestroy(HYPRE_Solver solver)
{
    BiCGSTABData *data = (BiCGSTABData *)solver;
    delete data;
    return 0;
}

int HYPRE_ParCSRBiCGSTABSetMaxIter(HYPRE_Solver solver, int max_iter)
{
    BiCGSTABData *data = (BiCGSTABData *)solver;
    data->max_iter = max_iter;
    return 0;
}

int HYPRE_ParCSRBiCGSTABSetTol(HYPRE_Solver solver, double tol)
{
    BiCGSTABData *data = (BiCGSTABData *)solver;
    data->tol = tol;
    return 0;
}

int HYPRE_ParCSRBiCGSTABSetLogging(HYPRE_Solver solver, int logging)
{
    BiCGSTABData *data = (BiCGSTABData *)solver;
    data->logging = logging;
    return 0;
}

int HYPRE_ParCSRBiCGSTABSetPrecond(HYPRE_Solver solver,
                                   HYPRE_PtrToParSolverFcn precond_solve,
                                   HYPRE_PtrToParSolverFcn precond_setup,
                                   HYPRE_Solver precond_solver)
{
    BiCGSTABData *data = (BiCGSTABData *)solver;
    data->precond_solve = precond_solve;
    data->precond_setup = precond_setup;
    data->precond_solver = precond_solver;
    return 0;
}

int HYPRE_ParCSRBiCGSTABSetup(HYPRE_Solver solver,
                              HYPRE_ParCSRMatrix A,
                              HYPRE_ParVector b,
                              HYPRE_ParVector x)
{
    BiCGSTABData *data = (BiCGSTABData *)solver;
    data->A = A;
    if (data->precond_setup)
        data->precond_setup(data->precond_solver, A, b, x);
    return 0;
}

int HYPRE_ParCSRBiCGSTABSolve(HYPRE_Solver solver,
                              HYPRE_ParCSRMatrix A,
                              HYPRE_ParVector b,
                              HYPRE_ParVector x)
{
    BiCGSTABData *data = (BiCGSTABData *)solver;
    CSRMatrix *Amat = (CSRMatrix *)A;
    double *bdata = (double *)b;
    double *xdata = (double *)x;
    int n = Amat->n;

    std::vector<double> r(n), r0(n), p(n), ph(n), v(n), s(n), sh(n), t(n);
    std::fill(xdata, xdata + n, 0.0);
    std::copy(bdata, bdata + n, r.begin());
    std::copy(r.begin(), r.end(), r0.begin());

    double bnorm = 0;
    for (int i = 0; i < n; i++) bnorm += bdata[i] * bdata[i];
    bnorm = std::sqrt(bnorm);
    if (bnorm < 1e-30) { std::fill(xdata, xdata + n, 0.0); return 0; }

    double rho_old = 1, alpha = 1, omega = 1;

    for (int iter = 0; iter < data->max_iter; iter++)
    {
        double rho = 0;
        for (int i = 0; i < n; i++) rho += r0[i] * r[i];
        if (std::abs(rho) < 1e-50) break;

        if (iter == 0)
            std::copy(r.begin(), r.end(), p.begin());
        else
        {
            double beta = (rho / rho_old) * (alpha / omega);
            for (int i = 0; i < n; i++)
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }

        std::fill(ph.begin(), ph.end(), 0.0);
        if (data->precond_solve)
            data->precond_solve(data->precond_solver, A, p.data(), ph.data());
        else
            std::copy(p.begin(), p.end(), ph.begin());

        Amat->matvec(ph.data(), v.data());

        double pdotv = 0;
        for (int i = 0; i < n; i++) pdotv += r0[i] * v[i];
        if (std::abs(pdotv) < 1e-50) break;
        alpha = rho / pdotv;

        for (int i = 0; i < n; i++)
            s[i] = r[i] - alpha * v[i];

        double snorm = 0;
        for (int i = 0; i < n; i++) snorm += s[i] * s[i];
        snorm = std::sqrt(snorm);
        if (snorm / bnorm < data->tol)
        {
            for (int i = 0; i < n; i++) xdata[i] += alpha * ph[i];
            break;
        }

        std::fill(sh.begin(), sh.end(), 0.0);
        if (data->precond_solve)
            data->precond_solve(data->precond_solver, A, s.data(), sh.data());
        else
            std::copy(s.begin(), s.end(), sh.begin());

        Amat->matvec(sh.data(), t.data());

        double tdott = 0, tdots = 0;
        for (int i = 0; i < n; i++) { tdott += t[i] * t[i]; tdots += t[i] * s[i]; }
        if (std::abs(tdott) < 1e-50) break;
        omega = tdots / tdott;

        for (int i = 0; i < n; i++)
        {
            xdata[i] += alpha * ph[i] + omega * sh[i];
            r[i] = s[i] - omega * t[i];
        }

        double rnorm = 0;
        for (int i = 0; i < n; i++) rnorm += r[i] * r[i];
        rnorm = std::sqrt(rnorm);
        if (rnorm / bnorm < data->tol) break;

        rho_old = rho;
    }
    return 0;
}

} /* extern "C" */
