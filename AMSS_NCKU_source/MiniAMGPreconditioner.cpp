#include "MiniAMGPreconditioner.h"
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
void check(int error) {
  if (error) throw std::runtime_error("MiniAMG compatibility API failed");
}
void build_matrix(int n, const int* ncols, int** cols, double** values,
                  HYPRE_IJMatrix& matrix, HYPRE_ParCSRMatrix& par_matrix) {
  if (n <= 0 || !ncols || !cols || !values)
    throw std::invalid_argument("MiniAMG: empty or null matrix");
  for (int i = 0; i < n; ++i) {
    if (ncols[i] < 0 || (ncols[i] && (!cols[i] || !values[i])))
      throw std::invalid_argument("MiniAMG: invalid matrix row");
    for (int j = 0; j < ncols[i]; ++j)
      if (cols[i][j] < 0 || cols[i][j] >= n || !std::isfinite(values[i][j]))
        throw std::invalid_argument("MiniAMG: invalid finite-difference matrix");
  }
  check(HYPRE_IJMatrixCreate(AMSS_MINIHYPRE_COMM_SELF, 0, n - 1, 0, n - 1, &matrix));
  check(HYPRE_IJMatrixSetObjectType(matrix, HYPRE_PARCSR));
  check(HYPRE_IJMatrixInitialize(matrix));
  for (int i = 0; i < n; ++i)
    check(HYPRE_IJMatrixSetValues(matrix, 1, &ncols[i], &i, cols[i], values[i]));
  check(HYPRE_IJMatrixAssemble(matrix));
  check(HYPRE_IJMatrixGetObject(matrix, &par_matrix));
}
}

MiniAMGPreconditioner::~MiniAMGPreconditioner() { reset(); }

void MiniAMGPreconditioner::clear_resources() {
  if (solver_) HYPRE_BoomerAMGDestroy(solver_);
  if (matrix_) HYPRE_IJMatrixDestroy(matrix_);
  if (rhs_) HYPRE_IJVectorDestroy(rhs_);
  if (solution_) HYPRE_IJVectorDestroy(solution_);
  solver_ = nullptr; matrix_ = nullptr; rhs_ = solution_ = nullptr;
  par_matrix_ = nullptr; par_rhs_ = par_solution_ = nullptr;
  indices_.clear(); zeros_.clear(); size_ = 0;
}

void MiniAMGPreconditioner::reset() {
  clear_resources();
  setup_seconds_ = apply_seconds_ = 0.0; apply_count_ = 0;
  refresh_seconds_ = 0.0; refresh_count_ = 0;
}

void MiniAMGPreconditioner::setup(int n, const int* ncols, int** cols, double** values) {
  reset();
  const auto start = Clock::now();
  try {
  build_matrix(n, ncols, cols, values, matrix_, par_matrix_);
  indices_.resize(n); zeros_.assign(n, 0.0);
  for (int i = 0; i < n; ++i) indices_[i] = i;
  check(HYPRE_IJVectorCreate(AMSS_MINIHYPRE_COMM_SELF, 0, n - 1, &rhs_));
  check(HYPRE_IJVectorSetObjectType(rhs_, HYPRE_PARCSR));
  check(HYPRE_IJVectorInitialize(rhs_));
  check(HYPRE_IJVectorSetValues(rhs_, n, indices_.data(), zeros_.data()));
  check(HYPRE_IJVectorAssemble(rhs_));
  check(HYPRE_IJVectorGetObject(rhs_, &par_rhs_));
  check(HYPRE_IJVectorCreate(AMSS_MINIHYPRE_COMM_SELF, 0, n - 1, &solution_));
  check(HYPRE_IJVectorSetObjectType(solution_, HYPRE_PARCSR));
  check(HYPRE_IJVectorInitialize(solution_));
  check(HYPRE_IJVectorSetValues(solution_, n, indices_.data(), zeros_.data()));
  check(HYPRE_IJVectorAssemble(solution_));
  check(HYPRE_IJVectorGetObject(solution_, &par_solution_));
  check(HYPRE_BoomerAMGCreate(&solver_));
  check(HYPRE_BoomerAMGSetCoarsenType(solver_, 6));
  check(HYPRE_BoomerAMGSetRelaxType(solver_, 3));
  check(HYPRE_BoomerAMGSetNumSweeps(solver_, 2));
  check(HYPRE_BoomerAMGSetStrongThreshold(solver_, 0.25));
  check(HYPRE_BoomerAMGSetMaxIter(solver_, 2));
  check(HYPRE_BoomerAMGSetTol(solver_, 0.0));
  check(HYPRE_BoomerAMGSetup(solver_, par_matrix_, par_rhs_, par_solution_));
  size_ = n;
  setup_seconds_ = seconds(start);
  } catch (...) {
    clear_resources();
    throw;
  }
}

void MiniAMGPreconditioner::refresh(int n, const int* ncols, int** cols, double** values) {
  const auto start = Clock::now();
  ++refresh_count_;
  const int old_size = size_;
  size_ = 0; // No exception path is allowed to leave the old matrix ready.
  HYPRE_IJMatrix replacement = nullptr;
  HYPRE_ParCSRMatrix replacement_par = nullptr;
  try {
    if (!old_size || !solver_) throw std::logic_error("MiniAMG refresh before setup");
    if (n != old_size) throw std::invalid_argument("MiniAMG refresh changed matrix dimensions");
    build_matrix(n, ncols, cols, values, replacement, replacement_par);
    check(AMSS_MiniAMGRefresh(solver_, replacement_par));
    HYPRE_IJMatrixDestroy(matrix_);
    matrix_ = replacement; replacement = nullptr;
    par_matrix_ = replacement_par;
    size_ = old_size;
    refresh_seconds_ += seconds(start);
  } catch (...) {
    if (replacement) HYPRE_IJMatrixDestroy(replacement);
    clear_resources();
    refresh_seconds_ += seconds(start);
    throw;
  }
}

void MiniAMGPreconditioner::apply(const double* rhs, double* result) {
  if (!ready()) throw std::logic_error("MiniAMG apply before setup");
  const auto start = Clock::now();
  check(HYPRE_IJVectorSetValues(rhs_, size_, indices_.data(), rhs));
  // The shim resets x to zero and uses the fixed cycle count selected at setup.
  check(HYPRE_BoomerAMGSolve(solver_, par_matrix_, par_rhs_, par_solution_));
  check(HYPRE_IJVectorGetValues(solution_, size_, indices_.data(), result));
  apply_seconds_ += seconds(start);
  ++apply_count_;
}
