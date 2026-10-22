#ifndef AMSS_MINIAMG_PRECONDITIONER_H
#define AMSS_MINIAMG_PRECONDITIONER_H

#include "HYPRE.h"
#include <vector>

// Owns one serial, handwritten AMG hierarchy. This is not official HYPRE.
// A TwoPunctures instance resets it on every Solve; no cache crosses cases.
class MiniAMGPreconditioner {
public:
  MiniAMGPreconditioner() = default;
  ~MiniAMGPreconditioner();
  MiniAMGPreconditioner(const MiniAMGPreconditioner&) = delete;
  MiniAMGPreconditioner& operator=(const MiniAMGPreconditioner&) = delete;
  void reset();
  bool ready() const { return size_ > 0; }
  void setup(int n, const int* ncols, int** cols, double** values);
  // Between linear systems only: replace A/RAP values using fixed P/R. Failure
  // invalidates ready(); no automatic full recoarsening or fallback is used.
  void refresh(int n, const int* ncols, int** cols, double** values);
  // Fixed linear preconditioner: zero initial guess, 1 or 2 cycles selected at setup.
  void apply(const double* rhs, double* result);
  double setup_seconds() const { return setup_seconds_; }
  double apply_seconds() const { return apply_seconds_; }
  long apply_count() const { return apply_count_; }
  // Refresh attempts (including failed attempts) and their total wall time.
  double refresh_seconds() const { return refresh_seconds_; }
  long refresh_count() const { return refresh_count_; }
private:
  void clear_resources();
  int size_ = 0;
  HYPRE_IJMatrix matrix_ = nullptr;
  HYPRE_IJVector rhs_ = nullptr, solution_ = nullptr;
  HYPRE_ParCSRMatrix par_matrix_ = nullptr;
  HYPRE_ParVector par_rhs_ = nullptr, par_solution_ = nullptr;
  HYPRE_Solver solver_ = nullptr;
  std::vector<int> indices_;
  std::vector<double> zeros_;
  double setup_seconds_ = 0.0, apply_seconds_ = 0.0;
  double refresh_seconds_ = 0.0;
  long apply_count_ = 0;
  long refresh_count_ = 0;
};
#endif
