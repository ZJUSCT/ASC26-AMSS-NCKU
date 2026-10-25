#ifndef HYPRE_h
#define HYPRE_h

/* Local HYPRE API compatibility shim for AMSS-NCKU TwoPunctureABE.
 *
 * Provides just enough of the HYPRE API surface to compile and run
 * TwoPunctures.C without the real HYPRE library.  Implements a
 * handwritten algebraic multigrid preconditioner, not official HYPRE.
 *
 * Only the single-process (MPI_COMM_SELF) serial path is supported,
 * which is all that TwoPunctureABE uses.
 */

/* No MPI dependency or MPI symbol definitions: this shim is serial even
 * when the rest of AMSS is built with MPI. */
typedef int AMSS_MiniHypreComm;
#define AMSS_HYPRE_COMM AMSS_MiniHypreComm
#define AMSS_MINIHYPRE_COMM_SELF ((AMSS_MiniHypreComm)0)

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Basic type aliases (match HYPRE) ---- */
typedef int          HYPRE_Int;
typedef double       HYPRE_Real;
typedef void        *HYPRE_IJMatrix;
typedef void        *HYPRE_IJVector;
typedef void        *HYPRE_ParCSRMatrix;
typedef void        *HYPRE_ParVector;
typedef void        *HYPRE_Solver;

/* Object type constants */
#define HYPRE_PARCSR 55

/* ---- IJ Matrix interface (see HYPRE_IJ_mv.h) ---- */
int HYPRE_IJMatrixCreate(AMSS_HYPRE_COMM comm, int ilower, int iupper,
                         int jlower, int jupper, HYPRE_IJMatrix *matrix);
int HYPRE_IJMatrixSetObjectType(HYPRE_IJMatrix matrix, int type);
int HYPRE_IJMatrixInitialize(HYPRE_IJMatrix matrix);
int HYPRE_IJMatrixSetValues(HYPRE_IJMatrix matrix, int nrows, const int *ncols,
                            const int *rows, const int *cols, const double *values);
int HYPRE_IJMatrixAssemble(HYPRE_IJMatrix matrix);
int HYPRE_IJMatrixGetObject(HYPRE_IJMatrix matrix, void **object);
int HYPRE_IJMatrixDestroy(HYPRE_IJMatrix matrix);

/* ---- IJ Vector interface (see HYPRE_IJ_mv.h) ---- */
int HYPRE_IJVectorCreate(AMSS_HYPRE_COMM comm, int jlower, int jupper,
                         HYPRE_IJVector *vector);
int HYPRE_IJVectorSetObjectType(HYPRE_IJVector vector, int type);
int HYPRE_IJVectorInitialize(HYPRE_IJVector vector);
int HYPRE_IJVectorSetValues(HYPRE_IJVector vector, int nvalues,
                            const int *indices, const double *values);
int HYPRE_IJVectorGetValues(HYPRE_IJVector vector, int nvalues,
                            int *indices, double *values);
int HYPRE_IJVectorAssemble(HYPRE_IJVector vector);
int HYPRE_IJVectorGetObject(HYPRE_IJVector vector, void **object);
int HYPRE_IJVectorDestroy(HYPRE_IJVector vector);

/* ---- BoomerAMG interface ---- */
int HYPRE_BoomerAMGCreate(HYPRE_Solver *solver);
int HYPRE_BoomerAMGDestroy(HYPRE_Solver solver);
int HYPRE_BoomerAMGSetCoarsenType(HYPRE_Solver solver, int coarsen_type);
int HYPRE_BoomerAMGSetRelaxType(HYPRE_Solver solver, int relax_type);
int HYPRE_BoomerAMGSetNumSweeps(HYPRE_Solver solver, int num_sweeps);
int HYPRE_BoomerAMGSetMaxIter(HYPRE_Solver solver, int max_iter);
int HYPRE_BoomerAMGSetTol(HYPRE_Solver solver, double tol);
int HYPRE_BoomerAMGSetStrongThreshold(HYPRE_Solver solver, double threshold);
int HYPRE_BoomerAMGSetup(HYPRE_Solver solver,
                         HYPRE_ParCSRMatrix A,
                         HYPRE_ParVector b,
                         HYPRE_ParVector x);
int HYPRE_BoomerAMGSolve(HYPRE_Solver solver,
                         HYPRE_ParCSRMatrix A,
                         HYPRE_ParVector b,
                         HYPRE_ParVector x);

/* AMSS-only extension, not an official HYPRE API. CPU numeric refresh keeps
 * P/R and level dimensions fixed; finest CSR pattern must match setup.
 * Any failure invalidates the solver until a successful full setup. */
int AMSS_MiniAMGRefresh(HYPRE_Solver solver, HYPRE_ParCSRMatrix A);

/* ---- Function pointer type for preconditioner callbacks ---- */
typedef int (*HYPRE_PtrToParSolverFcn)(HYPRE_Solver, HYPRE_ParCSRMatrix,
                                       HYPRE_ParVector, HYPRE_ParVector);

/* ---- ParCSR BiCGSTAB interface (used by hypre_gmres_amg_solve) ---- */
int HYPRE_ParCSRBiCGSTABCreate(AMSS_HYPRE_COMM comm, HYPRE_Solver *solver);
int HYPRE_ParCSRBiCGSTABDestroy(HYPRE_Solver solver);
int HYPRE_ParCSRBiCGSTABSetMaxIter(HYPRE_Solver solver, int max_iter);
int HYPRE_ParCSRBiCGSTABSetTol(HYPRE_Solver solver, double tol);
int HYPRE_ParCSRBiCGSTABSetLogging(HYPRE_Solver solver, int logging);
int HYPRE_ParCSRBiCGSTABSetPrecond(HYPRE_Solver solver,
                                   HYPRE_PtrToParSolverFcn precond_solve,
                                   HYPRE_PtrToParSolverFcn precond_setup,
                                   HYPRE_Solver precond_solver);
int HYPRE_ParCSRBiCGSTABSetup(HYPRE_Solver solver,
                              HYPRE_ParCSRMatrix A,
                              HYPRE_ParVector b,
                              HYPRE_ParVector x);
int HYPRE_ParCSRBiCGSTABSolve(HYPRE_Solver solver,
                              HYPRE_ParCSRMatrix A,
                              HYPRE_ParVector b,
                              HYPRE_ParVector x);

#ifdef __cplusplus
}
#endif

#endif /* HYPRE_h */
