// Benchmark: MPI_Allreduce vs. MPI_Gather + manual sum on rank 0.
//
// Semantics tested (per user request): only rank 0 holds the final sum.
// We therefore compare:
//   (A) MPI_Allreduce(SUM) -- everyone gets result (extra work vs B)
//   (B) MPI_Reduce(SUM, root=0) -- only rank 0, dedicated primitive
//   (C) MPI_Gather(root=0) + rank-0 loop sum -- "manual"
//
// Build (Intel MPI from spack):
//   source /nfs/asc26/AMSS-NCKU/spack/share/spack/setup-env.sh
//   spack load intel-oneapi-mpi
//   mpicxx -O2 -std=c++17 bench.cpp -o bench
// Run: mpirun -n 4 ./bench

#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>

static double bench_allreduce(int n, int iters, const double* in, double* out) {
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int i = 0; i < iters; ++i) {
        MPI_Allreduce(in, out, n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
    double t1 = MPI_Wtime();
    return t1 - t0;
}

static double bench_reduce(int n, int iters, const double* in, double* out) {
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int i = 0; i < iters; ++i) {
        MPI_Reduce(in, out, n, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    }
    double t1 = MPI_Wtime();
    return t1 - t0;
}

// Gather everyone's n-vector to rank 0 then sum manually.
static double bench_gather_sum(int n, int iters, int nproc, int rank,
                               const double* in, double* recvbuf, double* out) {
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int i = 0; i < iters; ++i) {
        MPI_Gather(in, n, MPI_DOUBLE,
                   recvbuf, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            for (int k = 0; k < n; ++k) out[k] = 0.0;
            for (int p = 0; p < nproc; ++p) {
                const double* src = recvbuf + p * n;
                for (int k = 0; k < n; ++k) out[k] += src[k];
            }
        }
    }
    double t1 = MPI_Wtime();
    return t1 - t0;
}

static void run_size(int n, int iters, int nproc, int rank) {
    // Use a value that depends on rank+iter so compilers/MPI can't trivially fold.
    std::vector<double> in(n), out(n, 0.0), recvbuf;
    if (rank == 0) recvbuf.assign((size_t)n * nproc, 0.0);
    for (int k = 0; k < n; ++k) in[k] = (rank + 1) * 0.5 + k * 0.125;

    // Warm up each path.
    const int warm = 200;
    for (int i = 0; i < warm; ++i) {
        MPI_Allreduce(in.data(), out.data(), n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Reduce   (in.data(), out.data(), n, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Gather   (in.data(), n, MPI_DOUBLE,
                      rank == 0 ? recvbuf.data() : nullptr,
                      n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    double tA = bench_allreduce  (n, iters, in.data(), out.data());
    double tB = bench_reduce     (n, iters, in.data(), out.data());
    double tC = bench_gather_sum (n, iters, nproc, rank, in.data(),
                                  rank == 0 ? recvbuf.data() : nullptr,
                                  out.data());

    // Wall time = max across ranks.
    double tA_max, tB_max, tC_max;
    MPI_Reduce(&tA, &tA_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&tB, &tB_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&tC, &tC_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        auto us_per = [&](double t) { return t * 1e6 / iters; };
        std::printf("n=%-4d iters=%-7d  "
                    "Allreduce: %7.3f us/op  total %7.3f ms  |  "
                    "Reduce(root=0): %7.3f us/op  total %7.3f ms  |  "
                    "Gather+sum: %7.3f us/op  total %7.3f ms  "
                    "(Gather/Allreduce=%.2fx, Gather/Reduce=%.2fx)\n",
                    n, iters,
                    us_per(tA_max), tA_max * 1e3,
                    us_per(tB_max), tB_max * 1e3,
                    us_per(tC_max), tC_max * 1e3,
                    tC_max / tA_max, tC_max / tB_max);
        std::fflush(stdout);
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, nproc;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);

    int iters = 10000;
    if (argc >= 2) iters = std::atoi(argv[1]);

    std::vector<int> sizes = {1, 2, 4, 8, 16, 64, 256};
    for (int i = 2; i < argc; ++i) {
        if (i == 2) sizes.clear();
        sizes.push_back(std::atoi(argv[i]));
    }

    if (rank == 0) {
        std::printf("MPI Allreduce vs Gather+sum benchmark\n");
        std::printf("  nproc=%d  iters/size=%d  doubles\n", nproc, iters);
        std::fflush(stdout);
    }

    for (int n : sizes) run_size(n, iters, nproc, rank);

    MPI_Finalize();
    return 0;
}
