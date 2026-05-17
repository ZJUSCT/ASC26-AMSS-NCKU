#ifndef MPI_ERROR_BATCH_H
#define MPI_ERROR_BATCH_H

#include <mpi.h>
#include <cstdlib>
#include <cstring>

class MpiErrorBatch {
public:
    enum Tag {
        TAG_BSSN_NAN,
        TAG_Z4C_NAN,
        TAG_SCALAR_NAN,
        TAG_EM_NAN,
        TAG_ESCALAR_NAN,
        TAG_NEWTON_FAIL,
        TAG_TVF,
        TAG_CONSTRAINT,
        TAG_BOUNDARY,
        N_TAGS
    };

    void mark(Tag t, int val) {
        if (t >= 0 && t < N_TAGS)
            local_flags_[t] |= val;
    }

    void flush(MPI_Comm comm = MPI_COMM_WORLD) {
        MPI_Allreduce(local_flags_, global_flags_, N_TAGS, MPI_INT,
                      MPI_LOR, comm);
    }

    bool any() const {
        for (int i = 0; i < N_TAGS; i++)
            if (global_flags_[i]) return true;
        return false;
    }

    bool any(Tag t) const {
        if (t >= 0 && t < N_TAGS)
            return global_flags_[t] != 0;
        return false;
    }

    void reset() {
        memset(local_flags_, 0, sizeof(local_flags_));
        memset(global_flags_, 0, sizeof(global_flags_));
    }

    static MpiErrorBatch& instance() {
        static MpiErrorBatch inst;
        return inst;
    }

    static int check_every() {
        static int n = -1;
        if (n < 0) {
            const char* env = std::getenv("AMSS_NAN_CHECK_EVERY");
            n = env ? std::atoi(env) : 8;
            if (n <= 0) n = 8;
        }
        return n;
    }

private:
    MpiErrorBatch() { reset(); }
    int local_flags_[N_TAGS];
    int global_flags_[N_TAGS];
};

#endif
