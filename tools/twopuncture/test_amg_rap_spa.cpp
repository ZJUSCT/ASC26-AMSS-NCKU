// Standalone CPU component: include the shim to inspect its private RAP paths.
// Build this file alone with C++14, -O2 -fno-fast-math -ffp-contract=off,
// and -iquote AMSS_NCKU_source, producing test_amg_rap_spa.
// Do NOT also compile/link minihypre.cpp into this test executable.
#include "minihypre.cpp"
#include <functional>
#include <numeric>
#ifdef _WIN32
extern "C" int _putenv(const char*);
#endif

namespace {
int checks = 0;
void require(bool okay, const char* message) {
    if (!okay) throw std::runtime_error(message);
}
void passed(const char* name, double error = 0.0) {
    ++checks;
    std::printf("AMG_RAP_SPA_CHECK case=%s error=%.17g status=PASS\n", name, error);
}
void env(const char* name, const char* value) {
#ifdef _WIN32
    require(_putenv((std::string(name)+"="+(value ? value : "")).c_str()) == 0, "cannot set environment");
#else
    require((value ? setenv(name,value,1) : unsetenv(name)) == 0, "cannot set environment");
#endif
}
void mode(const char* rap) {
    env("AMSS_TP_AMG_RAP",rap);
    env("AMSS_TP_AMG_BACKEND","cpu");
    env("AMSS_TP_AMG_SETUP_MODE","legacy");
    env("AMSS_TP_AMG_CPU_MODE","serial");
    env("AMSS_TP_AMG_COARSE","gs");
    env("AMSS_TP_AMG_CPU_FUSION","0");
    env("AMSS_TP_AMG_CPU_PROFILE","0");
    env("AMSS_TP_AMG_CPU_COLOR_POLICY","conservative");
    env("AMSS_TP_AMG_CYCLES","2");
    env("AMSS_TP_AMG_DEPTH","legacy");
}

using Row = std::vector<std::pair<int,double>>;
CSRMatrix csr(const std::vector<Row>& rows) {
    CSRMatrix result;
    result.n = static_cast<int>(rows.size());
    result.i.push_back(0);
    for (const Row& row : rows) {
        for (const auto& entry : row) { result.j.push_back(entry.first); result.a.push_back(entry.second); }
        result.i.push_back(static_cast<int>(result.j.size()));
    }
    return result;
}

std::vector<long double> dense(const CSRMatrix& matrix, int columns) {
    std::vector<long double> result(static_cast<size_t>(matrix.n)*columns,0.0L);
    for (int i=0;i<matrix.n;++i)
        for (int p=matrix.i[i];p<matrix.i[i+1];++p)
            result[static_cast<size_t>(i)*columns+matrix.j[p]] += matrix.a[p];
    return result;
}

// Independent two-step dense long-double multiplication, not the sparse
// R-A-P nested traversal used by either implementation under test.
std::vector<long double> reference(const CSRMatrix& R,const CSRMatrix& A,const CSRMatrix& P) {
    const int n=A.n,nc=R.n;
    const auto a=dense(A,n),p=dense(P,nc),r=dense(R,n);
    std::vector<long double> ap(static_cast<size_t>(n)*nc,0.0L),result(static_cast<size_t>(nc)*nc,0.0L);
    for(int i=0;i<n;++i) for(int c=0;c<nc;++c) for(int k=0;k<n;++k)
        ap[static_cast<size_t>(i)*nc+c] += a[static_cast<size_t>(i)*n+k]*p[static_cast<size_t>(k)*nc+c];
    for(int i=0;i<nc;++i) for(int c=0;c<nc;++c) for(int k=0;k<n;++k)
        result[static_cast<size_t>(i)*nc+c] += r[static_cast<size_t>(i)*n+k]*ap[static_cast<size_t>(k)*nc+c];
    return result;
}

void check_product(int n,int nc,bool dense_rows) {
    std::vector<Row> a(n),p(n);
    for(int i=0;i<n;++i) {
        a[i].emplace_back(i,4.0+0.003*i);
        const int span=dense_rows ? n : std::min(n,7);
        for(int k=0;k<span;++k) {
            const int col=(i+11*k+1)%n;
            if(col!=i) a[i].emplace_back(col,(k%2 ? -0.03 : 0.07)/(k+1));
        }
        for(int k=0;k<std::min(nc,4);++k)
            p[i].emplace_back((i*3+k*11)%nc,0.1+0.05*k);
    }
    const CSRMatrix A=csr(a),P=csr(p);
    CSRMatrix R,old,spa;
    build_restriction(P,R);
    // build_restriction infers coarse dimension from the greatest P column.
    require(R.n==nc,"fixture does not cover every coarse column");
    compute_rap(R,A,P,old,true); compute_rap_spa(R,A,P,spa,true);
    require(old.i==spa.i && old.j==spa.j,"SPA changed structural pattern or column order");
    const auto wanted=reference(R,A,P),got=dense(spa,nc);
    double max_error=0.0,max_difference=0.0;
    for(size_t k=0;k<wanted.size();++k) {
        const double error=static_cast<double>(std::abs(got[k]-wanted[k]));
        require(error <= 2e-13*(1.0+std::abs(wanted[k])),"SPA disagrees with long-double dense RAP");
        max_error=std::max(max_error,error);
    }
    for(size_t k=0;k<old.a.size();++k) max_difference=std::max(max_difference,std::abs(old.a[k]-spa.a[k]));
    std::printf("AMG_RAP_SPA_PRODUCT n=%d nc=%d nnz=%s dense=%d old_spa_max_abs=%.17g oracle_max_abs=%.17g\n",
                n,nc,std::to_string(spa.a.size()).c_str(),static_cast<int>(dense_rows),max_difference,max_error);
    passed("dense_oracle_and_legacy_pattern",max_error);
}

void zeros_and_roundoff() {
    CSRMatrix A=csr({{{0,1.0},{1,-1.0},{2,1e-280}}, {}, {}});
    CSRMatrix R=csr({{{0,1.0}}, {}}),P=csr({{{0,1.0}},{{0,1.0}},{{1,1.0}}}),old,spa;
    compute_rap(R,A,P,old,true); compute_rap_spa(R,A,P,spa,true);
    require(old.i==spa.i && old.j==spa.j && spa.i==std::vector<int>({0,2,2}),"empty row/explicit zero pattern changed");
    require(spa.a[0]==0.0 && spa.a[1]==1e-280,"SPA dropped a zero or tiny entry");
    passed("zero_and_tiny_entries_retained");
    // The change of summation order is an explicit documented limitation.
    // Do not hide it by requiring bitwise equality on every matrix.
    A=csr({{{0,1e16},{1,-1e16},{2,1.0}}, {}, {}});
    R=csr({{{0,1.0}}}); P=csr({{{0,1.0}},{{0,1.0}},{{0,1.0}}});
    compute_rap(R,A,P,old,true); compute_rap_spa(R,A,P,spa,true);
    require(old.a[0]==0.0 && spa.a[0]==1.0,"roundoff-order fixture lost intended sensitivity");
    passed("documented_accumulation_order_difference",std::abs(old.a[0]-spa.a[0]));
    A.a[0]=std::numeric_limits<double>::infinity();
    bool rejected=false;
    try { compute_rap_spa(R,A,P,spa,true); } catch(const std::invalid_argument&) { rejected=true; }
    require(rejected,"SPA accepted nonfinite refresh product");
    passed("nonfinite_product_rejected");
}

CSRMatrix line_matrix(int n) {
    std::vector<Row> rows(n);
    for(int i=0;i<n;++i) {
        if(i) rows[i].emplace_back(i-1,-0.9);
        rows[i].emplace_back(i,4.0+0.001*i);
        if(i+1<n) rows[i].emplace_back(i+1,-1.1);
    }
    return csr(rows);
}

struct Solver {
    HYPRE_Solver handle=nullptr;
    Solver() { HYPRE_BoomerAMGCreate(&handle); HYPRE_BoomerAMGSetNumSweeps(handle,2); }
    ~Solver() { HYPRE_BoomerAMGDestroy(handle); }
    BoomerAMGData* data() { return static_cast<BoomerAMGData*>(handle); }
};

void lifecycle() {
    auto A=line_matrix(129);
    mode(nullptr);
    Solver original;
    amg_setup(original.data(),A);
    require(!original.data()->rap_spa,"default RAP stopped being sort");
    mode("spa");
    Solver candidate;
    amg_setup(candidate.data(),A);
    require(candidate.data()->rap_spa && candidate.data()->setup_done,"SPA setup not selected");
    std::vector<double> rhs(A.n),a(A.n),b(A.n),sum(A.n),ma(A.n),mb(A.n),ms(A.n);
    for(int i=0;i<A.n;++i) { rhs[i]=std::sin(0.2*i); a[i]=std::sin(0.17*i)+0.1; b[i]=std::cos(0.11*i); sum[i]=1.25*a[i]-0.75*b[i]; }
    cpu_apply<false>(original.data(),rhs.data(),ma.data());
    cpu_apply<false>(candidate.data(),rhs.data(),mb.data());
    double max_error=0.0;
    for(int i=0;i<A.n;++i) max_error=std::max(max_error,std::abs(ma[i]-mb[i]));
    require(max_error<2e-12,"SPA changed component preconditioner excessively");
    passed("setup_apply_default_and_spa",max_error);
    for(double& value:A.a) value*=1.125;
    amg_refresh(candidate.data(),&A);
    require(candidate.data()->setup_done && candidate.data()->numeric_refreshes==1,"SPA numeric refresh did not finish");
    cpu_apply<false>(candidate.data(),a.data(),ma.data());
    cpu_apply<false>(candidate.data(),b.data(),mb.data());
    cpu_apply<false>(candidate.data(),sum.data(),ms.data());
    max_error=0.0;
    for(int i=0;i<A.n;++i) max_error=std::max(max_error,std::abs(ms[i]-(1.25*ma[i]-0.75*mb[i])));
    require(max_error<2e-12,"SPA refresh broke fixed-map linearity");
    passed("refresh_fixed_map_linearity",max_error);
    mode("sort");
    bool rejected=false;
    try { amg_refresh(candidate.data(),&A); } catch(const std::invalid_argument&) { rejected=true; }
    require(rejected && !candidate.data()->setup_done,"refresh accepted changed mode or kept ready");
    passed("refresh_mode_change_invalidates");
    mode("invalid"); rejected=false;
    try { amg_setup(candidate.data(),A); } catch(const std::invalid_argument&) { rejected=true; }
    require(rejected && !candidate.data()->setup_done,"setup accepted invalid RAP mode");
    passed("invalid_setup_mode");
    mode("spa"); amg_setup(candidate.data(),A);
    env("AMSS_TP_AMG_RAP","invalid"); rejected=false;
    try { amg_refresh(candidate.data(),&A); } catch(const std::invalid_argument&) { rejected=true; }
    require(rejected && !candidate.data()->setup_done,"refresh accepted invalid RAP mode");
    passed("invalid_refresh_mode");
    mode("spa"); env("AMSS_TP_AMG_BACKEND","cuda"); rejected=false;
    try { amg_setup(candidate.data(),A); }
    catch(const std::invalid_argument& error) { rejected=std::string(error.what()).find("AMSS_TP_AMG_RAP")!=std::string::npos; }
    require(rejected && !candidate.data()->setup_done,"SPA did not reject CUDA before setup");
    passed("cuda_spa_rejected_without_gpu");
    mode("sort");
}

void column_sort() {
    for(int n : {0,1,2,31,32,33,129,513}) {
        std::vector<int> columns,scratch;
        for(int i=0;i<n;++i) columns.push_back((i*104729)^0x31234567);
        std::reverse(columns.begin(),columns.end());
        const auto original=columns;
        auto wanted=original; std::sort(wanted.begin(),wanted.end());
        sort_spa_columns(columns,scratch);
        require(columns==wanted,"SPA radix column order incorrect");
    }
    passed("radix_and_small_row_column_sort");
}

void bounded_depth() {
    // This case reaches <=512 before level 5. The opt-in must retain all six
    // legacy levels; it must not simply stop at the first <=512 matrix.
    mode("sort"); env("AMSS_TP_AMG_COARSE","lu");
    const CSRMatrix small=line_matrix(2049);
    Solver original;
    amg_setup(original.data(),small);
    require(!original.data()->bounded_lu_depth && original.data()->levels.size()==6,
            "legacy depth fixture did not form six levels");
    env("AMSS_TP_AMG_DEPTH","bounded_lu");
    Solver bounded;
    amg_setup(bounded.data(),small);
    require(bounded.data()->levels.size()==original.data()->levels.size(),"bounded depth shortened legacy hierarchy");
    for(size_t lv=0;lv<original.data()->levels.size();++lv) {
        const AMGLevel& a=original.data()->levels[lv];
        const AMGLevel& b=bounded.data()->levels[lv];
        require(a.A.i==b.A.i && a.A.j==b.A.j && a.A.a==b.A.a &&
                a.P.i==b.P.i && a.P.j==b.P.j && a.P.a==b.P.a &&
                a.R.i==b.R.i && a.R.j==b.R.j && a.R.a==b.R.a,
                "bounded depth changed a previously valid hierarchy");
    }
    passed("bounded_depth_preserves_legacy_hierarchy_bitwise");

    // A line hierarchy halves n after the first pass: these sizes put the
    // sixth level exactly at 512 and 513 respectively.
    const auto uniform_line = [](int n) {
        auto matrix=line_matrix(n);
        for(int i=0;i<n;++i) for(int p=matrix.i[i];p<matrix.i[i+1];++p)
            matrix.a[p]=matrix.j[p]==i ? 4.0 : -1.0;
        return matrix;
    };
    const CSRMatrix at_limit=uniform_line(16385),above_limit=uniform_line(16417);
    amg_setup(bounded.data(),at_limit);
    require(bounded.data()->levels.size()==6 && bounded.data()->levels.back().A.n==512 &&
            bounded.data()->coarse_lu && bounded.data()->coarse_lu->ready(),
            "bounded depth did not accept the exact 512-row boundary");
    passed("bounded_depth_exact_512_no_extension");
    env("AMSS_TP_AMG_DEPTH","legacy");
    bool rejected=false;
    try { amg_setup(original.data(),above_limit); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected && !original.data()->setup_done && original.data()->levels.size()==6 &&
            original.data()->levels.back().A.n==513,"legacy 513-row LU boundary did not fail");
    passed("legacy_depth_513_rejected");
    env("AMSS_TP_AMG_DEPTH","bounded_lu");
    amg_setup(bounded.data(),above_limit);
    require(bounded.data()->levels.size()==7 && bounded.data()->levels.size()<=32 &&
            bounded.data()->levels.back().A.n<=512 && bounded.data()->coarse_lu &&
            bounded.data()->coarse_lu->ready(),"bounded depth did not extend 513-row bottom");
    passed("bounded_depth_extends_513_bottom");
    auto refreshed=above_limit;
    for(double& value:refreshed.a) value*=1.125;
    amg_refresh(bounded.data(),&refreshed);
    require(bounded.data()->setup_done && bounded.data()->levels.size()==7,
            "refresh changed bounded hierarchy depth");
    passed("bounded_depth_refresh_preserves_levels");
    env("AMSS_TP_AMG_DEPTH","legacy"); rejected=false;
    try { amg_refresh(bounded.data(),&refreshed); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected && !bounded.data()->setup_done,"refresh accepted a changed depth policy");
    passed("bounded_depth_refresh_policy_change_rejected");

    // No strong connections: insufficient coarsening must stay a failure,
    // rather than silently switching to GS or raising the dense LU cap.
    std::vector<Row> diagonal_rows(513);
    for(int i=0;i<513;++i) diagonal_rows[i].emplace_back(i,2.0);
    const CSRMatrix stalled=csr(diagonal_rows);
    env("AMSS_TP_AMG_DEPTH","bounded_lu"); rejected=false;
    try { amg_setup(bounded.data(),stalled); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected && !bounded.data()->setup_done && bounded.data()->levels.size()==1,
            "bounded depth accepted insufficient coarsening");
    passed("bounded_depth_insufficient_coarsening_rejected");
    for(const char* invalid : {"invalid","32",""}) {
        env("AMSS_TP_AMG_DEPTH",invalid); rejected=false;
        try { amg_setup(bounded.data(),small); }
        catch(const std::invalid_argument&) { rejected=true; }
        // On Windows _putenv(NAME=) removes the entry; empty-value validation
        // is covered on POSIX where setenv preserves an explicitly empty value.
#ifdef _WIN32
        if (!*invalid) continue;
#endif
        require(rejected && !bounded.data()->setup_done,"invalid depth option was accepted");
    }
    passed("bounded_depth_invalid_option_rejected");
    mode("sort"); env("AMSS_TP_AMG_DEPTH","bounded_lu"); rejected=false;
    try { amg_setup(bounded.data(),small); }
    catch(const std::invalid_argument& error) { rejected=std::string(error.what()).find("AMSS_TP_AMG_DEPTH")!=std::string::npos; }
    require(rejected && !bounded.data()->setup_done,"bounded depth accepted GS coarse solve");
    passed("bounded_depth_requires_lu");
    env("AMSS_TP_AMG_COARSE","lu"); env("AMSS_TP_AMG_BACKEND","cuda"); rejected=false;
    try { amg_setup(bounded.data(),small); }
    catch(const std::invalid_argument& error) { rejected=std::string(error.what()).find("AMSS_TP_AMG_DEPTH")!=std::string::npos; }
    require(rejected && !bounded.data()->setup_done,"bounded depth accepted CUDA backend");
    passed("bounded_depth_requires_cpu");
    mode("sort");
}

void four_cycles() {
    mode("spa");
    env("AMSS_TP_AMG_COARSE","lu");
    env("AMSS_TP_AMG_CPU_FUSION","1");
    env("AMSS_TP_AMG_CYCLES","4");
    auto A=line_matrix(257);
    for(int i=0;i<A.n;++i) for(int p=A.i[i];p<A.i[i+1];++p)
        if(A.j[p]==i) A.a[p]=2.1;
    Solver solver;
    amg_setup(solver.data(),A);
    require(solver.data()->cpu_cycles==4 && solver.data()->setup_done,"four cycles not selected");
    std::vector<double> a(A.n),b(A.n),sum(A.n),ma(A.n,23.0),mb(A.n),ms(A.n),repeat(A.n,-71.0),zero(A.n,0.0);
    for(int i=0;i<A.n;++i) {
        a[i]=std::sin(0.17*i)+0.1; b[i]=std::cos(0.11*i);
        sum[i]=1.25*a[i]-0.75*b[i];
    }
    cpu_apply<true>(solver.data(),a.data(),ma.data());
    require(solver.data()->cpu_apply_profile.calls==1 && solver.data()->cpu_initial_zero_profile.calls==1,
            "four-cycle apply did not have exactly one initial zero");
    for(size_t lv=0;lv<solver.data()->levels.size();++lv)
        for(int phase=0;phase<PHASE_COUNT;++phase) {
            const bool expected=solver.data()->levels[lv].is_coarsest ? phase==COARSE : phase!=COARSE;
            require(solver.data()->cpu_level_profile[lv][phase].calls==(expected ? 4u : 0u),
                    "four-cycle phase count does not equal four at every level");
        }
    passed("four_cycles_exact_phase_counts");
    cpu_apply<false>(solver.data(),a.data(),repeat.data());
    require(ma==repeat,"four-cycle apply depended on caller initial guess");
    passed("four_cycles_zero_initial_guess");
    cpu_apply<false>(solver.data(),zero.data(),repeat.data());
    require(repeat==zero,"four-cycle zero RHS did not produce exact zero");
    passed("four_cycles_zero_rhs");
    cpu_apply<false>(solver.data(),b.data(),mb.data());
    cpu_apply<false>(solver.data(),sum.data(),ms.data());
    double max_error=0.0;
    for(int i=0;i<A.n;++i) {
        const double wanted=1.25*ma[i]-0.75*mb[i];
        const double error=std::abs(ms[i]-wanted);
        require(error<2e-12*(1.0+std::abs(wanted)),"four cycles broke fixed-map linearity");
        max_error=std::max(max_error,error);
    }
    passed("four_cycles_fixed_map_linearity",max_error);
    env("AMSS_TP_AMG_CYCLES","1");
    cpu_apply<false>(solver.data(),a.data(),repeat.data());
    require(ma==repeat && solver.data()->cpu_cycles==4,"cycle count changed between applies without setup");
    passed("four_cycles_captured_at_setup");

    mode("sort"); env("AMSS_TP_AMG_CYCLES",nullptr);
    amg_setup(solver.data(),A);
    require(solver.data()->cpu_cycles==2,"default cycle count is no longer two");
    passed("cycles_default_two");
    for(const char* invalid : {"0","3","04","4x","-1",""}) {
        env("AMSS_TP_AMG_CYCLES",invalid);
        bool rejected=false;
        try { amg_setup(solver.data(),A); }
        catch(const std::invalid_argument&) { rejected=true; }
#ifdef _WIN32
        if (!*invalid) continue;
#endif
        require(rejected && !solver.data()->setup_done,"invalid cycle count accepted or kept ready");
    }
    passed("cycles_invalid_option_rejected");
    mode("sort"); env("AMSS_TP_AMG_CYCLES","4"); env("AMSS_TP_AMG_BACKEND","cuda");
    bool rejected=false;
    try { amg_setup(solver.data(),A); }
    catch(const std::invalid_argument& error) { rejected=std::string(error.what()).find("AMSS_TP_AMG_CYCLES")!=std::string::npos; }
    require(rejected && !solver.data()->setup_done,"CUDA four cycles not rejected before GPU initialization");
    passed("cuda_four_cycles_rejected_without_gpu");
    mode("sort");
}
} // namespace

int main() {
    try {
        column_sort();
        check_product(7,3,false); check_product(19,8,false);
        check_product(41,20,false); check_product(129,65,true);
        zeros_and_roundoff(); lifecycle(); bounded_depth(); four_cycles();
        std::printf("AMG_RAP_SPA_PASS checks=%d drop_tolerance=0 bitwise_equivalence=0\n",checks);
        return 0;
    } catch(const std::exception& error) {
        std::fprintf(stderr,"AMG_RAP_SPA_FAIL %s\n",error.what()); return 1;
    }
}
