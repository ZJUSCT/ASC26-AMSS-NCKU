// Standalone CPU component checks; no initial-data or evolution solve.
/* g++ -std=c++14 -O2 -fopenmp -I AMSS_NCKU_source \
     tools/twopuncture/test_amg_refresh.cpp AMSS_NCKU_source/minihypre.cpp \
     AMSS_NCKU_source/MiniAMGPreconditioner.cpp -o test_amg_refresh */
// ./test_amg_refresh [--serial]  (--serial also works without OpenMP)
#include "MiniAMGPreconditioner.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#include <io.h>
#if defined(__MINGW32__) && defined(__STRICT_ANSI__)
extern "C" int _putenv(const char*);
extern "C" int _fileno(FILE*);
#endif
#define TP_DUP _dup
#define TP_DUP2 _dup2
#define TP_CLOSE _close
#define TP_FILENO _fileno
#else
#include <unistd.h>
#define TP_DUP dup
#define TP_DUP2 dup2
#define TP_CLOSE close
#define TP_FILENO fileno
#endif

namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void checked(int status) { require(status == 0, "HYPRE API failure"); }
void env(const char* key, const char* value) {
#ifdef _WIN32
    require(_putenv((std::string(key)+"="+value).c_str()) == 0, "cannot set environment");
#else
    require(setenv(key,value,1) == 0, "cannot set environment");
#endif
}
void unset(const char* key) {
#ifdef _WIN32
    require(_putenv((std::string(key)+"=").c_str())==0,"cannot clear environment");
#else
    require(unsetenv(key)==0,"cannot clear environment");
#endif
}
void mode(int cycles, const char* coarse="gs", int count=1,
          const char* policy="conservative", bool parallel=false) {
    env("AMSS_TP_AMG_BACKEND","cpu");
    env("AMSS_TP_AMG_CPU_MODE",parallel ? "multicolor" : "serial");
    env("AMSS_TP_AMG_SETUP_MODE",parallel ? "omp" : "legacy");
    env("AMSS_TP_AMG_COARSE",coarse);
    env("AMSS_TP_AMG_CPU_FUSION","0"); env("AMSS_TP_AMG_CPU_PROFILE","0");
    env("AMSS_TP_AMG_CYCLES",cycles==1 ? "1" : "2");
    env("AMSS_TP_AMG_CPU_COLOR_POLICY",policy);
#ifdef _OPENMP
    omp_set_dynamic(0); omp_set_num_threads(count);
    int actual=0;
#pragma omp parallel
    {
#pragma omp single
        actual=omp_get_num_threads();
    }
    require(actual==count,"OpenMP did not honor thread count");
#else
    require(count==1 && !parallel,"OpenMP checks require -fopenmp");
#endif
}
template<class F> void rejects(F work, const char* message) {
    bool rejected=false;
    try { work(); } catch(const std::exception&) { rejected=true; }
    require(rejected,message);
}
template<class F> void rejects_option(F work, const char* key) {
    bool rejected=false;
    try {work();} catch(const std::invalid_argument& e) {rejected=std::string(e.what()).find(key)!=std::string::npos;}
    require(rejected,"wrong rejection reason for option");
}
class Capture {
    FILE* file_; int saved_;
public:
    Capture() : file_(std::tmpfile()), saved_(-1) {
        require(file_!=nullptr,"cannot create capture file"); std::fflush(stdout);
        saved_=TP_DUP(TP_FILENO(stdout));
        require(saved_>=0 && TP_DUP2(TP_FILENO(file_),TP_FILENO(stdout))>=0,"cannot capture stdout");
    }
    ~Capture() {
        if(saved_>=0) {std::fflush(stdout); TP_DUP2(saved_,TP_FILENO(stdout)); TP_CLOSE(saved_);}
        std::fclose(file_);
    }
    std::string finish() {
        std::fflush(stdout); TP_DUP2(saved_,TP_FILENO(stdout)); TP_CLOSE(saved_); saved_=-1;
        std::rewind(file_); std::string out; char buffer[4096];
        while(size_t n=std::fread(buffer,1,sizeof(buffer),file_)) out.append(buffer,n);
        require(!std::ferror(file_),"cannot read capture"); std::cout<<out; return out;
    }
};
struct Matrix {
    int n;
    std::vector<std::vector<int>> cols;
    std::vector<std::vector<double>> vals;
    std::vector<int> counts;
    std::vector<int*> cp;
    std::vector<double*> vp;
    void pointers() {
        counts.resize(n); cp.resize(n); vp.resize(n);
        for(int r=0;r<n;++r) {counts[r]=int(cols[r].size()); cp[r]=cols[r].data(); vp[r]=vals[r].data();}
    }
};
Matrix band(int n,int reach=3) {
    Matrix a; a.n=n; a.cols.resize(n); a.vals.resize(n);
    for(int r=0;r<n;++r) {
        double magnitude=0;
        for(int c=std::max(0,r-reach);c<=std::min(n-1,r+reach);++c) if(c!=r) {
            a.cols[r].push_back(c); a.vals[r].push_back(c<r ? -0.13 : -0.19);
            magnitude+=std::abs(a.vals[r].back());
        }
        a.cols[r].push_back(r); a.vals[r].push_back(2.0+magnitude+0.01*(r%7));
    }
    return a;
}
void setup(MiniAMGPreconditioner& p,Matrix& a) {
    a.pointers(); p.setup(a.n,a.counts.data(),a.cp.data(),a.vp.data());
}
void refresh(MiniAMGPreconditioner& p,Matrix& a) {
    a.pointers(); p.refresh(a.n,a.counts.data(),a.cp.data(),a.vp.data());
}
std::vector<double> signal(int n,double phase) {
    std::vector<double> v(n); for(int i=0;i<n;++i) v[i]=std::sin(.071*i+phase)+.1*std::cos(.31*i); return v;
}
double norm(const std::vector<double>& v) {
    double n=0; for(double x:v) {require(std::isfinite(x),"nonfinite vector"); n=std::max(n,std::abs(x));} return n;
}
double error(const std::vector<double>& a,const std::vector<double>& b) {
    require(a.size()==b.size(),"size mismatch"); double e=0;
    for(size_t i=0;i<a.size();++i) e=std::max(e,std::abs(a[i]-b[i]));
    return e;
}
void bits(const std::vector<double>& a,const std::vector<double>& b) {
    require(a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size()*sizeof(double))==0,"fixed-map bits changed");
}
std::vector<double> apply(MiniAMGPreconditioner& p,const std::vector<double>& b) {
    std::vector<double> x(b.size(),std::numeric_limits<double>::quiet_NaN()); p.apply(b.data(),x.data()); norm(x); return x;
}
std::vector<double> multiply(const Matrix& a,const std::vector<double>& x) {
    std::vector<double> out(a.n);
    for(int r=0;r<a.n;++r) {long double sum=0; for(size_t k=0;k<a.cols[r].size();++k) sum+=(long double)a.vals[r][k]*x[a.cols[r][k]]; out[r]=double(sum);}
    return out;
}
void fixed_map(MiniAMGPreconditioner& p,int n) {
    const auto f=signal(n,.2),g=signal(n,-.7),af=apply(p,f),ag=apply(p,g);
    for(int r=0;r<3;++r) {bits(apply(p,f),af); require(norm(apply(p,std::vector<double>(n,0)))==0,"zero guess/RHS failed"); bits(apply(p,g),ag);}
    std::vector<double> b(n),expected(n);
    for(int i=0;i<n;++i) {b[i]=1.7*f[i]-.4*g[i]; expected[i]=1.7*af[i]-.4*ag[i];}
    require(error(apply(p,b),expected)<=5e-13*(1+norm(expected)),"fixed cycle preconditioner is not linear");
}
void known_solution(MiniAMGPreconditioner& p,const Matrix& a) {
    const auto expected=signal(a.n,.4),b=multiply(a,expected); std::vector<double> x(a.n,0);
    for(int k=0;k<40;++k) {
        auto r=multiply(a,x); for(int i=0;i<a.n;++i) r[i]=b[i]-r[i];
        if(norm(r)<2e-13*(1+norm(b))) break;
        auto dx=apply(p,r); for(int i=0;i<a.n;++i) x[i]+=dx[i];
    }
    require(error(multiply(a,x),b)<3e-12*(1+norm(b)) && error(x,expected)<3e-12*(1+norm(expected)),"independent known solution failed");
}
void cycles_and_refresh(bool parallel) {
    auto a=band(parallel ? 10001 : 127), changed=a;
    for(int r=0;r<changed.n;++r) for(size_t k=0;k<changed.cols[r].size();++k)
        if(changed.cols[r][k]==r) changed.vals[r][k]+=.3;
        else changed.vals[r][k]*=(changed.cols[r][k]%3 ? .8 : 1.35);
    std::vector<double> one_cycle;
    for(const char* coarse:{"gs","lu"}) for(int cycles:{1,2}) {
        mode(cycles,coarse,parallel ? 4 : 1,"conservative",parallel);
        MiniAMGPreconditioner p;
        std::string log;
        {Capture capture; setup(p,a); log=capture.finish();}
        require(log.find("MINIAMG_CYCLE_OPTIONS cycles="+std::to_string(cycles)+" zero_guess=1 backend=cpu")!=std::string::npos,"actual cycle marker missing");
        if(parallel) {
            const auto begin=log.find("MINIAMG_LEVEL level=0 ");
            require(begin!=std::string::npos && log.substr(begin,log.find('\n',begin)-begin).find("smoother=multicolor")!=std::string::npos,
                    "refresh parallel fixture did not activate multicolor");
        }
        const auto f=signal(a.n,.2),initial=apply(p,f);
        if(std::strcmp(coarse,"gs")==0) {
            if(cycles==1) one_cycle=initial;
            else require(error(initial,one_cycle)>1e-14,"cycle fixture did not distinguish 1 from 2");
        }
        fixed_map(p,a.n); known_solution(p,a);
        // Fixed P/R imply A_l -> 2*A_l on EVERY level and M(2A)b=M(A)b/2.
        // Unlike an outer residual solve, this catches a stale coarse RAP/LU.
        Matrix scaled=a;
        for(auto& row:scaled.vals) for(double& value:row) value*=2;
        refresh(p,scaled);
        auto half=initial; for(double& value:half) value*=.5;
        bits(apply(p,f),half);
        refresh(p,a); bits(apply(p,f),initial);
        const double setup_time=p.setup_seconds(),apply_time=p.apply_seconds(); const long calls=p.apply_count();
        const long refreshes=p.refresh_count();
        {Capture capture; refresh(p,changed); log=capture.finish();}
        require(log.find("transfers_reused=1 recoarsened=0")!=std::string::npos,"refresh did not confirm fixed transfers");
        require(p.setup_seconds()==setup_time && p.apply_seconds()==apply_time && p.apply_count()==calls && p.refresh_count()==refreshes+1,"refresh reset cumulative counters");
        require(error(apply(p,f),initial)>1e-12,"refresh fixture did not change the map");
        if(parallel) {
            const auto reference=apply(p,f);
            for(int count:{1,2,4}) {
                mode(cycles,coarse,count,"conservative",true);
                bits(apply(p,f),reference);
            }
        }
        fixed_map(p,a.n); known_solution(p,changed);
        refresh(p,a); bits(apply(p,f),initial); require(p.refresh_count()==refreshes+2,"refresh count incorrect");
        fixed_map(p,a.n);
        std::cout<<"AMG_REFRESH_CASE pass=1 cycles="<<cycles<<" coarse="<<coarse<<" parallel="<<parallel<<" restore_bitwise=1 scaled_mapping_bitwise=1 zero_rhs=1 linearity=1 known_solution=1 counters_preserved=1\n";
    }
}
struct RawMatrix {
    HYPRE_IJMatrix ij=nullptr; HYPRE_ParCSRMatrix par=nullptr;
    explicit RawMatrix(Matrix& a) {
        a.pointers(); checked(HYPRE_IJMatrixCreate(AMSS_MINIHYPRE_COMM_SELF,0,a.n-1,0,a.n-1,&ij));
        checked(HYPRE_IJMatrixInitialize(ij));
        for(int r=0;r<a.n;++r) checked(HYPRE_IJMatrixSetValues(ij,1,&a.counts[r],&r,a.cp[r],a.vp[r]));
        checked(HYPRE_IJMatrixAssemble(ij)); checked(HYPRE_IJMatrixGetObject(ij,&par));
    }
    ~RawMatrix(){if(ij) HYPRE_IJMatrixDestroy(ij);}
};
void invalid_refresh_and_options() {
    mode(2); auto a=band(127); const auto rhs=signal(a.n,.2);
    unset("AMSS_TP_AMG_CYCLES"); unset("AMSS_TP_AMG_CPU_COLOR_POLICY");
    {
        MiniAMGPreconditioner defaults; Capture capture; setup(defaults,a); const auto log=capture.finish();
        require(log.find("MINIAMG_CYCLE_OPTIONS cycles=2 ")!=std::string::npos &&
                log.find("MINIAMG_CPU_COLOR_POLICY policy=conservative ")!=std::string::npos,"default cycle/policy changed");
    }
    for(int bad=0;bad<4;++bad) {
        Matrix invalid=a;
        if(bad==0) invalid.vals[0][0]=std::numeric_limits<double>::quiet_NaN();
        if(bad==1) {invalid.cols[0].erase(invalid.cols[0].begin()); invalid.vals[0].erase(invalid.vals[0].begin());}
        if(bad==2) invalid=band(126);
        if(bad==3) for(auto& row:invalid.vals) for(double& v:row) v=std::numeric_limits<double>::max();
        MiniAMGPreconditioner p; setup(p,a); apply(p,rhs);
        const double old_setup=p.setup_seconds(); const long old_calls=p.apply_count();
        rejects([&]{refresh(p,invalid);},"invalid wrapper refresh accepted");
        require(!p.ready() && p.setup_seconds()==old_setup && p.apply_count()==old_calls && p.refresh_count()==1,"wrapper failure kept stale ready state or lost counters");
        rejects([&]{apply(p,rhs);},"failed wrapper still applies old matrix");
        setup(p,a); known_solution(p,a);
        RawMatrix original(a), bad_matrix(invalid); HYPRE_Solver raw=nullptr;
        checked(HYPRE_BoomerAMGCreate(&raw)); checked(HYPRE_BoomerAMGSetup(raw,original.par,nullptr,nullptr));
        rejects([&]{AMSS_MiniAMGRefresh(raw,bad_matrix.par);},"invalid local API refresh accepted");
        rejects([&]{HYPRE_BoomerAMGSolve(raw,original.par,nullptr,nullptr);},"failed local API retained ready hierarchy");
        checked(HYPRE_BoomerAMGSetup(raw,original.par,nullptr,nullptr)); checked(HYPRE_BoomerAMGDestroy(raw));
    }
    for(const char* key:{"AMSS_TP_AMG_CYCLES","AMSS_TP_AMG_CPU_COLOR_POLICY"}) {
        for(const char* value:{"0","3","invalid"}) {mode(2); env(key,value); MiniAMGPreconditioner p; rejects_option([&]{setup(p,a);},key); require(!p.ready(),"failed setup ready");}
        mode(2); env("AMSS_TP_AMG_BACKEND","cuda"); env(key,std::strcmp(key,"AMSS_TP_AMG_CYCLES")==0 ? "1" : "wide");
        MiniAMGPreconditioner p; rejects_option([&]{setup(p,a);},key);
    }
    mode(2); std::cout<<"AMG_REFRESH_INVALID pass=1 nonfinite=1 pattern=1 dimension=1 overflow=1 invalidates=1 strict_options=1\n";
}
void color_policy() {
    // Four-color, seven-entry band: ~11372 nnz/color meets only wide's8192.
    auto a=band(6500); const auto rhs=signal(a.n,.2);
    for(const char* policy:{"conservative","wide"}) {
        std::vector<double> reference;
        for(int count:{1,2,4}) {
            mode(2,"gs",count,policy,true); MiniAMGPreconditioner p; std::string log;
            {Capture capture; setup(p,a); log=capture.finish();}
            require(log.find(std::string("MINIAMG_CPU_COLOR_POLICY policy=")+policy)!=std::string::npos,"actual color policy missing");
            const auto start=log.find("MINIAMG_LEVEL level=0 "); require(start!=std::string::npos,"missing finest level");
            const auto finest=log.substr(start,log.find('\n',start)-start);
            const char* smoother=std::strcmp(policy,"wide")==0 ? "smoother=multicolor" : "smoother=lexicographic_gs";
            require(finest.find(smoother)!=std::string::npos,"color-policy fixture failed to select expected smoother");
            const auto result=apply(p,rhs); if(reference.empty()) reference=result; else bits(result,reference);
            fixed_map(p,a.n); known_solution(p,a);
        }
    }
    std::cout<<"AMG_COLOR_POLICY pass=1 wide_active=1 conservative_serial=1 threads=1,2,4 same_policy_bitwise=1 known_solution=1\n";
}
}
int main(int argc,char** argv) {
    try {
        const bool serial=argc==2 && std::strcmp(argv[1],"--serial")==0;
        require(argc==1||serial,"usage: test_amg_refresh [--serial]");
        cycles_and_refresh(false); invalid_refresh_and_options();
        if(!serial) {cycles_and_refresh(true); color_policy();}
        std::cout<<"AMG_REFRESH_COMPONENT pass=1 serial_only="<<serial<<" full_initial_oracle=required\n";
    } catch(const std::exception& e) {std::cerr<<"AMG_REFRESH_COMPONENT pass=0 error="<<e.what()<<'\n'; return 1;}
}
