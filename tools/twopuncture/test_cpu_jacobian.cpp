// Link with the same production objects/flags, excluding the driver main.
// The oracle is TwoPunctures::J_times_dv with AMSS_TP_CPU_JDV_CACHE=0: its
// original point-operator branch is untouched. No CUDA or MPI execution.
#include "TwoPunctures.h"
#include "CpuJacobianCache.h"
#ifdef _WIN32
extern "C" int _putenv(const char*);
#endif
#include "TpSolverOptions.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(AMSS_ENABLE_CPU_JDV_CACHE) || !defined(AMSS_ENABLE_MINIHYPRE)
#error "CPU Jacobian component requires the cache and MiniAMG production macros"
#endif

namespace {
using Parameters=CpuJacobianCache::Parameters;
constexpr double scaled_limit=2e-12;
int checks=0;
void require(bool okay,const char* message) { if(!okay) throw std::runtime_error(message); }
void pass(const char* name) { ++checks; std::printf("CPU_JACOBIAN_CHECK case=%s status=PASS\n",name); }
void env(const char* name,const char* value) { amss_tp::set_environment(name,value); }
template<class Function> void rejected(Function function,const char* label) {
    bool failed=false;
    try { function(); } catch(const std::invalid_argument&) { failed=true; } catch(const std::logic_error&) { failed=true; }
    require(failed,label); pass(label);
}
struct Shape { int a,b,p; int n() const {return a*b*p;} };
struct Fields {
    std::vector<std::vector<double>> x;
    TwoPunctures::derivs d;
    explicit Fields(int n):x(10,std::vector<double>(n,0.0)) {
        d={x[0].data(),x[1].data(),x[2].data(),x[3].data(),x[4].data(),x[5].data(),x[6].data(),x[7].data(),x[8].data(),x[9].data()};
    }
    CpuJacobianCache::Fields view() const {
        return {d.d0,d.d1,d.d2,d.d3,d.d11,d.d12,d.d13,d.d22,d.d23,d.d33};
    }
    Fields(const Fields&)=delete;
    Fields& operator=(const Fields&)=delete;
};
Parameters parameters() {
    Parameters p; p.b=1.5;p.mass_plus=.55;p.mass_minus=.45;
    const double pp[]={.12,-.07,.05},pm[]={-.09,.04,.06},sp[]={.03,.08,-.04},sm[]={-.02,.05,.07};
    for(int k=0;k<3;++k) {p.momentum_plus[k]=pp[k];p.momentum_minus[k]=pm[k];p.spin_plus[k]=sp[k];p.spin_minus[k]=sm[k];}
    return p;
}
std::unique_ptr<TwoPunctures> solver(Shape s,const Parameters& p,bool cache) {
    env("AMSS_TP_CPU_JDV_CACHE",cache ? "1":"0");
    return std::unique_ptr<TwoPunctures>(new TwoPunctures(p.mass_plus,p.mass_minus,p.b,
        p.momentum_plus[0],p.momentum_plus[1],p.momentum_plus[2],p.spin_plus[0],p.spin_plus[1],p.spin_plus[2],
        p.momentum_minus[0],p.momentum_minus[1],p.momentum_minus[2],p.spin_minus[0],p.spin_minus[1],p.spin_minus[2],
        s.a,s.b,s.p,.5,.5,1e-8,5e-12,20));
}
std::vector<double> direction(Shape s,double phase=0) {
    std::vector<double> result(s.n());
    for(int k=0;k<s.p;++k) for(int j=0;j<s.b;++j) for(int i=0;i<s.a;++i) {
        const double A=-std::cos(Pih*(2*i+1)/s.a),B=-std::cos(Pih*(2*j+1)/s.b),phi=2.*Pi*k/s.p;
        result[i+s.a*(j+s.b*k)]=.02*(A*A*A+B*B+std::sin(phi+phase)+A*B*std::cos(phi)+.3*std::cos((s.p/2)*phi));
    }
    return result;
}
void background(Fields& u,double offset) {
    for(size_t k=0;k<u.x[0].size();++k) u.d.d0[k]=offset+.01*std::sin(.03*k);
    for(int field=1;field<10;++field) std::fill(u.x[field].begin(),u.x[field].end(),.15*field);
}
double compare(const std::vector<double>& expected,const std::vector<double>& actual,Shape s,const char* name) {
    require(expected.size()==actual.size(),"wrong comparison size");
    double absolute=0,scaled=0,relative=0;
    for(size_t i=0;i<expected.size();++i) {
        require(std::isfinite(expected[i])&&std::isfinite(actual[i]),"nonfinite numerical result");
        const double delta=std::abs(expected[i]-actual[i]);
        absolute=std::max(absolute,delta);scaled=std::max(scaled,delta/(1+std::abs(expected[i])));
        if(std::abs(expected[i])>1e-14) relative=std::max(relative,delta/std::abs(expected[i]));
    }
    std::printf("CPU_JACOBIAN_NUMERIC case=%s dims=%d,%d,%d max_abs=%.17g max_scaled=%.17g relative_above_1e-14=%.17g scaled_limit=%.17g\n",
        name,s.a,s.b,s.p,absolute,scaled,relative,scaled_limit);
    require(scaled<=scaled_limit,"cached J differs from original CPU J");pass(name);return absolute;
}
double difference(const std::vector<double>& a,const std::vector<double>& b) {
    double result=0;for(size_t i=0;i<a.size();++i)result=std::max(result,std::abs(a[i]-b[i]));return result;
}
std::vector<double> public_j(TwoPunctures& original,TwoPunctures& cached,Shape s,
        const std::vector<double>& values,TwoPunctures::derivs u0,TwoPunctures::derivs u1,const char* label) {
    Fields a(s.n()),b(s.n()); a.x[0]=values;b.x[0]=values;
    // Assignment preserves the size/capacity and thus these existing pointers.
    require(a.x[0].data()==a.d.d0&&b.x[0].data()==b.d.d0,"test vector allocation moved");
    const std::vector<double> old0(u0.d0,u0.d0+s.n()),old1(u1.d0,u1.d0+s.n());
    std::vector<double> expected(s.n()),actual(s.n());
    original.J_times_dv(1,s.a,s.b,s.p,a.d,expected.data(),u0);
    cached.J_times_dv(1,s.a,s.b,s.p,b.d,actual.data(),u1);
    require(a.x[0]==values&&b.x[0]==values,"J modified input direction");
    require(std::memcmp(u0.d0,old0.data(),s.n()*sizeof(double))==0&&std::memcmp(u1.d0,old1.data(),s.n()*sizeof(double))==0,
            "J modified background");
    compare(expected,actual,s,label);return actual;
}
std::vector<double> point_oracle(CpuJacobianCache& cache,Shape s,const Parameters& p,Fields& u,
                                bool rebuilt,const char* label) {
    auto original=solver(s,p,false);Fields dv(s.n()),ref(s.n());
    const auto values=direction(s,.3);std::copy(values.begin(),values.end(),dv.d.d0);std::copy(values.begin(),values.end(),ref.d.d0);
    std::vector<double> expected(s.n()),actual(s.n());
    original->J_times_dv(1,s.a,s.b,s.p,ref.d,expected.data(),u.d);
    original->Derivatives_AB3(1,s.a,s.b,s.p,dv.d);
    require(cache.prepare(1,s.a,s.b,s.p,u.d.d0,p)==rebuilt,"incorrect geometry cache key/reuse");
    cache.apply(1,s.a,s.b,s.p,dv.view(),actual.data());
    compare(expected,actual,s,label);
    // Exact alias of field zero is safe: each point reads its own inputs first.
    cache.apply(1,s.a,s.b,s.p,dv.view(),dv.d.d0);
    compare(expected,dv.x[0],s,"point_exact_alias");
    return actual;
}
void point_tests() {
    CpuJacobianCache cache;const Shape s{7,5,6};Fields u(s.n());background(u,.02);
    Parameters p=parameters();auto previous=point_oracle(cache,s,p,u,true,"point_first_prepare");
    for(double& value:u.x[0])value+=.2;
    auto changed=point_oracle(cache,s,p,u,false,"point_same_address_changed");
    require(difference(previous,changed)>1e-9,"background fixture insensitive");
    // Vary every physical parameter independently relative to the base case.
    const Parameters base=parameters();
    for(int which=0;which<15;++which) {
        p=base;
        if(which==0)p.mass_plus+=.11;else if(which==1)p.mass_minus+=.13;else if(which==2)p.b+=.2;
        else if(which<6)p.momentum_plus[which-3]+=.07;
        else if(which<9)p.momentum_minus[which-6]+=.08;
        else if(which<12)p.spin_plus[which-9]+=.09;
        else p.spin_minus[which-12]+=.1;
        cache.prepare(1,s.a,s.b,s.p,u.d.d0,base);
        const std::string name="parameter_"+std::to_string(which);
        auto result=point_oracle(cache,s,p,u,which>=2,name.c_str());
        require(difference(changed,result)>1e-12,"parameter fixture insensitive");
    }
    for(Shape next : {Shape{2,2,2},Shape{8,6,8},Shape{9,7,10},s}) {
        Fields next_u(next.n());background(next_u,.04);
        point_oracle(cache,next,base,next_u,true,"point_dimension_change");
    }
    Fields dv(s.n());std::vector<double> result(s.n());
    const auto invalidated=[&]() { require(!cache.ready(),"failed prepare kept old q ready");
        rejected([&](){cache.apply(1,s.a,s.b,s.p,dv.view(),result.data());},"apply_after_failed_prepare"); };
    rejected([&](){cache.prepare(2,s.a,s.b,s.p,u.d.d0,base);},"reject_nvar");invalidated();
    rejected([&](){cache.prepare(1,1,s.b,s.p,u.d.d0,base);},"reject_dimension");invalidated();
    rejected([&](){cache.prepare(1,s.a,s.b,3,u.d.d0,base);},"reject_odd_phi");
    rejected([&](){cache.prepare(1,s.a,s.b,s.p,nullptr,base);},"reject_null_background");
    p=base;p.b=0;rejected([&](){cache.prepare(1,s.a,s.b,s.p,u.d.d0,p);},"reject_zero_b");
    p=base;p.spin_minus[2]=std::numeric_limits<double>::infinity();
    rejected([&](){cache.prepare(1,s.a,s.b,s.p,u.d.d0,p);},"reject_infinite_parameter");
    u.d.d0[3]=std::numeric_limits<double>::quiet_NaN();
    rejected([&](){cache.prepare(1,s.a,s.b,s.p,u.d.d0,base);},"reject_nan_background");invalidated();
    std::fill(u.x[0].begin(),u.x[0].end(),-1.0);p=base;p.mass_plus=p.mass_minus=0;
    rejected([&](){cache.prepare(1,s.a,s.b,s.p,u.d.d0,p);},"reject_zero_psi");invalidated();
    background(u,.03);point_oracle(cache,s,base,u,false,"recovery_after_failure");
    rejected([&](){cache.apply(1,8,s.b,s.p,dv.view(),result.data());},"reject_apply_shape_mismatch");
    auto null_fields=dv.view();null_fields.d12=nullptr;
    rejected([&](){cache.apply(1,s.a,s.b,s.p,null_fields,result.data());},"reject_null_derivative");
    cache.invalidate();require(!cache.ready(),"invalidate kept ready");pass("explicit_invalidate");
    cache.reset();require(!cache.ready()&&cache.preparations()==0&&cache.geometry_builds()==0,"reset kept state");
    point_oracle(cache,s,base,u,true,"recreate_after_reset");
}
void production_tests(const char* transform,bool tiny_solve) {
    env("AMSS_TP_CPU_TRANSFORM",transform);const Shape s{7,5,6};const Parameters p=parameters();
    auto original=solver(s,p,false),cached=solver(s,p,true);
    env("AMSS_TP_CPU_JDV_CACHE","0"); // choices must be captured by construction
    Fields u(s.n()),other(s.n());background(u,.02);background(other,.18);
    const auto values=direction(s);auto first=public_j(*original,*cached,s,values,u.d,u.d,"public_before_solve");
    for(double& value:u.x[0])value+=.2;
    auto changed=public_j(*original,*cached,s,values,u.d,u.d,"public_same_address_changed");
    require(difference(first,changed)>1e-9,"public fixture insensitive");
    public_j(*original,*cached,s,values,u.d,u.d,"public_repeated");
    public_j(*original,*cached,s,values,other.d,other.d,"public_changed_pointer");
    Fields v0(s.n()),v1(s.n()),u0(s.n()),u1(s.n());std::copy(values.begin(),values.end(),v0.d.d0);std::copy(values.begin(),values.end(),v1.d.d0);
    std::vector<double> f0(s.n()),f1(s.n());original->F_of_v(1,s.a,s.b,s.p,v0.d,f0.data(),u0.d);
    cached->F_of_v(1,s.a,s.b,s.p,v1.d,f1.data(),u1.d);compare(f0,f1,s,"F_unchanged");
    for(int k=0;k<s.p;++k)for(int j=0;j<s.b;++j)for(int i=0;i<s.a;++i) {
        const int at=i+s.a*(j+s.b*k);
        require(u0.d.d0[at]==(-std::cos(Pih*(2*i+1)/s.a)-1)*values[at],"not a physical-u fixture");
    }
    public_j(*original,*cached,s,values,u0.d,u1.d,"physical_u_from_F");
    Fields bad(s.n());std::vector<double> output(s.n());
    rejected([&](){cached->J_times_dv(2,s.a,s.b,s.p,bad.d,output.data(),u.d);},"public_reject_nvar");
    u.d.d0[0]=std::numeric_limits<double>::quiet_NaN();
    rejected([&](){cached->J_times_dv(1,s.a,s.b,s.p,bad.d,output.data(),u.d);},"public_reject_nan_background");
    background(u,.06);public_j(*original,*cached,s,values,u.d,u.d,"public_recovery");
    if(tiny_solve) {
        original->Solve();cached->Solve();
        compare(std::vector<double>(original->v.d0,original->v.d0+s.n()),std::vector<double>(cached->v.d0,cached->v.d0+s.n()),s,"tiny_solve_v");
        require(original->norm_inf(original->F,s.n())<=5e-12&&cached->norm_inf(cached->F,s.n())<=5e-12,"tiny Solve residual failed");
        public_j(*original,*cached,s,values,original->u,cached->u,"public_after_solve");
        for(int i=0;i<s.n();++i){original->u.d0[i]+=.3;cached->u.d0[i]+=.3;}
        public_j(*original,*cached,s,values,original->u,cached->u,"public_after_solve_same_address_changed");
        // Fail after prepare, while the bicgstab activity scope exists.
        auto failing=solver(s,p,true);Fields vv(s.n()),dd(s.n());double norm=0;
        env("AMSS_TP_AMG_RAP","invalid");
        rejected([&](){failing->bicgstab(1,s.a,s.b,s.p,vv.d,dd.d,10,1e-8,&norm);},"bicgstab_exception_scope");
        env("AMSS_TP_AMG_RAP","sort");
        public_j(*original,*failing,s,values,u.d,u.d,"public_after_bicgstab_exception");
    }
}
void option_tests() {
    for(const char* value : {"2","01","invalid"}) {
        env("AMSS_TP_CPU_JDV_CACHE",value);
        rejected([](){amss_tp::SolverOptions options;options.resolve();},"invalid_cache_option");
    }
    env("AMSS_TP_CPU_JDV_CACHE","1");
    rejected([](){amss_tp::SolverOptions options;options.capabilities.cpu_jdv_cache=false;options.resolve();},"uncompiled_cache_option");
    env("AMSS_TP_GPU_JDV","1");
    rejected([](){amss_tp::SolverOptions options;options.resolve();},"gpu_jdv_conflict");env("AMSS_TP_GPU_JDV","0");
    env("AMSS_TP_SPECTRAL_BACKEND","cuda");
    rejected([](){amss_tp::SolverOptions options;options.capabilities.cuda_spectral=true;options.resolve();},"cuda_spectral_conflict");
    env("AMSS_TP_SPECTRAL_BACKEND","cpu");env("AMSS_TP_CPU_JDV_CACHE","0");
    amss_tp::SolverOptions options;options.resolve();pass("disabled_cache_options");
}
} // namespace
int main(int argc,char**) {
    try {
        std::setvbuf(stdout,nullptr,_IONBF,0);
        require(argc==1,"usage: test_cpu_jacobian");
        env("AMSS_TP_PRECONDITIONER","mini");env("AMSS_TP_PARDISO","0");env("AMSS_TP_SPECTRAL_BACKEND","cpu");
        env("AMSS_TP_GPU_JDV","0");env("AMSS_TP_CPU_TRANSFORM","direct");env("AMSS_TP_INTERPOLATION","legacy");
        env("AMSS_TP_AMG_BACKEND","cpu");env("AMSS_TP_RELAX_BACKEND","cpu");env("AMSS_TP_AMG_CPU_MODE","serial");
        env("AMSS_TP_AMG_SETUP_MODE","legacy");env("AMSS_TP_AMG_COARSE","lu");env("AMSS_TP_AMG_CPU_FUSION","0");
        env("AMSS_TP_AMG_CPU_PROFILE","0");env("AMSS_TP_AMG_CPU_COLOR_POLICY","conservative");env("AMSS_TP_AMG_CYCLES","2");
        env("AMSS_TP_AMG_DEPTH","legacy");env("AMSS_TP_AMG_RAP","sort");env("AMSS_TP_AMG_REFRESH_INTERVAL","0");
        point_tests();production_tests("direct",true);
#ifdef AMSS_ENABLE_CPU_FFTW
        production_tests("fftw",true);
#endif
        env("AMSS_TP_CPU_TRANSFORM","direct");option_tests();
        std::printf("CPU_JACOBIAN_PASS checks=%d scaled_limit=%.17g full_oracle_required=1\n",checks,scaled_limit);return 0;
    } catch(const std::exception& error) { std::fprintf(stderr,"CPU_JACOBIAN_FAIL %s\n",error.what());return 1; }
}
