// Link ONLY the frozen baseline-src/TwoPunctures.C as the independent oracle.
// Compile both sides with -ffp-contract=off for the bitwise table-order check.
#include "TwoPunctures.h"
#include "TpInterpolation.h"
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

static void require(bool good, const char* message) {
    if (!good) throw std::runtime_error(message);
}
static std::vector<std::array<double,3>> points() {
    // Include the actual tan-computed puncture coordinates, not snapped +/-1.
    return {{{-1,std::tan(-Piq),0}},{{-1,std::tan(Pi/2-Piq),0}},{{1,0,0}},
            {{-.231,.173,1.237}},{{1,-1,Pi}},{{0,0,2*Pi}},{{-1,1,0}},
            {{std::nextafter(-1.0,0.0),.5,.37}},{{.3,std::nextafter(1.0,0.0),.75}},
            {{-1,std::tan(-Piq),0}}}; // revisit first after eight-slot eviction
}
static void check(TpInterpolation& cache, int nv, int na, int nb, int np,
                  const std::vector<double>* saved=nullptr) {
    TwoPunctures ref(.5,.5,5,0,0,0,0,0,0,0,0,0,0,0,0,na,nb,np,.5,.5,1e-8,5e-12,50);
    const int count=nv*na*nb*np;
    std::vector<double> field(count);
    std::mt19937_64 random(182916);
    std::uniform_real_distribution<double> uniform(-1,1);
    double max_error=0, legacy_time=0, table_time=0, weights_time=0;
    using Clock=std::chrono::steady_clock;
    const int modes=saved ? 1 : 5;
    for (int mode=0; mode<modes; ++mode) {
        for (int k=0; k<np; ++k) for (int j=0; j<nb; ++j) for (int i=0; i<na; ++i)
            for (int v=0; v<nv; ++v) {
                const int index=v+nv*(i+na*(j+nb*k));
                double value=0;
                if (saved) value=saved->at(index);
                else if (mode==1) value=1+0.1*v;
                else if (mode==2) value=uniform(random)*(v+1);
                else if (mode==3) {
                    double a=-std::cos(Pih*(2*i+1)/na), b=-std::cos(Pih*(2*j+1)/nb);
                    value=std::cos((na-1)*std::acos(a))*std::cos((nb-1)*std::acos(b))*
                          std::cos((np/2)*(2*Pi*k/np));
                } else if (mode==4) value=(i%2 ? -1.0 : 1.0)*(1+1e-8*uniform(random));
                field[index]=value;
            }
        const auto original=field;
        for (const auto& p: points()) for (int v=0; v<nv; ++v) {
            auto begin=Clock::now();
            const double expected=ref.PunctEvalAtArbitPosition(field.data(),v,p[0],p[1],p[2],nv,na,nb,np);
            legacy_time+=std::chrono::duration<double>(Clock::now()-begin).count();
            begin=Clock::now();
            const double table=cache.evaluate(field.data(),v,nv,na,nb,np,p[0],p[1],p[2],false);
            table_time+=std::chrono::duration<double>(Clock::now()-begin).count();
            begin=Clock::now();
            const double weights=cache.evaluate(field.data(),v,nv,na,nb,np,p[0],p[1],p[2],true);
            weights_time+=std::chrono::duration<double>(Clock::now()-begin).count();
            require(std::isfinite(table)&&std::isfinite(weights),"non-finite interpolation");
            require(std::memcmp(&expected,&table,sizeof(double))==0,"table path changed transform bits");
            const double error=std::abs(expected-weights);
            max_error=std::max(max_error,error);
            require(error<=2e-12*(1+std::abs(expected)),"tensor weights differ from original oracle");
            const double repeated=cache.evaluate(field.data(),v,nv,na,nb,np,p[0],p[1],p[2],true);
            require(std::memcmp(&weights,&repeated,sizeof(double))==0,"repeated query changed result");
            if (!saved && mode==1)
                require(std::abs(weights-(1+0.1*v))<2e-12,"constant reproduction failed");
        }
        require(original==field,"interpolation mutated input");
    }
    std::cout.precision(17);
    std::cout<<"INTERPOLATION_CASE pass=1 nv="<<nv<<" na="<<na<<" nb="<<nb<<" np="<<np
             <<" saved="<<(saved!=nullptr)<<" table_bitwise=1 max_abs_weights="<<max_error
             <<" legacy_seconds="<<legacy_time<<" table_seconds="<<table_time
             <<" weights_seconds="<<weights_time<<"\n";
}
int main(int argc,char** argv) {
    try {
        require(argc==1||argc==2,"usage: test_interpolation [Ansorg.psid]");
        TpInterpolation cache, other;
        check(cache,1,2,3,2); check(cache,3,7,5,6); check(cache,1,7,5,6);
        check(other,1,11,9,8); check(cache,1,50,50,26);
        check(cache,1,2,3,2); // dimensions changed back; no stale tables/weights
        if (argc==2) {
            std::ifstream input(argv[1]); require(bool(input),"cannot open saved field");
            std::string line; int na=0,nb=0,np=0;
            while (std::getline(input,line)) {
                if (line.compare(0,5,"data ")==0) {
                    std::istringstream shape(line.substr(5)); shape>>na>>nb>>np; break;
                }
            }
            require(na>0&&nb>0&&np>0,"missing saved field dimensions");
            std::vector<double> values; double value;
            while (input>>value) values.push_back(value);
            require(values.size()==std::size_t(na)*nb*np,"saved field data count differs");
            check(cache,1,na,nb,np,&values);
        }
        bool rejected=false; double dummy=0;
        try { cache.evaluate(&dummy,0,1,2,2,3,0,0,0,true); }
        catch(const std::invalid_argument&) { rejected=true; }
        require(rejected,"odd Fourier size was accepted");
        rejected=false;
        try { cache.evaluate(nullptr,0,1,2,2,2,0,0,0,true); }
        catch(const std::invalid_argument&) { rejected=true; }
        require(rejected,"null field was accepted");
        std::vector<double> zero(8,0.0);
        rejected=false;
        try { cache.evaluate(zero.data(),0,1,2,2,2,std::nan(""),0,0,true); }
        catch(const std::invalid_argument&) { rejected=true; }
        require(rejected,"nonfinite query was accepted");
        require(cache.evaluate(zero.data(),0,1,2,2,2,0,0,0,true)==0,
                "invalid query corrupted subsequent valid use");
        std::cout<<"TP_INTERPOLATION pass=1 independent_original_oracle=1 full_initial_oracle=required\n";
    } catch(const std::exception& e) {
        std::cerr<<"TP_INTERPOLATION pass=0 error="<<e.what()<<"\n"; return 1;
    }
}
