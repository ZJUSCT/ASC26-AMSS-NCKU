// Link against ORIGINAL TwoPunctures.C plus CudaRelax.o, without CUDA dispatch.
#include "TwoPunctures.h"
#include "CudaRelax.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

void check(CudaRelax& cuda,int na,int nb,int np,int sweeps,bool nonzero,bool physical=false) {
    TwoPunctures original(0.5,0.5,5.,0.001,0.095,0.,0.,0.,0.09,
                          -0.001,-0.095,0.,0.,0.,-0.09,
                          na,nb,np,0.5,0.5,1e-8,5e-12,50);
    const int total=na*nb*np;
    std::vector<int> counts(total);
    std::vector<std::vector<int>> columns(total);
    std::vector<std::vector<double>> matrix(total);
    std::vector<int*> colptr(total);
    std::vector<double*> valptr(total);
    if (physical) {
        for (int i=0;i<total;++i) { columns[i].resize(StencilSize); matrix[i].resize(StencilSize); }
    } else {
        // All 19 neighbors of the production finite-difference stencil,
        // reflected in A/B and periodic in phi, including boundary duplicates.
        for(int k=0;k<np;++k) for(int j=0;j<nb;++j) for(int i=0;i<na;++i) {
            const int row=original.Index(0,i,j,k,1,na,nb,np);
            std::map<int,double> entries;
            entries[row]=12.0;
            for(int dk=-1;dk<=1;++dk) for(int dj=-1;dj<=1;++dj) for(int di=-1;di<=1;++di) {
                const int distance=std::abs(di)+std::abs(dj)+std::abs(dk);
                if(distance==1 || distance==2) {
                    const int col=original.Index(0,i+di,j+dj,k+dk,1,na,nb,np);
                    entries[col] += distance==1 ? -0.5 : -0.025;
                }
            }
            for(auto entry:entries) { columns[row].push_back(entry.first); matrix[row].push_back(entry.second); }
            counts[row]=int(columns[row].size());
        }
    }
    for(int i=0;i<total;++i) { colptr[i]=columns[i].data(); valptr[i]=matrix[i].data(); }
    if(physical) {
        std::fill(original.v.d0,original.v.d0+total,0.0);
        original.F_of_v(1,na,nb,np,original.v,original.F,original.u);
        original.SetMatrix_JFD(1,na,nb,np,original.u,counts.data(),colptr.data(),valptr.data());
    }
    std::mt19937_64 random(6687);
    std::uniform_real_distribution<double> dist(-0.01,0.01);
    std::vector<double> rhs(total), cpu(total), gpu(total);
    for(int i=0;i<total;++i) { rhs[i]=dist(random); cpu[i]=nonzero?dist(random):0.; }
    gpu=cpu;
    cuda.setup(1,na,nb,np,counts.data(),colptr.data(),valptr.data());
    for(int i=0;i<sweeps;++i)
        original.relax(cpu.data(),1,na,nb,np,rhs.data(),counts.data(),colptr.data(),valptr.data());
    cuda.apply(rhs.data(),gpu.data(),sweeps);
    double error=0.;
    for(int i=0;i<total;++i) {
        if(!std::isfinite(gpu[i]) || !std::isfinite(cpu[i])) throw std::runtime_error("nonfinite relaxation");
        error=std::max(error,std::abs(gpu[i]-cpu[i])/(1.+std::abs(cpu[i])));
    }
    std::printf("CUDA_RELAX_CHECK dims=%d,%d,%d sweeps=%d nonzero=%d physical=%d scaled_error=%.17g\n",
                na,nb,np,sweeps,int(nonzero),int(physical),error);
    if(error>1e-11) throw std::runtime_error("relaxation mismatch");
    // Update values without changing dimensions or NNZ: catches stale matrix
    // uploads while retaining the captured graph and device allocation.
    for(int row=0;row<total;++row)
        for(int p=0;p<counts[row];++p)
            if(columns[row][p]==row) matrix[row][p]*=1.01;
    gpu=cpu;
    cuda.setup(1,na,nb,np,counts.data(),colptr.data(),valptr.data());
    original.relax(cpu.data(),1,na,nb,np,rhs.data(),counts.data(),colptr.data(),valptr.data());
    cuda.apply(rhs.data(),gpu.data(),1);
    for(int i=0;i<total;++i)
        if(!std::isfinite(gpu[i]) || std::abs(gpu[i]-cpu[i])>1e-11*(1.+std::abs(cpu[i])))
            throw std::runtime_error("updated matrix mismatch");
}
int main() {
    try {
        CudaRelax first;
        check(first,7,6,8,1,true);
        check(first,7,6,8,200,false);
        check(first,2,3,2,2,true);
        {
            CudaRelax second;
            check(second,8,7,6,3,true,true);
            check(first,50,50,26,1,true,true);
        }
        check(first,6,5,4,0,true);
        std::puts("CUDA_RELAX_TEST_PASS");
        return 0;
    } catch(const std::exception& error) {
        std::fprintf(stderr,"CUDA_RELAX_TEST_FAIL: %s\n",error.what());
        return 1;
    }
}
