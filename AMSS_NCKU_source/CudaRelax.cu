#include "CudaRelax.h"
#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void checked(cudaError_t error, const char* operation) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("CudaRelax ") + operation + ": " + cudaGetErrorString(error));
}
// Thomas factors depend only on the current JFD, not on the right-hand side
// or incoming iterate. Compute once per setup using the original scalar
// recurrence; retaining these FP64 values does not change the solve arithmetic.
template<int Axis>
__global__ void factor_lines(double* factors,const int* rows,const int* cols,
                             const double* values,int na,int nb,int total) {
    const int t=threadIdx.x, n=Axis==0?na:nb, lines=Axis==0?nb:na;
    const int other=blockIdx.x%lines, plane=blockIdx.x/lines;
    const int stride=Axis==0?1:na;
    const int base=Axis==0?na*(other+nb*plane):other+na*nb*plane;
    extern __shared__ double work[];
    double *diag=work,*upper=diag+n,*lower=upper+n,*l=lower+n,*d=l+n;
    if(t<n) {
        const int ic=base+stride*t;
        const int im=t==0?ic:ic-stride, ip=t==n-1?ic:ic+stride;
        double diagonal=0.,lo=0.,up=0.;
        for(int p=rows[ic];p<rows[ic+1];++p) {
            const int col=cols[p];
            if(col==im && t>0) lo=values[p];
            if(col==ic) diagonal=values[p];
            if(col==ip && t<n-1) up=values[p];
        }
        diag[t]=diagonal; upper[t]=up; lower[t]=lo;
    }
    __syncthreads();
    if(t==0) {
        d[0]=diag[0];
        for(int i=0;i<n-2;++i) {
            l[i]=lower[i+1]/d[i];
            d[i+1]=diag[i+1]-l[i]*upper[i];
        }
        l[n-2]=lower[n-1]/d[n-2];
        d[n-1]=diag[n-1]-l[n-2]*upper[n-2];
        l[n-1]=0.;
    }
    __syncthreads();
    if(t<n) {
        const int ic=base+stride*t;
        factors[ic]=l[t];
        factors[total+ic]=d[t];
        factors[2*total+ic]=upper[t];
    }
}

// One block per independent line; each row assembles in the original CSR
// order, then thread zero executes the original forward/back substitutions.
template<int Axis>
__global__ void line_pass(double* dv, const double* rhs, const int* rows,
                          const int* cols, const double* values,
                          const double* factors,int total,
                          int na, int nb, int lines, int start, int parity) {
    const int t = threadIdx.x;
    const int n = Axis == 0 ? na : nb;
    const int other = start + 2 * (blockIdx.x % lines);
    const int plane = parity + 2 * (blockIdx.x / lines);
    const int stride = Axis == 0 ? 1 : na;
    const int base = Axis == 0 ? na * (other + nb * plane) : other + na * nb * plane;
    extern __shared__ double work[];
    double *upper=work,*l=upper+n,*d=l+n,*b=d+n,*x=b+n,*y=x+n;
    if (t < n) {
        const int ic = base + stride*t;
        const int im = t == 0 ? ic : ic-stride;
        const int ip = t == n-1 ? ic : ic+stride;
        double value=rhs[ic];
        for (int p=rows[ic]; p<rows[ic+1]; ++p) {
            const int col=cols[p];
            if (col != ip && col != ic && col != im)
                value -= values[p] * dv[col];
        }
        l[t]=factors[ic]; d[t]=factors[total+ic]; upper[t]=factors[2*total+ic]; b[t]=value;
    }
    __syncthreads();
    if (t == 0) {
        y[0]=b[0];
        for (int i=1; i<n; ++i) y[i]=b[i]-l[i-1]*y[i-1];
        x[n-1]=y[n-1]/d[n-1];
        for (int i=n-2; i>=0; --i) x[i]=(y[i]-upper[i]*x[i+1])/d[i];
    }
    __syncthreads();
    if (t < n) dv[base+stride*t]=x[t];
}
} // namespace

struct CudaRelax::Impl {
    int na=0, nb=0, np=0, total=0, nnz=0, device=0, graph_sweeps=-1;
    int *rows=nullptr, *cols=nullptr;
    double *values=nullptr, *rhs=nullptr, *dv=nullptr,*factor_a=nullptr,*factor_b=nullptr;
    cudaStream_t stream=nullptr;
    cudaGraph_t graph=nullptr;
    cudaGraphExec_t executable=nullptr;
    ~Impl() {
        int previous=device;
        cudaGetDevice(&previous); cudaSetDevice(device);
        if (stream) cudaStreamSynchronize(stream);
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
        cudaFree(rows); cudaFree(cols); cudaFree(values); cudaFree(rhs); cudaFree(dv);
        cudaFree(factor_a); cudaFree(factor_b);
        if (stream) cudaStreamDestroy(stream);
        cudaSetDevice(previous);
    }
    void initialize(int a,int b,int p,int entries) {
        na=a; nb=b; np=p; total=a*b*p; nnz=entries;
        checked(cudaGetDevice(&device),"get device");
        checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create stream");
        checked(cudaMalloc(&rows,(size_t(total)+1)*sizeof(int)),"allocate rows");
        checked(cudaMalloc(&cols,size_t(nnz)*sizeof(int)),"allocate cols");
        checked(cudaMalloc(&values,size_t(nnz)*sizeof(double)),"allocate values");
        checked(cudaMalloc(&rhs,size_t(total)*sizeof(double)),"allocate rhs");
        checked(cudaMalloc(&dv,size_t(total)*sizeof(double)),"allocate solution");
        checked(cudaMalloc(&factor_a,3*size_t(total)*sizeof(double)),"allocate A factors");
        checked(cudaMalloc(&factor_b,3*size_t(total)*sizeof(double)),"allocate B factors");
    }
    template<int Axis> void pass(int lines,int start,int parity) {
        const int planes=np/2;
        if (!lines || !planes) return;
        const int n=Axis==0?na:nb;
        line_pass<Axis><<<lines*planes,((n+31)/32)*32,6*n*sizeof(double),stream>>>
            (dv,rhs,rows,cols,values,Axis==0?factor_a:factor_b,total,na,nb,lines,start,parity);
    }
    void prepare_graph(int sweeps) {
        if (executable && graph_sweeps==sweeps) return;
        if (executable) { checked(cudaGraphExecDestroy(executable),"destroy old executable"); executable=nullptr; }
        if (graph) { checked(cudaGraphDestroy(graph),"destroy old graph"); graph=nullptr; }
        checked(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"begin graph");
        for (int sweep=0;sweep<sweeps;++sweep) {
            pass<1>((na-1)/2,2,0);
            pass<1>(na/2,1,0);
            pass<0>(nb/2,1,0);
            pass<0>((nb+1)/2,0,0);
            pass<1>((na+1)/2,0,1);
            pass<1>(na/2,1,1);
            pass<0>(nb/2,1,1);
            pass<0>((nb+1)/2,0,1);
        }
        // End capture even if a launch failed, leaving the stream reusable.
        const cudaError_t launch_error=cudaGetLastError();
        const cudaError_t capture_error=cudaStreamEndCapture(stream,&graph);
        checked(launch_error,"capture line kernels");
        checked(capture_error,"end graph");
        checked(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0),"instantiate graph");
        graph_sweeps=sweeps;
    }
};

CudaRelax::CudaRelax():impl_(nullptr) {}
CudaRelax::~CudaRelax() { delete impl_; }
void CudaRelax::setup(int nvar,int na,int nb,int np,const int* ncols,
                      int** columns,double** matrix) {
    if (nvar!=1 || na<2 || nb<2 || na>512 || nb>512 || np<2 || np%2 ||
        static_cast<long long>(na)*nb*np>INT_MAX/3 || !ncols || !columns || !matrix)
        throw std::invalid_argument("CudaRelax requires nvar=1, A/B 2..512, even nphi, <=INT_MAX/3 points and nonnull matrix");
    const int total=na*nb*np;
    std::vector<int> rows(total+1,0), cols;
    std::vector<double> values;
    for (int i=0;i<total;++i) {
        if (ncols[i]<=0 || !columns[i] || !matrix[i] || rows[i]>INT_MAX-ncols[i])
            throw std::invalid_argument("CudaRelax invalid matrix row");
        rows[i+1]=rows[i]+ncols[i];
        for (int j=0;j<ncols[i];++j) {
            if (columns[i][j]<0 || columns[i][j]>=total || !std::isfinite(matrix[i][j]))
                throw std::invalid_argument("CudaRelax invalid matrix entry");
            cols.push_back(columns[i][j]); values.push_back(matrix[i][j]);
        }
    }
    int device;
    checked(cudaGetDevice(&device),"get current device");
    if (!impl_ || impl_->na!=na || impl_->nb!=nb || impl_->np!=np ||
        impl_->nnz!=rows.back() || impl_->device!=device) {
        std::unique_ptr<Impl> replacement(new Impl);
        replacement->initialize(na,nb,np,rows.back());
        delete impl_; impl_=replacement.release();
    }
    checked(cudaMemcpyAsync(impl_->rows,rows.data(),rows.size()*sizeof(int),cudaMemcpyHostToDevice,impl_->stream),"upload rows");
    checked(cudaMemcpyAsync(impl_->cols,cols.data(),cols.size()*sizeof(int),cudaMemcpyHostToDevice,impl_->stream),"upload cols");
    checked(cudaMemcpyAsync(impl_->values,values.data(),values.size()*sizeof(double),cudaMemcpyHostToDevice,impl_->stream),"upload matrix");
    factor_lines<0><<<nb*np,((na+31)/32)*32,5*na*sizeof(double),impl_->stream>>>
        (impl_->factor_a,impl_->rows,impl_->cols,impl_->values,na,nb,total);
    checked(cudaGetLastError(),"factor A lines");
    factor_lines<1><<<na*np,((nb+31)/32)*32,5*nb*sizeof(double),impl_->stream>>>
        (impl_->factor_b,impl_->rows,impl_->cols,impl_->values,na,nb,total);
    checked(cudaGetLastError(),"factor B lines");
    checked(cudaStreamSynchronize(impl_->stream),"complete matrix factors");
}
void CudaRelax::apply(const double* rhs,double* dv,int sweeps) {
    if (!impl_ || !rhs || !dv || sweeps<0)
        throw std::invalid_argument("CudaRelax apply requires setup, arrays and nonnegative sweeps");
    int device;
    checked(cudaGetDevice(&device),"get current device");
    if (device!=impl_->device) throw std::runtime_error("CudaRelax device changed since setup");
    if (!sweeps) return;
    const size_t bytes=size_t(impl_->total)*sizeof(double);
    impl_->prepare_graph(sweeps);
    // Transfers and kernels use the same private stream. A synchronous pageable
    // cudaMemcpy on stream zero is not an ordering guarantee for this stream.
    checked(cudaMemcpyAsync(impl_->rhs,rhs,bytes,cudaMemcpyHostToDevice,impl_->stream),"upload rhs");
    checked(cudaMemcpyAsync(impl_->dv,dv,bytes,cudaMemcpyHostToDevice,impl_->stream),"upload initial guess");
    checked(cudaGraphLaunch(impl_->executable,impl_->stream),"launch graph");
    checked(cudaStreamSynchronize(impl_->stream),"complete relaxation");
    checked(cudaMemcpy(dv,impl_->dv,bytes,cudaMemcpyDeviceToHost),"download solution");
}
