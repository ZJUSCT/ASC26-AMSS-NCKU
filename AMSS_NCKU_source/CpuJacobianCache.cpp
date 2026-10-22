#include "CpuJacobianCache.h"
#include <climits>
#include <cmath>
#include <complex>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
constexpr double pi = 3.14159265358979323846264338328;
constexpr double half_pi = 1.57079632679489661923132169164;
using Parameters = CpuJacobianCache::Parameters;
using Complex = std::complex<double>;
struct Geometry {
    double am1, ax, axx, br, brr;
    Complex cc, ccc;
    double cc_abs2, x, r, r_inv, r_inv2, sin_al, sin_be;
};
struct Phi { double sin_phi, cos_phi, sin2_phi, cos2_phi, sin_2phi; };
struct Potential { double r_plus, r_minus, by_kk; };

bool same_double(double a, double b) { return std::memcmp(&a,&b,sizeof(double))==0; }
bool same_geometry(const Parameters& a, const Parameters& b) {
    if (!same_double(a.b,b.b)) return false;
    for (int k=0;k<3;++k)
        if (!same_double(a.momentum_plus[k],b.momentum_plus[k]) ||
            !same_double(a.momentum_minus[k],b.momentum_minus[k]) ||
            !same_double(a.spin_plus[k],b.spin_plus[k]) ||
            !same_double(a.spin_minus[k],b.spin_minus[k])) return false;
    return true; // Both masses and physical u are consumed on EVERY prepare.
}
void validate_parameters(const Parameters& p) {
    if (!std::isfinite(p.b) || p.b<=0 || !std::isfinite(p.mass_plus) || !std::isfinite(p.mass_minus))
        throw std::invalid_argument("CPU Jacobian cache requires finite parameters and b>0");
    for (int k=0;k<3;++k)
        if (!std::isfinite(p.momentum_plus[k]) || !std::isfinite(p.momentum_minus[k]) ||
            !std::isfinite(p.spin_plus[k]) || !std::isfinite(p.spin_minus[k]))
            throw std::invalid_argument("CPU Jacobian cache requires finite momentum and spin");
}

// Original BY_KKofxyz scalar expression and loop order. No tensor symmetry or
// cancellation simplification: changing arithmetic is a separate experiment.
double by_kk(double x,double y,double z,const Parameters& p) {
    const double r2_plus=(x-p.b)*(x-p.b)+y*y+z*z;
    const double r2_minus=(x+p.b)*(x+p.b)+y*y+z*z;
    const double r_plus=std::sqrt(r2_plus),r_minus=std::sqrt(r2_minus);
    const double r3_plus=r_plus*r2_plus,r3_minus=r_minus*r2_minus;
    const double n_plus[]={(x-p.b)/r_plus,y/r_plus,z/r_plus};
    const double n_minus[]={(x+p.b)/r_minus,y/r_minus,z/r_minus};
    double np_pp=0,nm_pm=0;
    for(int i=0;i<3;++i) { np_pp+=n_plus[i]*p.momentum_plus[i]; nm_pm+=n_minus[i]*p.momentum_minus[i]; }
    const double np_sp[]={n_plus[1]*p.spin_plus[2]-n_plus[2]*p.spin_plus[1],
        n_plus[2]*p.spin_plus[0]-n_plus[0]*p.spin_plus[2],n_plus[0]*p.spin_plus[1]-n_plus[1]*p.spin_plus[0]};
    const double nm_sm[]={n_minus[1]*p.spin_minus[2]-n_minus[2]*p.spin_minus[1],
        n_minus[2]*p.spin_minus[0]-n_minus[0]*p.spin_minus[2],n_minus[0]*p.spin_minus[1]-n_minus[1]*p.spin_minus[0]};
    double sum=0;
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
        double aij=+1.5*(p.momentum_plus[i]*n_plus[j]+p.momentum_plus[j]*n_plus[i]+np_pp*n_plus[i]*n_plus[j])/r2_plus
            +1.5*(p.momentum_minus[i]*n_minus[j]+p.momentum_minus[j]*n_minus[i]+nm_pm*n_minus[i]*n_minus[j])/r2_minus
            -3.0*(np_sp[i]*n_plus[j]+np_sp[j]*n_plus[i])/r3_plus
            -3.0*(nm_sm[i]*n_minus[j]+nm_sm[j]*n_minus[i])/r3_minus;
        if(i==j) aij-=+1.5*(np_pp/r2_plus+nm_pm/r2_minus);
        sum+=aij*aij;
    }
    return sum;
}
} // namespace

struct CpuJacobianCache::Impl {
    int na,nb,np,total;
    Parameters parameters;
    std::vector<Geometry> geometry;
    std::vector<Phi> phi;
    std::vector<Potential> potential;
    std::vector<double> q;
    Impl(int a,int b,int p,const Parameters& par):na(a),nb(b),np(p),total(a*b*p),parameters(par),
        geometry(static_cast<size_t>(a)*b),phi(p),potential(total),q(total) {
        for(int j=0;j<nb;++j) for(int i=0;i<na;++i) {
            const double al=half_pi*(2*i+1)/na,be=half_pi*(2*j+1)/nb;
            const double A=-std::cos(al),B=-std::cos(be),At=0.5*(A+1);
            const double X=2*std::atanh(At),R=half_pi+2*std::atan(B);
            const Complex C(X,R),c=std::cosh(C)*par.b,c_C=std::sinh(C)*par.b;
            Geometry& g=geometry[i+na*j];
            g.am1=A-1; g.ax=1-At*At; g.axx=-At*g.ax; g.br=0.5*(1+B*B); g.brr=B*g.br;
            g.cc=Complex(1,0)/c_C; g.ccc=-g.cc*g.cc*g.cc*c;
            g.cc_abs2=std::abs(g.cc); g.cc_abs2=g.cc_abs2*g.cc_abs2;
            g.x=std::real(c); g.r=std::imag(c); g.r_inv=1/g.r; g.r_inv2=g.r_inv*g.r_inv;
            g.sin_al=std::sin(al); g.sin_be=std::sin(be);
        }
        for(int k=0;k<np;++k) {
            const double angle=2.*pi*k/np;
            Phi& p=phi[k]; p.sin_phi=std::sin(angle);p.cos_phi=std::cos(angle);
            p.sin2_phi=p.sin_phi*p.sin_phi;p.cos2_phi=p.cos_phi*p.cos_phi;p.sin_2phi=2*p.sin_phi*p.cos_phi;
            for(int ij=0;ij<na*nb;++ij) {
                const Geometry& g=geometry[ij];
                const double y=g.r*p.cos_phi,z=g.r*p.sin_phi;
                Potential& v=potential[ij+na*nb*k];
                v.r_plus=std::sqrt((g.x-par.b)*(g.x-par.b)+y*y+z*z);
                v.r_minus=std::sqrt((g.x+par.b)*(g.x+par.b)+y*y+z*z);
                v.by_kk=by_kk(g.x,y,z,par);
                if(!std::isfinite(v.r_plus)||v.r_plus==0||!std::isfinite(v.r_minus)||v.r_minus==0||
                   !std::isfinite(v.by_kk)||!std::isfinite(g.cc_abs2)||!std::isfinite(g.ccc.real())||
                   !std::isfinite(g.ccc.imag())||!std::isfinite(g.r_inv2))
                    throw std::invalid_argument("CPU Jacobian cache nonfinite geometry");
            }
        }
    }
};

CpuJacobianCache::CpuJacobianCache()=default;
CpuJacobianCache::~CpuJacobianCache()=default;
void CpuJacobianCache::validate_shape(int nvar,int na,int nb,int np) {
    // Match the existing derivative implementation's supported dimensions.
    if(nvar!=1||na<2||nb<2||np<2||np%2||na>512||nb>512||np>512||
       static_cast<long long>(na)*nb*np>INT_MAX/10)
        throw std::invalid_argument("CPU Jacobian cache requires nvar=1, dimensions 2..512, even nphi and <=INT_MAX/10 points");
}
void CpuJacobianCache::validate_fields(const Fields& f,double* output) {
    if(!output||!f.d0||!f.d1||!f.d2||!f.d3||!f.d11||!f.d12||!f.d13||!f.d22||!f.d23||!f.d33)
        throw std::invalid_argument("CPU Jacobian cache received a null derivative/output");
}
bool CpuJacobianCache::prepare(int nvar,int na,int nb,int np,const double* background,const Parameters& p) {
    invalidate(); // Every failure leaves no usable q from the previous system.
    validate_shape(nvar,na,nb,np); validate_parameters(p);
    if(!background) throw std::invalid_argument("CPU Jacobian cache received a null physical background");
    const bool rebuild=!impl_||impl_->na!=na||impl_->nb!=nb||impl_->np!=np||!same_geometry(impl_->parameters,p);
    std::unique_ptr<Impl> replacement;
    if(rebuild) replacement.reset(new Impl(na,nb,np,p));
    Impl& next=rebuild ? *replacement : *impl_;
    // Existing storage may be overwritten after ready_=false. An exception
    // cannot expose a mixture of old/new coefficients through apply().
    for(int i=0;i<next.total;++i) {
        const Potential& v=next.potential[i];
        const double psi=1.+0.5*p.mass_plus/v.r_plus+0.5*p.mass_minus/v.r_minus+background[i];
        const double psi2=psi*psi,psi4=psi2*psi2,psi8=psi4*psi4;
        next.q[i]=0.875*v.by_kk/psi8;
        if(!std::isfinite(background[i])||!std::isfinite(psi8)||psi8==0||!std::isfinite(next.q[i]))
            throw std::invalid_argument("CPU Jacobian cache nonfinite background or potential");
    }
    next.parameters=p;
    if(rebuild) { impl_=std::move(replacement); ++geometry_builds_; }
    ++preparations_; ready_=true;
    return rebuild;
}
void CpuJacobianCache::apply(int nvar,int na,int nb,int np,const Fields& f,double* output) const {
    validate_shape(nvar,na,nb,np); validate_fields(f,output);
    if(!ready_||!impl_||impl_->na!=na||impl_->nb!=nb||impl_->np!=np)
        throw std::logic_error("CPU Jacobian cache apply without matching current preparation");
    const Impl& data=*impl_;
    const int ab=na*nb;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int index=0;index<data.total;++index) {
        const Geometry& g=data.geometry[index%ab]; const Phi& p=data.phi[index/ab];
        const double v0=f.d0[index],va=f.d1[index],vb=f.d2[index],vp=f.d3[index];
        const double u0=g.am1*v0;
        double ua=v0+g.am1*va,ub=g.am1*vb,up=g.am1*vp;
        double uaa=2*va+g.am1*f.d11[index],uab=vb+g.am1*f.d12[index],uap=vp+g.am1*f.d13[index];
        double ubb=g.am1*f.d22[index],ubp=g.am1*f.d23[index];
        const double upp=g.am1*f.d33[index];
        uaa=g.ax*g.ax*uaa+g.axx*ua; uab=g.ax*g.br*uab; uap=g.ax*uap;
        ubb=g.br*g.br*ubb+g.brr*ub; ubp=g.br*ubp; ua=g.ax*ua; ub=g.br*ub;
        // Retain the original std::complex multiplication expressions/order.
        Complex U_C(0.5*uap,-0.5*ubp),U_c=U_C*g.cc;
        ubp=-2.*std::imag(U_c);
        U_C=Complex(0.5*ua,-0.5*ub); U_c=U_C*g.cc; ub=-2.*std::imag(U_c);
        const Complex U_CC(0.25*(uaa-ubb),-0.5*uab);
        const double U_CB=0.25*(uaa+ubb),U_cb=U_CB*g.cc_abs2;
        const Complex U_cc=g.ccc*U_C+g.cc*g.cc*U_CC;
        uaa=2*(U_cb+std::real(U_cc)); ubb=2*(U_cb-std::real(U_cc));
        // yy and zz keep the separately evaluated cancelling terms.
        const double uyy=ubb*p.cos2_phi+g.r_inv2*p.sin2_phi*(upp+g.r*ub)
                        +p.sin_2phi*g.r_inv2*(up-g.r*ubp);
        const double uzz=ubb*p.sin2_phi+g.r_inv2*p.cos2_phi*(upp+g.r*ub)
                        -p.sin_2phi*g.r_inv2*(up-g.r*ubp);
        const double value=uaa+uyy+uzz-data.q[index]*u0;
        // FAC is unparenthesized in the original: multiply value first, then
        // six factors left-to-right. Do NOT multiply by a precomputed FAC.
        output[index]=value*g.sin_al*g.sin_be*g.sin_al*g.sin_be*g.sin_al*g.sin_be;
    }
}
void CpuJacobianCache::invalidate() noexcept { ready_=false; }
void CpuJacobianCache::reset() noexcept { invalidate(); impl_.reset(); preparations_=geometry_builds_=0; }
bool CpuJacobianCache::ready() const noexcept { return ready_; }
unsigned long long CpuJacobianCache::preparations() const noexcept { return preparations_; }
unsigned long long CpuJacobianCache::geometry_builds() const noexcept { return geometry_builds_; }
