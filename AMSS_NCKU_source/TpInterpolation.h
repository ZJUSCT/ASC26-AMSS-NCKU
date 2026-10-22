#ifndef AMSS_TP_INTERPOLATION_H
#define AMSS_TP_INTERPOLATION_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

// Instance-owned caches for point queries. The table path retains the original
// transform/evaluation summation order. The tensor-weight path is the same
// linear functional in real arithmetic but changes floating-point ordering.
class TpInterpolation {
    static constexpr double pi() { return 3.14159265358979323846264338328; }
    int na_ = 0, nb_ = 0, np_ = 0;
    std::vector<double> ca_, cb_, fc_, fs_, scratch_, coefficients_, middle_, last_;
    struct Point {
        double a, b, phi;
        std::vector<double> wa, wb, wp;
    };
    std::vector<Point> points_; // bounded: callers need not use fixed positions

    static std::vector<double> cheb_table(int n) {
        std::vector<double> table(std::size_t(n)*n);
        const double pion = pi()/n;
        for (int j=0; j<n; ++j)
            for (int k=0; k<n; ++k)
                table[std::size_t(j)*n+k] = std::cos(pion*j*(k+0.5));
        return table;
    }
    void dimensions(int na, int nb, int np) {
        if (na==na_ && nb==nb_ && np==np_) return;
        // Prepare replacements before invalidating an existing usable cache.
        auto ca=cheb_table(na), cb=cheb_table(nb);
        const int m=np/2;
        std::vector<double> fc(std::size_t(m+1)*np), fs(fc.size());
        const double fac=1.0/m, pi_fac=pi()*fac;
        for (int l=0; l<=m; ++l) {
            const double x1=pi_fac*l;
            for (int k=0; k<np; ++k) {
                const double x=x1*k;
                fc[std::size_t(l)*np+k]=std::cos(x);
                fs[std::size_t(l)*np+k]=std::sin(x);
            }
        }
        std::vector<double> scratch(std::max(na,std::max(nb,np))), coefficients(scratch.size());
        std::vector<double> middle(std::size_t(nb)*np), last(np);
        scratch_.swap(scratch); coefficients_.swap(coefficients);
        middle_.swap(middle); last_.swap(last);
        ca_.swap(ca); cb_.swap(cb); fc_.swap(fc); fs_.swap(fs);
        points_.clear(); na_=na; nb_=nb; np_=np;
    }
    void cheb(double* values, int n, const std::vector<double>& table) {
        const double fac=2.0/n;
        int sign=1;
        for (int j=0; j<n; ++j) {
            double sum=0.0;
            for (int k=0; k<n; ++k)
                sum += values[k]*table[std::size_t(j)*n+k];
            coefficients_[j]=fac*sum*sign;
            sign=-sign;
        }
        std::copy(coefficients_.begin(),coefficients_.begin()+n,values);
    }
    static double chebev(const double* values, int n, double x) {
        double d=0.0, dp1=0.0, dp2;
        const double y=2*(x-0.5*(-1.0+1.0))/(1.0-(-1.0));
        for (int j=n-1; j>=1; --j) {
            dp2=dp1; dp1=d; d=2*y*dp1-dp2+values[j];
        }
        return y*d-dp1+0.5*values[0];
    }
    void fourier(double* values) {
        const int m=np_/2;
        const double fac=1.0/m;
        for (int l=0; l<=m; ++l) {
            double a=0.0, b=0.0;
            for (int k=0; k<np_; ++k) {
                a += fac*values[k]*fc_[std::size_t(l)*np_+k];
                if (l>0 && l<m) b += fac*values[k]*fs_[std::size_t(l)*np_+k];
            }
            coefficients_[l]=a;
            if (l>0 && l<m) coefficients_[l+m]=b;
        }
        std::copy(coefficients_.begin(),coefficients_.begin()+np_,values);
    }
    static double fourev(const double* values, int n, double phi) {
        const int m=n/2;
        double result=0.5*(values[0]+values[m]*std::cos(phi*m));
        for (int l=1; l<m; ++l) {
            const double x=phi*l;
            result += values[l]*std::cos(x)+values[m+l]*std::sin(x);
        }
        return result;
    }
    std::vector<double> cheb_weights(int n, double x, const std::vector<double>& table) {
        std::vector<double> weights(n);
        for (int i=0; i<n; ++i) {
            std::fill(scratch_.begin(),scratch_.end(),0.0); scratch_[i]=1.0;
            cheb(scratch_.data(),n,table);
            weights[i]=chebev(scratch_.data(),n,x);
        }
        return weights;
    }
    const Point& point(double a, double b, double phi) {
        for (const auto& p: points_)
            if (p.a==a && p.b==b && p.phi==phi) return p;
        Point p{a,b,phi,cheb_weights(na_,a,ca_),cheb_weights(nb_,b,cb_),{}};
        p.wp.resize(np_);
        for (int k=0; k<np_; ++k) {
            std::fill(scratch_.begin(),scratch_.end(),0.0); scratch_[k]=1.0;
            fourier(scratch_.data()); p.wp[k]=fourev(scratch_.data(),np_,phi);
        }
        if (points_.size()==8) points_.erase(points_.begin());
        points_.push_back(std::move(p));
        return points_.back();
    }
public:
    double evaluate(const double* values, int ivar, int nv, int na, int nb, int np,
                    double a, double b, double phi, bool weights) {
        if (!values || nv<1 || ivar<0 || ivar>=nv || na<2 || nb<2 || np<2 || np%2 ||
            na>512 || nb>512 || np>512 || !std::isfinite(a) || !std::isfinite(b) ||
            !std::isfinite(phi) || std::abs(a)>1 || std::abs(b)>1)
            throw std::invalid_argument("TpInterpolation: invalid field, dimensions, or point");
        dimensions(na,nb,np);
        if (weights) {
            const auto& p=point(a,b,phi);
            for (int k=0; k<np; ++k) {
                double sum_b=0.0;
                for (int j=0; j<nb; ++j) {
                    double sum_a=0.0;
                    const std::size_t base=std::size_t(nv)*na*(j+nb*k)+ivar;
                    for (int i=0; i<na; ++i) sum_a += values[base+std::size_t(nv)*i]*p.wa[i];
                    sum_b += sum_a*p.wb[j];
                }
                last_[k]=sum_b;
            }
            double sum=0.0;
            for (int k=0; k<np; ++k) sum += last_[k]*p.wp[k];
            return sum;
        }
        for (int k=0; k<np; ++k) {
            for (int j=0; j<nb; ++j) {
                const std::size_t base=std::size_t(nv)*na*(j+nb*k)+ivar;
                for (int i=0; i<na; ++i) scratch_[i]=values[base+std::size_t(nv)*i];
                cheb(scratch_.data(),na,ca_);
                middle_[std::size_t(j)*np+k]=chebev(scratch_.data(),na,a);
            }
        }
        for (int k=0; k<np; ++k) {
            for (int j=0; j<nb; ++j) scratch_[j]=middle_[std::size_t(j)*np+k];
            cheb(scratch_.data(),nb,cb_);
            last_[k]=chebev(scratch_.data(),nb,b);
        }
        fourier(last_.data());
        return fourev(last_.data(),np,phi);
    }
};
#endif
