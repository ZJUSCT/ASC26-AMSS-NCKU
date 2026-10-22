#include "CudaSpectral.h"
#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr double spectral_pi = 3.14159265358979323846264338328;
void checked(cudaError_t err, const char* operation) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("CudaSpectral ") + operation + ": " + cudaGetErrorString(err));
}

int requested_devices() {
    const char* setting = std::getenv("AMSS_TP_SPECTRAL_GPUS");
    if (!setting || std::strcmp(setting, "1") == 0) return 1;
    if (std::strcmp(setting, "2") == 0) return 2;
    throw std::invalid_argument("AMSS_TP_SPECTRAL_GPUS must be 1 or 2");
}

struct RestoreDevice {
    int previous;
    explicit RestoreDevice(int device) : previous(device) {}
    ~RestoreDevice() { cudaSetDevice(previous); }
};

// Build separate tables because the original forward and inverse expressions
// use different parenthesization. Host libm and the original serial sum order
// avoid introducing GPU trigonometric approximation or reduction-tree error.
std::vector<double> cheb_tables(int n) {
    std::vector<double> table(2 * n * n);
    const double pion = spectral_pi / n;
    for (int j = 0; j < n; ++j)
        for (int k = 0; k < n; ++k) {
            table[j * n + k] = std::cos(pion * j * (k + 0.5));
            table[n * n + j * n + k] = std::cos(pion * (j + 0.5) * k);
        }
    return table;
}
std::vector<double> fourier_tables(int n) {
    std::vector<double> table(2 * n * n);
    const double pi_fac = spectral_pi * (1.0 / (n / 2));
    for (int j = 0; j < n; ++j) {
        const double x1 = pi_fac * j;
        for (int k = 0; k < n; ++k) {
            const double x = x1 * k;
            table[j * n + k] = std::cos(x);
            table[n * n + j * n + k] = std::sin(x);
        }
    }
    return table;
}

// The AB geometry is independent of phi and occupies only n1*n2 records.
// Host libm/std::complex reproduce the constants used by the CPU formulas;
// no device transcendental approximations are introduced by the point kernel.
struct JacobianGeometry {
    double am1, ax, axx, br, brr;
    double cc_real, cc_imag, ccc_real, ccc_imag, cc_abs2;
    double x, r, r_inv, r_inv2, sin_al, sin_be;
};
struct JacobianPhi {
    double sin_phi, cos_phi, sin2_phi, cos2_phi, sin_2phi;
};
struct JacobianPotential {
    double r_plus, r_minus, by_kk;
};

void validate_jacobian_shape(int nvar, int n1, int n2, int n3) {
    if (nvar != 1 || n1 < 2 || n2 < 2 || n3 < 2 || n3 % 2 ||
        n1 > 512 || n2 > 512 || n3 > 512 ||
        static_cast<long long>(n1) * n2 * n3 > INT_MAX / 10)
        throw std::invalid_argument("CudaSpectral Jacobian requires nvar=1, dimensions 2..512, even nphi, and <= INT_MAX/10 points");
    if (requested_devices() != 1)
        throw std::invalid_argument("CudaSpectral Jacobian requires AMSS_TP_SPECTRAL_GPUS=1");
}

void validate_jacobian_parameters(const CudaSpectral::JacobianParameters& p) {
    if (!std::isfinite(p.b) || p.b <= 0 ||
        !std::isfinite(p.mass_plus) || !std::isfinite(p.mass_minus))
        throw std::invalid_argument("CudaSpectral Jacobian requires finite parameters and b>0");
    for (int k = 0; k < 3; ++k)
        if (!std::isfinite(p.momentum_plus[k]) || !std::isfinite(p.momentum_minus[k]) ||
            !std::isfinite(p.spin_plus[k]) || !std::isfinite(p.spin_minus[k]))
            throw std::invalid_argument("CudaSpectral Jacobian requires finite P and S");
}

bool same_double(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}
bool same_geometry_parameters(const CudaSpectral::JacobianParameters& a,
                              const CudaSpectral::JacobianParameters& b) {
    if (!same_double(a.b, b.b)) return false;
    for (int k = 0; k < 3; ++k)
        if (!same_double(a.momentum_plus[k], b.momentum_plus[k]) ||
            !same_double(a.momentum_minus[k], b.momentum_minus[k]) ||
            !same_double(a.spin_plus[k], b.spin_plus[k]) ||
            !same_double(a.spin_minus[k], b.spin_minus[k])) return false;
    // Masses are intentionally absent from the geometry key. They are used
    // afresh on EVERY prepare call, including when u0 has the same address.
    return true;
}

// This is the original BY_KKofxyz expression and loop order, evaluated once
// per geometry rather than once per point of every Jacobian application.
double jacobian_by_kk(double x, double y, double z,
                      const CudaSpectral::JacobianParameters& p) {
    const double r2_plus = (x - p.b) * (x - p.b) + y * y + z * z;
    const double r2_minus = (x + p.b) * (x + p.b) + y * y + z * z;
    const double r_plus = std::sqrt(r2_plus), r_minus = std::sqrt(r2_minus);
    const double r3_plus = r_plus * r2_plus, r3_minus = r_minus * r2_minus;
    const double n_plus[] = {(x - p.b) / r_plus, y / r_plus, z / r_plus};
    const double n_minus[] = {(x + p.b) / r_minus, y / r_minus, z / r_minus};
    double np_pp = 0, nm_pm = 0;
    for (int i = 0; i < 3; ++i) {
        np_pp += n_plus[i] * p.momentum_plus[i];
        nm_pm += n_minus[i] * p.momentum_minus[i];
    }
    const double np_sp[] = {
        n_plus[1] * p.spin_plus[2] - n_plus[2] * p.spin_plus[1],
        n_plus[2] * p.spin_plus[0] - n_plus[0] * p.spin_plus[2],
        n_plus[0] * p.spin_plus[1] - n_plus[1] * p.spin_plus[0]};
    const double nm_sm[] = {
        n_minus[1] * p.spin_minus[2] - n_minus[2] * p.spin_minus[1],
        n_minus[2] * p.spin_minus[0] - n_minus[0] * p.spin_minus[2],
        n_minus[0] * p.spin_minus[1] - n_minus[1] * p.spin_minus[0]};
    double sum = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double aij =
                +1.5 * (p.momentum_plus[i] * n_plus[j] + p.momentum_plus[j] * n_plus[i] + np_pp * n_plus[i] * n_plus[j]) / r2_plus
                + 1.5 * (p.momentum_minus[i] * n_minus[j] + p.momentum_minus[j] * n_minus[i] + nm_pm * n_minus[i] * n_minus[j]) / r2_minus
                - 3.0 * (np_sp[i] * n_plus[j] + np_sp[j] * n_plus[i]) / r3_plus
                - 3.0 * (nm_sm[i] * n_minus[j] + nm_sm[j] * n_minus[i]) / r3_minus;
            if (i == j) aij -= +1.5 * (np_pp / r2_plus + nm_pm / r2_minus);
            sum += aij * aij;
        }
    return sum;
}

void jacobian_geometry(int na, int nb, int np,
                       const CudaSpectral::JacobianParameters& parameters,
                       std::vector<JacobianGeometry>& geometry,
                       std::vector<JacobianPhi>& phi,
                       std::vector<JacobianPotential>& potential) {
    geometry.resize(size_t(na) * nb);
    phi.resize(np);
    potential.resize(size_t(na) * nb * np);
    const double half_pi = 1.57079632679489661923132169164;
    for (int j = 0; j < nb; ++j)
        for (int i = 0; i < na; ++i) {
            const double al = half_pi * (2 * i + 1) / na;
            const double be = half_pi * (2 * j + 1) / nb;
            const double a = -std::cos(al), b = -std::cos(be), at = 0.5 * (a + 1);
            const double x = 2 * std::atanh(at), r = half_pi + 2 * std::atan(b);
            const std::complex<double> c_big(x, r);
            const std::complex<double> c = std::cosh(c_big) * parameters.b;
            const std::complex<double> c_c_big = std::sinh(c_big) * parameters.b;
            const std::complex<double> cc = std::complex<double>(1, 0) / c_c_big;
            const std::complex<double> ccc = -cc * cc * cc * c;
            JacobianGeometry& g = geometry[i + na * j];
            g.am1 = a - 1;
            g.ax = 1 - at * at;
            g.axx = -at * g.ax;
            g.br = 0.5 * (1 + b * b);
            g.brr = b * g.br;
            g.cc_real = std::real(cc); g.cc_imag = std::imag(cc);
            g.ccc_real = std::real(ccc); g.ccc_imag = std::imag(ccc);
            g.cc_abs2 = std::abs(cc); g.cc_abs2 = g.cc_abs2 * g.cc_abs2;
            g.x = std::real(c); g.r = std::imag(c);
            g.r_inv = 1 / g.r; g.r_inv2 = g.r_inv * g.r_inv;
            g.sin_al = std::sin(al); g.sin_be = std::sin(be);
        }
    for (int k = 0; k < np; ++k) {
        const double angle = 2. * spectral_pi * k / np;
        JacobianPhi& p = phi[k];
        p.sin_phi = std::sin(angle); p.cos_phi = std::cos(angle);
        p.sin2_phi = p.sin_phi * p.sin_phi;
        p.cos2_phi = p.cos_phi * p.cos_phi;
        p.sin_2phi = 2 * p.sin_phi * p.cos_phi;
        for (int ij = 0; ij < na * nb; ++ij) {
            const JacobianGeometry& g = geometry[ij];
            const double y = g.r * p.cos_phi, z = g.r * p.sin_phi;
            JacobianPotential& v = potential[ij + na * nb * k];
            v.r_plus = std::sqrt((g.x - parameters.b) * (g.x - parameters.b) + y * y + z * z);
            v.r_minus = std::sqrt((g.x + parameters.b) * (g.x + parameters.b) + y * y + z * z);
            v.by_kk = jacobian_by_kk(g.x, y, z, parameters);
            if (!std::isfinite(v.r_plus) || !std::isfinite(v.r_minus) ||
                !std::isfinite(v.by_kk) || !std::isfinite(g.cc_abs2) ||
                !std::isfinite(g.ccc_real) || !std::isfinite(g.ccc_imag) ||
                !std::isfinite(g.r_inv2))
                throw std::invalid_argument("CudaSpectral Jacobian nonfinite geometry");
        }
    }
}

__device__ void chder_serial(const double* c, double* d, int n) {
    d[n] = 0.0;
    d[n - 1] = 0.0;
    for (int j = n - 2; j >= 0; --j)
        d[j] = d[j + 2] + 2 * (j + 1) * c[j + 1];
}
__device__ double cheb_inverse(const double* c, const double* row, int n) {
    double sum = -0.5 * c[0];
    int sign = 1;
    for (int k = 0; k < n; ++k) {
        sum += c[k] * row[k] * sign;
        sign = -sign;
    }
    return sum;
}

// A block owns one spectral line. Output coordinates run in parallel, but
// each dot product and coefficient recurrence preserve the original order.
template<int Axis>
__global__ void cheb_pass(double* fields, int total, int nvar, int n1, int n2,
                          int n3, const double* table, int phi_begin) {
    const int n = Axis == 0 ? n1 : n2;
    const int t = threadIdx.x;
    const int ivar = blockIdx.x % nvar;
    const int line = blockIdx.x / nvar;
    const int other = line % (Axis == 0 ? n2 : n1);
    const int k = phi_begin + line / (Axis == 0 ? n2 : n1);
    const int stride = Axis == 0 ? nvar : nvar * n1;
    const int base = Axis == 0 ? ivar + nvar * n1 * (other + n2 * k)
                               : ivar + nvar * (other + n1 * n2 * k);
    extern __shared__ double work[];
    double* p = work;
    double* c = p + n + 1;
    double* dp = c + n + 1;
    double* d2p = dp + n + 1;
    double* q = d2p + n + 1;
    double* cq = q + n + 1;
    double* dq = cq + n + 1;
    if (t < n) {
        p[t] = fields[base + stride * t];
        if (Axis == 1) q[t] = fields[total + base + stride * t];
    }
    __syncthreads();
    if (t < n) {
        double sum = 0.0, sumq = 0.0;
        for (int x = 0; x < n; ++x) {
            const double co = table[t * n + x];
            sum += p[x] * co;
            if (Axis == 1) sumq += q[x] * co;
        }
        const int sign = (t % 2 == 0) ? 1 : -1;
        c[t] = (2.0 / n) * sum * sign;
        if (Axis == 1) cq[t] = (2.0 / n) * sumq * sign;
    }
    __syncthreads();
    if (t == 0) {
        chder_serial(c, dp, n);
        chder_serial(dp, d2p, n);
        if (Axis == 1) chder_serial(cq, dq, n);
    }
    __syncthreads();
    if (t < n) {
        const int idx = base + stride * t;
        const double* row = table + n * n + t * n;
        fields[(Axis == 0 ? 1 : 2) * total + idx] = cheb_inverse(dp, row, n);
        fields[(Axis == 0 ? 4 : 7) * total + idx] = cheb_inverse(d2p, row, n);
        if (Axis == 1) fields[5 * total + idx] = cheb_inverse(dq, row, n);
    }
}

__device__ double fourier_inverse(const double* c, const double* co,
                                   const double* si, int n, int coordinate) {
    const int m = n / 2;
    const int sign = (coordinate % 2 == 0) ? 1 : -1;
    double value = 0.5 * (c[0] + c[m] * sign);
    for (int l = 1; l < m; ++l)
        value += c[l] * co[l] + c[l + m] * si[l];
    return value;
}
__global__ void fourier_pass(double* fields, int total, int nvar, int n1,
                             int n2, int n, const double* table, int line_begin) {
    const int t = threadIdx.x, m = n / 2;
    const int base = line_begin + blockIdx.x;  // contiguous (ivar,i,j) lines
    const int stride = nvar * n1 * n2;
    const double fac = 1.0 / m;
    extern __shared__ double work[];
    double* p = work;
    double* q = p + n + 1;
    double* r = q + n + 1;
    double* cp = r + n + 1;
    double* cq = cp + n + 1;
    double* cr = cq + n + 1;
    double* dp = cr + n + 1;
    double* d2p = dp + n + 1;
    double* dq = d2p + n + 1;
    double* dr = dq + n + 1;
    if (t < n) {
        p[t] = fields[base + stride * t];
        q[t] = fields[total + base + stride * t];
        r[t] = fields[2 * total + base + stride * t];
    }
    __syncthreads();
    if (t <= m) {
        double ap = 0.0, aq = 0.0, ar = 0.0;
        double bp = 0.0, bq = 0.0, br = 0.0;
        for (int k = 0; k < n; ++k) {
            const double co = table[t * n + k];
            ap += fac * p[k] * co;
            aq += fac * q[k] * co;
            ar += fac * r[k] * co;
            if (t > 0 && t < m) {
                const double si = table[n * n + t * n + k];
                bp += fac * p[k] * si;
                bq += fac * q[k] * si;
                br += fac * r[k] * si;
            }
        }
        cp[t] = ap; cq[t] = aq; cr[t] = ar;
        if (t > 0 && t < m) {
            cp[t + m] = bp; cq[t + m] = bq; cr[t + m] = br;
        }
    }
    __syncthreads();
    if (t == 0) {
        dp[0] = dp[m] = dq[0] = dq[m] = dr[0] = dr[m] = 0.0;
        d2p[0] = 0.0;
        d2p[m] = -cp[m] * (m * m);
    }
    if (t > 0 && t < m) {
        dp[t] = cp[t + m] * t; dp[t + m] = -cp[t] * t;
        dq[t] = cq[t + m] * t; dq[t + m] = -cq[t] * t;
        dr[t] = cr[t + m] * t; dr[t + m] = -cr[t] * t;
        d2p[t] = -cp[t] * (t * t); d2p[t + m] = -cp[t + m] * (t * t);
    }
    __syncthreads();
    if (t < n) {
        const double* co = table + t * n;
        const double* si = table + n * n + t * n;
        const int idx = base + stride * t;
        fields[3 * total + idx] = fourier_inverse(dp, co, si, n, t);
        fields[9 * total + idx] = fourier_inverse(d2p, co, si, n, t);
        fields[6 * total + idx] = fourier_inverse(dq, co, si, n, t);
        fields[8 * total + idx] = fourier_inverse(dr, co, si, n, t);
    }
}

struct DeviceComplex { double real, imag; };
__device__ DeviceComplex complex_product(DeviceComplex a, DeviceComplex b) {
    return {a.real * b.real - a.imag * b.imag,
            a.real * b.imag + a.imag * b.real};
}

// Retain the original three coordinate transforms and Cartesian trace.
// In particular, do not cancel the mixed terms algebraically or pre-multiply
// FAC: the original unparenthesized FAC macro forms a six-step product with
// the equation value. Compile with --fmad=false, as for the spectral passes.
__global__ void jacobian_point_pass(double* fields, int total, int ab_points,
                                    const JacobianGeometry* geometry,
                                    const JacobianPhi* phi, const double* q) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const JacobianGeometry g = geometry[index % ab_points];
    const JacobianPhi p = phi[index / ab_points];
    const double v0 = fields[index], va = fields[total + index];
    const double vb = fields[2 * total + index], vp = fields[3 * total + index];
    const double u0 = g.am1 * v0;
    double ua = v0 + g.am1 * va, ub = g.am1 * vb, up = g.am1 * vp;
    double uaa = 2 * va + g.am1 * fields[4 * total + index];
    double uab = vb + g.am1 * fields[5 * total + index];
    double uap = vp + g.am1 * fields[6 * total + index];
    double ubb = g.am1 * fields[7 * total + index];
    double ubp = g.am1 * fields[8 * total + index];
    const double upp = g.am1 * fields[9 * total + index];

    // AB_To_XR: update second derivatives before first derivatives.
    uaa = g.ax * g.ax * uaa + g.axx * ua;
    uab = g.ax * g.br * uab;
    uap = g.ax * uap;
    ubb = g.br * g.br * ubb + g.brr * ub;
    ubp = g.br * ubp;
    ua = g.ax * ua;
    ub = g.br * ub;

    // C_To_c: the unused x-phi/xy/xz outputs are not materialized, but the
    // original complex products contributing to rr and r-phi are retained.
    const DeviceComplex cc = {g.cc_real, g.cc_imag};
    DeviceComplex uc = complex_product({0.5 * uap, -0.5 * ubp}, cc);
    ubp = -2. * uc.imag;
    const DeviceComplex u_big_c = {0.5 * ua, -0.5 * ub};
    uc = complex_product(u_big_c, cc);
    ub = -2. * uc.imag;
    const DeviceComplex u_big_cc = {0.25 * (uaa - ubb), -0.5 * uab};
    const double u_big_cb = 0.25 * (uaa + ubb);
    const double u_cb = u_big_cb * g.cc_abs2;
    const DeviceComplex first = complex_product({g.ccc_real, g.ccc_imag}, u_big_c);
    const DeviceComplex second = complex_product(complex_product(cc, cc), u_big_cc);
    const double u_cc_real = first.real + second.real;
    uaa = 2 * (u_cb + u_cc_real);
    ubb = 2 * (u_cb - u_cc_real);

    // rx3_To_xyz: compute yy and zz separately, including the cancelling terms.
    const double uyy = ubb * p.cos2_phi + g.r_inv2 * p.sin2_phi * (upp + g.r * ub)
                     + p.sin_2phi * g.r_inv2 * (up - g.r * ubp);
    const double uzz = ubb * p.sin2_phi + g.r_inv2 * p.cos2_phi * (upp + g.r * ub)
                     - p.sin_2phi * g.r_inv2 * (up - g.r * ubp);
    const double value = uaa + uyy + uzz - q[index] * u0;
    // All prior kernels have completed on the same stream; each point only
    // reads its own field entries, so field zero can safely hold the result.
    fields[index] = value * g.sin_al * g.sin_be * g.sin_al * g.sin_be * g.sin_al * g.sin_be;
}
} // namespace

struct CudaSpectral::Impl {
    struct DeviceBuffers {
        int device = 0;
        cudaStream_t stream = nullptr;
        double *fields = nullptr, *ta = nullptr, *tb = nullptr, *tp = nullptr;
        JacobianGeometry* jacobian_geometry = nullptr;
        JacobianPhi* jacobian_phi = nullptr;
        double* jacobian_q = nullptr;
        ~DeviceBuffers() {
            int previous = device;
            cudaGetDevice(&previous);
            cudaSetDevice(device);
            // Also drain pending transfers when apply() exits through an error.
            // Staging memory is released only after both device owners reset.
            if (stream) cudaStreamSynchronize(stream);
            // A partially failed initialization can still own table uploads
            // on the default stream, independently of the private stream.
            cudaStreamSynchronize(nullptr);
            cudaFree(fields); cudaFree(ta); cudaFree(tb); cudaFree(tp);
            if (jacobian_geometry) cudaFree(jacobian_geometry);
            if (jacobian_phi) cudaFree(jacobian_phi);
            if (jacobian_q) cudaFree(jacobian_q);
            if (stream) cudaStreamDestroy(stream);
            cudaSetDevice(previous);
        }
        void initialize(int ordinal, int total, const std::vector<double>* tables,
                        bool asynchronous) {
            device = ordinal;
            checked(cudaSetDevice(device), "select buffer device");
            if (asynchronous)
                checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create device stream");
            checked(cudaMalloc(&fields, 10 * size_t(total) * sizeof(double)), "allocate fields");
            double** destinations[] = {&ta, &tb, &tp};
            for (int i = 0; i < 3; ++i) {
                const size_t bytes = tables[i].size() * sizeof(double);
                checked(cudaMalloc(destinations[i], bytes), "allocate tables");
                checked(cudaMemcpy(*destinations[i], tables[i].data(), bytes,
                                   cudaMemcpyHostToDevice), "upload tables");
            }
            // Pageable H2D cudaMemcpy may return after host staging while the
            // transfer is still pending on the default stream. Nonblocking
            // streams have no implicit dependency on that stream: establish
            // completion before any later private-stream kernel reads tables.
            if (asynchronous)
                checked(cudaStreamSynchronize(nullptr), "complete tables before private-stream use");
        }
    };

    int nv = 0, na = 0, nb = 0, np = 0, total = 0, device = 0, count = 1;
    std::unique_ptr<DeviceBuffers> cards[2];
    double* staging = nullptr;
    bool jacobian_ready = false, jacobian_geometry_ready = false;
    unsigned long long jacobian_systems = 0;
    JacobianParameters jacobian_parameters{};
    std::vector<JacobianGeometry> host_geometry;
    std::vector<JacobianPhi> host_phi;
    std::vector<JacobianPotential> host_potential;
    std::vector<double> host_q;

    ~Impl() {
        cards[0].reset();
        cards[1].reset();
        if (staging) cudaFreeHost(staging);
    }

    void initialize(int nvar, int n1, int n2, int n3, int primary, int requested) {
        nv = nvar; na = n1; nb = n2; np = n3; total = nvar * n1 * n2 * n3;
        device = primary; count = requested;
        int ordinals[2] = {primary, primary};
        if (count == 2) {
            int available = 0;
            checked(cudaGetDeviceCount(&available), "count visible devices");
            if (available < 2)
                throw std::runtime_error("CudaSpectral AMSS_TP_SPECTRAL_GPUS=2 requires two visible CUDA devices");
            ordinals[1] = (primary + 1) % available;
            // Portable pinning permits async DMA from either CUDA context.
            checked(cudaHostAlloc(&staging, 10 * size_t(total) * sizeof(double),
                                  cudaHostAllocPortable), "allocate portable pinned staging");
        }
        const std::vector<double> tables[] = {cheb_tables(n1), cheb_tables(n2), fourier_tables(n3)};
        for (int i = 0; i < count; ++i) {
            cards[i].reset(new DeviceBuffers);
            cards[i]->initialize(ordinals[i], total, tables, count == 2);
        }
        checked(cudaSetDevice(primary), "restore device after initialization");
        if (count == 2) {
            int peer01 = 0, peer10 = 0;
            checked(cudaDeviceCanAccessPeer(&peer01, ordinals[0], ordinals[1]), "query peer 0 to 1");
            checked(cudaDeviceCanAccessPeer(&peer10, ordinals[1], ordinals[0]), "query peer 1 to 0");
            const int lines = nv * na * nb;
            std::printf("CUDA_SPECTRAL_DEVICES devices=2 ids=%d,%d transport=pinned_host "
                        "p2p_01=%d p2p_10=%d phi_slabs=%d,%d fourier_lines=%d,%d\n",
                        ordinals[0], ordinals[1], peer01, peer10,
                        np / 2, np - np / 2, lines / 2, lines - lines / 2);
        } else {
            std::printf("CUDA_SPECTRAL_DEVICES devices=1 ids=%d transport=local\n", primary);
        }
    }

    void apply_single(const double* d0, double** outputs) {
        DeviceBuffers& card = *cards[0];
        const size_t bytes = size_t(total) * sizeof(double);
        checked(cudaMemcpy(card.fields, d0, bytes, cudaMemcpyHostToDevice), "upload input");
        cheb_pass<0><<<nv * nb * np, ((na + 31) / 32) * 32, 7 * (na + 1) * sizeof(double)>>>
            (card.fields, total, nv, na, nb, np, card.ta, 0);
        checked(cudaGetLastError(), "launch A pass");
        cheb_pass<1><<<nv * na * np, ((nb + 31) / 32) * 32, 7 * (nb + 1) * sizeof(double)>>>
            (card.fields, total, nv, na, nb, np, card.tb, 0);
        checked(cudaGetLastError(), "launch B pass");
        fourier_pass<<<nv * na * nb, ((np + 31) / 32) * 32, 10 * (np + 1) * sizeof(double)>>>
            (card.fields, total, nv, na, nb, np, card.tp, 0);
        checked(cudaGetLastError(), "launch phi pass");
        for (int i = 0; i < 9; ++i)
            checked(cudaMemcpy(outputs[i], card.fields + size_t(i + 1) * total,
                               bytes, cudaMemcpyDeviceToHost), "download derivative");
    }

    void prepare_jacobian(const double* u0, const JacobianParameters& parameters) {
        jacobian_ready = false;
        DeviceBuffers& card = *cards[0];
        const bool rebuild = !jacobian_geometry_ready ||
            !same_geometry_parameters(jacobian_parameters, parameters);
        size_t uploaded = 0;
        if (rebuild) {
            jacobian_geometry(na, nb, np, parameters, host_geometry, host_phi, host_potential);
            const size_t geometry_bytes = host_geometry.size() * sizeof(JacobianGeometry);
            const size_t phi_bytes = host_phi.size() * sizeof(JacobianPhi);
            if (!card.jacobian_geometry)
                checked(cudaMalloc(&card.jacobian_geometry, geometry_bytes), "allocate Jacobian geometry");
            if (!card.jacobian_phi)
                checked(cudaMalloc(&card.jacobian_phi, phi_bytes), "allocate Jacobian phi geometry");
            checked(cudaMemcpy(card.jacobian_geometry, host_geometry.data(), geometry_bytes,
                               cudaMemcpyHostToDevice), "upload Jacobian geometry");
            checked(cudaMemcpy(card.jacobian_phi, host_phi.data(), phi_bytes,
                               cudaMemcpyHostToDevice), "upload Jacobian phi geometry");
            uploaded += geometry_bytes + phi_bytes;
        }
        // Do not cache on the u0 pointer: the Newton iterate commonly reuses
        // the same allocation. Both masses and every background value are
        // consumed again even when every geometry cache key is unchanged.
        host_q.resize(total);
        for (int i = 0; i < total; ++i) {
            const JacobianPotential& p = host_potential[i];
            const double psi = 1. + 0.5 * parameters.mass_plus / p.r_plus
                                  + 0.5 * parameters.mass_minus / p.r_minus + u0[i];
            const double psi2 = psi * psi, psi4 = psi2 * psi2, psi8 = psi4 * psi4;
            host_q[i] = 0.875 * p.by_kk / psi8;
            if (!std::isfinite(u0[i]) || !std::isfinite(psi8) || psi8 == 0 ||
                !std::isfinite(host_q[i]))
                throw std::invalid_argument("CudaSpectral Jacobian nonfinite background or potential");
        }
        const size_t bytes = size_t(total) * sizeof(double);
        if (!card.jacobian_q)
            checked(cudaMalloc(&card.jacobian_q, bytes), "allocate Jacobian potential");
        checked(cudaMemcpy(card.jacobian_q, host_q.data(), bytes,
                           cudaMemcpyHostToDevice), "upload current Jacobian potential");
        // Complete all uploads before prepare returns or cached host vectors
        // may be rewritten by the next prepare call (including an error path).
        checked(cudaStreamSynchronize(nullptr), "complete Jacobian preparation");
        jacobian_parameters = parameters;
        jacobian_geometry_ready = true;
        jacobian_ready = true;
        ++jacobian_systems;
        std::printf("CUDA_JACOBIAN_PREPARED system=%llu device=%d rows=%d geometry_rebuilt=%d q_refreshed=1 h2d_bytes=%zu\n",
                    jacobian_systems, device, total, int(rebuild), uploaded + bytes);
        if (jacobian_systems == 1)
            std::printf("CUDA_JACOBIAN_BACKEND backend=cuda_original_formula devices=1 primary=%d rows=%d per_apply_h2d_bytes=%zu per_apply_d2h_bytes=%zu\n",
                        device, total, bytes, bytes);
    }

    void apply_jacobian(const double* d0, double* output) {
        DeviceBuffers& card = *cards[0];
        const size_t bytes = size_t(total) * sizeof(double);
        checked(cudaMemcpy(card.fields, d0, bytes, cudaMemcpyHostToDevice), "upload Jacobian input");
        cheb_pass<0><<<nv * nb * np, ((na + 31) / 32) * 32, 7 * (na + 1) * sizeof(double)>>>
            (card.fields, total, nv, na, nb, np, card.ta, 0);
        checked(cudaGetLastError(), "launch Jacobian A pass");
        cheb_pass<1><<<nv * na * np, ((nb + 31) / 32) * 32, 7 * (nb + 1) * sizeof(double)>>>
            (card.fields, total, nv, na, nb, np, card.tb, 0);
        checked(cudaGetLastError(), "launch Jacobian B pass");
        fourier_pass<<<nv * na * nb, ((np + 31) / 32) * 32, 10 * (np + 1) * sizeof(double)>>>
            (card.fields, total, nv, na, nb, np, card.tp, 0);
        checked(cudaGetLastError(), "launch Jacobian phi pass");
        jacobian_point_pass<<<(total + 255) / 256, 256>>>
            (card.fields, total, na * nb, card.jacobian_geometry, card.jacobian_phi, card.jacobian_q);
        checked(cudaGetLastError(), "launch Jacobian original-formula point pass");
        checked(cudaMemcpy(output, card.fields, bytes, cudaMemcpyDeviceToHost), "download Jacobian result");
    }

    void synchronize_cards(const char* operation) {
        for (int i = 0; i < 2; ++i) {
            checked(cudaSetDevice(cards[i]->device), "select stream device");
            checked(cudaStreamSynchronize(cards[i]->stream), operation);
        }
    }

    void apply_dual(const double* d0, double** outputs) {
        const size_t bytes = size_t(total) * sizeof(double);
        const int lines = nv * na * nb;
        const int phi_begin[] = {0, np / 2};
        const int phi_count[] = {np / 2, np - np / 2};
        const int line_begin[] = {0, lines / 2};
        const int line_count[] = {lines / 2, lines - lines / 2};
        std::memcpy(staging, d0, bytes);

        // Both GPUs receive the input because a Fourier line spans all phi.
        // A/B need no exchange: each GPU owns complete A/B lines in its slabs.
        // Queue work on BOTH nonblocking streams before waiting on either one.
        const int cheb_fields[] = {1, 2, 4, 5, 7};
        for (int i = 0; i < 2; ++i) {
            DeviceBuffers& card = *cards[i];
            checked(cudaSetDevice(card.device), "select Chebyshev device");
            checked(cudaMemcpyAsync(card.fields, staging, bytes, cudaMemcpyHostToDevice,
                                    card.stream), "upload shared input asynchronously");
            cheb_pass<0><<<nv * nb * phi_count[i], ((na + 31) / 32) * 32,
                           7 * (na + 1) * sizeof(double), card.stream>>>
                (card.fields, total, nv, na, nb, np, card.ta, phi_begin[i]);
            checked(cudaGetLastError(), "launch partitioned A pass");
            cheb_pass<1><<<nv * na * phi_count[i], ((nb + 31) / 32) * 32,
                           7 * (nb + 1) * sizeof(double), card.stream>>>
                (card.fields, total, nv, na, nb, np, card.tb, phi_begin[i]);
            checked(cudaGetLastError(), "launch partitioned B pass");
            const size_t offset = size_t(lines) * phi_begin[i];
            const size_t slab_bytes = size_t(lines) * phi_count[i] * sizeof(double);
            for (int field : cheb_fields)
                checked(cudaMemcpyAsync(staging + size_t(field) * total + offset,
                                        card.fields + size_t(field) * total + offset,
                                        slab_bytes, cudaMemcpyDeviceToHost, card.stream),
                        "gather Chebyshev slab asynchronously");
        }
        synchronize_cards("complete Chebyshev slabs");

        // The two gathered dA/dB slabs now form full fields. Upload only each
        // device's missing slab, then partition complete Fourier lines. No peer
        // access or global peer-enable state is required on SYS/PCIe machines.
        const int phi_fields[] = {3, 6, 8, 9};
        for (int i = 0; i < 2; ++i) {
            DeviceBuffers& card = *cards[i];
            checked(cudaSetDevice(card.device), "select Fourier device");
            const int other = 1 - i;
            const size_t offset = size_t(lines) * phi_begin[other];
            const size_t slab_bytes = size_t(lines) * phi_count[other] * sizeof(double);
            for (int field = 1; field <= 2; ++field)
                checked(cudaMemcpyAsync(card.fields + size_t(field) * total + offset,
                                        staging + size_t(field) * total + offset,
                                        slab_bytes, cudaMemcpyHostToDevice, card.stream),
                        "exchange derivative slab asynchronously");
            fourier_pass<<<line_count[i], ((np + 31) / 32) * 32,
                           10 * (np + 1) * sizeof(double), card.stream>>>
                (card.fields, total, nv, na, nb, np, card.tp, line_begin[i]);
            checked(cudaGetLastError(), "launch partitioned phi pass");
            const size_t pitch = size_t(lines) * sizeof(double);
            const size_t width = size_t(line_count[i]) * sizeof(double);
            for (int field : phi_fields)
                checked(cudaMemcpy2DAsync(staging + size_t(field) * total + line_begin[i], pitch,
                                          card.fields + size_t(field) * total + line_begin[i], pitch,
                                          width, np, cudaMemcpyDeviceToHost, card.stream),
                        "gather Fourier lines asynchronously");
        }
        synchronize_cards("complete Fourier lines");
        for (int i = 0; i < 9; ++i)
            std::memcpy(outputs[i], staging + size_t(i + 1) * total, bytes);
    }
};

CudaSpectral::CudaSpectral() : impl_(nullptr) {}
CudaSpectral::~CudaSpectral() { delete impl_; }

void CudaSpectral::apply(int nvar, int n1, int n2, int n3, const double* d0,
                         double* d1, double* d2, double* d3, double* d11,
                         double* d12, double* d13, double* d22, double* d23, double* d33) {
    // These bounded dimensions also guarantee the kernels fit the default
    // 48 KiB shared-memory allowance and 512-thread block limit.
    if (nvar < 1 || n1 < 2 || n2 < 2 || n3 < 2 || n3 % 2 ||
        n1 > 512 || n2 > 512 || n3 > 512 ||
        static_cast<long long>(nvar) * n1 * n2 * n3 > INT_MAX / 10)
        throw std::invalid_argument("CudaSpectral requires positive nvar, dimensions 2..512, even nphi, and <= INT_MAX/10 points");
    double* outputs[] = {d1, d2, d3, d11, d12, d13, d22, d23, d33};
    if (!d0) throw std::invalid_argument("CudaSpectral null input");
    for (double* output : outputs)
        if (!output) throw std::invalid_argument("CudaSpectral null output");
    const int count = requested_devices();
    int device;
    checked(cudaGetDevice(&device), "get current device");
    RestoreDevice restore(device);
    if (!impl_ || impl_->nv != nvar || impl_->na != n1 || impl_->nb != n2 ||
        impl_->np != n3 || impl_->device != device || impl_->count != count) {
        std::unique_ptr<Impl> replacement(new Impl);
        replacement->initialize(nvar, n1, n2, n3, device, count);
        delete impl_;
        impl_ = replacement.release();
    }
    try {
        if (count == 1) impl_->apply_single(d0, outputs);
        else impl_->apply_dual(d0, outputs);
    } catch (...) {
        // A failed async launch/copy must not leave work using pinned memory
        // after apply() returns, nor leave a poisoned workspace for a retry.
        delete impl_;
        impl_ = nullptr;
        throw;
    }
}

void CudaSpectral::prepare_jacobian(int nvar, int n1, int n2, int n3,
                                     const double* background_u0,
                                     const JacobianParameters& parameters) {
    if (impl_) impl_->jacobian_ready = false;
    try {
        validate_jacobian_shape(nvar, n1, n2, n3);
        validate_jacobian_parameters(parameters);
        if (!background_u0)
            throw std::invalid_argument("CudaSpectral Jacobian null background");
        int device;
        checked(cudaGetDevice(&device), "get current device for Jacobian preparation");
        RestoreDevice restore(device);
        if (!impl_ || impl_->nv != nvar || impl_->na != n1 || impl_->nb != n2 ||
            impl_->np != n3 || impl_->device != device || impl_->count != 1) {
            std::unique_ptr<Impl> replacement(new Impl);
            replacement->initialize(nvar, n1, n2, n3, device, 1);
            delete impl_;
            impl_ = replacement.release();
        }
        impl_->prepare_jacobian(background_u0, parameters);
    } catch (...) {
        // DeviceBuffers drains work before releasing device storage, and Impl
        // destroys the owners before its host cache. A failed upload can never
        // retain a DMA reader of host_q/geometry after this call returns.
        delete impl_;
        impl_ = nullptr;
        throw;
    }
}

void CudaSpectral::apply_jacobian(int nvar, int n1, int n2, int n3,
                                   const double* d0, double* output) {
    try {
        validate_jacobian_shape(nvar, n1, n2, n3);
        if (!d0 || !output)
            throw std::invalid_argument("CudaSpectral Jacobian null input or output");
        if (!impl_ || !impl_->jacobian_ready)
            throw std::logic_error("CudaSpectral Jacobian requires successful preparation for the current linear system");
        int device;
        checked(cudaGetDevice(&device), "get current device for Jacobian application");
        RestoreDevice restore(device);
        if (impl_->nv != nvar || impl_->na != n1 || impl_->nb != n2 ||
            impl_->np != n3 || impl_->device != device || impl_->count != 1)
            throw std::logic_error("CudaSpectral Jacobian dimensions/device changed; prepare again");
        impl_->apply_jacobian(d0, output);
    } catch (...) {
        delete impl_;
        impl_ = nullptr;
        throw;
    }
}
