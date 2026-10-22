#ifndef AMSS_CPU_SPECTRAL_TRANSFORMS_H
#define AMSS_CPU_SPECTRAL_TRANSFORMS_H

// FFTW-backed replacements for TwoPunctures::chebft_Zeros and fourft.
// inv == 0 converts collocation values to the ORIGINAL packed coefficients;
// inv == 1 converts those coefficients back to collocation values. The Fourier
// layout is [a_0, ..., a_(n/2), b_1, ..., b_(n/2-1)]. Both APIs are in-place.
// Chebyshev supports n >= 1; Fourier requires even n >= 2. Invalid arguments
// throw before modifying u. Plans and aligned scratch are cached by length in
// each calling thread; FFTW execution itself uses the serial FFTW library.
// Planning/allocation/destruction are serialized; execution has no global lock.
// No fftw_cleanup() is called: it could invalidate another thread's plans.
class CpuSpectralTransforms {
public:
    static void cheb_zeros(double* u, int n, int inv);
    static void fourier(double* u, int n, int inv);
};

#endif
