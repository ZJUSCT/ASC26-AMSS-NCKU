
#ifndef MISC_H
#define MISC_H

#ifdef newc
#include <algorithm>
#include <functional>
#include <vector>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <complex>
using namespace std;
#else
#include <iostream.h>
#include <iomanip.h>
#include <fstream.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <complex.h>
#endif

#include <mpi.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace misc
{
    inline string &lTrim(string &ss)
    {
        string::iterator p = find_if(ss.begin(), ss.end(), not1(ptr_fun<int, int>(isspace)));
        ss.erase(ss.begin(), p);
        return ss;
    }
    inline string &rTrim(string &ss)
    {
        string::reverse_iterator p = find_if(ss.rbegin(), ss.rend(), not1(ptr_fun<int, int>(isspace)));
        ss.erase(p.base(), ss.end());
        return ss;
    }
    inline string &Trim(string &st)
    {
        lTrim(rTrim(st));
        return st;
    }

    template <typename T>
    void swap(T &a, T &b)
    {
        T c = a;
        a = b;
        b = c;
    }
    void tillherecheck(int myrank);
    void tillherecheck(const char str[]);
    void tillherecheck(MPI_Comm Comm_here, int out_rank, const char str[]);
    void tillherecheck(MPI_Comm Comm_here, int out_rank, const string str);
    int parse_parts(string str, string &sgrp, string &skey, string &sval, int &ind);
    int parse_parts(string str, string &sgrp, string &skey, string &sval, int &ind1, int &ind2);
    int parse_parts(string str, string &sgrp, string &skey, string &sval, int &ind1, int &ind2, int &ind3);
    void gaulegf(float x1, float x2, float *x, float *w, int n);
    complex<float> gaulegf(float x1, float x2, int n, complex<float> fun(float x));
    void inversearray(float *aa, int NN);
    float fact(int N);
    float Wigner_d_function(int l, int m, int s, float costheta);
    int num_of_str(char *c);
    void TVDrungekutta3(const int N, const float dT, float *f0, float *f1, float *f_rhs, const int RK4);
    void rungekutta4(const int N, const float dT, float *f0, float *f1, float *f_rhs, const int RK4);
    void rungekutta4(const float dT, const std::vector<float> &f0,
                     std::vector<float> &f1, std::vector<float> &f_rhs, const int RK4);
    void dividBlock(const int DIM, int *shape_here, float *bbox_here, const int pices, float *picef, int *shape_res, float *bbox_res, const int min_width);
    void swapvector(std::vector<float> &f0, std::vector<float> &f1);
    complex<float> complex_gamma(complex<float> z);
    complex<float> KummerComplex(const complex<float> a, const complex<float> b, complex<float> x);
#if 0 
complex<float> First_Bessel(const complex<float> a,complex<float> x);
#else
    complex<float> First_Bessel(float a, complex<float> x);
#endif
    complex<float> Rec_Int(const float xmin, const float xmax, complex<float> fun(float x));
    complex<float> Simpson_Int(const float xmin, const float xmax, complex<float> fun(float x));
    complex<float> Simpson3o8_Int(const float xmin, const float xmax, complex<float> fun(float x));
    complex<float> Gauss_Int(const float xmin, const float xmax, complex<float> fun(float x));

    void FFT(short int dir, long m, float *x, float *y);
    void Low_Pass_Filt(const int NN, float *a);
    void polyinterp(float t, float &rr, float *ti, float *ri, const int ORD);
    void polyinterp_d1(float t, float &rr, float *ti, float *ri, const int ORD);
    void next2power(long int Nin, long int &Nout, int &M);
    int MYpow2(int i);

#ifdef __CUDACC__
    __device__ __forceinline__ float wigner_d_device(int l, int m, int s, float costheta);
#endif
}
#endif /* MISC_H */
