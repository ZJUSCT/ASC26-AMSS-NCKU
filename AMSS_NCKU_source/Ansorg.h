
#ifndef Ansorg_H
#define Ansorg_H

#ifdef newc
#include <iostream>
#include <iomanip>
#include <fstream>
#include <cstdlib>
#include <string>
#include <cmath>
using namespace std;
#else
#include <iostream.h>
#include <iomanip.h>
#include <fstream.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#endif

#include <mpi.h>

#define PI M_PI

class Ansorg
{
protected:
  int n1, n2, n3, ntotal;
  int order;
  float *coordA, *coordB, *coordphi;
  int ps_rxx, ps_rxy, ps_ryx, ps_ryy;
  float ps_b, ps_dx;
  float PIh;
  float *pu_ps;
  int myrank;

public:
  Ansorg(char *filename, int orderi);
  ~Ansorg();
  float ps_u_at_xyz(float x, float y, float z);
  void set_ABp();
  void xyz_to_ABp(float x, float y, float z,
                  float *A, float *B, float *phi);
  float interpolate_tri_bar(float x, float y, float z,
                             int n1, int n2, int n3,
                             float *x1, float *x2, float *x3, float *yp);
  int find_point_bisection(float x, int n, float *xp, int o);
  void barycentric_omega(int n, int s, float *x, float *omega);
  float barycentric(float x0, int n, int s, float *x, float *y,
                     float *omega);
};
#endif /* Ansorg_H */
