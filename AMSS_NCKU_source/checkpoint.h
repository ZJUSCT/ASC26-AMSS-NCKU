
#ifndef CHECKPOINT_H
#define CHECKPOINT_H

#ifdef newc
#include <iostream>
#include <iomanip>
#include <strstream>
#include <fstream>
#include <string>
using namespace std;
#else
#include <iostream.h>
#include <iomanip.h>
#include <strstream>
#include <fstream.h>
#include <string.h>
#endif
#include <time.h>
#include <stdlib.h>

#include <mpi.h>

#include "var.h"
#include "MyList.h"
#include "cgh.h"
#include "macrodef.h"
#include "ShellPatch.h"

class checkpoint
{

public:
  bool checkedrun;
  bool I_Print;
  char *filename;
  MyList<var> *CheckList;
  string out_dir;

public:
  checkpoint(bool checked, const char fname[], int myrank);
  // checkpoint(bool checked, char fname[50], int myrank);

  ~checkpoint();
  void addvariable(var *VV);
  void addvariablelist(MyList<var> *VL);

  void write_Black_Hole_position(int BH_num_input, int BH_num, float **Porg0, float **Porgbr, float *Mass);
  void read_Black_Hole_position(int &BH_num_input, int &BH_num, float **&Porg0, float *&Pmom,
                                float *&Spin, float *&Mass, float **&Porgbr, float **&Porg,
                                float **&Porg1, float **&Porg_rhs);
  void writecheck_cgh(float time, cgh *GH);
  void readcheck_cgh(float &time, cgh *GH, int myrank, int nprocs, int Symmetry);
  void writecheck_sh(float time, ShellPatch *SH);
  void readcheck_sh(ShellPatch *SH, int myrank);
  void write_bssn(float LastDump, float Last2dDump, float LastAnas);
  void read_bssn(float &LastDump, float &Last2dDump, float &LastAnas);
};

#endif /* CHECKPOINT */
