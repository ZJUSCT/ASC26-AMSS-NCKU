// includes, system
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <iostream>
#include <sys/time.h>
#include <time.h>

#ifdef newc
#include <sstream>
#include <cstdio>
#include <map>
using namespace std;
#else
#include <stdio.h>
#include <map.h>
#endif

#include "macrodef.h"
#include "fmisc.h"
#include "bssnEM_gpu_class.h"
#include "bssn_rhs.h"
#include "empart.h"
#include "initial_puncture.h"
#include "initial_maxwell.h"
#include "enforce_algebra.h"
#include "rungekutta4_rout.h"
#include "sommerfeld_rout.h"
#include "getnp4.h"
#include "getnpem2.h"
#include "shellfunctions.h"
#include "parameters.h"
#include "Parallel.h"
#include "Ansorg.h"

#include "gpu_manager.h"
#include "helper.h"

#ifdef With_AHF
#include "derivatives.h"
#include "myglobal.h"
#endif

//================================================================================================
// Constructor
//================================================================================================
bssnEM_gpu_class::bssnEM_gpu_class(double Couranti, double StartTimei, double TotalTimei,
                                   double DumpTimei, double d2DumpTimei, double CheckTimei, double AnasTimei,
                                   int Symmetryi, int checkruni, char *checkfilenamei,
                                   double numepssi, double numepsbi, double numepshi,
                                   int a_levi, int maxli, int decni, double maxrexi, double drexi)
                                   : bssn_class(Couranti, StartTimei, TotalTimei,
                                                DumpTimei, d2DumpTimei, CheckTimei, AnasTimei,
                                                Symmetryi, checkruni, checkfilenamei, numepssi, numepsbi, numepshi,
                                                a_levi, maxli, decni, maxrexi, drexi)
{
    {
        char str[50];
        stringstream a_stream;
        a_stream.setf(ios::left);
        a_stream.str("");
        a_stream << setw(15) << "# time";
        for (int pl = 1; pl < maxl + 1; pl++)
            for (int pm = -pl; pm < pl + 1; pm++)
            {
                sprintf(str, "R%02dm%03d", pl, pm);
                a_stream << setw(16) << str;
                sprintf(str, "I%02dm%03d", pl, pm);
                a_stream << setw(16) << str;
            }
        Phi2Monitor = new monitor("bssn_phi2.dat", myrank, a_stream.str());

        a_stream.clear();
        a_stream.str("");
        a_stream << setw(15) << "# time";
        for (int pl = 0; pl < maxl + 1; pl++)
            for (int pm = -pl; pm < pl + 1; pm++)
            {
                sprintf(str, "R%02dm%03d", pl, pm);
                a_stream << setw(16) << str;
                sprintf(str, "I%02dm%03d", pl, pm);
                a_stream << setw(16) << str;
            }
        Phi1Monitor = new monitor("bssn_phi1.dat", myrank, a_stream.str());
    }
}

//================================================================================================
// Destructor
//================================================================================================
bssnEM_gpu_class::~bssnEM_gpu_class()
{
    delete Kpsio; delete Kphio; delete Exo; delete Eyo; delete Ezo;
    delete Bxo;  delete Byo;  delete Bzo;
    delete Kpsi0; delete Kphi0; delete Ex0; delete Ey0; delete Ez0;
    delete Bx0;  delete By0;  delete Bz0;
    delete Kpsi;  delete Kphi;  delete Ex;  delete Ey;  delete Ez;
    delete Bx;   delete By;   delete Bz;
    delete Kpsi1; delete Kphi1; delete Ex1; delete Ey1; delete Ez1;
    delete Bx1;  delete By1;  delete Bz1;
    delete Kpsi_rhs; delete Kphi_rhs;
    delete Ex_rhs; delete Ey_rhs; delete Ez_rhs;
    delete Bx_rhs; delete By_rhs; delete Bz_rhs;
    delete qchar; delete Jx; delete Jy; delete Jz;
    delete Rphi2; delete Iphi2;
    delete Rphi1; delete Iphi1;
    delete Phi2Monitor;
    delete Phi1Monitor;
}

//================================================================================================
// Initialize
//================================================================================================
void bssnEM_gpu_class::Initialize()
{
    Exo   = new var("Exo",   ngfs++, -1,  1,  1);
    Eyo   = new var("Eyo",   ngfs++,  1, -1,  1);
    Ezo   = new var("Ezo",   ngfs++,  1,  1, -1);
    Bxo   = new var("Bxo",   ngfs++,  1, -1, -1);
    Byo   = new var("Byo",   ngfs++, -1,  1, -1);
    Bzo   = new var("Bzo",   ngfs++, -1, -1,  1);
    Kpsio = new var("Kpsio", ngfs++,  1,  1,  1);
    Kphio = new var("Kphio", ngfs++,  1,  1,  1);

    Ex0   = new var("Ex0",   ngfs++, -1,  1,  1);
    Ey0   = new var("Ey0",   ngfs++,  1, -1,  1);
    Ez0   = new var("Ez0",   ngfs++,  1,  1, -1);
    Bx0   = new var("Bx0",   ngfs++,  1, -1, -1);
    By0   = new var("By0",   ngfs++, -1,  1, -1);
    Bz0   = new var("Bz0",   ngfs++, -1, -1,  1);
    Kpsi0 = new var("Kpsi0", ngfs++,  1,  1,  1);
    Kphi0 = new var("Kphi0", ngfs++,  1,  1,  1);

    Ex    = new var("Ex",    ngfs++, -1,  1,  1);
    Ey    = new var("Ey",    ngfs++,  1, -1,  1);
    Ez    = new var("Ez",    ngfs++,  1,  1, -1);
    Bx    = new var("Bx",    ngfs++,  1, -1, -1);
    By    = new var("By",    ngfs++, -1,  1, -1);
    Bz    = new var("Bz",    ngfs++, -1, -1,  1);
    Kpsi  = new var("Kpsi",  ngfs++,  1,  1,  1);
    Kphi  = new var("Kphi",  ngfs++,  1,  1,  1);

    Ex1   = new var("Ex1",   ngfs++, -1,  1,  1);
    Ey1   = new var("Ey1",   ngfs++,  1, -1,  1);
    Ez1   = new var("Ez1",   ngfs++,  1,  1, -1);
    Bx1   = new var("Bx1",   ngfs++,  1, -1, -1);
    By1   = new var("By1",   ngfs++, -1,  1, -1);
    Bz1   = new var("Bz1",   ngfs++, -1, -1,  1);
    Kpsi1 = new var("Kpsi1", ngfs++,  1,  1,  1);
    Kphi1 = new var("Kphi1", ngfs++,  1,  1,  1);

    Ex_rhs   = new var("Ex_rhs",   ngfs++, -1,  1,  1);
    Ey_rhs   = new var("Ey_rhs",   ngfs++,  1, -1,  1);
    Ez_rhs   = new var("Ez_rhs",   ngfs++,  1,  1, -1);
    Bx_rhs   = new var("Bx_rhs",   ngfs++,  1, -1, -1);
    By_rhs   = new var("By_rhs",   ngfs++, -1,  1, -1);
    Bz_rhs   = new var("Bz_rhs",   ngfs++, -1, -1,  1);
    Kpsi_rhs = new var("Kpsi_rhs", ngfs++,  1,  1,  1);
    Kphi_rhs = new var("Kphi_rhs", ngfs++,  1,  1,  1);

    qchar = new var("qchar", ngfs++,  1,  1,  1);
    Jx    = new var("Jx",    ngfs++, -1,  1,  1);
    Jy    = new var("Jy",    ngfs++,  1, -1,  1);
    Jz    = new var("Jz",    ngfs++,  1,  1, -1);

    Rphi2 = new var("Rphi2", ngfs++,  1,  1,  1);
    Iphi2 = new var("Iphi2", ngfs++, -1, -1, -1);
    Rphi1 = new var("Rphi1", ngfs++,  1,  1,  1);
    Iphi1 = new var("Iphi1", ngfs++,  1,  1,  1);

    if (myrank == 0)
        cout << "you have setted " << ngfs << " grid functions." << endl;

    OldStateList->insert(Kpsio); OldStateList->insert(Kphio);
    OldStateList->insert(Exo); OldStateList->insert(Eyo); OldStateList->insert(Ezo);
    OldStateList->insert(Bxo); OldStateList->insert(Byo); OldStateList->insert(Bzo);

    StateList->insert(Kpsi0); StateList->insert(Kphi0);
    StateList->insert(Ex0); StateList->insert(Ey0); StateList->insert(Ez0);
    StateList->insert(Bx0); StateList->insert(By0); StateList->insert(Bz0);

    RHSList->insert(Kpsi_rhs); RHSList->insert(Kphi_rhs);
    RHSList->insert(Ex_rhs); RHSList->insert(Ey_rhs); RHSList->insert(Ez_rhs);
    RHSList->insert(Bx_rhs); RHSList->insert(By_rhs); RHSList->insert(Bz_rhs);

    SynchList_pre->insert(Kpsi); SynchList_pre->insert(Kphi);
    SynchList_pre->insert(Ex); SynchList_pre->insert(Ey); SynchList_pre->insert(Ez);
    SynchList_pre->insert(Bx); SynchList_pre->insert(By); SynchList_pre->insert(Bz);

    SynchList_cor->insert(Kpsi1); SynchList_cor->insert(Kphi1);
    SynchList_cor->insert(Ex1); SynchList_cor->insert(Ey1); SynchList_cor->insert(Ez1);
    SynchList_cor->insert(Bx1); SynchList_cor->insert(By1); SynchList_cor->insert(Bz1);

    MiscList->insert(Jx); MiscList->insert(Jy); MiscList->insert(Jz); MiscList->insert(qchar);

    CheckPoint = new checkpoint(checkrun, checkfilename, myrank);

    DumpList->insert(Rphi2); DumpList->insert(Iphi2);
    DumpList->insert(Rphi1); DumpList->insert(Iphi1);
    DumpList->insert(Ex0); DumpList->insert(Bx0);

    CheckPoint->addvariablelist(StateList);
    CheckPoint->addvariablelist(OldStateList);

    char pname[50];
    {
        map<string, string>::iterator iter = parameters::str_par.find("inputpar");
        if (iter != parameters::str_par.end())
            strcpy(pname, (iter->second).c_str());
        else { cout << "Error inputpar" << endl; exit(0); }
    }
    GH = new cgh(0, ngfs, Symmetry, pname, checkrun, ErrorMonitor);
    if (checkrun) CheckPoint->readcheck_cgh(PhysTime, GH, myrank, nprocs, Symmetry);
    else GH->compose_cgh(nprocs);

#ifdef WithShell
    SH = new ShellPatch(0, ngfs, pname, Symmetry, myrank, ErrorMonitor);
    SH->matchcheck(GH->PatL[0]); SH->compose_sh(nprocs);
    SH->setupcordtrans(); SH->Dump_xyz(0, 0, 1);
    SH->setupintintstuff(nprocs, GH->PatL[0], Symmetry);
    if (checkrun) CheckPoint->readcheck_sh(SH, myrank);
#endif

    double h = GH->PatL[0]->data->blb->data->getdX(0);
    for (int i = 1; i < dim; i++) h = Mymin(h, GH->PatL[0]->data->blb->data->getdX(i));
    dT = Courant * h;

    if (checkrun)
        CheckPoint->read_Black_Hole_position(BH_num_input, BH_num, Porg0, Pmom, Spin, Mass, Porgbr, Porg, Porg1, Porg_rhs);
    else { PhysTime = StartTime; Setup_Black_Hole_position(); }

    // Zero-initialize EM source terms (external current/charge = 0 for vacuum EM)
    for (int lev = 0; lev < GH->levels; lev++) {
        MyList<Patch> *Pp = GH->PatL[lev];
        while (Pp) { MyList<Block> *BL = Pp->data->blb;
            while (BL) { Block *cg = BL->data; if (myrank == cg->rank) {
                int n = cg->shape[0] * cg->shape[1] * cg->shape[2];
                memset(cg->fgfs[Jx->sgfn], 0, n * sizeof(double));
                memset(cg->fgfs[Jy->sgfn], 0, n * sizeof(double));
                memset(cg->fgfs[Jz->sgfn], 0, n * sizeof(double));
                memset(cg->fgfs[qchar->sgfn], 0, n * sizeof(double));
            } if (BL == Pp->data->ble) break; BL = BL->next; } Pp = Pp->next; }
    }
}

//================================================================================================
// Read_Ansorg (same as bssnEM_class)
//================================================================================================
void bssnEM_gpu_class::Read_Ansorg()
{
    if (checkrun) { CheckPoint->readcheck_cgh(PhysTime, GH, myrank, nprocs, Symmetry);
#ifdef WithShell
        CheckPoint->readcheck_sh(SH, myrank);
#endif
    } else {
        if (myrank == 0)
            cout << "Read initial data from Ansorg's solver,"
                 << " please be sure the input parameters for black holes are puncture parameters!!" << endl;
        char filename[50];
        { map<string, string>::iterator iter = parameters::str_par.find("inputpar");
          if (iter != parameters::str_par.end()) strcpy(filename, (iter->second).c_str());
          else { cout << "Error inputpar" << endl; exit(0); } }
        int BH_NM; double *Porg_here, *Qchar;
        { const int LEN = 256; char pline[LEN]; string str, sgrp, skey, sval; int sind;
          ifstream inf(filename, ifstream::in);
          if (!inf.good() && myrank == 0) { if (ErrorMonitor->outfile) ErrorMonitor->outfile << "Can not open parameter file " << filename << endl; MPI_Abort(MPI_COMM_WORLD, 1); }
          for (int i = 1; inf.good(); i++) { inf.getline(pline, LEN); str = pline;
            int status = misc::parse_parts(str, sgrp, skey, sval, sind);
            if (status == -1) { if (ErrorMonitor->outfile) ErrorMonitor->outfile << "error reading parameter file " << filename << " in line " << i << endl; MPI_Abort(MPI_COMM_WORLD, 1); }
            else if (status == 0) continue;
            if (sgrp == "BSSN" && skey == "BH_num") { BH_NM = atoi(sval.c_str()); break; } } inf.close(); }
        Porg_here = new double[3*BH_NM]; Pmom = new double[3*BH_NM]; Spin = new double[3*BH_NM]; Mass = new double[BH_NM]; Qchar = new double[BH_NM];
        { const int LEN = 256; char pline[LEN]; string str, sgrp, skey, sval; int sind;
          ifstream inf(filename, ifstream::in);
          if (!inf.good() && myrank == 0) { if (ErrorMonitor->outfile) ErrorMonitor->outfile << "Can not open parameter file " << filename << endl; MPI_Abort(MPI_COMM_WORLD, 1); }
          for (int i = 1; inf.good(); i++) { inf.getline(pline, LEN); str = pline;
            int status = misc::parse_parts(str, sgrp, skey, sval, sind);
            if (status == -1) { if (ErrorMonitor->outfile) ErrorMonitor->outfile << "error reading parameter file " << filename << " in line " << i << endl; MPI_Abort(MPI_COMM_WORLD, 1); }
            else if (status == 0) continue;
            if (sgrp == "BSSN" && sind < BH_NM) {
              if (skey == "Mass") Mass[sind] = atof(sval.c_str());
              else if (skey == "Qchar") { Qchar[sind] = atof(sval.c_str()); if (myrank == 0) cout << "black hole #" << sind << " has electric charge " << Qchar[sind] << endl; }
              else if (skey == "Porgx") Porg_here[sind*3] = atof(sval.c_str());
              else if (skey == "Porgy") Porg_here[sind*3+1] = atof(sval.c_str());
              else if (skey == "Porgz") Porg_here[sind*3+2] = atof(sval.c_str());
              else if (skey == "Spinx") Spin[sind*3] = atof(sval.c_str());
              else if (skey == "Spiny") Spin[sind*3+1] = atof(sval.c_str());
              else if (skey == "Spinz") Spin[sind*3+2] = atof(sval.c_str());
              else if (skey == "Pmomx") Pmom[sind*3] = atof(sval.c_str());
              else if (skey == "Pmomy") Pmom[sind*3+1] = atof(sval.c_str());
              else if (skey == "Pmomz") Pmom[sind*3+2] = atof(sval.c_str());
            } } inf.close(); }
        int order = 6; Ansorg read_ansorg("Ansorg.psid", order);
        for (int lev = 0; lev < GH->levels; lev++) {
          MyList<Patch> *Pp = GH->PatL[lev];
          while (Pp) { MyList<Block> *BL = Pp->data->blb;
            while (BL) { Block *cg = BL->data; if (myrank == cg->rank) {
              for (int k = 0; k < cg->shape[2]; k++) for (int j = 0; j < cg->shape[1]; j++) for (int i = 0; i < cg->shape[0]; i++)
                cg->fgfs[phi0->sgfn][i+j*cg->shape[0]+k*cg->shape[0]*cg->shape[1]] = read_ansorg.ps_u_at_xyz(cg->X[0][i], cg->X[1][j], cg->X[2][k]);
              f_get_ansorg_nbhs_em(cg->shape, cg->X[0], cg->X[1], cg->X[2],
                cg->fgfs[phi0->sgfn], cg->fgfs[trK0->sgfn],
                cg->fgfs[gxx0->sgfn], cg->fgfs[gxy0->sgfn], cg->fgfs[gxz0->sgfn], cg->fgfs[gyy0->sgfn], cg->fgfs[gyz0->sgfn], cg->fgfs[gzz0->sgfn],
                cg->fgfs[Axx0->sgfn], cg->fgfs[Axy0->sgfn], cg->fgfs[Axz0->sgfn], cg->fgfs[Ayy0->sgfn], cg->fgfs[Ayz0->sgfn], cg->fgfs[Azz0->sgfn],
                cg->fgfs[Gmx0->sgfn], cg->fgfs[Gmy0->sgfn], cg->fgfs[Gmz0->sgfn],
                cg->fgfs[Lap0->sgfn], cg->fgfs[Sfx0->sgfn], cg->fgfs[Sfy0->sgfn], cg->fgfs[Sfz0->sgfn],
                cg->fgfs[dtSfx0->sgfn], cg->fgfs[dtSfy0->sgfn], cg->fgfs[dtSfz0->sgfn],
                cg->fgfs[Ex0->sgfn], cg->fgfs[Ey0->sgfn], cg->fgfs[Ez0->sgfn], cg->fgfs[Bx0->sgfn], cg->fgfs[By0->sgfn], cg->fgfs[Bz0->sgfn],
                cg->fgfs[Kpsi0->sgfn], cg->fgfs[Kphi0->sgfn], Mass, Qchar, Porg_here, Pmom, Spin, BH_NM);
            } if (BL == Pp->data->ble) break; BL = BL->next; } Pp = Pp->next; } }
#ifdef WithShell
        /* shell patch - reserved */
#endif
        delete[] Porg_here;
    }
}

//================================================================================================
// Setup_Initial_Data (identical to bssnEM_class)
//================================================================================================
void bssnEM_gpu_class::Setup_Initial_Data()
{
    if (checkrun) {
        CheckPoint->readcheck_cgh(PhysTime, GH, myrank, nprocs, Symmetry);
#ifdef WithShell
        CheckPoint->readcheck_sh(SH, myrank);
#endif
    } else {
        if (myrank == 0) cout << "Setup initial data for head on identical charge-mass ratio black holes." << endl;
        char filename[50];
        { map<string, string>::iterator iter = parameters::str_par.find("inputpar");
          if (iter != parameters::str_par.end()) strcpy(filename, (iter->second).c_str());
          else { cout << "Error inputpar" << endl; exit(0); } }
        int BH_NM; double *Porg_here, *Qchar_here, *Pmom_here, *Spin_here, *Mass_here;
        { const int LEN = 256; char pline[LEN]; string str, sgrp, skey, sval; int sind;
          ifstream inf(filename, ifstream::in);
          if (!inf.good() && myrank == 0) { if (ErrorMonitor->outfile) ErrorMonitor->outfile << "Can not open parameter file " << filename << endl; MPI_Abort(MPI_COMM_WORLD, 1); }
          for (int i = 1; inf.good(); i++) { inf.getline(pline, LEN); str = pline;
            int status = misc::parse_parts(str, sgrp, skey, sval, sind);
            if (status == -1) { if (ErrorMonitor->outfile) ErrorMonitor->outfile << "error reading parameter file " << filename << " in line " << i << endl; MPI_Abort(MPI_COMM_WORLD, 1); }
            else if (status == 0) continue;
            if (sgrp == "BSSN" && skey == "BH_num") { BH_NM = atoi(sval.c_str()); break; } } inf.close(); }
        Porg_here = new double[3*BH_NM]; Pmom_here = new double[3*BH_NM]; Spin_here = new double[3*BH_NM]; Mass_here = new double[BH_NM]; Qchar_here = new double[BH_NM];
        { const int LEN = 256; char pline[LEN]; string str, sgrp, skey, sval; int sind;
          ifstream inf(filename, ifstream::in);
          if (!inf.good() && myrank == 0) { if (ErrorMonitor->outfile) ErrorMonitor->outfile << "Can not open parameter file " << filename << endl; MPI_Abort(MPI_COMM_WORLD, 1); }
          for (int i = 1; inf.good(); i++) { inf.getline(pline, LEN); str = pline;
            int status = misc::parse_parts(str, sgrp, skey, sval, sind);
            if (status == -1) { if (ErrorMonitor->outfile) ErrorMonitor->outfile << "error reading parameter file " << filename << " in line " << i << endl; MPI_Abort(MPI_COMM_WORLD, 1); }
            else if (status == 0) continue;
            if (sgrp == "BSSN" && sind < BH_NM) {
              if (skey == "Mass") Mass_here[sind] = atof(sval.c_str());
              else if (skey == "Qchar") { Qchar_here[sind] = atof(sval.c_str()); if (myrank == 0) cout << "black hole #" << sind << " has electric charge " << Qchar_here[sind] << endl; }
              else if (skey == "Porgx") Porg_here[sind*3] = atof(sval.c_str());
              else if (skey == "Porgy") Porg_here[sind*3+1] = atof(sval.c_str());
              else if (skey == "Porgz") Porg_here[sind*3+2] = atof(sval.c_str());
              else if (skey == "Spinx") Spin_here[sind*3] = atof(sval.c_str());
              else if (skey == "Spiny") Spin_here[sind*3+1] = atof(sval.c_str());
              else if (skey == "Spinz") Spin_here[sind*3+2] = atof(sval.c_str());
              else if (skey == "Pmomx") Pmom_here[sind*3] = atof(sval.c_str());
              else if (skey == "Pmomy") Pmom_here[sind*3+1] = atof(sval.c_str());
              else if (skey == "Pmomz") Pmom_here[sind*3+2] = atof(sval.c_str());
            } } inf.close(); }
        for (int lev = 0; lev < GH->levels; lev++) {
          MyList<Patch> *Pp = GH->PatL[lev];
          while (Pp) { MyList<Block> *BL = Pp->data->blb;
            while (BL) { Block *cg = BL->data; if (myrank == cg->rank) {
              f_get_initial_nbhsem(cg->shape, cg->X[0], cg->X[1], cg->X[2],
                cg->fgfs[phi0->sgfn], cg->fgfs[trK0->sgfn],
                cg->fgfs[gxx0->sgfn], cg->fgfs[gxy0->sgfn], cg->fgfs[gxz0->sgfn], cg->fgfs[gyy0->sgfn], cg->fgfs[gyz0->sgfn], cg->fgfs[gzz0->sgfn],
                cg->fgfs[Axx0->sgfn], cg->fgfs[Axy0->sgfn], cg->fgfs[Axz0->sgfn], cg->fgfs[Ayy0->sgfn], cg->fgfs[Ayz0->sgfn], cg->fgfs[Azz0->sgfn],
                cg->fgfs[Gmx0->sgfn], cg->fgfs[Gmy0->sgfn], cg->fgfs[Gmz0->sgfn],
                cg->fgfs[Lap0->sgfn], cg->fgfs[Sfx0->sgfn], cg->fgfs[Sfy0->sgfn], cg->fgfs[Sfz0->sgfn],
                cg->fgfs[dtSfx0->sgfn], cg->fgfs[dtSfy0->sgfn], cg->fgfs[dtSfz0->sgfn],
                cg->fgfs[Ex0->sgfn], cg->fgfs[Ey0->sgfn], cg->fgfs[Ez0->sgfn], cg->fgfs[Bx0->sgfn], cg->fgfs[By0->sgfn], cg->fgfs[Bz0->sgfn],
                cg->fgfs[Kpsi0->sgfn], cg->fgfs[Kphi0->sgfn],
                Mass_here, Qchar_here, Porg_here, Pmom_here, Spin_here, BH_NM);
            } if (BL == Pp->data->ble) break; BL = BL->next; } Pp = Pp->next; } }
#ifdef WithShell
        /* shell patch - reserved */
#endif
        delete[] Porg_here; delete[] Mass_here; delete[] Qchar_here; delete[] Pmom_here; delete[] Spin_here;
    }
}

//================================================================================================
// Step_GPU: DELEGATE to base class bssn_class::Step_GPU
// Step_GPU: BSSN evolution via base class, then EM-specific second pass
//================================================================================================
// Strategy: Call bssn_class::Step_GPU for the full BSSN RK4 evolution.
// This avoids the compute_Porg_rhs incompatibility in MAPBH=1 path.
// Then apply EM RHS + symmetry boundary as a second pass.
void bssnEM_gpu_class::Step_GPU(int lev, int YN)
{
    // EM pre-processing: compute EM RHS and stress-energy BEFORE BSSN
    // This follows the CPU code order (empart → bssn RHS).
    // The stress-energy tensor (rho, S_i, S_ij) is filled by EM RHS
    // and read by BSSN RHS as source terms.
    double dT_lev_pre = dT * pow(0.5, Mymax(lev, trfls));
    double ndeps_pre = numepss;
    if (lev < GH->movls) ndeps_pre = numepsb;

    GPUManager::getInstance().synchronize_all();
    {
        MyList<Patch> *Pp = GH->PatL[lev];
        while (Pp) { MyList<Block> *BP = Pp->data->blb;
            while (BP) { Block *cg = BP->data; if (myrank == cg->rank) {
                // TEMP: skip EM symmetry BD to isolate NaN source
                if (0) gpu_apply_symmetry_bd_empart_launch(cg->stream,
                    cg->shape[0],cg->shape[1],cg->shape[2],cg->shape_pad[0],cg->shape_pad[1],cg->shape_pad[2],
                    cg->d_fgfs[Ex0->sgfn],cg->d_fgfs[Ey0->sgfn],cg->d_fgfs[Ez0->sgfn],
                    cg->d_fgfs[Bx0->sgfn],cg->d_fgfs[By0->sgfn],cg->d_fgfs[Bz0->sgfn],
                    cg->d_fgfs[Kpsi0->sgfn],cg->d_fgfs[Kphi0->sgfn]);

                gpu_compute_rhs_empart_launch(cg->stream,
                    cg->shape,cg->shape_pad,cg->d_X[0],cg->d_X[1],cg->d_X[2],
                    cg->d_fgfs[phi0->sgfn],
                    cg->d_fgfs[Jx->sgfn],cg->d_fgfs[Jy->sgfn],cg->d_fgfs[Jz->sgfn],cg->d_fgfs[qchar->sgfn],
                    cg->d_fgfs[gxx0->sgfn],cg->d_fgfs[gxy0->sgfn],cg->d_fgfs[gxz0->sgfn],
                    cg->d_fgfs[gyy0->sgfn],cg->d_fgfs[gyz0->sgfn],cg->d_fgfs[gzz0->sgfn],
                    cg->d_fgfs[Lap0->sgfn],
                    cg->d_fgfs[Sfx0->sgfn],cg->d_fgfs[Sfy0->sgfn],cg->d_fgfs[Sfz0->sgfn],
                    cg->d_fgfs[trK0->sgfn],
                    cg->d_fgfs[Ex0->sgfn],cg->d_fgfs[Ey0->sgfn],cg->d_fgfs[Ez0->sgfn],
                    cg->d_fgfs[Bx0->sgfn],cg->d_fgfs[By0->sgfn],cg->d_fgfs[Bz0->sgfn],
                    cg->d_fgfs[Kpsi0->sgfn],cg->d_fgfs[Kphi0->sgfn],
                    cg->d_fgfs[Ex_rhs->sgfn],cg->d_fgfs[Ey_rhs->sgfn],cg->d_fgfs[Ez_rhs->sgfn],
                    cg->d_fgfs[Bx_rhs->sgfn],cg->d_fgfs[By_rhs->sgfn],cg->d_fgfs[Bz_rhs->sgfn],
                    cg->d_fgfs[Kpsi_rhs->sgfn],cg->d_fgfs[Kphi_rhs->sgfn],
                    cg->d_fgfs[rho->sgfn],
                    cg->d_fgfs[Sx->sgfn],cg->d_fgfs[Sy->sgfn],cg->d_fgfs[Sz->sgfn],
                    cg->d_fgfs[Sxx->sgfn],cg->d_fgfs[Sxy->sgfn],cg->d_fgfs[Sxz->sgfn],
                    cg->d_fgfs[Syy->sgfn],cg->d_fgfs[Syz->sgfn],cg->d_fgfs[Szz->sgfn],
                    Symmetry,lev,ndeps_pre);
            } if (BP==Pp->data->ble) break; BP=BP->next; } Pp=Pp->next; }
    }
    GPUManager::getInstance().synchronize_all();

    // BSSN evolution via base class (reads rho/S_ij computed above)
    bssn_class::Step_GPU(lev, YN);

#ifdef WithShell
    // Shell Patch EM: reserved for future implementation
#endif
}


//================================================================================================
// Compute_Phi2_GPU (stub for future GPU implementation)
//================================================================================================
void bssnEM_gpu_class::Compute_Phi2_GPU(int lev)
{
    // Reserved for future GPU NP scalar extraction
    (void)lev;
}

//================================================================================================
// AnalysisStuff_EM (delegates to base class for GPU compatibility)
//================================================================================================
void bssnEM_gpu_class::AnalysisStuff_EM(int lev, double dT_lev)
{
    AnalysisStuff(lev, dT_lev);
}

//================================================================================================
// Interp_Constraint (stub - delegates to base)
//================================================================================================
void bssnEM_gpu_class::Interp_Constraint()
{
    bssn_class::Interp_Constraint(true);
}
