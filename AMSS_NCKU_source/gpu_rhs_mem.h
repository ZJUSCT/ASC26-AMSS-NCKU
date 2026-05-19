#ifndef GPU_MEM_H_
#define GPU_MEM_H_
#include "macrodef.fh"
struct Meta
{
	//---------------in/out-------------------
	// int * ex;
	// int* Symmetry,Lev,co; //not array	//in
	// float *  T;				//not array	//in
	float *X, *Y, *Z;									 // in
	float *chi, *dxx, *dyy, *dzz;						 // inout
	float *trK;										 // in
	float *gxy, *gxz, *gyz;							 // in
	float *Axx, *Axy, *Axz, *Ayy, *Ayz, *Azz;			 // in
	float *Gamx, *Gamy, *Gamz;							 // in
	float *Lap, *betax, *betay, *betaz;				 // inout
	float *dtSfx, *dtSfy, *dtSfz;						 // in
	float *chi_rhs, *trK_rhs;							 // out
	float *gxx_rhs, *gxy_rhs, *gxz_rhs;				 // out
	float *gyy_rhs, *gyz_rhs, *gzz_rhs;				 // out
	float *Axx_rhs, *Axy_rhs, *Axz_rhs;				 // out
	float *Ayy_rhs, *Ayz_rhs, *Azz_rhs;				 // out
	float *Gamx_rhs, *Gamy_rhs, *Gamz_rhs;				 // out
	float *Lap_rhs, *betax_rhs, *betay_rhs, *betaz_rhs; // out
	float *dtSfx_rhs, *dtSfy_rhs, *dtSfz_rhs;			 // out
	float *rho, *Sx, *Sy, *Sz;							 // in
	float *Sxx, *Sxy, *Sxz, *Syy, *Syz, *Szz;			 // in

	// when out, physical second kind of connection  //out
	float *Gamxxx, *Gamxxy, *Gamxxz;
	float *Gamxyy, *Gamxyz, *Gamxzz;
	float *Gamyxx, *Gamyxy, *Gamyxz;
	float *Gamyyy, *Gamyyz, *Gamyzz;
	float *Gamzxx, *Gamzxy, *Gamzxz;
	float *Gamzyy, *Gamzyz, *Gamzzz;

	// when out, physical Ricci tensor
	float *Rxx, *Rxy, *Rxz, *Ryy, *Ryz, *Rzz; // out
	// float * eps;						//in
	float *ham_Res, *movx_Res, *movy_Res, *movz_Res; // inout
	float *Gmx_Res, *Gmy_Res, *Gmz_Res;			  // inout

	//---------------local-------------------

	float *gxx, *gyy, *gzz, *chix, *chiy, *chiz, *gxxx, *gxyx, *gxzx, *gyyx, *gyzx, *gzzx, *gxxy, *gxyy, *gxzy, *gyyy, *gyzy, *gzzy, *gxxz, *gxyz, *gxzz, *gyyz, *gyzz, *gzzz, *Lapx, *Lapy, *Lapz, *betaxx, *betaxy, *betaxz, *betayx, *betayy, *betayz, *betazx, *betazy, *betazz, *Gamxx, *Gamxy, *Gamxz, *Gamyx, *Gamyy, *Gamyz, *Gamzx, *Gamzy, *Gamzz, *Kx, *Ky, *Kz, *div_beta, *S, *f, *fxx, *fxy, *fxz, *fyy, *fyz, *fzz, *Gamxa, *Gamya, *Gamza, *alpn1, *chin1, *gupxx, *gupxy, *gupxz, *gupyy, *gupyz, *gupzz;

	//---------------subroutine----------------
	float *fh;
	float *fh2;

	/*float *SSS;
	float *AAS;
	float *ASA;
	float *SAA;
	float *ASS;
	float *SAS;
	float *SSA;*/
//---------------GAUGE--------------
#if (GAUGE == 2 || GAUGE == 3 || GAUGE == 4 || GAUGE == 5 || GAUGE == 6 || GAUGE == 7)
	float *reta;
#endif
};

// //------init constant memory---------

// // 1-----for compute_rhs_bssn---------
// extern __constant__ Meta metac;
// extern __constant__ int ex_c[3];
// extern __constant__ float T_c;
// extern __constant__ int Symmetry_c;
// extern __constant__ int Lev_c;
// extern __constant__ int co_c;
// extern __constant__ float eps_c;
// // local
// extern __constant__ float dX; // dX,dY,dZ
// extern __constant__ float dY;
// extern __constant__ float dZ;
// extern __constant__ float ZEO;
// extern __constant__ float ONE;
// extern __constant__ float TWO;
// extern __constant__ float FOUR;
// extern __constant__ float EIGHT;
// extern __constant__ float HALF;
// extern __constant__ float THR;
// extern __constant__ float SYM;
// extern __constant__ float ANTI ;
// extern __constant__ float FF ;
// extern __constant__ float eta;
// extern __constant__ float F1o3;
// extern __constant__ float F2o3;
// extern __constant__ float F3o2;
// extern __constant__ float F1o6;
// extern __constant__ float F8;
// extern __constant__ float F16 ;
// extern __constant__ float PI;
// /*__constant__ float SSS[3] = {1,1,1};
// __constant__ float AAS[3] = {-1,-1,1};
// __constant__ float ASA[3] = {-1,1,-1};
// __constant__ float SAA[3] = {1,-1,-1};
// __constant__ float ASS[3] = {-1,1,1};
// __constant__ float SAS[3] = {1,-1,1};
// __constant__ float SSA[3] = {1,1,-1};*/

// // 2--------for fderivs------------
// extern __constant__ int ijk_min[3];
// extern __constant__ int ijk_min2[3];
// extern __constant__ int ijk_min3[3];
// extern __constant__ int ijk_max[3];
// extern __constant__ float d12dxyz[3];
// extern __constant__ float d2dxyz[3];

// // 3--------for fdderivs------------
// extern __constant__ float Sdxdx;
// extern __constant__ float Sdydy;
// extern __constant__ float Sdzdz;
// extern __constant__ float Fdxdx;
// extern __constant__ float Fdydy;
// extern __constant__ float Fdzdz;
// extern __constant__ float Sdxdy;
// extern __constant__ float Sdxdz;
// extern __constant__ float Sdydz;
// extern __constant__ float Fdxdy;
// extern __constant__ float Fdxdz;
// extern __constant__ float Fdydz;

// // my own
// extern __constant__ int STEP_SIZE;
// /*__constant__ int MATRIX_SIZE;
// __constant__ int MATRIX_SIZE_FH;
// __constant__ int SQUARE_SIZE;
// __constant__ int SQUARE_SIZE_FH;
// __constant__ int LINE_SIZE_FH;*/

// extern __constant__ int _1D_SIZE[4]; // start from 0 !!
// extern __constant__ int _2D_SIZE[4]; ////start from 0 !!
// extern __constant__ int _3D_SIZE[4]; ////start from 0 !!

// #if (GAUGE == 6 || GAUGE == 7)
// __constant__ int BHN;
// __constant__ float Porg[9];
// __constant__ float Mass[3];
// __constant__ float /*r1,r2*/, M, A, /*w1,w2 (== 12)*/, C1, C2;
// #endif

/**/
#endif
