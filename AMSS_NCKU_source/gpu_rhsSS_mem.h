#ifndef GPU_MEM_H_
#define GPU_MEM_H_
#include "macrodef.fh"

#ifdef WithShell
struct Metass
{
	float *crho,* sigma,* R,*
			drhodx,* drhody,* drhodz,* 
			dsigmadx,* dsigmady,* dsigmadz,* 
			dRdx,* dRdy,* dRdz,* 
			drhodxx,* drhodxy,* drhodxz,* 
			drhodyy,* drhodyz,* drhodzz,* 
			dsigmadxx,* dsigmadxy,* dsigmadxz,* 
			dsigmadyy,* dsigmadyz,* dsigmadzz,* 
			dRdxx,* dRdxy,* dRdxz,* 
			dRdyy,* dRdyz,* dRdzz;
	//local
	float *gx,*gy,*gz,*gxx,*gxy,*gxz,*gyy,*gyz,*gzz;
};

__constant__ Metass metassc;
Metass * metass;

#endif //WithShell

struct Meta
{
	//SS
	
	//---------------in/out-------------------
	//int * ex;
	//int* Symmetry,Lev,co; //not array	//in
	//float *  T;				//not array	//in
	float * X,*Y,*Z;						//in
	float * chi,*dxx,*dyy,*dzz;			//inout
	float * trK		;				//in
	float * gxy,*gxz,*gyz;				//in
	float * Axx,*Axy,*Axz,*Ayy,*Ayz,*Azz;	//in
	float * Gamx,*Gamy,*Gamz			;	//in
	float * Lap, *betax, *betay, *betaz;	//inout
	float * dtSfx,  *dtSfy,  *dtSfz	;	//in
	float * chi_rhs,*trK_rhs		;	//out
	float * gxx_rhs,*gxy_rhs,*gxz_rhs;	//out
	float * gyy_rhs,*gyz_rhs,*gzz_rhs;	//out
	float * Axx_rhs,*Axy_rhs,*Axz_rhs;	//out
	float * Ayy_rhs,*Ayz_rhs,*Azz_rhs;	//out
	float * Gamx_rhs,*Gamy_rhs,*Gamz_rhs;//out
	float * Lap_rhs, *betax_rhs, *betay_rhs, *betaz_rhs;//out
	float * dtSfx_rhs,*dtSfy_rhs,*dtSfz_rhs;//out
	float * rho,*Sx,*Sy,*Sz			;	//in
	float * Sxx,*Sxy,*Sxz,*Syy,*Syz,*Szz;	//in
	
	// when out, physical second kind of connection  //out
	float * Gamxxx, *Gamxxy, *Gamxxz;
	float * Gamxyy, *Gamxyz, *Gamxzz;
	float * Gamyxx, *Gamyxy, *Gamyxz;
	float * Gamyyy, *Gamyyz, *Gamyzz;
	float * Gamzxx, *Gamzxy,* Gamzxz;
	float * Gamzyy, *Gamzyz, *Gamzzz;
	
	//when out, physical Ricci tensor  
	float * Rxx,*Rxy,*Rxz,*Ryy,*Ryz,*Rzz;	//out
	//float * eps;						//in
	float * ham_Res, *movx_Res, *movy_Res, *movz_Res;	//inout
	float * Gmx_Res, *Gmy_Res, *Gmz_Res;				//inout
	
	
	//---------------local-------------------
	
	float * gxx,*gyy,*gzz
  , *chix,*chiy,*chiz
  , *gxxx,*gxyx,*gxzx,*gyyx,*gyzx,*gzzx
  , *gxxy,*gxyy,*gxzy,*gyyy,*gyzy,*gzzy
  , *gxxz,*gxyz,*gxzz,*gyyz,*gyzz,*gzzz
  , *Lapx,*Lapy,*Lapz
  , *betaxx,*betaxy,*betaxz
  , *betayx,*betayy,*betayz
  , *betazx,*betazy,*betazz
  , *Gamxx,*Gamxy,*Gamxz
  , *Gamyx,*Gamyy,*Gamyz
  , *Gamzx,*Gamzy,*Gamzz
  , *Kx,*Ky,*Kz,*div_beta,*S
  , *f,*fxx,*fxy,*fxz,*fyy,*fyz,*fzz
  , *Gamxa,*Gamya,*Gamza,*alpn1,*chin1
  , *gupxx,*gupxy,*gupxz
  , *gupyy,*gupyz,*gupzz;
  
  //---------------subroutine----------------
  	float * fh;
  	float * fh2;
  	
	/*float *SSS;
	float *AAS;
	float *ASA;
	float *SAA;
	float *ASS;
	float *SAS;
	float *SSA;*/
	
	//---------------GAUGE--------------
#if (GAUGE == 2 || GAUGE == 3 || GAUGE == 4 || GAUGE == 5 || GAUGE == 6 || GAUGE == 7)
  float * reta;
#endif
  
};

// //------init constant memory---------

// //1-----for compute_rhs_bssn---------
// __constant__ Meta metac;

// __constant__ int ex_c[3];
// __constant__ float T_c;
// __constant__ int Symmetry_c;
// __constant__ int Lev_c;
// __constant__ int co_c;
// __constant__ float eps_c;
// __constant__ int sst_c;
// //local
// __constant__ float dX; //dX,dY,dZ
// __constant__ float dY;
// __constant__ float dZ;
// __constant__ float ZEO = 1.0;
// __constant__ float ONE = 1.0;
// __constant__ float TWO = 2.0;
// __constant__ float FOUR = 4.0;
// __constant__ float EIGHT = 8.0;
// __constant__ float HALF = 0.5;
// __constant__ float THR = 3.0;
// __constant__ float SYM = 1.0;
// __constant__ float ANTI = -1.0; 
// __constant__ float FF = 0.75;
// __constant__ float eta = 2.0;
// __constant__ float F1o3;
// __constant__ float F2o3;
// __constant__ float F3o2 = 1.5;
// __constant__ float F1o6;
// __constant__ float F8 = 8.0;
// __constant__ float F16 = 16.0;
// __constant__ float PI;
// /*__constant__ float SSS[3] = {1,1,1};
// __constant__ float AAS[3] = {-1,-1,1};
// __constant__ float ASA[3] = {-1,1,-1};
// __constant__ float SAA[3] = {1,-1,-1};
// __constant__ float ASS[3] = {-1,1,1};
// __constant__ float SAS[3] = {1,-1,1};
// __constant__ float SSA[3] = {1,1,-1};*/

// //2--------for fderivs------------
// __constant__ int ijk_min[3];
// __constant__ int ijk_min2[3];
// __constant__ int ijk_min3[3];
// __constant__ int ijk_max[3];
// __constant__ int ijk_max3[3];
// __constant__ float d12dxyz[3];
// __constant__ float d2dxyz[3];

// //3--------for fdderivs------------
// __constant__ float Sdxdx;
// __constant__ float Sdydy;
// __constant__ float Sdzdz;
// __constant__ float Fdxdx;
// __constant__ float Fdydy;
// __constant__ float Fdzdz;
// __constant__ float Sdxdy;
// __constant__ float Sdxdz;
// __constant__ float Sdydz;
// __constant__ float Fdxdy;
// __constant__ float Fdxdz;
// __constant__ float Fdydz;

 
// //my own
// __constant__ int STEP_SIZE;
// /*__constant__ int MATRIX_SIZE;
// __constant__ int MATRIX_SIZE_FH;
// __constant__ int SQUARE_SIZE;
// __constant__ int SQUARE_SIZE_FH;
// __constant__ int LINE_SIZE_FH;*/

// __constant__ int _1D_SIZE[4];   //start from 0 !!
// __constant__ int _2D_SIZE[4];	 ////start from 0 !!
// __constant__ int _3D_SIZE[4];	 ////start from 0 !!

// int h_1D_SIZE[4];   //start from 0 !!
// int h_2D_SIZE[4];	 ////start from 0 !!
// int h_3D_SIZE[4];	 ////start from 0 !!
// Meta * meta;

// #if (GAUGE == 6 || GAUGE == 7)
// __constant__  int BHN;
// __constant__  float Porg[9];
// __constant__  float Mass[3];
// __constant__  float /*r1,r2*/,M,A,/*w1,w2 (== 12)*/,C1,C2;
// #endif
/**/
#endif
