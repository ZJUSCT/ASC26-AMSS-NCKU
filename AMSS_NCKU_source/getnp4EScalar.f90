

#include "macrodef.fh"

!-----------------------------------------------------------------------------
!
! compute the Newman-Penrose Weyl scalar Psi4
! for BSSN dynamical variables
!
!-----------------------------------------------------------------------------

  subroutine getnp4scalar(ex, X, Y, Z,                            &
               chi, trK, Sphi,&
               dxx,gxy,gxz,dyy,gyz,dzz, &
               Axx,Axy,Axz,Ayy,Ayz,Azz, &
               Gamxxx,Gamxxy,Gamxxz,Gamxyy,Gamxyz,Gamxzz,&
               Gamyxx,Gamyxy,Gamyxz,Gamyyy,Gamyyz,Gamyzz,&
               Gamzxx,Gamzxy,Gamzxz,Gamzyy,Gamzyz,Gamzzz,&
               Rxx,Rxy,Rxz,Ryy,Ryz,Rzz,&
               Rpsi4, Ipsi4, &
               symmetry)

  implicit none

!~~~~~~> Input parameters:

  integer,intent(in ):: ex(1:3),symmetry
  real, intent(in ):: X(1:ex(1)),Y(1:ex(2)),Z(1:ex(3))
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: dxx,gxy,gxz,dyy,gyz,dzz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Axx,Axy,Axz,Ayy,Ayz,Azz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: chi,trK,Sphi
! physical second kind of connection  
  real, dimension(ex(1),ex(2),ex(3)),intent(inout) :: Gamxxx, Gamxxy, Gamxxz
  real, dimension(ex(1),ex(2),ex(3)),intent(inout) :: Gamxyy, Gamxyz, Gamxzz
  real, dimension(ex(1),ex(2),ex(3)),intent(inout) :: Gamyxx, Gamyxy, Gamyxz
  real, dimension(ex(1),ex(2),ex(3)),intent(inout) :: Gamyyy, Gamyyz, Gamyzz
  real, dimension(ex(1),ex(2),ex(3)),intent(inout) :: Gamzxx, Gamzxy, Gamzxz
  real, dimension(ex(1),ex(2),ex(3)),intent(inout) :: Gamzyy, Gamzyz, Gamzzz
! physical Ricci tensor  
  real, dimension(ex(1),ex(2),ex(3)),intent(inout) :: Rxx,Rxy,Rxz,Ryy,Ryz,Rzz
  real, dimension(ex(1),ex(2),ex(3)), intent(out):: Rpsi4,Ipsi4

!~~~~~~> Other variables:

  real, dimension(ex(1),ex(2),ex(3)) :: f,fx,fy,fz
  real, dimension(ex(1),ex(2),ex(3)) :: gxx,gyy,gzz
  real, dimension(ex(1),ex(2),ex(3)) :: chix,chiy,chiz,chipn1
  real, dimension(ex(1),ex(2),ex(3)) :: vx,vy,vz,ux,uy,uz,wx,wy,wz
  real, dimension(ex(1),ex(2),ex(3)) :: Exx,Exy,Exz,Eyy,Eyz,Ezz
  real, dimension(ex(1),ex(2),ex(3)) :: Bxx,Bxy,Bxz,Byy,Byz,Bzz
  real, dimension(ex(1),ex(2),ex(3)) :: Axxx,Axxy,Axxz
  real, dimension(ex(1),ex(2),ex(3)) :: Axyx,Axyy,Axyz
  real, dimension(ex(1),ex(2),ex(3)) :: Axzx,Axzy,Axzz
  real, dimension(ex(1),ex(2),ex(3)) :: Ayyx,Ayyy,Ayyz
  real, dimension(ex(1),ex(2),ex(3)) :: Ayzx,Ayzy,Ayzz
  real, dimension(ex(1),ex(2),ex(3)) :: Azzx,Azzy,Azzz
  real, dimension(ex(1),ex(2),ex(3)) :: gupxx,gupxy,gupxz
  real, dimension(ex(1),ex(2),ex(3)) :: gupyy,gupyz,gupzz
  real, dimension(ex(1),ex(2),ex(3)) :: uuwwxx,uuwwxy,uuwwxz,uuwwyy,uuwwyz,uuwwzz
  real, dimension(ex(1),ex(2),ex(3)) :: uwxx,uwxy,uwxz,uwyy,uwyz,uwzz

  real, parameter :: ZEO = 0.e0, ONE = 1.e0, TWO = 2.e0
  real, parameter :: F1o3 = 1.e0/3.e0, FOUR = 4.e0
  real, parameter :: SYM = 1.e0, ANTI= - 1.e0
  real            :: dX, dY, dZ
  integer::i,j,k
  real,parameter::TINYRR=1.d-14
  real :: PI

  PI = acos(-ONE)

  call getnp4(ex, X, Y, Z,                            &
               chi, trK, &
               dxx,gxy,gxz,dyy,gyz,dzz, &
               Axx,Axy,Axz,Ayy,Ayz,Azz, &
               Gamxxx,Gamxxy,Gamxxz,Gamxyy,Gamxyz,Gamxzz,&
               Gamyxx,Gamyxy,Gamyxz,Gamyyy,Gamyyz,Gamyzz,&
               Gamzxx,Gamzxy,Gamzxz,Gamzyy,Gamzyz,Gamzzz,&
               Rxx,Rxy,Rxz,Ryy,Ryz,Rzz,&
               Rpsi4, Ipsi4, &
               symmetry)

  Rpsi4 = exp(-FOUR*sqrt(PI/3)*Sphi)*Rpsi4
  Ipsi4 = exp(-FOUR*sqrt(PI/3)*Sphi)*Ipsi4

  return

  end subroutine getnp4scalar
! 4D method  
  subroutine getnp4oldscalar(ex, X, Y, Z,  chi,  trK,Sphi,        &
                      dxx,  gxy,  gxz,  dyy,  gyz,  dzz, &
                      Axx,  Axy,  Axz,  Ayy,  Ayz,  Azz, &
                      Gmx,  Gmy,  Gmz,                   & 
                      Lap,  Sfx,  Sfy,  Sfz,Rpsi4,Ipsi4, symmetry)

  implicit none

!~~~~~~> Input parameters:

  integer,intent(in ):: ex(1:3),symmetry
  real, intent(in ):: X(1:ex(1)),Y(1:ex(2)),Z(1:ex(3))
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: chi,trK,Sphi
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: dxx,gxy,gxz,dyy,gyz,dzz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Axx,Axy,Axz,Ayy,Ayz,Azz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Gmx,Gmy,Gmz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Lap,Sfx,Sfy,Sfz
  real, dimension(ex(1),ex(2),ex(3)),intent(out) :: Rpsi4,Ipsi4

  real :: PI

  real, parameter :: ZEO = 0.e0, ONE = 1.e0, TWO = 2.e0
  real, parameter :: F1o3 = 1.e0/3.e0, FOUR = 4.e0

  PI = acos(-ONE)

  call getnp4old(ex, X, Y, Z,  chi,  trK,             &
                      dxx,  gxy,  gxz,  dyy,  gyz,  dzz, &
                      Axx,  Axy,  Axz,  Ayy,  Ayz,  Azz, &
                      Gmx,  Gmy,  Gmz,                   & 
                      Lap,  Sfx,  Sfy,  Sfz,Rpsi4,Ipsi4, symmetry)

  Rpsi4 = exp(-FOUR*sqrt(PI/3)*Sphi)*Rpsi4
  Ipsi4 = exp(-FOUR*sqrt(PI/3)*Sphi)*Ipsi4

  return

  end subroutine getnp4oldscalar
!-----------------------------------------------------------------------------
! for shell  
!-----------------------------------------------------------------------------

  subroutine getnp4scalar_ss(ex,crho,sigma,R, X, Y, Z,                               &
               drhodx, drhody, drhodz,                                         &
               dsigmadx,dsigmady,dsigmadz,                                     &
               dRdx,dRdy,dRdz,                                                 &
               drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz,                &
               dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz,    &
               dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz,                            &
               chi, trK, Sphi,&
               dxx,gxy,gxz,dyy,gyz,dzz, &
               Axx,Axy,Axz,Ayy,Ayz,Azz, &
               Gamxxx,Gamxxy,Gamxxz,Gamxyy,Gamxyz,Gamxzz,&
               Gamyxx,Gamyxy,Gamyxz,Gamyyy,Gamyyz,Gamyzz,&
               Gamzxx,Gamzxy,Gamzxz,Gamzyy,Gamzyz,Gamzzz,&
               Rxx,Rxy,Rxz,Ryy,Ryz,Rzz,&
               Rpsi4, Ipsi4, &
               symmetry,sst)

  implicit none

!~~~~~~> Input parameters:

  integer,intent(in ):: ex(1:3),symmetry,sst
  real,intent(in),dimension(ex(1))::crho
  real,intent(in),dimension(ex(2))::sigma
  real,intent(in),dimension(ex(3))::R
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: X,Y,Z
  real,intent(in),dimension(ex(1),ex(2),ex(3))::drhodx, drhody, drhodz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dsigmadx,dsigmady,dsigmadz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dRdx,dRdy,dRdz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: dxx,gxy,gxz,dyy,gyz,dzz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Axx,Axy,Axz,Ayy,Ayz,Azz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: chi,trK,Sphi
! physical second kind of connection  
  real, dimension(ex(1),ex(2),ex(3)),intent(inout) :: Gamxxx, Gamxxy, Gamxxz
  real, dimension(ex(1),ex(2),ex(3)),intent(inout) :: Gamxyy, Gamxyz, Gamxzz
  real, dimension(ex(1),ex(2),ex(3)),intent(inout) :: Gamyxx, Gamyxy, Gamyxz
  real, dimension(ex(1),ex(2),ex(3)),intent(inout) :: Gamyyy, Gamyyz, Gamyzz
  real, dimension(ex(1),ex(2),ex(3)),intent(inout) :: Gamzxx, Gamzxy, Gamzxz
  real, dimension(ex(1),ex(2),ex(3)),intent(inout) :: Gamzyy, Gamzyz, Gamzzz
! physical Ricci tensor  
  real, dimension(ex(1),ex(2),ex(3)),intent(inout) :: Rxx,Rxy,Rxz,Ryy,Ryz,Rzz
  real, dimension(ex(1),ex(2),ex(3)), intent(out):: Rpsi4,Ipsi4

!~~~~~~> Other variables:

  real, dimension(ex(1),ex(2),ex(3)) :: f,fx,fy,fz
  real, dimension(ex(1),ex(2),ex(3)) :: gxx,gyy,gzz
  real, dimension(ex(1),ex(2),ex(3)) :: chix,chiy,chiz,chipn1
  real, dimension(ex(1),ex(2),ex(3)) :: vx,vy,vz,ux,uy,uz,wx,wy,wz
  real, dimension(ex(1),ex(2),ex(3)) :: Exx,Exy,Exz,Eyy,Eyz,Ezz
  real, dimension(ex(1),ex(2),ex(3)) :: Bxx,Bxy,Bxz,Byy,Byz,Bzz
  real, dimension(ex(1),ex(2),ex(3)) :: Axxx,Axxy,Axxz
  real, dimension(ex(1),ex(2),ex(3)) :: Axyx,Axyy,Axyz
  real, dimension(ex(1),ex(2),ex(3)) :: Axzx,Axzy,Axzz
  real, dimension(ex(1),ex(2),ex(3)) :: Ayyx,Ayyy,Ayyz
  real, dimension(ex(1),ex(2),ex(3)) :: Ayzx,Ayzy,Ayzz
  real, dimension(ex(1),ex(2),ex(3)) :: Azzx,Azzy,Azzz
  real, dimension(ex(1),ex(2),ex(3)) :: gupxx,gupxy,gupxz
  real, dimension(ex(1),ex(2),ex(3)) :: gupyy,gupyz,gupzz
  real, dimension(ex(1),ex(2),ex(3)) :: uuwwxx,uuwwxy,uuwwxz,uuwwyy,uuwwyz,uuwwzz
  real, dimension(ex(1),ex(2),ex(3)) :: uwxx,uwxy,uwxz,uwyy,uwyz,uwzz

  real, parameter :: ZEO = 0.e0, ONE = 1.e0, TWO = 2.e0
  real, parameter :: F1o3 = 1.e0/3.e0, FOUR = 4.e0
  real, parameter :: SYM = 1.e0, ANTI= - 1.e0
  integer::i,j,k
  real,parameter::TINYRR=1.d-14
  real :: PI

  PI = acos(-ONE)

  call getnp4_ss(ex,crho,sigma,R, X, Y, Z,                               &
               drhodx, drhody, drhodz,                                         &
               dsigmadx,dsigmady,dsigmadz,                                     &
               dRdx,dRdy,dRdz,                                                 &
               drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz,                &
               dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz,    &
               dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz,                            &
               chi, trK, &
               dxx,gxy,gxz,dyy,gyz,dzz, &
               Axx,Axy,Axz,Ayy,Ayz,Azz, &
               Gamxxx,Gamxxy,Gamxxz,Gamxyy,Gamxyz,Gamxzz,&
               Gamyxx,Gamyxy,Gamyxz,Gamyyy,Gamyyz,Gamyzz,&
               Gamzxx,Gamzxy,Gamzxz,Gamzyy,Gamzyz,Gamzzz,&
               Rxx,Rxy,Rxz,Ryy,Ryz,Rzz,&
               Rpsi4, Ipsi4, &
               symmetry,sst)

  Rpsi4 = exp(-FOUR*sqrt(PI/3)*Sphi)*Rpsi4
  Ipsi4 = exp(-FOUR*sqrt(PI/3)*Sphi)*Ipsi4

  return

  end subroutine getnp4scalar_ss
! 4D method  
  subroutine getnp4oldscalar_ss(ex,crho,sigma,R, X, Y, Z,                               &
               drhodx, drhody, drhodz,                                         &
               dsigmadx,dsigmady,dsigmadz,                                     &
               dRdx,dRdy,dRdz,                                                 &
               drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz,                &
               dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz,    &
               dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz,                            &
                      chi,  trK, Sphi,             &
                      dxx,  gxy,  gxz,  dyy,  gyz,  dzz, &
                      Axx,  Axy,  Axz,  Ayy,  Ayz,  Azz, &
                      Gmx,  Gmy,  Gmz,                   & 
                      Lap,  Sfx,  Sfy,  Sfz,Rpsi4,Ipsi4, symmetry,sst)

  implicit none

!~~~~~~> Input parameters:

  integer,intent(in ):: ex(1:3),symmetry,sst
  real,intent(in),dimension(ex(1))::crho
  real,intent(in),dimension(ex(2))::sigma
  real,intent(in),dimension(ex(3))::R
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: X,Y,Z
  real,intent(in),dimension(ex(1),ex(2),ex(3))::drhodx, drhody, drhodz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dsigmadx,dsigmady,dsigmadz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dRdx,dRdy,dRdz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: chi,trK,Sphi
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: dxx,gxy,gxz,dyy,gyz,dzz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Axx,Axy,Axz,Ayy,Ayz,Azz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Gmx,Gmy,Gmz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Lap,Sfx,Sfy,Sfz
  real, dimension(ex(1),ex(2),ex(3)),intent(out) :: Rpsi4,Ipsi4

  real :: PI

  real, parameter :: ZEO = 0.e0, ONE = 1.e0, TWO = 2.e0
  real, parameter :: F1o3 = 1.e0/3.e0, FOUR = 4.e0

  PI = acos(-ONE)

  call getnp4old_ss(ex,crho,sigma,R, X, Y, Z,                               &
               drhodx, drhody, drhodz,                                         &
               dsigmadx,dsigmady,dsigmadz,                                     &
               dRdx,dRdy,dRdz,                                                 &
               drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz,                &
               dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz,    &
               dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz,                            &
                      chi,  trK,             &
                      dxx,  gxy,  gxz,  dyy,  gyz,  dzz, &
                      Axx,  Axy,  Axz,  Ayy,  Ayz,  Azz, &
                      Gmx,  Gmy,  Gmz,                   & 
                      Lap,  Sfx,  Sfy,  Sfz,Rpsi4,Ipsi4, symmetry,sst)

  Rpsi4 = exp(-FOUR*sqrt(PI/3)*Sphi)*Rpsi4
  Ipsi4 = exp(-FOUR*sqrt(PI/3)*Sphi)*Ipsi4

  return

  end subroutine getnp4oldscalar_ss
