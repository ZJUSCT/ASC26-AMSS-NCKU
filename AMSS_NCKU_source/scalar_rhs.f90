
! PIN==0: standard scalar wave
! PIN==1: \block phi = \eta(dphi,dphi)
#define PIN 0

  function compute_rhs_scalar(ex, T, X, Y, Z,                           &
               Sphi,Spi,Sphi_rhs,Spi_rhs,                               &
               Symmetry,Lev,eps) result(gont)
  implicit none

!~~~~~~> Input parameters:

  integer,intent(in ):: ex(1:3), Symmetry,Lev
  real, intent(in ):: T,X(1:ex(1)),Y(1:ex(2)),Z(1:ex(3))
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Sphi,Spi
  real, dimension(ex(1),ex(2),ex(3)),intent(out) :: Sphi_rhs,Spi_rhs
  real,intent(in) :: eps
!  gont = 0: success; gont = 1: something wrong
  integer::gont

!~~~~~~> Other variables:

  real, dimension(ex(1),ex(2),ex(3)) :: fxx,fxy,fxz,fyy,fyz,fzz
  real,dimension(3) ::SSS
  real, parameter :: HALF = 0.5e0, ONE = 1.e0, TWO = 2.e0, FOUR = 4.e0
  real, parameter :: SYM = 1.e0, ANTI= - 1.e0
  real :: tt

!!! sanity check
  tt = sum(Sphi)+sum(Spi)
  if(tt.ne.tt) then
     if(sum(Sphi).ne.sum(Sphi))write(*,*)"scalar_rhs.f90:compute_rhs_scalar find NaN in Sphi"
     if(sum(Spi).ne.sum(Spi))write(*,*)"scalar_rhs.f90:compute_rhs_scalar find NaN in Spi"
     gont = 1
     return
  endif

  Sphi_rhs = Spi !rhs for phi

#if   (PIN == 0)  
  call fdderivs(ex,Sphi,fxx,fxy,fxz,fyy,fyz,fzz,X,Y,Z,SYM ,SYM ,SYM ,Symmetry,Lev)
   Spi_rhs =   fxx + fyy + fzz
#elif (PIN == 1)
  call fdderivs(ex,Sphi,fxx,fxy,fxz,fyy,fyz,fzz,X,Y,Z,SYM ,SYM ,SYM ,Symmetry,Lev)
   Spi_rhs =   Spi*Spi + fxx + fyy + fzz
  call fderivs(ex,Sphi,fxx,fyy,fzz,X,Y,Z,SYM ,SYM ,SYM ,Symmetry,Lev)
   Spi_rhs = Spi_rhs - (fxx*fxx+fyy*fyy+fzz*fzz)
#endif
  if(eps>0)then 
! usual Kreiss-Oliger dissipation      
  SSS(1)=SYM
  SSS(2)=SYM
  SSS(3)=SYM

  call kodis(ex,X,Y,Z,Sphi,Sphi_rhs,SSS,Symmetry,eps)
  call kodis(ex,X,Y,Z,Spi,Spi_rhs,SSS,Symmetry,eps)
  endif

  gont = 0

  return

  end function compute_rhs_scalar
! for shell
  function compute_rhs_scalar_ss(ex, T,crho,sigma,R,x,y,z,                   &
               drhodx, drhody, drhodz,                                         &
               dsigmadx,dsigmady,dsigmadz,                                     &
               dRdx,dRdy,dRdz,                                                 &
               drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz,                &
               dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz,    &
               dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz,                            &
               Sphi,Spi,Sphi_rhs,Spi_rhs,                                      &
               Symmetry,Lev,eps,sst) result(gont)
  implicit none

!~~~~~~> Input parameters:

  integer,intent(in ):: ex(1:3), Symmetry,Lev,sst
  real, intent(in ):: T
  real,intent(in),dimension(ex(1))::crho
  real,intent(in),dimension(ex(2))::sigma
  real,intent(in),dimension(ex(3))::R
  real,intent(in),dimension(ex(1),ex(2),ex(3))::x,y,z
  real,intent(in),dimension(ex(1),ex(2),ex(3))::drhodx, drhody, drhodz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dsigmadx,dsigmady,dsigmadz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dRdx,dRdy,dRdz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Sphi,Spi
  real, dimension(ex(1),ex(2),ex(3)),intent(out) :: Sphi_rhs,Spi_rhs
  real,intent(in) :: eps
!  gont = 0: success; gont = 1: something wrong
  integer::gont

!~~~~~~> Other variables:

  real, dimension(ex(1),ex(2),ex(3)) :: fxx,fxy,fxz,fyy,fyz,fzz
  real,dimension(3) ::SSS
  real, parameter :: HALF = 0.5e0, ONE = 1.e0, TWO = 2.e0, FOUR = 4.e0
  real, parameter :: SYM = 1.e0, ANTI= - 1.e0
  real :: tt

!!! sanity check
  tt = sum(Sphi)+sum(Spi)
  if(tt.ne.tt) then
     if(sum(Sphi).ne.sum(Sphi))write(*,*)"scalar_rhs.f90:compute_rhs_scalar_ss find NaN in Sphi"
     if(sum(Spi).ne.sum(Spi))write(*,*)"scalar_rhs.f90:compute_rhs_scalar_ss find NaN in Spi"
     gont = 1
     return
  endif

  Sphi_rhs = Spi !rhs for phi

#if   (PIN == 0)  
  call fdderivs_shc(ex,Sphi,fxx,fxy,fxz,fyy,fyz,fzz,crho,sigma,R,SYM ,SYM ,SYM ,Symmetry,Lev,sst, &
                       drhodx, drhody, drhodz,                                                    &
                       dsigmadx,dsigmady,dsigmadz,                                                &
                       dRdx,dRdy,dRdz,                                                            &
                       drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz,                           &
                       dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz,               &
                       dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz)

  Spi_rhs = fxx+fyy+fzz
#elif (PIN == 1)
  call fdderivs_shc(ex,Sphi,fxx,fxy,fxz,fyy,fyz,fzz,crho,sigma,R,SYM ,SYM ,SYM ,Symmetry,Lev,sst, &
                       drhodx, drhody, drhodz,                                                    &
                       dsigmadx,dsigmady,dsigmadz,                                                &
                       dRdx,dRdy,dRdz,                                                            &
                       drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz,                           &
                       dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz,               &
                       dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz)
   Spi_rhs =   Spi*Spi + fxx + fyy + fzz
  call fderivs_shc(ex,Sphi,fxx,fyy,fzz,crho,sigma,R,SYM,SYM,SYM,Symmetry,Lev,sst,  &
                       drhodx, drhody, drhodz,                                     &
                       dsigmadx,dsigmady,dsigmadz,                                 &
                       dRdx,dRdy,dRdz)
   Spi_rhs = Spi_rhs - (fxx*fxx+fyy*fyy+fzz*fzz)
#endif

  if(eps>0)then 
! usual Kreiss-Oliger dissipation      
  SSS(1)=SYM
  SSS(2)=SYM
  SSS(3)=SYM

  call kodis_sh(ex,crho,sigma,R,Sphi,Sphi_rhs,SSS,Symmetry,eps,sst)
  call kodis_sh(ex,crho,sigma,R,Spi,Spi_rhs,SSS,Symmetry,eps,sst)
  endif

  gont = 0

  return

  end function compute_rhs_scalar_ss
