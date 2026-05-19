
!-----------------------------------------------------------------------------
! ADM quantites for surface intergral
!-----------------------------------------------------------------------------
  subroutine admmass_bssn(ex, X, Y, Z,                            &
               chi    ,   trK, &
               dxx    ,   gxy    ,   gxz    ,   dyy    ,   gyz    ,   dzz    , &
               Axx    ,   Axy    ,   Axz    ,   Ayy    ,   Ayz    ,   Azz    , &
               Gamx   ,  Gamy   ,  Gamz   ,  &
               massx,massy,massz, symmetry)

  implicit none
 !~~~~~~= Input parameters:
 
  integer,intent(in) :: ex(1:3),symmetry
  real, intent(in ):: X(1:ex(1)),Y(1:ex(2)),Z(1:ex(3))
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: dxx,gxy,gxz,dyy,gyz,dzz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Axx,Axy,Axz,Ayy,Ayz,Azz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: chi,trK
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Gamx,Gamy,Gamz
  real, dimension(ex(1),ex(2),ex(3)),intent(out) :: massx,massy,massz
! local variables
  real, dimension(ex(1),ex(2),ex(3)) :: gxx,gyy,gzz
!  inverse metric
  real, dimension(ex(1),ex(2),ex(3)) :: gupxx,gupxy,gupxz
  real, dimension(ex(1),ex(2),ex(3)) :: gupyy,gupyz,gupzz
!  partial derivative of chi, chi_i
  real, dimension(ex(1),ex(2),ex(3)) :: chix,chiy,chiz
  real, dimension(ex(1),ex(2),ex(3)) :: f
  real :: PI, F1o2pi
  real, parameter :: ONE = 1.e0, F1o8 = 1.e0/8.e0
  real, parameter :: SYM = 1.e0, ANTI= - 1.e0
  real            :: dX, dY, dZ

  dX = X(2) - X(1)
  dY = Y(2) - Y(1)
  dZ = Z(2) - Z(1)

       PI = acos( - ONE )
  F1o2pi = ONE / ( 2.e0 * PI )

  gxx = dxx + ONE
  gyy = dyy + ONE
  gzz = dzz + ONE

  gupzz =  gxx * gyy * gzz + gxy * gyz * gxz + gxz * gxy * gyz - &
           gxz * gyy * gxz - gxy * gxy * gzz - gxx * gyz * gyz
  gupxx =   ( gyy * gzz - gyz * gyz ) / gupzz
  gupxy = - ( gxy * gzz - gyz * gxz ) / gupzz
  gupxz =   ( gxy * gyz - gyy * gxz ) / gupzz
  gupyy =   ( gxx * gzz - gxz * gxz ) / gupzz
  gupyz = - ( gxx * gyz - gxy * gxz ) / gupzz
  gupzz =   ( gxx * gyy - gxy * gxy ) / gupzz

  call fderivs(ex,chi,chix,chiy,chiz,X,Y,Z,SYM,SYM,SYM,Symmetry,0)

  f=1/4.e0/(chi+ONE)**1.25e0
! mass_i = (Gami/8 + gupij*phi_j/(4*chi^1.25))/(2*Pi)
  massx = (F1o8*Gamx + f*(gupxx*chix+gupxy*chiy+gupxz*chiz))*F1o2pi
  massy = (F1o8*Gamy + f*(gupxy*chix+gupyy*chiy+gupyz*chiz))*F1o2pi
  massz = (F1o8*Gamz + f*(gupxz*chix+gupyz*chiy+gupzz*chiz))*F1o2pi

  return

  end subroutine admmass_bssn
!-----------------------------------------------------------------------------------------------
! P^i = int r^j p_ji
!-----------------------------------------------------------------------------------------------
  subroutine admmomentum_bssn(ex,                            &
               chi, trK, &
               dxx    ,   gxy    ,   gxz    ,   dyy    ,   gyz    ,   dzz    , &
               Axx    ,   Axy    ,   Axz    ,   Ayy    ,   Ayz    ,   Azz    , &
               Gamx   ,  Gamy   ,  Gamz   ,  &
               pxx,pxy,pxz,pyy,pyz,pzz)

  implicit none
 !~~~~~~= Input parameters:
 
  integer,intent(in) :: ex(1:3)
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: dxx,gxy,gxz,dyy,gyz,dzz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Axx,Axy,Axz,Ayy,Ayz,Azz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: chi,trK
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Gamx,Gamy,Gamz
  real, dimension(ex(1),ex(2),ex(3)),intent(out) :: pxx,pxy,pxz,pyy,pyz,pzz
! local variables
  real, dimension(ex(1),ex(2),ex(3)) :: Kxx,Kxy,Kxz,Kyy,Kyz,Kzz
  real, dimension(ex(1),ex(2),ex(3)) :: gxx,gyy,gzz,chim4
  real :: PI, F1o8pi
  real, parameter :: ONE = 1.e0, F1o3 = 1.e0/3.e0

       PI = acos( - ONE )
  F1o8pi = ONE / ( 8.e0 * PI )

  gxx = dxx + ONE
  gyy = dyy + ONE
  gzz = dzz + ONE

  chim4=1.e0/(chi+ONE)**4
  Kxx = chim4*(Axx+F1o3*gxx*trK)
  Kxy = chim4*(Axy+F1o3*gxy*trK)
  Kxz = chim4*(Axz+F1o3*gxz*trK)
  Kyy = chim4*(Ayy+F1o3*gyy*trK)
  Kyz = chim4*(Ayz+F1o3*gyz*trK)
  Kzz = chim4*(Azz+F1o3*gzz*trK)

  pxx = (Kxx-trK)*F1o8pi
  pxy = (Kxy    )*F1o8pi
  pxz = (Kxz    )*F1o8pi
  pyy = (Kyy-trK)*F1o8pi
  pyz = (Kyz    )*F1o8pi
  pzz = (Kzz-trK)*F1o8pi

  return

  end subroutine admmomentum_bssn
!-----------------------------------------------------------------------------------------------
! S^i = int r^j s_ji
!-----------------------------------------------------------------------------------------------
  subroutine admangularmomentum_bssn(ex,X,Y,Z,&
               pxx,pxy,pxz,pyy,pyz,pzz, &
               sxx,sxy,sxz,syx,syy,syz,szx,szy,szz)

  implicit none
 !~~~~~~= Input parameters:
 
  integer,intent(in) :: ex(1:3)
  real, intent(in ):: X(1:ex(1)),Y(1:ex(2)),Z(1:ex(3))
  real, dimension(ex(1),ex(2),ex(3)),intent(in) :: pxx,pxy,pxz,pyy,pyz,pzz
  real, dimension(ex(1),ex(2),ex(3)),intent(out) :: sxx,sxy,sxz,syx,syy,syz,szx,szy,szz
!local variable
  real, dimension(ex(1),ex(2),ex(3))::XX,YY,ZZ
  integer::i,j,k

  do j = 1,ex(2)
  do k = 1,ex(3)
     XX(:,j,k) = X
  enddo
  enddo

  do i = 1,ex(1)
  do k = 1,ex(3)
     YY(i,:,k) = Y
  enddo
  enddo

  do i = 1,ex(1)
  do j = 1,ex(2)
     ZZ(i,j,:) = Z
  enddo
  enddo

  sxx = YY*pxy - ZZ*pxz
  sxy = YY*pyy - ZZ*pyz
  sxz = YY*pyz - ZZ*pzz
  syx = ZZ*pxy - YY*pxz
  syy = ZZ*pyy - YY*pyz
  syz = ZZ*pyz - YY*pzz
  szx = XX*pxy - YY*pxx
  szy = XX*pyy - YY*pxy
  szz = XX*pyz - YY*pxz

  return

  end subroutine admangularmomentum_bssn

! for shell
  subroutine admmass_bssn_ss(ex,crho,sigma,R, X, Y, Z,                         &
               drhodx, drhody, drhodz,                                         &
               dsigmadx,dsigmady,dsigmadz,                                     &
               dRdx,dRdy,dRdz,                                                 &
               drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz,                &
               dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz,    &
               dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz,                            &
               chi    ,   trK, &
               dxx    ,   gxy    ,   gxz    ,   dyy    ,   gyz    ,   dzz    , &
               Axx    ,   Axy    ,   Axz    ,   Ayy    ,   Ayz    ,   Azz    , &
               Gamx   ,  Gamy   ,  Gamz   ,  &
               massx,massy,massz, symmetry,sst)

  implicit none
 !~~~~~~= Input parameters:
 
  integer,intent(in) :: ex(1:3),symmetry,sst
  real,intent(in),dimension(ex(1))::crho
  real,intent(in),dimension(ex(2))::sigma
  real,intent(in),dimension(ex(3))::R
  real, intent(in ):: X(1:ex(1)),Y(1:ex(2)),Z(1:ex(3))
  real,intent(in),dimension(ex(1),ex(2),ex(3))::drhodx, drhody, drhodz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dsigmadx,dsigmady,dsigmadz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dRdx,dRdy,dRdz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::drhodxx,drhodxy,drhodxz,drhodyy,drhodyz,drhodzz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dsigmadxx,dsigmadxy,dsigmadxz,dsigmadyy,dsigmadyz,dsigmadzz
  real,intent(in),dimension(ex(1),ex(2),ex(3))::dRdxx,dRdxy,dRdxz,dRdyy,dRdyz,dRdzz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: dxx,gxy,gxz,dyy,gyz,dzz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Axx,Axy,Axz,Ayy,Ayz,Azz
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: chi,trK
  real, dimension(ex(1),ex(2),ex(3)),intent(in ) :: Gamx,Gamy,Gamz
  real, dimension(ex(1),ex(2),ex(3)),intent(out) :: massx,massy,massz
! local variables
  real, dimension(ex(1),ex(2),ex(3)) :: gxx,gyy,gzz
!  inverse metric
  real, dimension(ex(1),ex(2),ex(3)) :: gupxx,gupxy,gupxz
  real, dimension(ex(1),ex(2),ex(3)) :: gupyy,gupyz,gupzz
!  partial derivative of chi, chi_i
  real, dimension(ex(1),ex(2),ex(3)) :: chix,chiy,chiz
  real, dimension(ex(1),ex(2),ex(3)) :: f
  real :: PI, F1o2pi
  real, parameter :: ONE = 1.e0, F1o8 = 1.e0/8.e0
  real, parameter :: SYM = 1.e0, ANTI= - 1.e0
  real            :: dX, dY, dZ

  dX = X(2) - X(1)
  dY = Y(2) - Y(1)
  dZ = Z(2) - Z(1)

       PI = acos( - ONE )
  F1o2pi = ONE / ( 2.e0 * PI )

  gxx = dxx + ONE
  gyy = dyy + ONE
  gzz = dzz + ONE

  gupzz =  gxx * gyy * gzz + gxy * gyz * gxz + gxz * gxy * gyz - &
           gxz * gyy * gxz - gxy * gxy * gzz - gxx * gyz * gyz
  gupxx =   ( gyy * gzz - gyz * gyz ) / gupzz
  gupxy = - ( gxy * gzz - gyz * gxz ) / gupzz
  gupxz =   ( gxy * gyz - gyy * gxz ) / gupzz
  gupyy =   ( gxx * gzz - gxz * gxz ) / gupzz
  gupyz = - ( gxx * gyz - gxy * gxz ) / gupzz
  gupzz =   ( gxx * gyy - gxy * gxy ) / gupzz

  call fderivs_shc(ex,chi,chix,chiy,chiz,crho,sigma,R, SYM, SYM,SYM,Symmetry,0,sst,          &
                       drhodx, drhody, drhodz,                                               &
                       dsigmadx,dsigmady,dsigmadz,                                           &
                       dRdx,dRdy,dRdz)

  f=1/4.e0/(chi+ONE)**1.25e0
! mass_i = (Gami/8 + gupij*phi_j/(4*chi^1.25))/(2*Pi)
  massx = (F1o8*Gamx + f*(gupxx*chix+gupxy*chiy+gupxz*chiz))*F1o2pi
  massy = (F1o8*Gamy + f*(gupxy*chix+gupyy*chiy+gupyz*chiz))*F1o2pi
  massz = (F1o8*Gamz + f*(gupxz*chix+gupyz*chiy+gupzz*chiz))*F1o2pi

  return

  end subroutine admmass_bssn_ss
