
!-----------------------------------------------------------------------------
!
! Setting initial scalar with spherical Gauss profile centered at shell r=R0
! with width WD and amplitude A
!
!-----------------------------------------------------------------------------

  subroutine get_initial_scalar(ex, X, Y, Z,Sphi,Spi,R0,WD,A)
  implicit none

!~~~~~~> Input parameters

  integer,intent(in ):: ex(1:3)
  real, intent(in ):: X(1:ex(1)),Y(1:ex(2)),Z(1:ex(3)),R0,WD,A
  real, dimension(ex(1),ex(2),ex(3)), intent(out):: Sphi,Spi

!~~~~~~> Local variables

  real :: rr
  integer::i,j,k
  real, parameter :: ZEO = 0.e0,TWO=2.e0

!$OMP PARALLEL DO COLLAPSE(3) DEFAULT(SHARED) PRIVATE(i,j,k,rr)
  do k=1,ex(3)
  do j=1,ex(2)
  do i=1,ex(1)
     rr = sqrt(X(i)*X(i)+Y(j)*Y(j)+Z(k)*Z(k))-R0
     Sphi(i,j,k) = A*exp(-rr*rr/TWO/WD/WD)
  enddo
  enddo
  enddo
!$OMP END PARALLEL DO

  Spi = ZEO

  return

  end subroutine get_initial_scalar
! for shell
  subroutine get_initial_scalar_sh(ex, X, Y, Z,Sphi,Spi,R0,WD,A)
  implicit none

!~~~~~~> Input parameters

  integer,intent(in ):: ex(1:3)
  real, intent(in ):: R0,WD,A
  real, dimension(ex(1),ex(2),ex(3)), intent(in):: X, Y, Z
  real, dimension(ex(1),ex(2),ex(3)), intent(out):: Sphi,Spi

!~~~~~~> Local variables

  real :: rr
  integer::i,j,k
  real, parameter :: ZEO = 0.e0,TWO=2.e0

!$OMP PARALLEL DO COLLAPSE(3) DEFAULT(SHARED) PRIVATE(i,j,k,rr)
  do k=1,ex(3)
  do j=1,ex(2)
  do i=1,ex(1)
     rr = sqrt(X(i,j,k)*X(i,j,k)+Y(i,j,k)*Y(i,j,k)+Z(i,j,k)*Z(i,j,k))-R0
     Sphi(i,j,k) = A*exp(-rr*rr/TWO/WD/WD)
  enddo
  enddo
  enddo
!$OMP END PARALLEL DO

  Spi = ZEO

  return

  end subroutine get_initial_scalar_sh
