#!/bin/bash
# Build and run the Fortran-GPU comparison test
# Usage: ./build_fortran_compare.sh [GW] [GAUGE]
# Example: ./build_fortran_compare.sh 3 0

set -e

GW=${1:-3}
GAUGE=${2:-0}
SRCDIR="../AMSS_NCKU_source"
TESTNAME="test_bssn_rhs_fortran_compare"

# Load compilers
spack load intel-oneapi-compilers intel-oneapi-mpi 2>/dev/null || true

# Compiler commands from makefile.inc
CUDA_DIR=$(ls -d /home/jjsnam/spack/opt/spack/linux-*/cuda-*/ 2>/dev/null | head -1)
if [ -z "$CUDA_DIR" ]; then
    CUDA_DIR=$(dirname $(dirname $(which nvcc 2>/dev/null || echo "/usr/local/cuda/bin/nvcc")))
fi
NVCC="${CUDA_DIR}/bin/nvcc"
MPIIFX=mpiifx
MPIICPX=mpiicpx

# Flags
F90FLAGS="-O3 -fpp -Dfortran3 -Dnewc"
CXXFLAGS="-O3 -qopenmp -Wno-deprecated -Dfortran3 -Dnewc -I${CUDA_DIR}/include"
CUDAFLAGS="-g -Xptxas -O3 --ptxas-options=-v -Dfortran3 -Dnewc -arch=sm_80 -I${SRCDIR} -I/usr/mpi/gcc/openmpi-4.1.9a1/include"

echo "=== Building Fortran-GPU comparison test ==="
echo "  ghost_width=$GW, GAUGE=$GAUGE"
echo "  CUDA_DIR=$CUDA_DIR"
echo "  NVCC=$NVCC"

# Create temporary macrodef.fh with specified GW and GAUGE
MACRODEF="${SRCDIR}/macrodef.fh"
MACRODEF_BAK="${SRCDIR}/macrodef.fh.bak"
cp "$MACRODEF" "$MACRODEF_BAK"

# Generate macrodef.fh with specified parameters
cat > "$MACRODEF" <<EOF

#define tetradtype 2

#define Cell

#define ghost_width ${GW}


#define GAUGE ${GAUGE}

#define CPBC_ghost_width  (ghost_width)

#define ABV 0

#define EScalar_CC 2

#if 0

define tetradtype
    v:r; u: phi; w: theta
    tetradtype 0
    v^a = (x,y,z)
    orthonormal order: v,u,w
    m = (phi - i theta)/sqrt(2) following Frans, Eq.(8) of  PRD 75, 124018(2007)
    tetradtype 1
    orthonormal order: w,u,v
    m = (theta + i phi)/sqrt(2) following Sperhake, Eq.(3.2) of  PRD 85, 124062(2012)
    tetradtype 2
    v_a = (x,y,z)
    orthonormal order: v,u,w
    m = (phi - i theta)/sqrt(2) following Frans, Eq.(8) of  PRD 75, 124018(2007)

define Cell or Vertex
    Cell center or Vertex center

define ghost_width
    2nd order: 2
    4th order: 3
    6th order: 4
    8th order: 5

define WithShell
    use shell or not

define CPBC
    use constraint preserving boundary condition or not
    only affect Z4c
    CPBC only supports WithShell

define GAUGE
    0: B^i gauge
    1: David puncture gauge
    2: MB B^i gauge
    3: RIT B^i gauge
    4: MB beta gauge (beta gauge not means Eq.(3) of PRD 84, 124006)
    5: RIT beta gauge (beta gauge not means Eq.(3) of PRD 84, 124006)
    6: MGB1 B^i gauge
    7: MGB2 B^i gauge

define CPBC_ghost_width  (ghost_width)
    buffer points for CPBC boundary

define ABV
    0: using BSSN variable for constraint violation and psi4 calculation
    1: using ADM variable for constraint violation and psi4 calculation

define EScalar_CC
Type of Potential and Scalar Distribution in F(R) Scalar-Tensor Theory
    1: Case C of 1112.3928, V=0
    2: shell with   phi(r) = phi0 * a2^2/(1+a2^2), f(R) = R+a2*R^2 induced V
    3: ground state of Schrodinger-Newton system,  f(R) = R+a2*R^2 induced V
    4: a2 = +oo and phi(r) = phi0 * 0.5 * ( tanh((r+r0)/sigma) - tanh((r-r0)/sigma) )
    5: shell with   phi(r) = phi0 * Exp(-(r-r0)**2/sigma), V = 0

#endif

EOF

# Cleanup function
restore_macrodef() {
    mv "$MACRODEF_BAK" "$MACRODEF"
}
trap restore_macrodef EXIT

# Build directory
BUILDDIR="build_gw${GW}_gauge${GAUGE}"
mkdir -p "$BUILDDIR"

# ---- Compile Fortran files needed by f_compute_rhs_bssn ----
F90_FILES="fmisc.f90 diff_new.f90 lopsidediff.f90 kodiss.f90 bssn_rhs.f90"
for f in $F90_FILES; do
    base=$(basename "$f" .f90)
    echo "  Compiling Fortran: $f"
    $MPIIFX $F90FLAGS -I${SRCDIR} -c ${SRCDIR}/$f -o ${BUILDDIR}/${base}.o
done

# ---- Compile minimal C++ files (transpbh for setpbh/getpbh) ----
echo "  Compiling C++: transpbh.C"
$MPIICPX $CXXFLAGS -I${SRCDIR} -c ${SRCDIR}/transpbh.C -o ${BUILDDIR}/transpbh.o

# ---- Compile CUDA files needed by gpu_compute_rhs_bssn_launch ----
CU_FILES="fmisc_gpu.cu bssn_rhs_gpu.cu gpu_manager.cu"
for f in $CU_FILES; do
    base=$(basename "$f" .cu)
    echo "  Compiling CUDA: $f"
    $NVCC $CUDAFLAGS -c ${SRCDIR}/$f -o ${BUILDDIR}/${base}.o
done

# CUDA device link
echo "  CUDA device link..."
$NVCC -arch=sm_80 -dlink ${BUILDDIR}/fmisc_gpu.o ${BUILDDIR}/bssn_rhs_gpu.o ${BUILDDIR}/gpu_manager.o -o ${BUILDDIR}/gpu_link.o

# ---- Compile test ----
echo "  Compiling test: ${TESTNAME}.C"
$MPIICPX $CXXFLAGS -I${SRCDIR} -c ${TESTNAME}.C -o ${BUILDDIR}/${TESTNAME}.o

# ---- Link ----
echo "  Linking..."
$MPIICPX -o ${BUILDDIR}/${TESTNAME} \
    ${BUILDDIR}/${TESTNAME}.o \
    ${BUILDDIR}/transpbh.o \
    ${BUILDDIR}/fmisc.o ${BUILDDIR}/diff_new.o ${BUILDDIR}/lopsidediff.o ${BUILDDIR}/kodiss.o ${BUILDDIR}/bssn_rhs.o \
    ${BUILDDIR}/gpu_link.o ${BUILDDIR}/fmisc_gpu.o ${BUILDDIR}/bssn_rhs_gpu.o ${BUILDDIR}/gpu_manager.o \
    -L${CUDA_DIR}/lib64 -lcudart -lifcoremt -lstdc++

echo ""
echo "=== Running test (GW=$GW, GAUGE=$GAUGE) ==="
echo ""
${BUILDDIR}/${TESTNAME}
EXITCODE=$?

echo ""
if [ $EXITCODE -eq 0 ]; then
    echo "=== TEST PASSED (GW=$GW, GAUGE=$GAUGE) ==="
else
    echo "=== TEST FAILED (GW=$GW, GAUGE=$GAUGE) ==="
fi

exit $EXITCODE
