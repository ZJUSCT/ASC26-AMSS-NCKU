#MPI_DIR = /home/foreverhyx/spack/opt/spack/linux-x86_64_v3/intel-oneapi-mpi-2021.17.2-geoxesl7gjei2ybcrfbkeglnhcpiukzn/mpi/2021.17

CUDA_DIR = /usr/local/cuda/
CUDA_COMPUTE_CAPABILITY = 80

filein  =
HPCX_MPI_LIB = /home/shouss/hpcx/hpcx-v2.25.1-gcc-doca_ofed-debian13-cuda13-x86_64/ompi/lib

filein  =
IFX_LIB = /home/shouss/spack/var/spack/environments/amss/.spack-env/view/compiler/2025.3/lib
LDLIBS  = -lgfortran -L$(IFX_LIB) -Wl,-rpath,$(IFX_LIB) -lifcoremt -limf -lsvml -L$(CUDA_DIR)/lib64 -L$(HPCX_MPI_LIB) -Wl,-rpath,$(HPCX_MPI_LIB) -L/home/shouss/miniconda3/envs/amss/lib -Wl,-rpath,/home/shouss/miniconda3/envs/amss/lib -lcudart

f90appflags  = -O3 -cpp -fopenmp

# DEFAULT: OpenMPI (HPC-X)
f90          = mpif90
f77          = mpif77
CXX          = mpicxx
CC           = mpicc
CLINKER      = mpicxx
EXTRA_CXXFLAGS =
EXTRA_CUFLAGS  =

# CUDA-aware MPI
ifeq ($(USE_CUDA_MPI), 1)
CXX          = mpicxx
CC           = mpicc
CLINKER      = mpicxx
EXTRA_CXXFLAGS = -DMPI_CUDA_AWARE=1
EXTRA_CUFLAGS  = -DMPI_CUDA_AWARE=1
endif

CXXAPPFLAGS  = -O3 -fPIC -fopenmp -Wno-deprecated -Dfortran3 -Dnewc -I$(CUDA_DIR)/include $(EXTRA_CXXFLAGS)

Cu = $(CUDA_DIR)/bin/nvcc
CUDA_LIB_PATH = -L$(CUDA_DIR)/lib64 -I$(CUDA_DIR)/include
CUDA_APP_FLAGS = -g -Xptxas -O3 --ptxas-options=-v -Dfortran3 -Dnewc -arch=sm_$(CUDA_COMPUTE_CAPABILITY) $(EXTRA_CUFLAGS)
