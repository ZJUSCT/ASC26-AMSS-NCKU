CUDA_DIR = /usr/local/cuda/
CUDA_COMPUTE_CAPABILITY = 80

HPCX_MPI_DIR  = /home/shouss/hpcx/hpcx-v2.25.1-gcc-doca_ofed-debian13-cuda13-x86_64/ompi
HPCX_MPI_LIB  = $(HPCX_MPI_DIR)/lib
HPCX_MPI_INC  = $(HPCX_MPI_DIR)/include
HPCX_MPI_BIN  = $(HPCX_MPI_DIR)/bin

filein  =
LDLIBS  = -lgfortran -L$(CUDA_DIR)/lib64 -L$(HPCX_MPI_LIB) -Wl,-rpath,$(HPCX_MPI_LIB) -L/home/shouss/miniconda3/envs/amss/lib -Wl,-rpath,/home/shouss/miniconda3/envs/amss/lib -lcudart

f90appflags  = -O3 -cpp -fopenmp -fPIC

# Use hpcx OpenMPI compilers (OPAL_PREFIX must be set when invoking make)
f90          = $(HPCX_MPI_BIN)/mpif90
f77          = $(HPCX_MPI_BIN)/mpif77
CXX          = $(HPCX_MPI_BIN)/mpicxx
CC           = $(HPCX_MPI_BIN)/mpicc
CLINKER      = $(HPCX_MPI_BIN)/mpicxx
EXTRA_CXXFLAGS =
EXTRA_CUFLAGS  =

# CUDA-aware MPI
ifeq ($(USE_CUDA_MPI), 1)
CXX          = $(HPCX_MPI_BIN)/mpicxx
CC           = $(HPCX_MPI_BIN)/mpicc
CLINKER      = $(HPCX_MPI_BIN)/mpicxx
EXTRA_CXXFLAGS = -DMPI_CUDA_AWARE=1
EXTRA_CUFLAGS  = -DMPI_CUDA_AWARE=1
endif

CXXAPPFLAGS  = -O3 -fPIC -fopenmp -Wno-deprecated -fpermissive -Dfortran3 -Dnewc -I$(CUDA_DIR)/include -I$(HPCX_MPI_INC) $(EXTRA_CXXFLAGS)

Cu = $(CUDA_DIR)/bin/nvcc
CUDA_LIB_PATH = -L$(CUDA_DIR)/lib64 -I$(CUDA_DIR)/include
CUDA_APP_FLAGS = -g -Xptxas -O3 --ptxas-options=-v -Dfortran3 -Dnewc -arch=sm_$(CUDA_COMPUTE_CAPABILITY) -I$(HPCX_MPI_INC) $(EXTRA_CUFLAGS)
