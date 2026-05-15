#MPI_DIR = /home/foreverhyx/spack/opt/spack/linux-x86_64_v3/intel-oneapi-mpi-2021.17.2-geoxesl7gjei2ybcrfbkeglnhcpiukzn/mpi/2021.17

CUDA_DIR = /nfs/asc26/AMSS-NCKU/spack/opt/spack/linux-icelake/cuda-13.0.2-ycgjmcko5k2gcnqrmfbo6yto5bxkx5dq/
CUDA_COMPUTE_CAPABILITY = 80
NVSHMEM_DIR = /nfs/asc26/AMSS-NCKU/spack/opt/spack/linux-icelake/nvshmem-3.4.5-fjvrmncfy6u6bhf356a7ianjf4ovpxwn

USE_CUDA_MPI ?= 0
USE_NVSHMEM ?= 0
ifeq ($(USE_NVSHMEM), 1)
override USE_CUDA_MPI = 1
endif

filein  =
LDLIBS  = -lifcoremt -L$(CUDA_DIR)/lib64 -lcudart

f90appflags  = -O3 -fpp -qopenmp

# DEFAULT: Intel MPI
f90          = mpiifx
f77          = mpiifx
CXX          = mpiicpx
CC           = mpiicc
CLINKER      = mpiicpx
EXTRA_CXXFLAGS = 
EXTRA_CUFLAGS  = 

# CUDA-aware MPI
ifeq ($(USE_CUDA_MPI), 1)
f90          = mpif90
f77          = mpif77
CXX          = mpicxx
CC           = mpicc
CLINKER      = mpicxx
EXTRA_CXXFLAGS = -DMPI_CUDA_AWARE=1
EXTRA_CUFLAGS  = -DMPI_CUDA_AWARE=1
endif

ifeq ($(USE_NVSHMEM), 1)
NVSHMEM_INC = -I$(NVSHMEM_DIR)/include
NVSHMEM_LIBDIR = -L$(NVSHMEM_DIR)/lib
NVSHMEM_LIBS = $(NVSHMEM_LIBDIR) -lnvshmem_host -lnvshmem_device
EXTRA_CXXFLAGS += -DUSE_NVSHMEM=1 $(NVSHMEM_INC)
EXTRA_CUFLAGS  += -DUSE_NVSHMEM=1 $(NVSHMEM_INC) -rdc=true
LDLIBS += $(NVSHMEM_LIBS) -Wl,-rpath,$(NVSHMEM_DIR)/lib
NVSHMEM_DLINK_LIBS = $(NVSHMEM_LIBDIR) -lnvshmem_device
endif

CXXAPPFLAGS  = -O3 -qopenmp -Wno-deprecated -Dfortran3 -Dnewc -I$(CUDA_DIR)/include $(EXTRA_CXXFLAGS)

Cu = $(CUDA_DIR)/bin/nvcc
CUDA_LIB_PATH = -L$(CUDA_DIR)/lib64 -I$(CUDA_DIR)/include $(NVSHMEM_INC)
CUDA_APP_FLAGS = -g -Xptxas -O3 --ptxas-options=-v -Dfortran3 -Dnewc -arch=sm_$(CUDA_COMPUTE_CAPABILITY) $(EXTRA_CUFLAGS)
CUDA_DLINK_FLAGS = -arch=sm_$(CUDA_COMPUTE_CAPABILITY) $(if $(filter 1,$(USE_NVSHMEM)),-rdc=true,)
