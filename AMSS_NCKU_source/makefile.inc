#MPI_DIR = /home/foreverhyx/spack/opt/spack/linux-x86_64_v3/intel-oneapi-mpi-2021.17.2-geoxesl7gjei2ybcrfbkeglnhcpiukzn/mpi/2021.17
MPI_DIR = /home/jjsnam/spack/opt/spack/linux-haswell/intel-oneapi-mpi-2021.17.2-tzh7zdi7akujs3w3z6xura62oofpnlw7/mpi/2021.17

CUDA_DIR = /home/jjsnam/spack/opt/spack/linux-icelake/cuda-13.0.2-nxiq75wz7g54wiu5ublimzvgspxrweit/
CUDA_COMPUTE_CAPABILITY = 80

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
MPI_DIR      = /home/jjsnam/hpcx/ompi4
f90          = mpif90
f77          = mpif77
CXX          = mpicxx
CC           = mpicc
CLINKER      = mpicxx
EXTRA_CXXFLAGS = -DMPI_CUDA_AWARE=1 -DGPU_DIAG
EXTRA_CUFLAGS  = -DMPI_CUDA_AWARE=1 -DGPU_DIAG
endif

CXXAPPFLAGS  = -O3 -qopenmp -Wno-deprecated -Dfortran3 -Dnewc -I$(CUDA_DIR)/include -I$(MPI_DIR)/include $(EXTRA_CXXFLAGS)

Cu = $(CUDA_DIR)/bin/nvcc
CUDA_LIB_PATH = -L$(CUDA_DIR)/lib64 -I$(CUDA_DIR)/include
CUDA_APP_FLAGS = -g -Xptxas -O3 --ptxas-options=-v -Dfortran3 -Dnewc -arch=sm_$(CUDA_COMPUTE_CAPABILITY) -I$(MPI_DIR)/include $(EXTRA_CUFLAGS)