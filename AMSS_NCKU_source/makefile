

# The standalone CUDA initial-data target needs neither the evolution toolchain
# nor its mandatory CUDA_DIR/MPI/MKL configuration. Other targets retain it.
ifneq ($(strip $(MAKECMDGOALS)),)
ifeq ($(strip $(filter-out TwoPunctureABE_cuda,$(MAKECMDGOALS))),)
TP_CUDA_ONLY := 1
endif
endif
ifndef TP_CUDA_ONLY
include makefile.inc
endif

.SUFFIXES: .o .f90 .C .for .cu

.f90.o:
	$(f90) $(f90appflags) -c $< -o $@

.C.o:
	${CXX} $(CXXAPPFLAGS) -c $< $(filein) -o $@

.cpp.o:
	${CXX} $(CXXAPPFLAGS) -c $< $(filein) -o $@

.for.o:
	$(f77) -c $< -o $@

.cu.o:
	$(Cu) $(CUDA_APP_FLAGS) -c $< -o $@ $(CUDA_LIB_PATH)

# Input files
C++FILES = ABE.o Ansorg.o Block.o misc.o monitor.o Parallel.o MPatch.o var.o\
           cgh.o bssn_class.o surface_integral.o ShellPatch.o\
	   bssnEScalar_class.o perf.o Z4c_class.o NullShellPatch.o\
	   bssnEM_class.o cpbc_util.o z4c_rhs_point.o checkpoint.o\
           Parallel_bam.o scalar_class.o transpbh.o NullShellPatch2.o\
	   NullShellPatch2_Evo.o writefile_f.o
	   
C++FILES_GPU = ABE.o Ansorg.o Block.o misc.o monitor.o Parallel.o MPatch.o var.o\
           cgh.o surface_integral.o ShellPatch.o\
	   bssnEScalar_class.o perf.o Z4c_class.o NullShellPatch.o\
	   bssnEM_gpu_class.o cpbc_util.o z4c_rhs_point.o checkpoint.o\
           Parallel_bam.o scalar_class.o transpbh.o NullShellPatch2.o\
	   NullShellPatch2_Evo.o \
	   bssn_gpu_class.o bssn_step_gpu.o bssn_macro.o writefile_f.o\
	   bssnEScalar_gpu_class.o bssnEScalar_step_gpu.o\
	   Z4c_step_gpu.o Z4c_gpu_class.o\
	   Parallel_GPU.o helper.o ShellPatch_GPU.o

F90FILES = enforce_algebra.o fmisc.o initial_puncture.o prolongrestrict.o\
	   prolongrestrict_cell.o prolongrestrict_vertex.o\
	   rungekutta4_rout.o bssn_rhs.o diff_new.o kodiss.o kodiss_sh.o\
	   lopsidediff.o sommerfeld_rout.o getnp4.o diff_new_sh.o\
	   shellfunctions.o bssn_rhs_ss.o Set_Rho_ADM.o\
           getnp4EScalar.o bssnEScalar_rhs.o bssn_constraint.o ricci_gamma.o\
           fadmquantites_bssn.o Z4c_rhs.o Z4c_rhs_ss.o point_diff_new_sh.o\
	   cpbc.o getnp4old.o NullEvol.o initial_null.o initial_maxwell.o\
	   getnpem2.o empart.o NullNews.o fourdcurvature.o\
	   bssn2adm.o adm_constraint.o adm_ricci_gamma.o\
	   scalar_rhs.o initial_scalar.o NullEvol2.o initial_null2.o\
	   NullNews2.o tool_f.o

F77FILES = zbesh.o

AHFDOBJS = expansion.o expansion_Jacobian.o patch.o coords.o patch_info.o patch_interp.o patch_system.o \
tgrid.o fd_grid.o ghost_zone.o array.o round.o norm.o fuzzy.o error_exit.o miscfp.o \
linear_map.o cpm_map.o BH_diagnostics.o setup.o horizon_sequence.o find_horizons.o \
initial_guess.o Newton.o Jacobian.o ilucg.o IntPnts0.o IntPnts.o

TwoPunctureFILES = TwoPunctureABE.o TwoPunctures.o 

# Self-contained, serial AMG preconditioner; the spectral operator remains OpenMP.
TwoPunctureFILES += MiniAMGPreconditioner.o minihypre.o
$(TwoPunctureFILES): override CXXAPPFLAGS += -DAMSS_ENABLE_MINIHYPRE
MiniAMGPreconditioner.o: MiniAMGPreconditioner.cpp MiniAMGPreconditioner.h HYPRE.h
	$(CXX) $(CXXAPPFLAGS) -c $< -o $@
minihypre.o: minihypre.cpp HYPRE.h TinyCoarseLU.h
	$(CXX) $(CXXAPPFLAGS) -c $< -o $@
TwoPunctures.o: MiniAMGPreconditioner.h TpInterpolation.h
TwoPunctureABE.o TwoPunctures.o: TpSolverOptions.h

CUDAFILES = fmisc_gpu.o bssn_rhs_gpu.o bssn_rhs_ss_gpu.o bssnEScalar_rhs_gpu.o Z4c_rhs_gpu.o Z4c_rhs_ss_gpu.o bssn_constraint_gpu.o prolongrestrict_cell_gpu.o prolongrestrict_vertex_gpu.o gpu_manager.o enforce_algebra_gpu.o sommerfeld_rout_gpu.o rungekutta4_rout_gpu.o fadmquantites_bssn_gpu.o MPatch_gpu.o ShellPatch_gpu.o surface_integral_gpu.o getnp4_gpu.o diff_new_sh_gpu.o cpbc_gpu.o ricci_gamma_gpu.o getnp4EScalar_gpu.o getnpem2_gpu.o empart_gpu.o adm_ricci_gamma_gpu.o adm_constraint_gpu.o fourdcurvature_gpu.o Set_Rho_ADM_gpu.o

# file dependences
$(C++FILES) $(C++FILES_GPU) $(F90FILES) $(AHFDOBJS) $(CUDAFILES): macrodef.fh

$(C++FILES): Block.h enforce_algebra.h fmisc.h initial_puncture.h macrodef.h\
	     misc.h monitor.h MyList.h Parallel.h MPatch.h prolongrestrict.h\
	     rungekutta4_rout.h var.h bssn_class.h bssn_rhs.h sommerfeld_rout.h\
	     cgh.h surface_integral.h ShellPatch.h shellfunctions.h perf.h\
             fadmquantites_bssn.h cpbc.h getnp4.h initial_null.h NullEvol.h\
	     NullShellPatch.h initial_maxwell.h bssnEM_class.h getnpem2.h\
	     empart.h NullNews.h kodiss.h Parallel_bam.h ricci_gamma.h\
             initial_null2.h NullShellPatch2.h 
             
$(C++FILES_GPU): Block.h enforce_algebra.h fmisc.h initial_puncture.h macrodef.h\
	     misc.h monitor.h MyList.h Parallel.h MPatch.h prolongrestrict.h\
	     rungekutta4_rout.h var.h bssn_rhs.h sommerfeld_rout.h\
	     cgh.h surface_integral.h ShellPatch.h shellfunctions.h perf.h\
             fadmquantites_bssn.h cpbc.h getnp4.h initial_null.h NullEvol.h\
	     NullShellPatch.h initial_maxwell.h bssnEM_class.h getnpem2.h\
	     empart.h NullNews.h kodiss.h Parallel_bam.h ricci_gamma.h\
             initial_null2.h NullShellPatch2.h \
             bssn_gpu_class.h bssnEScalar_class.h bssn_macro.h helper.h \
			 gpu_fusion.h cpbc.h cpbc_gpu.cuh bssnEScalar_rhs_gpu.cuh
             
$(AHFDOBJS): cctk.h cctk_Config.h cctk_Types.h cctk_Constants.h myglobal.h

$(C++FILES) $(C++FILES_GPU) $(AHFDOBJS) $(CUDAFILES): macrodef.h gpu_info.h

$(TwoPunctureFILES): TwoPunctures.h

$(CUDAFILES): kodiss.h derivatives.h gpu_manager.h fmisc.h rungekutta4_rout.h sommerfeld_rout.h derivatives.h \
			  fmisc_gpu.cuh diff_new_gpu.cuh diff_new_sh_gpu.cuh kodiss_sh_gpu.cuh misc_gpu.cuh lopsidediff_gpu.cuh kodiss_gpu.cuh rhs_smem_common.cuh bssnEScalar_rhs_gpu.cuh \
			  bssn_constraint.h bssn_constraint_gpu.cuh adm_ricci_gamma_gpu.cuh bssn2adm_gpu.cuh gpu_common.cuh \
			  gpu_fusion.h cpbc.h cpbc_gpu.cuh ricci_gamma.h Z4c_rhs.h Z4c_rhs_gpu.cuh Z4c_rhs_ss_gpu.cuh point_diff_new_sh_gpu.cuh getnpem2.h getnp4.h

misc.o : zbesh.o

gpu_link.o: $(CUDAFILES)
	$(Cu) -arch=sm_$(CUDA_COMPUTE_CAPABILITY) -dlink $(CUDAFILES) -o $@

# projects
ABE: $(C++FILES) $(F90FILES) $(F77FILES) $(AHFDOBJS) 
	$(CLINKER) $(CXXAPPFLAGS) -o $@ $(C++FILES) $(F90FILES) $(F77FILES) $(AHFDOBJS) $(LDLIBS)
	
ABEGPU: $(C++FILES_GPU) $(F90FILES) $(F77FILES) $(AHFDOBJS) $(CUDAFILES) gpu_link.o
	$(CLINKER) $(CXXAPPFLAGS) -o $@ $(C++FILES_GPU) $(F90FILES) $(F77FILES) $(AHFDOBJS) $(CUDAFILES) gpu_link.o $(LDLIBS)

TwoPunctureABE: $(TwoPunctureFILES)
	$(CLINKER) $(CXXAPPFLAGS) -o $@ $(TwoPunctureFILES) $(LDLIBS)

# Example: make TwoPunctureABE_cuda CUDA_HOME=/usr/local/cuda TP_CUDA_ARCH=80
# This builds only initial data in ../build/twopuncture/cuda/TwoPunctureABE.
# TP_CUDA_CXX is deliberately independent of the evolution MPI compiler.
# Set TP_CUDA_TESTS=1 after tools/twopuncture/build.sh for component checks.
TP_CUDA_CXX ?= g++
TP_CUDA_ARCH ?= $(or $(CUDA_COMPUTE_CAPABILITY),80)
TP_CUDA_TESTS ?= 0
.PHONY: TwoPunctureABE_cuda
TwoPunctureABE_cuda:
	CXX="$(TP_CUDA_CXX)" CUDA_HOME="$(or $(CUDA_HOME),$(CUDA_DIR))" TP_CUDA_ARCH="$(TP_CUDA_ARCH)" TP_CUDA_TESTS="$(TP_CUDA_TESTS)" bash ../tools/twopuncture/build_cuda.sh

C++FILES_GPU_NOTEST = $(filter-out ABE.o,$(C++FILES_GPU))
test_em_kernels: test_em_kernels.o $(C++FILES_GPU_NOTEST) $(F90FILES) $(F77FILES) $(AHFDOBJS) $(CUDAFILES) gpu_link.o
	$(CLINKER) $(CXXAPPFLAGS) -o $@ test_em_kernels.o $(C++FILES_GPU_NOTEST) $(F90FILES) $(F77FILES) $(AHFDOBJS) $(CUDAFILES) gpu_link.o $(LDLIBS)

test_full_step: test_full_step.o $(C++FILES_GPU_NOTEST) $(F90FILES) $(F77FILES) $(AHFDOBJS) $(CUDAFILES) gpu_link.o
	$(CLINKER) $(CXXAPPFLAGS) -o $@ test_full_step.o $(C++FILES_GPU_NOTEST) $(F90FILES) $(F77FILES) $(AHFDOBJS) $(CUDAFILES) gpu_link.o $(LDLIBS)

clean:
	rm *.o gpu_link.o ABE ABEGPU TwoPunctureABE test_em_kernels test_full_step make.log -f
