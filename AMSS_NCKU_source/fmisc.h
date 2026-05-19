
#ifndef FMISC_H
#define FMISC_H

#ifdef fortran1
#define f_interp_2 interp_2
#define f_pointcopy pointcopy
#define f_copy copy
#define f_global_interp global_interp
#define f_global_interp_ss global_interp_ss
#define f_global_interp_ss_2d global_interp_ss_2d
#define f_global_interpind global_interpind
#define f_global_interpind2d global_interpind2d
#define f_global_interpind1d global_interpind1d
#define f_l2normhelper l2normhelper
#define f_l2normhelper_sh l2normhelper_sh
#define f_l2normhelper_sh_rms l2normhelper_sh_rms
#define f_average average
#define f_average3 average3
#define f_average2 average2
#define f_average2p average2p
#define f_average2m average2m
#define f_lowerboundset lowerboundset
#define f_set_value set_value
#define f_add_value add_value
#define f_array_add array_add
#define f_array_copy array_copy
#define f_array_subtract array_subtract
#define f_fft four1
#define f_find_maximum find_maximum
#define f_polint polint
#define f_d2dump d2dump
#endif
#ifdef fortran2
#define f_interp_2 INTERP_2
#define f_pointcopy POINTCOPY
#define f_copy COPY
#define f_global_interp GLOBAL_INTERP
#define f_global_interp_ss GLOBAL_INTERP_SS
#define f_global_interp_ss_2d GLOBAL_INTERP_SS_2D
#define f_global_interpind GLOBAL_INTERPIND
#define f_global_interpind2d GLOBAL_INTERPIND2D
#define f_global_interpind1d GLOBAL_INTERPIND1D
#define f_l2normhelper L2NORMHELPER
#define f_l2normhelper_sh L2NORMHELPER_SH
#define f_l2normhelper_sh_rms L2NORMHELPER_SH_RMS
#define f_average AVERAGE
#define f_average3 AVERAGE3
#define f_average2 AVERAGE2
#define f_average2p AVERAGE2P
#define f_average2m AVERAGE2M
#define f_lowerboundset LOWERBOUNDSET
#define f_set_value SET_VALU
#define f_add_value ADD_VALUE
#define f_array_add ARRAY_ADD
#define f_array_copy ARRAY_COPY
#define f_array_subtract ARRAY_SUBTRACT
#define f_fft FOUR1
#define f_find_maximum FIND_MAXIMUM
#define f_polint POLINT
#define f_d2dump D2DUMP
#endif
#ifdef fortran3
#define f_interp_2 interp_2_
#define f_pointcopy pointcopy_
#define f_copy copy_
#define f_global_interp global_interp_
#define f_global_interp_ss global_interp_ss_
#define f_global_interp_ss_2d global_interp_ss_2d_
#define f_global_interpind global_interpind_
#define f_global_interpind2d global_interpind2d_
#define f_global_interpind1d global_interpind1d_
#define f_l2normhelper l2normhelper_
#define f_l2normhelper_sh l2normhelper_sh_
#define f_l2normhelper_sh_rms l2normhelper_sh_rms_
#define f_average average_
#define f_average3 average3_
#define f_average2 average2_
#define f_average2p average2p_
#define f_average2m average2m_
#define f_lowerboundset lowerboundset_
#define f_set_value set_value_
#define f_add_value add_value_
#define f_array_add array_add_
#define f_array_copy array_copy_
#define f_array_subtract array_subtract_
#define f_fft four1_
#define f_find_maximum find_maximum_
#define f_polint polint_
#define f_d2dump d2dump_
#endif

extern "C"
{
	void f_pointcopy(int &,
					 float *, float *, int *, float *,
					 float &, float &, float &, float &);
}

extern "C"
{
	void f_copy(int &,
				float *, float *, int *, float *,
				float *, float *, int *, float *,
				float *, float *);
}

extern "C"
{
	void f_global_interp(int *, float *, float *, float *,
						 float *, float &,
						 float &, float &, float &,
						 int &, float *, int &);
}

extern "C"
{
	void f_global_interp_ss(int *, float *, float *, float *,
							float *, float &,
							float &, float &, float &,
							int &, float *, int &, int &);
}

extern "C"
{
	void f_global_interp_ss_2d(int *, float *, float *, int &,
							   float *, float &,
							   float &, float &,
							   int &, float *, int &, int &);
}

extern "C"
{
	void f_global_interpind(int *, float *, float *, float *,
							float *, float &,
							float &, float &, float &,
							int &, float *, int &,
							int *, float *, int &);
}

extern "C"
{
	void f_global_interpind2d(int *, float *, float *, float *,
							  float *, float &,
							  float &, float &, float &,
							  int &, float *, int &,
							  int *, float *, int &);
}

extern "C"
{
	void f_global_interpind1d(int *, float *, float *, float *,
							  float *, float &,
							  float &, float &, float &,
							  int &, float *, int &,
							  int *, float *, int &, int &);
}

extern "C"
{
	void f_l2normhelper(int *, float *, float *, float *,
						float &, float &, float &,
						float &, float &, float &,
						float *, float &, int &);
}

extern "C"
{
	void f_l2normhelper_sh(int *, float *, float *, float *,
						   float &, float &, float &,
						   float &, float &, float &,
						   float *, float &, int &, int &, int &);
}

extern "C"
{
	void f_l2normhelper_sh_rms(int *, float *, float *, float *,
							   float &, float &, float &,
							   float &, float &, float &,
							   float *, float &, int &, int &, int &, int &);
}

extern "C"
{
	void f_average(int *, float *, float *, float *);
}

extern "C"
{
	void f_average3(int *, float *, float *, float *);
}

extern "C"
{
	void f_average2(int *, float *, float *, float *, float *);
}

extern "C"
{
	void f_average2p(int *, float *, float *, float *, float *);
}

extern "C"
{
	void f_average2m(int *, float *, float *, float *, float *);
}

extern "C"
{
	void f_lowerboundset(int *, float *, float &);
}

#if 0
extern "C" { void f_interp_2( int *, float *,
	                    float &, int &,int &,int &,int &,int &,int &,
	                    float &,float &,float &,
			    int &, float *,
			    int &
			    );}
#endif

extern "C"
{
	void f_set_value(int *, float *, float &);
}
extern "C"
{
	void f_add_value(int *, float *, float &);
}
extern "C"
{
	void f_array_add(int *, float *, float *);
}
extern "C"
{
	void f_array_copy(int *, float *, float *);
}
extern "C"
{
	void f_array_subtract(int *, float *, float *);
}

extern "C"
{
	void f_fft(float *, int &, int &);
}

extern "C"
{
	void f_find_maximum(int *,
						float *, float *, float *, float *,
						float &, float *, int *, int *);
}

extern "C"
{
	void f_polint(float *, float *, float &, float &, float &, int &);
}

extern "C"
{
	void f_d2dump(int &, float *, float *, int *, float *, float *, int &, float *);
}

#ifdef USE_GPU
#include <cuda_runtime.h>
#include "MPatch.h"
#include "MyList.h"
#include "var.h"

void gpu_lowerboundset_launch(
    cudaStream_t &stream,
    int ex[3], int pex[3],
    float* d_chi0, float TINNY
);

void gpu_pack_launch(
    cudaStream_t stream, const float* d_src_3d, float* d_dst_1d,
    int src_pnx, int src_pny, int dst_nx, int dst_ny, int dst_nz,
    int off_x, int off_y, int off_z
);

void gpu_unpack_launch(
    cudaStream_t stream, const float* d_src_1d, float* d_dst_3d,
    int dst_pnx, int dst_pny, int src_nx, int src_ny, int src_nz,
    int off_x, int off_y, int off_z
);

void gpu_set_value_launch(cudaStream_t stream, const int ex[3], const int pex[3], float* d_data, float value);
void gpu_add_value_launch(cudaStream_t stream, const int ex[3], const int pex[3], float* d_data, float value);
void gpu_array_copy_launch(cudaStream_t stream, const int ex[3], const int pex[3], float* d_dst, const float* d_src);
void gpu_array_add_launch(cudaStream_t stream, const int ex[3], const int pex[3], float* d_dst, const float* d_src);
void gpu_array_subtract_launch(cudaStream_t stream, const int ex[3], const int pex[3], float* d_dst, const float* d_src);

void gpu_scan_nan_launch(
    cudaStream_t stream, const int ex[3], const int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_f, int* d_count, float* d_first_xyzf
);

void gpu_pointcopy_cell_launch(
    cudaStream_t stream,
    const int ext_out[3], const int pext_out[3],
    float* d_data_out,
    const float llbout[3], const float uubout[3],
    float xx, float yy, float zz, float dv
);

void gpu_copy_cell_launch(
    cudaStream_t stream,
    const int ext_out[3], const int pext_out[3], float* d_data_out,
    const float llbout[3], const float uubout[3],
    const int ext_in[3], const int pext_in[3], const float* d_data_in,
    const float llbin[3], const float uubin[3],
    const float lcopy[3], const float ucopy[3]
);

void gpu_average_launch(cudaStream_t stream, const int ex[3], const int pex[3], const float* d_f1, const float* d_f2, float* d_fout);
void gpu_average3_launch(cudaStream_t stream, const int ex[3], const int pex[3], const float* d_f1, const float* d_f2, float* d_fout);
void gpu_average2_launch(cudaStream_t stream, const int ex[3], const int pex[3], const float* d_f1, const float* d_f2, const float* d_f3, float* d_fout);
void gpu_average2p_launch(cudaStream_t stream, const int ex[3], const int pex[3], const float* d_f1, const float* d_f2, const float* d_f3, float* d_fout);
void gpu_average2m_launch(cudaStream_t stream, const int ex[3], const int pex[3], const float* d_f1, const float* d_f2, const float* d_f3, float* d_fout);

void gpu_interp_2_launch(
    cudaStream_t stream,
    const int ex[3], const int pex[3],
    const float* d_f, float* d_f_int,
    int il, int jl, int kl,
    float Dx, float Dy, float Dz,
    int ordn, const float SoA[3]
);

void gpu_polint_launch(cudaStream_t stream, const float* d_xa, const float* d_ya, float x, float* d_y, float* d_dy, int ordn);

void gpu_polin2_launch(
    cudaStream_t stream,
    const float* d_x1a, const float* d_x2a, const float* d_ya,
    float x1, float x2, float* d_y, float* d_dy, int ordn
);

void gpu_polin3_launch(
    cudaStream_t stream,
    const float* d_x1a, const float* d_x2a, const float* d_x3a, const float* d_ya,
    float x1, float x2, float x3, float* d_y, float* d_dy, int ordn
);

void gpu_d2dump_launch(
    cudaStream_t stream, const int ex[3], const int pex[3],
    const float* d_data_in, float* d_data_out,
    const float llb[3], const float uub[3],
    int gord, const float SoA[3]
);

void gpu_global_interp_launch(
    cudaStream_t stream,
    int NN, int DIM,
    float* d_XX_0, float* d_XX_1, float* d_XX_2,
    int shape_0, int shape_1, int shape_2,
    int pshape_0, int pshape_1, int pshape_2,
    float* d_X_0, float* d_X_1, float* d_X_2,
    float* d_field,
    float llb_0, float llb_1, float llb_2,
    float uub_0, float uub_1, float uub_2,
    float DH_0, float DH_1, float DH_2,
    int ordn, float SoA_0, float SoA_1, float SoA_2,
    int Symmetry, int var_idx, int num_var,
    float* d_shellf, int* d_weight
);

void gpu_global_interp_scalar_launch(
    cudaStream_t stream,
    const int ex[3], const int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_f, float* d_f_int,
    float x1, float y1, float z1,
    int ordn, const float SoA[3], int symmetry
);

void gpu_global_interp_ss_launch(
    cudaStream_t stream,
    const int ex[3], const int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_f, float* d_f_int,
    float x1, float y1, float z1,
    int ordn, const float SoA[3], int sst
);

void gpu_global_interp_ss_2d_launch(
    cudaStream_t stream,
    const int ex[3], const int pex[3],
    const float* d_X, const float* d_Y,
    const float* d_f, float* d_f_int,
    float x1, float y1, int indZ,
    int ordn, const float SoA[3], int sst
);

void gpu_l2normhelper_launch(
    cudaStream_t stream,
    const int* ex, const int* pex,
    const float* X, const float* Y, const float* Z,
    float xmin, float ymin, float zmin,
    float xmax, float ymax, float zmax,
    const float* d_f, float* d_sum, int gw
);

void gpu_l2normhelper_sh_launch(
    cudaStream_t stream,
    const int* ex, const int* pex,
    const float* X, const float* Y, const float* Z,
    float xmin, float ymin, float zmin,
    float xmax, float ymax, float zmax,
    const float* d_f, float* d_sum, int gw, int ogw, int Symmetry
);

void gpu_l2normhelper_sh_rms_launch(
    cudaStream_t stream,
    const int* ex, const int* pex,
    const float* X, const float* Y, const float* Z,
    float xmin, float ymin, float zmin,
    float xmax, float ymax, float zmax,
    const float* d_f, float* d_sum, int gw, int ogw, int Symmetry, int* d_count
);

void gpu_global_interpind_launch(
    cudaStream_t stream,
    const int ex[3], const int pex[3],
    const float* d_f, float* d_f_int,
    int ordn, const float SoA[3],
    const int* d_inds, const float* d_coef, int sst
);

void gpu_global_interpind2d_launch(
    cudaStream_t stream,
    const int ex[3], const int pex[3],
    const float* d_f, float* d_f_int,
    int ordn, const float SoA[3],
    const int* d_inds, const float* d_coef, int sst
);

void gpu_global_interpind1d_launch(
    cudaStream_t stream,
    const int ex[3], const int pex[3],
    const float* d_f, float* d_f_int,
    int ordn, const float SoA[3],
    const int* d_inds, const float* d_coef, int sst, int dumyd
);

void gpu_find_maximum_launch(
    cudaStream_t stream,
    const int ex[3], const int pex[3],
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_fun,
    float* d_val, float* d_pos,
    const int llb[3], const int uub[3],
    int* d_tmp_idx
);

void gpu_ffact_launch(cudaStream_t stream, int n, float* d_out);
void gpu_wigner_d_launch(cudaStream_t stream, int l, int m, int s, float costheta, float* d_out);
void gpu_yslm_launch(
    cudaStream_t stream, int s, int l, int m, float theta, float phi,
    float* d_real_out, float* d_imag_out
);

void gpu_global_interp_amr_launch(
    cudaStream_t stream,
    int active_count, int DIM,
    int* d_active_indices,
    float* d_XX_0, float* d_XX_1, float* d_XX_2,
    int shape_0, int shape_1, int shape_2,
    int pshape_0, int pshape_1, int pshape_2,
    float* d_X_0, float* d_X_1, float* d_X_2,
    float* d_field,
    int ordn, float SoA_0, float SoA_1, float SoA_2,
    int Symmetry, int var_idx, int num_var,
    float* d_shellf
);

void gpu_apply_symmetry_bd(
    cudaStream_t stream,
    int extc0, int extc1, int extc2,
    int pextc0, int pextc1, int pextc2,
    float* __restrict__ func,
    float SoA0, float SoA1, float SoA2
);

void gpu_apply_symmetry_bd_fused_launch(
    cudaStream_t stream,
    int extc0, int extc1, int extc2,
    int pextc0, int pextc1, int pextc2,
    float* chi, float* trK,
    float* dxx, float* gxy, float* gxz, float* dyy, float* gyz, float* dzz,
    float* Axx, float* Axy, float* Axz, float* Ayy, float* Ayz, float* Azz,
    float* Gamx, float* Gamy, float* Gamz, float* Lap,
    float* betax, float* betay, float* betaz,
    float* dtSfx, float* dtSfy, float* dtSfz
);

void gpu_apply_scalar_symmetry_launch(
    cudaStream_t stream,
    int extc0, int extc1, int extc2,
    int pextc0, int pextc1, int pextc2,
    float* Sphi, float* Spi
);

#include "gpu_fusion.h"

void gpu_apply_symmetry_bd_vars_launch(
    cudaStream_t stream,
    int extc0, int extc1, int extc2,
    int pextc0, int pextc1, int pextc2,
    FusedVars vars
);

void gpu_fused_pack_launch(
    cudaStream_t stream,
    FusedVars vars, float* d_dst_1d,
    int src_pnx, int src_pny,
    int dst_nx, int dst_ny, int dst_nz,
    int off_x, int off_y, int off_z
);

void gpu_fused_unpack_launch(
    cudaStream_t stream, 
    const float* d_src_1d, FusedVars vars,
    int dst_pnx, int dst_pny,
    int src_nx, int src_ny, int src_nz,
    int off_x, int off_y, int off_z
);

void gpu_fused_time_interp_3_launch(cudaStream_t stream, const int ext[3], const int pext[3], FusedTimeVars3 vars, int tindex);

void gpu_fused_time_interp_4_launch(cudaStream_t stream, const int ext[3], const int pext[3], FusedTimeVars4 vars, int tindex);

void gpu_fused_global_interp_launch(
    cudaStream_t stream,
    int NN, int DIM,
    float* d_XX_0, float* d_XX_1, float* d_XX_2,
    int shape_0, int shape_1, int shape_2,
    int pshape_0, int pshape_1, int pshape_2,
    float* d_X_0, float* d_X_1, float* d_X_2,
    FusedVars vars,
    float llb_0, float llb_1, float llb_2,
    float uub_0, float uub_1, float uub_2,
    float DH_0, float DH_1, float DH_2,
    int ordn, int Symmetry,
    int base_var_idx, int total_num_var,
    float* d_shellf, int* d_weight
);

void gpu_fused_global_interp_amr_launch(
    cudaStream_t stream,
    int active_count, int DIM,
    int* d_active_indices,
    float* d_XX_0, float* d_XX_1, float* d_XX_2,
    int shape_0, int shape_1, int shape_2,
    int pshape_0, int pshape_1, int pshape_2,
    float* d_X_0, float* d_X_1, float* d_X_2,
    FusedVars vars,
    int ordn, int Symmetry,
    int base_var_idx, int total_num_var,
    float* d_shellf
);

void gpu_batch_interp_ss_launch(
    cudaStream_t stream,
    int NN, int DIM, int sst,
    float* d_XX_0, float* d_XX_1, float* d_XX_2,
    int shape_0, int shape_1, int shape_2,
    int pshape_0, int pshape_1, int pshape_2,
    float* d_X_0, float* d_X_1, float* d_X_2,
    float* d_field,
    float llb_0, float llb_1, float llb_2,
    float uub_0, float uub_1, float uub_2,
    int ordn, float SoA_0, float SoA_1, float SoA_2,
    int Symmetry, int var_idx, int num_var,
    float* d_shellf, int* d_weight
);

#endif /* USE_GPU */

#endif /* FMISC_H */
