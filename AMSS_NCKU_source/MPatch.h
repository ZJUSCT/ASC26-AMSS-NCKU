
#ifndef PATCH_H
#define PATCH_H

#include <mpi.h>
#include "MyList.h"
#include "Block.h"
#include "var.h"
#include "macrodef.h" //need dim here; Vertex or Cell; ghost_width

class Patch
{

public:
    int lev;
    int shape[dim];
    float bbox[2 * dim]; // this bbox includes buffer points
    MyList<Block> *blb, *ble;
    int lli[dim], uui[dim]; // denote the buffer points on each boundary

public:
    Patch() {};
    Patch(int DIM, int *shapei, float *bboxi, int levi, bool buflog, int Symmetry);

    ~Patch();

    void checkPatch(bool buflog);
    void checkPatch(bool buflog, const int out_rank);
    void checkBlock();
    void Interp_Points(MyList<var> *VarList,
                             int NN, float **XX,
                             float *Shellf, int Symmetry);
    bool Interp_ONE_Point(MyList<var> *VarList, float *XX,
                                 float *Shellf, int Symmetry);
    float getdX(int dir);

    void Find_Maximum(MyList<var> *VarList, float *XX,
                            float *Shellf);

    bool Find_Point(float *XX);

    void Interp_Points(MyList<var> *VarList,
                             int NN, float **XX,
                             float *Shellf, int Symmetry, MPI_Comm Comm_here);
    bool Interp_ONE_Point(MyList<var> *VarList, float *XX,
                                 float *Shellf, int Symmetry, MPI_Comm Comm_here);
    void Find_Maximum(MyList<var> *VarList, float *XX,
                            float *Shellf, MPI_Comm Comm_here);
    void Interp_Points_GPU(
        cudaStream_t stream,
        MyList<var> *VarList,
        int NN, float **d_XX,
        float *d_Shellf, int Symmetry
    );
    void Interp_Points_GPU(
        cudaStream_t stream,
        MyList<var> *VarList,
        int NN, float **d_XX,
        float *d_Shellf, int Symmetry, MPI_Comm Comm_here);
    bool Interp_ONE_Point_GPU(
        cudaStream_t stream,
        MyList<var> *VarList,
        float *d_XX_0, float *d_XX_1, float *d_XX_2,
        float *d_Shellf, int Symmetry);
    bool Interp_ONE_Point_GPU(
        cudaStream_t stream,
        MyList<var> *VarList,
        float *d_XX_0, float *d_XX_1, float *d_XX_2,
        float *d_Shellf, int Symmetry, MPI_Comm Comm_here);
    void Find_Maximum_GPU(
        cudaStream_t stream,
        MyList<var> *VarList,
        float *d_XX, float *d_Shellf);
    void Find_Maximum_GPU(
        cudaStream_t stream,
        MyList<var> *VarList,
        float *d_XX, float *d_Shellf, MPI_Comm Comm_here);
    bool Interp_N_Points_GPU(
        MyList<var> *VarList,
        int NN, float *d_XX_0, float *d_XX_1, float *d_XX_2,
        float *d_shellf, int *d_weight, int Symmetry
    );
};

void gpu_normalize_shellf_launch(
    cudaStream_t stream,
    int NN, int num_var,
    float* d_Shellf,
    const int* d_Weight,
    int* d_err_flag
);

void gpu_find_maximum_launch(
    cudaStream_t stream,
    int shape_0, int shape_1, int shape_2,
    int pshape_0, int pshape_1, int pshape_2,
    const float* d_X, const float* d_Y, const float* d_Z,
    const float* d_fun,
    int llb_0, int llb_1, int llb_2,
    int uub_0, int uub_1, int uub_2,
    float* d_max_val, float* d_max_pos_x, float* d_max_pos_y, float* d_max_pos_z);

#endif /* PATCH_H */
