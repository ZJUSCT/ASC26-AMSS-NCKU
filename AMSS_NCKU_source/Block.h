
#ifndef BLOCK_H
#define BLOCK_H

#include <mpi.h>
#include "macrodef.h" //need dim here; Vertex or Cell
#include "var.h"
#include "MyList.h"

#include "gpu_manager.h"

class Block
{

public:
   int shape[dim];
   float bbox[2 * dim];
   float *X[dim];
   int rank; // where the real data locate in
   int lev, cgpu;
   int ingfs, fngfs;
   int *(*igfs);
   float *(*fgfs); // fine grid functions

   // GPU Shadow pointers and valid flags
   int shape_pad[dim]; // shape with ghost zones for GPU memory allocation
   float *d_X[dim];
   float *(*d_fgfs), *(*d_fgfs_base);
   float *d_fgfs_transfer_buffer;
   bool *cpu_valid;
   bool *gpu_valid;
   cudaStream_t stream;

public:
   Block() {};
   Block(int DIM, int *shapei, float *bboxi, int ranki, int ingfsi, int fngfs, int levi, const int cgpui = 0);

   ~Block();

   void checkBlock();

   float getdX(int dir);
   void swapList(MyList<var> *VarList1, MyList<var> *VarList2, int myrank);

   void require_on_gpu(int var_index);
   void require_on_cpu(int var_index);
   void mark_gpu_modified(int var_index);
   void mark_cpu_modified(int var_index);

   void move_to_gpu(MyList<var> *VarList);
   void move_to_cpu(MyList<var> *VarList);
};

#endif /* BLOCK_H */
