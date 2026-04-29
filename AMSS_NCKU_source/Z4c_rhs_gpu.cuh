#pragma once

#include <math.h>

__device__ __forceinline__ int z4c_idx3d(int i, int j, int k, int pex0, int pex1)
{
    return i + pex0 * (j + pex1 * k);
}

__device__ __forceinline__ bool z4c_is_boundary(int i, int j, int k, int ex0, int ex1, int ex2)
{
    return i == 0 || j == 0 || k == 0 || i == ex0 - 1 || j == ex1 - 1 || k == ex2 - 1;
}
