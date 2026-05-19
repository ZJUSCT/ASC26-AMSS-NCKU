#ifndef GPU_FUSION_H
#define GPU_FUSION_H

#define MAX_FUSED_VARS 32

struct FusedVars {
    int num_vars;
    float* ptrs[MAX_FUSED_VARS];
    float SoA0[MAX_FUSED_VARS];
    float SoA1[MAX_FUSED_VARS];
    float SoA2[MAX_FUSED_VARS];
};

// 用于 t+dt, t -> t+a*dt 的三变量插值
struct FusedTimeVars3 {
    int num_vars;
    float* ptrs1[MAX_FUSED_VARS];
    float* ptrs2[MAX_FUSED_VARS];
    float* ptrs3[MAX_FUSED_VARS];
};

// 用于 t+dt, t, t-dt -> t+a*dt 的四变量插值
struct FusedTimeVars4 {
    int num_vars;
    float* ptrs1[MAX_FUSED_VARS];
    float* ptrs2[MAX_FUSED_VARS];
    float* ptrs3[MAX_FUSED_VARS];
    float* ptrs4[MAX_FUSED_VARS];
};

struct FusedRK4Vars {
    int num_vars;
    float* f0[MAX_FUSED_VARS];
    float* f1[MAX_FUSED_VARS];
    float* f_rhs[MAX_FUSED_VARS];
};

struct FusedSommerfeldVars {
    int num_vars;
    float* f0[MAX_FUSED_VARS];
    float* f_out[MAX_FUSED_VARS]; // 用于 f 或 f_rhs
    float propspeed[MAX_FUSED_VARS];
    float SoA0[MAX_FUSED_VARS];
    float SoA1[MAX_FUSED_VARS];
    float SoA2[MAX_FUSED_VARS];
};

#endif /* GPU_FUSION_H */