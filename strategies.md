GPU 全量移植
    Padding 内存布局与对齐
    kernel 优化：
        Shared memory for stencil
        warp divergence reduction
        mathematical optimization for less computation workload
    Kernel Fusion & Fission
        合并 RHS 计算中的相关大 kernel，减少 Gamxxx、Rxx 等中间场变量的写回与保存。
        将 advection dissipation 等复杂 kernel 拆分或重写，降低单 kernel 内部同步压力。
        还有 prolong restrict 高频次小 kernel 合并成一次。
    CUDA-Aware MPI 与通信路径优化
        引入 HPC-X / OpenMPI + UCX 路径，直接使用 device pointer 参与 MPI 通信。