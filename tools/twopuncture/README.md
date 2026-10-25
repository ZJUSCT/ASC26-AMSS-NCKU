# 手写 mini V-cycle 初值求解器

仅运行 TwoPunctureABE 初值；写出初值后退出。独立构建无需启动演化。
`minihypre.cpp` / `HYPRE*.h` 是本项目手写 API 兼容层，不依赖官方 HYPRE 或 MPI。

## 构建与启用

最小 CPU 构建（g++、OpenMP、Python 3、Git）：
```bash
bash tools/twopuncture/build.sh
cd /path/to/case  # 包含 TwoPunctureinput.par
/path/to/repo/build/twopuncture/mini/TwoPunctureABE --preconditioner=mini --backend=cpu --spectral-backend=cpu
```
原 relaxation 可用 `--preconditioner=relax`；编入 MKL 的版本可用 `--preconditioner=pardiso`。

优化 CPU 构建需要 serial FP64 FFTW 开发头文件和 Intel MKL：
```bash
TP_FFTW_INCLUDE=/path/to/fftw/include \
TP_FFTW_LIBRARY=/path/to/libfftw3.so \
TP_MKL_ROOT=/path/to/mkl bash tools/twopuncture/build_cpu_spectral.sh
```
MKL 目录需含 `include/mkl_pardiso.h` 和 `lib/libmkl_rt.so*`。输出位于
`build/twopuncture/cpu-j-cache/`，构建脚本保存源码、依赖、参数和二进制哈希，拒绝覆盖已有二进制。

已验证的单核配置（在算例目录运行）：
```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
AMSS_TP_CPU_TRANSFORM=fftw AMSS_TP_GPU_JDV=0 AMSS_TP_INTERPOLATION=weights \
AMSS_TP_AMG_CPU_MODE=serial AMSS_TP_AMG_SETUP_MODE=omp AMSS_TP_AMG_CPU_FUSION=1 \
AMSS_TP_AMG_COARSE=lu AMSS_TP_AMG_CYCLES=4 AMSS_TP_AMG_RAP=spa \
AMSS_TP_AMG_DEPTH=bounded_lu AMSS_TP_AMG_REFRESH_INTERVAL=0 \
/path/to/repo/build/twopuncture/cpu-j-cache/TwoPunctureABE --preconditioner=mini --backend=cpu --spectral-backend=cpu
```
CPU J 几何/背景缓存可选 `AMSS_TP_CPU_JDV_CACHE=1`，默认关闭；每线性系统刷新当前物理背景和质量系数。
该优化是公共优化，比较 Pardiso 时也应启用同一开关。FFTW 路径包含原始 direct 残差验算及必要的有界校正。

可选 CPU/GPU 混合构建：`TP_CUDA_TESTS=0 TP_CUDA_ARCH=80 bash tools/twopuncture/build_cuda.sh`。
使用 `--preconditioner=mini --backend=cpu --spectral-backend=cuda` 和 `AMSS_TP_GPU_JDV=1`；预条件器在CPU、谱/Jdv在GPU。
CUDA V-cycle 后端另用 `--backend=cuda`。双卡使用能力不等于双卡稳定加速，本文不作该承诺。

## 验证与结果

见 [RESULTS.md](RESULTS.md)。`build.sh` 从原始提交 b9e45a1 构建独立残差 oracle。
`benchmark.py --exe EXE --oracle ORACLE --case INPUT --output NEW_DIR --threads 1 --cpus 0`
只执行一次初值并验收；转发选项使用 `--solver-arg=--preconditioner=mini`，环境使用 `--env NAME=VALUE`。
`run_single_core_suite.py` 支持同二进制正反交替五轮及固定比例多网格；`summarize_single_core_suite.py` 独立重读输出、原算子验收与运行期证据。
`test_cpu_jacobian`、`test_cpu_spectral_transforms`、`test_amg_rap_spa` 由优化构建产生。

实现采用 Newton/BiCGSTAB 外层，手写稀疏 AMG V-cycle 预条件；一次构造并复用有限差分 Jacobian 层次，外层仍使用当前谱 Jacobian。
单次建层/应用近线性不意味着完整初值 O(N)：谱操作、direct 收尾及迭代数增长仍影响端到端复杂度。
