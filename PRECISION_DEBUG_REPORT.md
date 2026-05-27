# BSSN-EScalar 精度调试报告

**日期**: 2026-05-26  
**分支**: feature/issue-27（已 merge `main@9ce3162`）  
**测试**: `BSSN_EScalar_Input`，`mpirun -np 4 ./ABEGPU`，演化到 t=200  
**baseline**: `/pool/nvme/asc26/AMSS/input_example/BSSN_EScalar_Input/AMSS_NCKU_output/`

---

## TL;DR

**精度不到机器精度的根本原因不在 GPU evolution，而在 TwoPunctureABE 的初始数据生成**。

| 计算阶段 | 实测相对误差量级 | 是否机器精度 |
|---------|----------------|------------|
| TwoPunctureABE 输出 `Ansorg.psid`（OMP=48，run-to-run） | **1.2e-10** | **否** |
| TwoPunctureABE 输出 `Ansorg.psid`（OMP=1，run-to-run） | **0.0** | **是（bit-identical）** |
| t=0 黑洞位置（直接采样 IC） | 0–1e-12 | 是 |
| t=0 ADM 质量（球面积分） | 5e-5 | 否（IC 噪声经积分放大） |
| t=200 BH 轨迹半径（chaos amplification） | 1e-5 | — |

**问题代码**：`AMSS_NCKU_source/TwoPunctures.C:982-998` 中 `norm2()` 和 `scalarproduct()` 的 `#pragma omp parallel for reduction(+:result)`。OpenMP 规约的部分和合并顺序由实现决定，48 线程下 run-to-run 不可重现。

**修复方向**：让 TwoPunctureABE 用单线程（`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`），或者把 norm2/scalarproduct 改成手写确定性规约。

---

## 1. 量化的"非机器精度"

### 1.1 IC（`Ansorg.psid`）

baseline 与 local（GPU run）逐 double 比较（共 65000 个 double）：

| 指标 | 数值 |
|------|------|
| bit-identical 比例 | 0/65000 (0%) |
| 最大绝对误差 | 1.16e-12 |
| 最大相对误差 | 2.91e-10 |
| 平均相对误差 | 9.3e-12 |
| 99 百分位相对误差 | 1.6e-10 |

所有差异均在 Newton tol（`5e-12` 绝对）之内 —— 两个 IC 都"合法"，只是 Newton 走到了不同的局部解。

### 1.2 演化场（`bssn_ADMQs.dat`、`bssn_BH.dat`）

| 时间 | BH1 半径 rel | BH2 半径 rel | ADM 质量 rel |
|------|-------------|-------------|------------|
| 0.000 | 0 | 0 | 4.9e-5 |
| 0.326 | 0 | 0 | 5.2e-5 |
| 3.255 | 1.7e-10 | 1.6e-7 | 5.2e-5 |
| 32.55 | 5.1e-9 | 3.8e-8 | 9.4e-5 |
| 130.2 | 1.1e-5 | 2.2e-6 | 8.2e-5 |
| 199.87 | 1.1e-5 | 2.5e-5 | 6.4e-5 |

**重要观察**：
- BH 位置在 t=0–1.6 完全 bit-identical（说明 IC→Cartesian 插值给同样的 IC 是稳定的）
- ADM 质量在 t=0 就有 5e-5 差异 → **球面积分对 IC 噪声非常敏感**
- BH 轨迹从 t≈3 开始累积误差，到 t=200 达到 ~1e-5（BBH Lyapunov 放大）

---

## 2. 根因定位：对照实验

我用同一个 `TwoPunctureABE` 二进制和 `TwoPunctureinput.par`，跑了 5 次：

| Run | 配置 | 与对照的差异 |
|-----|------|-------------|
| A | OMP=48，relax 预条件（`AMSS_TP_PARDISO` unset） | — |
| B | **同 A** | vs A：334429 字节差，rel max=**1.2e-10**，bit-identical=5/65000 |
| C | OMP=48，Pardiso 预条件（`AMSS_TP_PARDISO=1`） | vs A：rel max=7.5e-11 |
| D | **OMP=1，MKL=1**，relax | — |
| E | **同 D** | vs D：**0 字节差，rel max=0.0，bit-identical=65000/65000** |

**结论**：
1. **同设置 run-to-run 不可重现**（A vs B 差 1.2e-10）→ 不是输入/编译差异引起。
2. **OMP=1 完全确定**（D vs E 完全 bit-identical）→ 非确定性来源是多线程。
3. **Pardiso vs relax 量级相同**（A vs C ~7e-11）→ 不是预条件器问题。

---

## 3. 代码定位

`AMSS_NCKU_source/TwoPunctures.C:982-998`：

```cpp
double TwoPunctures::norm2(double *v, int n)
{
  double result = 0;
#pragma omp parallel for reduction(+:result) schedule(static)
  for (int i = 0; i < n; i++)
    result += v[i] * v[i];
  return sqrt(result);
}

double TwoPunctures::scalarproduct(double *v, double *w, int n)
{
  double result = 0;
#pragma omp parallel for reduction(+:result) schedule(static)
  for (int i = 0; i < n; i++)
    result += v[i] * w[i];
  return result;
}
```

这两个函数是 BiCGStab 内积/范数核心，被调用 6 次/迭代（行 1644, 1657, 1696, 1702, 1737, 1747）。

**OpenMP `reduction(+:)` 规范不要求确定性**：
- 各线程在自己负责的块内部以确定顺序累加（`schedule(static)` 保证）
- 但**线程之间部分和的最终合并**顺序由运行时调度决定（取决于线程到达 barrier 顺序、cache 状态等）
- 浮点加法不结合 → 合并顺序不同 → 结果不同

观察 A 和 B 的 BiCGStab 收敛日志：前几次 Newton 迭代完全一致，但在某次 BiCGStab 第 6 步开始 omega 在第 4 位发散（`-1.609` vs `-1.610`）。这就是某次 `scalarproduct` 调用返回了不同低位的值，从此整个 Newton-BiCGStab 轨迹分叉。

---

## 4. 为何 baseline 和 local 差距更大（22.6% 字节、rel ~2.9e-10）

除了 OpenMP 噪声，baseline 与 local 还有这些差异：

- **baseline 二进制（May 1）build 于 `f56e6c3` 之前**，没有 Pardiso 代码路径
- **local 二进制（May 24）build 于 `f56e6c3` 之后**，由于 shell 历史中曾用 `AMSS_TP_PARDISO=1 ./run.sh`，local run 实际启用了 Pardiso（见 `[Profile] pardiso analyze 1 / factor 1 / solve 99`）

但即便如此，A vs C（同二进制、relax vs Pardiso）的差异（7.5e-11）和 A vs B（同设置）的差异（1.2e-10）是同量级，说明**关键问题是 OpenMP 规约的非确定性，不是预条件器选择**。

---

## 5. GPU evolution 是否引入额外误差？

部分引入，但**远不是主要因素**。

证据：
- 同一份 IC 在 GPU vs CPU 上演化的 FP 路径必然不同（FMA、warp reduction、kernel launch 顺序等），但每步只引入 ~1e-15 量级噪声
- BBH 演化对 IC 扰动的 Lyapunov 放大率约 **e^(t/τ)，τ≈30M**，所以 t=200 时放大约 e^7 ≈ 1100
- 1e-10（IC seed）× 1100 ≈ 1e-7（演化驱动的下界）
- 实测 t=200 BH 轨迹 rel ~1e-5：比纯 IC 放大略高，说明 GPU 步进确实增加了一些 FP 噪声，但**量级被 IC 噪声主导**

如果 IC 是 bit-identical 的（OMP=1），GPU 演化噪声大约会贡献 1e-15 × 1100 ≈ 1e-12 的 BH 轨迹差异 —— 这就接近真正的"机器精度边界"。

---

## 6. 可行的修复

按代价从低到高：

### A. 仅 IC 阶段单线程（推荐先试）
最简单：在 `makefile_and_run.py` 的 `run_TwoPunctureABE()` 里强制：
```python
tp_env["OMP_NUM_THREADS"] = "1"
tp_env["MKL_NUM_THREADS"] = "1"
```
- **代价**：TwoPunctureABE 从 7s（48 线程 Pardiso）涨到 ~6 分钟（单线程）。一次性 IC 生成，演化只跑一次时可接受。
- **效果**：IC bit-identical，GPU evolution 噪声成为唯一误差源（预期 BH 轨迹 RMS 降到 ~1e-7 量级）

### B. 改写 norm2/scalarproduct 为确定性规约
固定 chunk 大小、固定 root-thread 合并顺序的二阶段规约（pairwise summation 也能改善）：
```cpp
double norm2_det(double *v, int n) {
  const int NT = omp_get_max_threads();
  std::vector<double> partial(NT, 0.0);
  #pragma omp parallel
  {
    int tid = omp_get_thread_num();
    int chunk = (n + NT - 1) / NT;
    int lo = tid * chunk, hi = std::min(n, lo + chunk);
    double s = 0;
    for (int i = lo; i < hi; i++) s += v[i] * v[i];
    partial[tid] = s;
  }
  double total = 0;
  for (int t = 0; t < NT; t++) total += partial[t];  // 固定顺序
  return sqrt(total);
}
```
- **代价**：少量重构，编译，回归测试
- **效果**：在固定 OMP_NUM_THREADS 下完全确定（不同线程数仍会不同，但每次启动数相同就稳定）

### C. 调紧 Newton tol 并不解决问题
Newton tol 调到 1e-14 也只是把 IC 收敛得更深，但只要 BiCGStab 内积本身非确定，每次仍会落到不同的 deep-local-min。**不推荐**。

---

## 7. 验证步骤

完成 A 或 B 后，运行：
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./TwoPunctureABE   # 两次
cmp run1/Ansorg.psid run2/Ansorg.psid  # 应该完全相同
```

然后运行 `./run.sh cuda` 并比较 `bssn_BH.dat`：
- 修复后期望：`python3 validate_rms.py` 输出 RMS << 1e-5（应该到 ~1e-8 量级，剩余来自 GPU FP 演化）
- 当前实测：RMS ≈ 8.6e-6

---

## 附录：本次诊断使用的命令

```bash
# 把当前 TwoPunctureABE 在隔离目录跑两次（同 48 线程 relax）
mkdir -p /tmp/tp_test_A /tmp/tp_test_B
cp AMSS-NCKU_result/.../TwoPunctureABE AMSS-NCKU_result/.../TwoPunctureinput.par /tmp/tp_test_A/
cp AMSS-NCKU_result/.../TwoPunctureABE AMSS-NCKU_result/.../TwoPunctureinput.par /tmp/tp_test_B/
. /home/jjsnam/spack/share/spack/setup-env.sh
spack load intel-oneapi-compilers@2025.3.2 intel-oneapi-mkl@2025.3.1
export OMP_NUM_THREADS=48
cd /tmp/tp_test_A && unset AMSS_TP_PARDISO && ./TwoPunctureABE > log
cd /tmp/tp_test_B && unset AMSS_TP_PARDISO && ./TwoPunctureABE > log
cmp /tmp/tp_test_A/Ansorg.psid /tmp/tp_test_B/Ansorg.psid

# 单线程对照
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cp -r /tmp/tp_test_A /tmp/tp_test_D
cp -r /tmp/tp_test_A /tmp/tp_test_E
cd /tmp/tp_test_D && ./TwoPunctureABE > log
cd /tmp/tp_test_E && ./TwoPunctureABE > log
cmp /tmp/tp_test_D/Ansorg.psid /tmp/tp_test_E/Ansorg.psid   # 期望 identical
```

---

# 后续：BH 轨迹 GPU vs CPU 精度（2026-05-27 后续调查）

## 起因

发现固定 IC 后（直接 copy baseline 的 `Ansorg.psid`，并强制 `AMSS_ARCHFLAGS=""` 重 build），
`validate_rms.py` 仍报 `Max RMS(r) = 0.000858%` ≈ 8.6e-6 —— **没掉**。说明 RMS 不只是
TwoPuncture 的 IC 噪声，还有 GPU evolution 的差异。

## 实验设计：固定 IC + 同 baseline 编译参数

```
AMSS_BASELINE_INITIAL_DATA=/home/jjsnam/ASC26-AMSS-NCKU/pinned_IC \
AMSS_ARCHFLAGS="" \
./run.sh cuda
```

`pinned_IC/` 装的是 baseline 的 `Ansorg.psid` 原本。Input.py 加上 `Run_TwoPuncture = "no"`，
跳过 TwoPunctureABE 重跑。

## 关键观察：早期 BH 漂移在 t=2.279 突然跳

| t | BH1 rel(r) | BH2 rel(r) | BH2_dx | BH2_dy | BH2_dz |
|---|------------|------------|--------|--------|--------|
| 0.0 | 0 | 0 | 0 | 0 | 0 |
| 1.628 | 0 | 2.6e-12 | -1e-9 | 0 | 2.7e-11 |
| **2.279** | **0** | **1.8e-8** | **-2e-8** | **1e-7** | **3.3e-9** |
| 3.255 | 1.7e-10 | 1.6e-7 | -9e-8 | 9e-7 | 2.5e-9 |
| 4.883 | 4.5e-10 | 1.6e-9 | 1.2e-7 | 0 | 5.6e-10 |
| 199.87 | 1.07e-5 | 2.49e-5 | 2.14e-4 | 3.35e-5 | 1.6e-11 |

从 1.628 到 2.279 一步内 BH2_dy 从 0 跳到 1e-7（5+ 个数量级跳变）。

## bssn_constraint.dat 在 t=0.326 的诊断信号

| lev | Ham_diff | Px_diff | Py_diff | Pz_diff | Gx_diff | Gy_diff | Gz_diff | fR_diff |
|-----|----------|---------|---------|---------|---------|---------|---------|---------|
| 0 | **0** | **0** | **0** | **0** | **0** | **0** | **0** | 4.66e-1 |
| 1 | **0** | 2.7e-6 | 1.4e-6 | 1.4e-7 | 1.1e-5 | 5.2e-6 | 2.5e-5 | 1.06 |
| 2 | **0** | 6.7e-6 | 2.4e-6 | -3.7e-6 | 4.7e-5 | 1.3e-5 | 1.1e-4 | nan |
| 3+ | **0** | 1e-5 数量级 | ... | ... | ... | ... | ... | nan |

**Cons_Ham 在所有 10 个 level 上都 bit-identical**，但其它约束（momentum、Gamma）在 lev≥1
上有 1e-6 到 1e-3 的差。`Cons_fR` 在 baseline 高 level 处直接出 NaN，GPU 这边反而正常。

## 二分搜索：逐个禁用 EScalar 特有 GPU kernel

每次都用 pinned_IC（baseline 的 IC），跑 t=5，取 t=4.883 的 BH 位置比较。

| 测试配置 | BH2_y 在 t=4.883 | vs baseline 差 |
|---------|------------------|----------------|
| baseline (CPU EScalar) | -5.5092542 | — |
| **A. 全部 GPU kernel 开** | -5.5092542 | -9e-7 (BH2_z) |
| **B. 禁用 `gpu_apply_scalar_symmetry_launch`** | bit-identical to A | -9e-7 |
| **C. 禁用 `escalar_scalar_advect_ko_kernel`** | bit-identical to A | -9e-7 |
| **D. matter source 全部强制设为 0** | bit-identical to A | -9e-7 |
| **E. matter source 放大 1e6 倍** | bit-identical to A | -9e-7 |

**B、C、D、E 与 A bit-identical**，但 E 让 `Cons_Ham` 从 0.334 跳到 3.04 —— 证明 matter source
确实接到了 BSSN，只是在 BH 轨迹上没影响。

## 解释为什么 EScalar kernel 改动对 BH 没影响

Sphi 初始条件是高斯包 `phi0 * exp(-(r-r0)²/sigma)`，参数 `phi0=5e-5, r0=120, sigma=8`，
BH 在 r=±5.5。从 BH 到 Sphi 峰距 ~115。高斯衰减：

```
Sphi(r=5.5) = 5e-5 * exp(-(5.5-120)²/8) ≈ 5e-5 * exp(-1639) → 浮点 underflow → 0
```

所以 BH 区域的 matter source 真实就是 0（完全在 FP underflow 区）。从 Sphi 峰传到 BH 需要
~115 个光行时间，到 t=4.88 还没到。即便把 matter 放 1e6 倍，BH 附近 matter 依然是 0，
轨迹完全不变。

## 结论

1. **TwoPunctureABE 的 OpenMP 非确定性**（前段报告）解释了 IC 噪声（~1e-10），但 RMS=8.6e-6
   远超 IC 噪声 + chaos 放大可解释的范围。
2. **EScalar 三个特有 GPU kernel（matter / advect_ko / scalar_symmetry）对 BH 轨迹的直接
   贡献都是 0**（在 t<115 内，因为 Sphi 高斯峰离 BH 太远，物理上 matter source 还没传过去）。
3. **8.6e-6 的 RMS 不是 EScalar 特有 kernel 的 bug**。最可能的剩余嫌疑：
   - **a.** Shell BSSN 演化用了 EScalar 自定义 kernel `bssn_escalar_ss_eval_kernel`（不是
     已验证的 BSSN main `bssn_rhs_ss_kernel`），可能在远场引入差异通过 Sommerfeld BC 内传。
   - **b.** 此 BBH 配置（M1=0.55, M2=0.45, 200M chaotic inspiral）本身在 GPU vs CPU 跑纯
     BSSN 时就有 ~1e-7 量级早期差异，被 chaos 放大到 t=200 的 8.6e-6。之前 BSSN 验证的是
     其它配置（用户确认）。

## 下一步

验证 (b)：用 `Equation_Class = "BSSN"` 跑同样 BBH IC（M=0.554+0.446, p≈±0.095,
s_z=0.171/-0.215）短测 t=5，看 GPU vs CPU 是否完全一致。如果一致 → bug 在 shell EScalar
路径；如果有 ~1e-7 差 → bug 是 BSSN 在此 chaotic 配置上的固有 GPU 漂移（不是 EScalar 的问题）。
