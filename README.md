# Spinodal-Pytopo3d

基于 [PyTopo3D](PyTopo3D-main) 有限元骨架构建、支持 CPU/GPU 加速的 **多尺度旋节线（Spinodal）与连续角旋节线类（Spinodoid）超材料拓扑优化** Python 框架。

本仓库提供两套互补且经过严格数值验证的完整工作流：

1. **连续角数据驱动旋节线超材料（Spinodoid）全流程**（受 Kumar 等 *Nat. Commun.* 2020 与 Zheng, Kumar & Kochmann *CMAME* 2021 启发）：
   - 参数化三维高斯随机场（GRF）单胞生成器 `(rho, theta1, theta2, theta3, alpha, beta, gamma)`，将各向同性（Isotropic）、立方（Cubic）、柱状（Columnar）、层状（Lamellar）以及任意连续过渡构型统一至同一个光滑参数空间；
   - 经严格验证的三维周期边界条件（PBC）渐近均匀化求解器（支持 `PyPardiso` 稀疏直接求解与基于 `scipy.fft.rfftn` 预处理的无矩阵 PCG 求解）；
   - 预计算的 `N=32^3` 多样本 `S3` 置换增强数据库，以及**严格对称正定（SPD）且精确满足 `S3` 等变性**的神经网络代理模型（含精确 4D 解析雅可比矩阵）；
   - 支持单工况与多工况的连续变量 `(z, rho, theta1, theta2, theta3, U)` 三维多尺度拓扑优化（**Svanberg MMA + 无万向锁黎曼 `SO(3)`**）、`C^1` 方差归一化无缝连续角 GRF 微结构嵌入、水密二进制 STL 导出与 1-bit DLP/SLA 增材制造打印切片生成。
2. **`Adv. Mater. 2022` Fig. 5 悬臂梁与三维 MBB 梁基准算例**：复现并全面升级 Senhora, Sanders & Paulino (*Optimally-Tailored Spinodal Architected Materials for Multiscale Design and Manufacturing*, **Adv. Mater. 2022**, Fig. 5)，覆盖至论文最高 **324,000 单元 / 101 万自由度**半域分辨率——已使用当前版本的 **Svanberg MMA + 无万向锁 `SO(3)` + 精确镜像滤波 + FP64 同步摊销 GPU PCG** 端到端重算，并在 `72`、`108`、`180` 三个分辨率梯度上与**连续角 Spinodoid** 优化进行了同口径直接对比。

```mermaid
flowchart LR
    A["参数化 GRF 单胞\n(rho, theta1..3, alpha, beta, gamma)"] --> B["3D PBC 渐近均匀化\nPyPardiso 直接法 / rfftn-PCG"]
    B --> C["N=32^3 S3 增强数据库\n715 训练集 + 24 独立测试集"]
    C --> D["严格 SPD S3 等变 MLP\nC^H + 精确 4D 解析雅可比"]
    D --> E["多尺度拓扑优化\nSvanberg MMA + SO(3)"]
    E --> F["C1 无缝连续 GRF 网格\n水密 STL + 1-Bit 打印切片"]
```

## 目录

- [连续角数据驱动旋节线超材料全流程](#连续角数据驱动旋节线超材料全流程)
  - [1. 参数化单胞生成与三维等值面展示](#1-参数化单胞生成与三维等值面展示)
  - [2. 经严格验证的 3D PBC 渐近均匀化求解器](#2-经严格验证的-3d-pbc-渐近均匀化求解器)
  - [3. N=32^3 数据库与严格 SPD 的 S3 等变代理模型](#3-n323-数据库与严格-spd-的-s3-等变代理模型)
  - [4. 连续角三维多尺度基准算例](#4-连续角三维多尺度基准算例)
- [优化器、物理修正与后处理升级](#优化器物理修正与后处理升级)
- [v2.0 架构与工程能力升级（全 GPU 管线、宏微闭环、多物理场与 DFAM）](#v20-架构与工程能力升级全-gpu-管线宏微闭环多物理场与-dfam)
- [Adv. Mater. 2022 Fig. 5 算例重算与对比](#adv-mater-2022-fig-5-算例重算与对比)
  - [跨分辨率结果总览与物理解析](#跨分辨率结果总览与物理解析)
  - [半域对称性验证（72x24x24 vs 72x12x24）](#半域对称性验证72x24x24-vs-72x12x24)
  - [中尺度加密冲刺（108x18x36 半域，7 万单元）](#中尺度加密冲刺108x18x36-半域7-万单元)
  - [论文级分辨率算例（180x30x60 半域，324,000 单元）](#论文级分辨率算例180x30x60-半域324000-单元)
  - [连通性与碎渣审计（6-连通分析）](#连通性与碎渣审计6-连通分析)
  - [历史物理纠错日志与旧版 AL 归档（v3-v7）](#历史物理纠错日志与旧版-al-归档v3-v7)
- [环境配置与 GPU 加速](#环境配置与-gpu-加速)
- [运行命令示例](#运行命令示例)
- [后处理与制造导出](#后处理与制造导出)
- [代码模块与预计算材料资产](#代码模块与预计算材料资产)
- [自测门禁（13 项基础 + 4 项升级与 7D 门禁 / pytest）](#自测门禁13-项基础--4-项升级与-7d-门禁--pytest)

---

## 连续角数据驱动旋节线超材料全流程

与将宏观单元限定在固定离散微结构类别的方法不同，底层高斯随机场（GRF）的波矢从围绕 `+-e1, +-e2, +-e3` 轴、半顶角连续可变的圆锥 `(theta1, theta2, theta3) in [0, 90]^3 deg` 中采样（满足约束 `theta1 + theta2 + theta3 >= 30 deg`，并包含 15% 的各向同性连通泄漏项）。四种经典旋节线单胞均自然退化为该 4D 连续设计空间中的特例：

| 构型类别 | 波矢锥角 `(theta1, theta2, theta3)` | 力学刚度特征 |
| --- | --- | --- |
| **各向同性（Isotropic）** | `(90, 90, 90)` | 三向均匀刚度（`E1 = E2 = E3`），抗剪性能均衡 |
| **立方（Cubic）** | `(30, 30, 30)` | 三轴正交主刚度（`E1 = E2 = E3`） |
| **柱状（Columnar）** | `(30, 30, 0)` | 单轴超强杆状刚度（`E3 >> E1 = E2`） |
| **层状（Lamellar）** | `(0, 30, 0)` | 双轴板状高刚度（`E1 = E3 >> E2`） |
| **连续混合态（Hybrids）** | 任意满足 `sum(theta_k) >= 30 deg` | 正交各向异性等效弹性张量 `C^H` 连续平滑可调 |

每个宏观有限元单元 `e` 的有效本构刚度矩阵表示为：

```text
D_e = E_SIMP(z_bar_e) * N(U_e)^T * C^H_surrogate(Frac_e, theta1_e, theta2_e, theta3_e) * N(U_e)
```

### 1. 参数化单胞生成与三维等值面展示

[`spinodoid_rve.py`](spinodal_pytopo3d/spinodoid_rve.py) 支持生成严格三向周期单胞（基于整数倒易格点球壳的三维 IFFT，`periodic=True`）及任意欧拉角旋转单胞（`(alpha, beta, gamma)`，`periodic=False`），提供 PyVista 三维等值面渲染、STL/PLY 导出以及实时等效工程模量计算：

![三维旋节线单胞展示图集](docs/images/rve_gallery.png)

```powershell
py -3.13 -m spinodal_pytopo3d.spinodoid_rve `
    --rho 0.45 --thetas 45 18 0 --angles 15 25 10 --homogenize --out cell.png
```

### 2. 经严格验证的 3D PBC 渐近均匀化求解器

[`homogenization.py`](spinodal_pytopo3d/homogenization.py) 在立方体 `N^3` 三线性 H8 体素网格上求解 6 个周期单位应变单胞问题，采用与本仓库一致的工程剪应变 Voigt 序 `[xx, yy, zz, yz, xz, xy]`，提供两种数学上完全等价的高精度求解后端：

- `solver="direct"`：单角点固定刚体位移的稀疏直接求解器（`PyPardiso` / SciPy）；
- `solver="fft_pcg"`（默认）：无矩阵 6-右端项同步预条件共轭梯度法，利用三维实数 FFT（`scipy.fft.rfftn/irfftn`）构造精确离散周期均匀化逆算子 `K_0^{-1}` 作为预条件子，并结合逐列零拷贝 BLAS `DGEMM` 与已收敛右端项消去（Active-Column Deflation）加速。

由 [`_homo_check.py`](spinodal_pytopo3d/_homo_check.py) 执行五道独立物理与数值门禁验证：

| 验证门禁 | 校验内容 | 实测精度 | 状态 |
| --- | --- | --- | --- |
| **Gate 1** | 均匀实体解析刚度矩阵验证，以及 `16^3` RVE 上 `fft_pcg` 与 `direct` 对照 | `1.17e-15`；两求解器差异 **`2.97e-14`** | PASS |
| **Gate 2** | 精确解析解 1D 周期层合板校验（全部 9 个正交各向异性常数） | `direct`: `1.69e-15`；`fft_pcg`: **`1.08e-15`** | PASS |
| **Gate 3** | 正定性、Voigt-Reuss 上下界及 Hashin-Shtrikman 理论界限校验（`N=24`） | `min_eig = 0.0783 > 0`, `K_eff <= K_HS_up` | PASS |
| **Gate 4** | 体素 90 度旋转坐标轴置换不变性校验（`C11<->C33`, `C44<->C66`） | **`5.55e-17`** / `9.02e-17` | PASS |
| **Gate 5** | `rho=0.5` 下四种经典构型与原文献 `coefficients_3d.mat` 交叉核验 | 4 种构型方向模量特征完全吻合 | PASS |

### 3. N=32^3 数据库与严格 SPD 的 S3 等变代理模型

[`surrogate.py`](spinodal_pytopo3d/surrogate.py) 在有序单纯形 `0 <= theta1 <= theta2 <= theta3 <= 90` 上并行采样构建支持断点续算的 3D PBC 数据集，结合 6 倍精确 `S3` 坐标轴置换增强与密度自适应多实现平均（`rho <= 0.42` 取 `4` 次随机实现、`rho > 0.42` 取 `2` 次，波数 `k = 5.5`），随后基于纯 NumPy/SciPy（L-BFGS-B）训练双隐层 `tanh` 代理网络：

- **Cholesky 对数对角输出头**（`C_norm = L L^T`，`L_ii = exp(y_i) > 0`，剪切项 `exp(y_{6..8}) > 0`），从数学结构上保证**任意输入处等效弹性矩阵严格正定 `C^H > 0`**；
- **精确 `S3` Reynolds 群平均**（坐标轴置换等变误差 **`1.11e-16`**）；
- **精确 4D 解析雅可比矩阵** `dC^H / d(rho, theta1, theta2, theta3)`（由 [`_surrogate_check.py`](spinodal_pytopo3d/_surrogate_check.py) 对比中心有限差分验证至 **`2.34e-10`**，并采用分块前向模式 BLAS 实现 3 倍求导加速）。

在独立未见 `N=32^3` 测试集（`n = 24`）上的泛化精度对比：

| 代理模型版本 | 隐层结构 | 测试集 `R^2` | 测试集相对 Frobenius 误差 | 低密度区（`rho <= 0.45`）误差 | 最小特征值 `min_eig(C^H)` |
| --- | --- | ---: | ---: | ---: | ---: |
| `N=24^3`（2 次实现，`k=4.5`） | `(32, 32)` | `0.99509` | `5.37%` | `10.38%` | `0.01299` |
| **`N=32^3`（2–4 次实现，`k=5.5`，默认）** | **`(40, 40)`** | **`0.99722`** | **`4.00%`（-25.5%）** | **`7.24%`（-30.3%）** | **`0.01779`** |

![代理模型拟合精度与连续构型渐变曲线](docs/images/surrogate_accuracy.png)

![N=32^3 与 N=24^3 代理模型精度升级对比](docs/images/surrogate_n32_upgrade.png)

### 4. 连续角三维多尺度基准算例

[`continuous_fea.py`](spinodal_pytopo3d/continuous_fea.py) 与 [`run_continuous_spinodoid.py`](spinodal_pytopo3d/run_continuous_spinodoid.py) 采用 **Svanberg MMA**（支持变号梯度 `dc/dtheta_k`，内置闭式欧氏投影保证 `theta1 + theta2 + theta3 >= 30 deg` 与 `theta` 空间过滤）耦合**黎曼 `SO(3)` 旋转更新**，同步优化 `[z, Frac, theta1/90, theta2/90, theta3/90, U]` 六大场量，支持单工况与多工况柔度最小化（由 [`_continuous_check.py`](spinodal_pytopo3d/_continuous_check.py) 验证灵敏度与体积守恒）。

以下三个基准算例均从完全中性的均匀 `(45, 45, 45)` 构型出发，在完全相同的代理模型、优化器和延拓策略下与实心 SIMP（`f0`）及固定单类旋节线进行公平对比：

| 三维基准算例（等效全域尺寸） | `volfrac` | 固定 Iso `f/f0` | 固定 Col `f/f0` | 固定 Lam `f/f0` | **连续角 `f/f0`** | 相比固定 Col 收益 | 优化器自发涌现的多尺度构型 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **三维悬臂梁**（`36x16x16`，端部集中载荷） | `0.10` | `1.478` | `1.124` | `1.159` | **`1.093`** | `-2.75%` | `70.4% Col` 上下拉压翼缘 + `29.6% Lam` 剪切腹板 |
| **三维 MBB 梁**（`96x16x16`，线载荷，`N=32^3`） | `0.08` | `1.430` | `1.029` | `0.995` | **`0.980`** | `-4.80%` | `84.6% Col` Warren 桁架杆件 + `15.4% Lam` 节点加劲板 |
| **多工况弯曲+纯扭箱梁**（`32x12x12`，2-RHS，`N=32^3`） | `0.14` | `1.219` | `0.957` | `0.877` | **`0.859`** | **`-10.22%`** | `91.0% Lam` 薄壁闭口抗扭箱 + `9.0% Col` 根部抗弯翼缘 |

#### 4a. 三维深悬臂梁（`36x16x16` 全域）：柱状翼缘 + 层状剪切腹板

![连续角悬臂梁收敛曲线对比](docs/images/continuous_topopt_convergence.png)

![连续角悬臂梁三维多场分布](docs/images/continuous_multifield_3d.png)

![连续角悬臂梁无缝嵌入微结构](docs/images/continuous_embedded_micro.png)

#### 4b. 高分辨率三维 MBB 梁（`96x16x16` 全域，`N=32^3` 代理模型）：Warren 桁架 + 层状节点板（`f/f0 = 0.980`）

![连续角 MBB 梁收敛曲线对比](docs/images/mbb_cont_convergence.png)

![连续角 MBB 梁三维多场分布](docs/images/mbb_cont_multifield.png)

![连续角 MBB 梁无缝嵌入微结构](docs/images/mbb_cont_embedded_micro.png)

![连续角 MBB 梁 1-Bit DLP/SLA 打印切片](docs/images/mbb_cont_slices.png)

#### 4c. 多工况三维弯曲 + 扭转箱梁（`32x12x12` 全域，`N=32^3` 代理模型，`f/f0 = 0.859`，水密 STL）

![多工况弯扭箱梁收敛曲线对比](docs/images/bt_cont_convergence.png)

![多工况弯扭箱梁多场分布与空心剖切图](docs/images/bend_torsion_cont_multifield.png)

![多工况弯扭箱梁无缝嵌入微结构](docs/images/bend_torsion_cont_embedded_micro.png)

![多工况弯扭箱梁 1-Bit DLP/SLA 打印切片](docs/images/bend_torsion_cont_slices.png)

```powershell
# 高分辨率三维 MBB 梁（96x16x16 全域）+ 可打印 STL 与 1-bit 打印切片
py -3.13 -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem mbb --nelx 48 --nely 8 --nelz 16 --volfrac 0.08 --rmin 1.6 `
    --maxiter 160 --load edge --symmetry quarter --compare `
    --save-stl --slice-dir spinodal_pytopo3d/results/mbb_slices --spc 5 --m-wave 1.6 --cell-mm 2.0

# 多工况三维弯曲 + 扭转箱梁（32x12x12 全域）+ 水密 STL 与切片
py -3.13 -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem bend_torsion --nelx 32 --nely 12 --nelz 12 --volfrac 0.14 --rmin 1.5 `
    --maxiter 150 --compare `
    --save-stl --slice-dir spinodal_pytopo3d/results/bt_slices --spc 6 --m-wave 1.15 --cell-mm 3.0
```

---

## 优化器、物理修正与后处理升级

在原版 Fig. 5 单类复现的基础上，核心求解框架已完成以下经自测门禁验证的系统级升级：

1. **物理建模与对称性修正**：
   - `simp_baseline.py` 统一采用 `fea_element.py` 的 `isotropic_unit_KE`（彻底消除原 PyTopo3D 中 x-优先 `lk_H8` 与 y-优先 `build_edof` 混用导致的 35.84 倍柔度错误；由 `_bar_check.py` 门禁验证）。
   - `fast_filter.py` 新增精确镜像对称边界滤波（`mirror_y0=True`, `mirror_x0=True`），支撑半域悬臂梁与四分之一对称三维 MBB 梁计算（由 `_filter_check.py`、`_sym_check.py` 门禁验证）。
   - `run_cantilever.py` 输出实体掩膜（`rho_bar >= 0.5`）下的微结构密度 `Frac` 统计以及 Sigmund 灰度指标 `M_nd`。
2. **Svanberg MMA、耦合 OC 与无万向锁 `SO(3)` 旋转优化**：
   - [`mma.py`](spinodal_pytopo3d/mma.py) 实现 Krister Svanberg 原对偶内点法 `MMASolver`，支持任意多约束一般优化问题（`_mma_check.py`）。
   - `spinodal_material.py` 与 `optimizer.py` 实现李代数指数映射旋转更新 `U_{k+1} = exp([dw]_x) U_k`（`RiemannianSO3Updater`，彻底根除欧拉角在 `beta = +-pi/2` 处的万向锁奇异；`_so3_check.py`），并加入无偏各向同性主应力框架初始化（`SpinodalFEA.isotropic_principal_frame`）。
   - `ALGradientUpdater` / `SIGradientUpdater` 新增网格无关梯度归一化 `scale_dg=True`，并通过 `--optimizer {al,si,oc,mma}` 统一选择优化器。
3. **三维 MBB 驱动与微结构/主应力流线渲染升级**：
   - [`run_mbb.py`](spinodal_pytopo3d/run_mbb.py) 提供四分之一/二分之一/全域三维旋节线 MBB 梁算例（默认 `MMA + SO(3)`）。
   - `render_spinodal.py` 采用精确 `C^1` 方差归一化平滑过渡 GRF 混合、空域跳块加速、精确 `SO(3)` 共轭镜像（`mirror_fields_y`, `mirror_fields_x`）以及 6-连通去碎渣 + 边界闭合 `extract_largest()`。
   - `render_streamlines.py` 采用向列相结构张量平滑与向量化双向 RK4 流线追踪（支持 `--mirror-y`、`--mirror-x`）。
   - `slice_print.py` 支持 `--mirror-y` 与 Pillow 1-bit PNG 切片；`export.py` 支持 `--mirror-y` 与结构化 VTK ImageData（`--vti`）。

![MMA 与 OC 悬臂梁收敛性能对比](docs/images/mma_cantilever_convergence.png)

![单类三维 MBB 桁架 MMA+SO(3) 等轴视图](docs/images/mma_mbb_truss_iso.png)

![单类三维 MBB 主刚度轴向列相流线](docs/images/mma_mbb_streamlines.png)

---

## v2.0 架构与工程能力升级（全 GPU 管线、宏微闭环、多物理场与 DFAM）

在连续角 Spinodoid 与 Fig. 5 MMA+`SO(3)` 框架之上，v2.0 完成了面向大规模 GPU 计算、跨尺度精度闭环、工程多物理场与增材制造落地的三阶段系统级升级（在 NVIDIA L4 24 GB GPU 上完成全部 **16/16 项门禁** 与实测验证）：

### 1. GPU 求解器、全显存驻留管线与原子断点续算（Step 1–2）

- **3×3 节点块 Jacobi（Block-Jacobi）预条件与融合 CUDA 核**（[`spinodal_fea.py`](spinodal_pytopo3d/spinodal_fea.py)）：使用零拷贝单次发射核函数 `_k_apply_b3_direct` 与融合 CG 更新核函数（`--gpu-precond block_jacobi|jacobi`），并修复多工况 GPU 冗余上传与热启动串扰（`_solve_multi_free_gpu`）。
- **全 GPU 驻留装配/灵敏度与 GPU 代理推理**（[`spinodal_fea.py`](spinodal_pytopo3d/spinodal_fea.py)、[`continuous_fea.py`](spinodal_pytopo3d/continuous_fea.py)、[`surrogate.py`](spinodal_pytopo3d/surrogate.py)）：单元刚度 `D_all @ Mmat`、CSR `scatter_add` 装配、单元应变能灵敏度及 `SpinodoidSurrogate.predict_gpu()` 全部在显存中完成。
- **GPU 3D PBC FFT-PCG 均匀化 & 批量 GPU GRF 嵌入**（[`homogenization.py`](spinodal_pytopo3d/homogenization.py)、[`continuous_fea.py`](spinodal_pytopo3d/continuous_fea.py)、[`render_spinodal.py`](spinodal_pytopo3d/render_spinodal.py)）：新增 `solver="fft_pcg_gpu"`，并修复连续角 GRF 混合分支缺失 `sqrt(2)` 方差归一化因子的隐蔽 Bug，使嵌入实体体积精度闭环至 `0.1%`。
- **原子化断点续算**（[`mma.py`](spinodal_pytopo3d/mma.py)、[`optimizer.py`](spinodal_pytopo3d/optimizer.py)）：支持 `--checkpoint-dir` / `--checkpoint-every` / `--resume`，通过临时文件 + `os.replace` 保证中断续算与连续运行 **比特级一致（`0.00e+00`）**。
- **向列相 `SO(3)` 空间取向平滑正则与黎曼动量**（`--orient-reg` / `--orient-momentum`）：采用符号不变的 $Q$-张量正则显著平滑纤维/孔道轨迹，降低取向粗糙度 `R_ori` 达 `-74.5%` 而几乎不损失刚度。
- **全尺度微结构无矩阵 27 点 H8 GPU/CPU 闭环校核**（[`verify_microstructure.py`](spinodal_pytopo3d/verify_microstructure.py)）：自定义节点中心 CUDA `RawKernel` 直接在全分辨率嵌入实体网格上验证宏观均匀化柔度 $f_{\text{hom}}$ 与真实微结构柔度 $f_{\text{full}}$。

| NVIDIA L4 GPU 实测加速与精度基准 | 对比结果 | 数值精度 |
| --- | --- | --- |
| **3×3 块 Jacobi 预条件**（`72×12×24`, 68.4k DOF） | CG 迭代 `725 → 650`（`-10.3%`） | `rel_c = 1.83e-14` |
| **全 GPU 驻留 FEA**（`48×8×16`, 2-RHS 连续角） | `941.5 → 506.6 ms/iter`（**`1.86×`**） | `rel_c = 1.72e-13` |
| **GPU 3D PBC 弹性均匀化**（`N = 32^3`） | CPU `11.82 s` → GPU `2.12 s`（**`5.6×`**） | `max\|diff\| = 2.78e-17` |
| **GPU 批量连续角 GRF 嵌入**（`24×8×12, spc=5, 192w`） | CPU `3.26 s` → GPU `0.59 s`（**`5.5×`**） | `max\|diff\| = 6.68e-06` |
| **全尺度微结构无矩阵 GPU 校核**（`144×32×64`, **93.3 万 DOF**） | `1,325` CG iters 仅耗时 **`1.79 s`** | 体积闭合 `0.1000` vs `0.0999` |

![全域连续角 72x24x24 形态、自动主刚度流线与截面总览](docs/images/v2_continuous_72x24x24_overview.png)

![Step 2 向列相 SO(3) 取向正则与无矩阵全尺度微结构闭环验证](docs/images/v2_so3_reg_and_micro_verify.png)

### 2. 通用避障设计域、多物理场耦合与精确伴随应力双约束 MMA（Step 3）

- **通用三维设计域**（[`design_domain.py`](spinodal_pytopo3d/design_domain.py)）：支持 JSON 配置（`--domain-config`）定义长方体/圆柱/球体/体素 `.npy` 障碍空洞（`passive_void`，在滤波层严格零投影且伴随梯度精确一致，杜绝边界渗漏）、被动承载实体（`passive_solid`）及自定义多工况边界。
- **热-力耦合多尺度优化 & 3D PBC 热均匀化**（[`multiphysics.py`](spinodal_pytopo3d/multiphysics.py)）：支持 CPU/GPU FFT-PCG 标量热传导均匀化（1D 层合板解析误差 `3.77e-15`）、可微正交各向异性热导率模型及 `ThermoMechanicalSpinodoidFEA` 力-热联合多尺度优化。
- **精确伴随 P-Norm Von Mises 应力双约束 MMA（`m=2`）**（`--max-stress` / `--stress-pnorm` / `--stress-q`）：在 `optimize_continuous` 中同时施加体积约束与松弛 Von Mises 应力 P-norm 上限约束，伴随灵敏度与中心有限差分吻合至 `10^-9 ~ 10^-6`。

![Step 3 圆柱禁布障碍域与绕孔主刚度流线](docs/images/v2_obstacle_domain.png)

![Step 3 热-力耦合多尺度优化与精确伴随应力双约束 MMA](docs/images/v2_multiphysics_and_stress.png)

### 3. DFAM 增材制造审计与连续角逐层流式 1-bit 打印切片（Step 3）

- **DFAM 可打印性三维审计**（[`dfam_audit.py`](spinodal_pytopo3d/dfam_audit.py)）：自动检测 6-连通浮渣比例、封闭残液腔室（6 面外域泛洪）、3D EDT 中轴最小/中位壁厚分布、表面悬垂面占比（`>45°`），并提供保护性外表面实体壳体 CSG（`--skin-cells`）。
- **连续角统一后处理与流式 1-bit DLP/SLA 切片器**（[`postprocess_continuous.py`](spinodal_pytopo3d/postprocess_continuous.py)）：以 `O(nxpx * nypx)` 内存逐层流式生成连续角二值打印切片（与 3D 体积像素一致率 **`100.000%`**，支持 GPU 与 `--mirror-x/y`）。

![Step 3 流式 1-bit DLP/SLA 原生 1:1 像素打印切片与边界保护壳对比](docs/images/v2_streaming_slices_native.png)

![Step 3 DFAM 增材制造可打印性三维审计](docs/images/v2_dfam_printability_audit.png)

```powershell
# 1. 带断点续算、3x3 块 Jacobi、向列相 SO(3) 正则、障碍域与应力双约束的连续角优化
py -3.13 -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem cantilever --nelx 36 --nely 8 --nelz 16 --volfrac 0.10 --maxiter 180 `
    --use-gpu --gpu-precond block_jacobi --orient-reg 0.1 --orient-momentum 0.3 `
    --checkpoint-dir ckpts --checkpoint-every 20 --resume `
    --domain-config domain.json --max-stress 0.20

# 2. 全尺度嵌入微结构无矩阵 GPU/CPU 宏微闭环校核
py -3.13 -m spinodal_pytopo3d.verify_microstructure `
    spinodal_pytopo3d/results/cantilever_continuous_mma72half.npz --spc 4 --m-wave 1.2

# 3. 连续角统一后处理：DFAM 审计 + 保护壳 STL + 逐层流式 1-bit DLP/SLA 切片
py -3.13 -m spinodal_pytopo3d.postprocess_continuous `
    spinodal_pytopo3d/results/cantilever_continuous_mma72half.npz --mirror-y `
    --dfam-audit --save-stl --slices --sample 8 --skin-cells 0.25 --use-gpu
```

### 4. 7 维旋转单胞代理模型（`--surrogate7d`）与 4 维解析旋转对比

除默认的“4 维局部代理模型 + 解析 Bond 旋转”之外，仓库现提供完整的 **7 维直接旋转单胞工作流**（[`surrogate7d.py`](spinodal_pytopo3d/surrogate7d.py)、[`continuous_fea7d.py`](spinodal_pytopo3d/continuous_fea7d.py)）：在生成单胞阶段即把三维取向 `(alpha, beta, gamma)` 纳入周期 RVE 均匀化，直接学习全局各向异性 21 分量弹性矩阵 `C^H_global(rho, theta1, theta2, theta3, U)`，无需 VAE 降维：

- **无奇异取向编码与精确对称性**：输入采用三个局部锥轴的向列相张量 `Q_k = u_k u_k^T`（22 维特征，消除欧拉角万向锁与四元数双覆盖），通过 6 置换 Reynolds 平均精确满足 24 元八面体轴重标不变性（误差 `3.62e-16`）；输出采用 21 参数对数对角 Cholesky 头（含与截断边界精确一致的雅可比掩码）保证严格正定（SPD），并提供对 `(rho, theta1..3, so(3) omega)` 的精确前向模式解析梯度（有限差分误差 `6.24e-10`，饱和区 `1.12e-09`）。
- **全 GPU 显存驻留管线与多物理场/应力/避障深度融合**：[`surrogate7d.py`](spinodal_pytopo3d/surrogate7d.py) 提供 CuPy FP64 批量推理与梯度收缩（`predict_gpu`、`contract_grad_gpu`），[`continuous_fea7d.py`](spinodal_pytopo3d/continuous_fea7d.py) 全面打通全 GPU 驻留装配/块 Jacobi PCG/灵敏度管线（在 NVIDIA RTX 5000 Ada 上，较原“CPU 代理+GPU 求解”混合路径在 `36x8x16` 上提速 **`8.62×`** [`490.3 → 56.9 ms/step`]、在 `72x12x24` 上提速 **`8.03×`** [`2265.3 → 282.0 ms/step`]，FP64 一致性 `~2e-13`）；同时与 [`multiphysics.py`](spinodal_pytopo3d/multiphysics.py) 及 [`design_domain.py`](spinodal_pytopo3d/design_domain.py) 原生融合，完整支持 `--surrogate7d --max-stress` 精确伴随 P-norm 应力双约束 MMA（含精确 `ds_domega` 与 Rockafellar–Wets 不等式增广拉格朗日耦合）、热-力耦合（`ThermoMechanicalSpinodoidFEA`）及 `--domain-config` 通用避障域。
- **数据库与精度实测**（`materials/spinodoid_db7d_n32.npz`，`N=32^3`, `k=5.5`，1,000 组训练 × 2 次实现 + 64 组独立留出旋转测试 × 4 次实现 + 未旋转对照，共 2,512 次均匀化；`hidden=(96,96)`, `wd=2e-7`）：
  - 学习曲线：`n=250` → `5.40%`、`n=500` → `4.54%`、`n=1000` → **`4.11%`**（中位数 **`3.35%`**，接近 4 维+解析旋转的 `3.77%` 及未旋转精确单胞旋转下界 `3.54%`，4 次实现真值噪声底 `2.13%`）；
  - 全局旋转等变偏差 `||C(Q U) - Q*C(U)||_F / ||C||_F`：均值 `3.61%` / 最大 `11.19%`（对比 4 维解析旋转精确 `~1e-16`）。
- **同规格三维拓扑优化与全尺度微结构校核**（`36x8x16` 半域悬臂梁，`vol=0.10`，180 步 MMA+`SO(3)`，实心基准 `f0 = 11.845`）：

| 材料模型 | 训练均匀化次数 | 留出旋转测试误差（均值 / 中位） | 优化预测柔度（`f/f0`） | 构型配比（`Col / Lam`） | **93.3 万 DOF 全尺度嵌入微结构 FEA 真值（3 种子）** |
| --- | ---: | ---: | ---: | --- | ---: |
| **4 维代理 + 解析旋转（默认）** | `438` | **`3.77%` / `2.92%`** | `12.646`（`1.068`） | `63.0% / 37.0%` | **`16.376 ± 0.117`** |
| **7 维旋转单胞代理（`--surrogate7d`）** | `2,000` | `4.11%` / `3.35%` | `12.769`（`1.078`） | `72.6% / 27.4%` | `16.811 ± 0.137`（仅差 `+2.6%`） |

![7D 旋转单胞代理模型与 4D 解析旋转全流程对比](docs/images/surrogate7d_benchmark.png)

```powershell
# 1. 构建/扩充 7D 旋转周期 RVE 数据库（前缀可复用断点续算）并训练代理模型
py -3.13 -u -m spinodal_pytopo3d.surrogate7d build --n-train 1000 --n-test 64 --workers 24
py -3.13 -u -m spinodal_pytopo3d.surrogate7d train

# 2. 在连续角多尺度拓扑优化中启用 7D 代理模型（全 GPU 驻留，支持 --max-stress / --domain-config）
py -3.13 -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem cantilever --nelx 36 --nely 8 --nelz 16 --volfrac 0.10 --maxiter 180 `
    --load tip --symmetry half-y --use-gpu --surrogate7d --tag _bench7d
```

---

## Adv. Mater. 2022 Fig. 5 算例重算与对比

原 README 中的全套 Fig. 5 悬臂梁基准算例（`72x24x24` 全域、`72x12x24` 半域、`108x18x36` 半域，以及论文全分辨率 `180x30x60` **324,000 单元 / 101 万自由度**半域网格）已全部基于**当前版本旗舰代码**在本地 NVIDIA RTX 5000 Ada（16 GB）上**端到端重新计算**：

- **优化器与清晰投影**：采用 Svanberg MMA（`--fig5 --optimizer mma`），配合 `p`-延拓 `[1.0, 1.5, 2.0, 2.5, 3.0]` 与乘法 Heaviside 锐化（`beta: 1 -> 25.0`），将**实心基准 `f0` 与旋节线结构同步推进至清晰 0/1 解**（`M_nd = 0.09% - 1.77%`），且精确满足 `V = 5.00%` 体积约束；
- **取向与对称性**：启用无万向锁黎曼 `SO(3)` 旋转（`--so3`）、无偏各向同性主应力取向初始化（`--init-orient-from-stress`）、精确镜像对称密度滤波（`mirror_y0=True`）及严格一致的半域载荷（`F_half = -0.5`，保证 `c_half = 0.5 * c_full`）；
- **大规模求解加速**：`np.bincount` 稀疏装配（324k 单元提速约 10 倍）、**精确 FP64 同步摊销 GPU Jacobi-PCG**（`_cg_gpu_fp64`，`check_every=25`，70k 单元比多核 `PyPardiso` 快约 7 倍，101 万自由度冷启动单次求解仅 `11.8 s`），以及 3 倍加速的前向模式 BLAS 代理雅可比求导；
- **全分辨率连续角直接对照**：在 `72`、`108`、`180` 三个分辨率层级上，均在完全相同的几何、载荷、体积约束、滤波半径和 `beta -> 25` 延拓下，同步运行**连续角 Spinodoid** 优化（`run_continuous_spinodoid.py --fig5`，`N=32^3` 严格 SPD 代理模型）开展直接对比。

### 跨分辨率结果总览与物理解析

![Fig. 5 MMA+SO(3) 跨分辨率收敛与连续角对比总结](docs/images/fig5_mma_scaling_summary.png)

下表全部半域柔度均统一采用对称载荷 `F_half = -0.5`（满足 `c_half = 0.5 * c_full`）：

| 等效全域网格（`half-y` 网格 / 自由度） | 清晰实心 SIMP `f0` (`M_nd`) | 单类柱状 Shell `f` / `f/f0` (`vol`, `M_nd`) | 单类柱状 Truss `f` / `f/f0` (`Frac>=0.65`, `M_nd`) | **连续角 Spinodoid `f` / `f/f0`**（较单类降幅） | 连续角构型配比（`Col / Lam`） |
| --- | ---: | ---: | ---: | ---: | --- |
| **`72x24x24`**（`72x12x24`，6.8 万 DOF） | `30.215` (`0.14%`) | `123.253` / **`4.079`** (`5.00%`, `0.09%`) | `35.252` / **`1.167`** (`68.6%`, `0.10%`) | `32.246` / **`1.067`**（**`-8.53%`**） | `80.2% / 19.8%` |
| **`108x36x36`**（`108x18x36`，22.1 万 DOF） | `20.524` (`0.45%`) | `84.341` / **`4.109`** (`5.00%`, `0.56%`) | `22.664` / **`1.104`** (`79.2%`, `0.40%`) | `21.176` / **`1.032`**（**`-6.57%`**） | `71.6% / 28.4%` |
| **`180x60x60`**（`180x30x60`，**101 万 DOF**） | `12.548` (`0.81%`) | `55.360` / **`4.412`** (`5.00%`, `1.08%`) | `14.041` / **`1.119`** (`90.8%`, `1.74%`) | `13.183` / **`1.051`**（**`-6.11%`**） | `76.3% / 23.7%` |

**基于当前版本 MMA + `SO(3)` + 清晰 `beta = 25` 重算得出的核心物理与数值结论：**

1. **所有设计的绝对刚度均比旧版 AL 归档大幅提升 15%–58%。**
   核查历史归档 `v3`–`v7` `.npz` 发现，旧版 AL 仅推进至模糊投影 `beta = 4.0`（`M_nd = 7.4%–8.6%`），且旧版半域在对称面上施加了未减半的 `F = -1.0`（导致旧版半域柔度数值放大 4 倍）。在归一化至相同载荷 `F_half = -0.5` 后，在论文级 324k 单元（`180x30x60`）上对比：
   - **实心 SIMP 基准 `f0`**：`20.461 -> 12.548`（柔度降低 **`-38.7%`**）；
   - **柱状 Shell `f`**：`130.450 -> 55.360`（较旧版 AL 降低 **`-57.6%`**，较旧版 SI `79.296` 降低 **`-30.2%`**）；
   - **柱状 Truss `f`**：`17.569 -> 14.041`（较旧版 `v6paper` 降低 **`-20.1%`**，较旧版 `v7seed` `21.714` 降低 **`-35.3%`**）；
   - **连续角 Spinodoid `f`**：**`13.183`**（较旧版 `v6paper` Truss 降低 **`-25.0%`**，较当前 MMA 单类柱状 Truss 再降 **`-6.11%`**）。
2. **旧版 324k 网格的两大数值病态被 100% 根除。**
   - *Shell 体积停滞彻底修复*：旧版 AL 在 324k 网格上体积塌缩至 `2.67%`（`f/f0 = 6.38`），`--si-schedule` 亦停滞在 `3.92%`（`f/f0 = 3.99`）；当前 MMA 精准收敛至 **`5.00%`** 且灰度 `M_nd = 1.08%`。
   - *主应力取向初值悖论彻底修复*：旧版 `v7seed` 体积欠饱和（`4.32%`）导致柔度恶化（`f/f0 = 1.061`）；当前 MMA + `SO(3)` + 无偏各向同性主应力初值同时实现精确体积（`5.02%`）、**`90.8%`** 实体单元趋向上界 `Frac >= 0.65`（完全符合 Senhora 2022 论文 `>60%` 的趋上限特征）以及更优刚度（`f = 14.041`）。
3. **为何在清晰 `beta = 25` 下，单点悬臂梁的 `f/f0` 从旧版模糊的 `0.86` 变为 `1.10–1.12`（单类柱状）与 `1.03–1.05`（连续角）。**
   在旧版模糊投影 `beta = 4.0`（`M_nd ~ 8.4%`）下，SIMP `p = 3` 严重削弱了实心基准 `f0` 表面厚重的灰色边界层，从而人为抬高了 `f0`（相对多孔旋节线更为不利）。当实心 SIMP 与旋节线结构**同步收敛到清晰 0/1（`M_nd <= 1.7%`）**后，实心材料恢复了其在 Voigt 轴向刚度界限上的理论优势（`E_33^col(0.7)/0.7 = 0.936 < 1.0`），并避免了单节点集中载荷下的局部压入柔度损失。与之形成鲜明对照，在分布式载荷或多轴弯扭工况下（如 `96x16x16` MBB 梁 `f/f0 = 0.980`、`32x12x12` 弯扭箱梁 `f/f0 = 0.859`），多孔连续角旋节线即使对比清晰 `beta = 25` 实心 SIMP 依然实现真实刚度反超。
4. **连续角 Spinodoid 在全部三个分辨率下稳定超越单类柱状结构。**
   放开 `(theta1, theta2, theta3)` 连续演化后，柔度在 `72`、`108`、`180`（324k 单元）网格上分别降低 **`-8.53%`**、**`-6.57%`** 与 **`-6.11%`**，优化器在所有尺度下均稳定自发配置 **`72%–80%` 柱状（Columnar）**主承力弦杆与 **`20%–28%` 层状（Lamellar）**剪切腹板/节点加劲区。

---

### 半域对称性验证（72x24x24 vs 72x12x24）

`--symmetry half-y` 在对称面 `y = 0` 上施加 `u_y = 0` 法向约束，将对称面节点载荷精确减半（`F_half = -0.5`），并启用精确镜像对称密度滤波（`mirror_y0=True`，由 `_sym_check.py` 验证至机器精度）：

```powershell
# 全域 72x24x24 对照基准（MMA + SO(3) + GPU）
py -3.13 -u -m spinodal_pytopo3d.run_cantilever `
    --nelx 72 --nely 24 --nelz 24 --volfrac 0.05 --maxiter 320 `
    --case both --fig5 --optimizer mma --init-orient-from-stress `
    --use-gpu --tag _mma72full

# 半域 72x12x24 对称算例（单类 + 连续角）
py -3.13 -u -m spinodal_pytopo3d.run_cantilever `
    --nelx 72 --nely 12 --nelz 24 --volfrac 0.05 --maxiter 320 `
    --case both --fig5 --optimizer mma --init-orient-from-stress `
    --symmetry half-y --use-gpu --tag _mma72half

py -3.13 -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem cantilever --nelx 72 --nely 12 --nelz 24 --volfrac 0.05 `
    --maxiter 320 --load tip --symmetry half-y --fig5 --use-gpu --tag _mma72half
```

| 算例（`72` 级网格，`beta = 25`） | 保存场文件 | 实心 `f0` | Shell `f/f0` (`vol`, `M_nd`) | Truss `f/f0` (`Frac>=0.65`, `M_nd`) | 连续角 `f/f0`（构型配比） |
| --- | --- | ---: | ---: | ---: | --- |
| **全域 `72x24x24`**（`F = -1.0`） | `cantilever_*_mma72full.npz` | `60.336` | **`4.009`** (`5.00%`, `0.12%`) | **`1.129`** (`88.0%`, `0.15%`) | -- |
| **半域 `72x12x24`**（`F = -0.5`） | `cantilever_*_mma72half.npz` | `30.215`（`2*f0 = 60.429`，误差 **`0.15%`**） | **`4.079`** (`5.00%`, `0.09%`，差 `1.7%`) | **`1.167`** (`68.6%`, `0.10%`，差 `3.3%`) | **`1.067`**（较单类 `-8.53%`；`80% Col / 20% Lam`） |
| *旧版全域 `v3`（`beta = 4.0`）* | `cantilever_*_fig5v3.npz` | `100.133` | `2.895` (`4.97%`, `8.56%`) | `0.917` (`37.0%`, `7.43%`) | -- |

![72x24x24 MMA+SO(3) 与连续角微结构四联展示图](docs/images/fig5_mma72_gallery.png)

---

### 中尺度加密冲刺（108x18x36 半域，7 万单元）

半域 `108x18x36`（等效全域 `108x36x36`，69,984 半域单元，约 22.1 万自由度），基于同步摊销 FP64 GPU PCG（`_cg_gpu_fp64`）求解：

```powershell
py -3.13 -u -m spinodal_pytopo3d.run_cantilever `
    --nelx 108 --nely 18 --nelz 36 --volfrac 0.05 --maxiter 240 `
    --case both --fig5 --optimizer mma --init-orient-from-stress `
    --symmetry half-y --use-gpu --tag _mma108

py -3.13 -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem cantilever --nelx 108 --nely 18 --nelz 36 --volfrac 0.05 `
    --maxiter 240 --load tip --symmetry half-y --fig5 --use-gpu `
    --no-baseline --tag _mma108
```

| `108x18x36` 半域算例（统一归一化 `F_half = -0.5`） | 保存场文件 | 柔度 `f`（对比旧版） | `f/f0` | `vol` | `M_nd` | `Frac>=0.65` / 构型分布 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **清晰实心 SIMP（`MMA`, `beta = 25`）** | （`f0` 存于 `mma108.npz`） | **`20.524`**（`-42.9%`） | `1.000` | `5.00%` | `0.45%` | 实心各向同性 |
| **柱状 Shell（`MMA + SO(3)`）** | `cantilever_shell_mma108.npz` | **`84.341`**（`-14.8%`） | **`4.109`** | `5.00%` | `0.56%` | 固定 `Frac = 0.30` |
| **柱状 Truss（`MMA + SO(3)`）** | `cantilever_truss_mma108.npz` | **`22.664`**（`-27.2%`） | **`1.104`** | `5.00%` | `0.40%` | **`79.2%`**（中位数 `0.700`） |
| **连续角 Spinodoid（`MMA + SO(3)`, `N=32^3`）** | `cantilever_continuous_mma108.npz` | **`21.176`**（`-32.0%`） | **`1.032`** | `5.00%` | `0.52%` | **`78.7%`**（`71.6% Col + 28.4% Lam`） |
| *旧版 `v5fine`（`AL`, `beta = 4.0`, `/4` 归一）* | `cantilever_*_fig5v5fine.npz` | `f0=35.95 / sh=98.99 / tr=31.13` | `2.753 / 0.866` | `4.96% / 4.85%` | `7.9% / 8.4%` | `61.2%` |

![108x36x36 MMA+SO(3) 微结构、流线与连续角四联展示图](docs/images/fig5_mma108_gallery.png)

![108x36x36 Fig. 5 Truss 1-Bit DLP/SLA 打印切片预览](docs/images/fig5_mma108_slices.png)

---

### 论文级分辨率算例（180x30x60 半域，324,000 单元）

半域 `180x30x60`（等效全域 `180x60x60`，单单元 0.8 mm，**324,000 半域单元 / 101 万自由度**，滤波半径 `rmin = 5` 单元），并首次完成了 **324,000 单元规模的连续角旋节线超材料拓扑优化**：

```powershell
py -3.13 -u -m spinodal_pytopo3d.run_cantilever `
    --nelx 180 --nely 30 --nelz 60 --volfrac 0.05 --maxiter 220 `
    --case both --fig5 --optimizer mma --init-orient-from-stress `
    --symmetry half-y --use-gpu --cg-tol 1e-7 --tag _mma180

py -3.13 -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem cantilever --nelx 180 --nely 30 --nelz 60 --volfrac 0.05 `
    --maxiter 220 --load tip --symmetry half-y --fig5 --use-gpu `
    --cg-tol 1e-7 --no-baseline --tag _mma180
```

| `180x30x60` 论文级算例（统一归一化 `F_half = -0.5`） | 保存场文件 | 柔度 `f`（对比旧版） | `f/f0` | `vol` | `M_nd` | `Frac>=0.65` / 构型分布 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **清晰实心 SIMP（`MMA`, `beta = 25`）** | （`f0` 存于 `mma180.npz`） | **`12.548`**（`-38.7%`） | `1.000` | `4.99%` | `0.81%` | 实心各向同性 |
| **柱状 Shell（`MMA + SO(3)`）** | `cantilever_shell_mma180.npz` | **`55.360`**（`-57.6%` AL / `-30.2%` SI） | **`4.412`** | **`5.00%`** | **`1.08%`** | 固定 `Frac = 0.30`（体积停滞已治愈） |
| **柱状 Truss（`MMA + SO(3)`）** | `cantilever_truss_mma180.npz` | **`14.041`**（`-20.1%` v6 / `-35.3%` v7） | **`1.119`** | **`5.02%`** | **`1.74%`** | **`90.8%`**（中位数 `0.699`） |
| **连续角 Spinodoid（`MMA + SO(3)`, `N=32^3`）** | `cantilever_continuous_mma180.npz` | **`13.183`**（`-25.0%` v6 / **`-6.11%`** vs Col） | **`1.051`** | **`5.02%`** | **`1.77%`** | **`91.4%`**（`76.3% Col + 23.7% Lam`） |
| *旧版 `v6paper` Shell（`AL`, `beta = 4.0`, `/4`）* | `cantilever_shell_fig5v6paper.npz` | `130.450` | `6.376` | `2.67%`（停滞） | `8.22%` | 固定 `Frac = 0.30` |
| *旧版 `v6si` Shell（`SI`, `beta = 4.0`, `/4`）* | `cantilever_shell_fig5v6si.npz` | `79.296` | `3.986` | `3.92%`（停滞） | `6.91%` | 固定 `Frac = 0.30` |
| *旧版 `v6paper` Truss（`AL`, `beta = 4.0`, `/4`）* | `cantilever_truss_fig5v6paper.npz` | `17.569` | `0.859` | `5.18%`（超体积） | `8.38%` | `53.8%`（实体掩膜） |
| *旧版 `v7seed` Truss（`AL + seed`, `beta = 4.0`, `/4`）* | `cantilever_truss_fig5v7seed.npz` | `21.714` | `1.061` | `4.32%`（欠体积） | `7.92%` | `56.7%`（实体掩膜） |

![180x60x60 论文级分辨率（324,000 半域单元）四联展示图](docs/images/fig5_mma180_gallery.png)

---

### 连通性与碎渣审计（6-连通分析）

旋节线微结构在相对密度高于渗流阈值 `rho ~ 0.25` 时天然保持空间自连通（设计区间 `rho in [0.3, 0.7]`）。结合 `C^1` 方差归一化平滑混合、6-连通体素去碎渣（`--declutter`）、外边界闭合与 `extract_largest()`，导出的全部增材制造 STL 均为 **0.00% 悬空碎渣**的单连通流形：

| 重算设计（镜像后全域尺寸） | 嵌入参数（`spc`, `m`） | 原始实体体素数 | 原始 6-连通碎渣占比 | `--declutter` 后碎渣 | 最终表面三角面片数 |
| --- | --- | ---: | ---: | ---: | ---: |
| `72x24x24` **柱状 Truss** | `spc=4`, `m=1.2` | `132,978` | **`0.09%`**（`124` 体素） | **`0.00%`** | `465,974` |
| `72x24x24` **连续角 GRF** | `spc=4`, `m=1.2` | `149,813` | **`0.04%`**（`64` 体素） | **`0.00%`** | `411,458` |
| `108x36x36` **柱状 Truss** | `spc=3`, `m=1.0` | `189,089` | **`0.06%`**（`117` 体素） | **`0.00%`** | `672,578` |
| `180x60x60` **柱状 Truss** | `spc=2`, `m=0.65` | `257,815` | **`0.14%`**（`364` 体素） | **`0.00%`** | `884,862` |
| `72 / 108 / 180` **Shell（`Frac = 0.3`）** | `spc=4 / 3 / 2` | `134k / 191k / 259k` | `4.9% / 8.0% / 11.3%`* | **`0.00%`** | `762k / 1.14M / 1.47M` |

*\*低密度薄壁 Shell（`Frac = 0.3`）在快速预览采样率 `spc = 2..4` 下易出现亚体素截断孤点；用于最终制造导出 STL 时提高至 `--samples-per-cell 8` 即可完整分辨细韧带，同时 `--declutter` 会清除 100% 孤立碎屑。*

![高分辨率去碎渣单连通旋节线桁架渲染图](spinodal_pytopo3d/results/truss64_g12.png)

---

### 历史物理纠错日志与旧版 AL 归档（v3-v7）

<details>
<summary><strong>点击展开历史隐蔽 Bug 排查记录及旧版 AL（<code>v3</code>–<code>v7</code>，<code>beta = 4.0</code>）归档索引</strong></summary>

1. **Bond/Voigt 坐标旋转矩阵错误（2026-06-10）**：修复了继承自原开源 `TO_Spinodal` 代码中三个剪切行缺失因子 2 以及转置为 `U^T` 的隐蔽错误；已由独立四阶张量 `np.einsum` 旋转自测 `_rot_check.py` 永久把关。
2. **H8 单元与自由度节点顺序错配（2026-06-10）**：PyTopo3D 的 `lk_H8` 采用 x-优先局域节点编号，而 `build_edof` 采用 y-优先编号；已统一切换为 `fea_element.isotropic_unit_KE` 并由组装杆件解析解门禁 `_bar_check.py` 验证。
3. **Eq. S4 柱状波矢采样圆锥修正（2026-06-11）**：将 GRF 波矢采样从赤道带收紧为围绕 `+-x1`/`+-x2` 的精确 30 度圆锥，与 `CH_columnar_xy` 均匀化数据严格匹配，由 `_micro_check.py` 验证。
4. **向量化镜像对称密度滤波器（2026-06-11）**：替换原 PyTopo3D 中在 324k 网格消耗 >15 GB 内存且在 `nely != nelz` 时静默漏邻居的 `build_filter`，改用向量化 `fast_filter.build_filter_fast`（支持 `mirror_y0`, `mirror_x0`），由 `_filter_check.py` 与 `_sym_check.py` 验证比特级精确。

全部历史 AL 归档场文件（`cantilever_*_fig5v3.npz`, `v4r`, `v5fine`, `v6paper`, `v7seed`, `v6si`）与历史渲染图仍完整保留在 [`spinodal_pytopo3d/results/`](spinodal_pytopo3d/results/) 中，便于溯源复现并与上文当前版本 MMA+`SO(3)` 重算结果直接比对。

</details>

---

## 环境配置与 GPU 加速

在仓库根目录执行：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# 或使用 pyproject.toml 可编辑安装（含 pytest / 可视化可选依赖）
.\.venv\Scripts\python.exe -m pip install -e ".[viz,dev]"
```

可选 GPU 求解加速（NVIDIA CUDA 12，推荐用于 `>= 72` 级三维网格）：

```powershell
.\.venv\Scripts\python.exe -m pip install cupy-cuda12x `
  nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cusparse-cu12 nvidia-cusolver-cu12 `
  nvidia-cuda-nvrtc-cu12 nvidia-nvjitlink-cu12 nvidia-cufft-cu12 nvidia-curand-cu12
```

添加 `--use-gpu` 即可将缩减刚度方程组卸载至 **精确 FP64 同步摊销 CuPy Jacobi-PCG**（`_cg_gpu_fp64`，`check_every=25`，支持跨迭代热启动；在大规模三维网格上较 `cupyx.cg` 快约 2 倍，较多核 `PyPardiso` 快约 7 倍）。百万自由度算例建议搭配 `--cg-tol 1e-7`，并可通过 `--angle-subiters` 调整周期性取向子迭代次数。

## 运行命令示例

单类 Fig. 5 悬臂梁（`MMA + SO(3)` + 无偏各向同性主应力初值）：

```powershell
py -3.13 -u -m spinodal_pytopo3d.run_cantilever `
    --nelx 72 --nely 12 --nelz 24 --volfrac 0.05 --maxiter 320 `
    --case both --fig5 --optimizer mma --init-orient-from-stress `
    --symmetry half-y --use-gpu --tag _mma72half
```

单类三维 MBB 梁（四分之一对称 `48x8x16` -> 等效全域 `96x16x16`）：

```powershell
py -3.13 -u -m spinodal_pytopo3d.run_mbb `
    --nelx 48 --nely 8 --nelz 16 --volfrac 0.08 --maxiter 300 --case both
```

连续角 Spinodoid 多尺度拓扑优化（支持 `--problem {cantilever,mbb,bend_torsion}`、`--fig5`、`--use-gpu`、`--cg-tol`、`--compare`、`--save-stl`、`--slice-dir`）：

```powershell
# Fig. 5 连续角悬臂梁（半域 108x18x36 -> 全域 108x36x36）
py -3.13 -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem cantilever --nelx 108 --nely 18 --nelz 36 --volfrac 0.05 `
    --maxiter 240 --load tip --symmetry half-y --fig5 --use-gpu --tag _mma108

# 快速连续角悬臂梁算例（内置固定单类自动对比）
py -3.13 -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem cantilever --nelx 36 --nely 8 --nelz 16 --volfrac 0.10 `
    --maxiter 180 --load tip --symmetry half-y --compare
```

## 后处理与制造导出

```powershell
# 导出独立 VTK / VTI / STL（半域场请加上 --mirror-y）
py -3.13 -m spinodal_pytopo3d.export `
    spinodal_pytopo3d/results/cantilever_truss_mma108.npz --mirror-y --vtk --vti

# 单类微结构无缝嵌入渲染 + 去碎渣水密 STL 导出
py -3.13 -m spinodal_pytopo3d.render_spinodal `
    spinodal_pytopo3d/results/cantilever_truss_mma108.npz --mirror-y `
    --m 1.0 --samples-per-cell 6 --n-waves 120 --declutter --presentation --save-stl

# 主刚度轴向列相流线渲染（通过 --mirror-y / --mirror-x 精确 SO(3) 镜像）
py -3.13 -m spinodal_pytopo3d.render_streamlines `
    spinodal_pytopo3d/results/cantilever_truss_mma108.npz --mirror-y

# 1-bit DLP/SLA 逐层打印切片栈生成
py -3.13 -m spinodal_pytopo3d.slice_print `
    spinodal_pytopo3d/results/cantilever_truss_mma108.npz --mirror-y `
    --gamma 6 --element-mm 2 --sample 6
```

制造实体约定：`Frac` 表示旋节线**实体体积分数**，对应的 GRF 水平集阈值定义为 `phi <= sqrt(2) * erfinv(2 * Frac - 1)`（即 `phi - cut <= 0` 为实体）。

## 代码模块与预计算材料资产

| 文件 | 核心功能 |
| --- | --- |
| `fea_element.py` | H8 单元 B 矩阵、y-优先各向同性 `isotropic_unit_KE` 与各向异性单元刚度矩阵 |
| `spinodal_material.py` | `D^H(Frac)` 多项式模型、Voigt/Bond 旋转、李代数 `so(3)` / Rodrigues 算子与主应力坐标系 |
| `interpolation.py` | 宏观 SIMP 惩罚与 Heaviside 投影 |
| `spinodal_fea.py` | 单类 `np.bincount` 稀疏装配、`PyPardiso`/SciPy CPU 与 FP64 同步摊销 GPU Jacobi-PCG（`_cg_gpu_fp64`）、灵敏度与无偏主应力初值 |
| `mma.py` | Svanberg 原对偶内点法 `MMASolver`（通用多约束拓扑优化） |
| `optimizer.py` | `ALGradientUpdater`、`SIGradientUpdater`、耦合 `OC+SO(3)`、`MMA+SO(3)` 与 `RiemannianSO3Updater` |
| `fast_filter.py` | 支持 `mirror_y0` / `mirror_x0` 精确镜像对称的向量化密度滤波器 |
| `simp_baseline.py` | 独立实心各向同性 SIMP/OC 基准求解器（统一采用精确 y-优先 `isotropic_unit_KE`） |
| `run_cantilever.py` | 单类悬臂梁主驱动（`--fig5`、`--optimizer {al,si,oc,mma}`、`--so3`、`--symmetry half-y`、`--use-gpu`、`--cg-tol`、`--angle-subiters`） |
| `run_mbb.py` | 四分之一/二分之一/全域三维旋节线 MBB 梁驱动（默认 `MMA+SO(3)`） |
| `spinodoid_rve.py` | 参数化连续角 GRF 旋节线单胞生成器（周期 IFFT 与任意旋转）+ PyVista 三维渲染 |
| `homogenization.py` | 3D PBC 渐近均匀化求解器（`direct` PyPardiso 与 `rfftn` 预处理 `fft_pcg`） |
| `surrogate.py` | 断点续算并行 3D PBC 数据库采样器（`S3` 增强）+ 严格 SPD 的 `S3` 等变 MLP（含分块前向模式 BLAS 雅可比） |
| `surrogate7d.py` | 7 维旋转周期 RVE 数据库采样器 + 严格 SPD、24 元八面体不变 7D 全局刚度代理模型（含 CPU/GPU FP64 `predict_gpu`/`contract_grad_gpu` 与截断精确雅可比） |
| `continuous_fea.py` | 连续变量 `(rho, theta1..3, U)` 单/多工况 FEA（全 GPU 驻留 + 块 Jacobi PCG）、MMA+`SO(3)`（Rockafellar–Wets 应力 AL 耦合）、无缝连续角 GRF 嵌入、STL 与切片导出 |
| `continuous_fea7d.py` | 接入 `SpinodoidSurrogate7D` 的全 GPU 驻留 7D 连续角多尺度 FEA，原生兼容应力双约束 MMA、热-力耦合与避障设计域（`--surrogate7d`） |
| `run_continuous_spinodoid.py` | 连续角多尺度悬臂梁（`--fig5`）、三维 MBB 与多工况弯曲+扭转基准算例命令行驱动 |
| `render_spinodal.py` | `C^1` 方差归一化 GRF 微结构无缝渲染、`SO(3)` 镜像、去碎渣与 STL 导出 |
| `render_streamlines.py` | 向列相平滑双向 RK4 主刚度轴流线渲染（`--mirror-y`, `--mirror-x`, `--axis-mode`） |
| `slice_print.py` | 逐层 1-bit 二值打印切片生成（`--mirror-y`, `--mirror-x`） |
| `export.py` | VTK / VTI / STL 独立导出工具（`--mirror-y`, `--mirror-x`，自动导出连续角 `theta1..3` 与构型分类） |
| `verify_microstructure.py` | 全尺度嵌入微结构无矩阵 27 点 GPU/CPU H8 有限元宏微观闭环校验 |
| `design_domain.py` | 通用三维设计域与 JSON 配置（圆柱/球体/长方体/体素障碍空洞 `passive_void`、被动实体与自定义多工况边界） |
| `multiphysics.py` | 3D PBC 标量热传导均匀化（CPU/GPU）、可微热导率模型、热-力耦合多尺度优化与精确伴随 P-norm 应力双约束 MMA（`m=2`，同时原生支持 4D 与 7D 代理及 `ds_domega`） |
| `dfam_audit.py` | 面向增材制造（DFAM）可打印性审计（封闭残液腔室、EDT 壁厚分布、悬垂面占比与边界保护壳 CSG） |
| `postprocess_continuous.py` | 连续角统一后处理与逐层流式 1-bit DLP/SLA 切片器（支持 GPU、边界壳、DFAM 审计与 STL 导出） |
| `visualize.py` | `.npz` 场文件快速 matplotlib 诊断绘图 |

`materials/` 目录中的预计算材料资产：

| 文件 | 内容说明 |
| --- | --- |
| `coefficients_3d.mat` | 原文献 4 类旋节线多项式拟合系数（Senhora 2022） |
| `spinodoid_db_n32.npz` | `N=32^3` 多实现（`k=5.5`）3D PBC 均匀化数据集（715 `S3` 训练集 + 24 独立测试集） |
| `spinodoid_db_n24.npz` | `N=24^3` 3D PBC 均匀化数据集（730 `S3` 训练集 + 24 独立测试集） |
| `spinodoid_surrogate.npz` | 默认预训练严格 SPD `S3` 等变 MLP 权重（`N=32^3`, `(40, 40)`, 测试 `R^2=0.9972`） |
| `spinodoid_surrogate_n32.npz` | `N=32^3` `(40, 40)` 代理模型权重显式归档副本 |
| `spinodoid_surrogate_n24.npz` | 早期 `N=24^3` `(32, 32)` 代理模型权重对照快照 |
| `spinodoid_db7d_n32.npz` | `N=32^3` 7D 旋转周期 RVE 均匀化数据集（1,000 训练×2 + 64 旋转测试×4 + 64 未旋转对照×4，共 2,512 次求解） |
| `spinodoid_surrogate7d.npz` | 预训练 7D 严格 SPD 八面体不变 MLP 权重（`(96, 96)`, `wd=2e-7`，留出旋转测试误差 `4.11%` / 中位 `3.35%`） |

## 自测门禁（13 项基础 + 4 项升级与 7D 门禁 / `pytest`）

```powershell
# 核心有限元、旋转矩阵、滤波、对称性与单类优化器门禁
py -3.13 spinodal_pytopo3d\fea_element.py
py -3.13 spinodal_pytopo3d\spinodal_material.py
py -3.13 -m spinodal_pytopo3d._fd_check
py -3.13 -m spinodal_pytopo3d._micro_check
py -3.13 -m spinodal_pytopo3d._rot_check
py -3.13 -m spinodal_pytopo3d._bar_check
py -3.13 -m spinodal_pytopo3d._filter_check
py -3.13 -m spinodal_pytopo3d._sym_check
py -3.13 -m spinodal_pytopo3d._so3_check
py -3.13 -m spinodal_pytopo3d._mma_check

# 连续角单胞、3D PBC 均匀化、代理模型与连续多尺度 FEA 门禁
py -3.13 -m spinodal_pytopo3d._homo_check
py -3.13 -m spinodal_pytopo3d._surrogate_check
py -3.13 -m spinodal_pytopo3d._continuous_check

# Step 1–3 与 7D 旋转单胞代理模型门禁
py -3.13 -m spinodal_pytopo3d._step1_check
py -3.13 -m spinodal_pytopo3d._step2_check
py -3.13 -m spinodal_pytopo3d._step3_check
py -3.13 -m spinodal_pytopo3d._surrogate7d_check

# 或通过 pytest 一键运行全部 17 项门禁 + 6 项专项回归测试（共 23 项）
pytest
```

全部 17 套自测脚本与 [`tests/test_regressions.py`](tests/test_regressions.py) 中的 6 项专项回归测试覆盖了 H8 单元等价性、Voigt/Bond 四阶张量旋转、组装杆件解析解、比特级镜像对称密度滤波、半域/四分之一对称一致性、无万向锁 `so(3)` 李代数导数、Svanberg MMA KKT 收敛性与紧界内点守恒、5 门禁 3D PBC 均匀化、严格 SPD + `S3` 等变 4D 代理截断雅可比、单/多工况 6 场连续 FEA 灵敏度、连续角 GRF 实体体积守恒验证、Step 1–3 新增的 GPU 全驻留求解/宏微闭环/多物理场/DFAM/流式切片验证、Rockafellar–Wets 失活应力 AL 截断，以及 7D 旋转单胞代理模型的 24 元八面体不变性、截断雅可比、全 GPU 驻留装配、7D 精确伴随应力双约束 MMA（含 GPU 伴随与 `ds_domega`）及 7D 热-力耦合与避障域端到端验证。
