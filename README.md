# Spinodal-Pytopo3d

基于 [PyTopo3D](PyTopo3D-main) 有限元骨架构建、支持 CPU/GPU 全显存驻留加速的 **三维多尺度旋节线（Spinodal）与连续角旋节线类（Spinodoid）超材料拓扑优化** Python 框架。

本仓库统一支持三套由浅入深、经严格数值门禁与全尺度微结构有限元（Micro-FEA）验证的材料建模与优化工作流：

1. **4D 局部连续角代理 + 解析 Bond 旋转（默认高速路径）**（受 Kumar 等 *Nat. Commun.* 2020 与 Zheng, Kumar & Kochmann *CMAME* 2021 启发）：在统一光滑锥角空间 `(rho, theta1, theta2, theta3)` 上构建严格正定（SPD）且 `S3` 精确等变的 4D 代理 `C^H_4D`，在优化时通过精确解析 Bond 变换 `N(U)^T C^H_4D N(U)` 耦合无万向锁黎曼 `SO(3)` 旋转；
2. **7D 直接旋转单胞代理 v2（`--surrogate7d`，对称分解局部残差集成 + `smooth_cone=0.04` 物理闭环）**：在单胞生成阶段即把三维取向 `(alpha, beta, gamma)` 纳入周期 RVE 均匀化，通过 `LocalResidualSurrogate7D` + 5 成员集成 `EnsembleSurrogate7D`、刚度+柔度（$S=C^{-1}$）混合损失与小锥角平滑闭环，在 64 组独立旋转 RVE 测试集上将柔度误差相对 4D 降低 **`44.3%`**（**`3.09%` vs `5.55%`**）、刚度误差降至 **`3.27%`**（优于 4D `3.77%` 与未旋转 Oracle `3.54%`）；在全尺度嵌入微结构验证中，悬臂梁达到 **`f_full = 16.544`（闭合比 `1.201×` vs 4D `1.316×`）**，弯扭双工况 **`f_full = 907.83`（较 4D `945.26` 降低 `3.96%`，抗弯降低 `10.6%`）**，且在悬臂梁 / 弯扭 / MBB 全部三大基准算例上均取得严格优于 4D 的宏微闭合比；
3. ***Adv. Mater.* 2022 Fig. 5 跨分辨率基准算例**（Senhora, Sanders & Paulino）：使用 **Svanberg MMA + 黎曼 `SO(3)` + 精确镜像滤波 + FP64 同步摊销 GPU PCG** 端到端重算至论文最高 **324,000 半域单元 / 101 万自由度**，并在 `72 / 108 / 180` 三级分辨率上与连续角 Spinodoid 同口径直接对比。

```mermaid
flowchart LR
    A["参数化 GRF 单胞<br/>(rho, theta1..3, alpha, beta, gamma)"] --> B["3D PBC 渐近均匀化<br/>PyPardiso / CPU & GPU FFT-PCG"]
    B --> C1["4D 路径 (默认)<br/>N=32^3 S3 增强数据库<br/>严格 SPD S3 等变 MLP + 解析 Bond 旋转"]
    B --> C2["7D 路径 (--surrogate7d, v2)<br/>轨迹主动学习 + smooth_cone=0.04 闭环<br/>局部残差 5 集成 (Frob + S^-1 混合损失)"]
    C1 --> D["全 GPU 驻留多尺度优化<br/>Svanberg MMA + 黎曼 SO(3)<br/>块 Jacobi PCG / 取向正则 / 应力 / 热力 / 避障"]
    C2 --> D
    D --> E["933k-DOF 无矩阵 GPU<br/>全尺度嵌入微结构 FEA 闭环校核"]
    D --> F["C1 无缝连续 GRF 嵌入<br/>DFAM 审计 + 水密 STL + 流式 1-Bit 切片"]
```

## 目录

- [一、方法论与核心技术架构](#一方法论与核心技术架构)
  - [1.1 连续角 GRF 单胞参数化与 3D PBC 渐近均匀化](#11-连续角-grf-单胞参数化与-3d-pbc-渐近均匀化)
  - [1.2 4D 解析旋转代理 vs 7D 旋转单胞代理 v2（核心架构与精度对比）](#12-4d-解析旋转代理-vs-7d-旋转单胞代理-v2核心架构与精度对比)
  - [1.3 多尺度优化器、全 GPU 显存管线与工程拓展能力](#13-多尺度优化器全-gpu-显存管线与工程拓展能力)
- [二、算例可视化与 7D vs 4D 系统对比](#二算例可视化与-7d-vs-4d-系统对比)
  - [2.1 核心对比：7D 旋转单胞代理（v1 / v2）vs 4D 解析旋转（悬臂梁、弯扭双工况与 MBB 梁）](#21-核心对比7d-旋转单胞代理v1--v2vs-4d-解析旋转悬臂梁弯扭双工况与-mbb-梁)
  - [2.2 连续角三维经典基准算例（悬臂梁、MBB 梁、多工况弯扭箱梁）](#22-连续角三维经典基准算例悬臂梁mbb-梁多工况弯扭箱梁)
  - [2.3 高阶工程能力算例可视化（全 GPU 72x24x24、取向正则、避障域、热-力/应力与 DFAM）](#23-高阶工程能力算例可视化全-gpu-72x24x24取向正则避障域热-力应力与-dfam)
  - [2.4 Adv. Mater. 2022 Fig. 5 跨分辨率复现（72 / 108 / 180 百万自由度）与连通性审计](#24-adv-mater-2022-fig-5-跨分辨率复现72--108--180-百万自由度与连通性审计)
- [三、快速开始：环境安装与运行指南](#三快速开始环境安装与运行指南)
  - [3.1 环境配置与 GPU 加速](#31-环境配置与-gpu-加速)
  - [3.2 常用运行命令（4D / 7D v2 / 工程高阶 / Fig. 5 / 后处理）](#32-常用运行命令4d--7d-v2--工程高阶--fig-5--后处理)
- [四、代码模块、预计算材料资产与测试门禁](#四代码模块预计算材料资产与测试门禁)

---

## 一、方法论与核心技术架构

### 1.1 连续角 GRF 单胞参数化与 3D PBC 渐近均匀化

与限定在离散微结构类别的传统方案不同，底层三维高斯随机场（GRF）波矢从围绕 `+-e1, +-e2, +-e3` 轴、半顶角连续可变的圆锥 `(theta1, theta2, theta3) in [0, 90]^3 deg` 中采样（满足 `theta1 + theta2 + theta3 >= 30 deg`，附带 15% 各向同性连通泄漏项以保证低密度渗流连通）。四种经典旋节线单胞均作为特例统一于该连续参数空间：

| 构型类别 | 波矢锥角 `(theta1, theta2, theta3)` | 力学刚度特征 |
| --- | --- | --- |
| **各向同性（Isotropic）** | `(90, 90, 90)` | 三向均匀刚度（`E1 = E2 = E3`），抗剪性能均衡 |
| **立方（Cubic）** | `(30, 30, 30)` | 三轴正交主刚度（`E1 = E2 = E3`） |
| **柱状（Columnar）** | `(30, 30, 0)` | 单轴超强杆状刚度（`E3 >> E1 = E2`） |
| **层状（Lamellar）** | `(0, 30, 0)` | 双轴板状高刚度（`E1 = E3 >> E2`） |
| **连续混合态（Hybrids）** | 任意满足 `sum(theta_k) >= 30 deg` | 正交各向异性等效弹性张量 `C^H` 连续平滑可调 |

[`spinodoid_rve.py`](spinodal_pytopo3d/spinodoid_rve.py) 支持严格三向周期单胞（基于倒易格点球壳的三维 IFFT，`periodic=True`，支持硬锥 `smooth_cone=0.0` 及与连续嵌入严格对齐的平滑锥 `smooth_cone=0.04`）与任意欧拉角旋转单胞（`periodic=False`）：

![三维旋节线单胞展示图集](docs/images/rve_gallery.png)

[`homogenization.py`](spinodal_pytopo3d/homogenization.py) 在 `N^3` 三线性 H8 体素网格上求解 6 个周期单位应变单胞问题（统一工程剪应变 Voigt 序 `[xx, yy, zz, yz, xz, xy]`），提供数学等价的三种求解后端：`direct`（PyPardiso/SciPy）、`fft_pcg`（CPU `rfftn` 预处理 + Active-Column Deflation）及 `fft_pcg_gpu`（CuPy GPU 提速 `5.6×`，与 CPU 差异 `2.78e-17`）。五道独立物理门禁（[`_homo_check.py`](spinodal_pytopo3d/_homo_check.py)）全部通过：

| 验证门禁 | 校验内容 | 实测精度 | 状态 |
| --- | --- | --- | --- |
| **Gate 1** | 均匀实体解析刚度验证；`16^3` RVE 上 `fft_pcg` 与 `direct` 对照 | `1.17e-15`；两求解器差异 **`2.97e-14`** | PASS |
| **Gate 2** | 精确解析解 1D 周期层合板校验（全部 9 个正交各向异性常数） | `direct`: `1.69e-15`；`fft_pcg`: **`1.08e-15`** | PASS |
| **Gate 3** | 正定性、Voigt–Reuss 上下界及 Hashin–Shtrikman 理论界限（`N=24`） | `min_eig = 0.0783 > 0`, `K_eff <= K_HS_up` | PASS |
| **Gate 4** | 体素 90 度旋转坐标轴置换不变性校验（`C11<->C33`, `C44<->C66`） | **`5.55e-17`** / `9.02e-17` | PASS |
| **Gate 5** | `rho=0.5` 下四种经典构型与原文献 `coefficients_3d.mat` 交叉核验 | 4 种构型方向模量特征完全吻合 | PASS |

---

### 1.2 4D 解析旋转代理 vs 7D 旋转单胞代理 v2（核心架构与精度对比）

框架同时内置两种等效本构建模范式，可在命令行通过是否指定 `--surrogate7d` 一键切换，且均原生支持全 GPU 驻留装配、应力双约束 MMA、热-力耦合与避障域：

- **4D 路径（[`surrogate.py`](spinodal_pytopo3d/surrogate.py)）**：
  在有序单纯形 `0 <= theta1 <= theta2 <= theta3 <= 90` 上通过 6 倍 `S3` 增强与密度自适应实现平均训练严格 SPD 的 9 参数 Cholesky MLP，优化时使用解析 Bond 变换 `D_e = E_SIMP(z_bar_e) * N(U_e)^T C^H_4D(Frac_e, theta_e) N(U_e)`。在独立未见 `N=32^3` 非旋转测试集（`n=24`）上达到 `R^2 = 0.99722`、相对 Frobenius 误差 `4.00%`（相对早期 `N=24^3` 误差降低 `25.5%`）、`S3` 等变误差 `1.11e-16`、解析雅可比误差 `2.34e-10`。
- **7D 路径 v2（[`surrogate7d.py`](spinodal_pytopo3d/surrogate7d.py)、[`surrogate7d_v2.py`](spinodal_pytopo3d/surrogate7d_v2.py)、[`continuous_fea7d.py`](spinodal_pytopo3d/continuous_fea7d.py)）**：
  直接面向**生成单胞时即旋转**的周期 RVE，预测全局各向异性 21 分量张量 `C^H_global(rho, theta1..3, U)`。相比早期 7D v1（22 维向列相特征直接回归全局 21 分量 MLP），**v2 完成四项根本性升级**：
  1. **对称分解局部残差架构（`LocalResidualSurrogate7D`, `arch="local_residual_v2"`）**：显式分解为 `C_glob(rho, theta, U) = N(U)^T C_loc(rho, theta, U) N(U)`，局部 9 参数正交主干内置精确 6 置换 `S3` Reynolds 平均，可选立方谐波残差头（`cubic_residual`，精确满足 24 元局部八面体不变性与 24 元实验室立方网格等变性 `O_lab = 3.65e-17`）或完全连续 `SO(3)` 等变模式（`equivariant`，等变误差精确 `0.00%`）；
  2. **刚度 + 柔度（$S = C^{-1}$）混合损失与强残差正则**：结合闭式逆张量反传 `dS = -S dC S`（`inv_loss_weight=0.20`, `rel_eps=0.20`）与 `res_wd_mult=180`、支持 CuPy FP64 GPU L-BFGS 训练，直接针对柔度最小化目标与高/低密度区精度平衡优化；
  3. **多模型集成与 LCB 保守刚度（`EnsembleSurrogate7D`, `arch="ensemble_v1"`）**：5 成员 90% 子采样集成消除单网络局部尖峰，可选可微下置信界折减 `C_eff = clip(1 - kappa * sigma_rel, 0.5, 1.0) * C_bar`（`--lcb-kappa`）防止优化器利用代理不确定口袋；
  4. **轨迹主动学习 + 旋转角点锚点 + `smooth_cone=0.04` 物理闭环**：在原有 1,000 组旋转 RVE 基础上通过 GPU FFT-PCG 新增 480 组 4 实现高信噪比样本（含 180 组优化轨迹 FPS+不确定度采样、180 组五档密度 `0.30~0.70` 旋转边界角点锚点、120 组边界加密，训练集扩至 `1,480` 组），并对原库落入小锥角失配带 `0.25° < theta_k < 15°` 的 278 组样本按与真实嵌入 `_cone_amplitudes(sharp=0.04)` 严格一致的 `smooth_cone=0.04` 重新均匀化，彻底消除硬锥离散晶格与平滑锥嵌入之间高达 **`-10.1%`** 的刚度失配。

| 对比维度（统一 64 组独立旋转 RVE 测试集，4 实现噪声底 `2.13%`） | **4D 局部代理 + 解析旋转**（默认） | **7D v1 全局 MLP**（旧版） | **7D v2 Equiv-Ens3**（严格 `SO(3)`） | **7D v2 Cubic-Ens5**（当前预训练冠军） |
| --- | --- | --- | --- | --- |
| 参数化与输出保证 | 4D→9 参数 Cholesky SPD + 解析 `N^T C N` | 22D→21 参数 Cholesky SPD | `N^T C_loc(4D) N`（3 集成） | `N^T C_loc(4D+O_lab残差) N`（5 集成） |
| 留出测试刚度误差 `Rel-Frob`（均值 / 中位） | `3.77%` / `2.92%` | `4.11%` / `3.35%` | `3.31%` / `2.37%` | **`3.27%` / `2.38%`**（优于 4D 与 Oracle `3.54%`） |
| **留出测试柔度误差 `S = C^-1`（均值 / p90）** | `5.55%` / `8.55%` | `5.97%` / `12.04%` | `3.12%` / `6.03%` | **`3.09%` / `6.06%`**（较 4D **`-44.3%`**） |
| 立方等变 `O_lab` / 连续 `SO(3)` 偏差 | `0.00` / `0.00%` | `3.61%` / `3.61%`（max `11.2%`） | **`0.00` / `0.00%`** | **`3.65e-17`** / `1.22%`（max `4.37%`） |
| 优化区 `SO(3)` 偏差 & 柱状力矩角误差 | 解析参考基准 | `6.57%` / `24.60°` | `0.00%` / `~11°` | **`2.30%`**（降 `2.9×`） / **`13.25°`**（降 `1.9×`） |
| 适用场景建议 | 极速大规模探索（`>=72` 级、180 万 DOF） | 历史对照基线 | 需精确连续 `SO(3)` 不变性时 | **最高宏微闭合精度与全尺度微结构刚度** |

![4D 代理模型拟合精度与连续构型渐变曲线](docs/images/surrogate_accuracy.png)

![4D 代理模型 N=32^3 相比 N=24^3 精度升级对比](docs/images/surrogate_n32_upgrade.png)

---

### 1.3 多尺度优化器、全 GPU 显存管线与工程拓展能力

核心求解器与工程模块针对 4D 与 7D 两条路径统一打通，经全部 32 项自动化门禁与回归测试验证：

- **Svanberg MMA + 无万向锁黎曼 `SO(3)` + 路线 4 协同调度**（[`mma.py`](spinodal_pytopo3d/mma.py)、[`optimizer.py`](spinodal_pytopo3d/optimizer.py)、[`continuous_fea.py`](spinodal_pytopo3d/continuous_fea.py)）：支持变号梯度 `dc/dtheta_k` 与闭式 `sum(theta_k) >= 30 deg` 欧氏投影；采用李代数指数映射 `U_{k+1} = exp([dw]_x) U_k` 根除欧拉角万向锁；提供向列相 $Q$-张量空间取向平滑正则（`--orient-reg`）、黎曼动量（`--orient-momentum`）、完整 `beta -> 25` 投影节奏（`--beta-period` / `--beta-max`）与后期温和 `SO(3)` 精修（`--angle-late-subiters` / `--angle-late-scale`）。
- **全 GPU 显存驻留管线与原子断点续算**（[`spinodal_fea.py`](spinodal_pytopo3d/spinodal_fea.py)、[`continuous_fea.py`](spinodal_pytopo3d/continuous_fea.py)、[`continuous_fea7d.py`](spinodal_pytopo3d/continuous_fea7d.py)）：自定义 3×3 节点块 Jacobi 预条件与融合 CG 核（`_cg_gpu_fp64`, `--gpu-precond block_jacobi|jacobi`）、显存内代理推理/梯度收缩（`predict_gpu`/`contract_grad_gpu`）、CSR 装配与灵敏度全驻留；支持 `--checkpoint-dir` / `--checkpoint-every` / `--resume` 原子断点续算（与连续运行比特级一致 `0.00e+00`）。
- **全尺度微结构无矩阵 GPU 闭环校核**（[`verify_microstructure.py`](spinodal_pytopo3d/verify_microstructure.py)）：自定义 27 点节点中心 CUDA `RawKernel` 直接在嵌入后的百万级细网格实体体素上求解真实各向同性 H8 柔度 $f_{\text{full}}$，独立评估宏观均匀化预测 $f_{\text{hom}}$ 的物理闭环质量。
- **工程多物理场、避障域与增材制造闭环**（[`design_domain.py`](spinodal_pytopo3d/design_domain.py)、[`multiphysics.py`](spinodal_pytopo3d/multiphysics.py)、[`dfam_audit.py`](spinodal_pytopo3d/dfam_audit.py)、[`postprocess_continuous.py`](spinodal_pytopo3d/postprocess_continuous.py)）：支持 JSON 配置长方体/圆柱/球体/体素障碍空洞（`passive_void` 严格零投影）、热-力耦合多尺度优化、精确伴随 P-norm Von Mises 应力双约束 MMA（含 4D/7D `ds_domega` 与 Rockafellar–Wets 不等式增广拉格朗日）、DFAM 三维可打印性审计（浮渣/闭腔/壁厚/悬垂）与 `O(nxpx * nypx)` 内存逐层流式 1-bit DLP/SLA 打印切片（与 3D 体素 `100.000%` 一致）。

| GPU 实测加速与数值一致性基准（NVIDIA L4 24 GB / RTX 5000 Ada 16 GB） | 加速比 / 耗时 | 数值精度 |
| --- | --- | --- |
| **3×3 块 Jacobi 预条件**（`72×12×24`, 68.4k DOF, L4） | CG 迭代 `725 → 650`（`-10.3%`） | `rel_c = 1.83e-14` |
| **4D 全 GPU 驻留 FEA**（`48×8×16`, 2-RHS 连续角, L4） | `941.5 → 506.6 ms/iter`（**`1.86×`**） | `rel_c = 1.72e-13` |
| **7D 全 GPU 驻留管线**（`36×8×16` / `72×12×24`, RTX 5000 Ada） | **`8.62×`** (`56.9 ms/it`) / **`8.03×`** (`282 ms/it`) | FP64 一致性 `~2e-13` |
| **GPU 3D PBC 弹性均匀化**（`N = 32^3`, L4） | CPU `11.82 s` → GPU `2.12 s`（**`5.6×`**） | `max\|diff\| = 2.78e-17` |
| **GPU 批量连续角 GRF 嵌入**（`24×8×12, spc=5, 192w`, L4） | CPU `3.26 s` → GPU `0.59 s`（**`5.5×`**） | `max\|diff\| = 6.68e-06` |
| **全尺度微结构无矩阵 GPU 校核**（`144×32×64`, **93.3 万 DOF**, L4） | `1,450` CG iters 仅耗时 **`~2.0 s`** | 体积闭合 `0.1000` vs `0.1003` |

---

## 二、算例可视化与 7D vs 4D 系统对比

### 2.1 核心对比：7D 旋转单胞代理（v1 / v2）vs 4D 解析旋转（悬臂梁、弯扭双工况与 MBB 梁）

以下所有 **7D vs 4D** 端到端对比均基于仓库当前预训练模型 `materials/spinodoid_surrogate7d.npz`（`train_report.json` 与 `bench_verify.json` 可 100% 复现），在 **NVIDIA L4 GPU** 上采用完全相同的网格、载荷、体积约束、优化器参数及 `spc=4` 多随机种子无矩阵全尺度嵌入微结构 FEA 独立验证：

![7D 旋转单胞代理 v2 与 4D 解析旋转全维度量化对比（测试误差、933k-DOF 悬臂梁、多工况弯扭与三大算例宏微闭合比）](docs/images/compare_7d_v2_vs_4d_benchmarks.png)

#### A. `36×16×16` 三维悬臂梁（半域 `36×8×16`, `vol=0.10`, 933,075 DOF 全尺度微结构 3 种子 `[42, 101, 202]` 校核）

| 材料模型与优化配置 | 留出测试误差（`Frob` / `S=C^-1`） | 宏观预测 `f_hom` | 构型配比（`Col / Lam`） | 实体均密度 `Frac` | **93.3 万 DOF 真实 `f_full`（3 种子）** | 宏微闭合比 `f_full/f_hom` | 取向粗糙度 `R_ori` / `M_nd` |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **4D + 解析旋转（180 步）** | `3.77%` / `5.55%` | `12.647` | `63.0% / 37.0%` | `0.654` | `16.639 ± 0.119` | `1.316` | `0.0755` / `0.05%` |
| **4D + 路线 4 协同（200 步）** | `3.77%` / `5.55%` | `12.629` | `63.4% / 36.6%` | `0.656` | `16.679 ± 0.314` | `1.321` | `0.0718` / `0.00%` |
| **7D v1 全局 MLP（180 步）** | `4.11%` / `5.97%` | `12.766` | `72.6% / 27.4%` | `0.651` | `16.615 ± 0.044` | `1.302` | `0.0876` / `0.05%` |
| **7D v2 闭环 5 集成（180 步, `κ=0`）** | `3.27%` / `3.09%` | `13.837` | `33.6% / 66.4%` | `0.653` | `16.919 ± 0.104` | `1.223` | `0.0785` / `0.04%` |
| **7D v2 + 路线 4（200 步, `κ=0`）** | `3.27%` / `3.09%` | `13.818` | `32.9% / 67.1%` | `0.653` | `17.010 ± 0.125` | `1.231` | `0.0782` / `0.00%` |
| **7D v2 + 路线 4 + LCB (`κ=0.5`, 200 步，冠军)** | **`3.27%` / `3.09%`** | `13.780` | `66.1% / 33.9%` | `0.653` | **`16.544 ± 0.119`**（全面领先 4D 与 v1） | **`1.201`**（`-8.7%` 闭合提升） | `0.0779` / **`0.00%`** |

> **关键机理消融**：
> 1. **`smooth_cone=0.04` 物理闭环**：早期未对小锥角失配带 `0.25° < theta_k < 15°` 闭环时，硬锥周期 RVE 在 `theta=(3.7°,11.8°,14.9°)` 处比真实嵌入高估 `+10.1%` 刚度，导致未闭环版本悬臂梁 `f_full` 退化至 `18.134`；引入 `smooth_cone=0.04` 闭环后彻底消除失配。
> 2. **路线 3 集成 LCB（`--lcb-kappa 0.5`）的防漏洞实效**：在 `κ=0` 时，优化器在近间隙浅谷 `theta_50=[1.19°, 8.58°, 22.31°]` 处停留（`f_full = 17.010`）；开启温和保守折减 `κ=0.5` 后立即跳出浅谷收敛至清晰物理柱/层构型 `66.1% Col / 33.9% Lam`（`theta_50=[0.02°, 19.65°, 21.93°]`），全尺度柔度直降 **`-2.74%`** 至 **`16.544 ± 0.119`**（三颗种子 `[16.682, 16.560, 16.392]`），并取得全场最佳宏微闭合比 **`1.201×`**。

#### B. `24×8×10` 多工况弯扭箱梁与 `96×16×16` 三维 MBB 梁（跨算例 7D v2 vs 4D 全尺度复核）

| 基准算例与模型（全尺度 `spc=4` 2 种子复核） | 宏观预测 `f_hom` | **全尺度真实 `f_full`**（弯扭附抗弯/抗扭） | **宏微闭合比 `f_full/f_hom`** | 嵌入体积 `vol_e` | 构型配比 | 取向粗糙度 `R_ori` |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| **弯扭箱梁（`24×8×10`, `vol=0.15`）4D + 路线 4** | `361.58` | `945.26`（`225.46` / `1265.73`） | `2.614×` | `0.1484` | `81.6% Lam / 18.4% Col` | `0.1480` |
| **弯扭箱梁 7D v2 Equiv-Ens3 + 路线 4** | `374.44` | `951.74`（`217.59` / `1364.52`） | `2.542×` | `0.1474` | `90.1% Lam / 9.9% Col` | **`0.1281`**（`-13.5%`） |
| **弯扭箱梁 7D v2 Champion-Ens5 + 路线 4** | `383.77` | **`907.83`**（**`-3.96%` vs 4D**；抗弯 **`201.59` `-10.6%`**） | **`2.366×`**（`-9.5%` 闭合） | `0.1481` | `91.9% Lam / 8.1% Col` | `0.1445` |
| **三维 MBB（`96×16×16`, `vol=0.08`）4D** | `8.852` | `10.536 ± 0.045` | `1.190×` | `0.0803` | `85.6% Col / 14.4% Lam` | `0.0826` |
| **三维 MBB 7D v2 Champion-Ens5** | `9.557` | `10.988 ± 0.336` | **`1.150×`**（`-3.4%` 闭合） | `0.0794` | `57.7% Col / 42.3% Lam` | `0.1033` |

> **跨算例核心结论**：在悬臂梁（`1.201×` vs `1.316×`）、弯扭双工况（`2.366×` vs `2.614×`，且真实全尺度柔度直降 **`-3.96%`**、抗弯直降 **`-10.6%`**）及 3D MBB（`1.150×` vs `1.190×`）全部三个独立基准算例上，**7D v2 冠军代理均实现了严格优于 4D 解析旋转的宏微预测闭合度**。

#### C. 悬臂梁空间多场与真实嵌入微结构切片直觉对比（4D vs 旧版 7D v1 vs 新版 7D v2 冠军）

下面两图从空间场与统计误差两个维度直观展示 7D v2 的质变：
- **空间三列对照（`y=0` 对称面）**：上行清晰显示**旧版 7D v1 在剪切腹板区存在剧烈的微密度 `Frac` 棋盘格振荡**（由非等变梯度噪声诱发），而**新版 7D v2 冠军（右列）彻底治愈了棋盘格病态**，微密度与主轴流向平滑连贯；中行形态分区干净清晰（`66.1% Col / 33.9% Lam`）；下行给出 `spc=4` 真实 `144×64` 嵌入 GRF 微结构切片（`f_full = 16.54 ± 0.12, 1.20×`）。
- **统计与交叉验证基准图**：汇总 64 组留出旋转 RVE 的刚度/柔度/等变误差分布、4D vs 7D v2 侧视形态以及全方案 93.3 万 DOF 交叉复核柱状图。

![36x16x16 悬臂梁对称面空间多场与真实嵌入 GRF 切片三列对照：4D 解析旋转 vs 旧版 7D v1 vs 新版 7D v2 冠军](docs/images/compare_7d_vs_4d_cantilever_fields.png)

![7D v2 冠军代理与 4D / 7D v1 误差分布、形态与 933k-DOF 交叉验证总览](docs/images/surrogate7d_benchmark.png)

---

### 2.2 连续角三维经典基准算例（悬臂梁、MBB 梁、多工况弯扭箱梁）

以下三个经典算例均从完全中性的均匀 `(45, 45, 45)` 初始构型出发，在完全相同的 4D `N=32^3` 代理模型、优化器与延拓策略下与清晰实心 SIMP（`f0`）及固定单类旋节线进行同口径对比（上述算例同样支持附加 `--surrogate7d` 切换至 7D 代理）：

| 三维基准算例（等效全域尺寸） | `volfrac` | 固定 Iso `f/f0` | 固定 Col `f/f0` | 固定 Lam `f/f0` | **连续角 `f/f0`** | 相比固定 Col 收益 | 优化器自发涌现的多尺度构型 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **三维悬臂梁**（`36x16x16`，端部集中载荷） | `0.10` | `1.478` | `1.124` | `1.159` | **`1.093`** | `-2.75%` | `70.4% Col` 上下拉压翼缘 + `29.6% Lam` 剪切腹板 |
| **三维 MBB 梁**（`96x16x16`，线载荷，`N=32^3`） | `0.08` | `1.430` | `1.029` | `0.995` | **`0.980`** | `-4.80%` | `84.6% Col` Warren 桁架杆件 + `15.4% Lam` 节点加劲板 |
| **多工况弯曲+纯扭箱梁**（`32x12x12`，2-RHS） | `0.14` | `1.219` | `0.957` | `0.877` | **`0.859`** | **`-10.22%`** | `91.0% Lam` 薄壁闭口抗扭箱 + `9.0% Col` 根部抗弯翼缘 |

#### 2.2a 三维深悬臂梁（`36x16x16` 全域）：柱状翼缘 + 层状剪切腹板

![连续角悬臂梁收敛曲线对比](docs/images/continuous_topopt_convergence.png)

![连续角悬臂梁三维多场分布](docs/images/continuous_multifield_3d.png)

![连续角悬臂梁无缝嵌入微结构](docs/images/continuous_embedded_micro.png)

#### 2.2b 高分辨率三维 MBB 梁（`96x16x16` 全域，`f/f0 = 0.980`）：Warren 桁架 + 层状节点板

![连续角 MBB 梁收敛曲线对比](docs/images/mbb_cont_convergence.png)

![连续角 MBB 梁三维多场分布](docs/images/mbb_cont_multifield.png)

![连续角 MBB 梁无缝嵌入微结构](docs/images/mbb_cont_embedded_micro.png)

![连续角 MBB 梁 1-Bit DLP/SLA 打印切片](docs/images/mbb_cont_slices.png)

#### 2.2c 多工况三维弯曲 + 纯扭箱梁（`32x12x12` 全域，`f/f0 = 0.859`，水密 STL）

![多工况弯扭箱梁收敛曲线对比](docs/images/bt_cont_convergence.png)

![多工况弯扭箱梁多场分布与空心剖切图](docs/images/bend_torsion_cont_multifield.png)

![多工况弯扭箱梁无缝嵌入微结构](docs/images/bend_torsion_cont_embedded_micro.png)

![多工况弯扭箱梁 1-Bit DLP/SLA 打印切片](docs/images/bend_torsion_cont_slices.png)

<details>
<summary><strong>点击展开单类 MMA vs OC 收敛对比与单类三维 MBB 桁架 / 流线渲染图</strong></summary>

![MMA 与 OC 悬臂梁收敛性能对比](docs/images/mma_cantilever_convergence.png)

![单类三维 MBB 桁架 MMA+SO(3) 等轴视图](docs/images/mma_mbb_truss_iso.png)

![单类三维 MBB 主刚度轴向列相流线](docs/images/mma_mbb_streamlines.png)

</details>

---

### 2.3 高阶工程能力算例可视化（全 GPU 72x24x24、取向正则、避障域、热-力/应力与 DFAM）

以下算例在 NVIDIA L4 GPU 上端到端生成，覆盖全域连续角流线、向列相 `SO(3)` 空间正则与 93.3 万 DOF 全尺度微结构闭环验证、圆柱障碍域绕流、热-力耦合与精确伴随应力双约束 MMA、流式 1-bit 打印切片及 DFAM 可打印性审计（全部工程模块均原生兼容 4D 与 `--surrogate7d` 7D 代理）：

![全域连续角 72x24x24 形态、自动主刚度流线与截面总览](docs/images/v2_continuous_72x24x24_overview.png)

![向列相 SO(3) 取向正则（粗糙度 -74.5%）与无矩阵 933k-DOF 全尺度微结构闭环验证](docs/images/v2_so3_reg_and_micro_verify.png)

![圆柱禁布障碍域与绕孔主刚度流线](docs/images/v2_obstacle_domain.png)

![热-力耦合多尺度优化与精确伴随 P-norm Von Mises 应力双约束 MMA](docs/images/v2_multiphysics_and_stress.png)

![流式 1-bit DLP/SLA 原生 1:1 像素打印切片与边界保护壳对比](docs/images/v2_streaming_slices_native.png)

![DFAM 增材制造可打印性三维审计（浮渣 / 封闭腔室 / EDT 壁厚 / 悬垂面）](docs/images/v2_dfam_printability_audit.png)

---

### 2.4 *Adv. Mater.* 2022 Fig. 5 跨分辨率复现（72 / 108 / 180 百万自由度）与连通性审计

全套 Fig. 5 悬臂梁基准算例（`72x24x24` 全域、`72x12x24` 半域、`108x18x36` 半域及论文最高分辨率 `180x30x60` **324,000 半域单元 / 101 万自由度**）均采用当前旗舰求解器（`MMA + SO(3)`、`beta: 1 -> 25.0`、精确镜像滤波、同步摊销 FP64 GPU PCG）端到端重算，并同步给出连续角 Spinodoid 直接对照：

![Fig. 5 MMA+SO(3) 跨分辨率收敛与连续角对比总结](docs/images/fig5_mma_scaling_summary.png)

下表全部半域柔度统一采用对称载荷 `F_half = -0.5`（满足 `c_half = 0.5 * c_full`，半域 vs 全域对称误差 `0.15%`）：

| 等效全域网格（`half-y` 网格 / 自由度） | 清晰实心 SIMP `f0` (`M_nd`) | 单类柱状 Shell `f` / `f/f0` (`vol`, `M_nd`) | 单类柱状 Truss `f` / `f/f0` (`Frac>=0.65`, `M_nd`) | **连续角 Spinodoid `f` / `f/f0`**（较单类降幅） | 连续角构型配比（`Col / Lam`） |
| --- | ---: | ---: | ---: | ---: | --- |
| **`72x24x24`**（`72x12x24`，6.8 万 DOF） | `30.215` (`0.14%`) | `123.253` / **`4.079`** (`5.00%`, `0.09%`) | `35.252` / **`1.167`** (`68.6%`, `0.10%`) | `32.246` / **`1.067`**（**`-8.53%`**） | `80.2% / 19.8%` |
| **`108x36x36`**（`108x18x36`，22.1 万 DOF） | `20.524` (`0.45%`) | `84.341` / **`4.109`** (`5.00%`, `0.56%`) | `22.664` / **`1.104`** (`79.2%`, `0.40%`) | `21.176` / **`1.032`**（**`-6.57%`**） | `71.6% / 28.4%` |
| **`180x60x60`**（`180x30x60`，**101 万 DOF**） | `12.548` (`0.81%`) | `55.360` / **`4.412`** (`5.00%`, `1.08%`) | `14.041` / **`1.119`** (`90.8%`, `1.74%`) | `13.183` / **`1.051`**（**`-6.11%`**） | `76.3% / 23.7%` |

- **跨尺度一致增益**：放开 `(theta1, theta2, theta3)` 连续演化后，柔度在 `72 / 108 / 180` 三级分辨率上分别较单类柱状结构再降 **`-8.53%` / `-6.57%` / `-6.11%`**，且所有尺度下均稳定涌现 `72%–80%` 柱状主弦杆 + `20%–28%` 层状剪切腹板。
- **彻底治愈旧版病态**：相比早期模糊投影（`beta=4.0`, `M_nd ~ 8%`）的 AL 归档，324k 单元上绝对柔度降低 `20%–58%`，Shell 体积停滞（`2.67% → 5.00%`）与主应力初值体积欠饱和均已 100% 根除；且经 6-连通 `--declutter` 后全部导出 STL 为 **`0.00%` 悬空碎渣**的单连通流形（原始 Truss 碎渣仅 `0.04%–0.14%`）。

![72x24x24 MMA+SO(3) 与连续角微结构四联展示图](docs/images/fig5_mma72_gallery.png)

![108x36x36 MMA+SO(3) 微结构、流线与连续角四联展示图](docs/images/fig5_mma108_gallery.png)

![108x36x36 Fig. 5 Truss 1-Bit DLP/SLA 打印切片预览](docs/images/fig5_mma108_slices.png)

![180x60x60 论文级分辨率（324,000 半域单元）四联展示图](docs/images/fig5_mma180_gallery.png)

![高分辨率去碎渣单连通旋节线桁架渲染图](spinodal_pytopo3d/results/truss64_g12.png)

<details>
<summary><strong>点击展开半域对称性细节、连通性审计全表、历史物理纠错日志与旧版 AL 归档（v3–v7）</strong></summary>

1. **半域对称性校验（`72x24x24` 全域 vs `72x12x24` 半域）**：全域实心基准 `f0 = 60.336`，半域 `2 * f0 = 60.429`（误差 `0.15%`）；Shell `f/f0` 为 `4.009` vs `4.079`（差 `1.7%`）；Truss `f/f0` 为 `1.129` vs `1.167`（差 `3.3%`）。
2. **6-连通碎渣审计**：`72` 柱状 Truss 原始碎渣 `0.09%`（466k 面片）、`72` 连续角 `0.04%`（411k 面片）、`108` 柱状 Truss `0.06%`（673k 面片）、`180` 柱状 Truss `0.14%`（885k 面片）；经 `--declutter` 后均为 **`0.00%`** 单连通流形。
3. **历史物理纠错日志**：已永久修复并由门禁把关的 4 项历史底层缺陷——Bond/Voigt 旋转矩阵剪切因子与转置（`_rot_check.py`）、PyTopo3D `lk_H8` x-优先与 y-优先自由度错配导致 35.84 倍误差（`_bar_check.py`）、Eq. S4 柱状 30 度波矢圆锥修正（`_micro_check.py`）、以及向量化精确镜像对称滤波器（`_filter_check.py` / `_sym_check.py`）。全部旧版 AL 归档 `.npz`（`v3`–`v7`）保留在 [`spinodal_pytopo3d/results/`](spinodal_pytopo3d/results/) 中以供溯源对比。

</details>

---

## 三、快速开始：环境安装与运行指南

### 3.1 环境配置与 GPU 加速

在仓库根目录执行（推荐 Python 3.12+；Linux/Colab 将 `.\.venv\Scripts\python.exe` 替换为 `python3`）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# 或可编辑安装（含可视化与 pytest 依赖）
.\.venv\Scripts\python.exe -m pip install -e ".[viz,dev]"
```

可选 NVIDIA CUDA 12 GPU 加速（强烈推荐用于 7D 训练、GPU 均匀化及 `>= 72` 级三维网格；亦可在 Google Colab L4 / A100 上开箱即用）：

```powershell
.\.venv\Scripts\python.exe -m pip install cupy-cuda12x `
  nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cusparse-cu12 nvidia-cusolver-cu12 `
  nvidia-cuda-nvrtc-cu12 nvidia-nvjitlink-cu12 nvidia-cufft-cu12 nvidia-curand-cu12
```

### 3.2 常用运行命令（4D / 7D v2 / 工程高阶 / Fig. 5 / 后处理）

```powershell
# 1. 参数化单胞生成 + 实时均匀化 + 3D 渲染
python -m spinodal_pytopo3d.spinodoid_rve `
    --rho 0.45 --thetas 45 18 0 --angles 15 25 10 --homogenize --out cell.png

# 2. 4D 连续角多尺度优化（悬臂梁 / MBB 梁 / 多工况弯扭，内置单类对比）
python -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem cantilever --nelx 36 --nely 8 --nelz 16 --volfrac 0.10 --maxiter 180 `
    --load tip --symmetry half-y --use-gpu --compare --tag _4d

python -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem mbb --nelx 48 --nely 8 --nelz 16 --volfrac 0.08 --rmin 1.6 `
    --maxiter 160 --load edge --symmetry quarter --use-gpu --save-stl --tag _mbb4d

python -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem bend_torsion --nelx 32 --nely 12 --nelz 12 --volfrac 0.14 --rmin 1.5 `
    --maxiter 150 --use-gpu --compare --tag _bt4d

# 3. 7D 旋转单胞代理 v2：主动学习 + smooth_cone=0.04 物理闭环加密 -> GPU 训练 -> 路线 4 协同优化
python -u -m spinodal_pytopo3d.surrogate7d enrich `
    --base-db materials/spinodoid_db7d_n32.npz --from-npz design1.npz design2.npz `
    --out materials/spinodoid_db7d_n32_closed.npz --n-add 180 --anchor-rotations 3 `
    --n-extra-boundary 120 --reps 4 --solver fft_pcg_gpu --workers 4 --rehomogenize-gap-smooth-cone 0.04

python -u -m spinodal_pytopo3d.surrogate7d train `
    --db materials/spinodoid_db7d_n32_closed.npz --arch local_residual_v2 --symmetry cubic_residual `
    --inv-loss-weight 0.20 --res-wd-mult 180 --ensemble 5 --use-gpu

python -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem cantilever --nelx 36 --nely 8 --nelz 16 --volfrac 0.10 --maxiter 200 `
    --load tip --symmetry half-y --use-gpu --surrogate7d `
    --orient-reg 3e-3 --beta-period 14 --angle-late-subiters 4 --lcb-kappa 0.5 --tag _7dv2

# 4. 高阶工程能力：块 Jacobi + 断点续算 + 障碍域 + 应力双约束 MMA
python -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem cantilever --nelx 36 --nely 8 --nelz 16 --volfrac 0.10 --maxiter 180 `
    --use-gpu --gpu-precond block_jacobi --orient-reg 0.1 --orient-momentum 0.3 `
    --checkpoint-dir ckpts --checkpoint-every 20 --resume `
    --domain-config domain.json --max-stress 0.20

# 5. Fig. 5 论文级跨分辨率算例（如 180x30x60 半域 = 324,000 单元 / 101 万自由度）
python -u -m spinodal_pytopo3d.run_cantilever `
    --nelx 180 --nely 30 --nelz 60 --volfrac 0.05 --maxiter 220 `
    --case both --fig5 --optimizer mma --init-orient-from-stress `
    --symmetry half-y --use-gpu --cg-tol 1e-7 --tag _mma180

# 6. 933k-DOF 全尺度嵌入微结构闭环验证 + DFAM 审计 + 保护壳 STL + 流式 1-bit 打印切片
python -m spinodal_pytopo3d.verify_microstructure `
    spinodal_pytopo3d/results/cantilever_continuous_bench4d.npz --spc 4 --m-wave 1.15

python -m spinodal_pytopo3d.postprocess_continuous `
    spinodal_pytopo3d/results/cantilever_continuous_mma72half.npz --mirror-y `
    --dfam-audit --save-stl --slices --sample 8 --skin-cells 0.25 --use-gpu
```

> 制造实体约定：`Frac` 表示旋节线**实体体积分数**，对应的 GRF 水平集阈值定义为 `phi <= sqrt(2) * erfinv(2 * Frac - 1)`（即 `phi - cut <= 0` 为实体）。单类后处理亦可分别调用 `export.py`（VTK/VTI/STL）、`render_spinodal.py`、`render_streamlines.py` 与 `slice_print.py`（半域场加 `--mirror-y`）。

---

## 四、代码模块、预计算材料资产与测试门禁

### 核心代码模块

| 模块分类 | 文件 | 核心功能 |
| --- | --- | --- |
| **有限元与优化内核** | `fea_element.py` / `interpolation.py` / `fast_filter.py` | y-优先 H8 刚度矩阵、SIMP/Heaviside 投影、精确镜像对称向量化密度滤波 |
| | `spinodal_material.py` / `spinodal_fea.py` / `simp_baseline.py` | 多项式本构、Voigt/Bond 旋转与 `so(3)` 李代数、全 GPU 驻留装配与块 Jacobi PCG |
| | `mma.py` / `optimizer.py` | Svanberg 原对偶内点 `MMASolver`（支持断点续算）、`RiemannianSO3Updater` 与 `OC/AL/SI` |
| **微结构与 4D/7D 代理** | `spinodoid_rve.py` / `homogenization.py` | 连续角 GRF 单胞（硬锥 / `smooth_cone`）与 3D PBC 均匀化（Direct / CPU & GPU FFT-PCG） |
| | `surrogate.py` | 4D `S3` 等变严格 SPD 代理模型与分块前向模式 BLAS / GPU 雅可比 |
| | `surrogate7d.py` / `surrogate7d_v2.py` | 7D 旋转 RVE 采样/主动学习与 `smooth_cone=0.04` 闭环加密、`LocalResidualSurrogate7D` 与 `EnsembleSurrogate7D`（LCB + GPU L-BFGS） |
| **连续多尺度与驱动** | `continuous_fea.py` / `continuous_fea7d.py` | 4D 与 7D 全 GPU 驻留连续角多尺度 FEA（原生融合应力双约束、热-力与避障域） |
| | `run_continuous_spinodoid.py` / `run_cantilever.py` / `run_mbb.py` | 悬臂梁（`--fig5`）、三维 MBB 梁与多工况弯扭箱梁 CLI 驱动 |
| **工程拓展与验证** | `design_domain.py` / `multiphysics.py` | 通用三维避障/多工况 JSON 配置、3D PBC 热均匀化、热-力耦合与精确伴随应力双约束 MMA |
| | `verify_microstructure.py` / `dfam_audit.py` | 27 点无矩阵 GPU/CPU 全尺度微结构闭环 FEA、DFAM 可打印性审计与保护壳 CSG |
| **可视化与制造导出** | `postprocess_continuous.py` / `render_spinodal.py` / `render_streamlines.py` | 连续角流式 1-bit DLP/SLA 切片器、`C^1` 无缝渲染、向列相主刚度流线、`slice_print.py`、`export.py`、`visualize.py` |

### 预计算材料资产（`materials/`）

| 文件 | 内容说明 |
| --- | --- |
| `coefficients_3d.mat` | 原文献 4 类旋节线多项式拟合系数（Senhora 2022） |
| `spinodoid_db_n32.npz` / `spinodoid_db_n24.npz` | 4D `N=32^3`（715 训+24 测）与 `N=24^3` 3D PBC 均匀化数据集 |
| `spinodoid_surrogate.npz`（`_n32` / `_n24`） | 默认 4D 严格 SPD `S3` 等变 MLP 权重（`N=32^3`, `(40, 40)`, 测试 `R^2=0.9972`） |
| `spinodoid_db7d_n32.npz` | `N=32^3` 7D 旋转周期 RVE 均匀化数据集（`1,480` 训 + `64` 组 4 实现独立旋转测，含轨迹主动学习、边界角点锚点与 `smooth_cone=0.04` 闭环） |
| `spinodoid_surrogate7d.npz` | 预训练 7D v2 冠军代理（`ensemble_v1` 5 成员 `local_residual_v2` `cubic_residual`，测试 `Frob=3.27%` / `S^-1=3.09%`，`SpinodoidSurrogate7D.load()` 自动兼容 v1/v2/集成） |

### 自测门禁（17 项专项门禁 + 15 项回归测试 = 共 32 项 `pytest`）

```powershell
# 一键运行全部 32 项门禁与专项回归测试
pytest -v

# 或单独运行核心专项自测脚本
python -m spinodal_pytopo3d._homo_check
python -m spinodal_pytopo3d._surrogate_check
python -m spinodal_pytopo3d._continuous_check
python -m spinodal_pytopo3d._surrogate7d_check
python -m spinodal_pytopo3d._step1_check
python -m spinodal_pytopo3d._step2_check
python -m spinodal_pytopo3d._step3_check
```

全部 17 套独立自测脚本（`fea_element`、`spinodal_material`、`_fd/_micro/_rot/_bar/_filter/_sym/_so3/_mma/_homo/_surrogate/_continuous/_step1/_step2/_step3/_surrogate7d_check`）与 [`tests/test_regressions.py`](tests/test_regressions.py) 中的 15 项回归测试全面覆盖了 H8 单元与 Bond/Voigt 张量旋转、镜像滤波、无万向锁 `so(3)` 导数、MMA 内点收敛、5 门禁 3D PBC 均匀化、4D/7D 严格 SPD 与截断精确雅可比、全 GPU 驻留装配与块 Jacobi PCG、无矩阵全尺度微结构校核、热-力耦合与精确伴随应力双约束 MMA、DFAM 与流式切片，以及 **7D v2 对称分解局部残差架构（`O_mat`/`O_lab`/`SO(3)` 精确群对称性、柔度混合损失 GPU L-BFGS、多成员 LCB 集成、`smooth_cone` 主动学习闭环加密与路线 4 后期 `SO(3)` 精修）** 的端到端验证。
