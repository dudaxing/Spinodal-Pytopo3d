# Spinodal-Pytopo3d

CPU/GPU-capable Python framework for **multiscale spinodal & continuous-angle
spinodoid metamaterial topology optimization**, built on the
[PyTopo3D](PyTopo3D-main) finite-element backbone.

This repository supports two complementary, fully verified workflows:

1. **Continuous-Angle Data-Driven Spinodoid Pipeline** (inspired by Kumar et
   al., *Nat. Commun.* 2020, and Zheng, Kumar & Kochmann, *CMAME* 2021):
   - Parametric 3D Gaussian Random Field (GRF) unit-cell generator
     `(rho, theta1, theta2, theta3, alpha, beta, gamma)` unifying isotropic,
     cubic, columnar, lamellar, and continuous hybrid morphologies;
   - Verified 3D periodic-boundary-condition (PBC) asymptotic homogenization
     solver (`PyPardiso` direct + `scipy.fft.rfftn`-preconditioned matrix-free
     PCG);
   - Precomputed `N=32^3` multi-realization `S3`-augmented database and
     strictly positive-definite (SPD), `S3`-equivariant neural surrogate with
     exact 4D analytic Jacobian;
   - Single- & multi-loadcase continuous-`(z, rho, theta1, theta2, theta3, U)`
     3D multiscale topology optimization via **Svanberg MMA + gimbal-lock-free
     SO(3)**, seamless `C^1` variance-normalized continuous-`theta` GRF
     microstructure embedding, binary STL export, and 1-bit DLP/SLA print
     slices.
2. **Adv. Mater. 2022 Fig. 5 Cantilever & 3D MBB Benchmarks** reproducing and
   upgrading Senhora, Sanders & Paulino, *Optimally-Tailored Spinodal
   Architected Materials for Multiscale Design and Manufacturing*, **Adv.
   Mater. 2022** (Fig. 5) up to the paper's full **324,000-element / 1.01M-DOF**
   half-domain resolution—recomputed end-to-end with **Svanberg MMA +
   gimbal-lock-free `SO(3)` + exact mirror filtering + FP64 sync-amortized GPU
   PCG** and benchmarked head-to-head against the **Continuous-Angle Spinodoid**
   pipeline at every resolution tier (`72`, `108`, `180`).

```mermaid
flowchart LR
    A["Parametric GRF RVE\n(rho, theta1..3, alpha, beta, gamma)"] --> B["3D PBC Homogenization\nDirect PyPardiso / rfftn-PCG"]
    B --> C["N=32^3 S3-Augmented DB\n715 train + 24 unseen test"]
    C --> D["SPD S3-Equivariant MLP\nC^H + Exact 4D Jacobian"]
    D --> E["Multiscale TopOpt\nSvanberg MMA + SO(3)"]
    E --> F["Seamless C1 GRF Mesh\nWatertight STL + 1-Bit Slices"]
```

## Table of Contents

- [Continuous-Angle Data-Driven Spinodoid Pipeline](#continuous-angle-data-driven-spinodoid-pipeline)
  - [1. Parametric Unit Cell Generator & 3D Isosurface Gallery](#1-parametric-unit-cell-generator--3d-isosurface-gallery)
  - [2. Verified 3D PBC Homogenization Solver](#2-verified-3d-pbc-homogenization-solver)
  - [3. N=32^3 Database & Strictly-SPD S3-Equivariant Surrogate](#3-n323-database--strictly-spd-s3-equivariant-surrogate)
  - [4. Continuous Multiscale 3D Benchmarks (Cantilever, 96x16x16 MBB, Multi-Load Bending+Torsion)](#4-continuous-multiscale-3d-benchmarks)
- [Optimizer, Physics & Post-Processing Upgrades (MMA + SO(3) + 3D MBB)](#optimizer-physics--post-processing-upgrades)
- [Adv. Mater. 2022 Fig. 5 Reproduction (MMA + SO(3) & Continuous-Angle Recompute)](#adv-mater-2022-fig-5-reproduction)
  - [Cross-Resolution Summary & Physical Analysis](#cross-resolution-summary--physical-analysis)
  - [Half-Domain Symmetry Verification (72x24x24 vs 72x12x24)](#half-domain-symmetry-verification-72x24x24-vs-72x12x24)
  - [Resolution Sprint (108x18x36 Half-Domain, 70k Elements)](#resolution-sprint-108x18x36-half-domain-70k-elements)
  - [Paper-Resolution Run (180x30x60 Half-Domain, 324,000 Elements)](#paper-resolution-run-180x30x60-half-domain-324000-elements)
  - [Connectivity & Cleanliness (6-Connectivity Floater Audit)](#connectivity--cleanliness-6-connectivity-floater-audit)
  - [Verification History & Legacy AL Archive (v3-v7)](#verification-history--legacy-al-archive-v3-v7)
- [Setup & GPU Acceleration](#setup)
- [Run Commands](#run)
- [Post-Processing](#post-processing)
- [Modules & Precomputed Material Assets](#modules)
- [Self-Tests (All 13 Gates)](#self-tests)

---

## Continuous-Angle Data-Driven Spinodoid Pipeline

Instead of restricting each macro element to a fixed discrete class, the wave
vectors of the underlying Gaussian Random Field are drawn from cones of
continuous half-angles `(theta1, theta2, theta3) in [0, 90]^3 deg` around
`+-e1, +-e2, +-e3` (with `theta1 + theta2 + theta3 >= 30 deg` and 15%
isotropic connectivity leakage). All four classic spinodoid classes become
special points in one smooth 4D design space:

| Class | `(theta1, theta2, theta3)` | Mechanical Character |
| --- | --- | --- |
| **Isotropic** | `(90, 90, 90)` | Uniform stiffness (`E1 = E2 = E3`), high shear resistance |
| **Cubic** | `(30, 30, 30)` | Tri-axial orthogonal stiffness (`E1 = E2 = E3`) |
| **Columnar** | `(30, 30, 0)` | Uniaxial super-stiff rods (`E3 >> E1 = E2`) |
| **Lamellar** | `(0, 30, 0)` | Biaxial stiff plates (`E1 = E3 >> E2`) |
| **Continuous Hybrids** | arbitrary `sum(theta_k) >= 30 deg` | Seamlessly tunable orthotropic `C^H` |

Per macro element `e`, the constitutive tensor is:

```text
D_e = E_SIMP(z_bar_e) * N(U_e)^T * C^H_surrogate(Frac_e, theta1_e, theta2_e, theta3_e) * N(U_e)
```

### 1. Parametric Unit Cell Generator & 3D Isosurface Gallery

[`spinodoid_rve.py`](spinodal_pytopo3d/spinodoid_rve.py) generates both
strictly triply-periodic unit cells (3D IFFT on integer reciprocal-lattice
shells, `periodic=True`) and arbitrarily rotated cells (`(alpha, beta, gamma)`,
`periodic=False`), renders 3D PyVista isosurfaces, exports STL/PLY, and
optionally computes live homogenized engineering moduli:

![3D Spinodoid Unit Cell Gallery](docs/images/rve_gallery.png)

```powershell
py -3.13 -m spinodal_pytopo3d.spinodoid_rve `
    --rho 0.45 --thetas 45 18 0 --angles 15 25 10 --homogenize --out cell.png
```

### 2. Verified 3D PBC Homogenization Solver

[`homogenization.py`](spinodal_pytopo3d/homogenization.py) solves the 6
periodic unit-strain cell problems on cubic `N^3` trilinear H8 voxel grids in
the repository's engineering-shear Voigt order `[xx, yy, zz, yz, xz, xy]`,
offering two exact, mathematically equivalent solvers:

- `solver="direct"`: sparse direct solve (`PyPardiso` / SciPy) with one pinned corner node;
- `solver="fft_pcg"` (default): matrix-free simultaneous 6-RHS PCG
  preconditioned by the exact discrete periodic homogeneous inverse `K_0^{-1}`
  via 3D real FFT (`scipy.fft.rfftn/irfftn`), per-column zero-copy BLAS
  `DGEMM`, and active-column deflation.

Independently gated by [`_homo_check.py`](spinodal_pytopo3d/_homo_check.py):

| Gate | Verification Check | Measured Accuracy | Status |
| --- | --- | --- | --- |
| **Gate 1** | Uniform solid analytic tensor & `fft_pcg` vs `direct` on `16^3` RVE | `1.17e-15`; solver diff **`2.97e-14`** | PASS |
| **Gate 2** | Exact closed-form 1D periodic laminate (all 9 orthotropic constants) | `direct`: `1.69e-15`; `fft_pcg`: **`1.08e-15`** | PASS |
| **Gate 3** | Positive-definiteness, Voigt-Reuss & Hashin-Shtrikman bounds (`N=24`) | `min_eig = 0.0783 > 0`, `K_eff <= K_HS_up` | PASS |
| **Gate 4** | 90-degree voxel rotation permutation invariance (`C11<->C33`, `C44<->C66`) | **`5.55e-17`** / `9.02e-17` | PASS |
| **Gate 5** | Cross-check of all 4 classic classes at `rho=0.5` vs `coefficients_3d.mat` | Matches all 4 directional modulus signatures | PASS |

### 3. `N=32^3` Database & Strictly-SPD `S3`-Equivariant Surrogate

[`surrogate.py`](spinodal_pytopo3d/surrogate.py) builds checkpointed parallel
3D PBC datasets on the ordered simplex `0 <= theta1 <= theta2 <= theta3 <= 90`
with exact 6x `S3` axis-permutation augmentation and density-adaptive
multi-realization averaging (`4` realizations for `rho <= 0.42`, `2` for
`rho > 0.42`, wavenumber `k = 5.5`), then trains a pure NumPy/SciPy
2-hidden-layer `tanh` MLP via L-BFGS-B with:

- **Cholesky log-diagonal output head** (`C_norm = L L^T`, `L_ii = exp(y_i) > 0`,
  shear `exp(y_{6..8}) > 0`) guaranteeing **strict positive-definiteness
  `C^H > 0` everywhere**;
- **Exact `S3` Reynolds group averaging** (equivariance error **`1.11e-16`**);
- **Exact analytic 4D Jacobian** `dC^H / d(rho, theta1, theta2, theta3)`
  verified against central finite differences to **`2.34e-10`**
  ([`_surrogate_check.py`](spinodal_pytopo3d/_surrogate_check.py)).

Out-of-sample accuracy on the independent unseen `N=32^3` test set (`n = 24`):

| Surrogate Version | Hidden Layer | Test `R^2` | Test Rel. Frob Error | Low-Density (`rho <= 0.45`) Error | `min_eig(C^H)` |
| --- | --- | ---: | ---: | ---: | ---: |
| `N=24^3` (2 realizations, `k=4.5`) | `(32, 32)` | `0.99509` | `5.37%` | `10.38%` | `0.01299` |
| **`N=32^3` (2–4 realizations, `k=5.5`, default)** | **`(40, 40)`** | **`0.99722`** | **`4.00%` (-25.5%)** | **`7.24%` (-30.3%)** | **`0.01779`** |

![Surrogate Parity and Continuous Morphing](docs/images/surrogate_accuracy.png)

![N=32^3 Surrogate Upgrade Comparison](docs/images/surrogate_n32_upgrade.png)

### 4. Continuous Multiscale 3D Benchmarks

[`continuous_fea.py`](spinodal_pytopo3d/continuous_fea.py) and
[`run_continuous_spinodoid.py`](spinodal_pytopo3d/run_continuous_spinodoid.py)
jointly optimize `[z, Frac, theta1/90, theta2/90, theta3/90]` via **Svanberg
MMA** (handling sign-indefinite `dc/dtheta_k` gradients with closed-form
Euclidean projection onto `theta1 + theta2 + theta3 >= 30 deg` and spatial
`theta` filtering) coupled with **Riemannian `SO(3)`** orientation updates,
supporting both single- and multi-loadcase compliance minimization (gated by
[`_continuous_check.py`](spinodal_pytopo3d/_continuous_check.py)).

All benchmarks start from a neutral uniform `(45, 45, 45)` morphology and
compare against solid-isotropic SIMP (`f0`) and fixed single-class spinodoids
under the exact same surrogate, optimizer, and continuation schedule:

| 3D Benchmark (Effective Full Domain) | `volfrac` | Fixed Iso `f/f0` | Fixed Col `f/f0` | Fixed Lam `f/f0` | **Continuous `f/f0`** | Gain vs Fixed Col | Spontaneously Discovered Architecture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Cantilever** (`36x16x16`, tip load) | `0.10` | `1.478` | `1.124` | `1.159` | **`1.093`** | `-2.75%` | `70.4% Col` flanges + `29.6% Lam` shear web |
| **3D MBB Beam** (`96x16x16`, line load, `N=32^3`) | `0.08` | `1.430` | `1.029` | `0.995` | **`0.980`** | `-4.80%` | `84.6% Col` Warren truss + `15.4% Lam` gusset nodes |
| **Multi-Load Bending + Torsion** (`32x12x12`, 2-RHS, `N=32^3`) | `0.14` | `1.219` | `0.957` | `0.877` | **`0.859`** | **`-10.22%`** | `91.0% Lam` hollow torsion box + `9.0% Col` bending root |

#### 4a. 3D Deep Cantilever (`36x16x16` Full): Columnar Flanges + Lamellar Shear Web

![Continuous Cantilever Convergence](docs/images/continuous_topopt_convergence.png)

![Continuous Cantilever Multi-Field 3D](docs/images/continuous_multifield_3d.png)

![Continuous Cantilever Seamless Embedded Microstructure](docs/images/continuous_embedded_micro.png)

#### 4b. High-Resolution 3D MBB Beam (`96x16x16` Full, `N=32^3` Surrogate): Warren Truss + Lamellar Gussets (`f/f0 = 0.980`)

![Continuous MBB Convergence](docs/images/mbb_cont_convergence.png)

![Continuous MBB Multi-Field 3D](docs/images/mbb_cont_multifield.png)

![Continuous MBB Seamless Embedded Microstructure](docs/images/mbb_cont_embedded_micro.png)

![Continuous MBB 1-Bit DLP/SLA Print Slices](docs/images/mbb_cont_slices.png)

#### 4c. Multi-Loadcase 3D Bending + Torsion Box Beam (`32x12x12` Full, `N=32^3` Surrogate, `f/f0 = 0.859`, Watertight STL)

![Multi-Load Bending+Torsion Convergence](docs/images/bt_cont_convergence.png)

![Multi-Load Bending+Torsion Multi-Field and Hollow Cutaway](docs/images/bend_torsion_cont_multifield.png)

![Multi-Load Bending+Torsion Seamless Embedded Microstructure](docs/images/bend_torsion_cont_embedded_micro.png)

![Multi-Load Bending+Torsion 1-Bit DLP/SLA Print Slices](docs/images/bend_torsion_cont_slices.png)

```powershell
# High-resolution 3D MBB beam (96x16x16 full) + printable STL & 1-bit print slices
py -3.13 -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem mbb --nelx 48 --nely 8 --nelz 16 --volfrac 0.08 --rmin 1.6 `
    --maxiter 160 --load edge --symmetry quarter --compare `
    --save-stl --slice-dir spinodal_pytopo3d/results/mbb_slices --spc 5 --m-wave 1.6 --cell-mm 2.0

# Multi-loadcase 3D Bending + Torsion box beam (32x12x12 full) + watertight STL & slices
py -3.13 -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem bend_torsion --nelx 32 --nely 12 --nelz 12 --volfrac 0.14 --rmin 1.5 `
    --maxiter 150 --compare `
    --save-stl --slice-dir spinodal_pytopo3d/results/bt_slices --spc 6 --m-wave 1.15 --cell-mm 3.0
```

---

## Optimizer, Physics & Post-Processing Upgrades

Beyond the original Fig. 5 reproduction, the core single-class codebase includes
the following verified upgrades:

1. **Physics & symmetry fixes**:
   - `simp_baseline.py` uses `isotropic_unit_KE` from `fea_element.py` (fixing
     the 35.84x compliance error from mixing PyTopo3D's x-first `lk_H8` with
     y-first `build_edof`; gated by `_bar_check.py`).
   - `fast_filter.py` adds exact mirror-symmetric boundary filtering
     (`mirror_y0=True`, `mirror_x0=True`) for half-domain cantilevers and
     quarter-symmetry 3D MBB beams (`_filter_check.py`, `_sym_check.py`).
   - `run_cantilever.py` reports solid-masked (`rho_bar >= 0.5`) `Frac`
     statistics and Sigmund's grayness measure `M_nd`.
2. **Svanberg MMA, Coupled OC & Gimbal-Lock-Free `SO(3)`**:
   - [`mma.py`](spinodal_pytopo3d/mma.py) implements Krister Svanberg's
     primal-dual interior-point `MMASolver` for general multi-constraint
     problems (`_mma_check.py`).
   - `spinodal_material.py` & `optimizer.py` add Lie-algebra exponential-map
     rotation updates `U_{k+1} = exp([dw]_x) U_k` (`RiemannianSO3Updater`,
     eliminating Euler gimbal lock at `beta = +-pi/2`; `_so3_check.py`) and
     unbiased isotropic principal-stress initialization
     (`SpinodalFEA.isotropic_principal_frame`).
   - `ALGradientUpdater` / `SIGradientUpdater` add mesh-invariant `scale_dg=True`,
     and `--optimizer {al,si,oc,mma}` selects the optimization scheme cleanly.
3. **3D MBB Driver & Upgraded Microstructure/Streamline Rendering**:
   - [`run_mbb.py`](spinodal_pytopo3d/run_mbb.py) adds a quarter/half/full 3D
     spinodal MBB beam benchmark (`MMA + SO(3)` default).
   - `render_spinodal.py` uses exact `C^1` variance-normalized smoothstep GRF
     blending, void-block skipping, exact `SO(3)` conjugate mirroring
     (`mirror_fields_y`, `mirror_fields_x`), and 6-connectivity +
     boundary-closed `extract_largest()` decluttering.
   - `render_streamlines.py` uses nematic structure-tensor smoothing and
     vectorized bidirectional RK4 tracing (`--mirror-y`, `--mirror-x`).
   - `slice_print.py` supports `--mirror-y` and 1-bit Pillow PNG slicing;
     `export.py` supports `--mirror-y` and structured VTK ImageData (`--vti`).

![MMA vs OC Cantilever Convergence](docs/images/mma_cantilever_convergence.png)

![Single-Class 3D MBB Truss MMA+SO(3)](docs/images/mma_mbb_truss_iso.png)

![Single-Class 3D MBB Principal-Stress Streamlines](docs/images/mma_mbb_streamlines.png)

---

## Adv. Mater. 2022 Fig. 5 Reproduction

All Fig. 5 cantilever benchmarks (`72x24x24` full, `72x12x24` half-y,
`108x18x36` half-y, and the paper's full `180x30x60` **324,000-element /
1.01M-DOF** half-domain mesh) have been **recomputed end-to-end with the
current flagship solver stack** on a local NVIDIA RTX 5000 Ada (16 GB):

- **Optimizer & Projection**: Svanberg MMA (`--fig5 --optimizer mma`) with
  coupled `p`-continuation `[1.0, 1.5, 2.0, 2.5, 3.0]` followed by
  multiplicative Heaviside sharpening (`beta: 1 -> 25.0`), driving **both**
  solid-isotropic baselines (`f0`) and spinodal designs to crisp binary fields
  (`M_nd = 0.09% - 1.77%`) at exact target volume (`V = 5.00%`);
- **Orientation & Symmetry**: Gimbal-lock-free Riemannian `SO(3)` rotations
  (`--so3`), unbiased isotropic principal-stress orientation seeding
  (`--init-orient-from-stress`), exact mirror-symmetric density filtering
  (`mirror_y0=True`), and consistent half-domain tip load (`F_half = -0.5`,
  so `c_half = 0.5 * c_full`);
- **Large-Scale Performance**: `np.bincount` sparse assembly (~10x faster at
  324k elements), exact **FP64 sync-amortized GPU Jacobi-PCG**
  (`_cg_gpu_fp64`, `check_every=25`, ~7x faster than multi-core `PyPardiso` at
  70k elements and `11.8 s` cold solve at 1.01M DOFs), and 3x faster
  forward-mode BLAS surrogate Jacobian evaluation;
- **Head-to-Head Continuous-Angle Comparison**: Every mesh tier (`72`, `108`,
  `180`) is directly benchmarked against our **Continuous-Angle Spinodoid**
  optimizer (`run_continuous_spinodoid.py --fig5`, `N=32^3` SPD surrogate)
  under identical geometry, loading, volume fraction, filter radius, and
  `beta -> 25` continuation.

### Cross-Resolution Summary & Physical Analysis

![Fig. 5 MMA+SO(3) Scaling and Continuous-Angle Comparison](docs/images/fig5_mma_scaling_summary.png)

All half-domain compliances below use the consistent symmetry load
`F_half = -0.5` (`c_half = 0.5 * c_full`):

| Effective Full Mesh (`half-y` Grid, DOFs) | Crisp Solid SIMP `f0` (`M_nd`) | Columnar Shell `f` / `f/f0` (`vol`, `M_nd`) | Columnar Truss `f` / `f/f0` (`Frac>=0.65`, `M_nd`) | **Continuous-Angle `f` / `f/f0`** (`Gain vs Col`) | Continuous Mix (`Col / Lam`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **`72x24x24`** (`72x12x24`, 68k DOFs) | `30.215` (`0.14%`) | `123.253` / **`4.079`** (`5.00%`, `0.09%`) | `35.252` / **`1.167`** (`68.6%`, `0.10%`) | `32.246` / **`1.067`** (**`-8.53%`**) | `80.2% / 19.8%` |
| **`108x36x36`** (`108x18x36`, 221k DOFs) | `20.524` (`0.45%`) | `84.341` / **`4.109`** (`5.00%`, `0.56%`) | `22.664` / **`1.104`** (`79.2%`, `0.40%`) | `21.176` / **`1.032`** (**`-6.57%`**) | `71.6% / 28.4%` |
| **`180x60x60`** (`180x30x60`, **1.01M DOFs**) | `12.548` (`0.81%`) | `55.360` / **`4.412`** (`5.00%`, `1.08%`) | `14.041` / **`1.119`** (`90.8%`, `1.74%`) | `13.183` / **`1.051`** (**`-6.11%`**) | `76.3% / 23.7%` |

**Key scientific findings from recomputing Fig. 5 with MMA + `SO(3)` + crisp `beta = 25`:**

1. **Every design is 15%–58% stiffer in absolute compliance than the legacy AL archive.**
   Auditing the saved legacy `v3`–`v7` `.npz` files showed that legacy AL
   stopped at blurry `beta = 4.0` (`M_nd = 7.4%–8.6%`) and applied an
   unhalved `F = -1.0` on the half-y symmetry plane (scaling legacy half-y
   compliances by `4x`). After normalizing to identical `F_half = -0.5` at
   the 324k paper resolution (`180x30x60`):
   - **Solid SIMP baseline `f0`**: `20.461 -> 12.548` (**`-38.7%`** compliance);
   - **Columnar shell `f`**: `130.450 -> 55.360` (**`-57.6%`** vs legacy AL,
     **`-30.2%`** vs legacy SI `79.296`);
   - **Columnar truss `f`**: `17.569 -> 14.041` (**`-20.1%`** vs legacy `v6paper`,
     **`-35.3%`** vs legacy `v7seed` `21.714`);
   - **Continuous-angle spinodoid `f`**: **`13.183`** (**`-25.0%`** vs legacy
     `v6paper` truss, **`-6.11%`** vs current MMA columnar truss).
2. **Both legacy 324k-element pathologies are 100% eliminated.**
   - *Shell volume stall cured*: Legacy AL collapsed to `2.67%` volume
     (`f/f0 = 6.38`) and `--si-schedule` stalled at `3.92%` (`f/f0 = 3.99`);
     MMA hits exact **`5.00%`** volume with `M_nd = 1.08%`.
   - *Orientation-seeding paradox cured*: Legacy `v7seed` starved to `4.32%`
     volume (`f/f0 = 1.061`); MMA + `SO(3)` + unbiased isotropic principal-frame
     seeding simultaneously achieves exact volume (`5.02%`), **`90.8%`** of
     solid elements at `Frac >= 0.65` (matching Senhora 2022's bounds-seeking
     behavior `>60%`), and the stiffest columnar truss (`f = 14.041`).
3. **Why crisp `f/f0` shifts from blurry `0.86` to `1.10–1.12` (Columnar) and
   `1.03–1.05` (Continuous) on the single-node tip cantilever.**
   At blurry `beta = 4.0` (`M_nd ~ 8.4%`), SIMP `p = 3` heavily eroded the gray
   surface halo of the solid baseline `f0`, artificially inflating `f0`
   relative to porous spinodal structures. Once **both** solid SIMP and
   spinodal designs are sharpened to crisp `0/1` (`M_nd <= 1.7%`), solid SIMP
   reclaims the Voigt axial efficiency bound (`E_33^col(0.7)/0.7 = 0.936 < 1.0`)
   and avoids local indentation beneath the single-node point load. In
   contrast, under distributed or multi-axis loads where bending/torsion
   geometry outweighs local Voigt stiffness, porous continuous spinodoids
   genuinely outperform crisp `beta = 25` solid SIMP (`96x16x16` MBB
   `f/f0 = 0.980`, `32x12x12` Bending+Torsion `f/f0 = 0.859`).
4. **Continuous-angle spinodoid beats single-class columnar at every resolution.**
   Allowing `(theta1, theta2, theta3)` to evolve continuously cuts compliance
   by **`-8.53%`** (`72`), **`-6.57%`** (`108`), and **`-6.11%`** (`180`,
   324k elements) by spontaneously placing **`72%–80%` columnar** chords along
   primary tension/compression trajectories and **`20%–28%` lamellar** plates
   inside the shear web and nodal joints.

---

### Half-Domain Symmetry Verification (72x24x24 vs 72x12x24)

`--symmetry half-y` applies `u_y = 0` on `y = 0`, halves the symmetry-plane
nodal load (`F_half = -0.5`), and activates exact mirror-symmetric density
filtering (`mirror_y0=True`, verified to machine precision by `_sym_check.py`):

```powershell
# Full-domain 72x24x24 reference (MMA + SO(3) + GPU)
py -3.13 -u -m spinodal_pytopo3d.run_cantilever `
    --nelx 72 --nely 24 --nelz 24 --volfrac 0.05 --maxiter 320 `
    --case both --fig5 --optimizer mma --init-orient-from-stress `
    --use-gpu --tag _mma72full

# Half-domain 72x12x24 symmetry counterpart (single-class + continuous-angle)
py -3.13 -u -m spinodal_pytopo3d.run_cantilever `
    --nelx 72 --nely 12 --nelz 24 --volfrac 0.05 --maxiter 320 `
    --case both --fig5 --optimizer mma --init-orient-from-stress `
    --symmetry half-y --use-gpu --tag _mma72half

py -3.13 -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem cantilever --nelx 72 --nely 12 --nelz 24 --volfrac 0.05 `
    --maxiter 320 --load tip --symmetry half-y --fig5 --use-gpu --tag _mma72half
```

| Run (`72` Tier, `beta = 25`) | Saved Field | Solid `f0` | Shell `f/f0` (`vol`, `M_nd`) | Truss `f/f0` (`Frac>=0.65`, `M_nd`) | Continuous `f/f0` (`Mix`) |
| --- | --- | ---: | ---: | ---: | --- |
| **Full `72x24x24`** (`F = -1.0`) | `cantilever_*_mma72full.npz` | `60.336` | **`4.009`** (`5.00%`, `0.12%`) | **`1.129`** (`88.0%`, `0.15%`) | -- |
| **Half `72x12x24`** (`F = -0.5`) | `cantilever_*_mma72half.npz` | `30.215` (`2*f0 = 60.429`, **`0.15%`** diff) | **`4.079`** (`5.00%`, `0.09%`, `1.7%` diff) | **`1.167`** (`68.6%`, `0.10%`, `3.3%` diff) | **`1.067`** (`-8.53%` vs Col; `80% Col / 20% Lam`) |
| *Legacy full `v3` (`beta = 4.0`)* | `cantilever_*_fig5v3.npz` | `100.133` | `2.895` (`4.97%`, `8.56%`) | `0.917` (`37.0%`, `7.43%`) | -- |

![72x24x24 MMA+SO(3) & Continuous-Angle Gallery](docs/images/fig5_mma72_gallery.png)

---

### Resolution Sprint (108x18x36 Half-Domain, 70k Elements)

Half-domain `108x18x36` (effective full `108x36x36`, 69,984 half-domain
elements, ~221k DOFs) using sync-amortized FP64 GPU PCG (`_cg_gpu_fp64`):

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

| `108x18x36` Half-y Run (Normalized `F_half = -0.5`) | Saved Field | Compliance `f` (`vs Legacy`) | `f/f0` | `vol` | `M_nd` | `Frac>=0.65` / Morphology |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Crisp Solid SIMP (`MMA`, `beta = 25`)** | (`f0` in `mma108.npz`) | **`20.524`** (`-42.9%`) | `1.000` | `5.00%` | `0.45%` | Solid isotropic |
| **Columnar Shell (`MMA + SO(3)`)** | `cantilever_shell_mma108.npz` | **`84.341`** (`-14.8%`) | **`4.109`** | `5.00%` | `0.56%` | Fixed `Frac = 0.30` |
| **Columnar Truss (`MMA + SO(3)`)** | `cantilever_truss_mma108.npz` | **`22.664`** (`-27.2%`) | **`1.104`** | `5.00%` | `0.40%` | **`79.2%`** (`med = 0.700`) |
| **Continuous-Angle (`MMA + SO(3)`, `N=32^3`)** | `cantilever_continuous_mma108.npz` | **`21.176`** (`-32.0%`) | **`1.032`** | `5.00%` | `0.52%` | **`78.7%`** (`71.6% Col + 28.4% Lam`) |
| *Legacy `v5fine` (`AL`, `beta = 4.0`, `/4` norm)* | `cantilever_*_fig5v5fine.npz` | `f0=35.95 / sh=98.99 / tr=31.13` | `2.753 / 0.866` | `4.96% / 4.85%` | `7.9% / 8.4%` | `61.2%` |

![108x36x36 MMA+SO(3) Gallery and Nematic Streamlines](docs/images/fig5_mma108_gallery.png)

![108x36x36 Fig. 5 Truss 1-Bit DLP/SLA Print Slices](docs/images/fig5_mma108_slices.png)

---

### Paper-Resolution Run (180x30x60 Half-Domain, 324,000 Elements)

Half-domain `180x30x60` (effective full `180x60x60`, 0.8 mm elements,
**324,000 half-domain elements / 1.01M DOFs**, `rmin = 5` elements), including
the first **324,000-element continuous-angle spinodoid** optimization:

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

| `180x30x60` Paper-Res Run (Normalized `F_half = -0.5`) | Saved Field | Compliance `f` (`vs Legacy`) | `f/f0` | `vol` | `M_nd` | `Frac>=0.65` / Morphology |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Crisp Solid SIMP (`MMA`, `beta = 25`)** | (`f0` in `mma180.npz`) | **`12.548`** (`-38.7%`) | `1.000` | `4.99%` | `0.81%` | Solid isotropic |
| **Columnar Shell (`MMA + SO(3)`)** | `cantilever_shell_mma180.npz` | **`55.360`** (`-57.6%` AL / `-30.2%` SI) | **`4.412`** | **`5.00%`** | **`1.08%`** | Fixed `Frac = 0.30` (stall cured) |
| **Columnar Truss (`MMA + SO(3)`)** | `cantilever_truss_mma180.npz` | **`14.041`** (`-20.1%` v6 / `-35.3%` v7) | **`1.119`** | **`5.02%`** | **`1.74%`** | **`90.8%`** (`med = 0.699`) |
| **Continuous-Angle (`MMA + SO(3)`, `N=32^3`)** | `cantilever_continuous_mma180.npz` | **`13.183`** (`-25.0%` v6 / **`-6.11%`** vs Col) | **`1.051`** | **`5.02%`** | **`1.77%`** | **`91.4%`** (`76.3% Col + 23.7% Lam`) |
| *Legacy `v6paper` Shell (`AL`, `beta = 4.0`, `/4`)* | `cantilever_shell_fig5v6paper.npz` | `130.450` | `6.376` | `2.67%` (stall) | `8.22%` | Fixed `Frac = 0.30` |
| *Legacy `v6si` Shell (`SI`, `beta = 4.0`, `/4`)* | `cantilever_shell_fig5v6si.npz` | `79.296` | `3.986` | `3.92%` (stall) | `6.91%` | Fixed `Frac = 0.30` |
| *Legacy `v6paper` Truss (`AL`, `beta = 4.0`, `/4`)* | `cantilever_truss_fig5v6paper.npz` | `17.569` | `0.859` | `5.18%` (+drift) | `8.38%` | `53.8%` (solid-masked) |
| *Legacy `v7seed` Truss (`AL + seed`, `beta = 4.0`, `/4`)* | `cantilever_truss_fig5v7seed.npz` | `21.714` | `1.061` | `4.32%` (starved) | `7.92%` | `56.7%` (solid-masked) |

![180x60x60 Paper-Resolution Gallery (324,000 Half-Domain Elements)](docs/images/fig5_mma180_gallery.png)

---

### Connectivity & Cleanliness (6-Connectivity Floater Audit)

Spinodal microstructures remain percolation-connected above `rho ~ 0.25`
(`rho in [0.3, 0.7]`). Using `C^1` variance-normalized smoothstep GRF blending,
6-connectivity voxel decluttering (`--declutter`), boundary closure, and
`extract_largest()`, every exported STL is a single clean connected manifold
with **0.00% floating debris**:

| Recomputed Design (`mirrored` Full Grid) | Embed Settings (`spc`, `m`) | Raw Solid Voxels | Raw 6-Conn Floaters | Post-`--declutter` Floaters | Final Surface Triangles |
| --- | --- | ---: | ---: | ---: | ---: |
| `72x24x24` **Columnar Truss** | `spc=4`, `m=1.2` | `132,978` | **`0.09%`** (`124` vox) | **`0.00%`** | `465,974` |
| `72x24x24` **Continuous-Angle GRF** | `spc=4`, `m=1.2` | `149,813` | **`0.04%`** (`64` vox) | **`0.00%`** | `411,458` |
| `108x36x36` **Columnar Truss** | `spc=3`, `m=1.0` | `189,089` | **`0.06%`** (`117` vox) | **`0.00%`** | `672,578` |
| `180x60x60` **Columnar Truss** | `spc=2`, `m=0.65` | `257,815` | **`0.14%`** (`364` vox) | **`0.00%`** | `884,862` |
| `72 / 108 / 180` **Shell (`Frac = 0.3`)** | `spc=4 / 3 / 2` | `134k / 191k / 259k` | `4.9% / 8.0% / 11.3%`* | **`0.00%`** | `762k / 1.14M / 1.47M` |

*\*Thin low-density (`Frac = 0.3`) shell walls sampled at preview resolution
`spc = 2..4` produce sub-voxel pinch specks prior to decluttering; increasing
`--samples-per-cell 8` for final fabrication STL export resolves every thin
ligament cleanly, and `--declutter` removes 100% of disconnected islands.*

![High-resolution decluttered single-manifold spinodal truss](spinodal_pytopo3d/results/truss64_g12.png)

---

### Verification History & Legacy AL Archive (v3-v7)

<details>
<summary><strong>Click to expand historical physics-bug verification log and archived legacy AL (<code>v3</code>–<code>v7</code>, <code>beta = 4.0</code>) renders</strong></summary>

1. **Bond/Voigt rotation (2026-06-10)**: Fixed three shear-row entries missing
   a factor of 2 and an effective `U^T` transpose inherited from released
   `TO_Spinodal` code; gated against an independent 4th-order `np.einsum`
   tensor rotation in `_rot_check.py`.
2. **Element/edof node ordering (2026-06-10)**: PyTopo3D's `lk_H8` uses x-first
   local node ordering while `build_edof` wires y-first; fixed via
   `fea_element.isotropic_unit_KE` and gated by `_bar_check.py`.
3. **Eq. S4 columnar wave-vector cones (2026-06-11)**: Restricted GRF wave
   vectors from an equatorial band to exact 30-degree cones around `+-x1`/`+-x2`
   matching `CH_columnar_xy`; gated by `_micro_check.py`.
4. **Vectorized mirror-symmetric density filter (2026-06-11)**: Replaced
   PyTopo3D's >15 GB / `nely != nelz`-buggy `build_filter` with vectorized
   `fast_filter.build_filter_fast` (`mirror_y0`, `mirror_x0`), gated bit-exact
   by `_filter_check.py` and `_sym_check.py`.

All archived legacy AL `.npz` fields (`cantilever_*_fig5v3.npz`, `v4r`,
`v5fine`, `v6paper`, `v7seed`, `v6si`) and renders (`fig5a_shell_v3.png`,
`fig5d_truss_v3.png`, `fig5d_truss_v5.png`, `fig5d_truss_v6paper_m15.png`,
etc.) remain preserved in [`spinodal_pytopo3d/results/`](spinodal_pytopo3d/results/)
for full reproducibility and direct comparison against the current MMA+`SO(3)`
recomputation above.

</details>

---

## Setup

From the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Optional GPU solve (NVIDIA CUDA 12, recommended for `>= 72`-element meshes):

```powershell
.\.venv\Scripts\python.exe -m pip install cupy-cuda12x `
  nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cusparse-cu12 nvidia-cusolver-cu12 `
  nvidia-cuda-nvrtc-cu12 nvidia-nvjitlink-cu12 nvidia-cufft-cu12 nvidia-curand-cu12
```

Add `--use-gpu` to offload the reduced linear solve to **exact FP64
sync-amortized CuPy Jacobi-PCG** (`_cg_gpu_fp64`, `check_every=25`, warm-started
across iterations; ~2x faster than `cupyx.cg` and ~7x faster than multi-core
`PyPardiso` on large 3D meshes). Use `--cg-tol 1e-7` on 1M-DOF meshes and
`--angle-subiters` to tune periodic orientation sub-iterations.

## Run

Single-class Fig. 5 cantilever (`MMA + SO(3)` + unbiased isotropic seeding):

```powershell
py -3.13 -u -m spinodal_pytopo3d.run_cantilever `
    --nelx 72 --nely 12 --nelz 24 --volfrac 0.05 --maxiter 320 `
    --case both --fig5 --optimizer mma --init-orient-from-stress `
    --symmetry half-y --use-gpu --tag _mma72half
```

Single-class 3D MBB beam (quarter-symmetry `48x8x16` -> full `96x16x16`):

```powershell
py -3.13 -u -m spinodal_pytopo3d.run_mbb `
    --nelx 48 --nely 8 --nelz 16 --volfrac 0.08 --maxiter 300 --case both
```

Continuous-angle spinodoid multiscale TopOpt (`--problem {cantilever,mbb,bend_torsion}`,
supports `--fig5`, `--use-gpu`, `--cg-tol`, `--compare`, `--save-stl`, `--slice-dir`):

```powershell
# Fig. 5 continuous-angle cantilever (half-domain 108x18x36 -> 108x36x36)
py -3.13 -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem cantilever --nelx 108 --nely 18 --nelz 36 --volfrac 0.05 `
    --maxiter 240 --load tip --symmetry half-y --fig5 --use-gpu --tag _mma108

# Quick multi-morphology cantilever with built-in fixed-class comparison
py -3.13 -u -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem cantilever --nelx 36 --nely 8 --nelz 16 --volfrac 0.10 `
    --maxiter 180 --load tip --symmetry half-y --compare
```

## Post-Processing

```powershell
# Standalone VTK / VTI / STL export (add --mirror-y for half-domain fields)
py -3.13 -m spinodal_pytopo3d.export `
    spinodal_pytopo3d/results/cantilever_truss_mma108.npz --mirror-y --vtk --vti

# Embedded single-class microstructure render + decluttered watertight STL
py -3.13 -m spinodal_pytopo3d.render_spinodal `
    spinodal_pytopo3d/results/cantilever_truss_mma108.npz --mirror-y `
    --m 1.0 --samples-per-cell 6 --n-waves 120 --declutter --presentation --save-stl

# Stiff-axis nematic streamlines (exact SO(3) mirroring via --mirror-y / --mirror-x)
py -3.13 -m spinodal_pytopo3d.render_streamlines `
    spinodal_pytopo3d/results/cantilever_truss_mma108.npz --mirror-y

# 1-bit DLP/SLA print-slice stack
py -3.13 -m spinodal_pytopo3d.slice_print `
    spinodal_pytopo3d/results/cantilever_truss_mma108.npz --mirror-y `
    --gamma 6 --element-mm 2 --sample 6
```

Manufacturing convention: `Frac` is the spinodal **solid** fraction, so the GRF
level set uses `phi <= sqrt(2) * erfinv(2 * Frac - 1)` (`phi - cut <= 0`).

## Modules

| File | Role |
| --- | --- |
| `fea_element.py` | H8 B-matrix, isotropic `isotropic_unit_KE`, and anisotropic per-element stiffness |
| `spinodal_material.py` | `D^H(Frac)` polynomial, Voigt/Bond rotation, Lie-algebra `so(3)` / Rodrigues ops, principal-stress frames |
| `interpolation.py` | Macro SIMP + Heaviside projection |
| `spinodal_fea.py` | Single-class `np.bincount` assembly, `PyPardiso`/SciPy CPU & FP64 sync-amortized GPU Jacobi-PCG (`_cg_gpu_fp64`), sensitivities, isotropic principal-frame seeding |
| `mma.py` | Svanberg primal-dual interior-point `MMASolver` for general multi-constraint optimization |
| `optimizer.py` | `ALGradientUpdater`, `SIGradientUpdater`, coupled `OC+SO(3)`, `MMA+SO(3)`, and `RiemannianSO3Updater` |
| `fast_filter.py` | Vectorized density-filter builder with exact `mirror_y0` / `mirror_x0` symmetry |
| `simp_baseline.py` | Standalone solid-isotropic SIMP/OC baseline (using exact y-first `isotropic_unit_KE`) |
| `run_cantilever.py` | Single-class cantilever driver (`--fig5`, `--optimizer {al,si,oc,mma}`, `--so3`, `--symmetry half-y`, `--use-gpu`, `--cg-tol`, `--angle-subiters`) |
| `run_mbb.py` | Quarter/half/full 3D spinodal MBB beam driver (`MMA+SO(3)` default) |
| `spinodoid_rve.py` | Parametric continuous-angle GRF spinodoid unit-cell generator (periodic IFFT & rotated) + PyVista 3D render |
| `homogenization.py` | 3D PBC asymptotic homogenization solver (`direct` PyPardiso & `rfftn`-preconditioned `fft_pcg`) |
| `surrogate.py` | Checkpointed parallel 3D PBC database sampler (`S3` augmented) + strictly-SPD `S3`-equivariant MLP with chunked forward-mode BLAS Jacobian |
| `continuous_fea.py` | Continuous-`(rho, theta1..3, U)` single/multi-loadcase FEA (`np.bincount` + FP64 GPU PCG), MMA+`SO(3)` optimizer, seamless continuous-`theta` GRF embedding, binary STL & 1-bit slice export |
| `run_continuous_spinodoid.py` | CLI driver for continuous-angle multiscale cantilever (`--fig5`), 3D MBB, and multi-loadcase bending+torsion benchmarks |
| `render_spinodal.py` | Seamless `C^1` variance-normalized GRF microstructure rendering, `SO(3)` mirroring, decluttering & STL export |
| `render_streamlines.py` | Nematic-smoothed bidirectional RK4 stiff-axis streamline rendering (`--mirror-y`, `--mirror-x`) |
| `slice_print.py` | Layer-wise 1-bit binary slice generation (`--mirror-y`) |
| `export.py` | VTK / VTI / STL standalone export (`--mirror-y`) |
| `visualize.py` | Quick matplotlib diagnostics for saved `.npz` fields |

Precomputed material assets in `materials/`:

| File | Contents |
| --- | --- |
| `coefficients_3d.mat` | Original 4-class spinodal polynomial coefficients (Senhora 2022) |
| `spinodoid_db_n32.npz` | `N=32^3` multi-realization (`k=5.5`) 3D PBC dataset (715 `S3` train + 24 unseen test) |
| `spinodoid_db_n24.npz` | `N=24^3` 3D PBC dataset (730 `S3` train + 24 unseen test) |
| `spinodoid_surrogate.npz` | Default pretrained strictly-SPD `S3`-equivariant MLP (`N=32^3`, `(40, 40)`, test `R^2=0.9972`) |
| `spinodoid_surrogate_n32.npz` | Explicit copy of the `N=32^3` `(40, 40)` surrogate weights |
| `spinodoid_surrogate_n24.npz` | Snapshot of the earlier `N=24^3` `(32, 32)` surrogate weights for comparison |

## Self-Tests

```powershell
# Core FEA, rotation, filter, symmetry & single-class optimizer gates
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

# Continuous-angle spinodoid RVE, homogenization, surrogate & multiscale FEA gates
py -3.13 -m spinodal_pytopo3d._homo_check
py -3.13 -m spinodal_pytopo3d._surrogate_check
py -3.13 -m spinodal_pytopo3d._continuous_check
```

All 13 suites validate H8 element equivalence, Voigt/Bond 4th-order tensor
rotation, assembled bar compliance, bit-exact mirror-symmetric filtering,
half/quarter-domain symmetry, gimbal-lock-free `so(3)` derivatives, Svanberg
MMA KKT convergence, 5-gate 3D PBC homogenization, SPD + `S3`-equivariant 4D
surrogate Jacobians, single/multi-loadcase 6-field continuous FEA
sensitivities, and continuous GRF solid-volume conservation.
