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
2. **Single-Class Columnar Spinodal Cantilever & 3D MBB Beam** reproducing
   Senhora, Sanders & Paulino, *Optimally-Tailored Spinodal Architected
   Materials for Multiscale Design and Manufacturing*, **Adv. Mater. 2022**
   (Fig. 5) up to the paper's full **324,000-element** half-domain resolution,
   upgraded with Svanberg MMA, coupled exact-volume OC, Lie-algebra `SO(3)`
   rotations, mirror-symmetric filtering, and nematic streamline rendering.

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
- [Adv. Mater. 2022 Fig. 5 Reproduction (Single-Class Columnar)](#adv-mater-2022-fig-5-reproduction)
  - [Verification History & Results](#results)
  - [Half-Domain Symmetry Experiment](#half-domain-symmetry-experiment)
  - [Resolution Sprint (Half-Domain + GPU)](#resolution-sprint-half-domain--gpu)
  - [Paper-Resolution Run (324,000 Elements, GPU)](#paper-resolution-run-324000-elements-gpu)
  - [Connectivity & Cleanliness](#connectivity--cleanliness)
- [Setup & Quick Start](#setup)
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

### Results

> **Verification history.** This branch fuses the two development lines
> (`main`'s corrected-physics rerun and the `codex-v1`/`si-fidelity` line's
> SI-fidelity work). Silent bugs were found and fixed by adding
> independent-reference self-tests; the gallery below uses the `_fig5v3`
> fields computed under the fully corrected model:
> 1. **Bond/Voigt rotation** (both lines, 2026-06-10): three shear-row entries
>    missing a factor 2, and an effective `U^T` rotation that put the stiff
>    axis at `U[2,:]` while orientation was interpreted as `U[:,2]` (both
>    inherited from the released TO_Spinodal code; caught by `_rot_check.py`,
>    an `np.einsum` 4th-order tensor rotation cross-check).
> 2. **Element/edof node ordering** (both lines, 2026-06-10): PyTopo3D's
>    `lk_H8` uses the textbook x-first local node ring while PyTopo3D's own
>    `build_edof` wires y-first; mixing them scrambles assembled physics
>    (isotropic bar ~37x too compliant, columnar Young's anisotropy 11.5x
>    collapsed to ~1.1x). Caught by `_bar_check.py` (assembled bar vs analytic
>    compliance), which element-level and self-consistent FD tests provably
>    cannot catch. Only the `_fig5v3` results were recomputed after this fix.
> 3. **Eq. S4 columnar wave-vector cones** (si-fidelity line, 2026-06-11): the
>    GRF sampler used the whole equatorial band `|v.e3| < sin(30 deg)` -- a
>    superset of Eq. S4's 30-degree cones around `+-x1`/`+-x2` that renders a
>    transversely-isotropic microstructure inconsistent with the
>    `CH_columnar_xy` homogenization data. Affects rendering/STL/slicing only,
>    not the optimization; gated by the new `_micro_check` cone test. The
>    gallery renders below are regenerated from the `_fig5v3` fields with the
>    corrected sampler.
> 4. **Density-filter builder** (si-fidelity line, 2026-06-11): PyTopo3D's
>    `build_filter` needs >15 GB at the paper's 324k-element mesh AND silently
>    drops true neighbors whenever `nely != nelz` (its KD-tree candidate set
>    uses z-fastest raveling while the integer-distance pruning assumes the
>    y-fastest element order). The driver now uses the vectorized
>    `fast_filter.build_filter_fast`, gated bit-exact against a brute-force
>    reference by `_filter_check.py`. All committed results used
>    `nely == nelz` meshes and are unaffected, except the exploratory
>    `_fig5_halfy_pad` run (72x12x24).
>
> The si-fidelity line also adds a `--si-schedule` optimizer mode implementing
> the SI's published AL scheme (Eq. S11/S12): unconditional `mu *= 1.25` every
> 5 iterations, deterministic step decay `tau = max(0.99*tau, 0.01)`, initial
> Heaviside `xi = 0.1`, and per-continuation-step early advance at
> `tol = 0.02`. Defaults remain unchanged; use `--optimizer mma` or
> `--optimizer oc` for exact volume control and gimbal-lock-free `SO(3)`.

Fig. 5-style final renderings generated from the corrected saved fields with
the Eq. S4 cone-restricted sampler (`m=1.5`, `n_waves=120`):

![shell final](spinodal_pytopo3d/results/fig5a_shell_v3.png)

![truss final](spinodal_pytopo3d/results/fig5d_truss_v3.png)

Columnar stiff-axis streamlines (cf. paper Fig. 5b/5e: principal-stress arcs):

![shell streamlines](spinodal_pytopo3d/results/fig5b_shell_v3_streamlines.png)

![truss streamlines](spinodal_pytopo3d/results/fig5e_truss_v3_streamlines.png)

Density-colored truss and print-slice preview:

![truss density](spinodal_pytopo3d/results/fig5d_truss_v3_density.png)

![slice montage](spinodal_pytopo3d/results/cantilever_truss_fig5v3_slices/_sample_montage.png)

Results with the consistent solid-isotropic baseline (same optimizer, same
centered tip load for `f` and `f0`; `f0 = 100.13` on the 72x24x24 mesh):

| case | saved field | density policy | f/f0 (ours) | f/f0 (paper) |
| --- | --- | --- | ---: | ---: |
| shell | `cantilever_shell_fig5v3.npz` | `Frac = 0.3` fixed | **2.90** | 2.99 |
| truss | `cantilever_truss_fig5v3.npz` | `0.3 <= Frac <= 0.7` optimized | **0.92** | 0.86 |

The finer half-domain GPU run below (Resolution sprint) improves the truss
match to **0.866 vs the paper's 0.86** and reproduces the paper's spinodal
density distribution (61% of solid at `Frac >= 0.65` vs the paper's >60%).

### Half-Domain Symmetry Experiment

`--symmetry half-y` solves the half-width domain with `u_y = 0` on `y = 0` and
mirror-symmetric density filtering (`_sym_check.py` machine-precision gate):

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.run_cantilever `
    --nelx 72 --nely 12 --nelz 24 --volfrac 0.05 --maxiter 550 `
    --case both --fig5 --tag _fig5v4r --symmetry half-y
```

| run | shell f/f0 | truss f/f0 | truss `Frac >= 0.65` |
| --- | ---: | ---: | ---: |
| full domain (`_fig5v3`) | 2.90 | 0.92 | 37.0% |
| half domain, defective upstream filter | 3.74 | 1.01 | 68.8% |
| **half domain, fixed filter (`_fig5v4r`)** | **2.91** | **0.93** | **37.1%** |
| paper | 2.99 | 0.86 | >60% |

![half-domain truss, mirrored](spinodal_pytopo3d/results/fig5d_truss_v4r_mirrored.png)

### Resolution Sprint (Half-Domain + GPU)

Half-domain `108x18x36` (effective full `108x36x36`, 70k elements, ~230k DOFs)
with warm-started CuPy CG + Jacobi on an RTX 5000 Ada:

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.run_cantilever `
    --nelx 108 --nely 18 --nelz 36 --volfrac 0.05 --maxiter 550 `
    --case both --fig5 --tag _fig5v5fine --symmetry half-y --use-gpu
```

| run | shell f/f0 | truss f/f0 | truss `Frac >= 0.65` |
| --- | ---: | ---: | ---: |
| v3 full 72x24x24 (CPU) | 2.90 | 0.92 | 37.0% |
| v4r half 72x12x24 (CPU) | 2.91 | 0.93 | 37.1% |
| **v5 half 108x18x36 (GPU)** | 2.75 | **0.866** | **61.2%** |
| paper (180x60x60 half) | 2.99 | **0.86** | **>60%** |

![shell v5](spinodal_pytopo3d/results/fig5a_shell_v5.png)

![truss v5](spinodal_pytopo3d/results/fig5d_truss_v5.png)

![shell v5 streamlines](spinodal_pytopo3d/results/fig5b_shell_v5_streamlines.png)

![truss v5 streamlines](spinodal_pytopo3d/results/fig5e_truss_v5_streamlines.png)

### Paper-Resolution Run (324,000 Elements, GPU)

Half-domain `180x30x60` (full `180x60x60`, 0.8 mm elements, 324,000 half-domain
elements, ~1.03M DOFs, `rmin = 5` elements):

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.run_cantilever `
    --nelx 180 --nely 30 --nelz 60 --volfrac 0.05 --maxiter 550 `
    --case both --fig5 --tag _fig5v6paper --symmetry half-y --use-gpu
```

| effective resolution | truss f/f0 | deviation from paper |
| --- | ---: | ---: |
| 72x24x24 (v3) | 0.917 | +6.6% |
| 108x36x36 (v5) | 0.866 | +0.7% |
| **180x60x60 = paper (v6)** | **0.8587** | **-0.1%** |
| paper | 0.86 | -- |

![truss v6 paper resolution](spinodal_pytopo3d/results/fig5d_truss_v6paper_m15.png)

![truss v6 streamlines](spinodal_pytopo3d/results/fig5e_truss_v6paper_streamlines.png)

Orientation-seeding ablation (`--init-orient-from-stress`) and SI-schedule
paper-resolution shell comparison:

![seeded high-density truss, paper resolution](spinodal_pytopo3d/results/fig5d_truss_v7seed.png)

| paper-res truss (180x30x60) | f/f0 | median Frac | Frac>=0.65 |
| --- | ---: | ---: | ---: |
| unseeded (v6) | 0.86 | 0.53 | 12% |
| `--init-orient-from-stress` (v7) | 1.06 | 0.70 | 57% |
| paper | 0.86 | -- | >60% |

![SI shell at paper resolution](spinodal_pytopo3d/results/fig5a_shell_v6si.png)

| shell @ 180x30x60 | volume used (of 5%) | f/f0 |
| --- | ---: | ---: |
| legacy schedule | 2.67% | 6.38 |
| `--si-schedule` | 3.92% | 3.99 |
| paper | -- | 2.99 |

### Connectivity & Cleanliness

Spinodal microstructures remain connected above `rho ~ 0.25` (bounds
`rho in [0.3, 0.7]` enforce connectivity everywhere). Using 6-connectivity
decluttering (`--declutter`) + boundary closure + `extract_largest()` ensures
every exported STL is a single clean connected body with zero floating debris:

![clean truss](spinodal_pytopo3d/results/truss64_g12.png)

---

## Setup

From the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Optional GPU solve (NVIDIA CUDA 12):

```powershell
.\.venv\Scripts\python.exe -m pip install cupy-cuda12x `
  nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cusparse-cu12 nvidia-cusolver-cu12 `
  nvidia-cuda-nvrtc-cu12 nvidia-nvjitlink-cu12 nvidia-cufft-cu12 nvidia-curand-cu12
```

Add `--use-gpu` to move the reduced linear solve onto GPU (warm-started CuPy CG
+ Jacobi).

## Run

Single-class cantilever (MMA + `SO(3)` recommended):

```powershell
py -3.13 -m spinodal_pytopo3d.run_cantilever `
    --nelx 32 --nely 16 --nelz 16 --volfrac 0.05 --rmin 1.5 --maxiter 300 `
    --optimizer mma --init-orient-from-stress --case both
```

Single-class 3D MBB beam (quarter-symmetry `48x8x16` -> full `96x16x16`):

```powershell
py -3.13 -m spinodal_pytopo3d.run_mbb `
    --nelx 48 --nely 8 --nelz 16 --volfrac 0.08 --maxiter 300 --case both
```

Continuous-angle spinodoid multiscale TopOpt (supports `--problem {cantilever,mbb,bend_torsion}`):

```powershell
py -3.13 -m spinodal_pytopo3d.run_continuous_spinodoid `
    --problem cantilever --nelx 36 --nely 8 --nelz 16 --volfrac 0.10 `
    --maxiter 180 --load tip --symmetry half-y --compare
```

## Post-Processing

```powershell
# Standalone VTK / VTI / STL export
py -3.13 -m spinodal_pytopo3d.export spinodal_pytopo3d/results/cantilever_truss_fig5v3.npz --vtk --vti

# Embedded single-class microstructure render + decluttered STL
py -3.13 -m spinodal_pytopo3d.render_spinodal `
    spinodal_pytopo3d/results/cantilever_truss_fig5v3.npz --m 1.5 --samples-per-cell 8 --n-waves 120 `
    --declutter --presentation --save-stl

# Stiff-axis nematic streamlines (add --mirror-y / --mirror-x for symmetric domains)
py -3.13 -m spinodal_pytopo3d.render_streamlines `
    spinodal_pytopo3d/results/cantilever_truss_fig5v3.npz

# 1-bit DLP/SLA print-slice stack
py -3.13 -m spinodal_pytopo3d.slice_print `
    spinodal_pytopo3d/results/cantilever_truss_fig5v3.npz --gamma 6 --element-mm 2 --sample 8
```

Manufacturing convention: `Frac` is the spinodal **solid** fraction, so the GRF
level set uses `phi <= sqrt(2) * erfinv(2 * Frac - 1)` (`phi - cut <= 0`).

## Modules

| File | Role |
| --- | --- |
| `fea_element.py` | H8 B-matrix, isotropic `isotropic_unit_KE`, and anisotropic per-element stiffness |
| `spinodal_material.py` | `D^H(Frac)` polynomial, Voigt/Bond rotation, Lie-algebra `so(3)` / Rodrigues ops, principal-stress frames |
| `interpolation.py` | Macro SIMP + Heaviside projection |
| `spinodal_fea.py` | Single-class assembly, CPU/GPU solve, compliance, sensitivities, isotropic principal-frame seeding |
| `mma.py` | Svanberg primal-dual interior-point `MMASolver` for general multi-constraint optimization |
| `optimizer.py` | `ALGradientUpdater`, `SIGradientUpdater`, coupled `OC+SO(3)`, `MMA+SO(3)`, and `RiemannianSO3Updater` |
| `fast_filter.py` | Vectorized density-filter builder with exact `mirror_y0` / `mirror_x0` symmetry |
| `simp_baseline.py` | Standalone solid-isotropic SIMP/OC baseline (using exact y-first `isotropic_unit_KE`) |
| `run_cantilever.py` | Single-class cantilever driver (`--optimizer {al,si,oc,mma}`, `--so3`, `--symmetry half-y`) |
| `run_mbb.py` | Quarter/half/full 3D spinodal MBB beam driver (`MMA+SO(3)` default) |
| `spinodoid_rve.py` | Parametric continuous-angle GRF spinodoid unit-cell generator (periodic IFFT & rotated) + PyVista 3D render |
| `homogenization.py` | 3D PBC asymptotic homogenization solver (`direct` PyPardiso & `rfftn`-preconditioned `fft_pcg`) |
| `surrogate.py` | Checkpointed parallel 3D PBC database sampler (`S3` augmented) + strictly-SPD `S3`-equivariant neural surrogate |
| `continuous_fea.py` | Continuous-`(rho, theta1..3, U)` single/multi-loadcase FEA, MMA+`SO(3)` optimizer, seamless continuous-`theta` GRF embedding, binary STL & 1-bit slice export |
| `run_continuous_spinodoid.py` | CLI driver for continuous-angle multiscale cantilever, 3D MBB, and multi-loadcase bending+torsion benchmarks |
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
