# spinodal_pytopo3d

CPU/GPU-capable Python framework for **spinodal & continuous-angle spinodoid
multiscale compliance-minimization topology optimization**, built on the
[PyTopo3D](PyTopo3D-main) finite-element backbone.

It supports two complementary workflows:

1. **Single-class columnar spinodal cantilever & 3D MBB beam** reproducing
   Senhora, Sanders & Paulino, *Optimally-Tailored Spinodal Architected
   Materials for Multiscale Design and Manufacturing*, **Adv. Mater. 2022**
   (Fig. 5), with legacy AL, SI Eq. S11/S12, exact-volume coupled OC, and
   **Svanberg MMA + gimbal-lock-free $\text{SO}(3)$** optimizers.
2. **Continuous-angle data-driven spinodoid metamaterial pipeline** inspired by
   Kumar et al. (*Nat. Commun.* 2020) and Zheng, Kumar & Kochmann (*CMAME*
   2021): parametric 3D GRF unit-cell generator (`(rho, theta1, theta2, theta3,
   alpha, beta, gamma)`), verified 3D PBC homogenization solver (PyPardiso
   direct & FFT-preconditioned matrix-free PCG), $N=32^3$ multi-realization
   homogenized database, strictly-SPD $S_3$-equivariant neural surrogate with
   exact 4D Jacobian, single- & multi-loadcase continuous-$(\theta_1, \theta_2,
   \theta_3)$ multiscale topology optimization, seamless continuous-$\theta$
   GRF 3D microstructure embedding, binary STL export, and 1-bit DLP/SLA print
   slices.

In the single-class workflow, each element optimizes macro presence `z`
(filtered + Heaviside + SIMP), spinodal solid fraction `Frac` in `[0.3, 0.7]`,
and 3D orientation (`(alpha, beta, gamma)` or `U in SO(3)`):

```text
D_e = E_SIMP(z_bar) * N(U_e)^T * D^H_columnar(Frac) * N(U_e)
```

In the continuous-angle workflow, every element additionally optimizes the
three continuous wave-vector cone half-angles `(theta1, theta2, theta3)` in
`[0, 90]^3 deg` (subject to `theta1 + theta2 + theta3 >= 30 deg`), allowing
lamellar, columnar, cubic, isotropic, and hybrid morphologies to emerge and
morph continuously across the 3D domain:

```text
D_e = E_SIMP(z_bar) * N(U_e)^T * C^H_surrogate(Frac, theta1, theta2, theta3) * N(U_e)
```

Optimization uses homogenized stiffness tensors only. Explicit GRF spinodal /
spinodoid pores are generated later for rendering, STL export, and layer
slicing.

## Results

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
> `tol = 0.02`. It is an opt-in research mode and NOT claimed to converge
> faster: the si-fidelity branch reported the SI schedule enforcing the volume
> constraint much faster than the legacy heuristic, but that claim does not
> reproduce -- on a 16x8x8 `--fig5` truss smoke run the legacy updater reaches
> |g| < 5e-4 by iteration ~140 of the p=1 stage while the SI schedule is still
> at g ~ +0.05 (the unconditional mu growth is offset by the tau decay; g does
> decrease monotonically but more slowly). Defaults are unchanged: the legacy
> TO_Spinodal updater (which produced the v3 results) remains the default.

Fig. 5-style final renderings generated from the corrected saved fields with
the Eq. S4 cone-restricted sampler. The
gallery uses a dense presentation render (`m=1.5`, `n_waves=120`) because the
paper's physical pore wavelength is visually too coarse on this reduced mesh.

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

Both headline results of the paper are reproduced: the fixed-porosity shell
trades stiffness for porosity (`f/f0 > 1`), and the variable-density truss
*outperforms* the standard solid solution (`f/f0 < 1`). The truss spinodal
density is bounds-seeking as the paper reports (S4.3): 37% of elements at
`Frac >= 0.65` (paper: >60%) and 19% at `Frac <= 0.35` (paper: <20%); the
remaining gap tracks the 16x coarser mesh (72x24x24 full domain here vs
180x60x60 with half-domain symmetry in the paper) and the single-columnar
simplification (no four-material `Z_i` selection).

Load-model note: the `_fig5v3` fields were computed with the centered tip
load distributed over the end element's 8 corner nodes (the pre-merge
driver). The current `--load tip` applies a *true* nodal point load at the
free-end face center (from the codex line); combine it with
`--load-pad-radius` to regularize the point-load singularity. Earlier
codex-line results kept under `results/` (`*_point48*`, `*_fig5_halfy_pad*`)
demonstrate that load model but predate the node-ordering fix, so their
compliance numbers are invalid.

## Half-domain symmetry experiment

The paper solves the cantilever on a half-width domain with symmetry enforced
at the beam center plane (SI: "symmetry enforced at the centerline of the
beam, parallel to the x1-x3 plane", 324,000-element half mesh). This is
available here via `--symmetry half-y` (u_y = 0 on the y=0 plane, centered
nodal load on the plane) and is validated by the `_sym_check` gate: for a
symmetric structure the half model reproduces the full-domain load-point
displacement to ~1e-13, for both isotropic and oriented columnar material.

A controlled experiment at matched effective resolution (half 72x12x24 vs
full 72x24x24, all other settings identical):

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.run_cantilever `
    --nelx 72 --nely 12 --nelz 24 --volfrac 0.05 --maxiter 550 `
    --case both --fig5 --tag _fig5v4r --symmetry half-y
```

| run | shell f/f0 | truss f/f0 | truss `Frac >= 0.65` |
| --- | ---: | ---: | ---: |
| full domain (`_fig5v3`) | 2.90 | 0.92 | 37.0% |
| half domain, defective upstream filter | 3.74 | 1.01 | 68.8% |
| **half domain, fixed filter (`_fig5v4r`)** | **2.91** | **0.93** | 37.1% |
| paper | 2.99 | 0.86 | >60% |

![half-domain truss, mirrored](spinodal_pytopo3d/results/fig5d_truss_v4r_mirrored.png)

Two methodological conclusions:

1. **At this resolution, enforcing symmetry is result-neutral** (ratios match
   the full domain within ~1%): the full-domain optimizer already converges to
   essentially symmetric solutions, so `--symmetry half-y` is purely a 2x
   compute saver. The remaining gap to the paper (0.93 vs 0.86; 37% vs >60%
   high-density fraction) is therefore attributable to mesh resolution (16x
   coarser than the paper) and the single-columnar simplification, not to the
   missing symmetry constraint.
2. The middle row is a cautionary tale: the run with PyTopo3D's upstream
   `build_filter` on the `nely != nelz` half mesh (which silently drops 88.5%
   of the neighbor weights, see Verification history #4) shifted every
   number substantially -- including a 25% "improvement" of the solid baseline
   that was entirely a filter artifact. `f/f0` is highly sensitive to baseline
   convergence quality; always re-verify both numerator and denominator under
   the same, gated settings.

## Resolution sprint (half-domain + GPU)

Combining the validated half-domain symmetry (2x compute saving, see the
previous section) with the GPU solver allows a 1.5x finer mesh: half-domain
`108x18x36` (effective full `108x36x36`, 70k elements, ~230k DOFs), solved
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

At 1.5x finer resolution the variable-density truss lands within 0.7% of the
paper's headline ratio, and the bounds-seeking spinodal density distribution
(S4.3) is reproduced quantitatively. A GPU-CG conditioning note: the shell
case (uniform `Frac = 0.3`, ~12x stiffness contrast) converges much slower
per solve than the truss case (`Frac ~ 0.5-0.7`), so wall time is dominated
by the baseline + shell stages.

![shell v5](spinodal_pytopo3d/results/fig5a_shell_v5.png)

![truss v5](spinodal_pytopo3d/results/fig5d_truss_v5.png)

Stiff-axis (columnar local x3) orientation field, mirrored to the full
domain -- the separate orientation deliverable. Streamlines are tangent to
the optimized stiff axis, cf. paper Fig. 5b/5e:

![shell v5 streamlines](spinodal_pytopo3d/results/fig5b_shell_v5_streamlines.png)

![truss v5 streamlines](spinodal_pytopo3d/results/fig5e_truss_v5_streamlines.png)

Quantitative orientation distribution over solid elements: the stiff axis
lies in the bending plane (out-of-plane angle median 1.4 deg shell / 0.7 deg
truss, p90 < 9 deg), and the in-plane angle vs `x1` shows the shell hugging
shallow arcs (95% below 30 deg) while the truss develops a distinct
30-45 deg diagonal population (28%) along its bracing trajectories.

Print-ready STL: each case exports a watertight single-body STL of the
mirrored full geometry (decluttered marching cubes, ~8.8M triangles /
~440 MB at `--samples-per-cell 8`, too large for git -- regenerate locally):

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.render_spinodal `
    spinodal_pytopo3d/results/cantilever_truss_fig5v5fine.npz `
    --m 1.5 --samples-per-cell 8 --n-waves 120 --declutter --mirror-y --save-stl
```

## Paper-resolution run (324,000 elements, GPU)

The SI's exact computational mesh -- half-domain `180x30x60` (full
`180x60x60`, 0.8 mm elements, 324,000 half-domain elements, ~1.03M DOFs) --
is feasible on a laptop GPU with the warm-started CG solver and the
vectorized filter (`rmin = 5` elements, 142M filter nonzeros):

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.run_cantilever `
    --nelx 180 --nely 30 --nelz 60 --volfrac 0.05 --maxiter 550 `
    --case both --fig5 --tag _fig5v6paper --symmetry half-y --use-gpu
```

Wall time: truss ~1.6 h, solid baseline ~1.2 h, shell ~2 h (the shell's
`Frac = 0.3` 12x stiffness contrast dominates CG iteration counts).

**The headline ratio converges to the paper's value with mesh refinement:**

| effective resolution | truss f/f0 | deviation from paper |
| --- | ---: | ---: |
| 72x24x24 (v3) | 0.917 | +6.6% |
| 108x36x36 (v5) | 0.866 | +0.7% |
| **180x60x60 = paper (v6)** | **0.8587** | **-0.1%** |
| paper | 0.86 | -- |

![truss v6 paper resolution](spinodal_pytopo3d/results/fig5d_truss_v6paper_m15.png)

![truss v6 streamlines](spinodal_pytopo3d/results/fig5e_truss_v6paper_streamlines.png)

Two findings worth recording:

1. **Design-family bifurcation, performance equivalence.** At the paper's
   resolution our (legacy-schedule) optimizer lands in a *low-density spread*
   family (median `Frac = 0.53`, only 12% of solid at `Frac >= 0.65`,
   shell-like morphology) rather than the paper's *high-density discrete
   truss* family (>60% at `Frac >= 0.65`, Fig. 5d) -- yet hits the identical
   `f/f0 = 0.86`. The non-convex landscape supports distinct design families
   at the same objective level: reproducing the paper's *number* does not
   require reproducing its *morphology*, while the number itself is extremely
   sensitive to the physics bugs fixed above. The 108-mesh run (v5) does land
   in the paper's high-density family (61% at `Frac >= 0.65`).

   *Orientation seeding controls the family (ablation).* The opt-in
   `--init-orient-from-stress` (seed each element's columnar axis from the
   major principal-strain direction of one initial solve, instead of all
   angles = 0) halves the initial compliance (238 vs 479 at iteration 0) and
   **steers the paper-resolution run into the paper's high-density family**:
   median `Frac` jumps from 0.53 to 0.70 (the upper bound), `Frac >= 0.65`
   from 12% to 57%, and the morphology becomes visibly more discrete and
   member-like (below). This confirms the bifurcation is driven by the
   orientation initial guess. It is *not*, however, a free lunch: the
   high-density basin it reaches is a worse local optimum at this
   resolution+schedule (`f/f0 = 1.06` vs the unseeded `0.86`), so the
   unseeded low-density family remains our best ratio match. The paper's
   high-density family is reproducible *and* achieves `f/f0 < 1` for them,
   which our AL does not match within that family -- a residual
   optimizer-detail gap, not a physics gap.

   ![seeded high-density truss, paper resolution](spinodal_pytopo3d/results/fig5d_truss_v7seed.png)

   | paper-res truss (180x30x60) | f/f0 | median Frac | Frac>=0.65 |
   | --- | ---: | ---: | ---: |
   | unseeded (v6) | 0.86 | 0.53 | 12% |
   | `--init-orient-from-stress` (v7) | 1.06 | 0.70 | 57% |
   | paper | 0.86 | -- | >60% |

2. **Shell volume-constraint stall (both schedules, fine mesh only).** At
   this mesh the shell case under-uses its volume budget: after the early AL
   volume squeeze undershoots the target, the penalized (`p >= 2.5`)
   stiffness of new gray material leaves no usable gradient to recover
   volume within the move limits. The coarser v3/v5 shells used their full
   budget (e.g. `meanV = 0.0497` at v5, `f/f0 = 2.75`). An `--si-schedule`
   arm (the SI's own annealing: `xi0 = 0.1`, per-step early-advance
   tolerance 0.02, SI-consistent baseline `f0 = 79.58` vs legacy `81.84` --
   only 2.8% apart, so the baseline is schedule-robust) substantially
   mitigates but does not fully cure the stall:

   | shell @ 180x30x60 | volume used (of 5%) | f/f0 |
   | --- | ---: | ---: |
   | legacy schedule | 2.67% | 6.38 |
   | `--si-schedule` | 3.92% | 3.99 |
   | paper | -- | 2.99 |

   ![SI shell at paper resolution](spinodal_pytopo3d/results/fig5a_shell_v6si.png)

   The SI arm recovers the classic double-horn swept-shell morphology
   (Fig. 5a family). The shell at full paper resolution remains the one
   number we do not match: its volume-recovery dynamics are sensitive to AL
   implementation details that the SI under-specifies (Section S2.2), while
   the headline truss ratio is robust across schedules
   (legacy `f0`: 0.859; SI `f0`: 0.883; paper: 0.86).

Print-ready STL at the paper's physical pore scale (`gamma = 6 cm^-1` on
0.8 mm elements; 101 MB, 2.0M triangles, watertight single body, kept out
of git):

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.render_spinodal `
    spinodal_pytopo3d/results/cantilever_truss_fig5v6paper.npz `
    --gamma 6 --element-mm 0.8 --samples-per-cell 4 --n-waves 120 `
    --declutter --mirror-y --save-stl --no-png
```

## Connectivity & cleanliness

A practical concern for 3D printing is whether the optimized microstructure
breaks into many disconnected fragments. It does not. The clean `gamma=12` truss
render below shows continuous members with no floating debris:

![clean truss](spinodal_pytopo3d/results/truss64_g12.png)

This is by design: the supplementary information (Fig. S1) shows spinodal
microstructures start to disconnect below `rho ~ 0.25`, which is why the
optimization bounds the spinodal solid fraction to `rho in [0.3, 0.7]` -- the
lower bound guarantees connected microstructure everywhere.

3D connected-component labelling (`scipy.ndimage.label`, 26-connectivity) on the
thresholded voxel solid confirms a single dominant body in every case: the
largest component holds **> 99.9 %** of the material, and the handful of stray
voxels are sub-resolution surface specks, not structural fragments.

| structure | components | floater voxels removed | fraction |
| --- | ---: | ---: | ---: |
| truss (`spc = 16`) | 10 | 14 | 0.0 % |
| truss64 (`gamma = 12`) | 26 | 178 | 0.0 % |
| Fig. 5 shell | 2 | 7 | 0.0 % |
| Fig. 5 truss | 10 | 112 | 0.0 % |

The large "piece counts" seen at coarse sampling (e.g. ~1000 fragments at
`spc = 12`) are a marching-cubes artifact of undersampling the pore walls, not
real disconnected solid; they vanish at `spc >= 16`. The optional `--declutter`
flag runs keep-largest-component on the voxel solid so the exported STL is a
single, watertight body:

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.render_spinodal `
    spinodal_pytopo3d/results/cantilever_truss_64.npz --m 1.5 --declutter --save-stl truss.stl
```

## Optimizer, Physics & Post-Processing Upgrades

Beyond the original Fig. 5 reproduction, the core single-class codebase includes
the following verified engineering upgrades:

1. **Physics & symmetry fixes**:
   - `simp_baseline.py` now uses `isotropic_unit_KE` from `fea_element.py`
     (fixing the 35.84x compliance mismatch from mixing PyTopo3D's x-first
     `lk_H8` with y-first `build_edof`; gated by `_bar_check.py`).
   - `fast_filter.py` supports exact mirror-symmetric boundary filtering
     (`mirror_y0=True`, `mirror_x0=True`) for half-domain cantilevers and
     quarter-symmetry 3D MBB beams (`_filter_check.py`, `_sym_check.py`).
   - `run_cantilever.py` reports solid-masked (`rho_bar >= 0.5`) `Frac`
     statistics and Sigmund's grayness measure `M_nd` alongside legacy keys.
2. **Svanberg MMA, Coupled OC & Gimbal-Lock-Free `SO(3)`**:
   - `mma.py` implements Krister Svanberg's primal-dual interior-point
     `MMASolver` supporting arbitrary nonlinear inequality constraints and
     sign-indefinite sensitivities (`_mma_check.py`).
   - `spinodal_material.py` & `optimizer.py` add Lie-algebra exponential-map
     rotation updates `U_{k+1} = exp([dw]_x) U_k` (`RiemannianSO3Updater`,
     eliminating Euler gimbal lock at `beta = +-pi/2`; gated by `_so3_check.py`)
     plus unbiased isotropic principal-stress initialization
     (`SpinodalFEA.isotropic_principal_frame`).
   - `ALGradientUpdater` and `SIGradientUpdater` normalize constraint gradients
     (`scale_dg=True`) for mesh-size invariance, and `--optimizer {al,si,oc,mma}`
     selects the optimization scheme cleanly.
3. **3D MBB Beam & Upgraded Visualization/Manufacturing Pipeline**:
   - `run_mbb.py` adds a quarter-symmetry 3D MBB beam benchmark (`mirror_x0` +
     `mirror_y0`, line or point mid-span load, MMA+`SO(3)` default).
   - `render_spinodal.py` uses exact $C^1$ variance-normalized smoothstep GRF
     blending across cell boundaries, void-block skipping, exact `SO(3)`
     conjugate mirroring (`mirror_fields_y`, `mirror_fields_x`), and
     6-connectivity + boundary-closed `extract_largest()` decluttering.
   - `render_streamlines.py` uses nematic structure-tensor smoothing and
     vectorized bidirectional RK4 tracing (`--mirror-y`, `--mirror-x`).
   - `slice_print.py` supports `--mirror-y` and fast 1-bit Pillow PNG slicing;
     `export.py` supports `--mirror-y` and structured VTK ImageData (`--vti`).

## Continuous-Angle Data-Driven Spinodoid Pipeline

Inspired by Kumar et al. (*Nat. Commun.* 2020) and Zheng, Kumar & Kochmann
(*CMAME* 2021), the discrete 4-class spinodoid library is generalized into a
**continuous 4D material space** `(rho, theta1, theta2, theta3)` with
`rho in [0.3, 0.7]` and cone half-angles `theta_k in [0, 90] deg`
(`theta1 + theta2 + theta3 >= 30 deg`), unifying all four classic classes
(`isotropic=(90,90,90)`, `cubic=(30,30,30)`, `columnar=(30,30,0)`,
`lamellar=(0,30,0)`) and every smooth anisotropic hybrid between them.

### 1. Parametric Spinodoid Unit Cell Generator (`spinodoid_rve.py`)

Generates triply-periodic (3D IFFT on integer reciprocal-lattice shells,
`periodic=True`) or arbitrarily rotated (`(alpha, beta, gamma)`,
`periodic=False`) spinodoid RVEs, renders 3D isosurfaces via PyVista, exports
STL/PLY, and optionally computes live homogenized moduli:

```powershell
py -3.13 -m spinodal_pytopo3d.spinodoid_rve `
    --rho 0.45 --thetas 45 18 0 --angles 15 25 10 --homogenize --out cell.png
```

### 2. Verified 3D PBC Homogenization Solver (`homogenization.py`)

Computes the exact 6x6 homogenized elasticity tensor `C^H` in repository Voigt
order `[xx, yy, zz, yz, xz, xy]` on cubic `N^3` H8 voxel grids via two
mathematically identical solvers:

- `solver="direct"`: periodic-DOF sparse direct solve (`PyPardiso` / SciPy);
- `solver="fft_pcg"` (default): matrix-free 6-RHS PCG preconditioned by the
  exact discrete periodic homogeneous inverse `K_0^{-1}` in 3D real-FFT space
  (`scipy.fft.rfftn/irfftn`), with contiguous BLAS matvec and active-RHS column
  deflation.

Independently validated by `_homo_check.py` across 5 gates: uniform solid
(`1.17e-15`), `fft_pcg` vs `direct` (`2.97e-14`), exact 1D periodic laminate
(all 9 orthotropic constants `1.08e-15`), SPD + Voigt-Reuss/Hashin-Shtrikman
bounds, 90-degree voxel rotation permutation invariance (`5.55e-17`), and
cross-check of all 4 classic classes against `materials/coefficients_3d.mat`.

### 3. `N=32^3` Database & SPD `S3`-Equivariant Surrogate (`surrogate.py`)

Parallel multi-core PBC sampling on the ordered simplex
`0 <= theta1 <= theta2 <= theta3 <= 90` with 6x `S3` axis-permutation
augmentation and density-adaptive multi-realization averaging (`4` realizations
for `rho <= 0.42`, `2` for `rho > 0.42`, wavenumber `k = 5.5`), plus an
independent held-out test set:

- Prebuilt databases: `materials/spinodoid_db_n32.npz` (715 `S3`-augmented
  train + 24 unseen test @ `N=32^3`) and `materials/spinodoid_db_n24.npz`
  (730 train + 24 test @ `N=24^3`).
- Pure NumPy/SciPy 2-hidden-layer `tanh` MLP with a **Cholesky log-diagonal
  output head** (guarantees strict positive-definiteness `C^H > 0` everywhere),
  **exact `S3` Reynolds group averaging** (equivariance to `1.11e-16`), and
  **exact analytic 4D Jacobian** `dC^H / d(rho, theta1, theta2, theta3)`
  (gated vs FD to `2.34e-10` in `_surrogate_check.py`).
- Pretrained weights: `materials/spinodoid_surrogate.npz` (default = upgraded
  `N=32^3` `(40, 40)` model; `spinodoid_surrogate_n24.npz` and
  `spinodoid_surrogate_n32.npz` preserved for comparison).

Out-of-sample benchmark on the unseen `N=32^3` test set (`n = 24`):

| surrogate version | MLP hidden | test `R^2` | test rel. Frob err | low-density (`rho <= 0.45`) rel. Frob | `min_eig(C^H)` |
| --- | --- | ---: | ---: | ---: | ---: |
| `N=24^3` (2 realizations, `k=4.5`) | `(32, 32)` | `0.99509` | `5.37%` | `10.38%` | `0.01299` |
| **`N=32^3` (2–4 realizations, `k=5.5`)** | **`(40, 40)`** | **`0.99722`** | **`4.00%` (-25.5%)** | **`7.24%` (-30.3%)** | **`0.01779`** |

### 4. Continuous Multiscale TopOpt, Multi-Loadcase, STL & Slices (`continuous_fea.py`, `run_continuous_spinodoid.py`)

`ContinuousSpinodoidFEA` + `optimize_continuous` jointly optimize
`[z, Frac, theta1/90, theta2/90, theta3/90]` via Svanberg MMA (with closed-form
Euclidean projection onto `theta1 + theta2 + theta3 >= 30 deg` and spatial
`theta` filtering) and local frames `U_e in SO(3)` via `RiemannianSO3Updater`,
supporting both single-loadcase and multi-loadcase problems (single PyPardiso
factorization per iteration, automatic initial-energy load balancing).
`build_continuous_spinodoid_surface`, `export_continuous_stl`, and
`export_continuous_slices` embed spatially varying `(rho, theta1, theta2,
theta3, U)` into seamless $C^1$ variance-normalized 3D GRF meshes, binary STLs,
and 1-bit DLP/SLA print slices.

Verified 3D multiscale benchmarks (same surrogate, MMA+`SO(3)` & continuation):

| benchmark (effective full domain) | `volfrac` | Fixed Iso `f/f0` | Fixed Col `f/f0` | Fixed Lam `f/f0` | **Continuous `f/f0`** | vs Fixed Col | discovered morphology mix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 3D Cantilever (`36x16x16`, tip load) | `0.10` | `1.478` | `1.124` | `1.159` | **`1.093`** | `-2.75%` | `70.4% Col + 29.6% Lam` (columnar flanges + lamellar web) |
| 3D MBB Beam (`96x16x16`, line load, `N=32^3`) | `0.08` | `1.430` | `1.029` | `0.995` | **`0.980`** | `-4.80%` | `84.6% Col + 15.4% Lam` (columnar truss + lamellar gussets) |
| 3D Bending + Torsion (`32x12x12`, 2-RHS, `N=32^3`) | `0.14` | `1.219` | `0.957` | `0.877` | **`0.859`** | `-10.22%` | `91.0% Lam + 9.0% Col` (lamellar torsion box + columnar root) |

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

## Setup

From the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Optional GPU solve:

```powershell
.\.venv\Scripts\python.exe -m pip install cupy-cuda12x `
  nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cusparse-cu12 nvidia-cusolver-cu12 `
  nvidia-cuda-nvrtc-cu12 nvidia-nvjitlink-cu12 nvidia-cufft-cu12 nvidia-curand-cu12
```

Add `--use-gpu` to use warm-started CuPy CG + Jacobi. Assembly and
sensitivities still run on CPU; the reduced linear solve moves to GPU.

## Run

Default quick reproduction:

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.run_cantilever `
    --nelx 32 --nely 16 --nelz 16 --volfrac 0.05 --rmin 1.5 --maxiter 300 --case both
```

Fig. 5-aligned mode:

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.run_cantilever `
    --nelx 72 --nely 24 --nelz 24 --volfrac 0.05 --maxiter 550 `
    --case both --fig5 --tag _fig5
```

`--fig5` switches to the concentrated tip load, `R=0.4 cm` filter scaling,
`Emin=1e-4`, paper-style p-continuation, additive Heaviside beta continuation,
and the SI-style orientation staggered update schedule. Add `--si-schedule`
for the SI's exact AL update (Eq. S11/S12: unconditional `mu*=1.25` every 5
iterations, `tau=0.99^k` step decay, `xi0=0.1`, continuation `tol=0.02`); see
the verification-history note for measured convergence behavior vs the
default legacy updater.

The paper itself solves the cantilever on a half-width domain with 324,000
elements (SI S4.1: 180x30x60 at 0.8 mm, so R = 0.4 cm = 5 elements). The
corresponding configuration here is:

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.run_cantilever `
    --nelx 180 --nely 30 --nelz 60 --volfrac 0.05 --maxiter 1250 `
    --case truss --fig5 --si-schedule --symmetry half-y --tag _paper
```

(~1M DOF; needs a large-memory machine or `--use-gpu`. The full SI schedule
runs ~450 continuation + ~750 beta-ramp iterations.)

The SI also solves the cantilever on a half-width domain with a symmetry plane
parallel to `x1-x3`. This is available with:

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.run_cantilever `
    --nelx 72 --nely 12 --nelz 24 --volfrac 0.05 --maxiter 700 `
    --case truss --fig5 --tag _fig5_halfy_pad --symmetry half-y --load-pad-radius 2.0
```

Saved `.npz` files now also store run diagnostics: `load_info` (loaded node
coordinates and force components, e.g. `[[72, 12, 12, 2, -1]]` for a single
`-x3` force at `(x1=L, x2=center, x3=center)`), `fixed_dof_count`,
`passive_z`, `load_pad_radius`/`load_pad_frac`, and `symmetry`.

## Post-Processing

Standalone export:

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.export spinodal_pytopo3d/results/cantilever_truss_fig5v3.npz --vtk
```

Embedded microstructure render:

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.render_spinodal `
    spinodal_pytopo3d/results/cantilever_truss_fig5v3.npz --m 1.5 --samples-per-cell 8 --n-waves 120 `
    --declutter --presentation
```

For physical Fig. 5 pore wavelength, use `--gamma 6 --element-mm 2`; on the
current reduced mesh that looks much coarser and less continuous than the paper's
much finer optimization grid. For half-domain (`--symmetry half-y`) results,
add `--mirror-y` to `render_spinodal`/`render_streamlines` to mirror the saved
half-width fields (including the reflected stiff-axis orientation) into a
full-width presentation render.

Print-slice preview:

```powershell
.\.venv\Scripts\python.exe -m spinodal_pytopo3d.slice_print `
    spinodal_pytopo3d/results/cantilever_truss_fig5v3.npz --gamma 6 --element-mm 2 --sample 8
```

Manufacturing convention: `Frac` is the spinodal **solid** fraction. The GRF
level set therefore uses `phi <= sqrt(2)*erfinv(2*Frac-1)`, so thresholded
microstructure volume is approximately `Frac`.

## Modules

| file | role |
| --- | --- |
| `fea_element.py` | H8 B-matrix, isotropic `isotropic_unit_KE`, and anisotropic per-element stiffness |
| `spinodal_material.py` | `D^H(Frac)` polynomial, Voigt/Bond rotation, Lie-algebra `so(3)` / Rodrigues ops, principal-stress frames |
| `interpolation.py` | macro SIMP + Heaviside projection |
| `spinodal_fea.py` | single-class assembly, CPU/GPU solve, compliance, sensitivities, isotropic principal-frame seeding |
| `mma.py` | Svanberg primal-dual interior-point `MMASolver` for general multi-constraint optimization |
| `optimizer.py` | `ALGradientUpdater`, `SIGradientUpdater`, coupled `OC+SO(3)`, `MMA+SO(3)`, and `RiemannianSO3Updater` |
| `fast_filter.py` | vectorized density-filter builder with optional `mirror_y0` / `mirror_x0` symmetry |
| `simp_baseline.py` | standalone solid-isotropic SIMP/OC baseline (using exact y-first `isotropic_unit_KE`) |
| `run_cantilever.py` | single-class cantilever driver (`--optimizer {al,si,oc,mma}`, `--so3`, `--symmetry half-y`) |
| `run_mbb.py` | quarter/half/full 3D spinodal MBB beam driver (`MMA+SO(3)` default) |
| `spinodoid_rve.py` | parametric continuous-angle GRF spinodoid unit-cell generator (periodic IFFT & rotated) + 3D PyVista render |
| `homogenization.py` | 3D PBC asymptotic homogenization solver (`direct` PyPardiso & `rfftn`-preconditioned `fft_pcg`) |
| `surrogate.py` | checkpointed parallel 3D PBC database sampler (`S3` augmented) + strictly-SPD `S3`-equivariant neural surrogate |
| `continuous_fea.py` | continuous-`(rho, theta1, theta2, theta3, U)` single/multi-loadcase FEA, MMA+`SO(3)` optimizer, seamless continuous-`theta` GRF embedding, binary STL & 1-bit slice export |
| `run_continuous_spinodoid.py` | CLI driver for continuous-angle multiscale cantilever, 3D MBB, and multi-loadcase bending+torsion benchmarks |
| `render_spinodal.py` | seamless $C^1$ variance-normalized GRF microstructure rendering, `SO(3)` mirroring, decluttering & STL export |
| `render_streamlines.py` | nematic-smoothed bidirectional RK4 stiff-axis streamline rendering (`--mirror-y`, `--mirror-x`) |
| `slice_print.py` | layer-wise 1-bit binary slice generation (`--mirror-y`) |
| `export.py` | VTK / VTI / STL standalone export (`--mirror-y`) |
| `visualize.py` | quick matplotlib diagnostics for saved `.npz` fields |

Precomputed material assets in `materials/`:

| file | contents |
| --- | --- |
| `coefficients_3d.mat` | original 4-class spinodal polynomial coefficients (Senhora 2022) |
| `spinodoid_db_n32.npz` | `N=32^3` multi-realization (`k=5.5`) 3D PBC dataset (715 `S3` train + 24 unseen test) |
| `spinodoid_db_n24.npz` | `N=24^3` 3D PBC dataset (730 `S3` train + 24 unseen test) |
| `spinodoid_surrogate.npz` | default pretrained strictly-SPD `S3`-equivariant MLP (`N=32^3`, `(40, 40)`, test `R^2=0.9972`) |
| `spinodoid_surrogate_n32.npz` | explicit copy of the `N=32^3` `(40, 40)` surrogate weights |
| `spinodoid_surrogate_n24.npz` | snapshot of the earlier `N=24^3` `(32, 32)` surrogate weights for regression/ablation |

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

Validated checks include H8 stiffness agreement with PyTopo3D `lk_H8`, material
and rotation finite-difference checks, full FEA sensitivity finite differences,
the manufacturing level-set solid-fraction convention, the Eq. S4 columnar
wave-vector cone restriction, the mirror-symmetric density-filter builder
(bit-exact vs brute-force reference), half-domain symmetry equivalence,
gimbal-lock-free `so(3)` derivatives (`_so3_check`), Svanberg MMA benchmark &
multi-constraint KKT convergence (`_mma_check`), 5-gate 3D PBC homogenization
verification (`_homo_check`), SPD + exact `S3` equivariance + analytic 4D
Jacobian (`_surrogate_check`), and 5-gate continuous single/multi-loadcase
6-field FEA sensitivities + GRF density conservation (`_continuous_check`).
