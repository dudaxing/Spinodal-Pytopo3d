"""
Continuous-angle Spinodoid Unit Cell (RVE) generator & 3D isosurface viewer.

Implements the continuous three-angle cone parameterization of Kumar et al.
(Nat. Commun. 2020) and Zheng, Kumar & Kochmann (CMAME 2021), unifying the four
discrete classes of Senhora et al. (Adv. Mater. 2022) into a single continuous
design space:

    parameters = (rho, theta1, theta2, theta3, alpha, beta, gamma)

where:
  * rho in (0, 1)              : solid relative density (volume fraction),
  * (theta1, theta2, theta3)   : cone half-angles in degrees [0, 90] around the
                                 local +-e1, +-e2, +-e3 axes; wave vectors lie in
                                     |n . e1| > cos(theta1)  OR
                                     |n . e2| > cos(theta2)  OR
                                     |n . e3| > cos(theta3),
                                 with optional isotropic leakage (default 15%,
                                 Senhora 2022 S1.1) ensuring connectivity even at
                                 extreme lamellar/columnar angles and rho=0.3.
  * (alpha, beta, gamma)       : Euler orientation angles (radians), U = Rx(g)Ry(b)Rz(a).

Classic presets (degrees):
  * isotropic : (90, 90, 90)
  * cubic     : (30, 30, 30)
  * columnar  : (30, 30,  0)   (columns along local e3, matching CH_columnar_xy)
  * lamellar  : ( 0, 30,  0)   (lamellae perp to local e2, matching CH_lamelar_x;
                                 or (0, 0, 30) for lamellae perp to local e3)

Supports BOTH:
  * `periodic=True`  : strictly triply-periodic integer reciprocal-lattice GRF on
                       [0, 1)^3 for exact periodic-BC homogenization;
  * `periodic=False` : continuous-sphere wave-vector GRF with arbitrary 3D
                       orientation (alpha, beta, gamma) for unit-cell inspection.

CLI usage (render a 3D unit cell isosurface):
  py -3.13 -m spinodal_pytopo3d.spinodoid_rve --preset columnar --rho 0.45 \
      --alpha 0.0 --beta 0.5 --gamma 0.2 --out unit_cell.png
  py -3.13 -m spinodal_pytopo3d.spinodoid_rve --thetas 45 20 0 --rho 0.5 --out custom.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import scipy.special as special
from skimage import measure

from spinodal_pytopo3d import spinodal_material as sm

# Classic presets matching Kumar (2020) / Senhora (2022) & coefficients_3d.mat
SPINODOID_PRESETS = {
    "isotropic": (90.0, 90.0, 90.0),
    "cubic": (30.0, 30.0, 30.0),
    "columnar": (30.0, 30.0, 0.0),     # stiff axis local e3 (matches CH_columnar_xy)
    "lamellar": (0.0, 30.0, 0.0),      # soft normal local e2 (matches CH_lamelar_x)
    "lamellar_z": (0.0, 0.0, 30.0),    # soft normal local e3
    "lamellar_x": (30.0, 0.0, 0.0),    # soft normal local e1
}


def resolve_thetas(preset: Optional[str] = None,
                   thetas: Optional[Tuple[float, float, float]] = None) -> Tuple[float, float, float]:
    """Resolve (theta1, theta2, theta3) in degrees from preset name or explicit tuple."""
    if thetas is not None:
        t1, t2, t3 = (float(thetas[0]), float(thetas[1]), float(thetas[2]))
        return (
            float(np.clip(t1, 0.0, 90.0)),
            float(np.clip(t2, 0.0, 90.0)),
            float(np.clip(t3, 0.0, 90.0)),
        )
    key = (preset or "columnar").lower()
    if key not in SPINODOID_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'; choose from {list(SPINODOID_PRESETS)}")
    return SPINODOID_PRESETS[key]


def _in_cone_mask(unit_vecs: np.ndarray, theta1_deg: float, theta2_deg: float, theta3_deg: float) -> np.ndarray:
    """Boolean mask of unit vectors inside the union of cones around +-e1, +-e2, +-e3."""
    mask = np.zeros(unit_vecs.shape[0], dtype=bool)
    for axis, deg in enumerate((theta1_deg, theta2_deg, theta3_deg)):
        if deg <= 0.0:
            continue
        if deg >= 90.0 - 1e-9:
            return np.ones(unit_vecs.shape[0], dtype=bool)
        c = math.cos(math.radians(deg))
        mask |= (np.abs(unit_vecs[:, axis]) > c)
    return mask


def sample_continuous_wave_vectors(
    theta1_deg: float,
    theta2_deg: float,
    theta3_deg: float,
    n_waves: int = 200,
    seed: int = 0,
    leakage: float = 0.15,
) -> np.ndarray:
    """Sample `n_waves` unit wave vectors in the continuous cone union
    K(theta1, theta2, theta3) with `leakage` uniform-sphere share.

    If all three angles are 0, falls back to pure isotropic sampling so the
    sampler never enters an infinite rejection loop.
    """
    rng = np.random.default_rng(seed)
    all_zero = (theta1_deg <= 1e-6 and theta2_deg <= 1e-6 and theta3_deg <= 1e-6)
    c1 = math.cos(math.radians(theta1_deg)) if theta1_deg > 0 else 2.0
    c2 = math.cos(math.radians(theta2_deg)) if theta2_deg > 0 else 2.0
    c3 = math.cos(math.radians(theta3_deg)) if theta3_deg > 0 else 2.0
    full_sphere = all_zero or (max(theta1_deg, theta2_deg, theta3_deg) >= 90.0 - 1e-6)

    out = []
    # Vectorized rejection sampling in batches for speed even at small cone angles
    while len(out) < n_waves:
        need = n_waves - len(out)
        n_leak = int(rng.binomial(need, leakage)) if not full_sphere else need
        n_cone = need - n_leak
        if n_leak > 0:
            v = rng.normal(size=(n_leak, 3))
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            out.extend(v)
        if n_cone > 0:
            batch = max(512, 8 * n_cone)
            v = rng.normal(size=(batch, 3))
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            hit = (np.abs(v[:, 0]) > c1) | (np.abs(v[:, 1]) > c2) | (np.abs(v[:, 2]) > c3)
            accepted = v[hit]
            if accepted.shape[0] > 0:
                out.extend(accepted[:n_cone])
    return np.asarray(out[:n_waves], dtype=np.float64)


def _periodic_lattice_shell(k_center: float = 4.5, k_halfwidth: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Integer reciprocal lattice vectors m in Z^3 (half-space to avoid +-m duplicates)
    lying in spherical shell [k_center - k_halfwidth, k_center + k_halfwidth]."""
    kmax = int(math.ceil(k_center + k_halfwidth))
    r = np.arange(-kmax, kmax + 1, dtype=np.int32)
    mx, my, mz = np.meshgrid(r, r, r, indexing="ij")
    m = np.column_stack([mx.ravel(), my.ravel(), mz.ravel()])
    rad = np.linalg.norm(m, axis=1)
    in_shell = (rad >= max(1.0, k_center - k_halfwidth)) & (rad <= k_center + k_halfwidth)
    m = m[in_shell]
    # Keep canonical half-space (first nonzero coordinate > 0) so cos(2pi m.x + phi)
    # has independent modes without +-m redundancy.
    pos = (m[:, 0] > 0) | ((m[:, 0] == 0) & (m[:, 1] > 0)) | (
        (m[:, 0] == 0) & (m[:, 1] == 0) & (m[:, 2] > 0)
    )
    m = m[pos]
    u = m / np.linalg.norm(m, axis=1, keepdims=True)
    return m.astype(np.float64), u


def generate_spinodoid_rve(
    rho: float,
    theta1_deg: float,
    theta2_deg: float,
    theta3_deg: float,
    alpha: float = 0.0,
    beta: float = 0.0,
    gamma: float = 0.0,
    resolution: int = 32,
    wavenumber: float = 4.5,
    n_waves: int = 200,
    seed: int = 0,
    leakage: float = 0.15,
    periodic: bool = True,
    exact_density: bool = True,
    smooth_cone: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a 3D spinodoid unit cell on [0, 1)^3.

    Parameters
    ----------
    rho : float
        Target solid relative density in (0, 1).
    theta1_deg, theta2_deg, theta3_deg : float
        Cone half-angles in degrees [0, 90] controlling spinodoid morphology.
    alpha, beta, gamma : float
        Euler orientation angles (radians), U = Rx(gamma) Ry(beta) Rz(alpha).
        Note: for `periodic=True` (homogenization RVE), periodic integer wave
        vectors live in the local material frame; nonzero orientation rotates
        the effective tensor analytically via `N^T C^H N`. When `periodic=False`,
        wave vectors are rotated directly by U for arbitrary-angle visualization.
    resolution : int
        Number of voxels per axis (grid shape `(resolution, resolution, resolution)`).
    wavenumber : float
        Number of characteristic wavelengths per unit cell length (typical 4.0-6.0).
    n_waves : int
        Number of random waves (used when `periodic=False`).
    seed : int
        Random seed for wave vectors / phases.
    leakage : float
        Isotropic connectivity leakage fraction (0.15 per Senhora 2022 S1.1).
    periodic : bool
        If True, uses strictly triply-periodic integer reciprocal lattice waves
        so the voxel field satisfies exact PBC on [0, 1)^3.
    exact_density : bool
        If True, thresholds at `np.quantile(phi, rho)` so the discrete voxel
        solid fraction matches `rho` exactly; otherwise uses theoretical Gaussian
        cutoff `sqrt(2)*erfinv(2*rho - 1)`.

    Returns
    -------
    level_set : ndarray (N, N, N), float32
        Positive inside solid (`cutoff - phi`), zero at the spinodoid isosurface.
    solid : ndarray (N, N, N), bool
        Binary voxel occupancy (`level_set >= 0`).
    """
    rho = float(np.clip(rho, 1e-4, 1.0 - 1e-4))
    N = int(resolution)
    coords = (np.arange(N, dtype=np.float64) + 0.5) / N
    rng = np.random.default_rng(seed)

    if periodic:
        # Strictly triply-periodic GRF via 3D inverse real FFT (O(N^3 log N) — ultra fast!)
        # Build exact integer reciprocal lattice shell and assign cone + leakage amplitudes
        m_vecs, u_vecs = _periodic_lattice_shell(k_center=wavenumber, k_halfwidth=max(0.8, 0.25 * wavenumber))
        u_eval = u_vecs
        # If a nonzero rotation is requested with periodic=True, rotate test unit
        # vectors back to local frame (u_loc = U^T u_glob) to classify cones on
        # the periodic lattice! Exact for 90-deg rotations, approximate for oblique.
        if abs(alpha) > 1e-12 or abs(beta) > 1e-12 or abs(gamma) > 1e-12:
            U = sm.euler_to_rot3([alpha], [beta], [gamma])[0]
            u_eval = u_vecs @ U

        n_tot = len(u_vecs)
        if smooth_cone > 0.0:
            av = np.abs(u_eval)
            comp_prod = np.ones(n_tot, dtype=np.float64)
            for axis, deg in enumerate((theta1_deg, theta2_deg, theta3_deg)):
                if deg <= 0.25:
                    continue
                gate = min(deg / 5.0, 1.0)
                cos_t = math.cos(math.radians(min(deg, 90.0)))
                s = gate / (1.0 + np.exp(-np.clip((av[:, axis] - cos_t) / float(smooth_cone), -30.0, 30.0)))
                comp_prod *= (1.0 - s)
            ind = 1.0 - comp_prod
            s_ind = float(np.sum(ind))
            if s_ind < 1e-8:
                amp = np.ones(n_tot, dtype=np.float64)
            else:
                var_w = (leakage / n_tot) + (1.0 - leakage) * (ind / s_ind)
                amp = np.sqrt(var_w)
        else:
            in_cone = _in_cone_mask(u_eval, theta1_deg, theta2_deg, theta3_deg)
            n_in = int(in_cone.sum())
            # Weight each integer mode so total power fraction is (1-leakage) in-cone + leakage uniform
            # (smoothly reduces to uniform power when all modes are in-cone or n_in == 0).
            if n_in == 0 or n_in == n_tot:
                amp = np.ones(n_tot, dtype=np.float64)
            else:
                # Variance density: P(mode) = (1 - leakage)/n_in [if in_cone] + leakage/n_tot
                var_w = (leakage / n_tot) + np.where(in_cone, (1.0 - leakage) / n_in, 0.0)
                amp = np.sqrt(var_w)

        # Populate Hermitian-symmetric Fourier spectrum -> exact periodic sum of cosines!
        spec = np.zeros((N, N, N), dtype=np.complex128)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=n_tot)
        # Complex Gaussian/unit-amplitude random-phase mode
        coeffs = amp * np.exp(1j * phases)
        mi = m_vecs.astype(np.int32)
        ix = mi[:, 0] % N
        iy = mi[:, 1] % N
        iz = mi[:, 2] % N
        nix = (-mi[:, 0]) % N
        niy = (-mi[:, 1]) % N
        niz = (-mi[:, 2]) % N
        # Account for cell-center shift (+0.5/N) so grid aligns symmetrically
        shift = np.exp(1j * np.pi * (mi[:, 0] + mi[:, 1] + mi[:, 2]) / N)
        c_s = coeffs * shift
        np.add.at(spec, (ix, iy, iz), c_s)
        np.add.at(spec, (nix, niy, niz), np.conj(c_s))
        phi = np.fft.ifftn(spec).real
        # Standardize to exact zero mean, unit variance
        std = float(np.std(phi))
        phi = (phi - float(np.mean(phi))) / max(std, 1e-12)
    else:
        # Continuous-wave-vector GRF with exact arbitrary Euler rotation U = Rx(g)Ry(b)Rz(a)
        base = sample_continuous_wave_vectors(
            theta1_deg, theta2_deg, theta3_deg,
            n_waves=n_waves, seed=seed, leakage=leakage,
        )
        U = sm.euler_to_rot3([alpha], [beta], [gamma])[0]
        vecs = base @ U.T
        phases = rng.uniform(0.0, 2.0 * np.pi, size=n_waves)
        kappa = 2.0 * np.pi * wavenumber
        xx, yy, zz = np.meshgrid(coords, coords, coords, indexing="ij")
        pts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
        # Chunk over points to keep memory modest even at N=64
        phi_flat = np.empty(pts.shape[0], dtype=np.float64)
        scale = math.sqrt(2.0 / n_waves)
        chunk = 16384
        for s in range(0, pts.shape[0], chunk):
            ang = (pts[s:s + chunk] @ vecs.T) * kappa + phases[None, :]
            phi_flat[s:s + chunk] = np.cos(ang).sum(axis=1) * scale
        phi = phi_flat.reshape((N, N, N))

    if exact_density:
        cutoff = float(np.quantile(phi, rho))
    else:
        cutoff = float(math.sqrt(2.0) * special.erfinv(2.0 * rho - 1.0))

    level_set = (cutoff - phi).astype(np.float32)
    solid = level_set >= 0.0
    return level_set, solid


def rve_to_surface(level_set: np.ndarray, close_caps: bool = True):
    """Extract Marching-Cubes `(verts, faces)` on [0, 1]^3 without requiring PyVista."""
    N = level_set.shape[0]
    sp = 1.0 / N
    if close_caps:
        fld = np.pad(level_set, 1, mode="constant", constant_values=-1.0)
        offset = -0.5 * sp
    else:
        fld = level_set
        offset = 0.5 * sp
    verts, faces, _, _ = measure.marching_cubes(fld, level=0.0, spacing=(sp, sp, sp))
    verts = np.clip(verts + np.float32(offset), 0.0, 1.0)
    return verts.astype(np.float32), faces.astype(np.int64)


def rve_to_mesh(level_set: np.ndarray, close_caps: bool = True):
    """Extract a crisp 3D Marching-Cubes PolyData mesh of the unit cell on [0, 1]^3.

    When `close_caps=True`, pads the outer cube boundary with a negative layer
    so the sliced faces of the unit cell are capped cleanly as solid cross-sections
    (matching standard metamaterial unit-cell renderings in Kumar 2020 / Senhora 2022).
    """
    import pyvista as pv

    verts, faces = rve_to_surface(level_set, close_caps=close_caps)
    pvf = np.empty((faces.shape[0], 4), dtype=np.int64)
    pvf[:, 0] = 3
    pvf[:, 1:] = faces
    return pv.PolyData(verts, pvf.ravel())


def export_rve_mesh(level_set: np.ndarray, out_path: str | Path, cell_mm: float = 10.0) -> str:
    """Export the unit cell isosurface to binary STL or PLY via trimesh (no PyVista needed)."""
    import trimesh

    verts, faces = rve_to_surface(level_set, close_caps=True)
    mesh = trimesh.Trimesh(vertices=verts.astype(np.float64) * float(cell_mm),
                           faces=faces, process=True)
    trimesh.repair.fix_normals(mesh)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(p))
    return str(p)


def render_unit_cell(
    level_set: np.ndarray,
    out_png: str | Path,
    title: Optional[str] = None,
    color: str = "#4DB6AC",
    size: Tuple[int, int] = (900, 900),
    show_axes: bool = True,
):
    """Render a single spinodoid unit cell 3D isosurface to PNG via PyVista."""
    import pyvista as pv

    mesh = rve_to_mesh(level_set, close_caps=True)
    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=list(size))
    pl.set_background("white")
    pl.add_mesh(mesh, color=color, smooth_shading=True,
                specular=0.45, specular_power=28, ambient=0.32)
    pl.add_mesh(pv.Box(bounds=(0, 1, 0, 1, 0, 1)).extract_all_edges(),
                color="#333333", line_width=2.0)
    if show_axes:
        pl.add_axes(xlabel="x1", ylabel="x2", zlabel="x3", line_width=2.5)
    if title:
        pl.add_text(title, position="upper_left", font_size=13, color="black")
    try:
        pl.enable_eye_dome_lighting()
        pl.enable_anti_aliasing("ssaa")
    except Exception:
        pass
    pl.camera_position = [(2.15, -2.05, 1.65), (0.5, 0.5, 0.5), (0, 0, 1)]
    pl.reset_camera()
    pl.camera.zoom(1.15)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    pl.screenshot(str(out_png))
    pl.close()
    return str(out_png)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=list(SPINODOID_PRESETS), default=None,
                   help="named spinodoid class (overrides default; ignored if --thetas given)")
    p.add_argument("--thetas", type=float, nargs=3, default=None, metavar=("T1", "T2", "T3"),
                   help="continuous cone half-angles in degrees [0, 90]")
    p.add_argument("--rho", type=float, default=0.5, help="solid relative density in (0,1)")
    p.add_argument("--angles", type=float, nargs=3, default=None, metavar=("A_DEG", "B_DEG", "G_DEG"),
                   help="Euler rotation angles in degrees (alpha, beta, gamma); overrides --alpha/--beta/--gamma")
    p.add_argument("--alpha", type=float, default=0.0, help="Euler alpha (rad)")
    p.add_argument("--beta", type=float, default=0.0, help="Euler beta (rad)")
    p.add_argument("--gamma", type=float, default=0.0, help="Euler gamma (rad)")
    p.add_argument("--res", type=int, default=48, help="grid voxels per axis")
    p.add_argument("--wavenumber", type=float, default=4.5, help="waves per unit cell")
    p.add_argument("--leakage", type=float, default=0.15, help="isotropic connectivity leakage")
    p.add_argument("--non-periodic", action="store_true", help="use continuous-sphere wave vectors")
    p.add_argument("--homogenize", action="store_true",
                   help="compute 3D PBC homogenized elasticity tensor C^H and engineering moduli")
    p.add_argument("--homo-res", type=int, default=24,
                   help="RVE voxel resolution for --homogenize (default 24)")
    p.add_argument("--save-stl", action="store_true", help="export unit cell binary STL")
    p.add_argument("--save-ply", action="store_true", help="export unit cell PLY")
    p.add_argument("--cell-mm", type=float, default=10.0, help="physical cube size (mm) for STL/PLY")
    p.add_argument("--no-png", action="store_true", help="skip PyVista PNG rendering")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="spinodoid_unit_cell.png")
    args = p.parse_args()

    t1, t2, t3 = resolve_thetas(args.preset, args.thetas)
    if args.angles is not None:
        alpha, beta, gamma = (math.radians(float(a)) for a in args.angles)
    else:
        alpha, beta, gamma = args.alpha, args.beta, args.gamma

    periodic = not args.non_periodic
    if args.angles is not None and not args.homogenize and not args.non_periodic:
        # Nonzero continuous angles render most faithfully with continuous-sphere waves
        if any(abs(v) > 1e-9 for v in (alpha, beta, gamma)):
            periodic = False

    ls, solid = generate_spinodoid_rve(
        args.rho, t1, t2, t3, alpha, beta, gamma,
        resolution=args.res, wavenumber=args.wavenumber,
        seed=args.seed, leakage=args.leakage, periodic=periodic,
    )
    print(f"Generated RVE: actual_rho={solid.mean():.4f}, theta=({t1:.1f},{t2:.1f},{t3:.1f})deg, "
          f"angles=({math.degrees(alpha):.1f},{math.degrees(beta):.1f},{math.degrees(gamma):.1f})deg")

    if args.homogenize:
        from spinodal_pytopo3d.homogenization import engineering_constants, homogenize_rve
        # Homogenize in periodic local frame, then rotate analytically via Bond matrix N^T C^H N
        _, vox_pbc = generate_spinodoid_rve(
            args.rho, t1, t2, t3, 0.0, 0.0, 0.0,
            resolution=args.homo_res, wavenumber=args.wavenumber,
            seed=args.seed, leakage=args.leakage, periodic=True, exact_density=True,
        )
        CH_loc, info = homogenize_rve(vox_pbc, solver="fft_pcg", return_info=True)
        N, *_ = sm.rotation_voigt([alpha], [beta], [gamma])
        CH = N[0].T @ CH_loc @ N[0]
        ec = engineering_constants(CH)
        E_arr = [ec["E1"], ec["E2"], ec["E3"]]
        print(f"[homogenize] N={args.homo_res}^3 ({info['pcg_iters']} PCG iters, min_eig={info['min_eig']:.4f})")
        print(f"  E1={ec['E1']:.4f}  E2={ec['E2']:.4f}  E3={ec['E3']:.4f}  "
              f"(Emax/Emin={max(E_arr)/max(min(E_arr), 1e-12):.2f})")
        print(f"  G23={ec['G23']:.4f} G13={ec['G13']:.4f} G12={ec['G12']:.4f}  "
              f"nu12={ec['nu12']:.3f} nu13={ec['nu13']:.3f} nu23={ec['nu23']:.3f}")

    if args.save_stl:
        stl_p = export_rve_mesh(ls, Path(args.out).with_suffix(".stl"), cell_mm=args.cell_mm)
        print(f"saved {stl_p}")
    if args.save_ply:
        ply_p = export_rve_mesh(ls, Path(args.out).with_suffix(".ply"), cell_mm=args.cell_mm)
        print(f"saved {ply_p}")

    if not args.no_png:
        title = (f"rho={args.rho:.2f}, theta=({t1:.0f},{t2:.0f},{t3:.0f})deg, "
                 f"ang=({math.degrees(alpha):.0f},{math.degrees(beta):.0f},{math.degrees(gamma):.0f})deg")
        try:
            out = render_unit_cell(ls, args.out, title=title)
            print(f"saved {out}")
        except ModuleNotFoundError as exc:
            print(f"[render] skipped PNG ({exc}; pass --no-png or install pyvista)")


if __name__ == "__main__":
    main()
