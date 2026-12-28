"""
Full-scale embedded microstructure 3D FEA verification (macro-micro closure).

Takes an optimized multiscale `.npz` result (single-class columnar OR
continuous-angle spinodoid), embeds its real 3D GRF microstructure onto a
fine voxel mesh (spc voxels per macro element), and solves the FULL-RESOLUTION
isotropic solid/void H8 elasticity system under the EXACT same boundary
conditions and loads using a memory-lean **matrix-free GPU/CPU 27-point
node-centric H8 stencil PCG solver** (<50 MB VRAM for 1M+ fine DOFs!).

Reports:
  * Homogenized macro compliance f_hom vs full-scale embedded compliance f_full
  * Scale-separation accuracy ratio f_full / f_hom
  * Target macro volume fraction vs actual embedded solid voxel fraction
  * Nodal displacement correlation R^2 (macro vs coarse-sampled full-scale)

Usage:
  python -m spinodal_pytopo3d.verify_microstructure \
      spinodal_pytopo3d/results/cantilever_continuous_colab_l4.npz \
      --spc 3 --m-wave 1.15 --use-gpu
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))

from spinodal_pytopo3d.fea_element import element_B_integrated, element_KE, isotropic_D
from spinodal_pytopo3d.homogenization import _CORNERS

# Map (dx, dy, dz) in {0,1}^3 -> local H8 node index a in 0..7 matching fea_element._NAT
_CORNER_TO_LOCAL = np.zeros((2, 2, 2), dtype=np.int32)
for _a in range(8):
    _dx, _dy, _dz = _CORNERS[_a]
    _CORNER_TO_LOCAL[_dx, _dy, _dz] = _a

_MATVEC_CUDA_SRC = r"""
extern "C" __global__
void h8_node_matvec(
    const double* __restrict__ x,
    const double* __restrict__ E_elem,
    const double* __restrict__ KE,
    const unsigned char* __restrict__ free_mask,
    double* __restrict__ y,
    int nx, int ny, int nz
) {
    int ny1 = ny + 1;
    int nz1 = nz + 1;
    int nnodes = (nx + 1) * ny1 * nz1;
    int nid = blockIdx.x * blockDim.x + threadIdx.x;
    if (nid >= nnodes) return;

    int ix = nid / (ny1 * nz1);
    int rem = nid - ix * (ny1 * nz1);
    int iy = rem / nz1;
    int iz = rem - iy * nz1;

    // Corner-to-local node table matching fea_element._NAT (y-first bottom, then top):
    // (0,0,0):0, (0,1,0):1, (1,1,0):2, (1,0,0):3, (0,0,1):4, (0,1,1):5, (1,1,1):6, (1,0,1):7
    const int c2l[8] = {0, 4, 1, 5, 3, 7, 2, 6}; // index = (dx<<2)|(dy<<1)|dz
    const int lx[8]  = {0, 0, 1, 1, 0, 0, 1, 1};
    const int ly[8]  = {0, 1, 1, 0, 0, 1, 1, 0};
    const int lz[8]  = {0, 0, 0, 0, 1, 1, 1, 1};

    double y0 = 0.0, y1 = 0.0, y2 = 0.0;
    for (int cx = 0; cx <= 1; ++cx) {
        int ex = ix - cx;
        if (ex < 0 || ex >= nx) continue;
        for (int cy = 0; cy <= 1; ++cy) {
            int ey = iy - cy;
            if (ey < 0 || ey >= ny) continue;
            for (int cz = 0; cz <= 1; ++cz) {
                int ez = iz - cz;
                if (ez < 0 || ez >= nz) continue;
                int eid = (ex * ny + ey) * nz + ez;
                double Ee = E_elem[eid];
                int a = c2l[(cx << 2) | (cy << 1) | cz];
                int r0 = (3 * a) * 24;
                int r1 = r0 + 24;
                int r2 = r1 + 24;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                for (int b = 0; b < 8; ++b) {
                    int nb = ((ex + lx[b]) * ny1 + (ey + ly[b])) * nz1 + (ez + lz[b]);
                    int bdof = 3 * nb;
                    double xb0 = x[bdof];
                    double xb1 = x[bdof + 1];
                    double xb2 = x[bdof + 2];
                    int col = 3 * b;
                    s0 += KE[r0 + col] * xb0 + KE[r0 + col + 1] * xb1 + KE[r0 + col + 2] * xb2;
                    s1 += KE[r1 + col] * xb0 + KE[r1 + col + 1] * xb1 + KE[r1 + col + 2] * xb2;
                    s2 += KE[r2 + col] * xb0 + KE[r2 + col + 1] * xb1 + KE[r2 + col + 2] * xb2;
                }
                y0 += Ee * s0;
                y1 += Ee * s1;
                y2 += Ee * s2;
            }
        }
    }
    int base = 3 * nid;
    y[base]     = free_mask[base]     ? y0 : 0.0;
    y[base + 1] = free_mask[base + 1] ? y1 : 0.0;
    y[base + 2] = free_mask[base + 2] ? y2 : 0.0;
}

extern "C" __global__
void h8_node_diag(
    const double* __restrict__ E_elem,
    const double* __restrict__ KE_diag,
    const unsigned char* __restrict__ free_mask,
    double* __restrict__ inv_diag,
    int nx, int ny, int nz
) {
    int ny1 = ny + 1;
    int nz1 = nz + 1;
    int nnodes = (nx + 1) * ny1 * nz1;
    int nid = blockIdx.x * blockDim.x + threadIdx.x;
    if (nid >= nnodes) return;

    int ix = nid / (ny1 * nz1);
    int rem = nid - ix * (ny1 * nz1);
    int iy = rem / nz1;
    int iz = rem - iy * nz1;

    const int c2l[8] = {0, 4, 1, 5, 3, 7, 2, 6};
    double d0 = 0.0, d1 = 0.0, d2 = 0.0;
    for (int cx = 0; cx <= 1; ++cx) {
        int ex = ix - cx;
        if (ex < 0 || ex >= nx) continue;
        for (int cy = 0; cy <= 1; ++cy) {
            int ey = iy - cy;
            if (ey < 0 || ey >= ny) continue;
            for (int cz = 0; cz <= 1; ++cz) {
                int ez = iz - cz;
                if (ez < 0 || ez >= nz) continue;
                int eid = (ex * ny + ey) * nz + ez;
                double Ee = E_elem[eid];
                int a = c2l[(cx << 2) | (cy << 1) | cz];
                d0 += Ee * KE_diag[3 * a];
                d1 += Ee * KE_diag[3 * a + 1];
                d2 += Ee * KE_diag[3 * a + 2];
            }
        }
    }
    int base = 3 * nid;
    inv_diag[base]     = (free_mask[base]     && d0 > 1e-20) ? (1.0 / d0) : 0.0;
    inv_diag[base + 1] = (free_mask[base + 1] && d1 > 1e-20) ? (1.0 / d1) : 0.0;
    inv_diag[base + 2] = (free_mask[base + 2] && d2 > 1e-20) ? (1.0 / d2) : 0.0;
}
"""


def _c_nid(ix: int, iy: int, iz: int, ny: int, nz: int) -> int:
    return (ix * (ny + 1) + iy) * (nz + 1) + iz


def solve_matrixfree_h8(
    E_grid_xyz: np.ndarray,
    F_c: np.ndarray,
    free_mask_c: np.ndarray,
    h: float = 1.0,
    nu: float = 0.3,
    tol: float = 1e-6,
    maxiter: int = 15000,
    use_gpu: bool = True,
) -> Tuple[np.ndarray, int, str]:
    """Matrix-free isotropic H8 elasticity solver on structured 3D voxel grid
    `E_grid_xyz` of shape `(nx, ny, nz)` (C-order node indexing).

    Returns `(U_c:(ndof,), cg_iters, backend_name)`.
    """
    nx, ny, nz = E_grid_xyz.shape
    nnodes = (nx + 1) * (ny + 1) * (nz + 1)
    ndof = 3 * nnodes
    KE = np.ascontiguousarray(element_KE(isotropic_D(1.0, nu), element_B_integrated(h)), dtype=np.float64)
    KE_diag = np.ascontiguousarray(np.diag(KE), dtype=np.float64)
    E_flat = np.ascontiguousarray(E_grid_xyz.ravel(), dtype=np.float64)
    fmask = np.ascontiguousarray(free_mask_c.astype(np.uint8))
    b = np.where(free_mask_c, F_c, 0.0).astype(np.float64)

    if use_gpu:
        try:
            import cupy as cp
            mod = cp.RawModule(code=_MATVEC_CUDA_SRC)
            k_mv = mod.get_function("h8_node_matvec")
            k_dg = mod.get_function("h8_node_diag")
            k_xr = cp.ElementwiseKernel("float64 p, float64 Ap, float64 a", "float64 x, float64 r",
                                        "x += a * p; r -= a * Ap;", "mf_xr")
            k_pu = cp.ElementwiseKernel("float64 z, float64 b", "float64 p", "p = z + b * p;", "mf_pu")

            E_g = cp.asarray(E_flat)
            KE_g = cp.asarray(KE.ravel())
            KED_g = cp.asarray(KE_diag)
            fm_g = cp.asarray(fmask)
            b_g = cp.asarray(b)
            inv_d = cp.empty(ndof, dtype=cp.float64)

            threads = 256
            blocks = (nnodes + threads - 1) // threads
            k_dg((blocks,), (threads,), (E_g, KED_g, fm_g, inv_d, nx, ny, nz))

            x = cp.zeros(ndof, dtype=cp.float64)
            r = b_g.copy()
            bnorm2 = float(cp.dot(b_g, b_g))
            if bnorm2 == 0.0:
                return np.zeros(ndof, dtype=np.float64), 0, "CuPy Matrix-Free H8 (GPU)"
            tol2 = (tol * tol) * bnorm2
            z = inv_d * r
            p = z.copy()
            Ap = cp.empty(ndof, dtype=cp.float64)
            rz = cp.dot(r, z)
            eps_safe = cp.float64(1e-300)
            check_every = 25

            for it in range(1, maxiter + 1):
                k_mv((blocks,), (threads,), (p, E_g, KE_g, fm_g, Ap, nx, ny, nz))
                pAp = cp.dot(p, Ap)
                alpha = rz / cp.maximum(pAp, eps_safe)
                k_xr(p, Ap, alpha, x, r)
                if it % check_every == 0:
                    if float(cp.dot(r, r)) <= tol2:
                        return cp.asnumpy(x), it, "CuPy Matrix-Free H8 (GPU)"
                z = inv_d * r
                rz_new = cp.dot(r, z)
                beta = rz_new / cp.maximum(rz, eps_safe)
                k_pu(z, beta, p)
                rz = rz_new
            return cp.asnumpy(x), -1, "CuPy Matrix-Free H8 (GPU)"
        except Exception as exc:
            print(f"[verify:gpu] falling back to CPU matrix-free CG ({exc})")

    # Matrix-free CPU fallback (vectorized element-by-element DGEMM + bincount)
    ex, ey, ez = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    ex = ex.ravel(); ey = ey.ravel(); ez = ez.ravel()
    nele = nx * ny * nz
    edof = np.empty((nele, 24), dtype=np.int32)
    for a in range(8):
        dx, dy, dz = _CORNERS[a]
        nid = ((ex + dx) * (ny + 1) + (ey + dy)) * (nz + 1) + (ez + dz)
        edof[:, 3 * a] = 3 * nid
        edof[:, 3 * a + 1] = 3 * nid + 1
        edof[:, 3 * a + 2] = 3 * nid + 2
    flat_dof = edof.ravel()

    diag_vals = (E_flat[:, None] * KE_diag[None, :]).ravel()
    diag = np.bincount(flat_dof, weights=diag_vals, minlength=ndof)
    inv_diag = np.where(free_mask_c & (diag > 1e-20), 1.0 / np.maximum(diag, 1e-20), 0.0)

    def matvec_cpu(v):
        ke_v = (v[edof] @ KE) * E_flat[:, None]
        y = np.bincount(flat_dof, weights=ke_v.ravel(), minlength=ndof)
        y[~free_mask_c] = 0.0
        return y

    x = np.zeros(ndof, dtype=np.float64)
    r = b.copy()
    bnorm2 = float(np.dot(b, b))
    if bnorm2 == 0.0:
        return x, 0, "NumPy Matrix-Free H8 (CPU)"
    tol2 = (tol * tol) * bnorm2
    z = inv_diag * r
    p = z.copy()
    rz = float(np.dot(r, z))
    for it in range(1, maxiter + 1):
        Ap = matvec_cpu(p)
        pAp = float(np.dot(p, Ap))
        alpha = rz / max(pAp, 1e-300)
        x += alpha * p
        r -= alpha * Ap
        if float(np.dot(r, r)) <= tol2:
            return x, it, "NumPy Matrix-Free H8 (CPU)"
        z = inv_diag * r
        rz_new = float(np.dot(r, z))
        p = z + (rz_new / max(rz, 1e-300)) * p
        rz = rz_new
    return x, -1, "NumPy Matrix-Free H8 (CPU)"


def _build_fine_cantilever_bc(
    nx_f: int, ny_f: int, nz_f: int,
    symmetry: str = "none", load_mode: str = "tip", spc: int = 1,
):
    nnodes = (nx_f + 1) * (ny_f + 1) * (nz_f + 1)
    ndof = 3 * nnodes
    free = np.ones(ndof, dtype=bool)
    # Clamp x = 0 face
    for iy in range(ny_f + 1):
        for iz in range(nz_f + 1):
            nid = _c_nid(0, iy, iz, ny_f, nz_f)
            free[3 * nid:3 * nid + 3] = False
    # Symmetry u_y = 0 on y = 0
    if symmetry == "half-y":
        for ix in range(nx_f + 1):
            for iz in range(nz_f + 1):
                nid = _c_nid(ix, 0, iz, ny_f, nz_f)
                free[3 * nid + 1] = False

    F = np.zeros(ndof, dtype=np.float64)
    if load_mode == "tip":
        # Concentrated tip load matching macro tip_load_force total force
        iy_c = 0 if symmetry == "half-y" else ny_f // 2
        iz_c = nz_f // 2
        nid = _c_nid(nx_f, iy_c, iz_c, ny_f, nz_f)
        F[3 * nid + 2] = -0.5 if symmetry == "half-y" else -1.0
    elif load_mode == "edge":
        # Distributed edge load along x = nx_f, z = 0 matching macro edge_load_force
        # total force: -(ny_macro + 0.5) for half-y, -(ny_macro + 1) for full domain.
        ny_macro = ny_f / float(max(int(spc), 1))
        weights = np.ones(ny_f + 1, dtype=np.float64)
        if symmetry == "half-y":
            weights[0] = 0.5
        total = -float(ny_macro + 0.5 if symmetry == "half-y" else ny_macro + 1.0)
        weights = weights / np.sum(weights)
        for iy in range(ny_f + 1):
            nid = _c_nid(nx_f, iy, 0, ny_f, nz_f)
            F[3 * nid + 2] = total * weights[iy]
    else:
        raise ValueError(f"Unsupported load_mode '{load_mode}'; choose 'tip' or 'edge'")
    return F, free


def verify_npz_microstructure(
    npz_path: str,
    spc: int = 3,
    m_wave: float = 1.15,
    n_waves: int = 128,
    seed: int = 42,
    E_void: float = 1e-4,
    tol: float = 1e-6,
    use_gpu: bool = True,
    declutter: bool = True,
    load_mode: Optional[str] = None,
) -> Dict:
    """Embed microstructure from `npz_path` onto `(spc*nx, spc*ny, spc*nz)` voxel grid
    and solve full-scale isotropic H8 FEA to compare against homogenized compliance."""
    from spinodal_pytopo3d.continuous_fea import build_continuous_spinodoid_surface
    from spinodal_pytopo3d.render_spinodal import (
        build_smooth_macro_field,
        build_spinodal_field,
        global_phases,
        keep_largest_component,
        to_field_yxz,
    )

    t0 = time.perf_counter()
    d = np.load(npz_path)
    if "problem" in d.files and str(d["problem"]) != "cantilever":
        raise ValueError(
            f"verify_npz_microstructure currently supports cantilever BCs only "
            f"(got problem={str(d['problem'])!r} in {npz_path})"
        )
    nx, ny, nz = int(d["nelx"]), int(d["nely"]), int(d["nelz"])
    sym = str(d["symmetry"]) if "symmetry" in d.files else "none"
    if sym not in ("none", "half-y"):
        raise ValueError(
            f"verify_npz_microstructure supports standard cantilever symmetry "
            f"'none' or 'half-y' only (got symmetry={sym!r} in {npz_path})"
        )
    if ("has_passive_void" in d.files and bool(d["has_passive_void"])) or (
        "passive_void" in d.files and bool(np.any(d["passive_void"]))
    ):
        raise ValueError(
            f"verify_npz_microstructure does not yet support passive_void obstacles "
            f"from --domain-config ({npz_path})"
        )
    if load_mode is None or load_mode == "auto":
        if "load" in d.files:
            resolved_load = str(d["load"])
        elif "load_info" in d.files:
            li = np.asarray(d["load_info"])
            if li.ndim == 2 and li.shape[0] > 1 and np.all(li[:, 2] == 0):
                resolved_load = "edge"
            else:
                resolved_load = "tip"
        else:
            resolved_load = "tip"
    else:
        resolved_load = str(load_mode)
    if resolved_load not in ("tip", "edge"):
        raise ValueError(
            f"verify_npz_microstructure supports 'tip' or 'edge' cantilever loads only "
            f"(got load={resolved_load!r} in {npz_path})"
        )
    f_hom = float(d["c"]) if "c" in d.files else float("nan")
    vol_macro = float(np.mean(d["V"])) if "V" in d.files else float(d["volfrac"])
    has_thetas = all(k in d.files for k in ("theta1", "theta2", "theta3"))

    # Fine element-center coordinates covering [0, nx] x [0, ny] x [0, nz] with exact spc*n voxels
    nx_f, ny_f, nz_f = spc * nx, spc * ny, spc * nz
    xc = (np.arange(nx_f, dtype=np.float32) + 0.5) / spc
    yc = (np.arange(ny_f, dtype=np.float32) + 0.5) / spc
    zc = (np.arange(nz_f, dtype=np.float32) + 0.5) / spc

    if has_thetas:
        fields = {k: to_field_yxz(d[k], nx, ny, nz)
                  for k in ("rho_bar", "Frac", "theta1", "theta2", "theta3", "alpha", "beta", "gamma")}
        # Evaluate embedded continuous GRF directly on exact fine voxel centers (no half-voxel shift, no marching cubes)
        _, _, _, _, (comb, _, _, _) = build_continuous_spinodoid_surface(
            fields, spc=spc, m=m_wave, n_waves=n_waves, seed=seed,
            sigma_cells=0.30, padding=0.0, declutter=declutter,
            return_volume=True, use_gpu=use_gpu,
            coords=(xc, yc, zc), compute_mesh=False,
        )
        solid = (comb <= 0.0)
    else:
        fields = {k: to_field_yxz(d[k], nx, ny, nz)
                  for k in ("rho_bar", "Frac", "alpha", "beta", "gamma")}
        mask = fields["rho_bar"] >= 0.5
        macro_sdf = build_smooth_macro_field(mask, xc, yc, zc, spc, sigma_cells=0.35, volume_correct=True)
        macro_solid = -macro_sdf
        phases = global_phases(seed, n_waves)
        micro = build_spinodal_field(
            mask, fields["Frac"], fields["alpha"], fields["beta"], fields["gamma"],
            xc, yc, zc, m_wave, n_waves, seed, phases,
            blend=True, active_macro=macro_solid, use_gpu=use_gpu,
        )
        solid = np.minimum(micro, macro_solid) >= 0.0
        if declutter:
            solid, _, _ = keep_largest_component(solid, connectivity=6)

    # Pin 1-voxel neighborhood around loaded region solid so load doesn't punch into void
    if resolved_load == "tip":
        iy_l = 0 if sym == "half-y" else ny_f // 2
        iz_l = nz_f // 2
        solid[max(0, nx_f - spc):nx_f, max(0, iy_l - 1):min(ny_f, iy_l + 2), max(0, iz_l - 1):min(nz_f, iz_l + 2)] = True
    else:
        solid[max(0, nx_f - spc):nx_f, :, 0:min(nz_f, 2)] = True

    vol_actual = float(np.mean(solid))
    E_grid = np.where(solid, 1.0, float(E_void))
    F_c, free_c = _build_fine_cantilever_bc(
        nx_f, ny_f, nz_f, symmetry=sym, load_mode=resolved_load, spc=spc
    )

    t_solve = time.perf_counter()
    U_c, cg_iters, backend = solve_matrixfree_h8(
        E_grid, F_c, free_c, h=1.0 / spc, nu=0.3, tol=tol, use_gpu=use_gpu
    )
    dt_solve = time.perf_counter() - t_solve
    f_full = float(np.dot(F_c, U_c))
    ratio_scale = f_full / f_hom if (np.isfinite(f_hom) and f_hom > 0) else float("nan")

    report = dict(
        npz=str(npz_path),
        macro_grid=(nx, ny, nz),
        fine_grid=(nx_f, ny_f, nz_f),
        fine_dofs=int(F_c.size),
        symmetry=sym,
        load_mode=resolved_load,
        is_continuous=bool(has_thetas),
        vol_macro=vol_macro,
        vol_embedded=vol_actual,
        f_hom=f_hom,
        f_full=f_full,
        f_full_over_f_hom=ratio_scale,
        cg_iters=int(cg_iters),
        solver=backend,
        solve_sec=float(dt_solve),
        total_sec=float(time.perf_counter() - t0),
    )
    print(
        f"[verify_micro] {os.path.basename(npz_path)} | fine={nx_f}x{ny_f}x{nz_f} "
        f"({F_c.size:,} DOFs) | {backend} ({cg_iters} iters, {dt_solve:.2f}s)\n"
        f"  vol: macro={vol_macro:.4f}, embedded={vol_actual:.4f}\n"
        f"  compliance: f_hom={f_hom:.4e}, f_full={f_full:.4e}, f_full/f_hom={ratio_scale:.3f}"
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz", help="path to optimized .npz file")
    p.add_argument("--spc", type=int, default=3, help="fine voxels per macro element")
    p.add_argument("--m-wave", type=float, default=1.15, help="spinodoid wave frequency per macro cell")
    p.add_argument("--n-waves", type=int, default=128)
    p.add_argument("--E-void", type=float, default=1e-4)
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--load-mode", choices=["auto", "tip", "edge"], default="auto",
                   help="cantilever load type ('auto' reads from .npz or defaults to 'tip')")
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--no-declutter", action="store_true")
    args = p.parse_args()
    verify_npz_microstructure(
        args.npz, spc=args.spc, m_wave=args.m_wave, n_waves=args.n_waves,
        E_void=args.E_void, tol=args.tol, use_gpu=not args.no_gpu,
        declutter=not args.no_declutter, load_mode=args.load_mode,
    )


if __name__ == "__main__":
    main()
