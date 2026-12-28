"""
Embed and render the columnar spinodal microstructure for an optimized cantilever
(reproducing Senhora 2022 Fig. 5a/d-style renderings), adapted from the repo's
`render_cloaking_smooth_spinodal.py` to consume this package's .npz results.

Pipeline:
  1. macro envelope  : rho_bar >= thresh -> signed-distance field -> smoothed level set
  2. micro embedding : per coarse cell, columnar GRF with LOCAL density (Frac) and
                       LOCAL orientation R(alpha,beta,gamma); solid where phi <= cutoff
  3. intersection -> marching cubes -> PyVista render (teal), PNG (+ optional PLY)

Key vs the cloak script:
  * reads .npz, takes nelx/nely/nelz from the file (element order already matches),
  * macro mask uses rho_bar (macro presence), not V=rho_bar*Frac (which is <=0.7),
  * COLUMNAR AXIS = local z (this package's stiff axis is U[:,2], D33 stiffest),
    so wave vectors are sampled near the x-y plane (columns run along z).

Usage (from project root, after `pip install pyvista`):
  python -m spinodal_pytopo3d.render_spinodal spinodal_pytopo3d/results/cantilever_truss.npz \
      --samples-per-cell 8 --m 5 --n-waves 64
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import scipy.special as special
from skimage import measure


# ---------------------------------------------------------------- field loading
def to_field_yxz(values, nx, ny, nz):
    """Flat element order (e=iy+ix*ny+iz*nx*ny) -> (y,x,z) array."""
    field = np.empty((ny, nx, nz), dtype=np.float32)
    v = np.asarray(values, dtype=np.float32).ravel()
    for iz in range(nz):
        for ix in range(nx):
            start = iz * nx * ny + ix * ny
            field[:, ix, iz] = v[start:start + ny]
    return field


def load_npz_fields(npz_path):
    d = np.load(npz_path)
    nx, ny, nz = int(d["nelx"]), int(d["nely"]), int(d["nelz"])
    fields = {k: to_field_yxz(d[k], nx, ny, nz)
              for k in ("rho_bar", "Frac", "alpha", "beta", "gamma")}
    return fields, nx, ny, nz, d


def _angles_from_axis(axis):
    """Euler angles with U[:,2] aligned to `axis` for columnar rendering."""
    axis = np.asarray(axis, dtype=np.float32)
    n = np.linalg.norm(axis, axis=-1, keepdims=True)
    n[n < 1e-8] = 1.0
    v = axis / n
    beta = np.arcsin(np.clip(v[..., 0], -1.0, 1.0)).astype(np.float32)
    gamma = np.arctan2(-v[..., 1], v[..., 2]).astype(np.float32)
    alpha = np.zeros_like(beta, dtype=np.float32)
    return alpha, beta, gamma


def mirror_fields_y(fields):
    """Mirror a half-y result into a full-width field for presentation.

    Scalars are mirrored directly. For orientations, applies the exact SO(3)
    conjugate reflection R_mirror = S_y @ R @ S_y (S_y = diag(1, -1, 1),
    det = +1) so not only the columnar stiff axis e3 but also the tetragonal
    x1/x2 wave-vector cones are exactly mirror-symmetric across y=0.
    """
    from spinodal_pytopo3d import spinodal_material as sm

    out = {}
    for key in ("rho_bar", "Frac"):
        out[key] = np.concatenate([fields[key][::-1, :, :], fields[key]], axis=0)

    ny, nx, nz = fields["alpha"].shape
    flat = [fields[k].ravel(order="F") for k in ("alpha", "beta", "gamma")]
    R = sm.euler_to_rot3(*flat).reshape((ny, nx, nz, 3, 3), order="F")
    Sy = np.diag([1.0, -1.0, 1.0])
    R_mir = np.einsum("ij,yxzjk,kl->yxzil", Sy, R[::-1, :, :, :, :], Sy)
    ma, mb, mg = sm.rot3_to_euler(R_mir.reshape((-1, 3, 3), order="F"))
    ma = ma.reshape((ny, nx, nz), order="F").astype(np.float32)
    mb = mb.reshape((ny, nx, nz), order="F").astype(np.float32)
    mg = mg.reshape((ny, nx, nz), order="F").astype(np.float32)
    out["alpha"] = np.concatenate([ma, fields["alpha"]], axis=0)
    out["beta"] = np.concatenate([mb, fields["beta"]], axis=0)
    out["gamma"] = np.concatenate([mg, fields["gamma"]], axis=0)
    return out


def mirror_fields_x(fields):
    """Mirror a half-x result across x=0 into a full-span field (e.g. 3D MBB beam).

    Applies exact SO(3) conjugate reflection R_mirror = S_x @ R @ S_x
    (S_x = diag(-1, 1, 1), det = +1) along axis 1 of (y, x, z) arrays.
    """
    from spinodal_pytopo3d import spinodal_material as sm

    out = {}
    for key in ("rho_bar", "Frac"):
        out[key] = np.concatenate([fields[key][:, ::-1, :], fields[key]], axis=1)

    ny, nx, nz = fields["alpha"].shape
    flat = [fields[k].ravel(order="F") for k in ("alpha", "beta", "gamma")]
    R = sm.euler_to_rot3(*flat).reshape((ny, nx, nz, 3, 3), order="F")
    Sx = np.diag([-1.0, 1.0, 1.0])
    R_mir = np.einsum("ij,yxzjk,kl->yxzil", Sx, R[:, ::-1, :, :, :], Sx)
    ma, mb, mg = sm.rot3_to_euler(R_mir.reshape((-1, 3, 3), order="F"))
    ma = ma.reshape((ny, nx, nz), order="F").astype(np.float32)
    mb = mb.reshape((ny, nx, nz), order="F").astype(np.float32)
    mg = mg.reshape((ny, nx, nz), order="F").astype(np.float32)
    out["alpha"] = np.concatenate([ma, fields["alpha"]], axis=1)
    out["beta"] = np.concatenate([mb, fields["beta"]], axis=1)
    out["gamma"] = np.concatenate([mg, fields["gamma"]], axis=1)
    return out


# ---------------------------------------------------------------- rotations
def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def rotation(alpha, beta, gamma):
    return _rx(gamma) @ _ry(beta) @ _rz(alpha)   # U = Rx(g)Ry(b)Rz(a), matches FEA


def sample_columnar_wave_vectors_z(count, seed, cone_deg=30.0, leakage=0.15):
    """Columnar wave vectors per paper Eq. (S4): theta1 = theta2 = cone_deg, theta3 = 0.

    Restricted vectors fall in the union of cones of half-angle `cone_deg`
    around the +-x1 and +-x2 axes (|v.e1| > cos(theta) or |v.e2| > cos(theta));
    the structure is then invariant along x3 (columns || z, stiff axis x3),
    consistent with the homogenized CH_columnar_xy data used in optimization.
    Per SI S1.1 a fraction `leakage` (paper: 15%) is left unrestricted on the
    unit sphere to preserve microstructure connectivity.

    NOTE: an earlier version sampled the whole equatorial band
    |v.e3| < sin(cone_deg) -- a superset of the Eq. S4 cones that yields a
    transversely-isotropic (not columnar_xy) microstructure, inconsistent
    with the homogenization data.
    """
    rng = np.random.default_rng(seed)
    cos_t = math.cos(math.radians(cone_deg))
    out = []
    while len(out) < count:
        # Decide the sample's category FIRST (15% unrestricted / 85% in-cone),
        # then rejection-sample within it. Using leakage as an acceptance
        # shortcut instead would skew the split toward the uniform share
        # (in-cone fraction 0.268/0.378 ~ 71% rather than the intended ~89%).
        is_leak = rng.random() < leakage
        while True:
            v = rng.normal(size=3).astype(np.float32)
            n = np.linalg.norm(v)
            if n == 0:
                continue
            v /= n
            if is_leak or (abs(v[0]) > cos_t) or (abs(v[1]) > cos_t):
                out.append(v)
                break
    return np.stack(out, axis=0)


def phases_for_cell(seed, iy, ix, iz, count):
    cs = (seed + 73856093 * (ix + 1) + 19349663 * (iy + 1) + 83492791 * (iz + 1)) & 0xFFFFFFFF
    return np.random.default_rng(cs).uniform(0, 2 * np.pi, count).astype(np.float32)


def global_phases(seed, n_waves):
    """One shared phase set for the whole domain (paper Eq S31). Combined with
    GLOBAL coordinates this yields a seamless field -- per-cell random phases
    (phases_for_cell) instead produce a seam at every cell boundary."""
    return np.random.default_rng(seed + 1).uniform(0, 2 * np.pi, n_waves).astype(np.float32)


def m_from_gamma(gamma_per_cm, element_mm):
    """Pore frequency m (element units) from physical wavenumber gamma (cm^-1):
    physical wavelength = 2*pi/gamma; m = element_size / wavelength."""
    return gamma_per_cm * (element_mm / 10.0) / (2.0 * np.pi)


# ---------------------------------------------------------------- grids
def make_axis_coords(length_cells, spc, padding):
    spacing = 1.0 / spc
    start, stop = -padding, length_cells + padding
    count = int(round((stop - start) / spacing)) + 1
    return (start + spacing * np.arange(count, dtype=np.float32)).astype(np.float32)


def owner_indices(coords, n):
    return np.clip(np.floor(coords).astype(np.int32), 0, n - 1)


def owner_ranges(owners, n):
    out = []
    for i in range(n):
        hit = np.flatnonzero(owners == i)
        out.append(slice(int(hit[0]), int(hit[-1]) + 1) if hit.size else slice(0, 0))
    return out


# ---------------------------------------------------------------- macro envelope
def build_smooth_macro_field(mask, xc, yc, zc, spc, sigma_cells, volume_correct):
    """Smoothed macro signed-distance field, negative inside the macro body."""
    ny, nx, nz = mask.shape
    ixo, iyo, izo = owner_indices(xc, nx), owner_indices(yc, ny), owner_indices(zc, nz)
    inside = ((xc[:, None, None] >= 0) & (xc[:, None, None] <= nx)
              & (yc[None, :, None] >= 0) & (yc[None, :, None] <= ny)
              & (zc[None, None, :] >= 0) & (zc[None, None, :] <= nz))
    occ = mask[iyo[None, :, None], ixo[:, None, None], izo[None, None, :]] & inside
    spacing = 1.0 / spc
    sdf = (ndi.distance_transform_edt(~occ, sampling=(spacing,) * 3)
           - ndi.distance_transform_edt(occ, sampling=(spacing,) * 3)).astype(np.float32)
    sig = max(0.0, sigma_cells * spc)
    if sig > 0:
        sdf = ndi.gaussian_filter(sdf, sigma=sig, mode="nearest").astype(np.float32)
    if volume_correct:
        tgt = int(occ.sum())
        if 0 < tgt < sdf.size:
            sdf -= np.float32(np.partition(sdf.ravel(), tgt - 1)[tgt - 1])
    return sdf


def nearest_material_index_map(mask):
    if not mask.any():
        raise ValueError("No material cells with current threshold.")
    _, idx = ndi.distance_transform_edt(~mask, return_indices=True)
    return idx.astype(np.int16)


# ---------------------------------------------------------------- micro embedding
def _smoothstep(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


def _dual_owners_and_ranges(coords: np.ndarray, n: int):
    """Group fine coordinates by lower coarse-cell center index floor(x - 0.5)."""
    owners = np.clip(np.floor(coords - 0.5).astype(np.int32), 0, n - 1)
    return owners, owner_ranges(owners, n)


def _eval_blended_grf(pts: np.ndarray, corner_entries, base: np.ndarray,
                      kappa: np.float32, cos_p: np.ndarray, sin_p: np.ndarray,
                      phases: np.ndarray, n_waves: int,
                      frac, alpha, beta, gamma) -> np.ndarray:
    """Evaluate exact variance-normalized smoothstep-blended GRF at `pts`.

    `corner_entries` is a dict mapping unique coarse-cell keys (py, px, pz) ->
    1D weight array w_k (len == len(pts)) with sum_k w_k == 1.

    For K == 1 (uniform region / single owner), reduces bit-exact to the single
    GRF formula. For K >= 2, computes the exact phase-averaged variance
        sigma^2(x) = (1/N_w) sum_i (C_i(x)^2 + S_i(x)^2)
    so phi(x) = phi_raw(x) / sigma(x) stays strictly N(0, 1) everywhere with
    C^1 continuity across cell boundaries and zero amplitude collapse even at
    large |x| * |Delta R|.
    """
    n_pts = pts.shape[0]
    scale = np.float32(np.sqrt(2.0 / n_waves))
    if len(corner_entries) == 1:
        (py, px, pz), _ = next(iter(corner_entries.items()))
        fr = float(np.clip(frac[py, px, pz], 1e-5, 1.0 - 1e-5))
        cut = np.float32(np.sqrt(2.0) * special.erfinv(2.0 * fr - 1.0))
        R = rotation(float(alpha[py, px, pz]), float(beta[py, px, pz]),
                     float(gamma[py, px, pz]))
        vecs = base @ R.T
        ang = pts @ vecs.T
        ang *= kappa
        ang += phases[None, :]
        np.cos(ang, out=ang)
        phi = ang.sum(axis=1).astype(np.float32) * scale
        return cut - phi

    C = np.zeros((n_pts, n_waves), dtype=np.float32)
    S = np.zeros((n_pts, n_waves), dtype=np.float32)
    fr_pts = np.zeros(n_pts, dtype=np.float32)
    for (py, px, pz), w_k in corner_entries.items():
        fr_pts += w_k * np.float32(frac[py, px, pz])
        R = rotation(float(alpha[py, px, pz]), float(beta[py, px, pz]),
                     float(gamma[py, px, pz]))
        vecs = base @ R.T
        theta = (pts @ vecs.T) * kappa
        w2 = w_k[:, None]
        C += w2 * np.cos(theta)
        S += w2 * np.sin(theta)

    phi_raw = (C @ cos_p - S @ sin_p) * scale
    var = np.mean(C * C + S * S, axis=1)
    phi = phi_raw / np.sqrt(np.maximum(var, np.float32(1e-6)))
    fr_pts = np.clip(fr_pts, 1e-5, 1.0 - 1e-5)
    cut_pts = (np.sqrt(2.0) * special.erfinv(2.0 * fr_pts - 1.0)).astype(np.float32)
    return cut_pts - phi


def build_spinodal_field(mask, frac, alpha, beta, gamma, xc, yc, zc, m, n_waves, seed,
                         phases=None, blend: bool = True, active_macro=None, use_gpu: bool = False):
    """Return a positive-inside microstructure level set (cutoff - phi).

    The paper's density rho is solid volume fraction: solid is
    phi <= sqrt(2)*erfinv(2*rho-1).

    Improvements:
      * `active_macro`: optional macro_solid field (>0 inside macro body). Any
        cell whose 1-voxel-padded bounding box is strictly outside (`< 0`) is
        skipped (set to -1.0), giving a ~6-10x speedup with bit-exact identical
        marching-cubes isosurfaces.
      * `blend=True` (default): C^1 smoothstep blending across dual-cell corners
        with exact analytic phase-variance normalization, eliminating cell-face
        phase seams from spatially varying rotations while preserving exact
        N(0,1) statistics (and exact solid fraction) everywhere.
    """
    ny, nx, nz = mask.shape
    nearest = nearest_material_index_map(mask)
    base = sample_columnar_wave_vectors_z(n_waves, seed)
    if phases is None:
        phases = global_phases(seed, n_waves)
    kappa = np.float32(2 * np.pi * m)
    nx_v, ny_v, nz_v = len(xc), len(yc), len(zc)
    micro = np.full((nx_v, ny_v, nz_v), np.float32(-1.0), dtype=np.float32)

    if use_gpu and blend:
        try:
            import cupy as cp
            if active_macro is not None:
                band = ndi.binary_dilation(active_macro >= 0.0, iterations=1)
            else:
                band = np.ones((nx_v, ny_v, nz_v), dtype=bool)
            act_i, act_j, act_k = np.nonzero(band)
            if act_i.size > 0:
                px_a = xc[act_i]; py_a = yc[act_j]; pz_a = zc[act_k]
                dx0 = np.clip(np.floor(px_a - 0.5).astype(np.int32), 0, nx - 1)
                dy0 = np.clip(np.floor(py_a - 0.5).astype(np.int32), 0, ny - 1)
                dz0 = np.clip(np.floor(pz_a - 0.5).astype(np.int32), 0, nz - 1)
                dx1 = np.minimum(dx0 + 1, nx - 1)
                dy1 = np.minimum(dy0 + 1, ny - 1)
                dz1 = np.minimum(dz0 + 1, nz - 1)
                sx = _smoothstep(np.clip(px_a - (dx0 + 0.5), 0.0, 1.0)).astype(np.float32)
                sy = _smoothstep(np.clip(py_a - (dy0 + 0.5), 0.0, 1.0)).astype(np.float32)
                sz = _smoothstep(np.clip(pz_a - (dz0 + 0.5), 0.0, 1.0)).astype(np.float32)
                wx0_a, wx1_a = np.float32(1.0) - sx, sx
                wy0_a, wy1_a = np.float32(1.0) - sy, sy
                wz0_a, wz1_a = np.float32(1.0) - sz, sz

                owner_flat = (
                    nearest[0].astype(np.int32) * (nx * nz)
                    + nearest[1].astype(np.int32) * nz
                    + nearest[2].astype(np.int32)
                )
                uniq_owners = np.unique(owner_flat)
                o2c = np.full(ny * nx * nz, -1, dtype=np.int32)
                o2c[uniq_owners] = np.arange(uniq_owners.size, dtype=np.int32)
                cmap = o2c[owner_flat]

                n_own = uniq_owners.size
                vecs_tab = np.empty((n_own, n_waves, 3), dtype=np.float32)
                frac_tab = np.empty(n_own, dtype=np.float32)
                for ci, fid in enumerate(uniq_owners):
                    oy = int(fid // (nx * nz))
                    rem = int(fid - oy * (nx * nz))
                    ox = rem // nz; oz = rem - ox * nz
                    R = rotation(float(alpha[oy, ox, oz]), float(beta[oy, ox, oz]), float(gamma[oy, ox, oz]))
                    vecs_tab[ci] = (base @ R.T).astype(np.float32)
                    frac_tab[ci] = float(np.clip(frac[oy, ox, oz], 1e-5, 1.0 - 1e-5))

                vecs_g = cp.asarray(vecs_tab)
                frac_g = cp.asarray(frac_tab)
                cos_p_g = cp.asarray(np.cos(phases).astype(np.float32))
                sin_p_g = cp.asarray(np.sin(phases).astype(np.float32))
                scale_g = cp.float32(np.sqrt(2.0 / n_waves))
                corners = [
                    (dx0, dy0, dz0, wx0_a * wy0_a * wz0_a),
                    (dx0, dy0, dz1, wx0_a * wy0_a * wz1_a),
                    (dx0, dy1, dz0, wx0_a * wy1_a * wz0_a),
                    (dx0, dy1, dz1, wx0_a * wy1_a * wz1_a),
                    (dx1, dy0, dz0, wx1_a * wy0_a * wz0_a),
                    (dx1, dy0, dz1, wx1_a * wy0_a * wz1_a),
                    (dx1, dy1, dz0, wx1_a * wy1_a * wz0_a),
                    (dx1, dy1, dz1, wx1_a * wy1_a * wz1_a),
                ]
                pts_all = np.column_stack([px_a, py_a, pz_a]).astype(np.float32)
                vals_all = np.empty(act_i.size, dtype=np.float32)
                batch = 16384
                for s0 in range(0, act_i.size, batch):
                    s1 = min(s0 + batch, act_i.size)
                    pts_g = cp.asarray(pts_all[s0:s1])
                    C_g = cp.zeros((s1 - s0, n_waves), dtype=cp.float32)
                    S_g = cp.zeros((s1 - s0, n_waves), dtype=cp.float32)
                    fr_g = cp.zeros(s1 - s0, dtype=cp.float32)
                    for cx_c, cy_c, cz_c, w_c in corners:
                        cid = cp.asarray(cmap[cy_c[s0:s1], cx_c[s0:s1], cz_c[s0:s1]])
                        wg = cp.asarray(w_c[s0:s1])
                        fr_g += wg * frac_g[cid]
                        th = cp.einsum("bi,bwi->bw", pts_g, vecs_g[cid]) * kappa
                        C_g += wg[:, None] * cp.cos(th)
                        S_g += wg[:, None] * cp.sin(th)
                    phi_raw_g = (C_g @ cos_p_g - S_g @ sin_p_g) * scale_g
                    var_g = cp.mean(C_g * C_g + S_g * S_g, axis=1)
                    phi_np = cp.asnumpy(phi_raw_g / cp.sqrt(cp.maximum(var_g, cp.float32(1e-6))))
                    fr_np = np.clip(cp.asnumpy(fr_g), 1e-5, 1.0 - 1e-5)
                    cut_np = (np.sqrt(2.0) * special.erfinv(2.0 * fr_np - 1.0)).astype(np.float32)
                    vals_all[s0:s1] = cut_np - phi_np
                micro[act_i, act_j, act_k] = vals_all
            return micro
        except Exception as exc:
            print(f"[render:gpu] fallback to CPU GRF ({exc})")

    def _is_active(xs, ys, zs):
        if xs.start >= xs.stop or ys.start >= ys.stop or zs.start >= zs.stop:
            return False
        if active_macro is None:
            return True
        x0, x1 = max(0, xs.start - 1), min(nx_v, xs.stop + 1)
        y0, y1 = max(0, ys.start - 1), min(ny_v, ys.stop + 1)
        z0, z1 = max(0, zs.start - 1), min(nz_v, zs.stop + 1)
        return float(active_macro[x0:x1, y0:y1, z0:z1].max()) >= 0.0

    t0 = time.time()
    evaluated, skipped = 0, 0
    total = nx * ny * nz
    step = max(1, total // 12)

    if not blend:
        ixo, iyo, izo = owner_indices(xc, nx), owner_indices(yc, ny), owner_indices(zc, nz)
        xr, yr, zr = owner_ranges(ixo, nx), owner_ranges(iyo, ny), owner_ranges(izo, nz)
        done = 0
        for ix in range(nx):
            xs = xr[ix]; xg = xc[xs]
            for iy in range(ny):
                ys = yr[iy]; yg = yc[ys]
                for iz in range(nz):
                    zs = zr[iz]; zg = zc[zs]
                    done += 1
                    if not _is_active(xs, ys, zs):
                        skipped += 1
                        continue
                    py, px, pz = nearest[:, iy, ix, iz]
                    fr = float(np.clip(frac[py, px, pz], 1e-5, 1 - 1e-5))
                    cut = np.float32(np.sqrt(2.0) * special.erfinv(2 * fr - 1))
                    R = rotation(float(alpha[py, px, pz]), float(beta[py, px, pz]),
                                 float(gamma[py, px, pz]))
                    vecs = base @ R.T
                    xx, yy, zz = np.meshgrid(xg, yg, zg, indexing="ij")
                    pts = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel())).astype(np.float32)
                    ang = pts @ vecs.T
                    ang *= kappa; ang += phases[None, :]; np.cos(ang, out=ang)
                    phi = ang.sum(axis=1).astype(np.float32) * np.float32(np.sqrt(2.0 / n_waves))
                    micro[xs, ys, zs] = (cut - phi).reshape((len(xg), len(yg), len(zg)))
                    evaluated += 1
                    if evaluated == 1 or done % step == 0 or done == total:
                        print(f"  micro [{done:4d}/{total}] eval={evaluated} skip={skipped} {time.time()-t0:.1f}s")
        return micro

    # Seamless C^1 variance-normalized dual-cell blending
    _, xr = _dual_owners_and_ranges(xc, nx)
    _, yr = _dual_owners_and_ranges(yc, ny)
    _, zr = _dual_owners_and_ranges(zc, nz)
    cos_p = np.cos(phases).astype(np.float32)
    sin_p = np.sin(phases).astype(np.float32)
    done = 0
    for dx in range(nx):
        xs = xr[dx]
        if xs.start >= xs.stop:
            done += ny * nz
            continue
        xg = xc[xs]
        dx1 = min(dx + 1, nx - 1)
        sx = _smoothstep(np.clip((xg - 0.5) - dx, 0.0, 1.0)).astype(np.float32) if dx1 > dx else np.zeros_like(xg)
        wx_pair = (1.0 - sx, sx) if dx1 > dx else (np.ones_like(xg),)
        cx_pair = (dx, dx1) if dx1 > dx else (dx,)

        for dy in range(ny):
            ys = yr[dy]
            if ys.start >= ys.stop:
                done += nz
                continue
            yg = yc[ys]
            dy1 = min(dy + 1, ny - 1)
            sy = _smoothstep(np.clip((yg - 0.5) - dy, 0.0, 1.0)).astype(np.float32) if dy1 > dy else np.zeros_like(yg)
            wy_pair = (1.0 - sy, sy) if dy1 > dy else (np.ones_like(yg),)
            cy_pair = (dy, dy1) if dy1 > dy else (dy,)

            for dz in range(nz):
                zs = zr[dz]
                done += 1
                if not _is_active(xs, ys, zs):
                    skipped += 1
                    continue
                zg = zc[zs]
                dz1 = min(dz + 1, nz - 1)
                sz = _smoothstep(np.clip((zg - 0.5) - dz, 0.0, 1.0)).astype(np.float32) if dz1 > dz else np.zeros_like(zg)
                wz_pair = (1.0 - sz, sz) if dz1 > dz else (np.ones_like(zg),)
                cz_pair = (dz, dz1) if dz1 > dz else (dz,)

                xx, yy, zz = np.meshgrid(xg, yg, zg, indexing="ij")
                pts = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel())).astype(np.float32)

                # Merge corners that resolve to the same nearest solid owner cell
                corner_entries = {}
                for wx, cx in zip(wx_pair, cx_pair):
                    for wy, cy in zip(wy_pair, cy_pair):
                        for wz, cz in zip(wz_pair, cz_pair):
                            owner = tuple(int(v) for v in nearest[:, cy, cx, cz])
                            w3 = (wx[:, None, None] * wy[None, :, None] * wz[None, None, :]).ravel()
                            if owner in corner_entries:
                                corner_entries[owner] = corner_entries[owner] + w3
                            else:
                                corner_entries[owner] = w3

                vals = _eval_blended_grf(
                    pts, corner_entries, base, kappa, cos_p, sin_p, phases,
                    n_waves, frac, alpha, beta, gamma,
                )
                micro[xs, ys, zs] = vals.reshape((len(xg), len(yg), len(zg)))
                evaluated += 1
                if evaluated == 1 or done % step == 0 or done == total:
                    print(f"  micro [{done:4d}/{total}] eval={evaluated} skip={skipped} {time.time()-t0:.1f}s")
    return micro


# ---------------------------------------------------------------- de-floating
def keep_largest_component(solid, connectivity=26, min_frac=0.0):
    """Voxel connected-component cleanup (remove floating bits).

    Keeps the largest solid body; if min_frac>0, also keeps any component whose
    size >= min_frac * largest. Returns (kept_mask, n_components, n_kept).
    Uses scipy.ndimage.label (linear-time union-find CCL).
    """
    from scipy import ndimage
    struct = (np.ones((3, 3, 3), dtype=bool) if connectivity == 26
              else ndimage.generate_binary_structure(3, 1))  # 6-conn otherwise
    labels, n = ndimage.label(solid, structure=struct)
    if n <= 1:
        return solid, n, n
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    if min_frac > 0.0:
        keep_ids = np.where(sizes >= min_frac * sizes.max())[0]
        return np.isin(labels, keep_ids), n, int(keep_ids.size)
    return labels == int(sizes.argmax()), n, 1


# ---------------------------------------------------------------- mesh + render
def field_to_mesh(field, xc, yc, zc, close_boundary: bool = True, largest_only: bool = False):
    import pyvista as pv
    sp = (float(xc[1]-xc[0]), float(yc[1]-yc[0]), float(zc[1]-zc[0]))
    fld = field
    if close_boundary:
        # Ensure the outer voxel boundary is strictly negative so marching cubes
        # always closes the isosurface (watertight STL even if design touches border).
        fld = field.copy()
        neg = np.float32(-1.0)
        fld[0, :, :] = neg; fld[-1, :, :] = neg
        fld[:, 0, :] = neg; fld[:, -1, :] = neg
        fld[:, :, 0] = neg; fld[:, :, -1] = neg
    if not (fld.min() <= 0 <= fld.max()):
        raise RuntimeError(f"field does not cross zero ({fld.min()},{fld.max()})")
    verts, faces, _, _ = measure.marching_cubes(fld, level=0.0, spacing=sp)
    verts += np.array([xc[0], yc[0], zc[0]], dtype=np.float32)
    pvf = np.empty((faces.shape[0], 4), dtype=np.int64)
    pvf[:, 0] = 3; pvf[:, 1:] = faces
    mesh = pv.PolyData(verts.astype(np.float32), pvf.ravel())
    if largest_only:
        # Remove tiny Marching-Cubes diagonal-pinch micro-shells so STL is a
        # guaranteed single watertight body (0 floaters, 0 debris).
        mesh = mesh.extract_largest()
    return mesh


def density_scalars(mesh, frac_yxz, nx, ny, nz):
    """Per-vertex local spinodal density (Frac) by nearest coarse cell."""
    pts = np.asarray(mesh.points)
    ix = np.clip(np.floor(pts[:, 0]).astype(int), 0, nx - 1)
    iy = np.clip(np.floor(pts[:, 1]).astype(int), 0, ny - 1)
    iz = np.clip(np.floor(pts[:, 2]).astype(int), 0, nz - 1)
    return frac_yxz[iy, ix, iz]


def _crop_png_whitespace(path, pad=50, threshold=8):
    """Crop large white margins from a rendered PNG; best-effort only."""
    try:
        from PIL import Image, ImageChops
        img = Image.open(path).convert("RGB")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        diff = ImageChops.difference(img, bg).convert("L")
        bbox = diff.point(lambda p: 255 if p > threshold else 0).getbbox()
        if bbox is None:
            return
        left = max(0, bbox[0] - pad)
        top = max(0, bbox[1] - pad)
        right = min(img.size[0], bbox[2] + pad)
        bottom = min(img.size[1], bbox[3] + pad)
        if right - left > 0 and bottom - top > 0:
            img.crop((left, top, right, bottom)).save(path)
    except Exception as exc:
        print(f"[crop] skipped ({exc})")


def _add_png_title(path, title, font_size=42, margin=18):
    """Add a compact title after cropping so text does not preserve white margins."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        img = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()
        draw.text((margin, margin), title, fill="black", font=font)
        img.save(path)
    except Exception as exc:
        print(f"[title] skipped ({exc})")


def render(mesh, out_png, nx, ny, nz, color="#4DB6AC", box=True, size=(2200, 1500),
           annotate=False, scalars=None, title=None, presentation=False):
    import pyvista as pv
    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=list(size))
    pl.set_background("white")
    if scalars is not None:
        pl.add_mesh(mesh, scalars=scalars, cmap="viridis", clim=(0.3, 0.7),
                    smooth_shading=True, specular=0.5, specular_power=30, ambient=0.3,
                    scalar_bar_args=dict(title="Spinodal density", n_labels=3,
                                         vertical=True, position_x=0.86, height=0.5))
    else:
        pl.add_mesh(mesh, color=color, smooth_shading=True, specular=0.5,
                    specular_power=30, ambient=0.3)
    if box:
        pl.add_mesh(pv.Box(bounds=(0, nx, 0, ny, 0, nz)).extract_all_edges(),
                    color="black", line_width=2)
    if annotate:
        # Concentrated load at the center of the free-end face (x=nx), pointing -x3.
        alen = 0.55 * nz
        load_point = (nx, ny / 2, nz / 2)
        arrow_start = (load_point[0], load_point[1], load_point[2] + alen)
        pl.add_mesh(pv.Arrow(start=arrow_start, direction=(0, 0, -1),
                             scale=alen, tip_length=0.3, shaft_radius=0.04,
                             tip_radius=0.09), color="magenta")
        pl.add_point_labels([arrow_start], ["Load"], font_size=26,
                            text_color="magenta", shape=None, show_points=False)
        if not presentation:
            pl.add_axes(xlabel="x1", ylabel="x2", zlabel="x3", line_width=3)
        if title and not presentation:
            pl.add_text(title, position="upper_left", font_size=18, color="black")
    try:
        pl.enable_eye_dome_lighting()
        pl.enable_anti_aliasing("ssaa")
    except Exception:
        pass
    pl.camera_position = [(1.9 * nx, -1.5 * ny, 1.25 * nz),
                          (nx / 2, ny / 2, nz / 2), (0, 0, 1)]
    pl.reset_camera()
    pl.camera.zoom(1.35 if presentation else 0.9)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    pl.screenshot(str(out_png))
    pl.close()
    if presentation:
        _crop_png_whitespace(out_png)
        if title:
            _add_png_title(out_png, title)
    print(f"saved {out_png}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz")
    p.add_argument("--out", default=None)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--samples-per-cell", type=int, default=8)
    p.add_argument("--m", type=float, default=5.0, help="pore frequency in element units")
    p.add_argument("--gamma", type=float, default=None,
                   help="pore wavenumber gamma (cm^-1); overrides --m (paper cantilever: 6)")
    p.add_argument("--element-mm", type=float, default=3.0,
                   help="cubic element size (mm), used with --gamma")
    p.add_argument("--n-waves", type=int, default=64)
    p.add_argument("--macro-sigma", type=float, default=0.65)
    p.add_argument("--padding", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20260608)
    p.add_argument("--envelope-only", action="store_true")
    p.add_argument("--save-ply", action="store_true")
    p.add_argument("--save-stl", action="store_true", help="binary STL for mesh viewers")
    p.add_argument("--no-png", action="store_true", help="skip the rendered PNG")
    p.add_argument("--annotate", action="store_true", help="load arrow, axes, f/f0 label")
    p.add_argument("--color-by-density", action="store_true", help="color surface by Frac")
    p.add_argument("--presentation", action="store_true",
                   help="tighter literature-style render: zoomed camera, no axes, cropped whitespace")
    p.add_argument("--declutter", action="store_true",
                   help="remove floating bits via 3D connected components (keep largest)")
    p.add_argument("--declutter-min-frac", type=float, default=0.0,
                   help="also keep components >= this fraction of the largest (0=largest only)")
    p.add_argument("--mirror-y", action="store_true",
                   help="mirror a half-y symmetry result into full width for presentation")
    p.add_argument("--mirror-x", action="store_true",
                   help="mirror a half-x symmetry result across x=0 into full span (e.g. MBB beam)")
    p.add_argument("--no-blend", action="store_true",
                   help="use legacy piecewise-constant per-cell GRF instead of C^1 variance-normalized blending")
    p.add_argument("--use-gpu", action="store_true",
                   help="accelerate C^1 GRF microstructure embedding on GPU (CuPy)")
    args = p.parse_args()

    fields, nx, ny, nz, raw = load_npz_fields(args.npz)
    if args.mirror_y:
        fields = mirror_fields_y(fields)
        ny *= 2
        print(f"mirrored half-y result for rendering: {nx}x{ny}x{nz}")
    if args.mirror_x:
        fields = mirror_fields_x(fields)
        nx *= 2
        print(f"mirrored half-x result for rendering: {nx}x{ny}x{nz}")
    mask = fields["rho_bar"] >= args.threshold
    print(f"mesh {nx}x{ny}x{nz}; material cells (rho_bar>={args.threshold}): "
          f"{int(mask.sum())}/{mask.size}; Frac[mask] "
          f"min={float(fields['Frac'][mask].min()):.3f} max={float(fields['Frac'][mask].max()):.3f}")

    spc = max(4, args.samples_per_cell)
    xc = make_axis_coords(nx, spc, args.padding)
    yc = make_axis_coords(ny, spc, args.padding)
    zc = make_axis_coords(nz, spc, args.padding)
    print(f"fine grid (x,y,z) = {len(xc)}x{len(yc)}x{len(zc)} = {len(xc)*len(yc)*len(zc):,} voxels")

    m_eff = args.m
    if args.gamma is not None:
        m_eff = m_from_gamma(args.gamma, args.element_mm)
        print(f"gamma={args.gamma}/cm, element={args.element_mm}mm -> m={m_eff:.3f} "
              f"(physical wavelength {2*np.pi/args.gamma*10:.2f} mm)")
    phases = global_phases(args.seed, args.n_waves)

    macro = build_smooth_macro_field(mask, xc, yc, zc, spc, args.macro_sigma, True)
    macro_solid = -macro  # positive inside, matching build_spinodal_field()
    if args.envelope_only:
        final = macro_solid
    else:
        micro = build_spinodal_field(mask, fields["Frac"], fields["alpha"],
                                     fields["beta"], fields["gamma"], xc, yc, zc,
                                     m_eff, args.n_waves, args.seed, phases,
                                     blend=not args.no_blend,
                                     active_macro=macro_solid,
                                     use_gpu=args.use_gpu)
        final = np.minimum(micro, macro_solid)

    if args.declutter and not args.envelope_only:
        solid = final >= 0
        # 6-connectivity (face-connected) matches Marching Cubes topology and
        # eliminates corner/edge-touching micro-debris.
        kept, ncomp, nkept = keep_largest_component(solid, 6, args.declutter_min_frac)
        removed = int((solid & ~kept).sum())
        final = np.where(kept, final, np.float32(-1.0)).astype(np.float32)
        print(f"declutter (6-conn): {ncomp} components -> kept {nkept} "
              f"(removed {removed:,} solid voxels, {removed/max(int(solid.sum()),1)*100:.2f}%)")

    mesh = field_to_mesh(
        final, xc, yc, zc,
        close_boundary=True,
        largest_only=(args.declutter and args.declutter_min_frac == 0.0),
    )
    print(f"mesh: {mesh.n_points:,} pts, {mesh.n_cells:,} faces")

    out = args.out or args.npz.replace(".npz", "_spinodal.png")
    if args.save_ply:
        mesh.save(str(Path(out).with_suffix(".ply")))
        print(f"saved {Path(out).with_suffix('.ply')}")
    if args.save_stl:
        stl_path = Path(out).with_suffix(".stl")
        mesh.save(str(stl_path), binary=True)
        mb = stl_path.stat().st_size / 1e6
        print(f"saved {stl_path}  ({mb:.0f} MB binary STL, {mesh.n_cells:,} triangles)")
        print("  view in MeshLab / Blender / Windows 3D Viewer / ParaView "
              "(CAD software may struggle with this triangle count).")
    if args.no_png:
        return
    scal = density_scalars(mesh, fields["Frac"], nx, ny, nz) if args.color_by_density else None
    title = None
    if args.annotate and "ratio" in raw.files and np.isfinite(float(raw["ratio"])):
        title = f"f/f0 = {float(raw['ratio']):.2f}"
    render(mesh, out, nx, ny, nz, annotate=args.annotate, scalars=scal, title=title,
           presentation=args.presentation)


if __name__ == "__main__":
    main()
