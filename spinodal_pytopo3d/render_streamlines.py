"""
Stiff-axis orientation field as streamlines (like Senhora 2022 Fig. 5b/5e).

The optimized columnar high-stiffness axis per element is U[:,2] = stiff_axis(a,b,g).
We treat it as a (line) vector field on the element grid, sign-align it for coherent
integration, seed inside the solid region, and integrate streamlines that trace the
optimized orientation -- i.e. the principal-stress trajectories the columnar axis
aligns to. Streamlines are colored by local spinodal density (Frac), with a faint
translucent body for context, in a side (x1-x3) view matching the paper.

Usage:
  python -m spinodal_pytopo3d.render_streamlines spinodal_pytopo3d/results/cantilever_truss_64.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from spinodal_pytopo3d import spinodal_material as sm
from spinodal_pytopo3d.export import _to_3d
from spinodal_pytopo3d.render_spinodal import (
    build_smooth_macro_field,
    _crop_png_whitespace,
    field_to_mesh,
    make_axis_coords,
    to_field_yxz,
)


def _vtk_order(flat, nx, ny, nz):
    """Flat Fortran element vector -> VTK ImageData point order (x fastest)."""
    return _to_3d(flat, nx, ny, nz).ravel(order="F")


def _field_yxz_to_flat(field):
    """(y,x,z) array -> flat element vector with y fastest, then x, then z."""
    return np.asarray(field).ravel(order="F")


def _mirror_y_scalar(flat, nx, ny, nz):
    field = to_field_yxz(flat, nx, ny, nz)
    return _field_yxz_to_flat(np.concatenate([field[::-1, :, :], field], axis=0))


def _mirror_y_axis(axis, nx, ny, nz):
    comps = [to_field_yxz(axis[:, k], nx, ny, nz) for k in range(3)]
    field = np.stack(comps, axis=-1)
    mirror = field[::-1, :, :, :].copy()
    mirror[..., 1] *= -1.0
    full = np.concatenate([mirror, field], axis=0)
    return np.column_stack([_field_yxz_to_flat(full[..., k]) for k in range(3)])


def _mirror_x_scalar(flat, nx, ny, nz):
    field = to_field_yxz(flat, nx, ny, nz)
    return _field_yxz_to_flat(np.concatenate([field[:, ::-1, :], field], axis=1))


def _mirror_x_axis(axis, nx, ny, nz):
    comps = [to_field_yxz(axis[:, k], nx, ny, nz) for k in range(3)]
    field = np.stack(comps, axis=-1)
    mirror = field[:, ::-1, :, :].copy()
    mirror[..., 0] *= -1.0
    full = np.concatenate([mirror, field], axis=1)
    return np.column_stack([_field_yxz_to_flat(full[..., k]) for k in range(3)])


def sign_align(axis):
    """Make the line field a coherent vector field: point toward +x1, with +x3
    as a tie-breaker for near-vertical members (so streamlines don't flip)."""
    ax = axis.astype(float).copy()
    ax[ax[:, 0] < 0] *= -1.0
    near_vert = np.abs(ax[:, 0]) < 0.3
    flip = near_vert & (ax[:, 2] < 0)
    ax[flip] *= -1.0
    return ax


def smooth_nematic_field(axis_flat, solid_flat, nx, ny, nz, sigma: float):
    """Sign-invariant smoothing of a 3D line (nematic) field via the rank-1
    orientation structure tensor T = v (x) v.

    Unlike smoothing a globally sign-flipped vector field (which averages v and
    -v to zero along sign-flip seams), T = (-v)(x)(-v) = v(x)v is strictly
    sign-invariant. Returns ax_xyz:(nx,ny,nz,3) unit leading eigenvectors.
    """
    ax3 = np.stack([_to_3d(axis_flat[:, k], nx, ny, nz) for k in range(3)], axis=-1).astype(np.float64)
    solid3 = _to_3d(solid_flat.astype(float), nx, ny, nz) > 0.5
    ax3[~solid3] = 0.0
    if sigma <= 0.0:
        nrm = np.linalg.norm(ax3, axis=-1, keepdims=True)
        nrm[nrm < 1e-12] = 1.0
        ax3 = ax3 / nrm
        ax3[~solid3] = 0.0
        return ax3

    from scipy import ndimage
    w = ndimage.gaussian_filter(solid3.astype(np.float64), sigma) + 1e-9
    T = np.empty((nx, ny, nz, 3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(a, 3):
            tab = ndimage.gaussian_filter(ax3[..., a] * ax3[..., b], sigma) / w
            T[..., a, b] = tab
            if a != b:
                T[..., b, a] = tab
    _, V = np.linalg.eigh(T)
    lead = V[..., :, 2]                          # eigenvector for largest eigenvalue
    lead[~solid3] = 0.0
    return lead


def _sample_nematic_trilinear(ax_xyz, frac_xyz, solid_xyz, pts, tangents):
    """Tangent-aligned trilinear interpolation of a nematic line field.

    pts:(m,3) in cell-center coordinates [0.5, n-0.5]; tangents:(m,3) unit.
    Each of the 8 surrounding grid vertices is aligned to `tangents` via
    sign(v_c . t) BEFORE averaging, completely eliminating head-to-head sign
    cancellation seams. Returns (vecs:(m,3), dens:(m,), in_solid:(m,)).
    """
    nx, ny, nz, _ = ax_xyz.shape
    u = pts[:, 0] - 0.5
    v = pts[:, 1] - 0.5
    w = pts[:, 2] - 0.5
    in_bounds = (u >= 0.0) & (u <= nx - 1.0) & (v >= 0.0) & (v <= ny - 1.0) & (w >= 0.0) & (w <= nz - 1.0)
    u = np.clip(u, 0.0, nx - 1.00001)
    v = np.clip(v, 0.0, ny - 1.00001)
    w = np.clip(w, 0.0, nz - 1.00001)
    i0 = np.floor(u).astype(np.int32); tx = u - i0
    j0 = np.floor(v).astype(np.int32); ty = v - j0
    k0 = np.floor(w).astype(np.int32); tz = w - k0
    i1 = np.minimum(i0 + 1, nx - 1)
    j1 = np.minimum(j0 + 1, ny - 1)
    k1 = np.minimum(k0 + 1, nz - 1)

    vec_acc = np.zeros_like(pts, dtype=np.float64)
    den_acc = np.zeros(pts.shape[0], dtype=np.float64)
    sol_acc = np.zeros(pts.shape[0], dtype=np.float64)
    for ii, wx in ((i0, 1.0 - tx), (i1, tx)):
        for jj, wy in ((j0, 1.0 - ty), (j1, ty)):
            wxy = wx * wy
            for kk, wz in ((k0, 1.0 - tz), (k1, tz)):
                wt = wxy * wz
                vc = ax_xyz[ii, jj, kk]
                # Align nematic corner vector to current streamline tangent
                flip = np.sum(vc * tangents, axis=1, keepdims=True) < 0.0
                vc_al = np.where(flip, -vc, vc)
                vec_acc += wt[:, None] * vc_al
                den_acc += wt * frac_xyz[ii, jj, kk]
                sol_acc += wt * solid_xyz[ii, jj, kk]

    nrm = np.linalg.norm(vec_acc, axis=1, keepdims=True)
    valid = in_bounds & (sol_acc >= 0.35) & (nrm[:, 0] > 1e-4)
    vec_out = vec_acc / np.where(nrm > 1e-12, nrm, 1.0)
    return vec_out, den_acc, valid


def trace_nematic_streamlines(ax_xyz, frac_xyz, solid_xyz, seeds,
                              step_len: float = 0.25, max_steps: int = 1200,
                              max_length: float = 200.0):
    """Pure-NumPy bidirectional tangent-aligned RK4 integrator for 3D line fields.

    Returns a list of `(pts_array:(m,3), dens_array:(m,))` polylines.
    """
    seeds = np.asarray(seeds, dtype=np.float64)
    n_seeds = seeds.shape[0]
    n_steps = min(max_steps, max(1, int(max_length / max(step_len, 1e-3))))
    sol_f = solid_xyz.astype(np.float64)

    # Initial unit directions at seed locations (nearest cell center)
    ix = np.clip(np.floor(seeds[:, 0]).astype(np.int32), 0, ax_xyz.shape[0] - 1)
    iy = np.clip(np.floor(seeds[:, 1]).astype(np.int32), 0, ax_xyz.shape[1] - 1)
    iz = np.clip(np.floor(seeds[:, 2]).astype(np.int32), 0, ax_xyz.shape[2] - 1)
    v0 = ax_xyz[ix, iy, iz].copy()
    v0n = np.linalg.norm(v0, axis=1, keepdims=True)
    v0 = v0 / np.where(v0n > 1e-12, v0n, 1.0)

    def _trace(sign: float):
        pts_hist = [[] for _ in range(n_seeds)]
        den_hist = [[] for _ in range(n_seeds)]
        p = seeds.copy()
        t = sign * v0.copy()
        alive = np.linalg.norm(t, axis=1) > 0.5
        d0 = frac_xyz[ix, iy, iz]
        for s in range(n_seeds):
            if alive[s]:
                pts_hist[s].append(p[s].copy())
                den_hist[s].append(float(d0[s]))
        for _ in range(n_steps):
            idx = np.flatnonzero(alive)
            if idx.size == 0:
                break
            pa, ta = p[idx], t[idx]
            k1, _, ok1 = _sample_nematic_trilinear(ax_xyz, frac_xyz, sol_f, pa, ta)
            k2, _, ok2 = _sample_nematic_trilinear(ax_xyz, frac_xyz, sol_f, pa + 0.5 * step_len * k1, k1)
            k3, _, ok3 = _sample_nematic_trilinear(ax_xyz, frac_xyz, sol_f, pa + 0.5 * step_len * k2, k2)
            k4, _, ok4 = _sample_nematic_trilinear(ax_xyz, frac_xyz, sol_f, pa + step_len * k3, k3)
            vel = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            vn = np.linalg.norm(vel, axis=1, keepdims=True)
            p_next = pa + step_len * vel
            t_next = vel / np.where(vn > 1e-12, vn, 1.0)
            _, den_next, ok_end = _sample_nematic_trilinear(ax_xyz, frac_xyz, sol_f, p_next, t_next)
            ok = ok1 & ok2 & ok3 & ok4 & ok_end & (vn[:, 0] > 1e-4)
            alive[idx[~ok]] = False
            good = idx[ok]
            p[good] = p_next[ok]
            t[good] = t_next[ok]
            for g_i, pt, dv in zip(good, p_next[ok], den_next[ok]):
                pts_hist[g_i].append(pt.copy())
                den_hist[g_i].append(float(dv))
        return pts_hist, den_hist

    fwd_pts, fwd_den = _trace(+1.0)
    bwd_pts, bwd_den = _trace(-1.0)

    polylines = []
    for s in range(n_seeds):
        bp = bwd_pts[s][::-1]
        bd = bwd_den[s][::-1]
        fp = fwd_pts[s][1:] if len(bp) > 0 else fwd_pts[s]
        fd = fwd_den[s][1:] if len(bd) > 0 else fwd_den[s]
        pts_line = bp + fp
        den_line = bd + fd
        if len(pts_line) >= 2:
            polylines.append((np.asarray(pts_line, dtype=np.float32),
                              np.asarray(den_line, dtype=np.float32)))
    return polylines


def integrate_nematic_streamlines(ax_xyz, frac_xyz, solid_xyz, seeds,
                                  step_len: float = 0.25, max_steps: int = 1200,
                                  max_length: float = 200.0):
    """Bidirectional tangent-aligned RK4 streamline integrator -> pv.PolyData."""
    import pyvista as pv

    polylines = trace_nematic_streamlines(
        ax_xyz, frac_xyz, solid_xyz, seeds,
        step_len=step_len, max_steps=max_steps, max_length=max_length,
    )
    if not polylines:
        return pv.PolyData()
    all_pts, all_den, lines = [], [], []
    offset = 0
    for pts_arr, den_arr in polylines:
        m = pts_arr.shape[0]
        all_pts.append(pts_arr)
        all_den.append(den_arr)
        lines.append(np.concatenate([[m], np.arange(offset, offset + m, dtype=np.int64)]))
        offset += m
    poly = pv.PolyData(np.vstack(all_pts))
    poly.lines = np.concatenate(lines)
    poly["density"] = np.concatenate(all_den)
    return poly


def main():
    import pyvista as pv
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz")
    p.add_argument("--out", default=None)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--seed-stride", type=int, default=0,
                   help="subsample seeds (0=auto)")
    p.add_argument("--n-seeds", type=int, default=250, help="approx number of seeds")
    p.add_argument("--smooth", type=float, default=1.2,
                   help="gaussian sigma (elements) to smooth the nematic structure tensor")
    p.add_argument("--tube", type=float, default=0.22, help="tube radius (elements)")
    p.add_argument("--color", default=None, help="single streamline color (else by density)")
    p.add_argument("--no-body", action="store_true", help="don't draw the faint body")
    p.add_argument("--presentation", action="store_true",
                   help="paper-style view: no axes, tighter zoom, cropped whitespace")
    p.add_argument("--mirror-y", action="store_true",
                   help="mirror a half-y symmetry result into full width for presentation")
    p.add_argument("--mirror-x", action="store_true",
                   help="mirror a half-x symmetry result across x=0 into full span (e.g. MBB beam)")
    p.add_argument("--axis-mode", choices=["auto", "stiff", "lamellar-normal"], default="auto",
                   help="orientation axis for continuous .npz ('auto'=dominant stiffness axis, 'lamellar-normal'=softest/normal axis)")
    p.add_argument("--interactive", action="store_true")
    args = p.parse_args()

    d = np.load(args.npz)
    nx, ny, nz = int(d["nelx"]), int(d["nely"]), int(d["nelz"])
    U = sm.euler_to_rot3(d["alpha"], d["beta"], d["gamma"])  # (nele, 3, 3)
    has_thetas = all(k in d.files for k in ("theta1", "theta2", "theta3"))
    if has_thetas and args.axis_mode != "stiff":
        th = np.column_stack([d["theta1"].ravel(), d["theta2"].ravel(), d["theta3"].ravel()])
        # Smallest cone angle -> stiffest axis (columns along axis with smallest theta);
        # Largest cone angle -> lamellar normal (softest across-plate normal)
        ax_idx = np.argmax(th, axis=1) if args.axis_mode == "lamellar-normal" else np.argmin(th, axis=1)
        axis = U[np.arange(U.shape[0]), :, ax_idx]
        print(f"[continuous] extracted '{args.axis_mode}' local material axis from (theta1,theta2,theta3)")
    else:
        axis = U[:, :, 2]  # columnar stiff axis U[:,2]
    rho_bar = d["rho_bar"]
    frac = d["Frac"]
    if args.mirror_y:
        axis = _mirror_y_axis(axis, nx, ny, nz)
        rho_bar = _mirror_y_scalar(rho_bar, nx, ny, nz)
        frac = _mirror_y_scalar(frac, nx, ny, nz)
        ny *= 2
        print(f"mirrored half-y result for streamlines: {nx}x{ny}x{nz}")
    if args.mirror_x:
        axis = _mirror_x_axis(axis, nx, ny, nz)
        rho_bar = _mirror_x_scalar(rho_bar, nx, ny, nz)
        frac = _mirror_x_scalar(frac, nx, ny, nz)
        nx *= 2
        print(f"mirrored half-x result for streamlines: {nx}x{ny}x{nz}")
    solid_flat = rho_bar >= args.threshold

    # Sign-invariant nematic structure-tensor smoothing + tangent-aligned RK4
    ax_xyz = smooth_nematic_field(axis, solid_flat, nx, ny, nz, args.smooth)
    frac_xyz = _to_3d(frac, nx, ny, nz).astype(np.float64)
    solid_xyz = _to_3d(solid_flat.astype(float), nx, ny, nz) > 0.5

    # Seeds: subsample solid element centers
    sx, sy, sz = np.where(solid_xyz)
    centers = np.column_stack([sx + 0.5, sy + 0.5, sz + 0.5])
    n_solid = len(centers)
    stride = args.seed_stride or max(1, n_solid // max(1, args.n_seeds))
    seed_pts = centers[::stride]
    print(f"{nx}x{ny}x{nz}: {n_solid} solid pts, {len(seed_pts)} seeds (nematic tensor + RK4)")

    streams = integrate_nematic_streamlines(
        ax_xyz, frac_xyz, solid_xyz, seed_pts,
        step_len=0.25, max_steps=1600, max_length=4.0 * nx,
    )
    print(f"streamlines: {streams.n_points:,} pts, {streams.n_lines:,} lines")
    tubes = streams.tube(radius=args.tube)

    # ---- render (side x1-x3 view, like Fig 5b/5e) ----
    pv.OFF_SCREEN = not args.interactive
    if args.interactive:
        win = [1400, 900]
    else:
        win = [2800, 950] if args.presentation else [2000, 1300]
    pl = pv.Plotter(off_screen=not args.interactive, window_size=win)
    pl.set_background("white")

    if not args.no_body:
        spc = 4
        xc = make_axis_coords(nx, spc, 1.0)
        yc = make_axis_coords(ny, spc, 1.0)
        zc = make_axis_coords(nz, spc, 1.0)
        mask_yxz = to_field_yxz(rho_bar, nx, ny, nz) >= args.threshold
        try:
            sdf = build_smooth_macro_field(mask_yxz, xc, yc, zc, spc, 0.6, True)
            body = field_to_mesh(sdf, xc, yc, zc)
            pl.add_mesh(body, color="#cfe8e4", opacity=0.12, smooth_shading=True)
        except Exception as exc:
            print(f"[body] skipped ({exc})")

    if args.color:
        pl.add_mesh(tubes, color=args.color, smooth_shading=True)
    else:
        pl.add_mesh(tubes, scalars="density", cmap="plasma", clim=(0.3, 0.7),
                    smooth_shading=True,
                    scalar_bar_args=dict(title="Spinodal density", n_labels=3,
                                         vertical=True, position_x=0.88, height=0.5))
    pl.add_mesh(pv.Box(bounds=(0, nx, 0, ny, 0, nz)).extract_all_edges(),
                color="black", line_width=2)
    if not args.presentation:
        pl.add_axes(xlabel="x1", ylabel="x2", zlabel="x3", line_width=3)
    # side view: look along -x2, x1 horizontal, x3 up
    pl.camera_position = [(nx / 2, -3.0 * ny, nz / 2), (nx / 2, ny / 2, nz / 2), (0, 0, 1)]
    pl.camera.zoom(1.05 if args.presentation else 1.3)
    if not args.interactive:                      # SSAA framebuffer fails on-screen here
        try:
            pl.enable_anti_aliasing("ssaa")
        except Exception:
            pass

    if args.interactive:
        pl.show(title="Stiff-axis streamlines")
    else:
        out = args.out or args.npz.replace(".npz", "_streamlines.png")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        pl.screenshot(str(out))
        pl.close()
        if args.presentation:
            _crop_png_whitespace(out)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
