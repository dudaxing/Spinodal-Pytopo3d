"""
Slice-based binary images for resin (DLP/LCD/SLA) printing of the embedded
columnar spinodal cantilever -- the paper's approach (no STL).

The full 3D microstructure at print resolution is billions of voxels, so we never
hold it in memory: each print layer is evaluated as a 2D binary image at the
printer's XY pixel resolution.

  cured(x, y) = inside_macro_envelope(x, y, z)  AND  phi(x, y, z) <= cutoff(rho_local)

Because the pixel pitch is far below the pore size, the spinodal is well resolved
and the binary slice is clean (unlike the under-sampled marching-cubes render).

Sample mode (`--sample N`) renders N representative layers at full print resolution
plus a montage, and reports the full-stack sizing -- to preview before committing.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

from spinodal_pytopo3d.render_spinodal import (
    _dual_owners_and_ranges,
    _eval_blended_grf,
    _smoothstep,
    build_smooth_macro_field,
    build_spinodal_field,
    global_phases,
    keep_largest_component,
    load_npz_fields,
    m_from_gamma,
    make_axis_coords,
    mirror_fields_x,
    mirror_fields_y,
    nearest_material_index_map,
    owner_indices,
    owner_ranges,
    rotation,
    sample_columnar_wave_vectors_z,
)


def _macro_sdf_coarse(mask, spc, padding, sigma_cells):
    ny, nx, nz = mask.shape
    xc = make_axis_coords(nx, spc, padding)
    yc = make_axis_coords(ny, spc, padding)
    zc = make_axis_coords(nz, spc, padding)
    sdf = build_smooth_macro_field(mask, xc, yc, zc, spc, sigma_cells, True)
    return sdf, (xc, yc, zc)  # sdf shape (len xc, len yc, len zc) = (x,y,z)


def _interp_inside(sdf, coords, xpx, ypx, zc_elem):
    xc, yc, zc = coords
    sx, sy, sz = xc[1] - xc[0], yc[1] - yc[0], zc[1] - zc[0]
    ix = (xpx - xc[0]) / sx
    iy = (ypx - yc[0]) / sy
    iz = (zc_elem - zc[0]) / sz
    II, JJ = np.meshgrid(ix, iy, indexing="ij")
    KK = np.full(II.shape, iz)
    val = ndi.map_coordinates(sdf, [II, JJ, KK], order=1, mode="nearest")
    return val < 0.0


def _interp_keep(keep, coords, xpx, ypx, zc_elem):
    xc, yc, zc = coords
    sx, sy, sz = xc[1] - xc[0], yc[1] - yc[0], zc[1] - zc[0]
    II, JJ = np.meshgrid((xpx - xc[0]) / sx, (ypx - yc[0]) / sy, indexing="ij")
    KK = np.full(II.shape, (zc_elem - zc[0]) / sz)
    return ndi.map_coordinates(keep.astype(np.float32), [II, JJ, KK],
                               order=0, mode="nearest") > 0.5


def _save_1bit_png(path: Path, cured_xy: np.ndarray):
    """Save boolean (x, y) slice as a compact 1-bit monochrome PNG (y flipped up)."""
    arr = np.ascontiguousarray(cured_xy.T[::-1], dtype=bool)
    try:
        from PIL import Image
        Image.fromarray(arr).save(path)
    except Exception:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.imsave(path, arr, cmap="gray", vmin=0, vmax=1)


def slice_layer(zc_elem, xpx, ypx, fields, nearest, base, kappa, n_waves, phases,
                sdf, sdf_coords, keep=None, keep_coords=None, blend: bool = True):
    # Evaluate macro inside mask FIRST and skip all void cells (~6-10x faster)
    inside = _interp_inside(sdf, sdf_coords, xpx, ypx, zc_elem)
    if keep is not None:
        inside = inside & _interp_keep(keep, keep_coords, xpx, ypx, zc_elem)
    cured = np.zeros((len(xpx), len(ypx)), dtype=bool)
    if not inside.any():
        return cured

    ny, nx, nz = fields["Frac"].shape
    frac, al, be, ga = fields["Frac"], fields["alpha"], fields["beta"], fields["gamma"]
    zg = np.float32(zc_elem)

    if not blend:
        import scipy.special as special
        iz = int(np.clip(np.floor(zc_elem), 0, nz - 1))
        ixo, iyo = owner_indices(xpx, nx), owner_indices(ypx, ny)
        xr, yr = owner_ranges(ixo, nx), owner_ranges(iyo, ny)
        for ix in range(nx):
            xs = xr[ix]
            if xs.start >= xs.stop or not inside[xs, :].any():
                continue
            xg = xpx[xs]
            for iy in range(ny):
                ys = yr[iy]
                if ys.start >= ys.stop or not inside[xs, ys].any():
                    continue
                yg = ypx[ys]
                py, px, pz = nearest[:, iy, ix, iz]
                fr = float(np.clip(frac[py, px, pz], 1e-5, 1 - 1e-5))
                cut = np.float32(np.sqrt(2.0) * special.erfinv(2 * fr - 1))
                R = rotation(float(al[py, px, pz]), float(be[py, px, pz]), float(ga[py, px, pz]))
                vecs = base @ R.T
                XX, YY = np.meshgrid(xg, yg, indexing="ij")
                pts = np.column_stack((XX.ravel(), YY.ravel(),
                                       np.full(XX.size, zg, np.float32))).astype(np.float32)
                ang = pts @ vecs.T
                ang *= kappa; ang += phases[None, :]; np.cos(ang, out=ang)
                phi = ang.sum(1).astype(np.float32) * np.float32(np.sqrt(2.0 / n_waves))
                cured[xs, ys] = ((cut - phi).reshape((len(xg), len(yg))) >= 0) & inside[xs, ys]
        return cured

    # Seamless C^1 variance-normalized dual-cell blending on z = zc_elem
    _, xr = _dual_owners_and_ranges(xpx, nx)
    _, yr = _dual_owners_and_ranges(ypx, ny)
    dz = int(np.clip(np.floor(zc_elem - 0.5), 0, nz - 1))
    dz1 = min(dz + 1, nz - 1)
    if dz1 > dz:
        tz = float(np.clip((zc_elem - 0.5) - dz, 0.0, 1.0))
        sz = np.float32(tz * tz * (3.0 - 2.0 * tz))
        wz_pair = (np.float32(1.0) - sz, sz)
        cz_pair = (dz, dz1)
    else:
        wz_pair = (np.float32(1.0),)
        cz_pair = (dz,)

    cos_p = np.cos(phases).astype(np.float32)
    sin_p = np.sin(phases).astype(np.float32)

    for dx in range(nx):
        xs = xr[dx]
        if xs.start >= xs.stop or not inside[xs, :].any():
            continue
        xg = xpx[xs]
        dx1 = min(dx + 1, nx - 1)
        sx = _smoothstep(np.clip((xg - 0.5) - dx, 0.0, 1.0)).astype(np.float32) if dx1 > dx else np.zeros_like(xg)
        wx_pair = (1.0 - sx, sx) if dx1 > dx else (np.ones_like(xg, dtype=np.float32),)
        cx_pair = (dx, dx1) if dx1 > dx else (dx,)

        for dy in range(ny):
            ys = yr[dy]
            if ys.start >= ys.stop or not inside[xs, ys].any():
                continue
            yg = ypx[ys]
            dy1 = min(dy + 1, ny - 1)
            sy = _smoothstep(np.clip((yg - 0.5) - dy, 0.0, 1.0)).astype(np.float32) if dy1 > dy else np.zeros_like(yg)
            wy_pair = (1.0 - sy, sy) if dy1 > dy else (np.ones_like(yg, dtype=np.float32),)
            cy_pair = (dy, dy1) if dy1 > dy else (dy,)

            XX, YY = np.meshgrid(xg, yg, indexing="ij")
            pts = np.column_stack((XX.ravel(), YY.ravel(),
                                   np.full(XX.size, zg, np.float32))).astype(np.float32)
            corner_entries = {}
            for wx, cx in zip(wx_pair, cx_pair):
                for wy, cy in zip(wy_pair, cy_pair):
                    w2 = (wx[:, None] * wy[None, :]).ravel()
                    for wz, cz in zip(wz_pair, cz_pair):
                        owner = tuple(int(v) for v in nearest[:, cy, cx, cz])
                        w3 = w2 * wz
                        if owner in corner_entries:
                            corner_entries[owner] = corner_entries[owner] + w3
                        else:
                            corner_entries[owner] = w3

            vals = _eval_blended_grf(
                pts, corner_entries, base, kappa, cos_p, sin_p, phases,
                n_waves, frac, al, be, ga,
            )
            cured[xs, ys] = (vals.reshape((len(xg), len(yg))) >= 0) & inside[xs, ys]
    return cured


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz")
    p.add_argument("--outdir", default=None)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--element-mm", type=float, default=3.0, help="cubic element size (mm)")
    p.add_argument("--pixel-um", type=float, default=50.0, help="printer XY pixel pitch")
    p.add_argument("--layer-um", type=float, default=50.0, help="printer layer height")
    p.add_argument("--m", type=float, default=4.0, help="pore frequency (pore~element/m)")
    p.add_argument("--gamma", type=float, default=None,
                   help="pore wavenumber gamma (cm^-1); overrides --m (paper cantilever: 6)")
    p.add_argument("--n-waves", type=int, default=100)
    p.add_argument("--seed", type=int, default=20260608)
    p.add_argument("--macro-spc", type=int, default=6)
    p.add_argument("--macro-sigma", type=float, default=0.65)
    p.add_argument("--padding", type=float, default=1.0)
    p.add_argument("--sample", type=int, default=8, help="N representative layers (0=full stack)")
    p.add_argument("--declutter", action="store_true",
                   help="remove floating bits via 3D connected components (keep largest)")
    p.add_argument("--declutter-spc", type=int, default=6,
                   help="cleanup-resolution samples/cell for the 3D connectivity pass")
    p.add_argument("--mirror-y", action="store_true",
                   help="mirror a half-y symmetry result into full width before slicing")
    p.add_argument("--mirror-x", action="store_true",
                   help="mirror a half-x symmetry result across x=0 into full span before slicing")
    p.add_argument("--no-blend", action="store_true",
                   help="use legacy piecewise-constant per-cell GRF instead of seamless blending")
    args = p.parse_args()

    fields, nx, ny, nz, raw = load_npz_fields(args.npz)
    if args.mirror_y:
        fields = mirror_fields_y(fields)
        ny *= 2
        print(f"mirrored half-y result for slicing: {nx}x{ny}x{nz}")
    if args.mirror_x:
        fields = mirror_fields_x(fields)
        nx *= 2
        print(f"mirrored half-x result for slicing: {nx}x{ny}x{nz}")
    mask = fields["rho_bar"] >= args.threshold
    nearest = nearest_material_index_map(mask)

    m_eff = m_from_gamma(args.gamma, args.element_mm) if args.gamma is not None else args.m
    h, px, lh = args.element_mm, args.pixel_um / 1000.0, args.layer_um / 1000.0
    Lx, Ly, Lz = nx * h, ny * h, nz * h                 # part size (mm)
    nxpx, nypx, nlayers = round(Lx / px), round(Ly / px), round(Lz / lh)
    pore_mm = h / m_eff

    if args.gamma is not None:
        print(f"gamma={args.gamma}/cm -> m={m_eff:.3f}")
    print(f"part: {Lx:.1f} x {Ly:.1f} x {Lz:.1f} mm  (cubic element {h} mm)")
    print(f"printer: pixel {args.pixel_um:g} um, layer {args.layer_um:g} um")
    print(f"full stack: {nlayers} layers of {nxpx} x {nypx} px")
    print(f"pore size ~ {pore_mm*1000:.0f} um  ({pore_mm/px:.0f} px/pore)")
    onebit = nxpx * nypx / 8
    print(f"est. full stack (1-bit, uncompressed): {onebit*nlayers/1e6:.0f} MB "
          f"(PNG-compressed typically far smaller)")
    if pore_mm / px < 3:
        print("WARNING: pore < 3 px -> may not print cleanly; lower --m or finer pixel.")

    # element-unit print coordinates
    xpx = (np.arange(nxpx) + 0.5) / nxpx * nx
    ypx = (np.arange(nypx) + 0.5) / nypx * ny
    base = sample_columnar_wave_vectors_z(args.n_waves, args.seed)
    phases = global_phases(args.seed, args.n_waves)
    kappa = np.float32(2 * np.pi * m_eff)
    sdf, sdf_coords = _macro_sdf_coarse(mask, args.macro_spc, args.padding, args.macro_sigma)

    keep, keep_coords = None, None
    if args.declutter:
        spc_c = args.declutter_spc
        xcc = make_axis_coords(nx, spc_c, args.padding)
        ycc = make_axis_coords(ny, spc_c, args.padding)
        zcc = make_axis_coords(nz, spc_c, args.padding)
        macro_c = build_smooth_macro_field(mask, xcc, ycc, zcc, spc_c, args.macro_sigma, True)
        micro_c = build_spinodal_field(mask, fields["Frac"], fields["alpha"], fields["beta"],
                                       fields["gamma"], xcc, ycc, zcc, m_eff, args.n_waves,
                                       args.seed, phases, blend=not args.no_blend,
                                       active_macro=-macro_c)
        solid_c = np.minimum(micro_c, -macro_c) >= 0
        keep, ncomp, nkept = keep_largest_component(solid_c, 26)
        keep_coords = (xcc, ycc, zcc)
        print(f"declutter (cleanup spc={spc_c}): {ncomp} components -> kept largest "
              f"({int(keep.sum()):,}/{int(solid_c.sum()):,} voxels). "
              "NOTE: macro-scale floaters removed; sub-cleanup-resolution specks may remain.")

    outdir = Path(args.outdir or Path(args.npz).with_suffix(""))
    outdir = Path(str(outdir) + "_slices")
    outdir.mkdir(parents=True, exist_ok=True)

    if args.sample and args.sample > 0:
        layers = np.linspace(0.15, 0.85, args.sample) * nlayers
        layers = sorted(set(int(round(v)) for v in layers))
    else:
        layers = range(nlayers)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    imgs, t0 = [], time.time()
    for li in layers:
        zc_elem = (li + 0.5) / nlayers * nz
        cured = slice_layer(zc_elem, xpx, ypx, fields, nearest, base, kappa,
                            args.n_waves, phases, sdf, sdf_coords, keep, keep_coords,
                            blend=not args.no_blend)
        frac_cure = float(cured.mean())
        fn = outdir / f"layer_{li:04d}.png"
        _save_1bit_png(fn, cured)
        imgs.append((li, cured, frac_cure))
        print(f"  layer {li:4d}/{nlayers} z={zc_elem:.2f}el  cured={frac_cure*100:.1f}%  "
              f"{time.time()-t0:.1f}s -> {fn.name}")

    # montage
    n = len(imgs)
    cols = min(4, n); rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2 * Ly / Lx))
    axes = np.atleast_1d(axes).ravel()
    for ax, (li, cured, fc) in zip(axes, imgs):
        ax.imshow(cured.T[::-1], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"layer {li}  ({fc*100:.0f}% cured)", fontsize=8)
        ax.axis("off")
    for ax in axes[len(imgs):]:
        ax.axis("off")
    fig.suptitle(f"Spinodal print slices (sample) — pore~{pore_mm*1000:.0f}um, "
                 f"{nxpx}x{nypx}px/layer, {nlayers} layers", fontsize=10)
    fig.tight_layout()
    montage = outdir / "_sample_montage.png"
    fig.savefig(montage, dpi=130)
    plt.close(fig)
    print(f"saved sample slices + montage in {outdir}")


if __name__ == "__main__":
    main()
