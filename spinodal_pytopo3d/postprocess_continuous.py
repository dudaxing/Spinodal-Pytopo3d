"""
Unified post-processor and **true layer-by-layer streaming 1-bit DLP/SLA
slicer** for continuous-angle spinodoid `.npz` designs.

Unlike `export_continuous_slices()` (which requires holding the full 3D print
volume in memory), `slice_continuous_layer()` / `stream_continuous_slices()`
evaluates ONE z-layer at a time using the exact same C^1 variance-normalized
continuous-angle GRF as `build_continuous_spinodoid_surface()`, with optional
CuPy GPU acceleration, protective boundary skin (`--skin-cells`), DFAM
printability audit (`--dfam-audit`), and binary STL export (`--save-stl`).

Usage:
  python -m spinodal_pytopo3d.postprocess_continuous \\
      spinodal_pytopo3d/results/cantilever_continuous_colab_l4.npz \\
      --mirror-y --dfam-audit --save-stl --slices --sample 8 --use-gpu
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.ndimage as ndi
import scipy.special as special

from spinodal_pytopo3d.continuous_fea import (
    _cone_amplitudes,
    _fibonacci_sphere,
    build_continuous_spinodoid_surface,
    export_continuous_stl,
    mirror_continuous_fields,
)
from spinodal_pytopo3d.dfam_audit import (
    apply_boundary_skin,
    audit_mesh_overhang,
    audit_voxel_printability,
    format_dfam_report,
)
from spinodal_pytopo3d.render_spinodal import (
    _dual_owners_and_ranges,
    _smoothstep,
    build_smooth_macro_field,
    global_phases,
    make_axis_coords,
    nearest_material_index_map,
    rotation,
    to_field_yxz,
)
from spinodal_pytopo3d.slice_print import _interp_inside, _save_1bit_png


def load_continuous_npz_fields(npz_path: str | Path) -> Tuple[Dict[str, np.ndarray], int, int, int, Dict]:
    """Load `(rho_bar, Frac, theta1, theta2, theta3, alpha, beta, gamma)`
    in `(nely, nelx, nelz)` layout from a continuous-angle `.npz` file."""
    raw = np.load(npz_path)
    nx, ny, nz = int(raw["nelx"]), int(raw["nely"]), int(raw["nelz"])
    keys = ("rho_bar", "Frac", "theta1", "theta2", "theta3", "alpha", "beta", "gamma")
    missing = [k for k in keys if k not in raw.files]
    if missing:
        raise ValueError(f"{npz_path} is missing continuous spinodoid fields: {missing}")
    fields = {k: to_field_yxz(raw[k], nx, ny, nz).astype(np.float32) for k in keys}
    meta = {k: raw[k] for k in raw.files if k not in keys}
    return fields, nx, ny, nz, meta


def _interp_sdf(sdf: np.ndarray, coords, xpx: np.ndarray, ypx: np.ndarray, zc_elem: float) -> np.ndarray:
    xc, yc, zc = coords
    sx, sy, sz = xc[1] - xc[0], yc[1] - yc[0], zc[1] - zc[0]
    II, JJ = np.meshgrid((xpx - xc[0]) / sx, (ypx - yc[0]) / sy, indexing="ij")
    KK = np.full(II.shape, (zc_elem - zc[0]) / sz, dtype=np.float64)
    return ndi.map_coordinates(sdf, [II, JJ, KK], order=1, mode="nearest").astype(np.float32)


def slice_continuous_layer(
    zc_elem: float,
    xpx: np.ndarray,
    ypx: np.ndarray,
    fields: Dict[str, np.ndarray],
    nearest: np.ndarray,
    base_vecs: np.ndarray,
    kappa: float,
    phases: np.ndarray,
    sdf: np.ndarray,
    sdf_coords: Tuple[np.ndarray, np.ndarray, np.ndarray],
    leakage: float = 0.15,
    skin_cells: float = 0.0,
    use_gpu: bool = False,
    cell_cache: Optional[Dict] = None,
) -> np.ndarray:
    """Evaluate a SINGLE 2D layer `(len(xpx), len(ypx))` boolean mask of a
    spatially varying continuous-angle spinodoid at height `z = zc_elem`
    without allocating a 3D print volume (O(nxpx * nypx) memory)."""
    macro_val = _interp_sdf(sdf, sdf_coords, xpx, ypx, zc_elem)
    inside = macro_val <= 0.0
    cured = np.zeros((len(xpx), len(ypx)), dtype=bool)
    if not inside.any():
        return cured

    # Skin region: unconditionally solid where -skin_cells <= macro_val <= 0
    if skin_cells > 0.0:
        in_skin = inside & (macro_val >= -float(skin_cells))
        cured[in_skin] = True
        need_micro = inside & ~in_skin
    else:
        need_micro = inside

    if not need_micro.any():
        return cured

    ny, nx, nz = fields["Frac"].shape
    n_waves = int(base_vecs.shape[0])
    cos_p = np.cos(phases).astype(np.float32)
    sin_p = np.sin(phases).astype(np.float32)
    kappa32 = np.float32(kappa)
    sqrt2 = np.float32(math.sqrt(2.0))
    cache = cell_cache if cell_cache is not None else {}

    def _get_cell(py: int, px: int, pz: int):
        key = (py, px, pz)
        val = cache.get(key)
        if val is None:
            R = rotation(
                float(fields["alpha"][py, px, pz]),
                float(fields["beta"][py, px, pz]),
                float(fields["gamma"][py, px, pz]),
            )
            vecs = (base_vecs @ R.T).astype(np.float32)
            amps = _cone_amplitudes(
                base_vecs,
                float(fields["theta1"][py, px, pz]),
                float(fields["theta2"][py, px, pz]),
                float(fields["theta3"][py, px, pz]),
                leakage=leakage,
            )
            fr = float(np.clip(fields["Frac"][py, px, pz], 0.05, 0.95))
            val = (vecs, amps, fr)
            cache[key] = val
        return val

    act_i, act_j = np.nonzero(need_micro)
    px_a = xpx[act_i].astype(np.float32)
    py_a = ypx[act_j].astype(np.float32)
    pz_a = np.full(act_i.size, np.float32(zc_elem), dtype=np.float32)

    dx0 = np.clip(np.floor(px_a - 0.5).astype(np.int32), 0, nx - 1)
    dy0 = np.clip(np.floor(py_a - 0.5).astype(np.int32), 0, ny - 1)
    dz0_s = int(np.clip(math.floor(zc_elem - 0.5), 0, nz - 1))
    dx1 = np.minimum(dx0 + 1, nx - 1)
    dy1 = np.minimum(dy0 + 1, ny - 1)
    dz1_s = min(dz0_s + 1, nz - 1)

    sx = _smoothstep(np.clip(px_a - (dx0 + 0.5), 0.0, 1.0)).astype(np.float32)
    sy = _smoothstep(np.clip(py_a - (dy0 + 0.5), 0.0, 1.0)).astype(np.float32)
    tz = float(np.clip(zc_elem - (dz0_s + 0.5), 0.0, 1.0))
    sz_s = np.float32(tz * tz * (3.0 - 2.0 * tz))
    wx0, wx1 = np.float32(1.0) - sx, sx
    wy0, wy1 = np.float32(1.0) - sy, sy
    wz0, wz1 = np.float32(1.0) - sz_s, sz_s

    z_pairs = [(dz0_s, wz0), (dz1_s, wz1)] if dz1_s > dz0_s else [(dz0_s, np.float32(1.0))]
    corners = []
    for cx_c, wx_c in ((dx0, wx0), (dx1, wx1)):
        for cy_c, wy_c in ((dy0, wy0), (dy1, wy1)):
            wxy = wx_c * wy_c
            for cz_s, wz_c in z_pairs:
                corners.append((cx_c, cy_c, cz_s, wxy * wz_c))

    # Build compact owner lookup restricted to the two z-planes dz0_s, dz1_s
    z_slice_ids = sorted({dz0_s, dz1_s})
    owner_flat_z = {}
    uniq_set = set()
    for zs_i in z_slice_ids:
        oy = nearest[0, :, :, zs_i].astype(np.int32)
        ox = nearest[1, :, :, zs_i].astype(np.int32)
        oz = nearest[2, :, :, zs_i].astype(np.int32)
        of = oy * (nx * nz) + ox * nz + oz
        owner_flat_z[zs_i] = of
        uniq_set.update(np.unique(of).tolist())

    uniq_owners = np.array(sorted(uniq_set), dtype=np.int32)
    compact_z = {zs_i: np.searchsorted(uniq_owners, of).astype(np.int32)
                 for zs_i, of in owner_flat_z.items()}

    n_own = uniq_owners.size
    vecs_tab = np.empty((n_own, n_waves, 3), dtype=np.float32)
    amps_tab = np.empty((n_own, n_waves), dtype=np.float32)
    frac_tab = np.empty(n_own, dtype=np.float32)
    for ci, fid in enumerate(uniq_owners):
        oy = int(fid // (nx * nz))
        rem = int(fid - oy * (nx * nz))
        ox = rem // nz
        oz = rem - ox * nz
        v_c, a_c, fr_c = _get_cell(oy, ox, oz)
        vecs_tab[ci] = v_c
        amps_tab[ci] = a_c
        frac_tab[ci] = fr_c

    pts_all = np.column_stack([px_a, py_a, pz_a])
    n_act = act_i.size
    vals_all = np.empty(n_act, dtype=np.float32)

    gpu_done = False
    if use_gpu:
        try:
            import cupy as cp
            vecs_g = cp.asarray(vecs_tab)
            amps_g = cp.asarray(amps_tab)
            frac_g = cp.asarray(frac_tab)
            cos_p_g = cp.asarray(cos_p)
            sin_p_g = cp.asarray(sin_p)
            batch = 32768
            for s0 in range(0, n_act, batch):
                s1 = min(s0 + batch, n_act)
                b_n = s1 - s0
                pts_g = cp.asarray(pts_all[s0:s1])
                C_g = cp.zeros((b_n, n_waves), dtype=cp.float32)
                S_g = cp.zeros((b_n, n_waves), dtype=cp.float32)
                fr_g = cp.zeros(b_n, dtype=cp.float32)
                for cx_c, cy_c, cz_s, w_c in corners:
                    cid = cp.asarray(compact_z[cz_s][cy_c[s0:s1], cx_c[s0:s1]])
                    wg = cp.asarray(w_c[s0:s1])
                    fr_g += wg * frac_g[cid]
                    vc = vecs_g[cid]
                    th = cp.einsum("bi,bwi->bw", pts_g, vc) * kappa32
                    wa = wg[:, None] * amps_g[cid]
                    C_g += wa * cp.cos(th)
                    S_g += wa * cp.sin(th)
                phi_raw_g = C_g @ cos_p_g - S_g @ sin_p_g
                var_g = cp.sum(C_g * C_g + S_g * S_g, axis=1)
                phi_np = cp.asnumpy((phi_raw_g * sqrt2) / cp.sqrt(cp.maximum(var_g, cp.float32(1e-8))))
                fr_np = np.clip(cp.asnumpy(fr_g), np.float32(1e-5), np.float32(1.0 - 1e-5))
                cut_np = (sqrt2 * special.erfinv(2.0 * fr_np - 1.0)).astype(np.float32)
                vals_all[s0:s1] = phi_np - cut_np
            gpu_done = True
        except Exception as exc:
            print(f"[slice_cont:gpu] fallback to CPU ({exc})")

    if not gpu_done:
        batch = 8192
        for s0 in range(0, n_act, batch):
            s1 = min(s0 + batch, n_act)
            b_n = s1 - s0
            pts_b = pts_all[s0:s1]
            C = np.zeros((b_n, n_waves), dtype=np.float32)
            S = np.zeros((b_n, n_waves), dtype=np.float32)
            fr_b = np.zeros(b_n, dtype=np.float32)
            for cx_c, cy_c, cz_s, w_c in corners:
                cid = compact_z[cz_s][cy_c[s0:s1], cx_c[s0:s1]]
                wb = w_c[s0:s1]
                fr_b += wb * frac_tab[cid]
                vc = vecs_tab[cid]                                # (b_n, n_waves, 3)
                th = np.einsum("bi,bwi->bw", pts_b, vc) * kappa32
                wa = wb[:, None] * amps_tab[cid]
                C += wa * np.cos(th)
                S += wa * np.sin(th)
            phi_raw = C @ cos_p - S @ sin_p
            var = np.sum(C * C + S * S, axis=1)
            phi = (phi_raw * sqrt2) / np.sqrt(np.maximum(var, np.float32(1e-8)))
            fr_c = np.clip(fr_b, np.float32(1e-5), np.float32(1.0 - 1e-5))
            cut = (sqrt2 * special.erfinv(2.0 * fr_c - 1.0)).astype(np.float32)
            vals_all[s0:s1] = phi - cut

    cured[act_i, act_j] = vals_all <= 0.0
    return cured


def stream_continuous_slices(
    fields: Dict[str, np.ndarray],
    out_dir: str | Path,
    element_mm: float = 2.0,
    pixel_um: float = 50.0,
    layer_um: float = 50.0,
    m_wave: float = 1.35,
    n_waves: int = 192,
    seed: int = 42,
    leakage: float = 0.15,
    thresh: float = 0.5,
    macro_spc: int = 5,
    macro_sigma: float = 0.35,
    skin_cells: float = 0.0,
    sample: int = 8,
    use_gpu: bool = False,
) -> Dict:
    """Stream 1-bit monochrome PNG DLP/SLA slices directly to `out_dir`."""
    ny, nx, nz = fields["rho_bar"].shape
    mask = fields["rho_bar"] >= thresh
    nearest = nearest_material_index_map(mask)

    px = pixel_um / 1000.0
    lh = layer_um / 1000.0
    Lx, Ly, Lz = nx * element_mm, ny * element_mm, nz * element_mm
    nxpx, nypx, nlayers = max(1, round(Lx / px)), max(1, round(Ly / px)), max(1, round(Lz / lh))
    xpx = (np.arange(nxpx, dtype=np.float32) + 0.5) / nxpx * nx
    ypx = (np.arange(nypx, dtype=np.float32) + 0.5) / nypx * ny

    xc = make_axis_coords(nx, macro_spc, 0.5)
    yc = make_axis_coords(ny, macro_spc, 0.5)
    zc = make_axis_coords(nz, macro_spc, 0.5)
    sdf = build_smooth_macro_field(mask, xc, yc, zc, macro_spc, macro_sigma, volume_correct=True)
    sdf_coords = (xc, yc, zc)

    base_vecs = _fibonacci_sphere(n_waves, seed=seed)
    phases = global_phases(seed, n_waves)
    kappa = 2.0 * math.pi * m_wave
    cell_cache = {}

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if sample and sample > 0:
        layer_ids = sorted(set(int(round(v)) for v in np.linspace(0.12, 0.88, sample) * (nlayers - 1)))
    else:
        layer_ids = list(range(nlayers))

    t0 = time.perf_counter()
    imgs = []
    for li in layer_ids:
        zc_elem = (li + 0.5) / nlayers * nz
        cured = slice_continuous_layer(
            zc_elem, xpx, ypx, fields, nearest, base_vecs, kappa, phases,
            sdf, sdf_coords, leakage=leakage, skin_cells=skin_cells,
            use_gpu=use_gpu, cell_cache=cell_cache,
        )
        fn = out_path / f"layer_{li:04d}.png"
        _save_1bit_png(fn, cured)
        imgs.append((li, cured, float(cured.mean())))

    montage_path = out_path / "_montage.png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = len(imgs)
        cols = min(4, max(1, n))
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, max(2.2, rows * 3.0 * Ly / max(Lx, 1e-6))))
        axes = np.atleast_1d(axes).ravel()
        for ax, (li, cured, fc) in zip(axes, imgs):
            ax.imshow(cured.T[::-1], cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"layer {li} ({fc*100:.1f}%)", fontsize=8)
            ax.axis("off")
        for ax in axes[n:]:
            ax.axis("off")
        fig.suptitle(f"Continuous-Spinodoid Streaming 1-bit Slices ({nxpx}x{nypx} px, {nlayers} layers)", fontsize=9)
        fig.tight_layout()
        fig.savefig(montage_path, dpi=130)
        plt.close(fig)
    except Exception:
        montage_path = None

    return dict(
        out_dir=str(out_path),
        n_layers_total=int(nlayers),
        n_layers_written=len(layer_ids),
        resolution_xy=(int(nxpx), int(nypx)),
        part_mm=(float(Lx), float(Ly), float(Lz)),
        montage=str(montage_path) if montage_path else None,
        elapsed_sec=float(time.perf_counter() - t0),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz", help="path to continuous-angle .npz result")
    p.add_argument("--mirror-y", action="store_true")
    p.add_argument("--mirror-x", action="store_true")
    p.add_argument("--spc", type=int, default=5, help="samples/cell for 3D STL & DFAM voxel audit")
    p.add_argument("--m-wave", type=float, default=1.35)
    p.add_argument("--n-waves", type=int, default=192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--element-mm", type=float, default=2.0, help="macro cell size (mm)")
    p.add_argument("--skin-cells", type=float, default=0.0,
                   help="protective solid boundary skin thickness in macro elements (0=off)")
    p.add_argument("--min-feature-mm", type=float, default=0.5, help="DFAM min wall/strut threshold (mm)")
    p.add_argument("--overhang-deg", type=float, default=45.0, help="DFAM max self-supporting angle from vertical")
    p.add_argument("--save-stl", action="store_true", help="export watertight binary STL")
    p.add_argument("--dfam-audit", action="store_true", help="run voxel+mesh DFAM printability audit")
    p.add_argument("--slices", action="store_true", help="stream layer-by-layer 1-bit DLP/SLA PNG slices")
    p.add_argument("--slice-dir", default=None)
    p.add_argument("--pixel-um", type=float, default=50.0)
    p.add_argument("--layer-um", type=float, default=50.0)
    p.add_argument("--sample", type=int, default=8, help="number of representative slices (0=full stack)")
    p.add_argument("--use-gpu", action="store_true")
    args = p.parse_args()

    fields, nx, ny, nz, _ = load_continuous_npz_fields(args.npz)
    f_exp = mirror_continuous_fields(fields, mirror_y=args.mirror_y, mirror_x=args.mirror_x)
    ny_e, nx_e, nz_e = f_exp["rho_bar"].shape
    print(f"[postprocess] {args.npz} -> grid={nx_e}x{ny_e}x{nz_e} ({nx_e*args.element_mm:.1f}x"
          f"{ny_e*args.element_mm:.1f}x{nz_e*args.element_mm:.1f} mm)")

    if args.save_stl or args.dfam_audit:
        from skimage import measure
        verts, faces, spacing, mstats, (comb, xc, yc, zc) = build_continuous_spinodoid_surface(
            f_exp, spc=args.spc, m=args.m_wave, n_waves=args.n_waves, seed=args.seed,
            declutter=True, return_volume=True, use_gpu=args.use_gpu,
        )
        if args.skin_cells > 0.0:
            macro_sdf = build_smooth_macro_field(
                f_exp["rho_bar"] >= 0.5, xc, yc, zc, args.spc, 0.35, volume_correct=True
            )
            comb = apply_boundary_skin(macro_sdf, comb, args.skin_cells)
            pad = np.pad(comb, 1, mode="constant", constant_values=np.float32(0.5))
            verts, faces, _, _ = measure.marching_cubes(pad, level=0.0, spacing=(spacing,) * 3)
            verts[:, 0] += float(xc[0]) - spacing
            verts[:, 1] += float(yc[0]) - spacing
            verts[:, 2] += float(zc[0]) - spacing

        if args.dfam_audit:
            vox_rep = audit_voxel_printability(
                comb <= 0.0, voxel_mm=args.element_mm / args.spc, min_feature_mm=args.min_feature_mm
            )
            ov_rep = audit_mesh_overhang(
                verts * args.element_mm, faces, overhang_deg=args.overhang_deg
            )
            print(format_dfam_report(vox_rep, ov_rep))

        if args.save_stl:
            stl_path = str(Path(args.npz).with_suffix(".stl"))
            st = export_continuous_stl(verts, faces, stl_path, cell_size_mm=args.element_mm)
            print(f"[stl] {st['path']} ({st['size_mb']:.2f} MB, {st['n_faces']:,} faces, "
                  f"watertight={st['is_watertight']}, vol={st['volume_cm3']:.2f} cm^3)")

    if args.slices:
        sdir = args.slice_dir or (str(Path(args.npz).with_suffix("")) + "_stream_slices")
        srep = stream_continuous_slices(
            f_exp, sdir, element_mm=args.element_mm, pixel_um=args.pixel_um,
            layer_um=args.layer_um, m_wave=args.m_wave, n_waves=args.n_waves,
            seed=args.seed, skin_cells=args.skin_cells, sample=args.sample,
            use_gpu=args.use_gpu,
        )
        print(f"[slices] wrote {srep['n_layers_written']}/{srep['n_layers_total']} layers "
              f"({srep['resolution_xy'][0]}x{srep['resolution_xy'][1]} px) in {srep['elapsed_sec']:.2f}s -> {srep['out_dir']}")


if __name__ == "__main__":
    main()
