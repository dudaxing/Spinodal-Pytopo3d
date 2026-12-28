"""
Design for Additive Manufacturing (DFAM) printability audit and geometry
conditioning for 3D spinodal / continuous-spinodoid microstructures.

Checks performed:
  1. Solid connectivity & floating-island voxel fraction (6-connectivity).
  2. Trapped-resin / enclosed-void cavity detection (exterior flood-fill from
     all 6 bounding faces — essential for SLA/DLP/SLS powder/resin drainage).
  3. Local minimum wall / strut thickness distribution via 3D Euclidean
     Distance Transform (`scipy.ndimage.distance_transform_edt`) evaluated on
     the 3D medial ridge of the solid phase.
  4. Mesh overhang surface-area audit (`overhang_deg` measured from vertical
     build axis, excluding build-plate contact faces).
  5. Optional protective boundary-skin CSG union (`apply_boundary_skin`) so
     delicate open-cell pores on the outer macro envelope are sealed or
     reinforced against surface handling / post-cure warping.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import scipy.ndimage as ndi


def apply_boundary_skin(
    macro_sdf: np.ndarray,
    micro_sdf: np.ndarray,
    skin_cells: float,
) -> np.ndarray:
    """Combine `macro_sdf` and `micro_sdf` with a solid protective outer skin of
    thickness `skin_cells` (in macro element units, solid <= 0 convention).

    - Outside (`macro_sdf > 0`): void (`> 0`).
    - Within skin (`-skin_cells <= macro_sdf <= 0`): solid (`<= 0`).
    - Deep interior (`macro_sdf < -skin_cells`): spinodoid intersection
      `max(macro_sdf, micro_sdf)`.
    """
    base = np.maximum(macro_sdf, micro_sdf)
    if skin_cells <= 0.0:
        return base
    skin_sdf = np.maximum(macro_sdf, -(macro_sdf + np.float32(skin_cells)))
    return np.minimum(base, skin_sdf)


def audit_voxel_printability(
    solid_xyz: np.ndarray,
    voxel_mm: float = 0.2,
    min_feature_mm: float = 0.5,
    return_masks: bool = False,
) -> Dict:
    """Comprehensive 3D voxel DFAM audit for resin (SLA/DLP) & powder-bed AM.

    Parameters
    ----------
    solid_xyz      : 3D bool array `(nx, ny, nz)` where `True` = solid material.
    voxel_mm       : isotropic voxel edge length in millimeters.
    min_feature_mm : printer minimum reliable wall/strut thickness (mm).
    return_masks   : if True, also include `trapped_void_mask` and `edt_mm`.
    """
    solid = np.asarray(solid_xyz, dtype=bool)
    if solid.ndim != 3:
        raise ValueError(f"Expected 3D boolean array, got shape {solid.shape}")
    vox_mm = float(voxel_mm)
    vox_vol_mm3 = vox_mm ** 3
    struct6 = ndi.generate_binary_structure(3, 1)

    # 1. Solid connectivity & floating islands
    lbl_s, n_solid_comp = ndi.label(solid, structure=struct6)
    n_solid_vox = int(solid.sum())
    if n_solid_comp > 0:
        counts_s = np.bincount(lbl_s.ravel())
        counts_s[0] = 0
        largest_s = int(np.max(counts_s))
        floater_vox = n_solid_vox - largest_s
        floater_pct = 100.0 * floater_vox / max(n_solid_vox, 1)
    else:
        floater_vox = 0
        floater_pct = 0.0

    # 2. Trapped-resin / enclosed-void cavities via 6-connected exterior reachability
    void = ~solid
    lbl_v, n_void_comp = ndi.label(void, structure=struct6)
    if n_void_comp > 0:
        # Collect all void component labels touching any of the 6 domain faces
        boundary_labels = set()
        boundary_labels.update(np.unique(lbl_v[0, :, :]).tolist())
        boundary_labels.update(np.unique(lbl_v[-1, :, :]).tolist())
        boundary_labels.update(np.unique(lbl_v[:, 0, :]).tolist())
        boundary_labels.update(np.unique(lbl_v[:, -1, :]).tolist())
        boundary_labels.update(np.unique(lbl_v[:, :, 0]).tolist())
        boundary_labels.update(np.unique(lbl_v[:, :, -1]).tolist())
        boundary_labels.discard(0)

        ext_lut = np.zeros(n_void_comp + 1, dtype=bool)
        if boundary_labels:
            ext_lut[list(boundary_labels)] = True
        trapped_lut = ~ext_lut
        trapped_lut[0] = False

        counts_v = np.bincount(lbl_v.ravel(), minlength=n_void_comp + 1)
        trapped_ids = np.flatnonzero(trapped_lut)
        n_trapped = int(trapped_ids.size)
        trapped_vox = int(counts_v[trapped_ids].sum()) if n_trapped > 0 else 0
        max_cavity_vox = int(counts_v[trapped_ids].max()) if n_trapped > 0 else 0
        trapped_mask = trapped_lut[lbl_v] if return_masks else None
    else:
        n_trapped = 0
        trapped_vox = 0
        max_cavity_vox = 0
        trapped_mask = np.zeros_like(solid, dtype=bool) if return_masks else None

    trapped_pct_of_solid = 100.0 * trapped_vox / max(n_solid_vox, 1)

    # 3. Minimum wall / strut thickness via 3D EDT medial ridge
    # Pad by 1 void voxel so features touching domain boundaries get accurate EDT
    solid_pad = np.pad(solid, 1, mode="constant", constant_values=False)
    edt_pad = ndi.distance_transform_edt(solid_pad)
    edt = edt_pad[1:-1, 1:-1, 1:-1]

    if n_solid_vox > 0:
        # Medial ridge: solid voxels that are local maxima of EDT in 3x3x3 neighborhood
        local_max = ndi.maximum_filter(edt, size=3, mode="constant", cval=0.0)
        medial = solid & (edt >= local_max - 1e-6) & (edt > 0.0)
        if not np.any(medial):
            medial = solid
        # Discrete voxel EDT center-to-boundary correction:
        # slab of thickness T has medial peak (T+1)/2 for odd T and T/2 for even T -> 2*edt - 0.5
        thick_vox = np.maximum(2.0 * edt[medial] - 0.5, 1.0)
        thick_mm = thick_vox * vox_mm
        min_thick_mm = float(np.min(thick_mm))
        p05_thick_mm = float(np.percentile(thick_mm, 5.0))
        med_thick_mm = float(np.median(thick_mm))
        pct_thin = float(100.0 * np.mean(thick_mm < float(min_feature_mm)))
    else:
        min_thick_mm = p05_thick_mm = med_thick_mm = 0.0
        pct_thin = 0.0

    report = dict(
        shape=tuple(int(s) for s in solid.shape),
        voxel_mm=vox_mm,
        min_feature_mm=float(min_feature_mm),
        solid_vox=n_solid_vox,
        solid_vol_cm3=float(n_solid_vox * vox_vol_mm3 / 1000.0),
        n_solid_components=int(n_solid_comp),
        floater_vox=int(floater_vox),
        floater_pct=float(floater_pct),
        n_trapped_cavities=n_trapped,
        trapped_void_vox=trapped_vox,
        trapped_void_mm3=float(trapped_vox * vox_vol_mm3),
        max_cavity_mm3=float(max_cavity_vox * vox_vol_mm3),
        trapped_pct_of_solid=float(trapped_pct_of_solid),
        min_thickness_mm=min_thick_mm,
        p05_thickness_mm=p05_thick_mm,
        median_thickness_mm=med_thick_mm,
        pct_below_min_feature=pct_thin,
    )
    if return_masks:
        report["trapped_void_mask"] = trapped_mask
        report["edt_mm"] = edt * vox_mm
    return report


def audit_mesh_overhang(
    verts: np.ndarray,
    faces: np.ndarray,
    overhang_deg: float = 45.0,
    build_dir: Sequence[float] = (0.0, 0.0, 1.0),
    plate_tol_mm: Optional[float] = None,
) -> Dict:
    """Audit unsupported downward-facing triangle overhang area on a surface mesh.

    Convention: `overhang_deg` is the maximum self-supporting angle measured
    from the vertical build axis (standard slicer convention, default 45 deg).
    A downward-facing triangle with normal `n` is unsupported when:
        -(n . b_hat) > sin(radians(overhang_deg))
    and its centroid is above the build plate (`z > z_min + plate_tol`).
    """
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if f.size == 0:
        return dict(
            overhang_deg=float(overhang_deg),
            n_faces=0,
            overhang_faces=0,
            total_area=0.0,
            overhang_area=0.0,
            overhang_area_pct=0.0,
        )
    b = np.asarray(build_dir, dtype=np.float64)
    b = b / np.maximum(np.linalg.norm(b), 1e-12)

    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * dbl_area
    normals = cross / np.maximum(dbl_area[:, None], 1e-30)

    # Ensure outward normal orientation if volume is inverted
    centroids = (v0 + v1 + v2) / 3.0
    signed_vol6 = float(np.sum(np.einsum("ij,ij->i", v0, cross)))
    if signed_vol6 < 0.0:
        normals = -normals

    proj_b = centroids @ b
    b_min = float(np.min(v @ b))
    if plate_tol_mm is None:
        span_b = float(np.max(v @ b) - b_min)
        plate_tol = max(1e-3 * span_b, 1e-6)
    else:
        plate_tol = float(plate_tol_mm)

    thresh = float(np.sin(np.radians(overhang_deg)))
    downward = -(normals @ b)
    is_overhang = (downward > thresh) & (proj_b > b_min + plate_tol) & (areas > 0.0)

    tot_area = float(np.sum(areas))
    ov_area = float(np.sum(areas[is_overhang]))
    return dict(
        overhang_deg=float(overhang_deg),
        n_faces=int(f.shape[0]),
        overhang_faces=int(np.sum(is_overhang)),
        total_area=tot_area,
        overhang_area=ov_area,
        overhang_area_pct=float(100.0 * ov_area / max(tot_area, 1e-30)),
    )


def format_dfam_report(vox_rep: Dict, overhang_rep: Optional[Dict] = None) -> str:
    """Format a compact, readable DFAM printability summary."""
    lines = [
        f"[DFAM] voxel={vox_rep['voxel_mm']:.3f} mm | solid={vox_rep['solid_vol_cm3']:.2f} cm^3 "
        f"| comps={vox_rep['n_solid_components']} (floaters={vox_rep['floater_pct']:.2f}%)",
        f"  trapped resin cavities : {vox_rep['n_trapped_cavities']} "
        f"({vox_rep['trapped_void_mm3']:.2f} mm^3, {vox_rep['trapped_pct_of_solid']:.2f}% of solid, "
        f"max={vox_rep['max_cavity_mm3']:.2f} mm^3)",
        f"  wall/strut thickness   : min={vox_rep['min_thickness_mm']:.3f} mm, "
        f"p5={vox_rep['p05_thickness_mm']:.3f} mm, median={vox_rep['median_thickness_mm']:.3f} mm "
        f"({vox_rep['pct_below_min_feature']:.1f}% < {vox_rep['min_feature_mm']:.2f} mm)",
    ]
    if overhang_rep is not None:
        lines.append(
            f"  mesh overhang (>{overhang_rep['overhang_deg']:.0f} deg): "
            f"{overhang_rep['overhang_area_pct']:.2f}% of surface area "
            f"({overhang_rep['overhang_faces']:,}/{overhang_rep['n_faces']:,} faces)"
        )
    return "\n".join(lines)
