"""
General 3D design domain specification: analytical & voxel passive regions
(obstacles / keep-out voids and passive solid mounts) plus JSON-driven custom
supports and multi-loadcase boundary conditions.

All element masks follow the repo's Fortran column-major element order:
    e = iy + ix * nely + iz * (nelx * nely)
matching `SpinodalFEA` and `PyTopo3D`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _element_centers_flat(nelx: int, nely: int, nelz: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(xc, yc, zc)` element-center coordinates in Fortran element order."""
    yy, xx, zz = np.meshgrid(
        np.arange(nely, dtype=np.float64) + 0.5,
        np.arange(nelx, dtype=np.float64) + 0.5,
        np.arange(nelz, dtype=np.float64) + 0.5,
        indexing="ij",
    )
    return xx.ravel(order="F"), yy.ravel(order="F"), zz.ravel(order="F")


def _node_coords_flat(nelx: int, nely: int, nelz: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(xn, yn, zn)` node coordinates in Fortran node order matching PyTopo3D:
        nid = iy + ix * (nely + 1) + iz * (nelx + 1) * (nely + 1)
    """
    yy, xx, zz = np.meshgrid(
        np.arange(nely + 1, dtype=np.float64),
        np.arange(nelx + 1, dtype=np.float64),
        np.arange(nelz + 1, dtype=np.float64),
        indexing="ij",
    )
    return xx.ravel(order="F"), yy.ravel(order="F"), zz.ravel(order="F")


def box_mask(
    nelx: int, nely: int, nelz: int,
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float,
) -> np.ndarray:
    """Boolean mask of elements whose centers lie inside `[x0, x1] x [y0, y1] x [z0, z1]`."""
    xc, yc, zc = _element_centers_flat(nelx, nely, nelz)
    return (xc >= x0) & (xc <= x1) & (yc >= y0) & (yc <= y1) & (zc >= z0) & (zc <= z1)


def cylinder_mask(
    nelx: int, nely: int, nelz: int,
    axis: str,
    center: Sequence[float],
    radius: float,
    span: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Boolean mask of elements inside a circular cylinder aligned with `'x'`, `'y'`, or `'z'`.

    `center` is the 2D center in the plane perpendicular to `axis`:
      axis='x' -> center=(cy, cz), span=[x0, x1]
      axis='y' -> center=(cx, cz), span=[y0, y1]
      axis='z' -> center=(cx, cy), span=[z0, z1]
    """
    xc, yc, zc = _element_centers_flat(nelx, nely, nelz)
    ax = axis.lower()
    c0, c1 = float(center[0]), float(center[1])
    r2 = float(radius) ** 2
    if ax == "x":
        m = ((yc - c0) ** 2 + (zc - c1) ** 2) <= r2
        coord = xc
    elif ax == "y":
        m = ((xc - c0) ** 2 + (zc - c1) ** 2) <= r2
        coord = yc
    elif ax == "z":
        m = ((xc - c0) ** 2 + (yc - c1) ** 2) <= r2
        coord = zc
    else:
        raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")
    if span is not None:
        m = m & (coord >= float(span[0])) & (coord <= float(span[1]))
    return m


def sphere_mask(
    nelx: int, nely: int, nelz: int,
    center: Sequence[float],
    radius: float,
) -> np.ndarray:
    """Boolean mask of elements whose centers lie inside a 3D sphere."""
    xc, yc, zc = _element_centers_flat(nelx, nely, nelz)
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    return ((xc - cx) ** 2 + (yc - cy) ** 2 + (zc - cz) ** 2) <= float(radius) ** 2


def mask_from_npy(path: str | Path, nelx: int, nely: int, nelz: int) -> np.ndarray:
    """Load a boolean element mask from `.npy` of shape `(nele,)`, `(nely,nelx,nelz)`,
    or `(nelx,nely,nelz)` into flat Fortran element order."""
    arr = np.asarray(np.load(path), dtype=bool)
    nele = nelx * nely * nelz
    if arr.ndim == 1 and arr.size == nele:
        return arr.copy()
    if arr.shape == (nely, nelx, nelz):
        return arr.ravel(order="F")
    if arr.shape == (nelx, nely, nelz):
        return arr.transpose(1, 0, 2).ravel(order="F")
    raise ValueError(
        f"Mask shape {arr.shape} incompatible with grid (nelx={nelx}, nely={nely}, nelz={nelz})"
    )


def build_region_mask(
    nelx: int, nely: int, nelz: int,
    specs: Sequence[Dict],
    base_dir: Optional[Path] = None,
) -> np.ndarray:
    """Union of analytical/file region specs into a flat Fortran boolean mask.

    Supported spec dicts:
      {"type": "box", "bounds": [x0, x1, y0, y1, z0, z1]}  (or "rel_bounds" in [0,1])
      {"type": "cylinder", "axis": "y", "center": [cx, cz], "radius": r, "span": [y0, y1]}
      {"type": "sphere", "center": [cx, cy, cz], "radius": r}
      {"type": "npy", "path": "mask.npy"}
    """
    mask = np.zeros(nelx * nely * nelz, dtype=bool)
    dims = (float(nelx), float(nely), float(nelz))
    for s in specs:
        kind = str(s["type"]).lower()
        if kind == "box":
            if "rel_bounds" in s:
                rx0, rx1, ry0, ry1, rz0, rz1 = [float(v) for v in s["rel_bounds"]]
                b = (rx0 * nelx, rx1 * nelx, ry0 * nely, ry1 * nely, rz0 * nelz, rz1 * nelz)
            else:
                b = [float(v) for v in s["bounds"]]
            m = box_mask(nelx, nely, nelz, *b)
        elif kind == "cylinder":
            ax = str(s["axis"]).lower()
            perp_dims = {"x": (nely, nelz), "y": (nelx, nelz), "z": (nelx, nely)}
            if ax not in perp_dims:
                raise ValueError(f"cylinder axis must be 'x', 'y', or 'z', got {ax!r}")
            d0, d1 = perp_dims[ax]
            if "rel_center" in s:
                rc = [float(v) for v in s["rel_center"]]
                center = (rc[0] * d0, rc[1] * d1)
            else:
                center = [float(v) for v in s["center"]]
            if "rel_radius" in s:
                radius = float(s["rel_radius"]) * min(d0, d1)
            else:
                radius = float(s["radius"])
            span = s.get("span")
            if span is None and "rel_span" in s:
                scale = dims[{"x": 0, "y": 1, "z": 2}[ax]]
                span = [float(s["rel_span"][0]) * scale, float(s["rel_span"][1]) * scale]
            m = cylinder_mask(nelx, nely, nelz, ax, center, radius, span=span)
        elif kind == "sphere":
            if "rel_center" in s:
                rc = [float(v) for v in s["rel_center"]]
                center = (rc[0] * nelx, rc[1] * nely, rc[2] * nelz)
            else:
                center = [float(v) for v in s["center"]]
            if "rel_radius" in s:
                radius = float(s["rel_radius"]) * min(dims)
            else:
                radius = float(s["radius"])
            m = sphere_mask(nelx, nely, nelz, center, radius)
        elif kind == "npy":
            p = Path(s["path"])
            if not p.is_absolute() and base_dir is not None:
                p = base_dir / p
            m = mask_from_npy(p, nelx, nely, nelz)
        else:
            raise ValueError(f"Unknown region type: {kind!r}")
        if s.get("subtract", False):
            mask &= ~m
        else:
            mask |= m
    return mask


def _resolve_node_box(spec: Dict, nelx: int, nely: int, nelz: int) -> np.ndarray:
    xn, yn, zn = _node_coords_flat(nelx, nely, nelz)
    tol = float(spec.get("tol", 1e-6))
    if "rel_box" in spec:
        rx0, rx1, ry0, ry1, rz0, rz1 = [float(v) for v in spec["rel_box"]]
        x0, x1 = rx0 * nelx, rx1 * nelx
        y0, y1 = ry0 * nely, ry1 * nely
        z0, z1 = rz0 * nelz, rz1 * nelz
    else:
        x0, x1, y0, y1, z0, z1 = [float(v) for v in spec["box"]]
    return (
        (xn >= x0 - tol) & (xn <= x1 + tol)
        & (yn >= y0 - tol) & (yn <= y1 + tol)
        & (zn >= z0 - tol) & (zn <= z1 + tol)
    )


def build_bc_from_spec(
    nelx: int, nely: int, nelz: int,
    supports: Sequence[Dict],
    loadcases: Sequence[Dict],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct `(F, freedofs0, load_weights)` from JSON-style BC specs.

    `supports`: list of `{"box"|"rel_box": [x0,x1,y0,y1,z0,z1], "dofs": ["x","y","z"]}`
    `loadcases`: list of `{"weight": 1.0, "loads": [{"box"|"rel_box": [...], "force": [fx,fy,fz], "distribute": true}]}`
    """
    nnodes = (nelx + 1) * (nely + 1) * (nelz + 1)
    ndof = 3 * nnodes
    dof_map = {"x": 0, "y": 1, "z": 2, "0": 0, "1": 1, "2": 2}

    fixed = np.zeros(ndof, dtype=bool)
    for sup in supports:
        nids = np.flatnonzero(_resolve_node_box(sup, nelx, nely, nelz))
        if nids.size == 0:
            raise ValueError(f"Support spec matched 0 nodes: {sup}")
        dofs = sup.get("dofs", ["x", "y", "z"])
        for d in dofs:
            axis = dof_map[str(d).lower()]
            fixed[3 * nids + axis] = True
    if not np.any(fixed):
        raise ValueError("Supports fixed 0 DOFs; stiffness matrix would be singular")
    freedofs0 = np.flatnonzero(~fixed)

    n_lc = max(len(loadcases), 1)
    F = np.zeros((ndof, n_lc), dtype=np.float64)
    weights = np.ones(n_lc, dtype=np.float64)
    for lc_i, lc in enumerate(loadcases):
        weights[lc_i] = float(lc.get("weight", 1.0))
        for ld in lc.get("loads", []):
            nids = np.flatnonzero(_resolve_node_box(ld, nelx, nely, nelz))
            if nids.size == 0:
                raise ValueError(f"Load spec matched 0 nodes: {ld}")
            fvec = np.asarray(ld["force"], dtype=np.float64).ravel()
            if fvec.size != 3:
                raise ValueError(f"Load force must have 3 components, got {fvec}")
            scale = (1.0 / nids.size) if ld.get("distribute", True) else 1.0
            for ax in range(3):
                if fvec[ax] != 0.0:
                    F[3 * nids + ax, lc_i] += fvec[ax] * scale

    if n_lc == 1:
        return F[:, 0], freedofs0, weights
    return F, freedofs0, weights


def load_domain_config(
    json_path: str | Path,
    nelx: Optional[int] = None,
    nely: Optional[int] = None,
    nelz: Optional[int] = None,
) -> Dict:
    """Load a JSON general-domain configuration defining passive solids,
    passive void obstacles (keep-out zones), and optional custom supports/loads.

    Example JSON:
    ```json
    {
      "nelx": 36, "nely": 8, "nelz": 16,
      "passive_void": [
        {"type": "cylinder", "axis": "y", "rel_center": [0.45, 0.5], "rel_radius": 0.2}
      ],
      "passive_solid": [
        {"type": "box", "rel_bounds": [0.95, 1.0, 0.0, 1.0, 0.35, 0.65]}
      ],
      "passive_frac_value": 0.7
    }
    ```
    """
    p = Path(json_path)
    cfg = json.loads(p.read_text(encoding="utf-8"))
    nx = int(nelx if nelx is not None else cfg["nelx"])
    ny = int(nely if nely is not None else cfg["nely"])
    nz = int(nelz if nelz is not None else cfg["nelz"])
    nele = nx * ny * nz

    passive_void = (
        build_region_mask(nx, ny, nz, cfg["passive_void"], base_dir=p.parent)
        if cfg.get("passive_void") else np.zeros(nele, dtype=bool)
    )
    passive_solid = (
        build_region_mask(nx, ny, nz, cfg["passive_solid"], base_dir=p.parent)
        if cfg.get("passive_solid") else np.zeros(nele, dtype=bool)
    )
    # Void obstacles take precedence over passive solid if overlapping
    passive_solid = passive_solid & ~passive_void

    has_custom_bc = bool(cfg.get("supports") and cfg.get("loadcases"))
    F, freedofs0, load_weights = None, None, None
    if has_custom_bc:
        F, freedofs0, load_weights = build_bc_from_spec(
            nx, ny, nz, cfg["supports"], cfg["loadcases"]
        )

    return dict(
        nelx=nx, nely=ny, nelz=nz,
        passive_void=passive_void,
        passive_solid=passive_solid,
        passive_frac_value=cfg.get("passive_frac_value", None),
        has_custom_bc=has_custom_bc,
        F=F, freedofs0=freedofs0, load_weights=load_weights,
        raw=cfg,
    )
