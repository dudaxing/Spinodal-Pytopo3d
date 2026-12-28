"""
Export an optimized spinodal design (saved .npz) to STL and/or VTK.

* STL  — macro shape via PyTopo3D's marching-cubes `voxel_to_stl` (for printing/CAD).
* VTK  — legacy ASCII structured grid with per-cell scalars (V, Frac, rho_bar) and
         the columnar stiff-axis vector, so ParaView can render the density map and
         orientation *streamlines* (Glyph / Stream Tracer) — i.e. the paper's Fig. 5
         streamlines, but interactive.

Usage:
  python -m spinodal_pytopo3d.export spinodal_pytopo3d/results/cantilever_truss.npz
  python -m spinodal_pytopo3d.export <npz> --stl --vtk --thresh 0.5
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))

from spinodal_pytopo3d import spinodal_material as sm


def _to_3d(flat, nelx, nely, nelz):
    """Flat Fortran element vector (e=ely+elx*nely+elz*nelx*nely) -> arr[x,y,z]."""
    return np.asarray(flat).reshape(nelz, nelx, nely).transpose(1, 2, 0)


def _load(npz_path, mirror_y: bool = False, mirror_x: bool = False):
    d = np.load(npz_path)
    nelx, nely, nelz = int(d["nelx"]), int(d["nely"]), int(d["nelz"])
    has_thetas = all(k in d.files for k in ("theta1", "theta2", "theta3"))

    if not mirror_y and not mirror_x:
        fields = {
            "rho_bar": d["rho_bar"],
            "Frac": d["Frac"],
            "V": d["V"],
            "alpha": d["alpha"],
            "beta": d["beta"],
            "gamma": d["gamma"],
        }
        if has_thetas:
            for k in ("theta1", "theta2", "theta3"):
                fields[k] = d[k]
    else:
        from spinodal_pytopo3d.render_spinodal import mirror_fields_x, mirror_fields_y, to_field_yxz
        keys = ("rho_bar", "Frac", "alpha", "beta", "gamma")
        f_yxz = {k: to_field_yxz(d[k], nelx, nely, nelz) for k in keys}
        t_yxz = {k: to_field_yxz(d[k], nelx, nely, nelz) for k in ("theta1", "theta2", "theta3")} if has_thetas else {}
        if mirror_y:
            f_yxz = mirror_fields_y(f_yxz)
            for k in t_yxz:
                t_yxz[k] = np.concatenate([t_yxz[k][::-1, :, :], t_yxz[k]], axis=0)
            nely *= 2
        if mirror_x:
            f_yxz = mirror_fields_x(f_yxz)
            for k in t_yxz:
                t_yxz[k] = np.concatenate([t_yxz[k][:, ::-1, :], t_yxz[k]], axis=1)
            nelx *= 2
        fields = {k: f_yxz[k].ravel(order="F") for k in keys}
        fields["V"] = fields["rho_bar"] * fields["Frac"]
        for k in t_yxz:
            fields[k] = t_yxz[k].ravel(order="F")

    if has_thetas:
        from spinodal_pytopo3d.continuous_fea import classify_morphology
        fields["morphology_class"] = classify_morphology(
            fields["theta1"], fields["theta2"], fields["theta3"]
        ).astype(np.float32)

    axis = sm.stiff_axis(fields["alpha"], fields["beta"], fields["gamma"])  # (nele,3)
    return fields, nelx, nely, nelz, axis


def export_stl(npz_path, out_path=None, thresh=0.5, field="rho_bar",
               smooth_iterations=3, mirror_y: bool = False, mirror_x: bool = False):
    """Marching-cubes STL of the macro shape (presence field >= thresh)."""
    from pytopo3d.utils.export import voxel_to_stl

    fields, nelx, nely, nelz, _ = _load(npz_path, mirror_y=mirror_y, mirror_x=mirror_x)
    vol = _to_3d(fields[field], nelx, nely, nelz)
    out_path = out_path or npz_path.replace(".npz", ".stl")
    voxel_to_stl(vol.astype(float), out_path, level=thresh, padding=1,
                 smooth_mesh=smooth_iterations > 0, smooth_iterations=smooth_iterations)
    print(f"saved {out_path}")
    return out_path


def export_vtk(npz_path, out_path=None, mirror_y: bool = False, mirror_x: bool = False):
    """Legacy ASCII VTK (STRUCTURED_POINTS, cell data) with density, orientation,
    and (if present) continuous-angle morphology fields."""
    fields, nelx, nely, nelz, axis = _load(npz_path, mirror_y=mirror_y, mirror_x=mirror_x)
    nele = nelx * nely * nelz
    out_path = out_path or npz_path.replace(".npz", ".vtk")

    # VTK cell-data order is x-fastest; our fields are Fortran element order.
    def vtk_scalar(flat):
        return _to_3d(flat, nelx, nely, nelz).ravel(order="F")  # x fastest

    scalar_keys = ["V", "Frac", "rho_bar"]
    for extra in ("theta1", "theta2", "theta3", "morphology_class"):
        if extra in fields:
            scalar_keys.append(extra)
    ax = np.stack([_to_3d(axis[:, k], nelx, nely, nelz).ravel(order="F")
                   for k in range(3)], axis=1)  # (nele,3) in VTK order

    with open(out_path, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("spinodal multiscale design\n")
        f.write("ASCII\n")
        f.write("DATASET STRUCTURED_POINTS\n")
        f.write(f"DIMENSIONS {nelx + 1} {nely + 1} {nelz + 1}\n")
        f.write("ORIGIN 0 0 0\n")
        f.write("SPACING 1 1 1\n")
        f.write(f"CELL_DATA {nele}\n")
        for name in scalar_keys:
            arr = vtk_scalar(fields[name])
            f.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n")
            f.write("\n".join(f"{v:.5g}" for v in arr))
            f.write("\n")
        f.write("VECTORS stiff_axis float\n")
        f.write("\n".join(f"{x:.5g} {y:.5g} {z:.5g}" for x, y, z in ax))
        f.write("\n")
    print(f"saved {out_path}  (open in ParaView; fields={scalar_keys} + stiff_axis)")
    return out_path


def export_vti(npz_path, out_path=None, mirror_y: bool = False, mirror_x: bool = False):
    """Binary XML VTK ImageData (.vti) via PyVista (compact & fast for large meshes)."""
    import pyvista as pv

    fields, nelx, nely, nelz, axis = _load(npz_path, mirror_y=mirror_y, mirror_x=mirror_x)
    out_path = out_path or npz_path.replace(".npz", ".vti")

    def vtk_scalar(flat):
        return _to_3d(flat, nelx, nely, nelz).ravel(order="F").astype(np.float32)

    grid = pv.ImageData(dimensions=(nelx + 1, nely + 1, nelz + 1),
                        spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))
    for name in ("V", "Frac", "rho_bar", "theta1", "theta2", "theta3", "morphology_class"):
        if name in fields:
            grid.cell_data[name] = vtk_scalar(fields[name])
    grid.cell_data["stiff_axis"] = np.stack(
        [vtk_scalar(axis[:, k]) for k in range(3)], axis=1
    )
    grid.save(out_path, binary=True)
    print(f"saved {out_path}  (binary XML VTK ImageData)")
    return out_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz")
    p.add_argument("--stl", action="store_true", help="export STL (default if none given)")
    p.add_argument("--vtk", action="store_true", help="export legacy ASCII VTK")
    p.add_argument("--vti", action="store_true", help="export compressed binary VTI (PyVista)")
    p.add_argument("--mirror-y", action="store_true",
                   help="mirror a half-y symmetry result into full width before export")
    p.add_argument("--mirror-x", action="store_true",
                   help="mirror a half-x symmetry result across x=0 into full span (e.g. MBB beam)")
    p.add_argument("--thresh", type=float, default=0.5)
    p.add_argument("--field", default="rho_bar", choices=["rho_bar", "V"])
    args = p.parse_args()
    do_stl = args.stl or not (args.stl or args.vtk or args.vti)
    if do_stl:
        export_stl(args.npz, thresh=args.thresh, field=args.field,
                   mirror_y=args.mirror_y, mirror_x=args.mirror_x)
    if args.vtk:
        export_vtk(args.npz, mirror_y=args.mirror_y, mirror_x=args.mirror_x)
    if args.vti:
        export_vti(args.npz, mirror_y=args.mirror_y, mirror_x=args.mirror_x)


if __name__ == "__main__":
    main()
