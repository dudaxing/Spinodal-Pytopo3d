"""
Half-domain symmetry gate: the `--symmetry half-y` model must be *exactly*
equivalent to the full-domain model for a symmetric structure.

A full domain (nelx x 2n x nelz) with the centered nodal tip load F and a
solid design is mirror-symmetric about the beam center plane, so the half
model (nelx x n x nelz, u_y = 0 on y=0, load F/2 on the plane) must produce
the identical displacement at the load node, to solver precision. This check
is independent of the density filter (uniform z), so it isolates the BC/load
bookkeeping of `build_cantilever_supports` / `tip_load_force`.

Run:  python -m spinodal_pytopo3d._sym_check
"""

from __future__ import annotations

import sys

import numpy as np

from spinodal_pytopo3d import run_cantilever as rc
from spinodal_pytopo3d.spinodal_fea import SpinodalFEA, SpinodalParams


def _solve(nelx, nely, nelz, sym, z_flat, frac_flat):
    ndof = 3 * (nelx + 1) * (nely + 1) * (nelz + 1)
    F = rc.tip_load_force(nelx, nely, nelz, ndof, sym)
    free, _ = rc.build_cantilever_supports(nelx, nely, nelz, ndof, sym)
    H, Hs = rc.build_filter(nelx, nely, nelz, max(1.5, nelx / 18.0),
                            mirror_y0=(sym == "half-y"))
    fea = SpinodalFEA(nelx, nely, nelz, F, free, H, Hs, spinodal_class="columnar")
    n = nelx * nely * nelz
    params = SpinodalParams(penal=3.0, beta=4.0, Emin=1e-4)
    out = fea.analyze(z_flat, frac_flat, np.zeros(n), np.zeros(n),
                      np.zeros(n), params)
    ldof = int(np.flatnonzero(np.abs(F) > 0)[0])
    return out["U"][ldof], out["c"]


def main():
    ok = True
    nx, ny_h, nz = 24, 6, 12
    n_h = nx * ny_h * nz
    n_f = nx * (2 * ny_h) * nz
    for frac, label in ((1.0, "uniform isotropic"), (0.5, "uniform columnar rho=0.5")):
        u_full, c_full = _solve(nx, 2 * ny_h, nz, "none", np.ones(n_f), np.full(n_f, frac))
        u_half, c_half = _solve(nx, ny_h, nz, "half-y", np.ones(n_h), np.full(n_h, frac))
        rel_u = abs(u_full - u_half) / abs(u_full)
        rel_c = abs(c_full - 2.0 * c_half) / abs(c_full)
        print(f"{label:26s}: u_rel={rel_u:.2e}  c_rel(full vs 2*half)={rel_c:.2e}")
        if rel_u > 1e-8 or rel_c > 1e-8:
            ok = False
            print("  FAIL: half-y uniform model not equivalent to full domain")

    # Non-uniform y-symmetric field: gates mirror_y0 filter + FEA end-to-end!
    rng = np.random.default_rng(7)
    z_h = rng.uniform(0.2, 0.9, (ny_h, nx, nz))
    f_h = rng.uniform(0.3, 0.7, (ny_h, nx, nz))
    z_f = np.concatenate([z_h[::-1, :, :], z_h], axis=0)
    f_f = np.concatenate([f_h[::-1, :, :], f_h], axis=0)
    u_full, c_full = _solve(nx, 2 * ny_h, nz, "none", z_f.ravel(order="F"), f_f.ravel(order="F"))
    u_half, c_half = _solve(nx, ny_h, nz, "half-y", z_h.ravel(order="F"), f_h.ravel(order="F"))
    rel_u = abs(u_full - u_half) / abs(u_full)
    rel_c = abs(c_full - 2.0 * c_half) / abs(c_full)
    print(f"{'non-uniform + mirror_y0':26s}: u_rel={rel_u:.2e}  c_rel(full vs 2*half)={rel_c:.2e}")
    if rel_u > 1e-8 or rel_c > 1e-8:
        ok = False
        print("  FAIL: half-y non-uniform filtered model not equivalent to full domain")

    # Quarter-symmetry 3D MBB beam equivalence (quarter vs full 2*nx x 2*ny x nz)
    from spinodal_pytopo3d import run_mbb as mbb

    qx, qy, qz = 12, 4, 6
    z_q = rng.uniform(0.3, 0.9, (qy, qx, qz))
    f_q = rng.uniform(0.3, 0.7, (qy, qx, qz))
    z_qy = np.concatenate([z_q[::-1, :, :], z_q], axis=0)
    z_qxy = np.concatenate([z_qy[:, ::-1, :], z_qy], axis=1)
    f_qy = np.concatenate([f_q[::-1, :, :], f_q], axis=0)
    f_qxy = np.concatenate([f_qy[:, ::-1, :], f_qy], axis=1)
    for lmode in ("line", "point"):
        nd_q = 3 * (qx + 1) * (qy + 1) * (qz + 1)
        nd_f = 3 * (2 * qx + 1) * (2 * qy + 1) * (qz + 1)
        Fq = mbb.build_mbb_force(qx, qy, qz, nd_q, "quarter", lmode)
        Ff = mbb.build_mbb_force(2 * qx, 2 * qy, qz, nd_f, "none", lmode)
        fr_q, _ = mbb.build_mbb_supports(qx, qy, qz, nd_q, "quarter")
        fr_f, _ = mbb.build_mbb_supports(2 * qx, 2 * qy, qz, nd_f, "none")
        Hq, Hsq = mbb.build_filter_fast(qx, qy, qz, 1.8, mirror_y0=True, mirror_x0=True)
        Hf, Hsf = mbb.build_filter_fast(2 * qx, 2 * qy, qz, 1.8)
        fea_q = SpinodalFEA(qx, qy, qz, Fq, fr_q, Hq, Hsq)
        fea_f = SpinodalFEA(2 * qx, 2 * qy, qz, Ff, fr_f, Hf, Hsf)
        nq, nf = qx * qy * qz, (2 * qx) * (2 * qy) * qz
        p = SpinodalParams(penal=3.0, beta=4.0, Emin=1e-4)
        oq = fea_q.analyze(z_q.ravel("F"), f_q.ravel("F"), np.zeros(nq), np.zeros(nq), np.zeros(nq), p)
        of = fea_f.analyze(z_qxy.ravel("F"), f_qxy.ravel("F"), np.zeros(nf), np.zeros(nf), np.zeros(nf), p)
        rel_cmbb = abs(of["c"] - 4.0 * oq["c"]) / abs(of["c"])
        print(f"MBB quarter vs full ({lmode:5s}): c_rel(full vs 4*quarter)={rel_cmbb:.2e}")
        if rel_cmbb > 1e-8:
            ok = False
            print(f"  FAIL: MBB quarter ({lmode}) not equivalent to full domain")

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
