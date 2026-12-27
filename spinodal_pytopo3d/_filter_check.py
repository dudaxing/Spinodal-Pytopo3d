"""Correctness gate for fast_filter.build_filter_fast.

The unambiguous reference is the brute-force triple loop (the MATLAB top3d
filter semantics, kept as a comment in pytopo3d.utils.filter). PyTopo3D's
KD-tree `build_filter` is compared too, but only as information: it builds the
KD-tree on centers raveled with z fastest while the integer-distance pruning
uses the y-fastest element order, so its candidate sets are only correct when
nely == nelz (the index mismatch is then a y<->z transposition, an isometry).
For nely != nelz (e.g. the paper's half-domain 180x30x60) it silently drops
true neighbors. All meshes used for results in this repo so far had
nely == nelz, so they are unaffected.

Run:  python -m spinodal_pytopo3d._filter_check
"""

from __future__ import annotations

import os
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))
from pytopo3d.utils.filter import build_filter  # noqa: E402

from spinodal_pytopo3d.fast_filter import build_filter_fast


def build_filter_slow(nelx, nely, nelz, rmin):
    """Brute-force reference (top3d semantics, y-fastest element order)."""
    nele = nelx * nely * nelz
    rows, cols, vals = [], [], []
    for k1 in range(nelz):
        for i1 in range(nelx):
            for j1 in range(nely):
                e1 = k1 * nelx * nely + i1 * nely + j1
                for k2 in range(nelz):
                    for i2 in range(nelx):
                        for j2 in range(nely):
                            d = np.sqrt(max((i1 - i2) ** 2 + (j1 - j2) ** 2
                                            + (k1 - k2) ** 2, 1e-12))
                            w = rmin - d
                            if w > 1e-9:
                                rows.append(e1)
                                cols.append(k2 * nelx * nely + i2 * nely + j2)
                                vals.append(w)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(nele, nele))
    Hs = np.asarray(H.sum(axis=1)).ravel()
    return H, Hs


def main():
    ok = True
    for nelx, nely, nelz, rmin in ((12, 6, 5, 1.5), (9, 7, 6, 2.6),
                                   (8, 4, 4, 8 / 36.0), (10, 5, 4, 3.0),
                                   (6, 6, 6, 2.2)):
        H_ref, Hs_ref = build_filter_slow(nelx, nely, nelz, rmin)
        H_new, Hs_new = build_filter_fast(nelx, nely, nelz, rmin)
        H_up, _ = build_filter(nelx, nely, nelz, rmin)
        dH = abs(H_ref - H_new).max()
        dHs = float(np.max(np.abs(Hs_ref - Hs_new)))
        d_up = abs(H_ref - H_up).max()
        sym = "==" if d_up < 1e-12 else "!="
        print(f"{nelx}x{nely}x{nelz} rmin={rmin:.2f}: nnz={H_new.nnz}  "
              f"max|dH|={dH:.2e}  max|dHs|={dHs:.2e}  "
              f"(upstream {sym} reference, ny==nz: {nely == nelz})")
        if dH > 1e-12 or dHs > 1e-12:
            ok = False
            print("  FAIL: fast filter deviates from the brute-force reference")
        if (nely == nelz) and d_up > 1e-12:
            ok = False
            print("  FAIL: upstream unexpectedly deviates on an ny==nz mesh")

    # Mirror-symmetric half-domain filter gate: must match full-domain filter
    # on any y-symmetric density field to machine precision AND preserve H == H.T.
    rng = np.random.default_rng(42)
    for nelx, ny_half, nelz, rmin in ((12, 4, 6, 2.5), (16, 3, 8, 4.2), (10, 5, 5, 1.8)):
        H_full, Hs_full = build_filter_fast(nelx, 2 * ny_half, nelz, rmin, mirror_y0=False)
        H_mir, Hs_mir = build_filter_fast(nelx, ny_half, nelz, rmin, mirror_y0=True)
        sym_err = abs(H_mir - H_mir.T).max()
        z_half_3d = rng.uniform(0.0, 1.0, (ny_half, nelx, nelz))
        z_full_3d = np.concatenate([z_half_3d[::-1, :, :], z_half_3d], axis=0)
        f_mir = ((H_mir @ z_half_3d.ravel(order="F")) / Hs_mir).reshape((ny_half, nelx, nelz), order="F")
        f_full = ((H_full @ z_full_3d.ravel(order="F")) / Hs_full).reshape((2 * ny_half, nelx, nelz), order="F")[ny_half:]
        err = float(np.max(np.abs(f_mir - f_full)))
        print(f"mirror_y0 {nelx}x{ny_half}x{nelz} rmin={rmin:.2f}: "
              f"max|f_half - f_full_sym|={err:.2e}  max|H - H.T|={sym_err:.2e}")
        if err > 1e-13 or sym_err > 1e-13:
            ok = False
            print("  FAIL: mirror_y0 filter does not match symmetric full-domain filter")

    # Quarter-symmetry (mirror_x0 + mirror_y0, e.g. 3D MBB beam) gate
    nx_q, ny_q, nz_q, rq = 8, 4, 6, 2.3
    H_qfull, Hs_qfull = build_filter_fast(2 * nx_q, 2 * ny_q, nz_q, rq)
    H_q, Hs_q = build_filter_fast(nx_q, ny_q, nz_q, rq, mirror_y0=True, mirror_x0=True)
    q_sym = abs(H_q - H_q.T).max()
    z_q = rng.uniform(0.0, 1.0, (ny_q, nx_q, nz_q))
    z_qy = np.concatenate([z_q[::-1, :, :], z_q], axis=0)
    z_qxy = np.concatenate([z_qy[:, ::-1, :], z_qy], axis=1)
    fq = ((H_q @ z_q.ravel(order="F")) / Hs_q).reshape((ny_q, nx_q, nz_q), order="F")
    ff = ((H_qfull @ z_qxy.ravel(order="F")) / Hs_qfull).reshape((2 * ny_q, 2 * nx_q, nz_q), order="F")[ny_q:, nx_q:, :]
    q_err = float(np.max(np.abs(fq - ff)))
    print(f"mirror_x0+y0 {nx_q}x{ny_q}x{nz_q} rmin={rq:.2f}: "
          f"max|f_quarter - f_full_sym|={q_err:.2e}  max|H - H.T|={q_sym:.2e}")
    if q_err > 1e-13 or q_sym > 1e-13:
        ok = False
        print("  FAIL: quarter-symmetry filter does not match full-domain filter")

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
