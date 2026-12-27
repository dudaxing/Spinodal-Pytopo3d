"""
Memory-lean, vectorized density-filter builder.

Produces exactly the same (H, Hs) as PyTopo3D's `build_filter`, which loops
over elements in Python and accumulates COO triplets in Python lists. At the
paper's cantilever mesh (SI S4.1: 180x30x60 = 324k elements, R = 5 elements)
that is ~170M triplets of boxed Python scalars (>15 GB) -- infeasible on
moderate-RAM machines. Here the filter is built per integer offset stencil
(di, dj, dk) with fully vectorized index arithmetic, so peak memory is a few
numpy arrays of nnz entries.

Equivalence with PyTopo3D's builder (including its integer-based distance and
epsilon conventions) is gated by `_filter_check.py`.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

_FLOAT_EPSILON = 1e-9   # weight cutoff, as in pytopo3d.utils.filter
_DIST_EPSILON = 1e-12   # sqrt guard for the self-offset, idem


def build_filter_fast(nelx, nely, nelz, rmin,
                      mirror_y0: bool = False, mirror_x0: bool = False):
    """Linear (cone) density filter H (CSR) and row sums Hs.

    Element order is PyTopo3D's Fortran convention e = ely + elx*nely +
    elz*nelx*nely; neighbor distance is the integer center-to-center distance.

    When `mirror_y0=True` (symmetry plane y=0) and/or `mirror_x0=True`
    (symmetry plane x=0, e.g. quarter-symmetry 3D MBB beam), negative shifted
    indices are reflected across the symmetry plane (`idx_col = -1 - idx_nb`)
    rather than truncated, making the reduced-domain filter bit-exact equivalent
    to the full-domain filter on symmetric fields while preserving H == H.T.
    """
    nele = nelx * nely * nelz
    r = int(np.ceil(rmin))

    # stencil of integer offsets with positive weight
    offs = []
    for dk in range(-r, r + 1):
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                d = np.sqrt(max(di * di + dj * dj + dk * dk, _DIST_EPSILON))
                w = rmin - d
                if w > _FLOAT_EPSILON:
                    offs.append((di, dj, dk, w))

    # exact nnz (pre-deduplication for mirrored axes) so triplet arrays are preallocated once
    def n_valid(n, d):
        return max(0, n - abs(d))

    def axis_range(n, d, mirror):
        if not mirror:
            return max(0, -d), n - max(0, d)
        return max(0, -n - d), min(n, n - d)

    counts = []
    for di, dj, dk, _ in offs:
        x0, x1 = axis_range(nelx, di, mirror_x0)
        y0, y1 = axis_range(nely, dj, mirror_y0)
        counts.append(max(0, x1 - x0) * max(0, y1 - y0) * n_valid(nelz, dk))
    nnz = int(np.sum(counts))
    rows = np.empty(nnz, dtype=np.int32)
    cols = np.empty(nnz, dtype=np.int32)
    vals = np.empty(nnz, dtype=np.float64)

    pos = 0
    for (di, dj, dk, w), cnt in zip(offs, counts):
        if cnt == 0:
            continue
        x0, x1 = axis_range(nelx, di, mirror_x0)
        y0, y1 = axis_range(nely, dj, mirror_y0)
        ex = np.arange(x0, x1, dtype=np.int64)
        ey = np.arange(y0, y1, dtype=np.int64)
        ez = np.arange(max(0, -dk), nelz - max(0, dk), dtype=np.int64)
        base = (ez[:, None, None] * (nelx * nely)
                + ex[None, :, None] * nely
                + ey[None, None, :]).ravel()
        if not mirror_y0 and not mirror_x0:
            shift = dj + di * nely + dk * nelx * nely
            col_idx = base + shift
        else:
            ex_nb = ex + di
            ex_col = np.where(ex_nb < 0, -1 - ex_nb, ex_nb) if mirror_x0 else ex_nb
            ey_nb = ey + dj
            ey_col = np.where(ey_nb < 0, -1 - ey_nb, ey_nb) if mirror_y0 else ey_nb
            col_idx = ((ez + dk)[:, None, None] * (nelx * nely)
                       + ex_col[None, :, None] * nely
                       + ey_col[None, None, :]).ravel()
        rows[pos:pos + cnt] = base
        cols[pos:pos + cnt] = col_idx
        vals[pos:pos + cnt] = w
        pos += cnt
    assert pos == nnz

    H = sp.csr_matrix((vals, (rows, cols)), shape=(nele, nele))
    H.sum_duplicates()
    Hs = np.asarray(H.sum(axis=1)).ravel()
    Hs[Hs == 0] = 1.0
    return H, Hs
