"""
Self-contained standard solid-isotropic SIMP + OC compliance minimization.

Used to obtain the baseline compliance f0 that Senhora 2022 normalizes against
(f/f0). Deliberately independent of PyTopo3D's `top3d`/`oc_update`/`apply_filter`,
whose CPU paths reference CuPy symbols unconditionally and crash without a GPU.
Builds the unit isotropic H8 element stiffness via `fea_element` so its local
node ordering (y-first) is 100% consistent with PyTopo3D's `build_edof`
(avoiding PyTopo3D's internal `lk_H8` x-first vs `build_edof` y-first bug).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))
from pytopo3d.utils.assembly import build_edof  # noqa: E402

from spinodal_pytopo3d.fea_element import (
    element_B_integrated,
    element_KE,
    isotropic_D,
)
from spinodal_pytopo3d.spinodal_fea import _make_scatter_map


def isotropic_unit_KE(nu: float = 0.3, h: float = 1.0) -> np.ndarray:
    """Unit-modulus (E=1) isotropic H8 KE in build_edof's y-first node order."""
    return element_KE(isotropic_D(1.0, nu), element_B_integrated(h))


def simp_topopt(nelx, nely, nelz, volfrac, penal, H, Hs, F, freedofs0,
                maxiter=300, tol=1e-3, move=0.2, Emin=1e-9, E0=1.0, nu=0.3,
                use_pardiso=True, use_gpu=False, cg_tol=1e-8,
                passive_z=None, passive_void=None, verbose=True, gpu_fea=None):
    """Standard SIMP+OC with vectorized bincount assembly and optional GPU CG.

    Passing an existing GPU `SpinodalFEA` via `gpu_fea` avoids allocating a
    second GPU stiffness matrix when running baseline + spinodal back-to-back.
    Returns (xPhys, compliance).
    """
    nele = nelx * nely * nelz
    ndof = 3 * (nelx + 1) * (nely + 1) * (nelz + 1)
    KE = isotropic_unit_KE(nu)
    KE_flat = KE.ravel()
    edofMat, _, _ = build_edof(nelx, nely, nelz)
    edof0 = edofMat - 1

    # assemble the reduced (free-dof) stiffness directly, fixed pattern (no per-iter slicing)
    iK0 = np.repeat(edof0, 24, axis=1).ravel()
    jK0 = np.tile(edof0, (1, 24)).ravel()
    nfree = freedofs0.size
    g2r = np.full(ndof, -1, dtype=np.int64)
    g2r[freedofs0] = np.arange(nfree)
    ri, rj = g2r[iK0], g2r[jK0]
    active = (ri >= 0) & (rj >= 0)
    i_u, j_u, dup_r = _make_scatter_map(ri[active], rj[active], nfree)
    Kff = sp.csr_matrix((np.zeros(len(i_u)), (i_u, j_u)), shape=(nfree, nfree))
    Kff.sort_indices()

    if (
        gpu_fea is not None
        and getattr(gpu_fea, "_gpu", False)
        and gpu_fea._nfree == nfree
        and gpu_fea.Kff.data.size == Kff.data.size
        and np.array_equal(gpu_fea.freedofs0, freedofs0)
    ):
        pass
    elif use_gpu:
        gpu_fea = None
        try:
            from spinodal_pytopo3d.spinodal_fea import SpinodalFEA
            gpu_fea = SpinodalFEA(
                nelx, nely, nelz, F, freedofs0, H, Hs,
                use_pardiso=False, use_gpu=True, cg_tol=cg_tol,
            )
            if not gpu_fea._gpu:
                gpu_fea = None
        except Exception:
            gpu_fea = None
    else:
        gpu_fea = None

    if gpu_fea is not None:
        name = gpu_fea.solver_name
        def solver(mat, rhs):
            gpu_fea.Kff.data[:] = mat.data
            return gpu_fea._solve_free_gpu(rhs)
    elif use_pardiso:
        try:
            import pypardiso
            solver, name = pypardiso.spsolve, "PyPardiso (multi-core)"
        except Exception:
            from scipy.sparse.linalg import spsolve
            solver, name = spsolve, "SciPy spsolve"
    else:
        from scipy.sparse.linalg import spsolve
        solver, name = spsolve, "SciPy spsolve"
    if verbose:
        print(f"[baseline] solver: {name}")

    pv = (np.asarray(passive_void, dtype=bool).ravel()
          if passive_void is not None else np.zeros(nele, dtype=bool))
    pz = (np.asarray(passive_z, dtype=bool).ravel() & ~pv
          if passive_z is not None else np.zeros(nele, dtype=bool))
    has_pv = bool(np.any(pv))
    has_pz = bool(np.any(pz))

    x = np.full(nele, volfrac)
    if has_pv:
        x[pv] = 0.0
    if has_pz:
        x[pz] = 1.0
    xPhys = (H @ x) / Hs
    if has_pv:
        xPhys[pv] = 0.0
    c = np.inf

    for it in range(maxiter):
        stiff = Emin + xPhys ** penal * (E0 - Emin)
        elem_vals = (stiff[:, None] * KE_flat[None, :]).ravel()
        Kff.data[:] = np.bincount(dup_r, weights=elem_vals[active], minlength=Kff.data.size)
        U = np.zeros(ndof)
        U[freedofs0] = solver(Kff, F[freedofs0])

        Ue = U[edof0]
        ce = np.einsum("ij,jk,ik->i", Ue, KE, Ue, optimize=True)
        c = float(np.sum(stiff * ce))
        dc = -penal * (E0 - Emin) * xPhys ** (penal - 1) * ce
        dv = np.ones(nele)
        if has_pv:
            dc[pv] = 0.0
            dv[pv] = 0.0
        dc = H.T @ (dc / Hs)
        dv = np.maximum(H.T @ (dv / Hs), 1e-12)

        # Scale-free OC bisection with dynamic bracketing
        ratio = np.maximum(-dc / dv, 0.0)
        pos_r = ratio[ratio > 0.0]
        lam_ref = float(np.median(pos_r)) if pos_r.size else 1.0
        l1 = lam_ref * 1e-4
        l2 = lam_ref * 1e4

        def _oc_eval(lam: float):
            xn = np.maximum(0.0, np.maximum(x - move,
                    np.minimum(1.0, np.minimum(x + move,
                    x * np.sqrt(ratio / max(lam, 1e-300))))))
            if has_pv:
                xn[pv] = 0.0
            if has_pz:
                xn[pz] = 1.0
            xp = (H @ xn) / Hs
            if has_pv:
                xp[pv] = 0.0
            return xn, xp, float(xp.mean())

        for _ in range(25):
            _, _, v1 = _oc_eval(l1)
            if v1 >= volfrac:
                break
            l1 *= 0.1
        for _ in range(25):
            _, _, v2 = _oc_eval(l2)
            if v2 <= volfrac:
                break
            l2 *= 10.0

        xnew = x
        for _ in range(60):
            if (l2 - l1) / max(l1 + l2, 1e-300) <= 1e-3:
                break
            lmid = 0.5 * (l1 + l2)
            xnew, xPhys, vmid = _oc_eval(lmid)
            if vmid > volfrac:
                l1 = lmid
            else:
                l2 = lmid
        change = float(np.max(np.abs(xnew - x)))
        x = xnew

        if verbose and (it % 20 == 0 or it == maxiter - 1):
            print(f"[baseline] it {it:4d} | c={c:.4e} | vol={xPhys.mean():.4f} | chg={change:.3f}")
        if change < tol:
            if verbose:
                print(f"[baseline] converged at it {it} (change {change:.2e})")
            break
    else:
        if maxiter > 0 and change >= tol:
            # Ensure returned compliance corresponds to the final updated xPhys
            stiff = Emin + xPhys ** penal * (E0 - Emin)
            elem_vals = (stiff[:, None] * KE_flat[None, :]).ravel()
            Kff.data[:] = np.bincount(dup_r, weights=elem_vals[active], minlength=Kff.data.size)
            U = np.zeros(ndof)
            U[freedofs0] = solver(Kff, F[freedofs0])
            Ue = U[edof0]
            ce = np.einsum("ij,jk,ik->i", Ue, KE, Ue, optimize=True)
            c = float(np.sum(stiff * ce))

    return xPhys, c
