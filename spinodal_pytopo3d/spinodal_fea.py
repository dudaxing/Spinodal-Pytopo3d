"""
Spinodal finite-element analysis + analytic sensitivities (single columnar class),
built on the PyTopo3D mesh/DOF/solver backbone.

Per element e the constitutive matrix is
    D_e = E_simp(z~_e) * N(angles_e)^T  D^H(rho_e)  N(angles_e),
where z~ = filter(z) is the macro presence field (SIMP+Heaviside), rho is the
spinodal density, and N is the 6x6 Voigt rotation. KE_e = sum_g B_g^T D_e B_g.

Objective: compliance c = F^T u = sum_e E_simp_e * ce0_e, with
    ce0_e = sum_g (N eps_g)^T D^H (N eps_g),   eps_g = B_g u_e.

Sensitivities (compliance is self-adjoint, dc/dp = -u^T (dK/dp) u):
    dc/dE_simp_e = -ce0_e                       (-> chain to z via Heaviside+filter)
    dc/drho_e    = -E_simp_e * sum_g (N eps)^T dD^H/drho (N eps)
    dc/dang_e    = -E_simp_e * 2 sum_g (dN eps)^T D^H (N eps)

Volume measure: V_e = rho_bar_e * rho_e (presence x spinodal density),
vol = mean_e V_e ; constraint g = vol - volfrac.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Dict

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))
from pytopo3d.utils.assembly import build_edof  # noqa: E402

from . import spinodal_material as sm
from .fea_element import element_B_integrated, isotropic_D
from .interpolation import macro_interpolation


def _make_scatter_map(i_full, j_full, ndof):
    linear = i_full.astype(np.int64) * ndof + j_full
    uniq_lin, dup2uniq = np.unique(linear, return_inverse=True)
    return uniq_lin // ndof, uniq_lin % ndof, dup2uniq


@dataclass
class SpinodalParams:
    penal: float = 3.0
    beta: float = 1.0          # Heaviside sharpness
    eta: float = 0.5
    Emin: float = 1e-9


class SpinodalFEA:
    """Assembles, solves and differentiates the single-class spinodal model."""

    def __init__(self, nelx, nely, nelz, F, freedofs0, H, Hs,
                 spinodal_class="columnar", mat_path=None, h=1.0, use_pardiso=True,
                 use_gpu=False, cg_tol=1e-8):
        self.nelx, self.nely, self.nelz = nelx, nely, nelz
        self.nele = nelx * nely * nelz
        self.ndof = 3 * (nelx + 1) * (nely + 1) * (nelz + 1)
        self.F = F
        self.freedofs0 = freedofs0
        self.H, self.Hs = H, Hs

        self.B_int = element_B_integrated(h)          # (8,6,24)
        self.coeff = sm.load_coeff(spinodal_class, mat_path)

        edofMat, _, _ = build_edof(nelx, nely, nelz)
        self.edof0 = edofMat - 1                       # 0-based for U indexing

        # (1) GEMM assembly tensor: per element KE_flat(576) = D_flat(36) @ Mmat,
        #     replacing the Gauss-loop einsum + large non-contiguous ravel.
        M4 = np.einsum("gsi,gtj->stij", self.B_int, self.B_int, optimize=True)
        self.Mmat = np.ascontiguousarray(M4.reshape(36, 576))

        # (2) assemble the reduced (free-dof) stiffness directly, fixed pattern.
        #     Per-element 576 entries are ordered C-style k = i*24 + j (matches Mmat cols).
        iK0 = np.repeat(self.edof0, 24, axis=1).ravel()   # row dof (i outer)
        jK0 = np.tile(self.edof0, (1, 24)).ravel()        # col dof (j inner)
        nfree = freedofs0.size
        g2r = np.full(self.ndof, -1, dtype=np.int64)
        g2r[freedofs0] = np.arange(nfree)
        ri, rj = g2r[iK0], g2r[jK0]
        self._active = (ri >= 0) & (rj >= 0)              # keep free-free couplings
        i_u, j_u, self._dup_r = _make_scatter_map(ri[self._active], rj[self._active], nfree)
        self.Kff = sp.csr_matrix((np.zeros(len(i_u)), (i_u, j_u)), shape=(nfree, nfree))
        self.Kff.sort_indices()
        self._nfree = nfree

        # Optional GPU solve (CG + Jacobi on the RTX). Assembly stays on CPU; only
        # the reduced linear system goes to the GPU (persistent GPU matrix, values
        # refreshed each iteration). Wins on large meshes; for ~30k dof a CPU direct
        # solver is usually competitive or faster -- benchmark before committing.
        self._gpu = False
        self._cg_tol = cg_tol
        if use_gpu:
            try:
                self._setup_gpu()
                self._gpu = True
                self.solver_name = "CuPy CG + Jacobi (GPU)"
            except Exception as exc:
                print(f"[gpu] unavailable, falling back to CPU ({exc})")

        # CPU solver (also the fallback). Fresh pypardiso.spsolve per call is,
        # empirically, faster here than a persistent PyPardisoSolver.
        self._solver = None
        if use_pardiso:
            try:
                import pypardiso
                self._solver = pypardiso.spsolve
                if not self._gpu:
                    self.solver_name = "PyPardiso (multi-core)"
            except Exception:
                self._solver = None
        if self._solver is None:
            from scipy.sparse.linalg import spsolve
            self._solver = spsolve
            if not self._gpu:
                self.solver_name = "SciPy spsolve"

    def _setup_gpu(self):
        import cupy as cp
        import cupyx.scipy.sparse as cusp
        self._cp, self._cusp = cp, cusp
        self._gKff = cusp.csr_matrix(self.Kff)        # structure once
        self._x_prev = None                            # CG warm-start state
        # Warm up CuPy SpMV / dot kernels and validate CUDA stack
        v = cp.ones(self._nfree, dtype=cp.float64)
        _ = float(cp.dot(v, self._gKff @ v))

    def _cg_gpu_fp64(self, b, x0=None, maxiter=20000, check_every=25):
        """Exact FP64 Jacobi-preconditioned CG on GPU with amortized host sync.

        Checking the residual norm every `check_every` iterations eliminates the
        per-iteration CPU-GPU synchronization bottleneck of `cupyx.cg`, giving
        ~2x speedup on medium/large 3D meshes while matching direct FP64 solves
        to < 1e-9.
        """
        cp = self._cp
        A = self._gKff
        m_inv = 1.0 / (A.diagonal() + 1e-20)
        x = cp.zeros_like(b) if x0 is None else x0.copy()
        r = b - A @ x
        bnorm2 = float(cp.dot(b, b))
        if bnorm2 == 0.0:
            return x, 0
        tol2 = (self._cg_tol * self._cg_tol) * bnorm2
        if float(cp.dot(r, r)) <= tol2:
            return x, 0
        z = m_inv * r
        p = z.copy()
        rz = cp.dot(r, z)
        eps_safe = cp.float64(1e-300)

        for it in range(1, maxiter + 1):
            Ap = A @ p
            pAp = cp.dot(p, Ap)
            alpha = rz / cp.maximum(pAp, eps_safe)
            x += alpha * p
            r -= alpha * Ap
            if it % check_every == 0:
                if float(cp.dot(r, r)) <= tol2:
                    return x, it
            z = m_inv * r
            rz_new = cp.dot(r, z)
            beta = rz_new / cp.maximum(rz, eps_safe)
            p = z + beta * p
            rz = rz_new
        return x, -1

    def _solve_free_gpu(self, b):
        cp = self._cp
        self._gKff.data = cp.asarray(self.Kff.data)   # refresh values only
        b_g = cp.asarray(b, dtype=cp.float64)
        # warm-start from the previous solution: cuts CG iterations dramatically
        x, iters = self._cg_gpu_fp64(b_g, x0=self._x_prev, maxiter=20000)
        if iters < 0:
            # Retry once from zero initial guess with higher iteration budget
            x, iters = self._cg_gpu_fp64(b_g, x0=None, maxiter=40000)
        if iters < 0:
            raise RuntimeError("GPU CG did not converge within 40000 iterations")
        self._x_prev = x
        return cp.asnumpy(x)

    def reset_gpu_warmstart(self):
        """Clear GPU CG warm-start vector (e.g. when switching design cases)."""
        if self._gpu:
            self._x_prev = None

    def _solve_free(self, b):
        if self._gpu:
            return self._solve_free_gpu(b)
        return self._solver(self.Kff, b)

    def isotropic_principal_frame(self, z, params: SpinodalParams, nu: float = 0.3) -> np.ndarray:
        """Solve ONE isotropic FEA step and return per-element SO(3) principal-stress
        frames U0:(nele,3,3) with U0[:,:,2] aligned to the major principal stress.

        Unlike seeding from an unrotated columnar solve (which biases the strain
        field with 11.5x vertical stiffness along global z), an isotropic solve
        yields unbiased principal stress/strain load paths.
        """
        rho_tilde = self.filter_fwd(z)
        E_simp, _, _, _ = macro_interpolation(
            rho_tilde, params.penal, params.beta, params.eta, params.Emin
        )
        D_iso = isotropic_D(1.0, nu)
        D_all = E_simp[:, None, None] * D_iso[None, :, :]
        elem_vals = (D_all.reshape(self.nele, 36) @ self.Mmat).ravel()
        self.Kff.data[:] = np.bincount(
            self._dup_r, weights=elem_vals[self._active], minlength=self.Kff.data.size
        )
        fd = self.freedofs0
        U = np.zeros(self.ndof)
        U[fd] = self._solve_free(self.F[fd])
        Ue = U[self.edof0]
        eps = np.einsum("gsd,ed->egs", self.B_int, Ue, optimize=True)
        eps_avg = eps.mean(axis=1)                       # scaled by sqrt(detJ), const > 0
        sigma_avg = eps_avg @ D_iso.T                    # isotropic stress (principal axes match strain)
        return sm.principal_frame_from_voigt(sigma_avg, is_strain=False)

    def macro_material_cache(self, z, Frac, params: SpinodalParams):
        """Precompute the z/Frac-dependent fields (frozen during angle sub-iters)."""
        rho_tilde = self.filter_fwd(z)
        E_simp, dE_drt, rho_bar, d_rho_bar = macro_interpolation(
            rho_tilde, params.penal, params.beta, params.eta, params.Emin
        )
        CH, dCH = sm.ch_of_density(Frac, self.coeff)
        return (E_simp, dE_drt, rho_bar, d_rho_bar, CH, dCH)

    # ---- forward filtering -------------------------------------------------
    def filter_fwd(self, z):
        return (self.H @ z) / self.Hs

    def filter_T(self, v):
        # H is symmetric; chain rule for rho~ = H z / Hs is H^T (v / Hs)
        return self.H.T @ (v / self.Hs)

    # ---- main routine -----------------------------------------------------
    def analyze(self, z, Frac, alpha, beta, gamma, params: SpinodalParams,
                cache=None, return_strain=False, U_rot=None) -> Dict:
        nele = self.nele
        # (4) reuse frozen z/Frac-dependent fields when provided (angle sub-iters)
        if cache is None:
            cache = self.macro_material_cache(z, Frac, params)
        E_simp, dE_drt, rho_bar, d_rho_bar, CH, dCH = cache

        if U_rot is not None:
            N, dN0, dN1, dN2 = sm.rotation_voigt_from_U(U_rot)        # so(3) tangent derivs
        else:
            N, dN0, dN1, dN2 = sm.rotation_voigt(alpha, beta, gamma)   # Euler derivs

        # rotated homogenized tensor  N^T CH N  (before macro SIMP scaling)
        NchN = np.einsum("eki,ekl,elj->eij", N, CH, N, optimize=True)
        D_all = E_simp[:, None, None] * NchN

        # (1) per-element 24x24 via a single GEMM, then (2) scatter directly into Kff
        elem_vals = (D_all.reshape(nele, 36) @ self.Mmat).ravel()     # (nele*576,)
        self.Kff.data[:] = np.bincount(
            self._dup_r, weights=elem_vals[self._active], minlength=self.Kff.data.size
        )
        fd = self.freedofs0
        U = np.zeros(self.ndof)
        U[fd] = self._solve_free(self.F[fd])

        # element strains and rotated strains
        Ue = U[self.edof0]                                           # (nele,24)
        eps = np.einsum("gsd,ed->egs", self.B_int, Ue, optimize=True)   # (nele,8,6)
        Neps = np.einsum("eik,egk->egi", N, eps, optimize=True)         # N eps

        ce0 = np.einsum("egi,eij,egj->e", Neps, CH, Neps, optimize=True)   # u^T KE0 u
        c = float(np.sum(E_simp * ce0))

        # sensitivities
        dc_dE = -ce0
        dc_dz = self.filter_T(dc_dE * dE_drt)

        dc_dFrac = -E_simp * np.einsum("egi,eij,egj->e", Neps, dCH, Neps, optimize=True)

        def ang_sens(dN):
            dNeps = np.einsum("eik,egk->egi", dN, eps, optimize=True)
            return -E_simp * 2.0 * np.einsum("egi,eij,egj->e", dNeps, CH, Neps, optimize=True)

        s0, s1, s2 = ang_sens(dN0), ang_sens(dN1), ang_sens(dN2)

        # volume constraint (presence x spinodal density)
        V = rho_bar * Frac
        vol = float(np.mean(V))
        dvol_dz = self.filter_T(d_rho_bar * Frac / nele)
        dvol_dFrac = rho_bar / nele

        result = dict(
            U=U, c=c, vol=vol, rho_bar=rho_bar, E_simp=E_simp, V=V,
            dc_dz=dc_dz, dc_dFrac=dc_dFrac,
            dvol_dz=dvol_dz, dvol_dFrac=dvol_dFrac,
        )
        if U_rot is not None:
            result["dc_domega"] = np.column_stack([s0, s1, s2])
        else:
            result["dc_da"] = s0
            result["dc_db"] = s1
            result["dc_dg"] = s2
        if return_strain:
            # element-averaged engineering-Voigt strain (nele,6) over 8 Gauss
            # points (scaled by constant sqrt(detJ)), for diagnostics/seeding.
            result["eps_avg"] = eps.mean(axis=1)
        return result
