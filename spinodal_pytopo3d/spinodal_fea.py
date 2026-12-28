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
                 use_gpu=False, cg_tol=1e-8, gpu_precond="block_jacobi"):
        self.nelx, self.nely, self.nelz = nelx, nely, nelz
        self.h = float(h)
        self._void_mask = None
        self.nele = nelx * nely * nelz
        self.nnodes = (nelx + 1) * (nely + 1) * (nelz + 1)
        self.ndof = 3 * self.nnodes
        self.F = F
        self.freedofs0 = np.asarray(freedofs0, dtype=np.int64)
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
        nfree = self.freedofs0.size
        g2r = np.full(self.ndof, -1, dtype=np.int64)
        g2r[self.freedofs0] = np.arange(nfree)
        ri, rj = g2r[iK0], g2r[jK0]
        self._active = (ri >= 0) & (rj >= 0)              # keep free-free couplings
        i_u, j_u, self._dup_r = _make_scatter_map(ri[self._active], rj[self._active], nfree)
        self.Kff = sp.csr_matrix((np.zeros(len(i_u)), (i_u, j_u)), shape=(nfree, nfree))
        self.Kff.sort_indices()
        self._nfree = nfree

        # Optional GPU solve (fused FP64 CG + 3x3 Nodal Block-Jacobi or Jacobi).
        self._gpu = False
        self._cg_tol = float(cg_tol)
        self._gpu_precond = str(gpu_precond).lower()
        if self._gpu_precond not in ("block_jacobi", "jacobi"):
            raise ValueError(f"Unsupported gpu_precond '{gpu_precond}'; choose 'block_jacobi' or 'jacobi'")
        self._x_prev = None
        self._x_prev_multi = {}
        self.last_cg_iters = 0
        if use_gpu:
            try:
                self._setup_gpu()
                self._gpu = True
                pname = "3x3 Block-Jacobi" if self._gpu_precond == "block_jacobi" else "Jacobi"
                self.solver_name = f"CuPy Fused CG + {pname} (GPU)"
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

    def _build_nodal_block_csr_map(self):
        """Vectorized O(nnz) mapping from each node's 6 symmetric 3x3 diagonal-block
        entries (00, 01, 02, 11, 12, 22) into exact CSR indices of `self.Kff.data`.

        Fixed DOFs are left with mask=False so the assembled 3x3 block has 1 on
        fixed diagonals and 0 on fixed off-diagonals -> strictly SPD everywhere.
        """
        nfree = self._nfree
        nnodes = self.nnodes
        node_to_r = np.full((nnodes, 3), -1, dtype=np.int64)
        node_to_r[self.freedofs0 // 3, self.freedofs0 % 3] = np.arange(nfree, dtype=np.int64)

        row_ids = np.repeat(np.arange(nfree, dtype=np.int64), np.diff(self.Kff.indptr))
        lin_csr = row_ids * nfree + self.Kff.indices.astype(np.int64)
        nnz = lin_csr.size

        pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
        pos_out = np.zeros((6, nnodes), dtype=np.int32)
        mask_out = np.zeros((6, nnodes), dtype=np.bool_)
        for idx, (ca, cb) in enumerate(pairs):
            ra = node_to_r[:, ca]
            rb = node_to_r[:, cb]
            valid = (ra >= 0) & (rb >= 0)
            if not np.any(valid):
                continue
            target = ra[valid] * nfree + rb[valid]
            p = np.searchsorted(lin_csr, target)
            p_safe = np.minimum(p, max(nnz - 1, 0))
            found = (p < nnz) & (lin_csr[p_safe] == target)
            v_idx = np.flatnonzero(valid)
            pos_out[idx, v_idx[found]] = p[found].astype(np.int32)
            mask_out[idx, v_idx[found]] = True
        return pos_out, mask_out

    def _setup_gpu(self):
        import cupy as cp
        import cupyx.scipy.sparse as cusp
        self._cp, self._cusp = cp, cusp
        self._gKff = cusp.csr_matrix(self.Kff)        # structure once
        self._x_prev = None                            # single-RHS CG warm-start
        self._x_prev_multi = {}                        # multi-RHS CG warm-start by n_lc

        # Fused FP64 CG vector update kernels (cuts Python/CUDA launch overhead ~3x)
        self._k_xr_update = cp.ElementwiseKernel(
            "float64 p, float64 Ap, float64 alpha",
            "float64 x, float64 r",
            """
            x += alpha * p;
            r -= alpha * Ap;
            """,
            "spinodal_cg_xr_update",
        )
        self._k_p_update = cp.ElementwiseKernel(
            "float64 z, float64 beta",
            "float64 p",
            "p = z + beta * p;",
            "spinodal_cg_p_update",
        )
        self._k_jacobi_apply = cp.ElementwiseKernel(
            "float64 m_inv, float64 r",
            "float64 z",
            "z = m_inv * r;",
            "spinodal_cg_jacobi",
        )
        # Exact 3x3 symmetric nodal block inversion kernel (Cramer/cofactor)
        self._k_inv3x3 = cp.ElementwiseKernel(
            "float64 a00, float64 a01, float64 a02, float64 a11, float64 a12, float64 a22",
            "float64 i00, float64 i01, float64 i02, float64 i11, float64 i12, float64 i22",
            """
            double c00 = a11 * a22 - a12 * a12;
            double c01 = a02 * a12 - a01 * a22;
            double c02 = a01 * a12 - a02 * a11;
            double c11 = a00 * a22 - a02 * a02;
            double c12 = a01 * a02 - a00 * a12;
            double c22 = a00 * a11 - a01 * a01;
            double det = a00 * c00 + a01 * c01 + a02 * c02;
            double inv_d = (det > 1e-30) ? (1.0 / det) : 0.0;
            if (inv_d > 0.0) {
                i00 = c00 * inv_d; i01 = c01 * inv_d; i02 = c02 * inv_d;
                i11 = c11 * inv_d; i12 = c12 * inv_d; i22 = c22 * inv_d;
            } else {
                i00 = (a00 > 1e-20) ? (1.0 / a00) : 0.0;
                i11 = (a11 > 1e-20) ? (1.0 / a11) : 0.0;
                i22 = (a22 > 1e-20) ? (1.0 / a22) : 0.0;
                i01 = 0.0; i02 = 0.0; i12 = 0.0;
            }
            """,
            "spinodal_inv3x3_sym",
        )
        # Single-launch zero-copy 3x3 block-Jacobi apply directly on reduced free DOFs!
        # idx0/1/2 are adjacent in L1 cache; fixed sibling weights are identically 0.
        self._k_apply_b3_direct = cp.ElementwiseKernel(
            "raw float64 r, int32 idx0, int32 idx1, int32 idx2, "
            "float64 m0, float64 m1, float64 m2",
            "float64 z",
            "z = m0 * r[idx0] + m1 * r[idx1] + m2 * r[idx2];",
            "spinodal_apply_b3_direct",
        )
        # Extract per-free-DOF row (m0, m1, m2) from nodal inverse blocks in 1 launch
        self._k_extract_b3_rows = cp.ElementwiseKernel(
            "int32 nid, int32 comp, raw float64 i00, raw float64 i01, raw float64 i02, "
            "raw float64 i11, raw float64 i12, raw float64 i22",
            "float64 m0, float64 m1, float64 m2",
            """
            if (comp == 0) {
                m0 = i00[nid]; m1 = i01[nid]; m2 = i02[nid];
            } else if (comp == 1) {
                m0 = i01[nid]; m1 = i11[nid]; m2 = i12[nid];
            } else {
                m0 = i02[nid]; m1 = i12[nid]; m2 = i22[nid];
            }
            """,
            "spinodal_extract_b3_rows",
        )

        # Precompute nodal 3x3 block CSR index map & direct free-DOF sibling indices once
        pos_cpu, mask_cpu = self._build_nodal_block_csr_map()
        self._blk_pos_g = cp.asarray(pos_cpu)          # (6, nnodes) int32
        self._blk_mask_g = cp.asarray(mask_cpu)        # (6, nnodes) bool

        node_to_r = np.full((self.nnodes, 3), -1, dtype=np.int32)
        node_to_r[self.freedofs0 // 3, self.freedofs0 % 3] = np.arange(self._nfree, dtype=np.int32)
        fd_nid = (self.freedofs0 // 3).astype(np.int32)
        fd_comp = (self.freedofs0 % 3).astype(np.int32)
        sib = node_to_r[fd_nid]                        # (nfree, 3), -1 if fixed
        self._fd_nid_g = cp.asarray(fd_nid)
        self._fd_comp_g = cp.asarray(fd_comp)
        self._b3_idx0_g = cp.asarray(np.where(sib[:, 0] >= 0, sib[:, 0], 0).astype(np.int32))
        self._b3_idx1_g = cp.asarray(np.where(sib[:, 1] >= 0, sib[:, 1], 0).astype(np.int32))
        self._b3_idx2_g = cp.asarray(np.where(sib[:, 2] >= 0, sib[:, 2], 0).astype(np.int32))

        # Persistent GPU arrays for full GPU-resident assembly & sensitivities
        import cupyx
        self._cupyx = cupyx
        self._Mmat_g = cp.asarray(self.Mmat, dtype=cp.float64)
        self._B_int_g = cp.asarray(self.B_int, dtype=cp.float64)
        self._edof0_g = cp.asarray(self.edof0, dtype=cp.int32)
        self._active_idx_g = cp.asarray(np.flatnonzero(self._active), dtype=cp.int32)
        self._dup_r_g = cp.asarray(self._dup_r, dtype=cp.int32)
        self._fd_g = cp.asarray(self.freedofs0, dtype=cp.int32)
        self._H_g = cusp.csr_matrix(self.H)
        self._HT_g = cusp.csr_matrix(self.H.T.tocsr())
        self._Hs_g = cp.asarray(self.Hs, dtype=cp.float64)
        self._F_fd_g = cp.asarray(self.F[self.freedofs0], dtype=cp.float64)
        self._gpu_full = True

        # Warm up CuPy SpMV / dot / fused kernels and validate CUDA stack
        v = cp.ones(self._nfree, dtype=cp.float64)
        _ = float(cp.dot(v, self._gKff @ v))

    def _assemble_kff_gpu(self, D_all_g):
        """Assemble reduced stiffness matrix `self._gKff.data` directly on GPU
        via cuBLAS DGEMM + FP64 scatter_add (zero CPU->GPU matrix transfer!)."""
        cp = self._cp
        elem_vals_g = (D_all_g.reshape(self.nele, 36) @ self._Mmat_g).ravel()
        self._gKff.data.fill(0.0)
        self._cupyx.scatter_add(self._gKff.data, self._dup_r_g, elem_vals_g[self._active_idx_g])

    def _solve_free_gpu_dev(self, b_g):
        """Solve `self._gKff @ x = b_g` keeping solution on GPU (matrix already assembled on GPU)."""
        apply_precond = self._build_gpu_precond()
        x, iters = self._cg_gpu_fp64(b_g, x0=self._x_prev, maxiter=20000,
                                     apply_precond=apply_precond)
        if iters < 0:
            x, iters = self._cg_gpu_fp64(b_g, x0=None, maxiter=40000,
                                         apply_precond=apply_precond)
        if iters < 0:
            raise RuntimeError("GPU CG did not converge within 40000 iterations")
        self._x_prev = x
        self.last_cg_iters = iters
        return x

    def _solve_multi_free_gpu_dev(self, B_g):
        """Solve `self._gKff @ X = B_g` for (nfree, n_lc) on GPU (matrix already assembled on GPU)."""
        cp = self._cp
        n_lc = int(B_g.shape[1])
        if n_lc == 1:
            return self._solve_free_gpu_dev(B_g[:, 0])[:, None]
        apply_precond = self._build_gpu_precond()
        prev_list = self._x_prev_multi.get(n_lc)
        if prev_list is None:
            prev_list = [None] * n_lc
            self._x_prev_multi[n_lc] = prev_list
        cols = []
        tot_iters = 0
        for l in range(n_lc):
            x, iters = self._cg_gpu_fp64(B_g[:, l], x0=prev_list[l], maxiter=20000,
                                         apply_precond=apply_precond)
            if iters < 0:
                x, iters = self._cg_gpu_fp64(B_g[:, l], x0=None, maxiter=40000,
                                             apply_precond=apply_precond)
            if iters < 0:
                raise RuntimeError(f"GPU CG did not converge for loadcase {l} within 40000 iterations")
            prev_list[l] = x
            tot_iters += iters
            cols.append(x)
        self.last_cg_iters = tot_iters
        return cp.column_stack(cols)

    def _build_gpu_precond(self):
        """Build the GPU preconditioner (3x3 Nodal Block-Jacobi or scalar Jacobi)
        from current `self._gKff.data`."""
        cp = self._cp
        if self._gpu_precond == "jacobi":
            m_inv = 1.0 / (self._gKff.diagonal() + 1e-20)
            def apply_jacobi(r, z_out):
                self._k_jacobi_apply(m_inv, r, z_out)
            return apply_jacobi

        data = self._gKff.data
        pos = self._blk_pos_g
        msk = self._blk_mask_g
        a00 = cp.where(msk[0], data[pos[0]], 1.0)
        a01 = cp.where(msk[1], data[pos[1]], 0.0)
        a02 = cp.where(msk[2], data[pos[2]], 0.0)
        a11 = cp.where(msk[3], data[pos[3]], 1.0)
        a12 = cp.where(msk[4], data[pos[4]], 0.0)
        a22 = cp.where(msk[5], data[pos[5]], 1.0)
        i00, i01, i02, i11, i12, i22 = self._k_inv3x3(a00, a01, a02, a11, a12, a22)
        m0, m1, m2 = self._k_extract_b3_rows(
            self._fd_nid_g, self._fd_comp_g, i00, i01, i02, i11, i12, i22
        )
        idx0, idx1, idx2 = self._b3_idx0_g, self._b3_idx1_g, self._b3_idx2_g
        k_apply = self._k_apply_b3_direct

        def apply_b3(r, z_out):
            k_apply(r, idx0, idx1, idx2, m0, m1, m2, z_out)

        return apply_b3

    def _cg_gpu_fp64(self, b, x0=None, maxiter=20000, check_every=25, apply_precond=None):
        """Exact FP64 Fused Preconditioned CG on GPU with amortized host sync.

        Uses fused CuPy ElementwiseKernels + 3x3 Nodal Block-Jacobi (or Jacobi)
        preconditioner and checks the residual norm every `check_every` iterations.
        """
        cp = self._cp
        A = self._gKff
        if apply_precond is None:
            apply_precond = self._build_gpu_precond()
        x = cp.zeros_like(b) if x0 is None else x0.copy()
        r = b - A @ x
        bnorm2 = float(cp.dot(b, b))
        if bnorm2 == 0.0:
            return x, 0
        tol2 = (self._cg_tol * self._cg_tol) * bnorm2
        if float(cp.dot(r, r)) <= tol2:
            return x, 0
        z = cp.empty_like(r)
        apply_precond(r, z)
        p = z.copy()
        rz = cp.dot(r, z)
        eps_safe = cp.float64(1e-300)
        k_xr = self._k_xr_update
        k_p = self._k_p_update

        for it in range(1, maxiter + 1):
            Ap = A @ p
            pAp = cp.dot(p, Ap)
            alpha = rz / cp.maximum(pAp, eps_safe)
            k_xr(p, Ap, alpha, x, r)
            if it % check_every == 0:
                if float(cp.dot(r, r)) <= tol2:
                    return x, it
            apply_precond(r, z)
            rz_new = cp.dot(r, z)
            beta = rz_new / cp.maximum(rz, eps_safe)
            k_p(z, beta, p)
            rz = rz_new
        return x, -1

    def _solve_free_gpu(self, b, upload_matrix=True):
        cp = self._cp
        if upload_matrix:
            self._gKff.data = cp.asarray(self.Kff.data)   # refresh values once
        apply_precond = self._build_gpu_precond()
        b_g = cp.asarray(b, dtype=cp.float64)
        # warm-start from the previous solution: cuts CG iterations dramatically
        x, iters = self._cg_gpu_fp64(b_g, x0=self._x_prev, maxiter=20000,
                                     apply_precond=apply_precond)
        if iters < 0:
            # Retry once from zero initial guess with higher iteration budget
            x, iters = self._cg_gpu_fp64(b_g, x0=None, maxiter=40000,
                                         apply_precond=apply_precond)
        if iters < 0:
            raise RuntimeError("GPU CG did not converge within 40000 iterations")
        self._x_prev = x
        self.last_cg_iters = iters
        return cp.asnumpy(x)

    def _solve_multi_free_gpu(self, B, upload_matrix=True):
        """Solve Kff @ X = B for multi-RHS B:(nfree, n_lc) on GPU:
          * uploads `Kff.data` ONCE and builds the preconditioner ONCE;
          * maintains independent per-loadcase warm-start vectors X_prev[:, l]
            so loadcases never pollute each other's initial guess!
        """
        cp = self._cp
        n_lc = B.shape[1]
        if n_lc == 1:
            return self._solve_free_gpu(B[:, 0], upload_matrix=upload_matrix)[:, None]
        if upload_matrix:
            self._gKff.data = cp.asarray(self.Kff.data)
        apply_precond = self._build_gpu_precond()

        prev_list = self._x_prev_multi.get(n_lc)
        if prev_list is None:
            prev_list = [None] * n_lc
            self._x_prev_multi[n_lc] = prev_list

        cols = []
        tot_iters = 0
        for l in range(n_lc):
            b_g = cp.asarray(B[:, l], dtype=cp.float64)
            x, iters = self._cg_gpu_fp64(b_g, x0=prev_list[l], maxiter=20000,
                                         apply_precond=apply_precond)
            if iters < 0:
                x, iters = self._cg_gpu_fp64(b_g, x0=None, maxiter=40000,
                                             apply_precond=apply_precond)
            if iters < 0:
                raise RuntimeError(f"GPU CG did not converge for loadcase {l} within 40000 iterations")
            prev_list[l] = x
            tot_iters += iters
            cols.append(cp.asnumpy(x))
        self.last_cg_iters = tot_iters
        return np.column_stack(cols)

    def reset_gpu_warmstart(self):
        """Clear GPU CG warm-start vectors (e.g. when switching design cases)."""
        if self._gpu:
            self._x_prev = None
            self._x_prev_multi.clear()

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
        rho_tilde = self.filter_z_fwd(z)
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
        rho_tilde = self.filter_z_fwd(z)
        E_simp, dE_drt, rho_bar, d_rho_bar = macro_interpolation(
            rho_tilde, params.penal, params.beta, params.eta, params.Emin
        )
        CH, dCH = sm.ch_of_density(Frac, self.coeff)
        return (E_simp, dE_drt, rho_bar, d_rho_bar, CH, dCH)

    def set_passive_void(self, mask: Optional[np.ndarray]):
        """Register an optional boolean element mask for keep-out void obstacles.
        Elements in `mask` have `rho_tilde = 0` after density filtering with exact
        adjoint projection in `filter_z_T` (zero smearing into keep-out zones)."""
        if mask is None:
            self._void_mask = None
            return
        m = np.asarray(mask, dtype=bool).ravel()
        if m.size != self.nele:
            raise ValueError(f"passive_void mask has {m.size} entries, expected {self.nele}")
        self._void_mask = m if np.any(m) else None

    # ---- forward filtering -------------------------------------------------
    def filter_fwd(self, z):
        return (self.H @ z) / self.Hs

    def filter_T(self, v):
        # H is symmetric; chain rule for rho~ = H z / Hs is H^T (v / Hs)
        return self.H.T @ (v / self.Hs)

    def filter_z_fwd(self, z):
        y = (self.H @ z) / self.Hs
        vm = getattr(self, "_void_mask", None)
        if vm is not None:
            y = y.copy()
            y[vm] = 0.0
        return y

    def filter_z_T(self, v):
        vm = getattr(self, "_void_mask", None)
        if vm is not None:
            v = v.copy()
            v[vm] = 0.0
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

        if self._gpu and getattr(self, "_gpu_full", False):
            cp = self._cp
            E_g = cp.asarray(E_simp, dtype=cp.float64)
            CH_g = cp.asarray(CH, dtype=cp.float64)
            dCH_g = cp.asarray(dCH, dtype=cp.float64)
            N_g = cp.asarray(N, dtype=cp.float64)

            NchN_g = cp.einsum("eki,ekl,elj->eij", N_g, CH_g, N_g)
            D_all_g = E_g[:, None, None] * NchN_g
            self._assemble_kff_gpu(D_all_g)

            U_g = cp.zeros(self.ndof, dtype=cp.float64)
            U_g[self._fd_g] = self._solve_free_gpu_dev(self._F_fd_g)

            Ue_g = U_g[self._edof0_g]                                  # (nele,24)
            eps_g = cp.einsum("gsd,ed->egs", self._B_int_g, Ue_g)      # (nele,8,6)
            Neps_g = cp.einsum("eik,egk->egi", N_g, eps_g)
            CH_Neps_g = cp.einsum("eij,egj->egi", CH_g, Neps_g)
            ce0_g = cp.einsum("egi,egi->e", Neps_g, CH_Neps_g)
            c = float(cp.sum(E_g * ce0_g))

            ce0 = cp.asnumpy(ce0_g)
            dc_dE = -ce0
            dc_dz = self.filter_z_T(dc_dE * dE_drt)
            dc_dFrac = cp.asnumpy(-E_g * cp.einsum("egi,eij,egj->e", Neps_g, dCH_g, Neps_g))

            def ang_sens_gpu(dN_np):
                dN_g = cp.asarray(dN_np, dtype=cp.float64)
                dNeps_g = cp.einsum("eik,egk->egi", dN_g, eps_g)
                return cp.asnumpy(-E_g * 2.0 * cp.einsum("egi,egi->e", dNeps_g, CH_Neps_g))

            s0, s1, s2 = ang_sens_gpu(dN0), ang_sens_gpu(dN1), ang_sens_gpu(dN2)
            U = cp.asnumpy(U_g)
            eps_avg = cp.asnumpy(eps_g.mean(axis=1)) if return_strain else None
        else:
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
            dc_dz = self.filter_z_T(dc_dE * dE_drt)

            dc_dFrac = -E_simp * np.einsum("egi,eij,egj->e", Neps, dCH, Neps, optimize=True)

            def ang_sens(dN):
                dNeps = np.einsum("eik,egk->egi", dN, eps, optimize=True)
                return -E_simp * 2.0 * np.einsum("egi,eij,egj->e", dNeps, CH, Neps, optimize=True)

            s0, s1, s2 = ang_sens(dN0), ang_sens(dN1), ang_sens(dN2)
            eps_avg = eps.mean(axis=1) if return_strain else None

        # volume constraint (presence x spinodal density)
        V = rho_bar * Frac
        vol = float(np.mean(V))
        dvol_dz = self.filter_z_T(d_rho_bar * Frac / nele)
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
            result["eps_avg"] = eps_avg
        return result


def nematic_orientation_regularization(
    fea: SpinodalFEA,
    U_rot: np.ndarray,
    rho_bar: Optional[np.ndarray] = None,
    axis_weights=(0.0, 0.0, 1.0),
):
    """Sign-invariant spatial smoothness regularizer on SO(3)^nele using rank-1
    nematic orientation tensors Q_{e,a} = d_{e,a} (x) d_{e,a}:

        R_ori(U) = 1 / (2 * sum(m)) * sum_a w_a * sum_e m_e * ||Q_{e,a} - H~ Q_{a}||_F^2,

    where H~ v = (H v) / Hs is the FEA's exact mirror-symmetric density filter
    and m_e = max(rho_bar_e, 1e-3). Strictly invariant to d_{e,a} -> -d_{e,a}
    (no nematic sign-flip seams!).

    Returns `(R_val: float, dR_domega: ndarray (nele, 3))` with exact analytic
    Riemannian gradient under left perturbation U(w) = exp([w]_x) @ U.
    """
    nele = fea.nele
    if rho_bar is None:
        m = np.ones(nele, dtype=np.float64)
    else:
        m = np.maximum(np.asarray(rho_bar, dtype=np.float64).ravel(), 1e-3)
    m_sum = float(np.sum(m))
    inv_msum = 1.0 / max(m_sum, 1e-12)

    R_val = 0.0
    grad = np.zeros((nele, 3), dtype=np.float64)
    sym_pairs = ((0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0), (0, 1, 2.0), (0, 2, 2.0), (1, 2, 2.0))

    for ax_i, wa in enumerate(axis_weights):
        wa = float(wa)
        if wa <= 0.0:
            continue
        d = U_rot[:, :, ax_i]                             # (nele, 3) unit axis
        # Build 6 unique symmetric components of Q = d (x) d
        G = np.empty((nele, 3, 3), dtype=np.float64)
        for i, j, mult in sym_pairs:
            q_ij = d[:, i] * d[:, j]
            e_ij = q_ij - fea.filter_fwd(q_ij)
            R_val += 0.5 * wa * inv_msum * mult * float(np.sum(m * e_ij * e_ij))
            w_ij = m * e_ij
            g_ij = (wa * inv_msum) * (w_ij - fea.filter_T(w_ij))
            G[:, i, j] = g_ij
            if i != j:
                G[:, j, i] = g_ij
        # dR/domega = 2 * d x (G d)
        Gd = np.einsum("eij,ej->ei", G, d)
        grad += 2.0 * np.cross(d, Gd)

    return float(R_val), grad
