"""
Multiphysics extensions for multiscale spinodoid topology optimization:

  1. 3D Periodic Boundary Condition (PBC) Scalar Thermal Homogenization
     (`homogenize_thermal_rve`) via H8 + 3D FFT Green's-function PCG
     (both CPU and CuPy GPU backends), computing the exact 3x3 effective
     conductivity tensor k^H.
  2. Differentiable orthotropic thermal conductivity law for continuous-angle
     spinodoids (`spinodoid_thermal_conductivity`), with exact analytic
     derivatives w.r.t. (rho, theta1, theta2, theta3) and SO(3) rotation.
  3. Coupled Thermo-Mechanical Multiscale FEA & MMA+SO(3) Optimizer
     (`ThermoMechanicalSpinodoidFEA`, `optimize_thermo_mechanical`) jointly
     minimizing mechanical + thermal compliance under a volume constraint.
  4. Exact Adjoint P-Norm Von Mises Stress Constraint
     (`compute_pnorm_stress_and_grad`) enabling 2-constraint MMA (`m=2`,
     volume + max stress) in `ContinuousSpinodoidFEA`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from . import spinodal_material as sm
from .continuous_fea import ContinuousOptOptions, ContinuousSpinodoidFEA, morphology_breakdown
from .fea_element import _NAT
from .homogenization import _CORNERS
from .interpolation import macro_interpolation
from .mma import MMASolver
from .optimizer import RiemannianSO3Updater
from .spinodal_fea import SpinodalParams, nematic_orientation_regularization
from .surrogate import project_thetas_feasible


# ============================================================ 1. Scalar H8 Thermal Element
def thermal_B_gauss(h: float = 1.0) -> Tuple[np.ndarray, float]:
    """2x2x2 Gauss-point scalar temperature-gradient matrices `B_g:(8, 3, 8)`
    and scalar Gauss weight `w_g = h^3 / 8` for an H8 cube of edge `h`."""
    gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
    nat = _NAT  # (8, 3) in {-1, +1}^3
    B_list = []
    inv_4h = 1.0 / (4.0 * float(h))
    for xi in gp:
        for eta in gp:
            for zeta in gp:
                dN = np.empty((3, 8), dtype=np.float64)
                dN[0] = nat[:, 0] * (1.0 + nat[:, 1] * eta) * (1.0 + nat[:, 2] * zeta) * inv_4h
                dN[1] = (1.0 + nat[:, 0] * xi) * nat[:, 1] * (1.0 + nat[:, 2] * zeta) * inv_4h
                dN[2] = (1.0 + nat[:, 0] * xi) * (1.0 + nat[:, 1] * eta) * nat[:, 2] * inv_4h
                B_list.append(dN)
    return np.asarray(B_list, dtype=np.float64), (float(h) ** 3) / 8.0


def thermal_element_KE_and_F(h: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Unit-conductivity isotropic H8 thermal stiffness `KE_th:(8,8)` and
    macroscopic unit-gradient load matrix `FE_th:(8,3)` where
    `FE_th[:, j] = int_Oe B_T^T e_j dV`."""
    B_g, w = thermal_B_gauss(h)
    KE = np.zeros((8, 8), dtype=np.float64)
    FE = np.zeros((8, 3), dtype=np.float64)
    for g in range(8):
        KE += w * (B_g[g].T @ B_g[g])
        FE += w * B_g[g].T
    return 0.5 * (KE + KE.T), FE


def _build_thermal_Mmat(h: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(B_int_th:(8,3,8), Mmat_th:(9,64))` so that for any element
    3x3 conductivity tensor `K_e`, `K_e.ravel() @ Mmat_th` yields the flattened
    8x8 thermal stiffness matrix `KE_e.ravel()`."""
    B_g, w = thermal_B_gauss(h)
    B_int = B_g * math.sqrt(w)
    # KE_e[a, b] = sum_{g, p, q} B_int[g, p, a] * K_e[p, q] * B_int[g, q, b]
    Mmat = np.einsum("gpa,gqb->pqab", B_int, B_int).reshape(9, 64)
    return B_int, np.ascontiguousarray(Mmat, dtype=np.float64)


# ============================================================ 2. 3D PBC Thermal Homogenization
def homogenize_thermal_rve(
    solid_mask: np.ndarray,
    k_solid: float = 1.0,
    k_void: float = 1e-4,
    solver: str = "fft_pcg",
    tol: float = 1e-9,
    maxiter: int = 800,
    return_info: bool = False,
):
    """Exact 3D periodic H8 thermal homogenization returning the 3x3 effective
    thermal conductivity tensor `k^H`.

    Solves the 3 periodic fluctuation cell problems:
        K_glob chi^{(j)} = -F^{(j)},   j in {0, 1, 2}
    with FFT Green's-function preconditioned conjugate gradients (`fft_pcg` on
    CPU or `fft_pcg_gpu` on CuPy GPU with automatic CPU fallback).
    """
    mask = np.asarray(solid_mask, dtype=bool)
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {mask.shape}")
    nx, ny, nz = mask.shape
    h = 1.0 / nx
    vol_tot = float(nx * ny * nz) * (h ** 3)
    k_elem = np.where(mask, float(k_solid), float(k_void)).astype(np.float64)
    k_flat = k_elem.ravel()
    KE, FE = thermal_element_KE_and_F(h)

    # Periodic node table for every element: (nele, 8)
    ix = np.arange(nx, dtype=np.int32)
    iy = np.arange(ny, dtype=np.int32)
    iz = np.arange(nz, dtype=np.int32)
    EX, EY, EZ = np.meshgrid(ix, iy, iz, indexing="ij")
    EX = EX.ravel(); EY = EY.ravel(); EZ = EZ.ravel()
    nnodes = nx * ny * nz
    enod = np.empty((nnodes, 8), dtype=np.int32)
    for a in range(8):
        dx, dy, dz = _CORNERS[a]
        enod[:, a] = (((EX + dx) % nx) * ny + ((EY + dy) % ny)) * nz + ((EZ + dz) % nz)
    flat_n = enod.ravel()

    # Right-hand sides: F_glob[:, j] = sum_e k_e * FE[:, j], solve K chi = -F_glob
    F_glob = np.zeros((nnodes, 3), dtype=np.float64)
    for j in range(3):
        vals = (k_flat[:, None] * FE[None, :, j]).ravel()
        F_glob[:, j] = np.bincount(flat_n, weights=vals, minlength=nnodes)
    RHS = -F_glob
    RHS -= RHS.mean(axis=0, keepdims=True)

    # Periodic FFT Green's operator symbol for uniform reference conductivity k_ref
    k_ref = 0.5 * (float(k_solid) + float(k_void))
    stencil = np.zeros((3, 3, 3), dtype=np.float64)
    for a in range(8):
        ax, ay, az = _CORNERS[a]
        for b in range(8):
            bx, by, bz = _CORNERS[b]
            stencil[(bx - ax) + 1, (by - ay) + 1, (bz - az) + 1] += KE[a, b]
    qx = 2.0 * np.pi * np.fft.fftfreq(nx)[:, None, None]
    qy = 2.0 * np.pi * np.fft.fftfreq(ny)[None, :, None]
    qz = 2.0 * np.pi * np.fft.rfftfreq(nz)[None, None, :]
    L_hat = np.zeros((nx, ny, nz // 2 + 1), dtype=np.complex128)
    for ox in (-1, 0, 1):
        ex_f = np.exp(1j * ox * qx)
        for oy in (-1, 0, 1):
            ey_f = np.exp(1j * oy * qy)
            for oz in (-1, 0, 1):
                c = stencil[ox + 1, oy + 1, oz + 1]
                if abs(c) > 0.0:
                    L_hat += c * (ex_f * ey_f * np.exp(1j * oz * qz))
    L_real = np.real(L_hat) * k_ref
    inv_L = np.zeros_like(L_real)
    nz_mask = np.abs(L_real) > 1e-14 * max(float(np.max(np.abs(L_real))), 1.0)
    inv_L[nz_mask] = 1.0 / L_real[nz_mask]
    inv_L[0, 0, 0] = 0.0

    used_gpu = False
    iters_list = []
    chi = np.zeros((nnodes, 3), dtype=np.float64)

    if solver == "fft_pcg_gpu":
        try:
            import cupy as cp
            import cupyx
            from cupyx.scipy import fft as cp_fft

            KE_g = cp.asarray(KE)
            k_g = cp.asarray(k_flat)
            enod_g = cp.asarray(enod)
            flat_n_g = cp.asarray(flat_n)
            inv_L_g = cp.asarray(inv_L)

            def apply_K_g(u_g):
                ue = u_g[enod_g]                             # (nele, 8)
                fe = (ue @ KE_g) * k_g[:, None]
                y = cp.zeros(nnodes, dtype=cp.float64)
                cupyx.scatter_add(y, flat_n_g, fe.ravel())
                return y

            def apply_M_g(r_g):
                R = cp_fft.rfftn(r_g.reshape(nx, ny, nz))
                Z = R * inv_L_g
                z = cp_fft.irfftn(Z, s=(nx, ny, nz)).ravel()
                z -= cp.mean(z)
                return z

            for j in range(3):
                b = cp.asarray(RHS[:, j])
                bn2 = float(cp.dot(b, b))
                if bn2 < 1e-30:
                    iters_list.append(0)
                    continue
                x = cp.zeros(nnodes, dtype=cp.float64)
                r = b.copy()
                z = apply_M_g(r)
                p = z.copy()
                rz = float(cp.dot(r, z))
                tol2 = (tol * tol) * bn2
                it_done = maxiter
                for it in range(1, maxiter + 1):
                    Ap = apply_K_g(p)
                    pAp = float(cp.dot(p, Ap))
                    alpha = rz / max(pAp, 1e-300)
                    x += alpha * p
                    r -= alpha * Ap
                    if float(cp.dot(r, r)) <= tol2:
                        it_done = it
                        break
                    z = apply_M_g(r)
                    rz_new = float(cp.dot(r, z))
                    p = z + (rz_new / max(rz, 1e-300)) * p
                    rz = rz_new
                x -= cp.mean(x)
                chi[:, j] = cp.asnumpy(x)
                iters_list.append(it_done)
            used_gpu = True
        except Exception as exc:
            print(f"[homog_th:gpu] fallback to CPU fft_pcg ({exc})")

    if not used_gpu:
        def apply_K_cpu(u):
            fe = (u[enod] @ KE) * k_flat[:, None]
            return np.bincount(flat_n, weights=fe.ravel(), minlength=nnodes)

        def apply_M_cpu(r):
            R = np.fft.rfftn(r.reshape(nx, ny, nz))
            z = np.fft.irfftn(R * inv_L, s=(nx, ny, nz)).ravel()
            z -= z.mean()
            return z

        for j in range(3):
            b = RHS[:, j]
            bn2 = float(np.dot(b, b))
            if bn2 < 1e-30:
                iters_list.append(0)
                continue
            x = np.zeros(nnodes, dtype=np.float64)
            r = b.copy()
            z = apply_M_cpu(r)
            p = z.copy()
            rz = float(np.dot(r, z))
            tol2 = (tol * tol) * bn2
            it_done = maxiter
            for it in range(1, maxiter + 1):
                Ap = apply_K_cpu(p)
                pAp = float(np.dot(p, Ap))
                alpha = rz / max(pAp, 1e-300)
                x += alpha * p
                r -= alpha * Ap
                if float(np.dot(r, r)) <= tol2:
                    it_done = it
                    break
                z = apply_M_cpu(r)
                rz_new = float(np.dot(r, z))
                p = z + (rz_new / max(rz, 1e-300)) * p
                rz = rz_new
            x -= x.mean()
            chi[:, j] = x
            iters_list.append(it_done)

    # Effective conductivity: k^H_ij = (1/|Omega|) * (mean(k)*|Omega|*delta_ij + F_glob[:,i]^T chi[:,j])
    k_mean = float(np.mean(k_flat))
    kH = np.eye(3, dtype=np.float64) * k_mean + (F_glob.T @ chi) / vol_tot
    kH = 0.5 * (kH + kH.T)
    if return_info:
        return kH, dict(
            solver="fft_pcg_gpu" if used_gpu else "fft_pcg",
            pcg_iters=iters_list,
            vol_frac=float(np.mean(mask)),
        )
    return kH


# ============================================================ 3. Differentiable Spinodoid Thermal Law
def spinodoid_thermal_conductivity(
    rho: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    t3: np.ndarray,
    k_solid: float = 1.0,
    aniso_strength: float = 0.42,
    return_grad: bool = True,
):
    """Differentiable orthotropic principal thermal conductivity model for
    continuous-angle spinodoids `(rho, theta1, theta2, theta3)`:

      k_iso(rho) = k_solid * 2*rho / (3 - rho)              (Hashin-Shtrikman)
      s_a = 1 - cos(rad(theta_a)) + eps,  w_a = s_a / sum(s)
      g_a = 1 - alpha * (3*w_a - 1) * (1 - rho)
      k_a = k_iso(rho) * g_a

    Physically consistent with spinodoid topology:
      * Isotropic (t1=t2=t3): k1 = k2 = k3 = k_iso(rho).
      * Columnar  (t1=t2>0, t3=0): high k3 along columns, lower k1=k2 across.
      * Lamellar  (t3>0, t1=t2=0): high k1=k2 in-plane, lower k3 across plates.

    Returns `k_diag:(n,3)` (and if `return_grad`, also `dk_drho:(n,3)`,
    `dk_dt1:(n,3)`, `dk_dt2:(n,3)`, `dk_dt3:(n,3)` in deg^-1).
    """
    r = np.asarray(rho, dtype=np.float64).ravel()
    th = np.column_stack([
        np.asarray(t1, dtype=np.float64).ravel(),
        np.asarray(t2, dtype=np.float64).ravel(),
        np.asarray(t3, dtype=np.float64).ravel(),
    ])
    deg2rad = math.pi / 180.0
    th_rad = th * deg2rad
    eps_s = 1e-4

    s = (1.0 - np.cos(th_rad)) + eps_s                   # (n, 3)
    ds_dt = np.sin(th_rad) * deg2rad                     # (n, 3)
    S = np.sum(s, axis=1, keepdims=True)                 # (n, 1)
    w = s / S                                            # (n, 3)

    denom = 3.0 - r
    k_iso = float(k_solid) * (2.0 * r / denom)           # (n,)
    dk_iso = float(k_solid) * (6.0 / (denom * denom))    # (n,)

    alpha = float(aniso_strength)
    g = 1.0 - alpha * (3.0 * w - 1.0) * (1.0 - r)[:, None]  # (n, 3)
    k_diag = k_iso[:, None] * g

    if not return_grad:
        return k_diag

    dg_dr = alpha * (3.0 * w - 1.0)
    dk_drho = dk_iso[:, None] * g + k_iso[:, None] * dg_dr

    # dw_a / dt_b = ((delta_ab - w_a) / S) * ds_b / dt_b
    # dk_a / dt_b = k_iso * (-3 * alpha * (1 - r)) * dw_a / dt_b
    pref = (-3.0 * alpha * k_iso * (1.0 - r))[:, None] / S  # (n, 1)
    dk_dt_list = []
    for b in range(3):
        delta = np.zeros(3, dtype=np.float64)
        delta[b] = 1.0
        dw_dtb = (delta[None, :] - w) * ds_dt[:, b:b + 1]
        dk_dt_list.append(pref * dw_dtb)

    return k_diag, dk_drho, dk_dt_list[0], dk_dt_list[1], dk_dt_list[2]


# ============================================================ 4. Coupled Thermo-Mechanical FEA & Opt
class ThermoMechanicalSpinodoidFEA:
    """Coupled 3D multiscale thermo-mechanical FEA wrapping a
    `ContinuousSpinodoidFEA` and adding a conforming scalar H8 thermal system
    on the exact same `(nelx, nely, nelz)` mesh."""

    def __init__(
        self,
        mech_fea: ContinuousSpinodoidFEA,
        Q_heat: np.ndarray,
        free_th_nodes0: np.ndarray,
        k_solid: float = 1.0,
        k_min: float = 1e-3,
        penal_th: float = 3.0,
        aniso_strength: float = 0.42,
        use_pardiso: Optional[bool] = None,
    ):
        self.mech = mech_fea
        self.nelx, self.nely, self.nelz = mech_fea.nelx, mech_fea.nely, mech_fea.nelz
        self.nele = mech_fea.nele
        self.nnodes = (self.nelx + 1) * (self.nely + 1) * (self.nelz + 1)
        self.Q = np.asarray(Q_heat, dtype=np.float64).ravel()
        if self.Q.size != self.nnodes:
            raise ValueError(f"Q_heat length {self.Q.size} != nnodes {self.nnodes}")
        self.free_th = np.asarray(free_th_nodes0, dtype=np.int32).ravel()
        self.k_solid = float(k_solid)
        self.k_min = float(k_min)
        self.penal_th = float(penal_th)
        self.aniso_strength = float(aniso_strength)

        # Select thermal sparse direct solver (PyPardiso when available & requested)
        if use_pardiso is None:
            mech_solver = getattr(mech_fea, "_solver", None)
            mech_mod = getattr(mech_solver, "__module__", "") if mech_solver is not None else ""
            want_pardiso = mech_mod.startswith("pypardiso") or bool(getattr(mech_fea, "_gpu", False))
        else:
            want_pardiso = bool(use_pardiso)
        self._th_solver = spsolve
        if want_pardiso:
            try:
                import pypardiso
                self._th_solver = pypardiso.spsolve
            except Exception:
                self._th_solver = spsolve

        # Element scalar node connectivity directly from mech_fea.edof0 (every 3rd entry // 3)
        self.enod0 = np.ascontiguousarray(mech_fea.edof0[:, 0::3] // 3, dtype=np.int32)
        self.B_int_th, self.Mmat_th = _build_thermal_Mmat(h=getattr(mech_fea, "h", 1.0))

        # Precompute CSR sparsity map for Kff_th
        iK = np.repeat(self.enod0, 8, axis=1).ravel()
        jK = np.tile(self.enod0, (1, 8)).ravel()
        nfree = self.free_th.size
        fmap = np.full(self.nnodes, -1, dtype=np.int32)
        fmap[self.free_th] = np.arange(nfree, dtype=np.int32)
        ri, cj = fmap[iK], fmap[jK]
        self._active_th = (ri >= 0) & (cj >= 0)
        rf, cf = ri[self._active_th], cj[self._active_th]
        keys = rf.astype(np.int64) * nfree + cf.astype(np.int64)
        order = np.argsort(keys, kind="mergesort")
        sk = keys[order]
        change = np.empty(sk.size, dtype=bool)
        change[0] = True
        change[1:] = sk[1:] != sk[:-1]
        uid = np.cumsum(change) - 1
        self._dup_r_th = np.empty(rf.size, dtype=np.int32)
        self._dup_r_th[order] = uid
        ur = rf[order][change]
        uc = cf[order][change]
        indptr = np.zeros(nfree + 1, dtype=np.int32)
        np.add.at(indptr, ur + 1, 1)
        np.cumsum(indptr, out=indptr)
        self.Kff_th = sp.csr_matrix(
            (np.zeros(uc.size, dtype=np.float64), uc.astype(np.int32), indptr),
            shape=(nfree, nfree),
        )

    def analyze_thermal(
        self,
        z: np.ndarray,
        Frac: np.ndarray,
        t1: np.ndarray,
        t2: np.ndarray,
        t3: np.ndarray,
        params: SpinodalParams,
        U_rot: np.ndarray,
        filter_theta: bool = True,
    ) -> Dict:
        nele = self.nele
        rho_tilde = self.mech.filter_z_fwd(z)
        E_th, dE_drt, rho_bar, _ = macro_interpolation(
            rho_tilde, self.penal_th, params.beta, params.eta, self.k_min
        )
        if filter_theta:
            t1_p = self.mech.filter_fwd(t1)
            t2_p = self.mech.filter_fwd(t2)
            t3_p = self.mech.filter_fwd(t3)
        else:
            t1_p, t2_p, t3_p = t1, t2, t3

        k_diag, dk_dr, dk_dt1, dk_dt2, dk_dt3 = spinodoid_thermal_conductivity(
            Frac, t1_p, t2_p, t3_p,
            k_solid=self.k_solid, aniso_strength=self.aniso_strength, return_grad=True,
        )
        # Global rotated conductivity tensor K_e = U_e @ diag(k_e) @ U_e^T
        K_rot = np.einsum("eik,ek,ejk->eij", U_rot, k_diag, U_rot)
        D_th_all = E_th[:, None, None] * K_rot

        elem_vals = (D_th_all.reshape(nele, 9) @ self.Mmat_th).ravel()
        self.Kff_th.data[:] = np.bincount(
            self._dup_r_th, weights=elem_vals[self._active_th], minlength=self.Kff_th.data.size
        )

        T = np.zeros(self.nnodes, dtype=np.float64)
        T[self.free_th] = self._th_solver(self.Kff_th, self.Q[self.free_th])
        c_th = float(np.dot(self.Q, T))

        # Per-element temperature gradient at 8 scaled Gauss points: g:(nele, 8, 3)
        Te = T[self.enod0]                                             # (nele, 8)
        grad_g = np.einsum("gda,ea->egd", self.B_int_th, Te)           # (nele, 8, 3)
        # Local-frame gradient: g_loc = U^T @ g
        g_loc = np.einsum("eik,egi->egk", U_rot, grad_g)               # (nele, 8, 3)
        g_loc2 = np.sum(g_loc * g_loc, axis=1)                         # (nele, 3)

        ce0_th = np.sum(k_diag * g_loc2, axis=1)                       # (nele,)
        dc_dz = self.mech.filter_z_T(-ce0_th * dE_drt)
        dc_dFrac = -E_th * np.sum(dk_dr * g_loc2, axis=1)
        dc_dt1_p = -E_th * np.sum(dk_dt1 * g_loc2, axis=1)
        dc_dt2_p = -E_th * np.sum(dk_dt2 * g_loc2, axis=1)
        dc_dt3_p = -E_th * np.sum(dk_dt3 * g_loc2, axis=1)

        if filter_theta:
            dc_dt1 = self.mech.filter_T(dc_dt1_p)
            dc_dt2 = self.mech.filter_T(dc_dt2_p)
            dc_dt3 = self.mech.filter_T(dc_dt3_p)
        else:
            dc_dt1, dc_dt2, dc_dt3 = dc_dt1_p, dc_dt2_p, dc_dt3_p

        # Exact SO(3) torque sensitivity: d(c_th)/d(omega_e) = -2 * E_th * sum_g (q_g x grad_g)
        q_g = np.einsum("eij,egj->egi", K_rot, grad_g)                 # (nele, 8, 3)
        dc_domega = -2.0 * E_th[:, None] * np.sum(np.cross(q_g, grad_g), axis=1)

        return dict(
            T=T, c_th=c_th, K_rot=K_rot, k_diag=k_diag,
            dc_th_dz=dc_dz, dc_th_dFrac=dc_dFrac,
            dc_th_dt1=dc_dt1, dc_th_dt2=dc_dt2, dc_th_dt3=dc_dt3,
            dc_th_domega=dc_domega,
        )

    def analyze_coupled(
        self,
        z: np.ndarray,
        Frac: np.ndarray,
        t1: np.ndarray,
        t2: np.ndarray,
        t3: np.ndarray,
        params: SpinodalParams,
        U_rot: np.ndarray,
        w_mech: float = 0.5,
        w_th: float = 0.5,
        c_m0: float = 1.0,
        c_t0: float = 1.0,
        filter_theta: bool = True,
    ) -> Dict:
        om = self.mech.analyze_continuous(
            z, Frac, t1, t2, t3, params, U_rot, filter_theta=filter_theta
        )
        ot = self.analyze_thermal(
            z, Frac, t1, t2, t3, params, U_rot, filter_theta=filter_theta
        )
        sm_w = float(w_mech) / max(abs(float(c_m0)), 1e-12)
        st_w = float(w_th) / max(abs(float(c_t0)), 1e-12)
        J = sm_w * om["c"] + st_w * ot["c_th"]
        out = dict(om)
        out.update(
            T=ot["T"], c_mech=om["c"], c_th=ot["c_th"], J=J, k_diag=ot["k_diag"],
            dJ_dz=sm_w * om["dc_dz"] + st_w * ot["dc_th_dz"],
            dJ_dFrac=sm_w * om["dc_dFrac"] + st_w * ot["dc_th_dFrac"],
            dJ_dt1=sm_w * om["dc_dt1"] + st_w * ot["dc_th_dt1"],
            dJ_dt2=sm_w * om["dc_dt2"] + st_w * ot["dc_th_dt2"],
            dJ_dt3=sm_w * om["dc_dt3"] + st_w * ot["dc_th_dt3"],
            dJ_domega=sm_w * om["dc_domega"] + st_w * ot["dc_th_domega"],
        )
        return out


def optimize_thermo_mechanical(
    tm_fea: ThermoMechanicalSpinodoidFEA,
    opt: ContinuousOptOptions,
    w_mech: float = 0.5,
    w_th: float = 0.5,
) -> Dict:
    """Joint thermo-mechanical continuous-spinodoid MMA + Riemannian SO(3)
    optimization minimizing `w_mech * c_mech/c_m0 + w_th * c_th/c_t0`."""
    fea = tm_fea.mech
    nele = fea.nele
    rho0 = 0.5 * (opt.rho_min + opt.rho_max)
    frac0 = opt.rho_min if not opt.optimize_density else rho0
    z = np.full(nele, min(opt.volfrac / max(frac0, 1e-9), 1.0))
    Frac = np.full(nele, frac0)
    t1 = np.full(nele, float(opt.init_thetas[0]))
    t2 = np.full(nele, float(opt.init_thetas[1]))
    t3 = np.full(nele, float(opt.init_thetas[2]))
    U_rot = np.broadcast_to(np.eye(3), (nele, 3, 3)).copy()

    passive_void = np.zeros(nele, dtype=bool)
    if opt.passive_void is not None:
        passive_void = np.asarray(opt.passive_void, dtype=bool).ravel()
        fea.set_passive_void(passive_void)
        z[passive_void] = 0.0
    else:
        fea.set_passive_void(None)

    passive_z = np.zeros(nele, dtype=bool)
    if opt.passive_z is not None:
        passive_z = np.asarray(opt.passive_z, dtype=bool).ravel() & ~passive_void
        z[passive_z] = 1.0
        if opt.passive_frac_value is not None:
            Frac[passive_z] = float(np.clip(opt.passive_frac_value, opt.rho_min, opt.rho_max))

    z_lo, z_hi = np.zeros(nele), np.ones(nele)
    f_lo, f_hi = np.full(nele, opt.rho_min), np.full(nele, opt.rho_max)
    t_lo, t_hi = np.zeros(3 * nele), np.ones(3 * nele)
    mv_z = np.full(nele, opt.move_z)
    mv_f = np.full(nele, opt.move_frac if opt.optimize_density else 0.0)
    mv_t = np.full(3 * nele, (opt.move_theta_deg / 90.0) if opt.optimize_thetas else 0.0)

    if passive_void.any():
        z_lo[passive_void] = 0.0; z_hi[passive_void] = 0.0; mv_z[passive_void] = 0.0
    if passive_z.any():
        z_lo[passive_z] = 1.0; z_hi[passive_z] = 1.0; mv_z[passive_z] = 0.0

    mma = MMASolver(
        np.concatenate([z_lo, f_lo, t_lo]),
        np.concatenate([z_hi, f_hi, t_hi]),
        m=1,
        move=np.concatenate([mv_z, mv_f, mv_t]),
    )
    so3_updater = RiemannianSO3Updater(move_angle=opt.move_angle, momentum=opt.orient_momentum)
    p0 = opt.penal_steps[0] if opt.penal_steps else opt.penal
    params = SpinodalParams(penal=p0, beta=opt.beta0, eta=opt.eta, Emin=opt.Emin)
    cont_k, cont_iters = 0, 0
    cont_done = not opt.penal_steps
    beta_start = None if opt.penal_steps else min(80, opt.max_iter // 2)
    zeros_3n = np.zeros(3 * nele, dtype=float)

    c_m0, c_t0 = None, None
    hist = {"J": [], "c_mech": [], "c_th": [], "vol": [], "g": []}
    last = None

    for it in range(opt.max_iter):
        if opt.penal_steps:
            if not cont_done and cont_iters >= opt.penal_iters[cont_k]:
                cont_k += 1; cont_iters = 0
                if cont_k >= len(opt.penal_steps):
                    cont_done = True; beta_start = it
                else:
                    mma.reset_asymptotes(); so3_updater.reset_scale()
            params.penal = opt.penal_steps[min(cont_k, len(opt.penal_steps) - 1)]
        if beta_start is not None and it > beta_start and (it - beta_start) % opt.beta_period == 0:
            if opt.beta_add > 0:
                params.beta = min(params.beta + opt.beta_add, opt.beta_max)
            else:
                params.beta = min(params.beta * opt.beta_growth, opt.beta_max)

        if c_m0 is None:
            o0 = tm_fea.analyze_coupled(z, Frac, t1, t2, t3, params, U_rot, w_mech, w_th, 1.0, 1.0, opt.filter_theta)
            c_m0 = max(abs(o0["c_mech"]), 1e-12)
            c_t0 = max(abs(o0["c_th"]), 1e-12)

        out = tm_fea.analyze_coupled(
            z, Frac, t1, t2, t3, params, U_rot,
            w_mech=w_mech, w_th=w_th, c_m0=c_m0, c_t0=c_t0, filter_theta=opt.filter_theta,
        )
        J, vol = out["J"], out["vol"]
        g = vol - opt.volfrac

        z_old, f_old = z.copy(), Frac.copy()
        t_old = np.column_stack([t1, t2, t3])

        x_old = np.concatenate([z, Frac, t1 / 90.0, t2 / 90.0, t3 / 90.0])
        f0_scale = 10.0
        v_scale = 1.0 / max(opt.volfrac, 1e-6)
        df0 = np.concatenate([
            out["dJ_dz"], out["dJ_dFrac"],
            90.0 * out["dJ_dt1"], 90.0 * out["dJ_dt2"], 90.0 * out["dJ_dt3"],
        ]) * f0_scale
        dfdx = np.concatenate([out["dvol_dz"], out["dvol_dFrac"], zeros_3n])[None, :] * v_scale
        x_new = mma.update(x_old, J * f0_scale, df0, np.array([g * v_scale]), dfdx)
        z = x_new[:nele]
        Frac = x_new[nele:2 * nele]
        if opt.optimize_thetas:
            th_new = np.column_stack([
                90.0 * x_new[2 * nele:3 * nele],
                90.0 * x_new[3 * nele:4 * nele],
                90.0 * x_new[4 * nele:5 * nele],
            ])
            th_new = project_thetas_feasible(th_new, 0.0, 90.0, sum_min=opt.theta_sum_min)
            t1, t2, t3 = th_new[:, 0], th_new[:, 1], th_new[:, 2]

        f_ori, g_ori = J, out["dJ_domega"]
        if opt.orient_reg > 0.0:
            r_val, dr_dw = nematic_orientation_regularization(
                fea, U_rot, out["rho_bar"], axis_weights=(0.5, 0.5, 1.0)
            )
            f_ori += opt.orient_reg * r_val
            g_ori = g_ori + opt.orient_reg * dr_dw
        U_rot, ang_chg = so3_updater.update(U_rot, f_ori, g_ori, active_mask=(out["rho_bar"] > 0.1))

        t_chg = float(np.mean(np.abs(np.column_stack([t1, t2, t3]) - t_old))) / 90.0
        change = float(
            (np.mean(np.abs(z - z_old)) + np.mean(np.abs(Frac - f_old)) + t_chg + ang_chg) / 4.0
        )

        hist["J"].append(J); hist["c_mech"].append(out["c_mech"])
        hist["c_th"].append(out["c_th"]); hist["vol"].append(vol); hist["g"].append(g)
        cont_iters += 1
        last = out
        if opt.verbose and (it % opt.log_every == 0 or it == opt.max_iter - 1):
            mb = morphology_breakdown(out["theta1_phys"], out["theta2_phys"], out["theta3_phys"],
                                      mask=(out["rho_bar"] >= 0.5))
            print(f"[TM] it {it:3d} | J={J:.4f} | c_m={out['c_mech']:.3e} | c_th={out['c_th']:.3e} "
                  f"| vol={vol:.4f} | L={100*mb['lamellar']:4.1f}% C={100*mb['columnar']:4.1f}%", flush=True)
        if change < opt.tol and params.beta >= opt.beta_max - 1e-9 and abs(g) < 1e-3:
            if opt.verbose:
                print(f"[TM] Converged at it {it} (change={change:.2e}, beta={params.beta:.1f}).")
            break

    # Re-evaluate at the final updated design so returned fields match (z, Frac, t, U_rot)
    if c_m0 is None:
        o0 = tm_fea.analyze_coupled(z, Frac, t1, t2, t3, params, U_rot, w_mech, w_th, 1.0, 1.0, opt.filter_theta)
        c_m0 = max(abs(o0["c_mech"]), 1e-12)
        c_t0 = max(abs(o0["c_th"]), 1e-12)
    last = tm_fea.analyze_coupled(
        z, Frac, t1, t2, t3, params, U_rot,
        w_mech=w_mech, w_th=w_th, c_m0=c_m0, c_t0=c_t0, filter_theta=opt.filter_theta,
    )

    alpha, beta, gamma = sm.rot3_to_euler(U_rot)
    return dict(
        z=z, Frac=Frac,
        theta1_raw=t1, theta2_raw=t2, theta3_raw=t3,
        theta1=last["theta1_phys"], theta2=last["theta2_phys"], theta3=last["theta3_phys"],
        alpha=alpha, beta=beta, gamma=gamma, U_rot=U_rot,
        J=last["J"], c_mech=last["c_mech"], c_th=last["c_th"],
        c_m0=c_m0, c_t0=c_t0, vol=last["vol"], rho_bar=last["rho_bar"],
        T=last["T"], V=last["V"], history=hist, params=params,
    )


# ============================================================ 5. Exact Adjoint P-Norm Von Mises Stress
_V_VM = np.array([
    [1.0, -0.5, -0.5, 0.0, 0.0, 0.0],
    [-0.5, 1.0, -0.5, 0.0, 0.0, 0.0],
    [-0.5, -0.5, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 3.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
], dtype=np.float64)


def compute_pnorm_stress_and_grad(
    fea: ContinuousSpinodoidFEA,
    z: np.ndarray,
    Frac: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    t3: np.ndarray,
    params: SpinodalParams,
    U_rot: np.ndarray,
    ana_out: Dict,
    p_norm: float = 8.0,
    q_relax: float = 0.5,
    filter_theta: bool = True,
) -> Dict:
    """Compute smooth P-norm relaxed macroscopic Von Mises stress `sigma_pn`
    and its **exact adjoint** sensitivities w.r.t. `(z, Frac, t1, t2, t3, omega)`
    for multi-constraint `MMASolver(m=2)` stress-constrained topology optimization.

    Supports both the 4D surrogate + analytic Bond rotation (`ContinuousSpinodoidFEA`)
    and the 7D rotated-RVE surrogate (`ContinuousSpinodoidFEA7D`). Uses the
    already-assembled stiffness `fea.Kff` (or GPU `fea._gKff`) from
    `fea.analyze_continuous(...)` and solves one adjoint system per loadcase.
    """
    nele = fea.nele
    n_lc = fea.n_lc
    is_7d = getattr(fea, "material_model", "4d") == "7d"
    U_all = ana_out["U"]
    if U_all.ndim == 1:
        U_all = U_all[:, None]

    # Recover exact macro/material sensitivities
    rho_tilde = fea.filter_z_fwd(z)
    E_simp, dE_drt, rho_bar, d_rho_bar = macro_interpolation(
        rho_tilde, params.penal, params.beta, params.eta, params.Emin
    )
    t1_p = ana_out["theta1_phys"]
    t2_p = ana_out["theta2_phys"]
    t3_p = ana_out["theta3_phys"]
    if is_7d:
        th_p = np.column_stack([t1_p, t2_p, t3_p])
        D_rot = np.asarray(ana_out["CH"], dtype=np.float64)
        CH = dCH_drho = dCH_dt1 = dCH_dt2 = dCH_dt3 = None
        N = dN0 = dN1 = dN2 = None
    else:
        CH, dCH_drho, dCH_dt1, dCH_dt2, dCH_dt3 = fea.surrogate.predict(
            Frac, t1_p, t2_p, t3_p, return_grad=True
        )
        N, dN0, dN1, dN2 = sm.rotation_voigt_from_U(U_rot)
        D_rot = np.einsum("eki,ekl,elj->eij", N, CH, N, optimize=True)

    # Center B-matrix of H8 element: exact average of the 8 unscaled Gauss points
    h_el = float(getattr(fea, "h", 1.0))
    B0 = np.mean(fea.B_int, axis=0) / math.sqrt((h_el ** 3) / 8.0)  # (6, 24)

    eps_rho = 1e-6
    eps_s = 1e-12
    eta = (rho_bar + eps_rho) ** q_relax
    deta_drb = q_relax * ((rho_bar + eps_rho) ** (q_relax - 1.0))

    # Forward stress evaluation across all loadcases
    eps0_all = np.empty((n_lc, nele, 6), dtype=np.float64)
    sig_raw_all = np.empty((n_lc, nele, 6), dtype=np.float64)
    sig_hat_all = np.empty((n_lc, nele, 6), dtype=np.float64)
    s_vm_all = np.empty((n_lc, nele), dtype=np.float64)
    for l in range(n_lc):
        Ue = U_all[fea.edof0, l]                                      # (nele, 24)
        e0 = Ue @ B0.T                                                # (nele, 6)
        s_raw = np.einsum("eij,ej->ei", D_rot, e0)                    # (nele, 6)
        s_hat = eta[:, None] * s_raw
        quad = np.einsum("ei,ij,ej->e", s_hat, _V_VM, s_hat)
        eps0_all[l] = e0
        sig_raw_all[l] = s_raw
        sig_hat_all[l] = s_hat
        s_vm_all[l] = np.sqrt(np.maximum(quad, 0.0) + eps_s * eps_s)

    M = float(n_lc * nele)
    s_max = float(np.max(s_vm_all))
    scale = max(s_max, 1e-12)
    s_scaled = s_vm_all / scale
    mean_p = float(np.mean(s_scaled ** p_norm))
    sigma_pn = scale * (mean_p ** (1.0 / p_norm))

    # d(sigma_pn) / d(s_vm[l, e]) = (1/M) * (sigma_pn / s_vm)^(1 - p) ... stable form:
    gamma = (1.0 / M) * (mean_p ** (1.0 / p_norm - 1.0)) * (s_scaled ** (p_norm - 1.0))

    # Build adjoint RHS R_all:(ndof, n_lc) and explicit sensitivity terms
    R_all = np.zeros((fea.ndof, n_lc), dtype=np.float64)
    exp_drb = np.zeros(nele, dtype=np.float64)
    if is_7d:
        M_s = np.zeros((nele, 6, 6), dtype=np.float64)
    else:
        exp_drho = np.zeros(nele, dtype=np.float64)
        exp_dt1 = np.zeros(nele, dtype=np.float64)
        exp_dt2 = np.zeros(nele, dtype=np.float64)
        exp_dt3 = np.zeros(nele, dtype=np.float64)
        exp_domega = np.zeros((nele, 3), dtype=np.float64)

    flat_edof = fea.edof0.ravel()
    for l in range(n_lc):
        a_l = (gamma[l] / s_vm_all[l])[:, None] * (sig_hat_all[l] @ _V_VM)  # (nele, 6)
        exp_drb += np.sum(a_l * sig_raw_all[l], axis=1) * deta_drb

        if is_7d:
            ae = np.einsum("ei,ej->eij", a_l, eps0_all[l])
            M_s += (0.5 * eta)[:, None, None] * (ae + ae.transpose(0, 2, 1))
        else:
            a_loc = np.einsum("eik,ek->ei", N, a_l)                   # (nele, 6)
            e_loc = np.einsum("eik,ek->ei", N, eps0_all[l])           # (nele, 6)
            exp_drho += eta * np.einsum("ei,eij,ej->e", a_loc, dCH_drho, e_loc)
            exp_dt1 += eta * np.einsum("ei,eij,ej->e", a_loc, dCH_dt1, e_loc)
            exp_dt2 += eta * np.einsum("ei,eij,ej->e", a_loc, dCH_dt2, e_loc)
            exp_dt3 += eta * np.einsum("ei,eij,ej->e", a_loc, dCH_dt3, e_loc)
            for ax_i, dN in enumerate((dN0, dN1, dN2)):
                dNa = np.einsum("eik,ek->ei", dN, a_l)
                dNe0 = np.einsum("eik,ek->ei", dN, eps0_all[l])
                exp_domega[:, ax_i] += eta * (
                    np.einsum("ei,eij,ej->e", dNa, CH, e_loc)
                    + np.einsum("ei,eij,ej->e", a_loc, CH, dNe0)
                )

        # Element adjoint load: eta_e * B0^T @ D_rot_e @ a_l
        Da = np.einsum("eij,ej->ei", D_rot, a_l) * eta[:, None]       # (nele, 6)
        re = Da @ B0                                                  # (nele, 24)
        R_all[:, l] = np.bincount(flat_edof, weights=re.ravel(), minlength=fea.ndof)

    # Solve Kff @ Lam_f = R_f without disturbing primal GPU warm-start
    fd = fea.freedofs0
    Lam_all = np.zeros((fea.ndof, n_lc), dtype=np.float64)
    if fea._gpu:
        # Preserve primal warm-start buffers while using GPU PCG for adjoint
        saved_single = fea._x_prev
        saved_multi = fea._x_prev_multi
        fea._x_prev = None
        fea._x_prev_multi = {}
        try:
            cp = fea._cp
            R_fd_g = cp.asarray(R_all[fd, :], dtype=cp.float64)
            if getattr(fea, "_gpu_full", False):
                Lam_fd_g = fea._solve_multi_free_gpu_dev(R_fd_g)
                Lam_all[fd, :] = cp.asnumpy(Lam_fd_g)
            else:
                Lam_all[fd, :] = fea._solve_multi_free(R_all[fd, :])
        finally:
            fea._x_prev = saved_single
            fea._x_prev_multi = saved_multi
    else:
        Lam_all[fd, :] = fea._solve_multi_free(R_all[fd, :])

    # Adjoint contribution: -Lam^T (dK/dx) U
    adj_dE = np.zeros(nele, dtype=np.float64)
    if is_7d:
        for l in range(n_lc):
            Ue = U_all[fea.edof0, l]
            Le = Lam_all[fea.edof0, l]
            eu = np.einsum("gsd,ed->egs", fea.B_int, Ue, optimize=True)
            el = np.einsum("gsd,ed->egs", fea.B_int, Le, optimize=True)
            adj_dE -= np.einsum("egi,eij,egj->e", el, D_rot, eu, optimize=True)
            lu = np.einsum("egi,egj->eij", el, eu, optimize=True)
            M_s -= (0.5 * E_simp)[:, None, None] * (lu + lu.transpose(0, 2, 1))
        if fea._gpu and getattr(fea, "_gpu_full", False):
            G_s = fea._cp.asnumpy(fea.surrogate7d.contract_grad_gpu(Frac, th_p, U_rot, M_s))
        else:
            G_s = fea.surrogate7d.contract_grad(Frac, th_p, U_rot, M_s)
        ds_dFrac = G_s[:, 0]
        ds_dt1_p = G_s[:, 1]
        ds_dt2_p = G_s[:, 2]
        ds_dt3_p = G_s[:, 3]
        ds_domega = G_s[:, 4:7]
    else:
        adj_drho = np.zeros(nele, dtype=np.float64)
        adj_dt1 = np.zeros(nele, dtype=np.float64)
        adj_dt2 = np.zeros(nele, dtype=np.float64)
        adj_dt3 = np.zeros(nele, dtype=np.float64)
        adj_domega = np.zeros((nele, 3), dtype=np.float64)

        for l in range(n_lc):
            Ue = U_all[fea.edof0, l]
            Le = Lam_all[fea.edof0, l]
            eu = np.einsum("gsd,ed->egs", fea.B_int, Ue, optimize=True)
            el = np.einsum("gsd,ed->egs", fea.B_int, Le, optimize=True)
            Nu = np.einsum("eik,egk->egi", N, eu, optimize=True)
            Nl = np.einsum("eik,egk->egi", N, el, optimize=True)
            adj_dE -= np.einsum("egi,eij,egj->e", Nl, CH, Nu, optimize=True)
            adj_drho -= E_simp * np.einsum("egi,eij,egj->e", Nl, dCH_drho, Nu, optimize=True)
            adj_dt1 -= E_simp * np.einsum("egi,eij,egj->e", Nl, dCH_dt1, Nu, optimize=True)
            adj_dt2 -= E_simp * np.einsum("egi,eij,egj->e", Nl, dCH_dt2, Nu, optimize=True)
            adj_dt3 -= E_simp * np.einsum("egi,eij,egj->e", Nl, dCH_dt3, Nu, optimize=True)
            for ax_i, dN in enumerate((dN0, dN1, dN2)):
                dNl = np.einsum("eik,egk->egi", dN, el, optimize=True)
                dNu = np.einsum("eik,egk->egi", dN, eu, optimize=True)
                adj_domega[:, ax_i] -= E_simp * (
                    np.einsum("egi,eij,egj->e", dNl, CH, Nu, optimize=True)
                    + np.einsum("egi,eij,egj->e", Nl, CH, dNu, optimize=True)
                )

        ds_dFrac = exp_drho + adj_drho
        ds_dt1_p = exp_dt1 + adj_dt1
        ds_dt2_p = exp_dt2 + adj_dt2
        ds_dt3_p = exp_dt3 + adj_dt3
        ds_domega = exp_domega + adj_domega

    ds_dz = fea.filter_z_T(exp_drb * d_rho_bar + adj_dE * dE_drt)
    if filter_theta:
        ds_dt1 = fea.filter_T(ds_dt1_p)
        ds_dt2 = fea.filter_T(ds_dt2_p)
        ds_dt3 = fea.filter_T(ds_dt3_p)
    else:
        ds_dt1, ds_dt2, ds_dt3 = ds_dt1_p, ds_dt2_p, ds_dt3_p

    return dict(
        sigma_pn=float(sigma_pn),
        sigma_max=float(s_max),
        sigma_vm=s_vm_all[0] if n_lc == 1 else s_vm_all,
        ds_dz=ds_dz,
        ds_dFrac=ds_dFrac,
        ds_dt1=ds_dt1,
        ds_dt2=ds_dt2,
        ds_dt3=ds_dt3,
        ds_domega=ds_domega,
    )
