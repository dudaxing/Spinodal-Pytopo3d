"""
Continuous-angle data-driven spinodoid multiscale FEA, MMA+SO(3) optimizer,
and seamless spatially varying continuous-theta GRF microstructure embedding.

Extends `SpinodalFEA` so every finite element simultaneously optimizes:
  * macro presence      z_e     in [0, 1]     (density filter + Heaviside + SIMP)
  * spinodoid density   rho_e   in [0.3, 0.7]
  * cone half-angles    (theta1_e, theta2_e, theta3_e) in [0, 90]^3 deg,
                        subject to theta1 + theta2 + theta3 >= 30 deg
  * 3D local frame      U_e     in SO(3)      (gimbal-lock-free Lie-algebra step)

Because d(c)/d(theta_k) is sign-indefinite, Svanberg MMA (`MMASolver`) handles
[z, Frac, theta1/90, theta2/90, theta3/90] jointly under the volume constraint
while `RiemannianSO3Updater` rotates each element's local material frame U_e.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.ndimage as ndi
import scipy.special as special
from skimage import measure

from . import spinodal_material as sm
from .fea_element import isotropic_D
from .interpolation import macro_interpolation
from .mma import MMASolver
from .optimizer import RiemannianSO3Updater, load_checkpoint, save_checkpoint_atomic
from .spinodal_fea import SpinodalFEA, SpinodalParams, nematic_orientation_regularization
from .surrogate import SpinodoidSurrogate, project_thetas_feasible

DEFAULT_SURROGATE_PATH = (
    Path(__file__).resolve().parent.parent / "materials" / "spinodoid_surrogate.npz"
)


# ---------------------------------------------------------------- morphology helpers
def classify_morphology(t1: np.ndarray, t2: np.ndarray, t3: np.ndarray,
                        zero_tol: float = 15.0, iso_tol: float = 55.0) -> np.ndarray:
    """Classify continuous cone angles (degrees) into 4 intuitive archetypes:
      0 : Lamellar-like  (1 active cone: 2nd smallest angle <= zero_tol)
      1 : Columnar-like  (2 active cones: smallest <= zero_tol < 2nd smallest)
      2 : Cubic / Hybrid (3 active cones, smallest in (zero_tol, iso_tol))
      3 : Isotropic-like (all 3 angles >= iso_tol)
    """
    ang = np.sort(np.column_stack([
        np.asarray(t1, float).ravel(),
        np.asarray(t2, float).ravel(),
        np.asarray(t3, float).ravel(),
    ]), axis=1)
    a, b = ang[:, 0], ang[:, 1]
    cls = np.full(ang.shape[0], 2, dtype=np.int32)
    cls[b <= zero_tol] = 0
    cls[(a <= zero_tol) & (b > zero_tol)] = 1
    cls[a >= iso_tol] = 3
    return cls


def morphology_breakdown(t1: np.ndarray, t2: np.ndarray, t3: np.ndarray,
                         mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Return fractions of Lamellar / Columnar / Cubic-Hybrid / Isotropic cells."""
    cls = classify_morphology(t1, t2, t3)
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        cls = cls[m]
    if cls.size == 0:
        return dict(lamellar=0.0, columnar=0.0, cubic_hybrid=0.0, isotropic=0.0)
    return dict(
        lamellar=float(np.mean(cls == 0)),
        columnar=float(np.mean(cls == 1)),
        cubic_hybrid=float(np.mean(cls == 2)),
        isotropic=float(np.mean(cls == 3)),
    )


def anisotropy_index_from_CH(
    CH: np.ndarray, U_rot: Optional[np.ndarray] = None
) -> np.ndarray:
    """Per-element principal Young's modulus anisotropy ratio E_max / E_min (>= 1).

    When ``U_rot`` is provided (e.g. for 7D global-frame tensors), rotates
    ``CH`` back into each element's local material frame via ``N(U^T)`` before
    inverting the full 6x6 stiffness tensor so normal-shear coupling is handled
    accurately.
    """
    C_use = np.asarray(CH, dtype=np.float64)
    if U_rot is not None:
        U_inv = np.asarray(U_rot, dtype=np.float64).reshape(-1, 3, 3).transpose(0, 2, 1)
        N_inv = sm.rotation_voigt_from_U(U_inv)[0]
        C_use = np.einsum("eki,ekl,elj->eij", N_inv, C_use, N_inv, optimize=True)
    S = np.linalg.inv(C_use)
    E = 1.0 / np.maximum(np.diagonal(S[:, :3, :3], axis1=1, axis2=2), 1e-12)
    return np.max(E, axis=1) / np.maximum(np.min(E, axis=1), 1e-12)


# ---------------------------------------------------------------- Continuous FEA
class ContinuousSpinodoidFEA(SpinodalFEA):
    """3D multiscale FEA driven by a differentiable continuous-angle
    `SpinodoidSurrogate` predicting C^H(rho, theta1, theta2, theta3) and its
    exact 4D Jacobian per element."""

    def __init__(
        self,
        nelx: int,
        nely: int,
        nelz: int,
        F: np.ndarray,
        freedofs0: np.ndarray,
        H,
        Hs: np.ndarray,
        surrogate: Optional[SpinodoidSurrogate | str | Path | bool] = None,
        h: float = 1.0,
        use_pardiso: bool = True,
        use_gpu: bool = False,
        cg_tol: float = 1e-8,
        gpu_precond: str = "block_jacobi",
        load_weights: Optional[np.ndarray] = None,
    ):
        F_arr = np.asarray(F, dtype=np.float64)
        if F_arr.ndim == 1:
            self.F_multi = F_arr[:, None]
            self.n_lc = 1
            F_1d = F_arr
        elif F_arr.ndim == 2:
            self.F_multi = np.ascontiguousarray(F_arr)
            self.n_lc = int(F_arr.shape[1])
            F_1d = F_arr[:, 0]
        else:
            raise ValueError(f"Expected 1D or 2D force array, got shape {F_arr.shape}")

        if load_weights is None:
            self.load_weights = np.ones(self.n_lc, dtype=np.float64)
        else:
            w = np.asarray(load_weights, dtype=np.float64).ravel()
            if w.size != self.n_lc:
                raise ValueError(f"load_weights length {w.size} != n_lc {self.n_lc}")
            self.load_weights = w

        super().__init__(
            nelx, nely, nelz, F_1d, freedofs0, H, Hs,
            spinodal_class="columnar", h=h,
            use_pardiso=use_pardiso, use_gpu=use_gpu, cg_tol=cg_tol,
            gpu_precond=gpu_precond,
        )
        if surrogate is False:
            self.surrogate = None
        elif surrogate is None:
            self.surrogate = SpinodoidSurrogate.load(DEFAULT_SURROGATE_PATH)
        elif isinstance(surrogate, (str, Path)):
            self.surrogate = SpinodoidSurrogate.load(surrogate)
        else:
            self.surrogate = surrogate
        if self._gpu:
            self._F_multi_fd_g = self._cp.asarray(self.F_multi[self.freedofs0, :], dtype=self._cp.float64)
            self._D_iso_g = self._cp.asarray(isotropic_D(1.0, 0.3), dtype=self._cp.float64)

    def _solve_multi_free(self, B: np.ndarray) -> np.ndarray:
        """Solve Kff @ X = B for 2D B:(nfree, n_lc) using a single factorization
        on CPU or single-upload per-loadcase warm-started GPU PCG."""
        if B.shape[1] == 1:
            return self._solve_free(B[:, 0])[:, None]
        if self._gpu:
            return self._solve_multi_free_gpu(B)
        sol = self._solver(self.Kff, B)
        return sol[:, None] if sol.ndim == 1 else sol

    def balance_load_weights(self, z: np.ndarray, params: SpinodalParams, nu: float = 0.3) -> np.ndarray:
        """Set load_weights so each loadcase contributes equal initial strain
        energy on the uniform isotropic structure (w_l = (1/n_lc) / c_l^(0))."""
        if self.n_lc == 1:
            self.load_weights = np.ones(1, dtype=np.float64)
            return self.load_weights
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
        Uf = self._solve_multi_free(self.F_multi[fd, :])
        c_init = np.sum(self.F_multi[fd, :] * Uf, axis=0)
        # Scale weights so sum_l w_l c_l^(0) = mean(c_init) with equal share per loadcase
        c_mean = float(np.mean(np.maximum(c_init, 1e-12)))
        self.load_weights = (c_mean / self.n_lc) / np.maximum(c_init, 1e-12)
        return self.load_weights

    def isotropic_principal_frame(self, z, params: SpinodalParams, nu: float = 0.3) -> np.ndarray:
        """Unbiased principal-stress SO(3) seeding supporting both single and
        multi-loadcase problems (weighted stress outer-product average)."""
        if self.n_lc == 1:
            return super().isotropic_principal_frame(z, params, nu=nu)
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
        U_all = np.zeros((self.ndof, self.n_lc), dtype=np.float64)
        U_all[fd, :] = self._solve_multi_free(self.F_multi[fd, :])

        # Build energy-weighted average of |sigma_l| outer tensor per element
        T_avg = np.zeros((self.nele, 3, 3), dtype=np.float64)
        for l in range(self.n_lc):
            Ue = U_all[self.edof0, l]
            eps = np.einsum("gsd,ed->egs", self.B_int, Ue, optimize=True).mean(axis=1)
            sig = eps @ D_iso.T  # (nele, 6): [sxx, syy, szz, syz, sxz, sxy]
            S3 = np.zeros((self.nele, 3, 3), dtype=np.float64)
            S3[:, 0, 0] = sig[:, 0]; S3[:, 1, 1] = sig[:, 1]; S3[:, 2, 2] = sig[:, 2]
            S3[:, 1, 2] = S3[:, 2, 1] = sig[:, 3]
            S3[:, 0, 2] = S3[:, 2, 0] = sig[:, 4]
            S3[:, 0, 1] = S3[:, 1, 0] = sig[:, 5]
            # S3 @ S3 is positive semidefinite and sign-invariant (tension/compression symmetric)
            T_avg += self.load_weights[l] * np.einsum("eik,ekj->eij", S3, S3)
        # Eigenvectors sorted ascending -> col 2 is dominant principal stress direction
        _, vecs = np.linalg.eigh(T_avg)
        det = np.linalg.det(vecs)
        vecs[det < 0, :, 0] *= -1.0
        return vecs

    def macro_material_cache_cont(
        self,
        z: np.ndarray,
        Frac: np.ndarray,
        t1: np.ndarray,
        t2: np.ndarray,
        t3: np.ndarray,
        params: SpinodalParams,
        filter_theta: bool = True,
    ):
        rho_tilde = self.filter_z_fwd(z)
        E_simp, dE_drt, rho_bar, d_rho_bar = macro_interpolation(
            rho_tilde, params.penal, params.beta, params.eta, params.Emin
        )
        if filter_theta:
            t1_p = self.filter_fwd(t1)
            t2_p = self.filter_fwd(t2)
            t3_p = self.filter_fwd(t3)
        else:
            t1_p, t2_p, t3_p = t1, t2, t3
        if self._gpu and getattr(self, "_gpu_full", False):
            CH_g, dr_g, d1_g, d2_g, d3_g = self.surrogate.predict_gpu(
                Frac, t1_p, t2_p, t3_p, return_grad=True
            )
            return (E_simp, dE_drt, rho_bar, d_rho_bar, t1_p, t2_p, t3_p,
                    CH_g, dr_g, d1_g, d2_g, d3_g)
        CH, dCH_drho, dCH_dt1, dCH_dt2, dCH_dt3 = self.surrogate.predict(
            Frac, t1_p, t2_p, t3_p, return_grad=True
        )
        return (E_simp, dE_drt, rho_bar, d_rho_bar, t1_p, t2_p, t3_p,
                CH, dCH_drho, dCH_dt1, dCH_dt2, dCH_dt3)

    def analyze_continuous(
        self,
        z: np.ndarray,
        Frac: np.ndarray,
        t1: np.ndarray,
        t2: np.ndarray,
        t3: np.ndarray,
        params: SpinodalParams,
        U_rot: np.ndarray,
        cache=None,
        filter_theta: bool = True,
        return_strain: bool = False,
    ) -> Dict:
        nele = self.nele
        if cache is None:
            cache = self.macro_material_cache_cont(
                z, Frac, t1, t2, t3, params, filter_theta=filter_theta
            )
        (E_simp, dE_drt, rho_bar, d_rho_bar, t1_p, t2_p, t3_p,
         CH, dCH_drho, dCH_dt1, dCH_dt2, dCH_dt3) = cache

        N, dN0, dN1, dN2 = sm.rotation_voigt_from_U(U_rot)

        if self._gpu and getattr(self, "_gpu_full", False):
            cp = self._cp
            E_g = cp.asarray(E_simp, dtype=cp.float64)
            CH_g = CH if isinstance(CH, cp.ndarray) else cp.asarray(CH, dtype=cp.float64)
            dr_g = dCH_drho if isinstance(dCH_drho, cp.ndarray) else cp.asarray(dCH_drho, dtype=cp.float64)
            d1_g = dCH_dt1 if isinstance(dCH_dt1, cp.ndarray) else cp.asarray(dCH_dt1, dtype=cp.float64)
            d2_g = dCH_dt2 if isinstance(dCH_dt2, cp.ndarray) else cp.asarray(dCH_dt2, dtype=cp.float64)
            d3_g = dCH_dt3 if isinstance(dCH_dt3, cp.ndarray) else cp.asarray(dCH_dt3, dtype=cp.float64)
            N_g = cp.asarray(N, dtype=cp.float64)

            NchN_g = cp.einsum("eki,ekl,elj->eij", N_g, CH_g, N_g)
            D_all_g = E_g[:, None, None] * NchN_g
            self._assemble_kff_gpu(D_all_g)

            U_all_g = cp.zeros((self.ndof, self.n_lc), dtype=cp.float64)
            U_all_g[self._fd_g, :] = self._solve_multi_free_gpu_dev(self._F_multi_fd_g)

            ce0_g = cp.zeros(nele, dtype=cp.float64)
            dc_dFrac_g = cp.zeros(nele, dtype=cp.float64)
            dc_dt1_g = cp.zeros(nele, dtype=cp.float64)
            dc_dt2_g = cp.zeros(nele, dtype=cp.float64)
            dc_dt3_g = cp.zeros(nele, dtype=cp.float64)
            dc_domega_g = cp.zeros((nele, 3), dtype=cp.float64)
            c_per_lc = np.zeros(self.n_lc, dtype=np.float64)
            eps_first = None

            dN_g_list = [cp.asarray(dN, dtype=cp.float64) for dN in (dN0, dN1, dN2)]
            for l in range(self.n_lc):
                wl = float(self.load_weights[l])
                Ue_g = U_all_g[self._edof0_g, l]
                eps_g = cp.einsum("gsd,ed->egs", self._B_int_g, Ue_g)
                if l == 0 and return_strain:
                    eps_first = cp.asnumpy(eps_g.mean(axis=1))
                Neps_g = cp.einsum("eik,egk->egi", N_g, eps_g)
                CH_Neps_g = cp.einsum("eij,egj->egi", CH_g, Neps_g)
                ce0_l_g = cp.einsum("egi,egi->e", Neps_g, CH_Neps_g)
                c_per_lc[l] = float(cp.sum(E_g * ce0_l_g))
                ce0_g += wl * ce0_l_g
                wE = wl * E_g
                dc_dFrac_g -= wE * cp.einsum("egi,eij,egj->e", Neps_g, dr_g, Neps_g)
                dc_dt1_g -= wE * cp.einsum("egi,eij,egj->e", Neps_g, d1_g, Neps_g)
                dc_dt2_g -= wE * cp.einsum("egi,eij,egj->e", Neps_g, d2_g, Neps_g)
                dc_dt3_g -= wE * cp.einsum("egi,eij,egj->e", Neps_g, d3_g, Neps_g)
                for ax_i, dN_g in enumerate(dN_g_list):
                    dNeps_g = cp.einsum("eik,egk->egi", dN_g, eps_g)
                    dc_domega_g[:, ax_i] -= wE * 2.0 * cp.einsum("egi,egi->e", dNeps_g, CH_Neps_g)

            c = float(cp.sum(E_g * ce0_g))
            ce0 = cp.asnumpy(ce0_g)
            dc_dFrac = cp.asnumpy(dc_dFrac_g)
            dc_dt1_p = cp.asnumpy(dc_dt1_g)
            dc_dt2_p = cp.asnumpy(dc_dt2_g)
            dc_dt3_p = cp.asnumpy(dc_dt3_g)
            dc_domega = cp.asnumpy(dc_domega_g)
            U_all = cp.asnumpy(U_all_g)
            CH_out = cp.asnumpy(CH_g)
        else:
            NchN = np.einsum("eki,ekl,elj->eij", N, CH, N, optimize=True)
            D_all = E_simp[:, None, None] * NchN

            elem_vals = (D_all.reshape(nele, 36) @ self.Mmat).ravel()
            self.Kff.data[:] = np.bincount(
                self._dup_r, weights=elem_vals[self._active], minlength=self.Kff.data.size
            )
            fd = self.freedofs0
            U_all = np.zeros((self.ndof, self.n_lc), dtype=np.float64)
            U_all[fd, :] = self._solve_multi_free(self.F_multi[fd, :])

            ce0 = np.zeros(nele, dtype=np.float64)
            dc_dFrac = np.zeros(nele, dtype=np.float64)
            dc_dt1_p = np.zeros(nele, dtype=np.float64)
            dc_dt2_p = np.zeros(nele, dtype=np.float64)
            dc_dt3_p = np.zeros(nele, dtype=np.float64)
            dc_domega = np.zeros((nele, 3), dtype=np.float64)
            c_per_lc = np.zeros(self.n_lc, dtype=np.float64)
            eps_first = None

            for l in range(self.n_lc):
                wl = float(self.load_weights[l])
                Ue = U_all[self.edof0, l]
                eps = np.einsum("gsd,ed->egs", self.B_int, Ue, optimize=True)
                if l == 0 and return_strain:
                    eps_first = eps.mean(axis=1)
                Neps = np.einsum("eik,egk->egi", N, eps, optimize=True)
                ce0_l = np.einsum("egi,eij,egj->e", Neps, CH, Neps, optimize=True)
                c_per_lc[l] = float(np.sum(E_simp * ce0_l))
                ce0 += wl * ce0_l
                dc_dFrac -= wl * E_simp * np.einsum("egi,eij,egj->e", Neps, dCH_drho, Neps, optimize=True)
                dc_dt1_p -= wl * E_simp * np.einsum("egi,eij,egj->e", Neps, dCH_dt1, Neps, optimize=True)
                dc_dt2_p -= wl * E_simp * np.einsum("egi,eij,egj->e", Neps, dCH_dt2, Neps, optimize=True)
                dc_dt3_p -= wl * E_simp * np.einsum("egi,eij,egj->e", Neps, dCH_dt3, Neps, optimize=True)
                for ax_i, dN in enumerate((dN0, dN1, dN2)):
                    dNeps = np.einsum("eik,egk->egi", dN, eps, optimize=True)
                    dc_domega[:, ax_i] -= (
                        wl * E_simp * 2.0 * np.einsum("egi,eij,egj->e", dNeps, CH, Neps, optimize=True)
                    )

            c = float(np.sum(E_simp * ce0))
            CH_out = CH

        dc_dz = self.filter_z_T(-ce0 * dE_drt)
        if filter_theta:
            dc_dt1 = self.filter_T(dc_dt1_p)
            dc_dt2 = self.filter_T(dc_dt2_p)
            dc_dt3 = self.filter_T(dc_dt3_p)
        else:
            dc_dt1, dc_dt2, dc_dt3 = dc_dt1_p, dc_dt2_p, dc_dt3_p

        V = rho_bar * Frac
        vol = float(np.mean(V))
        dvol_dz = self.filter_z_T(d_rho_bar * Frac / nele)
        dvol_dFrac = rho_bar / nele

        res = dict(
            U=U_all[:, 0] if self.n_lc == 1 else U_all,
            c=c, c_per_lc=c_per_lc, vol=vol, rho_bar=rho_bar, E_simp=E_simp, V=V,
            theta1_phys=t1_p, theta2_phys=t2_p, theta3_phys=t3_p, CH=CH_out,
            dc_dz=dc_dz, dc_dFrac=dc_dFrac,
            dc_dt1=dc_dt1, dc_dt2=dc_dt2, dc_dt3=dc_dt3,
            dc_domega=dc_domega,
            dvol_dz=dvol_dz, dvol_dFrac=dvol_dFrac,
        )
        if return_strain:
            res["eps_avg"] = eps_first
        return res

    def analyze_solid_isotropic(self, z: np.ndarray, params: SpinodalParams, nu: float = 0.3) -> Dict:
        """Analyze pure solid isotropic SIMP (rho=1, E=1, nu=0.3) for single or multi-loadcase."""
        nele = self.nele
        rho_tilde = self.filter_z_fwd(z)
        E_simp, dE_drt, rho_bar, d_rho_bar = macro_interpolation(
            rho_tilde, params.penal, params.beta, params.eta, params.Emin
        )
        if self._gpu and getattr(self, "_gpu_full", False):
            cp = self._cp
            D_iso_g = self._D_iso_g if abs(nu - 0.3) < 1e-12 else cp.asarray(isotropic_D(1.0, nu), dtype=cp.float64)
            E_g = cp.asarray(E_simp, dtype=cp.float64)
            D_all_g = E_g[:, None, None] * D_iso_g[None, :, :]
            self._assemble_kff_gpu(D_all_g)
            U_all_g = cp.zeros((self.ndof, self.n_lc), dtype=cp.float64)
            U_all_g[self._fd_g, :] = self._solve_multi_free_gpu_dev(self._F_multi_fd_g)
            ce0_g = cp.zeros(nele, dtype=cp.float64)
            c_per_lc = np.zeros(self.n_lc, dtype=np.float64)
            for l in range(self.n_lc):
                Ue_g = U_all_g[self._edof0_g, l]
                eps_g = cp.einsum("gsd,ed->egs", self._B_int_g, Ue_g)
                ce0_l_g = cp.einsum("egi,ij,egj->e", eps_g, D_iso_g, eps_g)
                c_per_lc[l] = float(cp.sum(E_g * ce0_l_g))
                ce0_g += float(self.load_weights[l]) * ce0_l_g
            c = float(cp.sum(E_g * ce0_g))
            ce0 = cp.asnumpy(ce0_g)
            U_all = cp.asnumpy(U_all_g)
        else:
            D_iso = isotropic_D(1.0, nu)
            D_all = E_simp[:, None, None] * D_iso[None, :, :]
            elem_vals = (D_all.reshape(nele, 36) @ self.Mmat).ravel()
            self.Kff.data[:] = np.bincount(
                self._dup_r, weights=elem_vals[self._active], minlength=self.Kff.data.size
            )
            fd = self.freedofs0
            U_all = np.zeros((self.ndof, self.n_lc), dtype=np.float64)
            U_all[fd, :] = self._solve_multi_free(self.F_multi[fd, :])
            ce0 = np.zeros(nele, dtype=np.float64)
            c_per_lc = np.zeros(self.n_lc, dtype=np.float64)
            for l in range(self.n_lc):
                Ue = U_all[self.edof0, l]
                eps = np.einsum("gsd,ed->egs", self.B_int, Ue, optimize=True)
                ce0_l = np.einsum("egi,ij,egj->e", eps, D_iso, eps, optimize=True)
                c_per_lc[l] = float(np.sum(E_simp * ce0_l))
                ce0 += float(self.load_weights[l]) * ce0_l
            c = float(np.sum(E_simp * ce0))
        dc_dz = self.filter_z_T(-ce0 * dE_drt)
        vol = float(np.mean(rho_bar))
        dvol_dz = self.filter_z_T(d_rho_bar / nele)
        return dict(U=U_all[:, 0] if self.n_lc == 1 else U_all, c=c, c_per_lc=c_per_lc,
                    vol=vol, rho_bar=rho_bar, E_simp=E_simp, dc_dz=dc_dz, dvol_dz=dvol_dz)


# ---------------------------------------------------------------- MMA + SO(3) Continuous Optimizer
@dataclass
class ContinuousOptOptions:
    volfrac: float = 0.08
    rho_min: float = 0.3
    rho_max: float = 0.7
    optimize_density: bool = True
    optimize_thetas: bool = True
    filter_theta: bool = True
    theta_sum_min: float = 30.0
    init_thetas: Tuple[float, float, float] = (45.0, 45.0, 45.0)
    move_z: float = 0.08
    move_frac: float = 0.05
    move_theta_deg: float = 8.0        # deg per MMA iteration
    move_angle: float = 0.25           # rad per SO(3) iteration
    max_iter: int = 200
    tol: float = 5e-4
    eta: float = 0.5
    Emin: float = 1e-4
    penal: float = 3.0
    penal_steps: tuple = (1.0, 1.5, 2.0, 2.5, 3.0)
    penal_iters: tuple = (30, 25, 25, 15, 15)
    beta0: float = 1.0
    beta_growth: float = 2.0
    beta_add: float = 0.0              # >0: additive beta step (paper Fig. 5); else multiplicative
    beta_period: int = 18
    beta_max: float = 25.0
    init_orient_from_stress: bool = True
    angle_subiters: int = 10
    angle_period: int = 25
    angle_phase_iter: Optional[int] = None
    angle_late_subiters: int = 0       # gentle SO(3) refinement sub-iters during beta ramp
    angle_late_scale: float = 0.35     # step multiplier for late-stage SO(3) refinement
    orient_reg: float = 0.0            # nematic SO(3) spatial smoothness weight (0=off)
    orient_momentum: float = 0.0       # Riemannian heavy-ball momentum in [0, 0.95)
    passive_z: Optional[np.ndarray] = None
    passive_void: Optional[np.ndarray] = None
    passive_frac_value: Optional[float] = None
    max_stress: Optional[float] = None     # >0 enables 2nd MMA constraint (p-norm Von Mises stress)
    stress_pnorm: float = 8.0
    stress_relax_q: float = 0.5
    checkpoint_path: Optional[str] = None
    checkpoint_every: int = 20
    resume: bool = False
    verbose: bool = True
    log_every: int = 20


def _angle_subiterations_cont(fea: ContinuousSpinodoidFEA, z, Frac, t1, t2, t3,
                              U_rot, params, so3_sub, obj0, opt: ContinuousOptOptions,
                              lam_stress: float = 0.0,
                              n_subiters: Optional[int] = None):
    cache = fea.macro_material_cache_cont(
        z, Frac, t1, t2, t3, params, filter_theta=opt.filter_theta
    )
    rho_bar = cache[2]
    active = rho_bar > 0.1
    use_stress = bool(opt.max_stress is not None and opt.max_stress > 0.0)
    so3_sub.reset_scale()
    n_run = opt.angle_subiters if n_subiters is None else int(n_subiters)
    for _ in range(n_run):
        o = fea.analyze_continuous(
            z, Frac, t1, t2, t3, params, U_rot, cache=cache, filter_theta=opt.filter_theta
        )
        f_eff = o["c"] / obj0
        g_eff = o["dc_domega"] / obj0
        if use_stress:
            from .multiphysics import compute_pnorm_stress_and_grad
            s_out = compute_pnorm_stress_and_grad(
                fea, z, Frac, t1, t2, t3, params, U_rot, o,
                p_norm=opt.stress_pnorm, q_relax=opt.stress_relax_q,
                filter_theta=opt.filter_theta,
            )
            s_lim = float(opt.max_stress)
            g_s = (s_out["sigma_pn"] - s_lim) / s_lim
            mu_s = 2.0
            t_al = max(lam_stress + mu_s * g_s, 0.0)
            f_eff += (t_al * t_al - lam_stress * lam_stress) / (2.0 * mu_s)
            if t_al > 0.0:
                g_eff = g_eff + t_al * (s_out["ds_domega"] / s_lim)
        if opt.orient_reg > 0.0:
            r_val, dr_dw = nematic_orientation_regularization(
                fea, U_rot, rho_bar, axis_weights=(0.5, 0.5, 1.0)
            )
            f_eff += opt.orient_reg * r_val
            g_eff = g_eff + opt.orient_reg * dr_dw
        U_rot, _ = so3_sub.update(
            U_rot, f_eff, g_eff,
            active_mask=active, strict_descent=True,
        )
    return U_rot


def optimize_solid_baseline_mma(fea: ContinuousSpinodoidFEA, opt: ContinuousOptOptions) -> Dict:
    """Compute fair solid-isotropic (rho=1, E=1, nu=0.3) baseline via MMA with
    identical p-continuation and beta-ramp schedule."""
    nele = fea.nele
    z = np.full(nele, min(opt.volfrac, 1.0))
    z_lo = np.zeros(nele); z_hi = np.ones(nele)
    mv = np.full(nele, opt.move_z)
    pv = np.zeros(nele, dtype=bool)
    if opt.passive_void is not None:
        pv = np.asarray(opt.passive_void, dtype=bool).ravel()
        fea.set_passive_void(pv)
        z[pv] = 0.0; z_lo[pv] = 0.0; z_hi[pv] = 0.0; mv[pv] = 0.0
    else:
        fea.set_passive_void(None)
    if opt.passive_z is not None:
        pz = np.asarray(opt.passive_z, dtype=bool).ravel() & ~pv
        z[pz] = 1.0; z_lo[pz] = 1.0; z_hi[pz] = 1.0; mv[pz] = 0.0

    mma = MMASolver(z_lo, z_hi, m=1, move=mv)
    p0 = opt.penal_steps[0] if opt.penal_steps else opt.penal
    params = SpinodalParams(penal=p0, beta=opt.beta0, eta=opt.eta, Emin=opt.Emin)
    cont_k, cont_iters = 0, 0
    cont_done = not opt.penal_steps
    beta_start = None if opt.penal_steps else min(80, opt.max_iter // 2)
    obj0 = None
    last = None
    for it in range(opt.max_iter):
        if opt.penal_steps:
            if not cont_done and cont_iters >= opt.penal_iters[cont_k]:
                cont_k += 1; cont_iters = 0
                if cont_k >= len(opt.penal_steps):
                    cont_done = True; beta_start = it
                else:
                    mma.reset_asymptotes()
            params.penal = opt.penal_steps[min(cont_k, len(opt.penal_steps) - 1)]
        if beta_start is not None and it > beta_start and (it - beta_start) % opt.beta_period == 0:
            if opt.beta_add > 0:
                params.beta = min(params.beta + opt.beta_add, opt.beta_max)
            else:
                params.beta = min(params.beta * opt.beta_growth, opt.beta_max)
        out = fea.analyze_solid_isotropic(z, params)
        c, vol = out["c"], out["vol"]
        if obj0 is None:
            obj0 = max(abs(c), 1e-12)
        f0_scale = 10.0 / obj0
        v_scale = 1.0 / max(opt.volfrac, 1e-6)
        z = mma.update(z, c * f0_scale, out["dc_dz"] * f0_scale,
                       np.array([(vol - opt.volfrac) * v_scale]),
                       out["dvol_dz"][None, :] * v_scale)
        cont_iters += 1
        last = out
    last = fea.analyze_solid_isotropic(z, params)
    return dict(z=z, c=last["c"], vol=last["vol"], rho_bar=last["rho_bar"])


def optimize_continuous(fea: ContinuousSpinodoidFEA, opt: ContinuousOptOptions) -> Dict:
    """Simultaneous multiscale compliance minimization over:
        (z_e, rho_e, theta1_e, theta2_e, theta3_e) via Svanberg MMA +
        U_e in SO(3) via gimbal-lock-free Riemannian exponential-map descent."""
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

    # Seed orientation from unbiased isotropic principal stress frame
    if opt.init_orient_from_stress and opt.move_angle > 0.0:
        p0_seed = opt.penal_steps[0] if opt.penal_steps else opt.penal
        p_seed = SpinodalParams(penal=p0_seed, beta=opt.beta0, eta=opt.eta, Emin=opt.Emin)
        U_rot = fea.isotropic_principal_frame(z, p_seed)
        if opt.verbose:
            print("[init] continuous spinodoid seeded with isotropic principal-stress SO(3) frames")

    passive_z = np.zeros(nele, dtype=bool)
    if opt.passive_z is not None:
        passive_z = np.asarray(opt.passive_z, dtype=bool).ravel() & ~passive_void
        z[passive_z] = 1.0
        if opt.passive_frac_value is not None:
            Frac[passive_z] = float(np.clip(opt.passive_frac_value, opt.rho_min, opt.rho_max))

    # Normalized MMA design vector: [z, Frac, t1/90, t2/90, t3/90] in O(1) range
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
        if opt.passive_frac_value is not None:
            fv = float(np.clip(opt.passive_frac_value, opt.rho_min, opt.rho_max))
            f_lo[passive_z] = fv; f_hi[passive_z] = fv; mv_f[passive_z] = 0.0

    use_stress = bool(opt.max_stress is not None and opt.max_stress > 0.0)
    lower = np.concatenate([z_lo, f_lo, t_lo])
    upper = np.concatenate([z_hi, f_hi, t_hi])
    move_vec = np.concatenate([mv_z, mv_f, mv_t])
    mma = MMASolver(lower, upper, m=2 if use_stress else 1, move=move_vec)
    so3_updater = RiemannianSO3Updater(move_angle=opt.move_angle, momentum=opt.orient_momentum)
    so3_sub = RiemannianSO3Updater(move_angle=opt.move_angle, momentum=opt.orient_momentum)

    p0 = opt.penal_steps[0] if opt.penal_steps else opt.penal
    params = SpinodalParams(penal=p0, beta=opt.beta0, eta=opt.eta, Emin=opt.Emin)
    cont_k, cont_iters = 0, 0
    cont_done = not opt.penal_steps
    beta_start = None if opt.penal_steps else min(80, opt.max_iter // 2)
    angle_end = (int(opt.angle_phase_iter) if opt.angle_phase_iter is not None
                 else (sum(opt.penal_iters) if opt.penal_steps else int(0.7 * opt.max_iter)))

    hist = {
        "c": [], "vol": [], "g": [], "change": [], "beta": [], "penal": [],
        "frac_lamellar": [], "frac_columnar": [], "frac_cubic": [], "frac_isotropic": [],
        "mean_aniso": [], "mean_t1": [], "mean_t2": [], "mean_t3": [],
        "sigma_pn": [], "sigma_max": [],
    }
    zeros_3n = np.zeros(3 * nele, dtype=float)
    obj0 = None
    last = None
    start_it = 0

    if opt.resume and opt.checkpoint_path and os.path.exists(opt.checkpoint_path):
        ck = load_checkpoint(opt.checkpoint_path)
        start_it = int(ck["it"]) + 1
        z = np.asarray(ck["z"], dtype=float).copy()
        Frac = np.asarray(ck["Frac"], dtype=float).copy()
        t1 = np.asarray(ck["t1"], dtype=float).copy()
        t2 = np.asarray(ck["t2"], dtype=float).copy()
        t3 = np.asarray(ck["t3"], dtype=float).copy()
        U_rot = np.asarray(ck["U_rot"], dtype=float).copy()
        params.penal = float(ck["penal"])
        params.beta = float(ck["beta_proj"])
        cont_k = int(ck["cont_k"])
        cont_iters = int(ck["cont_iters"])
        cont_done = bool(ck["cont_done"])
        beta_start = ck["beta_start"]
        obj0 = ck["obj0"]
        for k, v in ck["hist"].items():
            hist[k] = list(v)
        if ck.get("mma_state") is not None:
            mma.load_state_dict(ck["mma_state"])
        if ck.get("so3_state") is not None:
            so3_updater.load_state_dict(ck["so3_state"])
        if ck.get("so3_sub_state") is not None:
            so3_sub.load_state_dict(ck["so3_sub_state"])
        if opt.verbose:
            print(f"[resume] loaded continuous checkpoint {opt.checkpoint_path} -> it {start_it}/{opt.max_iter}",
                  flush=True)

    def _save_ckpt(cur_it: int):
        if not opt.checkpoint_path:
            return
        save_checkpoint_atomic(opt.checkpoint_path, {
            "it": int(cur_it),
            "z": z, "Frac": Frac, "t1": t1, "t2": t2, "t3": t3, "U_rot": U_rot,
            "penal": float(params.penal), "beta_proj": float(params.beta),
            "cont_k": int(cont_k), "cont_iters": int(cont_iters),
            "cont_done": bool(cont_done), "beta_start": beta_start,
            "obj0": obj0, "hist": hist,
            "mma_state": mma.state_dict(),
            "so3_state": so3_updater.state_dict(),
            "so3_sub_state": so3_sub.state_dict(),
        })

    for it in range(start_it, opt.max_iter):
        if opt.penal_steps:
            if not cont_done and cont_iters >= opt.penal_iters[cont_k]:
                cont_k += 1; cont_iters = 0
                if cont_k >= len(opt.penal_steps):
                    cont_done = True; beta_start = it
                    if opt.verbose:
                        print(f"  [cont] p-continuation done at it {it}; beta ramp begins")
                else:
                    mma.reset_asymptotes()
                    so3_updater.reset_scale()
                    if opt.verbose:
                        print(f"  [cont] step {cont_k} (p={opt.penal_steps[cont_k]}) at it {it}")
            params.penal = opt.penal_steps[min(cont_k, len(opt.penal_steps) - 1)]

        if beta_start is not None and it > beta_start and (it - beta_start) % opt.beta_period == 0:
            if opt.beta_add > 0:
                params.beta = min(params.beta + opt.beta_add, opt.beta_max)
            else:
                params.beta = min(params.beta * opt.beta_growth, opt.beta_max)

        # Dedicated SO(3) orientation alignment sub-iterations
        if (opt.move_angle > 0 and it > 0 and it % opt.angle_period == 0 and obj0 is not None):
            n_sub = opt.angle_subiters if it < angle_end else opt.angle_late_subiters
            if n_sub > 0:
                lam_s_sub = (
                    max(float(mma.last_lam[1]), 0.0) / 10.0
                    if (use_stress and mma.last_lam is not None and mma.last_lam.size >= 2)
                    else 0.0
                )
                prev_mv = so3_sub.move_angle
                if it >= angle_end:
                    so3_sub.move_angle = opt.move_angle * opt.angle_late_scale
                try:
                    U_rot = _angle_subiterations_cont(
                        fea, z, Frac, t1, t2, t3, U_rot, params, so3_sub, obj0, opt,
                        lam_stress=lam_s_sub, n_subiters=n_sub,
                    )
                finally:
                    so3_sub.move_angle = prev_mv

        out = fea.analyze_continuous(
            z, Frac, t1, t2, t3, params, U_rot, filter_theta=opt.filter_theta
        )
        c, vol = out["c"], out["vol"]
        if obj0 is None:
            obj0 = max(abs(c), 1e-12)
        g = vol - opt.volfrac

        z_old, f_old = z.copy(), Frac.copy()
        t_old = np.column_stack([t1, t2, t3])
        U_old = U_rot.copy()

        # --- MMA update on [z, Frac, t1/90, t2/90, t3/90] ---
        f0_scale = 10.0 / obj0
        v_scale = 1.0 / max(opt.volfrac, 1e-6)
        x_old = np.concatenate([z, Frac, t1 / 90.0, t2 / 90.0, t3 / 90.0])
        df0 = np.concatenate([
            out["dc_dz"], out["dc_dFrac"],
            90.0 * out["dc_dt1"], 90.0 * out["dc_dt2"], 90.0 * out["dc_dt3"],
        ]) * f0_scale
        dfdx_vol = np.concatenate([out["dvol_dz"], out["dvol_dFrac"], zeros_3n]) * v_scale
        if use_stress:
            from .multiphysics import compute_pnorm_stress_and_grad
            s_out = compute_pnorm_stress_and_grad(
                fea, z, Frac, t1, t2, t3, params, U_rot, out,
                p_norm=opt.stress_pnorm, q_relax=opt.stress_relax_q,
                filter_theta=opt.filter_theta,
            )
            s_lim = float(opt.max_stress)
            g_s = (s_out["sigma_pn"] - s_lim) / s_lim
            dfdx_s = np.concatenate([
                s_out["ds_dz"], s_out["ds_dFrac"],
                90.0 * s_out["ds_dt1"], 90.0 * s_out["ds_dt2"], 90.0 * s_out["ds_dt3"],
            ]) / s_lim
            fval_mma = np.array([g * v_scale, g_s])
            dfdx_mma = np.vstack([dfdx_vol, dfdx_s])
            hist["sigma_pn"].append(s_out["sigma_pn"])
            hist["sigma_max"].append(s_out["sigma_max"])
        else:
            fval_mma = np.array([g * v_scale])
            dfdx_mma = dfdx_vol[None, :]

        x_new = mma.update(x_old, c * f0_scale, df0, fval_mma, dfdx_mma)
        z = x_new[:nele]
        Frac = x_new[nele:2 * nele]
        if opt.optimize_thetas:
            thetas_new = np.column_stack([
                90.0 * x_new[2 * nele:3 * nele],
                90.0 * x_new[3 * nele:4 * nele],
                90.0 * x_new[4 * nele:5 * nele],
            ])
            thetas_new = project_thetas_feasible(
                thetas_new, 0.0, 90.0, sum_min=opt.theta_sum_min
            )
            t1, t2, t3 = thetas_new[:, 0], thetas_new[:, 1], thetas_new[:, 2]

        # --- Gimbal-lock-free SO(3) orientation update ---
        f_ori = c / obj0
        g_ori = out["dc_domega"] / obj0
        if use_stress:
            lam_s = (
                max(float(mma.last_lam[1]), 0.0) / 10.0
                if (mma.last_lam is not None and mma.last_lam.size >= 2)
                else 0.0
            )
            mu_s = 2.0
            t_al = max(lam_s + mu_s * g_s, 0.0)
            f_ori += (t_al * t_al - lam_s * lam_s) / (2.0 * mu_s)
            if t_al > 0.0:
                g_ori = g_ori + t_al * (s_out["ds_domega"] / s_lim)
        if opt.orient_reg > 0.0:
            r_val, dr_dw = nematic_orientation_regularization(
                fea, U_rot, out["rho_bar"], axis_weights=(0.5, 0.5, 1.0)
            )
            f_ori += opt.orient_reg * r_val
            g_ori = g_ori + opt.orient_reg * dr_dw
        U_rot, ang_chg = so3_updater.update(
            U_rot, f_ori, g_ori,
            active_mask=(out["rho_bar"] > 0.1), strict_descent=False,
        )

        t_chg = float(np.mean(np.abs(np.column_stack([t1, t2, t3]) - t_old))) / 90.0
        change = float(
            (np.mean(np.abs(z - z_old)) + np.mean(np.abs(Frac - f_old)) + t_chg + ang_chg) / 4.0
        )

        # Track morphology evolution on solid cells
        solid = out["rho_bar"] >= 0.5
        if not np.any(solid):
            solid = out["rho_bar"] >= np.median(out["rho_bar"])
        mb = morphology_breakdown(
            out["theta1_phys"], out["theta2_phys"], out["theta3_phys"], mask=solid
        )
        aniso = anisotropy_index_from_CH(
            out["CH"][solid],
            U_rot=U_old[solid] if getattr(fea, "material_model", "4d") == "7d" else None,
        )
        tsort = np.sort(np.column_stack([
            out["theta1_phys"][solid], out["theta2_phys"][solid], out["theta3_phys"][solid]
        ]), axis=1)

        hist["c"].append(c); hist["vol"].append(vol); hist["g"].append(g)
        hist["change"].append(change); hist["beta"].append(params.beta)
        hist["penal"].append(params.penal)
        hist["frac_lamellar"].append(mb["lamellar"])
        hist["frac_columnar"].append(mb["columnar"])
        hist["frac_cubic"].append(mb["cubic_hybrid"])
        hist["frac_isotropic"].append(mb["isotropic"])
        hist["mean_aniso"].append(float(np.mean(aniso)))
        hist["mean_t1"].append(float(np.mean(tsort[:, 0])))
        hist["mean_t2"].append(float(np.mean(tsort[:, 1])))
        hist["mean_t3"].append(float(np.mean(tsort[:, 2])))

        cont_iters += 1
        last = out

        if opt.verbose and (it % opt.log_every == 0 or it == opt.max_iter - 1):
            s_str = f" | s_pn={s_out['sigma_pn']:.3e}" if use_stress else ""
            print(
                f"it {it:4d} | c={c:.4e} | vol={vol:.5f} | g={g:+.1e} | p={params.penal:.1f} "
                f"| b={params.beta:4.1f} | L={100*mb['lamellar']:4.1f}% C={100*mb['columnar']:4.1f}% "
                f"Cu={100*mb['cubic_hybrid']:4.1f}% I={100*mb['isotropic']:4.1f}% "
                f"| Emax/Emin={np.mean(aniso):.2f}{s_str}",
                flush=True,
            )

        if opt.checkpoint_path and opt.checkpoint_every > 0 and ((it + 1) % opt.checkpoint_every == 0):
            _save_ckpt(it)

        stress_ok = (not use_stress) or (g_s <= 1e-3)
        if change < opt.tol and params.beta >= opt.beta_max - 1e-9 and abs(g) < 1e-3 and stress_ok:
            if opt.verbose:
                print(f"Converged at it {it} (change={change:.2e}, beta={params.beta:.1f}).")
            _save_ckpt(it)
            break
    else:
        if opt.checkpoint_path and opt.max_iter > start_it:
            _save_ckpt(opt.max_iter - 1)

    # Re-evaluate at the final updated design so returned fields match (z, Frac, t, U_rot)
    last = fea.analyze_continuous(
        z, Frac, t1, t2, t3, params, U_rot, filter_theta=opt.filter_theta
    )

    alpha, beta, gamma = sm.rot3_to_euler(U_rot)
    return dict(
        z=z, Frac=Frac,
        theta1_raw=t1, theta2_raw=t2, theta3_raw=t3,
        theta1=last["theta1_phys"], theta2=last["theta2_phys"], theta3=last["theta3_phys"],
        alpha=alpha, beta=beta, gamma=gamma, U_rot=U_rot,
        c=last["c"], c_per_lc=last["c_per_lc"], vol=last["vol"], rho_bar=last["rho_bar"],
        E_simp=last["E_simp"], V=last["V"], CH=last["CH"],
        history=hist, params=params,
    )


# ---------------------------------------------------------------- Continuous-theta GRF Embedding
def _fibonacci_sphere(n_waves: int, seed: int = 42) -> np.ndarray:
    """Quasi-uniform unit wave vectors on S^2 with random global SO(3) rotation."""
    idx = np.arange(n_waves, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_waves)
    golden = np.pi * (1.0 + math.sqrt(5.0))
    theta = golden * idx
    v = np.column_stack([
        np.sin(phi) * np.cos(theta),
        np.sin(phi) * np.sin(theta),
        np.cos(phi),
    ])
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return (v @ Q.T).astype(np.float32)


def _cone_amplitudes(base_vecs: np.ndarray, t1: float, t2: float, t3: float,
                     leakage: float = 0.15, sharp: float = 0.04) -> np.ndarray:
    """Smooth per-wave-vector amplitudes a_i(theta1, theta2, theta3) with
    sum_i a_i^2 = 1 so the GRF has EXACT unit variance at every cell and morphs
    smoothly across isotropic, cubic, columnar, lamellar, and all hybrids."""
    av = np.abs(base_vecs.astype(np.float64))    # (Nw, 3)
    thetas = (t1, t2, t3)
    comp_prod = np.ones(av.shape[0], dtype=np.float64)
    for k, tk in enumerate(thetas):
        if tk <= 0.25:
            continue
        gate = min(tk / 5.0, 1.0)
        cos_t = math.cos(math.radians(min(tk, 90.0)))
        # Soft sigmoid indicator around |n_k| >= cos(theta_k)
        s = gate / (1.0 + np.exp(-np.clip((av[:, k] - cos_t) / sharp, -30.0, 30.0)))
        comp_prod *= (1.0 - s)
    ind = 1.0 - comp_prod
    s_ind = float(np.sum(ind))
    Nw = av.shape[0]
    if s_ind < 1e-8:
        w = np.full(Nw, 1.0 / Nw, dtype=np.float64)
    else:
        w = (1.0 - leakage) * (ind / s_ind) + leakage * (1.0 / Nw)
    return np.sqrt(w).astype(np.float32)


def mirror_continuous_fields(fields: Dict[str, np.ndarray],
                             mirror_y: bool = False,
                             mirror_x: bool = False) -> Dict[str, np.ndarray]:
    """Exact SO(3)-consistent mirror expansion of continuous spinodoid fields
    (rho_bar, Frac, theta1, theta2, theta3, alpha, beta, gamma)."""
    from .render_spinodal import mirror_fields_x, mirror_fields_y

    out = dict(fields)
    if mirror_y:
        base_m = mirror_fields_y({k: out[k] for k in ("rho_bar", "Frac", "alpha", "beta", "gamma")})
        for k in ("theta1", "theta2", "theta3"):
            base_m[k] = np.concatenate([out[k][::-1, :, :], out[k]], axis=0)
        out = base_m
    if mirror_x:
        base_m = mirror_fields_x({k: out[k] for k in ("rho_bar", "Frac", "alpha", "beta", "gamma")})
        for k in ("theta1", "theta2", "theta3"):
            base_m[k] = np.concatenate([out[k][:, ::-1, :], out[k]], axis=1)
        out = base_m
    return out


def build_continuous_spinodoid_surface(
    fields: Dict[str, np.ndarray],
    spc: int = 5,
    m: float = 1.35,
    n_waves: int = 192,
    seed: int = 42,
    leakage: float = 0.15,
    thresh: float = 0.5,
    sigma_cells: float = 0.35,
    padding: float = 0.5,
    mirror_y: bool = False,
    mirror_x: bool = False,
    declutter: bool = True,
    return_volume: bool = False,
    use_gpu: bool = False,
    coords: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    compute_mesh: bool = True,
):
    """Embed a spatially varying continuous-(rho, theta1, theta2, theta3, U)
    spinodoid GRF inside the macro envelope with exact C^1 variance-normalized
    blending across cell boundaries, and return (verts, faces, spacing, stats).

    Optional `coords=(xc, yc, zc)` evaluates the volume at custom 1D grid
    coordinates (e.g., exact fine H8 voxel centers) instead of `make_axis_coords`.
    Set `compute_mesh=False` with `return_volume=True` to skip marching cubes
    when only the 3D level-set volume is needed.
    """
    from .render_spinodal import (
        _dual_owners_and_ranges,
        _smoothstep,
        build_smooth_macro_field,
        global_phases,
        make_axis_coords,
        nearest_material_index_map,
        rotation,
    )

    f = mirror_continuous_fields(fields, mirror_y=mirror_y, mirror_x=mirror_x)
    rho_bar = f["rho_bar"]
    ny, nx, nz = rho_bar.shape
    mask = rho_bar >= thresh

    if coords is not None:
        xc = np.asarray(coords[0], dtype=np.float32)
        yc = np.asarray(coords[1], dtype=np.float32)
        zc = np.asarray(coords[2], dtype=np.float32)
    else:
        xc = make_axis_coords(nx, spc, padding)
        yc = make_axis_coords(ny, spc, padding)
        zc = make_axis_coords(nz, spc, padding)
    macro_sdf = build_smooth_macro_field(mask, xc, yc, zc, spc, sigma_cells, volume_correct=True)

    nearest = nearest_material_index_map(mask)
    base_vecs = _fibonacci_sphere(n_waves, seed=seed)
    phases = global_phases(seed, n_waves)
    cos_p = np.cos(phases).astype(np.float32)
    sin_p = np.sin(phases).astype(np.float32)
    kappa = np.float32(2.0 * np.pi * m)
    sqrt2 = np.float32(math.sqrt(2.0))

    # Precompute cell-level rotated wave vectors and cone amplitudes for material cells
    cell_cache = {}
    def _get_cell_data(py: int, px: int, pz: int):
        key = (py, px, pz)
        val = cell_cache.get(key)
        if val is None:
            R = rotation(float(f["alpha"][py, px, pz]),
                         float(f["beta"][py, px, pz]),
                         float(f["gamma"][py, px, pz]))
            vecs = (base_vecs @ R.T).astype(np.float32)
            amps = _cone_amplitudes(
                base_vecs,
                float(f["theta1"][py, px, pz]),
                float(f["theta2"][py, px, pz]),
                float(f["theta3"][py, px, pz]),
                leakage=leakage,
            )
            fr = float(np.clip(f["Frac"][py, px, pz], 0.05, 0.95))
            val = (vecs, amps, fr)
            cell_cache[key] = val
        return val

    _, xr = _dual_owners_and_ranges(xc, nx)
    _, yr = _dual_owners_and_ranges(yc, ny)
    _, zr = _dual_owners_and_ranges(zc, nz)

    micro_sdf = np.full((xc.size, yc.size, zc.size), np.float32(10.0), dtype=np.float32)
    macro_band = macro_sdf <= np.float32(2.0 / spc)

    gpu_done = False
    if use_gpu:
        try:
            import cupy as cp
            # Vectorized batched GPU evaluation over all active macro_band voxels
            # (zero triple Python loop over nx*ny*nz cells!)
            act_i, act_j, act_k = np.nonzero(macro_band)
            if act_i.size > 0:
                px_a = xc[act_i]; py_a = yc[act_j]; pz_a = zc[act_k]
                dx0 = np.clip(np.floor(px_a - 0.5).astype(np.int32), 0, nx - 1)
                dy0 = np.clip(np.floor(py_a - 0.5).astype(np.int32), 0, ny - 1)
                dz0 = np.clip(np.floor(pz_a - 0.5).astype(np.int32), 0, nz - 1)
                dx1 = np.minimum(dx0 + 1, nx - 1)
                dy1 = np.minimum(dy0 + 1, ny - 1)
                dz1 = np.minimum(dz0 + 1, nz - 1)
                sx = _smoothstep(np.clip(px_a - (dx0 + 0.5), 0.0, 1.0)).astype(np.float32)
                sy = _smoothstep(np.clip(py_a - (dy0 + 0.5), 0.0, 1.0)).astype(np.float32)
                sz = _smoothstep(np.clip(pz_a - (dz0 + 0.5), 0.0, 1.0)).astype(np.float32)
                wx0_a, wx1_a = np.float32(1.0) - sx, sx
                wy0_a, wy1_a = np.float32(1.0) - sy, sy
                wz0_a, wz1_a = np.float32(1.0) - sz, sz

                # Collect unique solid owner cells referenced by active corners
                owner_flat = (
                    nearest[0].astype(np.int32) * (nx * nz)
                    + nearest[1].astype(np.int32) * nz
                    + nearest[2].astype(np.int32)
                )  # shape (ny, nx, nz)
                uniq_owners = np.unique(owner_flat)
                owner_to_compact = np.full(ny * nx * nz, -1, dtype=np.int32)
                owner_to_compact[uniq_owners] = np.arange(uniq_owners.size, dtype=np.int32)
                compact_map = owner_to_compact[owner_flat]  # (ny, nx, nz)

                n_own = uniq_owners.size
                vecs_tab = np.empty((n_own, n_waves, 3), dtype=np.float32)
                amps_tab = np.empty((n_own, n_waves), dtype=np.float32)
                frac_tab = np.empty(n_own, dtype=np.float32)
                for ci, flat_id in enumerate(uniq_owners):
                    oy = int(flat_id // (nx * nz))
                    rem = int(flat_id - oy * (nx * nz))
                    ox = rem // nz
                    oz = rem - ox * nz
                    v_c, a_c, fr_c = _get_cell_data(oy, ox, oz)
                    vecs_tab[ci] = v_c
                    amps_tab[ci] = a_c
                    frac_tab[ci] = fr_c

                vecs_g = cp.asarray(vecs_tab)
                amps_g = cp.asarray(amps_tab)
                frac_g = cp.asarray(frac_tab)
                cos_p_g = cp.asarray(cos_p)
                sin_p_g = cp.asarray(sin_p)

                corners = [
                    (dx0, dy0, dz0, wx0_a * wy0_a * wz0_a),
                    (dx0, dy0, dz1, wx0_a * wy0_a * wz1_a),
                    (dx0, dy1, dz0, wx0_a * wy1_a * wz0_a),
                    (dx0, dy1, dz1, wx0_a * wy1_a * wz1_a),
                    (dx1, dy0, dz0, wx1_a * wy0_a * wz0_a),
                    (dx1, dy0, dz1, wx1_a * wy0_a * wz1_a),
                    (dx1, dy1, dz0, wx1_a * wy1_a * wz0_a),
                    (dx1, dy1, dz1, wx1_a * wy1_a * wz1_a),
                ]
                n_act = act_i.size
                pts_all = np.column_stack([px_a, py_a, pz_a]).astype(np.float32)
                vals_all = np.empty(n_act, dtype=np.float32)
                batch = 16384
                for s0 in range(0, n_act, batch):
                    s1 = min(s0 + batch, n_act)
                    b_n = s1 - s0
                    pts_g = cp.asarray(pts_all[s0:s1])
                    C_g = cp.zeros((b_n, n_waves), dtype=cp.float32)
                    S_g = cp.zeros((b_n, n_waves), dtype=cp.float32)
                    fr_g = cp.zeros(b_n, dtype=cp.float32)
                    for cx_c, cy_c, cz_c, w_c in corners:
                        cid = cp.asarray(compact_map[cy_c[s0:s1], cx_c[s0:s1], cz_c[s0:s1]])
                        wg = cp.asarray(w_c[s0:s1])
                        fr_g += wg * frac_g[cid]
                        vc = vecs_g[cid]                                 # (b_n, n_waves, 3)
                        th = cp.einsum("bi,bwi->bw", pts_g, vc) * kappa
                        wa = wg[:, None] * amps_g[cid]
                        C_g += wa * cp.cos(th)
                        S_g += wa * cp.sin(th)
                    phi_raw_g = C_g @ cos_p_g - S_g @ sin_p_g
                    var_g = cp.sum(C_g * C_g + S_g * S_g, axis=1)
                    phi_np = cp.asnumpy((phi_raw_g * sqrt2) / cp.sqrt(cp.maximum(var_g, cp.float32(1e-8))))
                    fr_np = np.clip(cp.asnumpy(fr_g), np.float32(1e-5), np.float32(1.0 - 1e-5))
                    cut_np = (sqrt2 * special.erfinv(2.0 * fr_np - 1.0)).astype(np.float32)
                    vals_all[s0:s1] = phi_np - cut_np
                micro_sdf[act_i, act_j, act_k] = vals_all
            gpu_done = True
        except Exception as exc:
            print(f"[grf:gpu] fallback to CPU ({exc})")

    if not gpu_done:
        for ix0 in range(nx):
            xs = xr[ix0]
            if xs.start == xs.stop:
                continue
            ix1 = min(ix0 + 1, nx - 1)
            wx1 = _smoothstep(np.clip(xc[xs] - (ix0 + 0.5), 0.0, 1.0)).astype(np.float32)
            wx0 = np.float32(1.0) - wx1
            for iy0 in range(ny):
                ys = yr[iy0]
                if ys.start == ys.stop:
                    continue
                iy1 = min(iy0 + 1, ny - 1)
                wy1 = _smoothstep(np.clip(yc[ys] - (iy0 + 0.5), 0.0, 1.0)).astype(np.float32)
                wy0 = np.float32(1.0) - wy1
                for iz0 in range(nz):
                    zs = zr[iz0]
                    if zs.start == zs.stop:
                        continue
                    if not macro_band[xs, ys, zs].any():
                        continue
                    iz1 = min(iz0 + 1, nz - 1)
                    wz1 = _smoothstep(np.clip(zc[zs] - (iz0 + 0.5), 0.0, 1.0)).astype(np.float32)
                    wz0 = np.float32(1.0) - wz1

                    gx, gy, gz = np.meshgrid(xc[xs], yc[ys], zc[zs], indexing="ij")
                    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
                    n_pts = pts.shape[0]

                    corner_w = {}
                    for cx_i, wx in ((ix0, wx0), (ix1, wx1)):
                        for cy_i, wy in ((iy0, wy0), (iy1, wy1)):
                            for cz_i, wz in ((iz0, wz0), (iz1, wz1)):
                                py = int(nearest[0, cy_i, cx_i, cz_i])
                                px = int(nearest[1, cy_i, cx_i, cz_i])
                                pz = int(nearest[2, cy_i, cx_i, cz_i])
                                w3 = (wx[:, None, None] * wy[None, :, None] * wz[None, None, :]).ravel()
                                key = (py, px, pz)
                                if key in corner_w:
                                    corner_w[key] = corner_w[key] + w3
                                else:
                                    corner_w[key] = w3

                    if len(corner_w) == 1:
                        key = next(iter(corner_w.keys()))
                        vecs, amps, fr = _get_cell_data(*key)
                        cut = np.float32(math.sqrt(2.0) * special.erfinv(2.0 * fr - 1.0))
                        ang = (pts @ vecs.T) * kappa + phases[None, :]
                        np.cos(ang, out=ang)
                        phi = (ang @ amps).astype(np.float32) * sqrt2
                        vals = phi - cut
                    else:
                        C = np.zeros((n_pts, n_waves), dtype=np.float32)
                        S = np.zeros((n_pts, n_waves), dtype=np.float32)
                        fr_pts = np.zeros(n_pts, dtype=np.float32)
                        for key, w_k in corner_w.items():
                            vecs, amps, fr = _get_cell_data(*key)
                            fr_pts += w_k * np.float32(fr)
                            th = (pts @ vecs.T) * kappa
                            wa = w_k[:, None] * amps[None, :]
                            C += wa * np.cos(th)
                            S += wa * np.sin(th)
                        phi_raw = C @ cos_p - S @ sin_p
                        var = np.sum(C * C + S * S, axis=1)
                        # Exact N(0,1) normalization: Var(C cos p - S sin p) = 0.5 * sum(C^2+S^2)
                        phi = (phi_raw * sqrt2) / np.sqrt(np.maximum(var, np.float32(1e-8)))
                        fr_c = np.clip(fr_pts, np.float32(1e-5), np.float32(1.0 - 1e-5))
                        cut = (np.float32(math.sqrt(2.0)) * special.erfinv(2.0 * fr_c - 1.0)).astype(np.float32)
                        vals = phi - cut

                    micro_sdf[xs, ys, zs] = vals.reshape((gx.shape[0], gx.shape[1], gx.shape[2]))

    # Intersection: solid where both macro_sdf <= 0 and micro_sdf <= 0
    comb = np.maximum(macro_sdf, micro_sdf)
    solid_vox = comb <= 0.0
    lbl, n_comp_raw = ndi.label(solid_vox, structure=ndi.generate_binary_structure(3, 1))
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    largest = int(np.argmax(counts)) if n_comp_raw > 0 else 0
    floater_frac = 1.0 - (float(counts[largest]) / max(int(solid_vox.sum()), 1)) if n_comp_raw > 0 else 0.0

    if declutter and n_comp_raw > 1:
        keep = (lbl == largest)
        # Keep original smooth level set on main component, push floaters positive
        keep_dil = ndi.binary_dilation(keep, iterations=1)
        comb = np.where(keep_dil, comb, np.maximum(comb, np.float32(0.05)))

    # Pad boundary with positive value so marching cubes closes domain faces cleanly
    spacing = 1.0 / spc
    if compute_mesh:
        pad = np.pad(comb, 1, mode="constant", constant_values=np.float32(0.5))
        verts, faces, _, _ = measure.marching_cubes(pad, level=0.0, spacing=(spacing,) * 3)
        # Shift back to physical cell coordinates
        verts[:, 0] += float(xc[0]) - spacing
        verts[:, 1] += float(yc[0]) - spacing
        verts[:, 2] += float(zc[0]) - spacing
    else:
        verts = np.empty((0, 3), dtype=np.float32)
        faces = np.empty((0, 3), dtype=np.int32)

    stats = dict(
        n_comp_raw=int(n_comp_raw),
        floater_vox_frac=float(floater_frac),
        solid_vox=int(solid_vox.sum()),
        n_verts=int(verts.shape[0]),
        n_faces=int(faces.shape[0]),
        grid_shape=(nx, ny, nz),
    )
    if return_volume:
        return verts, faces, spacing, stats, (comb, xc, yc, zc)
    return verts, faces, spacing, stats


# ---------------------------------------------------------------- Printable STL & 1-Bit Print Slices
def export_continuous_stl(
    verts: np.ndarray,
    faces: np.ndarray,
    out_stl: str | Path,
    cell_size_mm: float = 2.0,
    keep_largest: bool = True,
) -> Dict:
    """Export a clean, watertight, fabrication-ready binary STL scaled to
    physical millimeters (`cell_size_mm` mm per macro element) via trimesh."""
    import trimesh

    out_path = Path(out_stl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    v_mm = np.asarray(verts, dtype=np.float64) * float(cell_size_mm)
    # Shift bounding box min to (0, 0, 0) for print-bed placement
    v_mm -= v_mm.min(axis=0, keepdims=True)
    mesh = trimesh.Trimesh(vertices=v_mm, faces=np.asarray(faces, dtype=np.int64), process=True)
    comps = mesh.split(only_watertight=False)
    n_comps_before = len(comps)
    if keep_largest and n_comps_before > 1:
        mesh = max(comps, key=lambda c: len(c.faces))
    trimesh.repair.fix_normals(mesh)
    mesh.export(str(out_path))
    ext = mesh.extents
    vol_cm3 = float(abs(mesh.volume)) / 1000.0
    return dict(
        path=str(out_path),
        size_mb=float(out_path.stat().st_size) / (1024.0 * 1024.0),
        n_verts=int(len(mesh.vertices)),
        n_faces=int(len(mesh.faces)),
        n_components_raw=int(n_comps_before),
        n_components_final=1 if keep_largest else int(n_comps_before),
        is_watertight=bool(mesh.is_watertight),
        extents_mm=(float(ext[0]), float(ext[1]), float(ext[2])),
        volume_cm3=vol_cm3,
    )


def export_continuous_slices(
    comb_sdf: np.ndarray,
    out_dir: str | Path,
    z_stride: int = 1,
    montage_path: Optional[str | Path] = None,
    n_montage: int = 8,
    title: str = "Continuous-Spinodoid 3D Print Layer Slices (1-bit DLP/SLA)",
) -> Dict:
    """Write 1-bit monochrome PNG print slices along z (axis 2 of `comb_sdf`,
    solid where `comb_sdf <= 0`) and an optional multi-height contact-sheet
    montage showing internal morphology evolution across build height z."""
    from PIL import Image

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    # comb_sdf has shape (nx_f, ny_f, nz_f)
    solid = (comb_sdf <= 0.0)
    z_any = np.any(solid, axis=(0, 1))
    z_valid = np.flatnonzero(z_any)
    if z_valid.size == 0:
        raise ValueError("Empty solid volume; no print slices to write.")
    z0, z1 = int(z_valid[0]), int(z_valid[-1])

    written = []
    slice_indices = list(range(z0, z1 + 1, max(1, int(z_stride))))
    for k, iz in enumerate(slice_indices):
        # Image axes: rows=y (flipped so +y up), cols=x
        sl = solid[:, :, iz].T[::-1, :]
        im = Image.fromarray((sl.astype(np.uint8) * 255), mode="L").convert("1", dither=Image.Dither.NONE)
        p = out_path / f"slice_{k:04d}.png"
        im.save(p)
        written.append((iz, p, float(np.mean(sl))))

    if montage_path is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        picks = np.linspace(0, len(written) - 1, min(n_montage, len(written)), dtype=int)
        ncols = min(4, len(picks))
        nrows = int(math.ceil(len(picks) / ncols))
        aspect = comb_sdf.shape[0] / max(comb_sdf.shape[1], 1)
        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(3.8 * ncols, max(2.2, 3.6 / max(aspect, 1.0) + 0.8) * nrows + 0.6),
            dpi=180,
        )
        axes_flat = np.atleast_1d(axes).ravel()
        for ax in axes_flat[len(picks):]:
            ax.axis("off")
        for ax, pidx in zip(axes_flat, picks):
            iz, _, fill = written[int(pidx)]
            sl = solid[:, :, iz].T[::-1, :]
            ax.imshow(sl, cmap="gray_r", interpolation="nearest", aspect="equal")
            z_pct = 100.0 * (iz - z0) / max(z1 - z0, 1)
            ax.set_title(f"z = {z_pct:4.0f}% (layer {iz - z0 + 1}/{z1 - z0 + 1}) | fill {100*fill:.1f}%",
                         fontsize=8.8, fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])
            for sp_k in ax.spines.values():
                sp_k.set_edgecolor("#444444"); sp_k.set_linewidth(0.8)
        fig.suptitle(title, fontsize=11.5, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        mp = Path(montage_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(mp, dpi=180)
        plt.close(fig)

    return dict(
        out_dir=str(out_path),
        n_slices=len(written),
        z_range=(z0, z1),
        resolution_xy=(int(comb_sdf.shape[0]), int(comb_sdf.shape[1])),
        montage_path=str(montage_path) if montage_path else None,
    )

