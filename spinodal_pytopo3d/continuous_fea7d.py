"""
Continuous-angle spinodoid multiscale FEA driven by the 7D surrogate
C^H_global(rho, theta1, theta2, theta3, U) (orientation learned from rotated RVEs
instead of applied analytically via N^T C^H N).

`ContinuousSpinodoidFEA7D` is a drop-in replacement for `ContinuousSpinodoidFEA`
inside `optimize_continuous` (MMA on [z, Frac, theta] + Riemannian SO(3)):

  * the element constitutive matrix is D_e = E_SIMP(z_e) * C7D(Frac_e, theta_e, U_e);
  * the material depends on U, so it is re-evaluated at every analysis (the
    z/theta cache only stores the macro interpolation and filtered angles);
  * all material sensitivities, including the SO(3) torque dc/domega, come from the
    surrogate's exact forward-mode Jacobian contracted with the Gauss-point strain
    second moments M_e = sum_l w_l sum_g eps_g eps_g^T (no (n,7,6,6) storage).

When `use_gpu=True` (`_gpu_full=True`), 7D surrogate inference (`predict_gpu`),
CSR stiffness assembly (`_assemble_kff_gpu`), block-Jacobi GPU PCG solve, and
sensitivity contraction (`contract_grad_gpu`) all execute directly on the GPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .continuous_fea import ContinuousSpinodoidFEA
from .interpolation import macro_interpolation
from .spinodal_fea import SpinodalParams
from .surrogate7d import DEFAULT_SURROGATE7D_PATH, SpinodoidSurrogate7D


class ContinuousSpinodoidFEA7D(ContinuousSpinodoidFEA):
    material_model = "7d"

    def __init__(self, *args, surrogate7d: Optional[SpinodoidSurrogate7D | str | Path] = None, **kwargs):
        kwargs.setdefault("surrogate", False)
        super().__init__(*args, **kwargs)
        if surrogate7d is None:
            surrogate7d = DEFAULT_SURROGATE7D_PATH
        if isinstance(surrogate7d, (str, Path)):
            surrogate7d = SpinodoidSurrogate7D.load(surrogate7d)
        self.surrogate7d = surrogate7d

    def macro_material_cache_cont(self, z, Frac, t1, t2, t3, params: SpinodalParams,
                                  filter_theta: bool = True):
        rho_tilde = self.filter_z_fwd(z)
        E_simp, dE_drt, rho_bar, d_rho_bar = macro_interpolation(
            rho_tilde, params.penal, params.beta, params.eta, params.Emin
        )
        if filter_theta:
            t1_p, t2_p, t3_p = self.filter_fwd(t1), self.filter_fwd(t2), self.filter_fwd(t3)
        else:
            t1_p, t2_p, t3_p = t1, t2, t3
        return (E_simp, dE_drt, rho_bar, d_rho_bar, t1_p, t2_p, t3_p,
                None, None, None, None, None)

    def analyze_continuous(self, z, Frac, t1, t2, t3, params: SpinodalParams, U_rot,
                           cache=None, filter_theta: bool = True,
                           return_strain: bool = False) -> Dict:
        nele = self.nele
        if cache is None:
            cache = self.macro_material_cache_cont(z, Frac, t1, t2, t3, params, filter_theta)
        E_simp, dE_drt, rho_bar, d_rho_bar, t1_p, t2_p, t3_p = cache[:7]
        th = np.column_stack([t1_p, t2_p, t3_p])
        U_rot = np.asarray(U_rot, dtype=np.float64).reshape(nele, 3, 3)

        if self._gpu and getattr(self, "_gpu_full", False):
            cp = self._cp
            E_g = cp.asarray(E_simp, dtype=cp.float64)
            CH_g = self.surrogate7d.predict_gpu(Frac, th, U_rot)
            D_all_g = E_g[:, None, None] * CH_g
            self._assemble_kff_gpu(D_all_g)

            U_all_g = cp.zeros((self.ndof, self.n_lc), dtype=cp.float64)
            U_all_g[self._fd_g, :] = self._solve_multi_free_gpu_dev(self._F_multi_fd_g)

            ce0_g = cp.zeros(nele, dtype=cp.float64)
            M_g = cp.zeros((nele, 6, 6), dtype=cp.float64)
            c_per_lc = np.zeros(self.n_lc, dtype=np.float64)
            eps_first = None
            for l in range(self.n_lc):
                wl = float(self.load_weights[l])
                Ue_g = U_all_g[self._edof0_g, l]
                eps_g = cp.einsum("gsd,ed->egs", self._B_int_g, Ue_g)
                if l == 0 and return_strain:
                    eps_first = cp.asnumpy(eps_g.mean(axis=1))
                ce0_l_g = cp.einsum("egi,eij,egj->e", eps_g, CH_g, eps_g)
                c_per_lc[l] = float(cp.sum(E_g * ce0_l_g))
                ce0_g += wl * ce0_l_g
                M_g += wl * cp.einsum("egi,egj->eij", eps_g, eps_g)
            c = float(cp.sum(E_g * ce0_g))

            G_g = self.surrogate7d.contract_grad_gpu(Frac, th, U_rot, M_g)
            G = cp.asnumpy(G_g)
            ce0 = cp.asnumpy(ce0_g)
            U_all = cp.asnumpy(U_all_g)
            CH = cp.asnumpy(CH_g)
        else:
            CH = self.surrogate7d.predict(Frac, th, U_rot)             # global frame
            D_all = E_simp[:, None, None] * CH
            elem_vals = (D_all.reshape(nele, 36) @ self.Mmat).ravel()
            self.Kff.data[:] = np.bincount(
                self._dup_r, weights=elem_vals[self._active], minlength=self.Kff.data.size
            )
            fd = self.freedofs0
            U_all = np.zeros((self.ndof, self.n_lc), dtype=np.float64)
            U_all[fd, :] = self._solve_multi_free(self.F_multi[fd, :])

            ce0 = np.zeros(nele, dtype=np.float64)
            M = np.zeros((nele, 6, 6), dtype=np.float64)
            c_per_lc = np.zeros(self.n_lc, dtype=np.float64)
            eps_first = None
            for l in range(self.n_lc):
                wl = float(self.load_weights[l])
                eps = np.einsum("gsd,ed->egs", self.B_int, U_all[self.edof0, l], optimize=True)
                if l == 0 and return_strain:
                    eps_first = eps.mean(axis=1)
                ce0_l = np.einsum("egi,eij,egj->e", eps, CH, eps, optimize=True)
                c_per_lc[l] = float(np.sum(E_simp * ce0_l))
                ce0 += wl * ce0_l
                M += wl * np.einsum("egi,egj->eij", eps, eps, optimize=True)
            c = float(np.sum(E_simp * ce0))
            G = self.surrogate7d.contract_grad(Frac, th, U_rot, M)     # (nele, 7)

        dc_dFrac = -E_simp * G[:, 0]
        dc_dt_p = [-E_simp * G[:, 1 + k] for k in range(3)]
        dc_domega = -E_simp[:, None] * G[:, 4:7]

        dc_dz = self.filter_z_T(-ce0 * dE_drt)
        if filter_theta:
            dc_dt1, dc_dt2, dc_dt3 = (self.filter_T(v) for v in dc_dt_p)
        else:
            dc_dt1, dc_dt2, dc_dt3 = dc_dt_p
        V = rho_bar * Frac
        res = dict(
            U=U_all[:, 0] if self.n_lc == 1 else U_all,
            c=c, c_per_lc=c_per_lc, vol=float(np.mean(V)), rho_bar=rho_bar, E_simp=E_simp, V=V,
            theta1_phys=t1_p, theta2_phys=t2_p, theta3_phys=t3_p, CH=CH,
            dc_dz=dc_dz, dc_dFrac=dc_dFrac, dc_dt1=dc_dt1, dc_dt2=dc_dt2, dc_dt3=dc_dt3,
            dc_domega=dc_domega,
            dvol_dz=self.filter_z_T(d_rho_bar * Frac / nele), dvol_dFrac=rho_bar / nele,
        )
        if return_strain:
            res["eps_avg"] = eps_first
        return res


def evaluate_design_compliance(
    fea: ContinuousSpinodoidFEA,
    npz_path: str | Path,
    params: Optional[SpinodalParams] = None,
    filter_theta: Optional[bool] = None,
) -> float:
    """Re-evaluate a saved continuous design's compliance with ANOTHER material model
    (cross-evaluation 4D <-> 7D) at the design's saved final projection parameters."""
    from . import spinodal_material as sm
    with np.load(npz_path) as d:
        if params is None:
            hp = d["history_penal"] if "history_penal" in d.files else np.array([])
            hb = d["history_beta"] if "history_beta" in d.files else np.array([])
            penal = float(hp[-1]) if hp.size > 0 else 3.0
            beta = float(hb[-1]) if hb.size > 0 else 25.0
            params = SpinodalParams(penal=penal, beta=beta, eta=0.5, Emin=1e-4)
        if filter_theta is None:
            filter_theta = bool(d["filter_theta"]) if "filter_theta" in d.files else True
        U = sm.euler_to_rot3(d["alpha"], d["beta"], d["gamma"])
        z = np.array(d["z"], copy=True)
        Frac = np.array(d["Frac"], copy=True)
        t1 = np.array(d["theta1_raw"], copy=True)
        t2 = np.array(d["theta2_raw"], copy=True)
        t3 = np.array(d["theta3_raw"], copy=True)
        has_pv = bool(d["has_passive_void"]) if "has_passive_void" in d.files else False
        pv = np.asarray(d["passive_void"], dtype=bool).ravel() if "passive_void" in d.files else None
    prev_void = getattr(fea, "_void_mask", None)
    prev_void_copy = None if prev_void is None else prev_void.copy()
    if pv is None and has_pv and prev_void_copy is None:
        raise ValueError(
            f"Saved design {npz_path} has passive_void=True but no 'passive_void' mask array; "
            "call fea.set_passive_void(...) before calling evaluate_design_compliance."
        )
    try:
        if pv is not None:
            fea.set_passive_void(pv if pv.any() else None)
        out = fea.analyze_continuous(z, Frac, t1, t2, t3, params, U, filter_theta=filter_theta)
    finally:
        fea.set_passive_void(prev_void_copy)
    return float(out["c"])
