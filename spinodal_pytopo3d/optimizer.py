"""
Optimizer for single-class spinodal compliance minimization.

The design vector is the concatenation [z, Frac, alpha, beta, gamma] (each nele).

Two augmented-Lagrangian update schemes are available:
  * ALGradientUpdater (default): the normalized-gradient scheme used by the
    *released* TO_Spinodal code (conditional mu growth, oscillation-adaptive
    relaxation), ported to numpy.
  * SIGradientUpdater (`OptOptions.si_schedule=True`): the scheme the paper's
    Supporting Information actually specifies (Eq. S10-S12): unconditional
    mu <- 1.25*mu and lambda <- lambda + mu*max(g, -lambda/mu) every 5 inner
    iterations, and deterministic step decay tau(k+1) = max(0.99*tau(k), 0.01).
    Combine with `cont_tol=0.02` (per-step early advance on max|dz|, SI S4.1)
    and `beta0=0.1` (SI initial Heaviside sharpness) for the full SI schedule.

Continuation (both schemes): SIMP p-steps via `penal_steps`/`penal_iters`
(paper: p=[1,1.5,2,2.5,3] over [150,100,100,50,50]); Heaviside beta ramps only
after p-continuation completes (additive +0.5 every 15 iterations up to 25 in
the paper's setting).
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


def save_checkpoint_atomic(path: str | Path, payload: dict):
    """Atomically persist an optimizer checkpoint via temp-file + os.replace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, p)


def load_checkpoint(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)

from . import spinodal_material as sm
from .interpolation import heaviside_projection
from .mma import MMASolver
from .spinodal_fea import SpinodalFEA, SpinodalParams, nematic_orientation_regularization


class ALGradientUpdater:
    """Augmented-Lagrangian + normalized-gradient design update.

    Fix for mesh-size scaling: `df_dz` is normalized by `df_0 ~ O(1/nele)` to
    O(1), while raw `dg_dz = d(mean V)/dz` is also O(1/nele). When `scale_dg`
    is True (default), each constraint gradient column is normalized by its
    initial active-entry mean magnitude `dg_0 ~ O(1/nele)` so objective and
    constraint gradients stay O(1)-balanced regardless of mesh size `nele`
    (eliminating the 324k-element volume explosion and shell stall).
    """

    def __init__(self, lower, upper, scale_dg: bool = True):
        self.lower = lower.reshape(-1, 1)
        self.upper = upper.reshape(-1, 1)
        self.scale_dg = scale_dg
        self.relaxation = 1.0
        self.f_old = 1e7
        self.f_old_2 = 1e7
        self._init = False

    def reset_scale(self):
        """Hook for continuation transitions (kept as no-op for AL to avoid
        sudden step-size spikes when p jumps)."""
        pass

    def state_dict(self) -> dict:
        return {
            "relaxation": float(self.relaxation),
            "f_old": float(self.f_old),
            "f_old_2": float(self.f_old_2),
            "_init": bool(self._init),
            "lamda": None if not self._init else self.lamda.copy(),
            "mu": None if not self._init else float(self.mu),
            "mu_max": None if not self._init else float(self.mu_max),
            "g_accum": None if not self._init else float(self.g_accum),
            "mu_update_iter": None if not self._init else int(self.mu_update_iter),
            "df_0": None if not self._init else float(self.df_0),
            "dL_0": None if (not self._init or self.dL_0 is None) else float(self.dL_0),
            "dg_0": None if not self._init else self.dg_0.copy(),
        }

    def load_state_dict(self, state: dict):
        self.relaxation = float(state["relaxation"])
        self.f_old = float(state["f_old"])
        self.f_old_2 = float(state["f_old_2"])
        self._init = bool(state["_init"])
        if self._init:
            self.lamda = np.asarray(state["lamda"], dtype=float).copy()
            self.mu = float(state["mu"])
            self.mu_max = float(state["mu_max"])
            self.g_accum = float(state["g_accum"])
            self.mu_update_iter = int(state["mu_update_iter"])
            self.df_0 = float(state["df_0"])
            self.dL_0 = None if state["dL_0"] is None else float(state["dL_0"])
            self.dg_0 = np.asarray(state["dg_0"], dtype=float).copy()

    def update(self, z0, f, df_dz, g, dg_dz, it, move_vector):
        z0 = z0.reshape(-1, 1)
        df_dz = df_dz.reshape(z0.shape).copy()
        g = np.reshape(np.asarray(g, dtype=float), (1, -1))
        n_const = g.size
        dg_dz = dg_dz.reshape(z0.shape[0], n_const).copy()

        if not self._init:
            self.lamda = np.zeros((1, n_const))
            # With O(1)-normalized dg, mu lives in O(1)-O(50) independent of
            # nele; legacy unscaled dg needed mu up to 1e6 + 10x jumps to catch
            # up with 1/nele.
            self.mu = 1.0
            self.mu_max = 50.0 if self.scale_dg else 1e6
            self.g_accum = 0.0
            self.mu_update_iter = 0
            self.df_0 = max(np.mean(np.abs(df_dz)), 1e-12)
            self.dL_0 = None
            if not self.scale_dg:
                self.mu = min(self.mu * 1.005, 1e5)
            if self.scale_dg and n_const > 0:
                self.dg_0 = np.ones((1, n_const))
                for j in range(n_const):
                    col = np.abs(dg_dz[:, j])
                    nz = col[col > 0]
                    self.dg_0[0, j] = max(float(np.mean(nz)) if nz.size else 1.0, 1e-15)
            else:
                self.dg_0 = np.ones((1, n_const))
            self._init = True

        df_dz /= self.df_0
        if n_const > 0:
            dg_dz /= self.dg_0

        if n_const > 0:
            if it > 0 and it % 5 == 0:
                self.lamda = np.maximum(self.lamda + self.mu * g, 0)
                if (g > 0.01).any():
                    self.mu = min(self.mu * 1.1, self.mu_max)
            if not self.scale_dg:
                if (g > 0.01).any():
                    self.mu_update_iter += 1
                    self.g_accum += np.amax(g)
                    if self.g_accum > 1 and self.mu_update_iter > 20:
                        self.mu = min(self.mu * 10.0, 1e6)
                        self.g_accum = 0.0
                        self.mu_update_iter = 0
                if (g < 0).all():
                    self.g_accum = 0.0
            penal = np.sum(
                (self.lamda + self.mu * np.maximum(g, -self.lamda / self.mu)) * dg_dz,
                axis=1,
            )
            dL = df_dz + np.expand_dims(penal, axis=1)
        else:
            dL = df_dz

        if self.dL_0 is None:
            self.dL_0 = max(np.mean(np.abs(dL)), 1e-12)

        if n_const > 0:
            if (self.f_old - self.f_old_2) * (f - self.f_old) < 0:
                self.relaxation = max(self.relaxation * 0.25, 1e-5)
            else:
                self.relaxation = min(self.relaxation * 1.25, 1.0)
        else:
            if f > self.f_old or (self.f_old - self.f_old_2) * (f - self.f_old) < 0:
                self.relaxation = max(self.relaxation * 0.5, 1e-5)
            else:
                self.relaxation = min(self.relaxation * 1.1, 1.0)

        mv = move_vector.reshape(z0.shape)
        lo = np.maximum(self.lower, z0 - mv)
        hi = np.minimum(self.upper, z0 + mv)
        dz = dL / self.dL_0
        z_new = np.maximum(np.minimum(z0 - dz * self.relaxation, hi), lo)

        self.f_old_2 = self.f_old
        self.f_old = f
        return z_new.ravel()


class SIGradientUpdater:
    """AL + gradient-descent update per the paper's SI (Eq. S10-S12).

    Differences from the legacy (released TO_Spinodal code) updater above:
      * Eq. S11: every 5 inner iterations, lambda <- lambda + mu*max(g, -lambda/mu)
        and mu <- 1.25*mu UNCONDITIONALLY;
      * Eq. S12: deterministic step decay tau(0)=1, tau(k+1)=max(0.99*tau(k), 0.01).

    When `scale_dg=True` (default), constraint gradients are normalized by their
    initial active mean magnitude `dg_0 ~ O(1/nele)` to match the O(1) scaling
    of `df / df_0`, making Eq. S11/S12 mesh-size invariant.
    """

    def __init__(self, lower, upper, scale_dg: bool = True):
        self.lower = lower.reshape(-1, 1)
        self.upper = upper.reshape(-1, 1)
        self.scale_dg = scale_dg
        self.tau = 1.0
        self._init = False
        self._need_rescale = False

    def reset_scale(self):
        """Hook for continuation transitions (kept as no-op for SI to avoid
        sudden step-size spikes when p jumps)."""
        pass

    def state_dict(self) -> dict:
        return {
            "tau": float(self.tau),
            "_init": bool(self._init),
            "lamda": None if not self._init else self.lamda.copy(),
            "mu": None if not self._init else float(self.mu),
            "mu_max": None if not self._init else float(self.mu_max),
            "df_0": None if not self._init else float(self.df_0),
            "dL_0": None if (not self._init or self.dL_0 is None) else float(self.dL_0),
            "dg_0": None if not self._init else self.dg_0.copy(),
        }

    def load_state_dict(self, state: dict):
        self.tau = float(state["tau"])
        self._init = bool(state["_init"])
        if self._init:
            self.lamda = np.asarray(state["lamda"], dtype=float).copy()
            self.mu = float(state["mu"])
            self.mu_max = float(state["mu_max"])
            self.df_0 = float(state["df_0"])
            self.dL_0 = None if state["dL_0"] is None else float(state["dL_0"])
            self.dg_0 = np.asarray(state["dg_0"], dtype=float).copy()

    def update(self, z0, f, df_dz, g, dg_dz, it, move_vector):
        z0 = z0.reshape(-1, 1)
        df = df_dz.reshape(z0.shape).copy()
        g = np.reshape(np.asarray(g, dtype=float), (1, -1))
        n_const = g.size
        dg = dg_dz.reshape(z0.shape[0], n_const).copy()

        if not self._init:
            self.lamda = np.zeros((1, n_const))
            self.mu = 1.0
            self.mu_max = 100.0 if self.scale_dg else 1e6
            self.df_0 = max(np.mean(np.abs(df)), 1e-12)
            self.dL_0 = None
            if self.scale_dg and n_const > 0:
                self.dg_0 = np.ones((1, n_const))
                for j in range(n_const):
                    col = np.abs(dg[:, j])
                    nz = col[col > 0]
                    self.dg_0[0, j] = max(float(np.mean(nz)) if nz.size else 1.0, 1e-15)
            else:
                self.dg_0 = np.ones((1, n_const))
            self._init = True
        df /= self.df_0
        if n_const > 0:
            dg /= self.dg_0

        if n_const > 0:
            if it > 0 and it % 5 == 0:                      # Eq. S11
                self.lamda = self.lamda + self.mu * np.maximum(g, -self.lamda / self.mu)
                self.mu = min(self.mu * 1.25, self.mu_max)
            w = self.lamda + self.mu * np.maximum(g, -self.lamda / self.mu)
            dL = df + np.expand_dims(np.sum(w * dg, axis=1), axis=1)
        else:
            dL = df

        if self.dL_0 is None:
            self.dL_0 = max(np.mean(np.abs(dL)), 1e-12)

        mv = move_vector.reshape(z0.shape)                  # Eq. S12
        lo = np.maximum(self.lower, z0 - mv)
        hi = np.minimum(self.upper, z0 + mv)
        z_new = np.maximum(np.minimum(z0 - (dL / self.dL_0) * self.tau, hi), lo)
        self.tau = max(0.99 * self.tau, 0.01)
        return z_new.ravel()


class RiemannianSO3Updater:
    """Gimbal-lock-free Riemannian steepest descent on SO(3)^nele.

    Updates per-element rotations via the Lie-algebra exponential map:
        U_{k+1} = exp([dw_k]_x) @ U_k,
    where dw_k = -step * G_k / scale is norm-clipped to `move_angle` radians.
    Completely eliminates the Euler gimbal-lock singularity at beta = +-pi/2
    (where cantilever flange stiff axes align with global x1).
    """

    def __init__(self, move_angle: float = 0.25, momentum: float = 0.0):
        self.move_angle = float(move_angle)
        self.momentum = float(np.clip(momentum, 0.0, 0.95))
        self.relaxation = 1.0
        self.g_scale = None
        self.f_old = 1e30
        self.f_old_2 = 1e30
        self._steps = 0
        self._vel = None

    def reset_scale(self):
        self.g_scale = None
        self._vel = None
        self.relaxation = min(max(self.relaxation, 0.5), 1.0)

    def state_dict(self) -> dict:
        return {
            "relaxation": float(self.relaxation),
            "g_scale": None if self.g_scale is None else float(self.g_scale),
            "f_old": float(self.f_old),
            "f_old_2": float(self.f_old_2),
            "_steps": int(self._steps),
            "_vel": None if self._vel is None else self._vel.copy(),
        }

    def load_state_dict(self, state: dict):
        self.relaxation = float(state["relaxation"])
        self.g_scale = None if state["g_scale"] is None else float(state["g_scale"])
        self.f_old = float(state["f_old"])
        self.f_old_2 = float(state["f_old_2"])
        self._steps = int(state["_steps"])
        self._vel = None if state.get("_vel") is None else np.asarray(state["_vel"], dtype=float).copy()

    def update(self, U_rot: np.ndarray, f: float, dc_domega: np.ndarray,
               active_mask: Optional[np.ndarray] = None,
               strict_descent: bool = False):
        if self.move_angle <= 0.0:
            return U_rot, 0.0
        gnorm = np.linalg.norm(dc_domega, axis=1)
        if self.g_scale is None:
            if active_mask is not None and np.any(active_mask):
                ref = gnorm[active_mask]
            else:
                ref = gnorm
            pos = ref[ref > 1e-15]
            self.g_scale = max(float(np.mean(pos)) if pos.size else 1.0, 1e-12)

        if strict_descent:
            if f > self.f_old or (self.f_old - self.f_old_2) * (f - self.f_old) < 0:
                self.relaxation = max(self.relaxation * 0.5, 1e-4)
                self._vel = None
            else:
                self.relaxation = min(self.relaxation * 1.15, 1.0)
        else:
            if (self.f_old - self.f_old_2) * (f - self.f_old) < 0:
                self.relaxation = max(self.relaxation * 0.5, 1e-3)
                self._vel = None
            else:
                self.relaxation = min(self.relaxation * 1.15, 1.0)

        step = (self.move_angle * self.relaxation) / self.g_scale
        dw_raw = -dc_domega * step
        if self.momentum > 0.0:
            if self._vel is None or self._vel.shape != dw_raw.shape:
                self._vel = dw_raw.copy()
            else:
                self._vel = self.momentum * self._vel + (1.0 - self.momentum) * dw_raw
            dw = self._vel
        else:
            dw = dw_raw
        dwn = np.linalg.norm(dw, axis=1, keepdims=True)
        clip_fac = np.minimum(1.0, self.move_angle / np.maximum(dwn, 1e-15))
        dw = dw * clip_fac

        U_new = sm.rodrigues_exp(dw) @ U_rot
        self._steps += 1
        if self._steps % 20 == 0:
            U_new = sm.reorthogonalize_rot3(U_new)

        self.f_old_2 = self.f_old
        self.f_old = f
        return U_new, float(np.mean(np.linalg.norm(dw, axis=1)))


def _oc_volume_step(fea: SpinodalFEA, z: np.ndarray, Frac: np.ndarray,
                    dc_dz: np.ndarray, dc_dFrac: np.ndarray,
                    dvol_dz: np.ndarray, dvol_dFrac: np.ndarray,
                    params: SpinodalParams, opt: "OptOptions",
                    passive_z: np.ndarray,
                    passive_void: Optional[np.ndarray] = None):
    """Coupled Optimality-Criteria (OC) update on (z, Frac) with exact 1D
    Lagrange-multiplier bisection enforcing mean(rho_bar(z) * Frac) == volfrac.

    Because dCH/drho > 0 everywhere on [0.3, 0.7], both dc/dz <= 0 and
    dc/dFrac <= 0 while dvol/dz >= 0 and dvol/dFrac >= 0. Sharing one scalar
    dual multiplier lambda > 0 simultaneously enforces exact KKT optimality
    between macro presence z and spinodal density Frac and guarantees exact
    volume feasibility at every iteration -- eliminating volume explosions and
    fine-mesh shell volume stalls across all mesh sizes.
    """
    # Conservative OC damping at high Heaviside beta prevents 2-cycle chatter
    if params.beta <= 2.0:
        damp = 0.5
    elif params.beta <= 8.0:
        damp = 0.35
    else:
        damp = 0.25

    sens_z = np.maximum(-dc_dz, 0.0)
    dv_z = np.maximum(dvol_dz, 1e-30)
    ratio_z = sens_z / dv_z
    z_lo = np.maximum(0.0, z - opt.move_z)
    z_hi = np.minimum(1.0, z + opt.move_z)
    # Floor multiplicative base so zeroed void cells can regrow if load shifts
    z_base = np.maximum(z, 1e-4)

    opt_f = opt.optimize_density and opt.move_frac > 0.0
    if opt_f:
        sens_f = np.maximum(-dc_dFrac, 0.0)
        dv_f = np.maximum(dvol_dFrac, 1e-30)
        ratio_f = sens_f / dv_f
        f_lo = np.maximum(opt.rho_min, Frac - opt.move_frac)
        f_hi = np.minimum(opt.rho_max, Frac + opt.move_frac)
        f_base = np.maximum(Frac, opt.rho_min)

    has_passive = bool(np.any(passive_z))
    has_void = bool(passive_void is not None and np.any(passive_void))
    p_fval = (float(np.clip(opt.passive_frac_value, opt.rho_min, opt.rho_max))
              if (has_passive and opt.passive_frac_value is not None) else None)

    def candidate(lam: float):
        zn = np.clip(z_base * (ratio_z / lam) ** damp, z_lo, z_hi)
        if has_passive:
            zn[passive_z] = 1.0
        if has_void:
            zn[passive_void] = 0.0
        if opt_f:
            fn = np.clip(f_base * (ratio_f / lam) ** damp, f_lo, f_hi)
            if p_fval is not None:
                fn[passive_z] = p_fval
        else:
            fn = Frac
        rb, _ = heaviside_projection(fea.filter_z_fwd(zn), params.beta, params.eta)
        return zn, fn, float(np.mean(rb * fn))

    # Scale-free dynamic bracketing around median sensitivity ratio
    pos_ratios = ratio_z[ratio_z > 0]
    lam_ref = float(np.median(pos_ratios)) if pos_ratios.size else 1.0
    l1 = lam_ref * 1e-4
    l2 = lam_ref * 1e4
    for _ in range(30):
        _, _, v1 = candidate(l1)
        if v1 >= opt.volfrac:
            break
        l1 *= 0.1
    for _ in range(30):
        _, _, v2 = candidate(l2)
        if v2 <= opt.volfrac:
            break
        l2 *= 10.0

    # If move limits prevent reaching target in a single step, move as far as allowed
    z1, f1, v1 = candidate(l1)
    if v1 <= opt.volfrac:
        return z1, f1
    z2, f2, v2 = candidate(l2)
    if v2 >= opt.volfrac:
        return z2, f2

    z_mid, f_mid = z, Frac
    for _ in range(45):
        lmid = 0.5 * (l1 + l2)
        z_mid, f_mid, v_mid = candidate(lmid)
        if v_mid > opt.volfrac:
            l1 = lmid
        else:
            l2 = lmid
        if (l2 - l1) <= 1e-6 * (l1 + l2):
            break
    return z_mid, f_mid


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


@dataclass
class OptOptions:
    volfrac: float = 0.05
    penal: float = 3.0
    rho_min: float = 0.3
    rho_max: float = 0.7
    optimize_density: bool = True       # False -> fixed spinodal density (shell case)
    move_z: float = 0.1
    move_frac: float = 0.05
    move_angle: float = 0.2             # radians
    max_iter: int = 300
    tol: float = 5e-4
    eta: float = 0.5
    Emin: float = 1e-9
    beta0: float = 1.0
    beta_start_iter: int = 150
    beta_period: int = 30
    beta_growth: float = 1.25
    beta_max: float = 15.0
    beta_add: float = 0.0               # >0: additive beta step (paper); else multiplicative
    penal_steps: tuple = ()             # SIMP p continuation, e.g. (1,1.5,2,2.5,3); ()=fixed
    penal_iters: tuple = ()             # iters per continuation step, e.g. (150,100,100,50,50)
    optimizer: str = "al"               # "al", "si", "oc" (coupled OC+SO(3)), "mma" (Svanberg MMA+SO(3))
    use_so3: bool = False               # gimbal-lock-free so(3) exponential-map rotation updates
    si_schedule: bool = False           # backward-compat alias for optimizer="si"
    scale_dg: bool = True               # normalize dg by active mean to match O(1) df
    rescale_on_cont: bool = True        # re-calibrate df_0/dL_0 on p-continuation steps
    cont_tol: float = 0.0               # >0: advance continuation early when max|dz| < tol
                                        # (SI S4.1: tol=0.02 on the selection variables)
    init_orient_from_stress: bool = False  # seed orientation from an isotropic
                                        # initial solve's principal-stress frame
                                        # (unbiased load-path direction)
    # dedicated orientation optimization (aligns columnar stiff axis to stress)
    angle_subiters: int = 15
    angle_period: int = 20
    angle_phase_frac: float = 0.7       # run angle sub-iters for it < frac*max_iter
    angle_phase_iter: Optional[int] = None
    orient_reg: float = 0.0             # nematic SO(3) spatial smoothness weight (0=off)
    orient_momentum: float = 0.0        # Riemannian heavy-ball momentum in [0, 0.95)
    passive_z: Optional[np.ndarray] = None
    passive_void: Optional[np.ndarray] = None
    passive_frac_value: Optional[float] = None
    checkpoint_path: Optional[str] = None
    checkpoint_every: int = 20
    resume: bool = False
    verbose: bool = True
    log_every: int = 10


def _angle_subiterations(fea, state, params, angle_updater, move_vec, obj0, opt):
    """Run orientation-only gradient steps (z and Frac frozen)."""
    z, Frac, alpha, beta, gamma = state
    nele = fea.nele
    g0 = np.zeros((1, 0))
    dg0 = np.zeros((3 * nele, 0))
    # z and Frac are frozen here -> precompute the macro/material fields once
    cache = fea.macro_material_cache(z, Frac, params)
    for s in range(opt.angle_subiters):
        o = fea.analyze(z, Frac, alpha, beta, gamma, params, cache=cache)
        x_old = np.concatenate([alpha, beta, gamma])
        df = np.concatenate([o["dc_da"], o["dc_db"], o["dc_dg"]]) / obj0
        x_new = angle_updater.update(x_old, o["c"] / obj0, df, g0, dg0, s, move_vec)
        alpha = _wrap(x_new[:nele])
        beta = _wrap(x_new[nele:2 * nele])
        gamma = _wrap(x_new[2 * nele:])
    return alpha, beta, gamma


def _angle_subiterations_so3(fea, z, Frac, U_rot, params, so3_sub_updater, obj0, opt):
    """Run orientation-only Riemannian so(3) steps (z and Frac frozen)."""
    cache = fea.macro_material_cache(z, Frac, params)
    rho_bar = cache[2]
    active = rho_bar > 0.1
    so3_sub_updater.reset_scale()
    for _ in range(opt.angle_subiters):
        o = fea.analyze(z, Frac, None, None, None, params, cache=cache, U_rot=U_rot)
        f_eff = o["c"] / obj0
        g_eff = o["dc_domega"] / obj0
        if opt.orient_reg > 0.0:
            r_val, dr_dw = nematic_orientation_regularization(fea, U_rot, rho_bar)
            f_eff += opt.orient_reg * r_val
            g_eff = g_eff + opt.orient_reg * dr_dw
        U_rot, _ = so3_sub_updater.update(
            U_rot, f_eff, g_eff,
            active_mask=active, strict_descent=True,
        )
    return U_rot


def optimize(fea: SpinodalFEA, opt: OptOptions):
    nele = fea.nele
    opt_mode = "si" if (opt.si_schedule and opt.optimizer == "al") else opt.optimizer
    if opt_mode not in ("al", "si", "oc", "mma"):
        raise ValueError(f"Unsupported optimizer mode: {opt_mode}")
    use_so3 = bool(opt.use_so3 or opt_mode in ("oc", "mma"))

    rho0 = 0.5 * (opt.rho_min + opt.rho_max)

    # --- initial design (satisfy volume: presence*rho ~ volfrac) ---
    frac0 = opt.rho_min if not opt.optimize_density else rho0
    z = np.full(nele, min(opt.volfrac / max(frac0, 1e-9), 1.0))
    Frac = np.full(nele, frac0)
    alpha = np.zeros(nele); beta = np.zeros(nele); gamma = np.zeros(nele)
    U_rot = np.broadcast_to(np.eye(3), (nele, 3, 3)).copy() if use_so3 else None

    # --- optional: seed orientation from an unbiased ISOTROPIC initial solve ---
    if opt.init_orient_from_stress:
        p0_seed = opt.penal_steps[0] if opt.penal_steps else opt.penal
        p_seed = SpinodalParams(penal=p0_seed, beta=opt.beta0, eta=opt.eta,
                                Emin=opt.Emin)
        U0 = fea.isotropic_principal_frame(z, p_seed)
        if use_so3:
            U_rot = U0
        else:
            alpha, beta, gamma = sm.rot3_to_euler(U0)
            alpha = _wrap(alpha); beta = _wrap(beta); gamma = _wrap(gamma)
        if opt.verbose:
            print("[init] orientation seeded from isotropic principal-stress frames")

    passive_void = np.zeros(nele, dtype=bool)
    if opt.passive_void is not None:
        passive_void = np.asarray(opt.passive_void, dtype=bool).ravel()
        if passive_void.size != nele:
            raise ValueError(f"passive_void has {passive_void.size} entries, expected {nele}")
        fea.set_passive_void(passive_void)
        z[passive_void] = 0.0
    else:
        fea.set_passive_void(None)

    passive_z = np.zeros(nele, dtype=bool)
    if opt.passive_z is not None:
        passive_z = np.asarray(opt.passive_z, dtype=bool).ravel()
        if passive_z.size != nele:
            raise ValueError(f"passive_z has {passive_z.size} entries, expected {nele}")
        passive_z = passive_z & ~passive_void
        z[passive_z] = 1.0
        if opt.passive_frac_value is not None:
            Frac[passive_z] = float(np.clip(opt.passive_frac_value, opt.rho_min, opt.rho_max))

    # --- bounds & move vectors ---
    z_lower = np.zeros(nele); z_upper = np.ones(nele)
    frac_lower = np.full(nele, opt.rho_min); frac_upper = np.full(nele, opt.rho_max)
    if passive_void.any():
        z_lower[passive_void] = 0.0
        z_upper[passive_void] = 0.0
    if passive_z.any():
        z_lower[passive_z] = 1.0
        z_upper[passive_z] = 1.0
        if opt.passive_frac_value is not None:
            frac_value = float(np.clip(opt.passive_frac_value, opt.rho_min, opt.rho_max))
            frac_lower[passive_z] = frac_value
            frac_upper[passive_z] = frac_value
    mv_frac = opt.move_frac if opt.optimize_density else 0.0
    move_z = np.full(nele, opt.move_z)
    move_frac = np.full(nele, mv_frac)
    if passive_void.any():
        move_z[passive_void] = 0.0
    if passive_z.any():
        move_z[passive_z] = 0.0
        if opt.passive_frac_value is not None:
            move_frac[passive_z] = 0.0

    updater = None
    mma_solver = None
    angle_updater = None
    so3_updater = None
    so3_sub_updater = None
    move_vector = None
    angle_mv = None
    if opt_mode == "mma":
        lower = np.concatenate([z_lower, frac_lower])
        upper = np.concatenate([z_upper, frac_upper])
        move_vector = np.concatenate([move_z, move_frac])
        mma_solver = MMASolver(lower, upper, m=1, move=move_vector)
    elif opt_mode in ("al", "si"):
        updater_cls = SIGradientUpdater if opt_mode == "si" else ALGradientUpdater
        if use_so3:
            lower = np.concatenate([z_lower, frac_lower])
            upper = np.concatenate([z_upper, frac_upper])
            move_vector = np.concatenate([move_z, move_frac])
            updater = updater_cls(lower, upper, scale_dg=opt.scale_dg)
        else:
            lower = np.concatenate([z_lower, frac_lower, np.full(3 * nele, -np.pi)])
            upper = np.concatenate([z_upper, frac_upper, np.full(3 * nele, np.pi)])
            move_vector = np.concatenate([move_z, move_frac, np.full(3 * nele, opt.move_angle)])
            updater = updater_cls(lower, upper, scale_dg=opt.scale_dg)
            angle_updater = updater_cls(
                np.full(3 * nele, -np.pi), np.full(3 * nele, np.pi), scale_dg=False
            )
            angle_mv = np.full(3 * nele, opt.move_angle)
    if use_so3:
        so3_updater = RiemannianSO3Updater(move_angle=opt.move_angle, momentum=opt.orient_momentum)
        so3_sub_updater = RiemannianSO3Updater(move_angle=opt.move_angle, momentum=opt.orient_momentum)

    angle_phase_end = (int(opt.angle_phase_iter) if opt.angle_phase_iter is not None
                       else int(opt.angle_phase_frac * opt.max_iter))
    p0 = opt.penal_steps[0] if opt.penal_steps else opt.penal
    params = SpinodalParams(penal=p0, beta=opt.beta0, eta=opt.eta, Emin=opt.Emin)

    cont_k = 0
    cont_iters = 0
    cont_done = not opt.penal_steps
    beta_ramp_start = None if opt.penal_steps else opt.beta_start_iter
    z_change = np.inf
    z_quiet = 0
    g_last = np.inf

    hist = {"c": [], "vol": [], "g": [], "change": [], "beta": [], "penal": []}
    obj0 = None
    last = None
    start_it = 0

    if opt.resume and opt.checkpoint_path and os.path.exists(opt.checkpoint_path):
        ck = load_checkpoint(opt.checkpoint_path)
        start_it = int(ck["it"]) + 1
        z = np.asarray(ck["z"], dtype=float).copy()
        Frac = np.asarray(ck["Frac"], dtype=float).copy()
        alpha = np.asarray(ck["alpha"], dtype=float).copy()
        beta = np.asarray(ck["beta"], dtype=float).copy()
        gamma = np.asarray(ck["gamma"], dtype=float).copy()
        if use_so3 and ck.get("U_rot") is not None:
            U_rot = np.asarray(ck["U_rot"], dtype=float).copy()
        params.penal = float(ck["penal"])
        params.beta = float(ck["beta_proj"])
        cont_k = int(ck["cont_k"])
        cont_iters = int(ck["cont_iters"])
        cont_done = bool(ck["cont_done"])
        beta_ramp_start = ck["beta_ramp_start"]
        z_quiet = int(ck["z_quiet"])
        g_last = float(ck["g_last"])
        obj0 = ck["obj0"]
        hist = {k: list(v) for k, v in ck["hist"].items()}
        if mma_solver is not None and ck.get("mma_state") is not None:
            mma_solver.load_state_dict(ck["mma_state"])
        if updater is not None and ck.get("updater_state") is not None:
            updater.load_state_dict(ck["updater_state"])
        if angle_updater is not None and ck.get("angle_updater_state") is not None:
            angle_updater.load_state_dict(ck["angle_updater_state"])
        if so3_updater is not None and ck.get("so3_state") is not None:
            so3_updater.load_state_dict(ck["so3_state"])
        if so3_sub_updater is not None and ck.get("so3_sub_state") is not None:
            so3_sub_updater.load_state_dict(ck["so3_sub_state"])
        if opt.verbose:
            print(f"[resume] loaded checkpoint {opt.checkpoint_path} -> resuming from it {start_it}/{opt.max_iter}")

    def _save_ckpt(cur_it: int):
        if not opt.checkpoint_path:
            return
        payload = {
            "it": int(cur_it),
            "z": z, "Frac": Frac, "alpha": alpha, "beta": beta, "gamma": gamma,
            "U_rot": U_rot,
            "penal": float(params.penal), "beta_proj": float(params.beta),
            "cont_k": int(cont_k), "cont_iters": int(cont_iters),
            "cont_done": bool(cont_done), "beta_ramp_start": beta_ramp_start,
            "z_quiet": int(z_quiet), "g_last": float(g_last),
            "obj0": obj0, "hist": hist,
            "mma_state": None if mma_solver is None else mma_solver.state_dict(),
            "updater_state": None if updater is None else updater.state_dict(),
            "angle_updater_state": None if angle_updater is None else angle_updater.state_dict(),
            "so3_state": None if so3_updater is None else so3_updater.state_dict(),
            "so3_sub_state": None if so3_sub_updater is None else so3_sub_updater.state_dict(),
        }
        save_checkpoint_atomic(opt.checkpoint_path, payload)

    for it in range(start_it, opt.max_iter):
        if opt.penal_steps:
            if not cont_done and (
                    cont_iters >= opt.penal_iters[cont_k]
                    or (opt.cont_tol > 0 and z_quiet >= 5 and g_last < 1e-2)):
                cont_k += 1
                cont_iters = 0
                z_quiet = 0
                if cont_k >= len(opt.penal_steps):
                    cont_done = True
                    beta_ramp_start = it
                    if opt.verbose:
                        print(f"  [cont] p-continuation done at it {it}; beta ramp begins")
                else:
                    if opt.rescale_on_cont:
                        if updater is not None:
                            updater.reset_scale()
                        if mma_solver is not None:
                            mma_solver.reset_asymptotes()
                        if so3_updater is not None:
                            so3_updater.reset_scale()
                    if opt.verbose:
                        print(f"  [cont] step {cont_k} (p={opt.penal_steps[cont_k]}) at it {it}")
            params.penal = opt.penal_steps[min(cont_k, len(opt.penal_steps) - 1)]
        # Heaviside continuation (additive per paper if beta_add>0, else multiplicative)
        if (beta_ramp_start is not None and it > beta_ramp_start
                and (it - beta_ramp_start) % opt.beta_period == 0):
            if opt.beta_add > 0:
                params.beta = min(params.beta + opt.beta_add, opt.beta_max)
            else:
                params.beta = min(params.beta * opt.beta_growth, opt.beta_max)

        # dedicated orientation optimization (z, Frac frozen)
        if (opt.angle_subiters > 0 and opt.move_angle > 0
                and it > 0 and it % opt.angle_period == 0
                and it < angle_phase_end and obj0 is not None):
            if use_so3:
                U_rot = _angle_subiterations_so3(
                    fea, z, Frac, U_rot, params, so3_sub_updater, obj0, opt
                )
            else:
                alpha, beta, gamma = _angle_subiterations(
                    fea, (z, Frac, alpha, beta, gamma), params, angle_updater,
                    angle_mv, obj0, opt
                )

        if use_so3:
            out = fea.analyze(z, Frac, None, None, None, params, U_rot=U_rot)
        else:
            out = fea.analyze(z, Frac, alpha, beta, gamma, params)
        c, vol = out["c"], out["vol"]
        if obj0 is None:
            obj0 = max(abs(c), 1e-12)

        g = vol - opt.volfrac
        g_last = g
        z_old, frac_old = z.copy(), Frac.copy()

        def _so3_step_obj_grad():
            f_eff = c / obj0
            g_eff = out["dc_domega"] / obj0
            if opt.orient_reg > 0.0:
                r_val, dr_dw = nematic_orientation_regularization(fea, U_rot, out["rho_bar"])
                f_eff += opt.orient_reg * r_val
                g_eff = g_eff + opt.orient_reg * dr_dw
            return f_eff, g_eff

        if opt_mode == "oc":
            z, Frac = _oc_volume_step(
                fea, z, Frac, out["dc_dz"], out["dc_dFrac"],
                out["dvol_dz"], out["dvol_dFrac"], params, opt, passive_z,
                passive_void=passive_void,
            )
            f_ori, g_ori = _so3_step_obj_grad()
            U_rot, ang_chg = so3_updater.update(
                U_rot, f_ori, g_ori,
                active_mask=(out["rho_bar"] > 0.1), strict_descent=False,
            )
            z_change = float(np.max(np.abs(z - z_old)))
            change = float(
                (np.mean(np.abs(z - z_old)) + np.mean(np.abs(Frac - frac_old)) + ang_chg) / 3.0
            )
        elif opt_mode == "mma":
            # Scale objective to O(10) and constraint g_rel = (vol - V*)/V* to O(1)
            # so MMA's default raa0=1e-5 and c_i=1000 stay well-conditioned at all mesh sizes.
            f0_scale = 10.0 / obj0
            f0_val = c * f0_scale
            df0 = np.concatenate([out["dc_dz"], out["dc_dFrac"]]) * f0_scale
            v_scale = 1.0 / max(opt.volfrac, 1e-6)
            fval = np.array([g * v_scale])
            dfdx = np.concatenate([out["dvol_dz"], out["dvol_dFrac"]])[None, :] * v_scale
            x_old = np.concatenate([z, Frac])
            x_new = mma_solver.update(x_old, f0_val, df0, fval, dfdx)
            z = x_new[:nele]
            Frac = x_new[nele:2 * nele]
            f_ori, g_ori = _so3_step_obj_grad()
            U_rot, ang_chg = so3_updater.update(
                U_rot, f_ori, g_ori,
                active_mask=(out["rho_bar"] > 0.1), strict_descent=False,
            )
            z_change = float(np.max(np.abs(z - z_old)))
            change = float(
                (np.mean(np.abs(z - z_old)) + np.mean(np.abs(Frac - frac_old)) + ang_chg) / 3.0
            )
        elif use_so3:
            df = np.concatenate([out["dc_dz"], out["dc_dFrac"]]) / obj0
            dg = np.concatenate([out["dvol_dz"], out["dvol_dFrac"]])
            x_old = np.concatenate([z, Frac])
            x_new = updater.update(x_old, c / obj0, df, g, dg, it, move_vector)
            z = x_new[:nele]
            Frac = x_new[nele:2 * nele]
            f_ori, g_ori = _so3_step_obj_grad()
            U_rot, ang_chg = so3_updater.update(
                U_rot, f_ori, g_ori,
                active_mask=(out["rho_bar"] > 0.1), strict_descent=False,
            )
            z_change = float(np.max(np.abs(z - z_old)))
            change = float((np.mean(np.abs(x_new - x_old)) * 2.0 + ang_chg) / 3.0)
        else:
            df = np.concatenate([out["dc_dz"], out["dc_dFrac"],
                                 out["dc_da"], out["dc_db"], out["dc_dg"]]) / obj0
            dg = np.concatenate([out["dvol_dz"], out["dvol_dFrac"], np.zeros(3 * nele)])
            x_old = np.concatenate([z, Frac, alpha, beta, gamma])
            x_new = updater.update(x_old, c / obj0, df, g, dg, it, move_vector)
            z = x_new[:nele]
            Frac = x_new[nele:2 * nele]
            alpha = _wrap(x_new[2 * nele:3 * nele])
            beta = _wrap(x_new[3 * nele:4 * nele])
            gamma = _wrap(x_new[4 * nele:5 * nele])
            z_change = float(np.max(np.abs(z - z_old)))
            change = float(np.mean(np.abs(x_new - x_old)))

        z_quiet = z_quiet + 1 if z_change < opt.cont_tol else 0
        cont_iters += 1

        hist["c"].append(c); hist["vol"].append(vol); hist["g"].append(g)
        hist["change"].append(change); hist["beta"].append(params.beta)
        hist["penal"].append(params.penal)
        last = out

        if opt.verbose and (it % opt.log_every == 0 or it == opt.max_iter - 1):
            print(f"it {it:4d} | c={c:.4e} | c/c0={c/obj0:.4f} | vol={vol:.4f} "
                  f"| g={g:+.2e} | p={params.penal:.1f} | beta={params.beta:.2f} | chg={change:.2e}")

        if opt.checkpoint_path and opt.checkpoint_every > 0 and ((it + 1) % opt.checkpoint_every == 0):
            _save_ckpt(it)

        if (change < opt.tol and params.beta >= opt.beta_max - 1e-9
                and g < 1e-3):
            if opt.verbose:
                print(f"Converged at it {it} (change {change:.2e}, beta={params.beta:.1f}).")
            _save_ckpt(it)
            break
    else:
        if opt.checkpoint_path and opt.max_iter > start_it:
            _save_ckpt(opt.max_iter - 1)

    # Re-evaluate at the final updated design so returned fields match (z, Frac, orientation)
    if use_so3:
        last = fea.analyze(z, Frac, None, None, None, params, U_rot=U_rot)
    else:
        last = fea.analyze(z, Frac, alpha, beta, gamma, params)

    if use_so3:
        alpha, beta, gamma = sm.rot3_to_euler(U_rot)

    res = dict(z=z, Frac=Frac, alpha=alpha, beta=beta, gamma=gamma,
               c=last["c"], vol=last["vol"], rho_bar=last["rho_bar"],
               E_simp=last["E_simp"], V=last["V"], history=hist, params=params)
    if use_so3:
        res["U_rot"] = U_rot
    return res
