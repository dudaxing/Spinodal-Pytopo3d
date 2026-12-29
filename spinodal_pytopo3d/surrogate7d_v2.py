"""
Symmetry-decomposed local-frame residual 7D spinodoid surrogate (v2) and
uncertainty-aware multi-model ensemble for robust multiscale topology
optimization.

Key improvements over the v1 global-frame Cholesky MLP:
  1. Exact Bond-matrix factorization:
         C_glob(rho, theta, U) = N(U)^T C_loc(rho, theta, U) N(U)
     where C_loc is a strictly-SPD 9-parameter orthotropic tensor built via
     Cholesky log-diagonal parameterization and exact S3 Reynolds averaging.
  2. Exact 576-element symmetry group O_lab x O_mat (`symmetry_mode="cubic_residual"`):
     * Material octahedral invariance O_mat (24 proper signed permutations)
       holds to machine precision (~1e-15).
     * Lab cubic-lattice equivariance O_lab (24 proper cubic grid rotations)
       holds to machine precision (~1e-15) because orientation enters C_loc
       exclusively through smooth degree-4/6 cubic harmonics (p4, p6, q4) of
       the local cone axes u_k = U[:, k].
     * Setting `symmetry_mode="equivariant"` zeroes the orientation residual
       branch, giving exact continuous SO(3) equivariance (~1e-15) trained
       directly on rotated-RVE homogenization labels.
  3. Compliance-aware hybrid training loss combining relative stiffness error
     ||C_pred - C||_F^2 and relative compliance error ||C_pred^{-1} - C^{-1}||_F^2
     (with exact closed-form dS = -S dC S backpropagation), plus stronger L2
     regularization on the residual branch so finite-RVE noise is never fit.
  4. Exact analytic 7D forward-mode derivatives dC/d(rho, theta1..3, omega_x..z)
     and memory-lean `contract_grad` / `contract_grad_gpu` (CuPy FP64 parity <1e-13).
  5. `EnsembleSurrogate7D`: K-member ensemble with optional smooth lower
     confidence bound (LCB) stiffness conservatism `lcb_kappa >= 0` to eliminate
     adversarial surrogate exploitation during MMA + SO(3) optimization.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from . import spinodal_material as sm

N_BASE = 4           # rho, theta1, theta2, theta3
N_ORI_CUBIC = 9      # p4(3), p6(3), q4_pair(3)
N_RES_CUBIC = N_BASE + N_ORI_CUBIC  # 13
N_OUT_ORTH = 9       # 3 log-diag + 3 off-diag of 3x3 normal L, + 3 log-shear
N_DIR = 7            # d/drho, d/dtheta1..3 (per deg), d/domega_x,y,z (per rad)

_PAIR_TO_SHEAR = {
    frozenset((1, 2)): 0,  # yz -> Voigt 3
    frozenset((0, 2)): 1,  # xz -> Voigt 4
    frozenset((0, 1)): 2,  # xy -> Voigt 5
}
_SHEAR_PAIRS = ((1, 2), (0, 2), (0, 1))
_S3_PERMS: List[Tuple[int, int, int]] = list(itertools.permutations((0, 1, 2)))

# Voigt 6x6 permutation tables and feature-column permutation tables for S3
_S3_VOIGT_SIGMA: List[np.ndarray] = []
_S3_VOIGT_INV: List[np.ndarray] = []
_S3_BASE_PERM: List[np.ndarray] = []
_S3_RES_PERM: List[np.ndarray] = []
for _p in _S3_PERMS:
    _sh = [
        _PAIR_TO_SHEAR[frozenset((_p[1], _p[2]))],
        _PAIR_TO_SHEAR[frozenset((_p[0], _p[2]))],
        _PAIR_TO_SHEAR[frozenset((_p[0], _p[1]))],
    ]
    _sig = np.array([_p[0], _p[1], _p[2], 3 + _sh[0], 3 + _sh[1], 3 + _sh[2]], dtype=np.int32)
    _inv = np.empty(6, dtype=np.int32)
    _inv[_sig] = np.arange(6, dtype=np.int32)
    _S3_VOIGT_SIGMA.append(_sig)
    _S3_VOIGT_INV.append(_inv)
    _S3_BASE_PERM.append(np.array([0, 1 + _p[0], 1 + _p[1], 1 + _p[2]], dtype=np.int64))
    _S3_RES_PERM.append(np.array(
        [0, 1 + _p[0], 1 + _p[1], 1 + _p[2],
         4 + _p[0], 4 + _p[1], 4 + _p[2],
         7 + _p[0], 7 + _p[1], 7 + _p[2],
         10 + _sh[0], 10 + _sh[1], 10 + _sh[2]],
        dtype=np.int64,
    ))

# Normalization constants for cubic invariants
_P4_SHIFT, _P4_SCALE = 0.6, 0.25
_P6_SHIFT, _P6_SCALE = 0.015, 0.015
_Q4_SHIFT, _Q4_SCALE = 0.16, 0.12
_CLIP_LO, _CLIP_HI = -12.0, 6.0


def _cross_axis_cpu(c: int, u: np.ndarray) -> np.ndarray:
    out = np.zeros_like(u)
    if c == 0:
        out[:, 1] = -u[:, 2]; out[:, 2] = u[:, 1]
    elif c == 1:
        out[:, 0] = u[:, 2]; out[:, 2] = -u[:, 0]
    else:
        out[:, 0] = -u[:, 1]; out[:, 1] = u[:, 0]
    return out


def cubic_features_7d(
    rho: np.ndarray,
    thetas: np.ndarray,
    U: np.ndarray,
    need_ori: bool = True,
    need_tangent: bool = False,
):
    """Build base 4D features `(n, 4)` and optional O_lab-invariant cubic features
    `(n, 13)` plus exact 7D tangents `(n, 7, dim)` w.r.t. `(rho, theta1..3, omega_x..z)`."""
    rho = np.asarray(rho, dtype=np.float64).ravel()
    th = np.asarray(thetas, dtype=np.float64).reshape(-1, 3)
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3, 3)
    n = rho.size

    Fb = np.empty((n, N_BASE), dtype=np.float64)
    Fb[:, 0] = (rho - 0.5) / 0.2
    Fb[:, 1:4] = (th - 45.0) / 45.0

    Tb = None
    if need_tangent:
        Tb = np.zeros((n, N_DIR, N_BASE), dtype=np.float64)
        Tb[:, 0, 0] = 1.0 / 0.2
        for k in range(3):
            Tb[:, 1 + k, 1 + k] = 1.0 / 45.0

    if not need_ori:
        return Fb, Tb, None, None

    Fr = np.empty((n, N_RES_CUBIC), dtype=np.float64)
    Fr[:, :4] = Fb
    for k in range(3):
        u = U[:, :, k]
        u2 = u * u
        p4 = np.sum(u2 * u2, axis=1)
        p6 = u2[:, 0] * u2[:, 1] * u2[:, 2]
        Fr[:, 4 + k] = (p4 - _P4_SHIFT) / _P4_SCALE
        Fr[:, 7 + k] = (p6 - _P6_SHIFT) / _P6_SCALE
    for m, (a, b) in enumerate(_SHEAR_PAIRS):
        ua2 = U[:, :, a] ** 2
        ub2 = U[:, :, b] ** 2
        q4 = np.sum(ua2 * ub2, axis=1)
        Fr[:, 10 + m] = (q4 - _Q4_SHIFT) / _Q4_SCALE

    if not need_tangent:
        return Fb, None, Fr, None

    Tr = np.zeros((n, N_DIR, N_RES_CUBIC), dtype=np.float64)
    Tr[:, :, :4] = Tb
    for k in range(3):
        u = U[:, :, k]
        u2 = u * u
        u3 = u2 * u
        for c in range(3):
            du = _cross_axis_cpu(c, u)
            dp4 = 4.0 * np.sum(u3 * du, axis=1)
            dp6 = 2.0 * (
                u[:, 0] * du[:, 0] * u2[:, 1] * u2[:, 2]
                + u[:, 1] * du[:, 1] * u2[:, 0] * u2[:, 2]
                + u[:, 2] * du[:, 2] * u2[:, 0] * u2[:, 1]
            )
            Tr[:, 4 + c, 4 + k] = dp4 / _P4_SCALE
            Tr[:, 4 + c, 7 + k] = dp6 / _P6_SCALE
    for m, (a, b) in enumerate(_SHEAR_PAIRS):
        ua, ub = U[:, :, a], U[:, :, b]
        ua2, ub2 = ua * ua, ub * ub
        for c in range(3):
            dua = _cross_axis_cpu(c, ua)
            dub = _cross_axis_cpu(c, ub)
            dq4 = 2.0 * np.sum(ua * dua * ub2 + ua2 * ub * dub, axis=1)
            Tr[:, 4 + c, 10 + m] = dq4 / _Q4_SCALE
    return Fb, Tb, Fr, Tr


def _cubic_features_7d_gpu(rho_g, th_g, U_g, need_ori: bool = True, need_tangent: bool = False):
    import cupy as cp
    n = int(rho_g.size)
    Fb = cp.empty((n, N_BASE), dtype=cp.float64)
    Fb[:, 0] = (rho_g - 0.5) / 0.2
    Fb[:, 1:4] = (th_g - 45.0) / 45.0

    Tb = None
    if need_tangent:
        Tb = cp.zeros((n, N_DIR, N_BASE), dtype=cp.float64)
        Tb[:, 0, 0] = 1.0 / 0.2
        for k in range(3):
            Tb[:, 1 + k, 1 + k] = 1.0 / 45.0

    if not need_ori:
        return Fb, Tb, None, None

    Fr = cp.empty((n, N_RES_CUBIC), dtype=cp.float64)
    Fr[:, :4] = Fb
    for k in range(3):
        u = U_g[:, :, k]
        u2 = u * u
        p4 = cp.sum(u2 * u2, axis=1)
        p6 = u2[:, 0] * u2[:, 1] * u2[:, 2]
        Fr[:, 4 + k] = (p4 - _P4_SHIFT) / _P4_SCALE
        Fr[:, 7 + k] = (p6 - _P6_SHIFT) / _P6_SCALE
    for m, (a, b) in enumerate(_SHEAR_PAIRS):
        ua2 = U_g[:, :, a] ** 2
        ub2 = U_g[:, :, b] ** 2
        q4 = cp.sum(ua2 * ub2, axis=1)
        Fr[:, 10 + m] = (q4 - _Q4_SHIFT) / _Q4_SCALE

    if not need_tangent:
        return Fb, None, Fr, None

    def _cross_gpu(c: int, u):
        z = cp.zeros(n, dtype=cp.float64)
        if c == 0:
            return cp.stack([z, -u[:, 2], u[:, 1]], axis=1)
        if c == 1:
            return cp.stack([u[:, 2], z, -u[:, 0]], axis=1)
        return cp.stack([-u[:, 1], u[:, 0], z], axis=1)

    Tr = cp.zeros((n, N_DIR, N_RES_CUBIC), dtype=cp.float64)
    Tr[:, :, :4] = Tb
    for k in range(3):
        u = U_g[:, :, k]
        u2 = u * u
        u3 = u2 * u
        for c in range(3):
            du = _cross_gpu(c, u)
            dp4 = 4.0 * cp.sum(u3 * du, axis=1)
            dp6 = 2.0 * (
                u[:, 0] * du[:, 0] * u2[:, 1] * u2[:, 2]
                + u[:, 1] * du[:, 1] * u2[:, 0] * u2[:, 2]
                + u[:, 2] * du[:, 2] * u2[:, 0] * u2[:, 1]
            )
            Tr[:, 4 + c, 4 + k] = dp4 / _P4_SCALE
            Tr[:, 4 + c, 7 + k] = dp6 / _P6_SCALE
    for m, (a, b) in enumerate(_SHEAR_PAIRS):
        ua, ub = U_g[:, :, a], U_g[:, :, b]
        ua2, ub2 = ua * ua, ub * ub
        for c in range(3):
            dua = _cross_gpu(c, ua)
            dub = _cross_gpu(c, ub)
            dq4 = 2.0 * cp.sum(ua * dua * ub2 + ua2 * ub * dub, axis=1)
            Tr[:, 4 + c, 10 + m] = dq4 / _Q4_SCALE
    return Fb, Tb, Fr, Tr


def _voigt_gpu(U_g):
    import cupy as cp
    u00, u01, u02 = U_g[:, 0, 0], U_g[:, 0, 1], U_g[:, 0, 2]
    u10, u11, u12 = U_g[:, 1, 0], U_g[:, 1, 1], U_g[:, 1, 2]
    u20, u21, u22 = U_g[:, 2, 0], U_g[:, 2, 1], U_g[:, 2, 2]
    N = cp.empty((int(U_g.shape[0]), 6, 6), dtype=cp.float64)
    N[:, 0, 0] = u00 * u00; N[:, 0, 1] = u01 * u01; N[:, 0, 2] = u02 * u02
    N[:, 0, 3] = u01 * u02; N[:, 0, 4] = u02 * u00; N[:, 0, 5] = u00 * u01
    N[:, 1, 0] = u10 * u10; N[:, 1, 1] = u11 * u11; N[:, 1, 2] = u12 * u12
    N[:, 1, 3] = u11 * u12; N[:, 1, 4] = u12 * u10; N[:, 1, 5] = u10 * u11
    N[:, 2, 0] = u20 * u20; N[:, 2, 1] = u21 * u21; N[:, 2, 2] = u22 * u22
    N[:, 2, 3] = u21 * u22; N[:, 2, 4] = u22 * u20; N[:, 2, 5] = u20 * u21
    N[:, 3, 0] = 2 * u10 * u20; N[:, 3, 1] = 2 * u11 * u21; N[:, 3, 2] = 2 * u12 * u22
    N[:, 3, 3] = u12 * u21 + u11 * u22; N[:, 3, 4] = u22 * u10 + u20 * u12; N[:, 3, 5] = u20 * u11 + u21 * u10
    N[:, 4, 0] = 2 * u20 * u00; N[:, 4, 1] = 2 * u21 * u01; N[:, 4, 2] = 2 * u22 * u02
    N[:, 4, 3] = u21 * u02 + u22 * u01; N[:, 4, 4] = u20 * u02 + u22 * u00; N[:, 4, 5] = u20 * u01 + u21 * u00
    N[:, 5, 0] = 2 * u00 * u10; N[:, 5, 1] = 2 * u01 * u11; N[:, 5, 2] = 2 * u02 * u12
    N[:, 5, 3] = u01 * u12 + u02 * u11; N[:, 5, 4] = u00 * u12 + u02 * u10; N[:, 5, 5] = u00 * u11 + u01 * u10
    return N


def _voigt_deriv_gpu(U_g, dU_g):
    import cupy as cp
    u00, u01, u02 = U_g[:, 0, 0], U_g[:, 0, 1], U_g[:, 0, 2]
    u10, u11, u12 = U_g[:, 1, 0], U_g[:, 1, 1], U_g[:, 1, 2]
    u20, u21, u22 = U_g[:, 2, 0], U_g[:, 2, 1], U_g[:, 2, 2]
    d00, d01, d02 = dU_g[:, 0, 0], dU_g[:, 0, 1], dU_g[:, 0, 2]
    d10, d11, d12 = dU_g[:, 1, 0], dU_g[:, 1, 1], dU_g[:, 1, 2]
    d20, d21, d22 = dU_g[:, 2, 0], dU_g[:, 2, 1], dU_g[:, 2, 2]
    R = cp.empty((int(U_g.shape[0]), 6, 6), dtype=cp.float64)
    R[:, 0, 0] = 2 * u00 * d00; R[:, 0, 1] = 2 * u01 * d01; R[:, 0, 2] = 2 * u02 * d02
    R[:, 0, 3] = u01 * d02 + u02 * d01; R[:, 0, 4] = u02 * d00 + u00 * d02; R[:, 0, 5] = u01 * d00 + u00 * d01
    R[:, 1, 0] = 2 * u10 * d10; R[:, 1, 1] = 2 * u11 * d11; R[:, 1, 2] = 2 * u12 * d12
    R[:, 1, 3] = u11 * d12 + d11 * u12; R[:, 1, 4] = u12 * d10 + d12 * u10; R[:, 1, 5] = u10 * d11 + d10 * u11
    R[:, 2, 0] = 2 * u20 * d20; R[:, 2, 1] = 2 * u21 * d21; R[:, 2, 2] = 2 * u22 * d22
    R[:, 2, 3] = u21 * d22 + d21 * u22; R[:, 2, 4] = u22 * d20 + d22 * u20; R[:, 2, 5] = u20 * d21 + d20 * u21
    R[:, 3, 0] = 2 * (u10 * d20 + d10 * u20)
    R[:, 3, 1] = 2 * (u11 * d21 + d11 * u21)
    R[:, 3, 2] = 2 * (u12 * d22 + d12 * u22)
    R[:, 3, 3] = u12 * d21 + d12 * u21 + u11 * d22 + d11 * u22
    R[:, 3, 4] = u22 * d10 + d22 * u10 + u20 * d12 + d20 * u12
    R[:, 3, 5] = u20 * d11 + d20 * u11 + u21 * d10 + d21 * u10
    R[:, 4, 0] = 2 * (u20 * d00 + d20 * u00)
    R[:, 4, 1] = 2 * (u21 * d01 + d21 * u01)
    R[:, 4, 2] = 2 * (u22 * d02 + d22 * u02)
    R[:, 4, 3] = u21 * d02 + d21 * u02 + u22 * d01 + d22 * u01
    R[:, 4, 4] = u20 * d02 + d20 * u02 + u22 * d00 + d22 * u00
    R[:, 4, 5] = u20 * d01 + d20 * u01 + u21 * d00 + d21 * u00
    R[:, 5, 0] = 2 * (u00 * d10 + d00 * u10)
    R[:, 5, 1] = 2 * (u01 * d11 + d01 * u11)
    R[:, 5, 2] = 2 * (u02 * d12 + d02 * u12)
    R[:, 5, 3] = u01 * d12 + d01 * u12 + u02 * d11 + d02 * u11
    R[:, 5, 4] = u00 * d12 + d00 * u12 + u02 * d10 + d02 * u10
    R[:, 5, 5] = u00 * d11 + d00 * u11 + u01 * d10 + d01 * u10
    return R


def _rotation_voigt_from_U_gpu(U_g, need_deriv: bool = False):
    import cupy as cp
    Ut = cp.ascontiguousarray(U_g.transpose(0, 2, 1))
    N = _voigt_gpu(Ut)
    if not need_deriv:
        return N, None
    n = int(U_g.shape[0])
    dU_x = cp.zeros((n, 3, 3), dtype=cp.float64)
    dU_x[:, 1, :] = -U_g[:, 2, :]; dU_x[:, 2, :] = U_g[:, 1, :]
    dU_y = cp.zeros((n, 3, 3), dtype=cp.float64)
    dU_y[:, 0, :] = U_g[:, 2, :]; dU_y[:, 2, :] = -U_g[:, 0, :]
    dU_z = cp.zeros((n, 3, 3), dtype=cp.float64)
    dU_z[:, 0, :] = -U_g[:, 1, :]; dU_z[:, 1, :] = U_g[:, 0, :]
    dN_x = _voigt_deriv_gpu(Ut, dU_x.transpose(0, 2, 1))
    dN_y = _voigt_deriv_gpu(Ut, dU_y.transpose(0, 2, 1))
    dN_z = _voigt_deriv_gpu(Ut, dU_z.transpose(0, 2, 1))
    return N, (dN_x, dN_y, dN_z)


def _unpack_orth_spd(Y: np.ndarray, scale: float, dY: Optional[np.ndarray] = None):
    """Map Y:(n, 9) -> strictly-SPD orthotropic C:(n, 6, 6) and optional dC:(n, nd, 6, 6)."""
    n = Y.shape[0]
    yd = Y[:, 0:3]
    ed = np.exp(np.clip(yd, _CLIP_LO, _CLIP_HI))
    md = ((yd > _CLIP_LO) & (yd < _CLIP_HI)).astype(np.float64)
    ys = Y[:, 6:9]
    es = np.exp(np.clip(ys, _CLIP_LO, _CLIP_HI))
    ms = ((ys > _CLIP_LO) & (ys < _CLIP_HI)).astype(np.float64)

    L = np.zeros((n, 3, 3), dtype=np.float64)
    L[:, 0, 0] = ed[:, 0]; L[:, 1, 1] = ed[:, 1]; L[:, 2, 2] = ed[:, 2]
    L[:, 1, 0] = Y[:, 3]; L[:, 2, 0] = Y[:, 4]; L[:, 2, 1] = Y[:, 5]

    C = np.zeros((n, 6, 6), dtype=np.float64)
    C[:, :3, :3] = scale * (L @ L.transpose(0, 2, 1))
    C[:, 3, 3] = scale * es[:, 0]
    C[:, 4, 4] = scale * es[:, 1]
    C[:, 5, 5] = scale * es[:, 2]
    if dY is None:
        return C, (L, ed, md, es, ms)

    nd = dY.shape[1]
    dL = np.zeros((n, nd, 3, 3), dtype=np.float64)
    dL[:, :, 0, 0] = dY[:, :, 0] * (ed[:, 0] * md[:, 0])[:, None]
    dL[:, :, 1, 1] = dY[:, :, 1] * (ed[:, 1] * md[:, 1])[:, None]
    dL[:, :, 2, 2] = dY[:, :, 2] * (ed[:, 2] * md[:, 2])[:, None]
    dL[:, :, 1, 0] = dY[:, :, 3]
    dL[:, :, 2, 0] = dY[:, :, 4]
    dL[:, :, 2, 1] = dY[:, :, 5]
    X = dL @ L.transpose(0, 2, 1)[:, None, :, :]
    dC = np.zeros((n, nd, 6, 6), dtype=np.float64)
    dC[:, :, :3, :3] = scale * (X + X.transpose(0, 1, 3, 2))
    dC[:, :, 3, 3] = scale * dY[:, :, 6] * (es[:, 0] * ms[:, 0])[:, None]
    dC[:, :, 4, 4] = scale * dY[:, :, 7] * (es[:, 1] * ms[:, 1])[:, None]
    dC[:, :, 5, 5] = scale * dY[:, :, 8] * (es[:, 2] * ms[:, 2])[:, None]
    return C, dC


def _unpack_orth_spd_gpu(Y_g, scale: float, dY_g=None):
    import cupy as cp
    n = int(Y_g.shape[0])
    yd = Y_g[:, 0:3]
    ed = cp.exp(cp.clip(yd, _CLIP_LO, _CLIP_HI))
    md = ((yd > _CLIP_LO) & (yd < _CLIP_HI)).astype(cp.float64)
    ys = Y_g[:, 6:9]
    es = cp.exp(cp.clip(ys, _CLIP_LO, _CLIP_HI))
    ms = ((ys > _CLIP_LO) & (ys < _CLIP_HI)).astype(cp.float64)

    L = cp.zeros((n, 3, 3), dtype=cp.float64)
    L[:, 0, 0] = ed[:, 0]; L[:, 1, 1] = ed[:, 1]; L[:, 2, 2] = ed[:, 2]
    L[:, 1, 0] = Y_g[:, 3]; L[:, 2, 0] = Y_g[:, 4]; L[:, 2, 1] = Y_g[:, 5]

    C = cp.zeros((n, 6, 6), dtype=cp.float64)
    C[:, :3, :3] = scale * (L @ L.transpose(0, 2, 1))
    C[:, 3, 3] = scale * es[:, 0]
    C[:, 4, 4] = scale * es[:, 1]
    C[:, 5, 5] = scale * es[:, 2]
    if dY_g is None:
        return C, (L, ed, md, es, ms)

    nd = int(dY_g.shape[1])
    dL = cp.zeros((n, nd, 3, 3), dtype=cp.float64)
    dL[:, :, 0, 0] = dY_g[:, :, 0] * (ed[:, 0] * md[:, 0])[:, None]
    dL[:, :, 1, 1] = dY_g[:, :, 1] * (ed[:, 1] * md[:, 1])[:, None]
    dL[:, :, 2, 2] = dY_g[:, :, 2] * (ed[:, 2] * md[:, 2])[:, None]
    dL[:, :, 1, 0] = dY_g[:, :, 3]
    dL[:, :, 2, 0] = dY_g[:, :, 4]
    dL[:, :, 2, 1] = dY_g[:, :, 5]
    X = dL @ L.transpose(0, 2, 1)[:, None, :, :]
    dC = cp.zeros((n, nd, 6, 6), dtype=cp.float64)
    dC[:, :, :3, :3] = scale * (X + X.transpose(0, 1, 3, 2))
    dC[:, :, 3, 3] = scale * dY_g[:, :, 6] * (es[:, 0] * ms[:, 0])[:, None]
    dC[:, :, 4, 4] = scale * dY_g[:, :, 7] * (es[:, 1] * ms[:, 1])[:, None]
    dC[:, :, 5, 5] = scale * dY_g[:, :, 8] * (es[:, 2] * ms[:, 2])[:, None]
    return C, dC


def _inv_orth_spd(C: np.ndarray) -> np.ndarray:
    """Fast exact inverse of a batch of block-orthotropic SPD 6x6 matrices."""
    S = np.zeros_like(C)
    S[:, :3, :3] = np.linalg.inv(C[:, :3, :3])
    S[:, 3, 3] = 1.0 / C[:, 3, 3]
    S[:, 4, 4] = 1.0 / C[:, 4, 4]
    S[:, 5, 5] = 1.0 / C[:, 5, 5]
    return S


def _inv_orth_spd_gpu(C_g):
    import cupy as cp
    S = cp.zeros_like(C_g)
    S[:, :3, :3] = cp.linalg.inv(C_g[:, :3, :3])
    S[:, 3, 3] = 1.0 / C_g[:, 3, 3]
    S[:, 4, 4] = 1.0 / C_g[:, 4, 4]
    S[:, 5, 5] = 1.0 / C_g[:, 5, 5]
    return S


def _rel_frob(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.linalg.norm(A - B, axis=(-2, -1)) / np.maximum(np.linalg.norm(B, axis=(-2, -1)), 1e-15)


class LocalResidualSurrogate7D:
    """Symmetry-decomposed local-frame residual 7D surrogate:

        C_glob(rho, theta, U) = N(U)^T C_loc(rho, theta, U) N(U)

    with strictly-SPD orthotropic local Cholesky head + exact S3 Reynolds
    averaging + optional O_lab-invariant cubic orientation residual branch.
    """

    arch = "local_residual_v2"

    def __init__(
        self,
        hidden: Tuple[int, int] = (64, 64),
        res_hidden: Tuple[int, int] = (32, 32),
        symmetry_mode: str = "cubic_residual",
        seed: int = 0,
    ):
        if symmetry_mode not in ("cubic_residual", "equivariant"):
            raise ValueError(f"Unsupported symmetry_mode '{symmetry_mode}'")
        self.h1, self.h2 = int(hidden[0]), int(hidden[1])
        self.r1, self.r2 = int(res_hidden[0]), int(res_hidden[1])
        self.symmetry_mode = str(symmetry_mode)
        self.seed = int(seed)
        self.scale = 0.1
        self.meta: Dict = {"arch": self.arch, "symmetry_mode": self.symmetry_mode}

        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / N_BASE), (N_BASE, self.h1))
        self.b1 = np.zeros(self.h1, dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / self.h1), (self.h1, self.h2))
        self.b2 = np.zeros(self.h2, dtype=np.float64)
        self.W3 = rng.normal(0.0, 0.05 * np.sqrt(1.0 / self.h2), (self.h2, N_OUT_ORTH))
        self.b3 = np.zeros(N_OUT_ORTH, dtype=np.float64)
        self.b3[0:3] = np.log(0.5)
        self.b3[6:9] = np.log(0.25)

        if self.has_residual:
            self.RW1 = rng.normal(0.0, np.sqrt(1.0 / N_RES_CUBIC), (N_RES_CUBIC, self.r1))
            self.Rb1 = np.zeros(self.r1, dtype=np.float64)
            self.RW2 = rng.normal(0.0, np.sqrt(1.0 / self.r1), (self.r1, self.r2))
            self.Rb2 = np.zeros(self.r2, dtype=np.float64)
            self.RW3 = rng.normal(0.0, 1e-3 * np.sqrt(1.0 / self.r2), (self.r2, N_OUT_ORTH))
            self.Rb3 = np.zeros(N_OUT_ORTH, dtype=np.float64)
        else:
            self.RW1 = np.zeros((0, 0), dtype=np.float64)
            self.Rb1 = np.zeros(0, dtype=np.float64)
            self.RW2 = np.zeros((0, 0), dtype=np.float64)
            self.Rb2 = np.zeros(0, dtype=np.float64)
            self.RW3 = np.zeros((0, 0), dtype=np.float64)
            self.Rb3 = np.zeros(0, dtype=np.float64)

    @property
    def has_residual(self) -> bool:
        return self.symmetry_mode == "cubic_residual"

    # ------------------------------------------------------------ parameters
    def _pack(self) -> np.ndarray:
        parts = [self.W1.ravel(), self.b1, self.W2.ravel(), self.b2, self.W3.ravel(), self.b3]
        if self.has_residual:
            parts += [self.RW1.ravel(), self.Rb1, self.RW2.ravel(), self.Rb2, self.RW3.ravel(), self.Rb3]
        return np.concatenate(parts)

    def _unpack(self, w: np.ndarray):
        h1, h2 = self.h1, self.h2
        p = 0
        self.W1 = w[p:p + N_BASE * h1].reshape(N_BASE, h1); p += N_BASE * h1
        self.b1 = w[p:p + h1]; p += h1
        self.W2 = w[p:p + h1 * h2].reshape(h1, h2); p += h1 * h2
        self.b2 = w[p:p + h2]; p += h2
        self.W3 = w[p:p + h2 * N_OUT_ORTH].reshape(h2, N_OUT_ORTH); p += h2 * N_OUT_ORTH
        self.b3 = w[p:p + N_OUT_ORTH]; p += N_OUT_ORTH
        if self.has_residual:
            r1, r2 = self.r1, self.r2
            self.RW1 = w[p:p + N_RES_CUBIC * r1].reshape(N_RES_CUBIC, r1); p += N_RES_CUBIC * r1
            self.Rb1 = w[p:p + r1]; p += r1
            self.RW2 = w[p:p + r1 * r2].reshape(r1, r2); p += r1 * r2
            self.Rb2 = w[p:p + r2]; p += r2
            self.RW3 = w[p:p + r2 * N_OUT_ORTH].reshape(r2, N_OUT_ORTH); p += r2 * N_OUT_ORTH
            self.Rb3 = w[p:p + N_OUT_ORTH]; p += N_OUT_ORTH
        if hasattr(self, "_gpu_w"):
            delattr(self, "_gpu_w")

    # ------------------------------------------------------------ local forward
    def _forward_raw(
        self,
        Fb: np.ndarray,
        Fr: Optional[np.ndarray] = None,
        Tb: Optional[np.ndarray] = None,
        Tr: Optional[np.ndarray] = None,
    ):
        a1 = np.tanh(Fb @ self.W1 + self.b1)
        a2 = np.tanh(a1 @ self.W2 + self.b2)
        Y = a2 @ self.W3 + self.b3
        ra1 = ra2 = None
        if self.has_residual:
            ra1 = np.tanh(Fr @ self.RW1 + self.Rb1)
            ra2 = np.tanh(ra1 @ self.RW2 + self.Rb2)
            Y = Y + (ra2 @ self.RW3 + self.Rb3)

        if Tb is None:
            C, head_cache = _unpack_orth_spd(Y, self.scale)
            return C, (a1, a2, ra1, ra2, head_cache)

        n, nd = Tb.shape[0], Tb.shape[1]
        dz1 = (Tb.reshape(n * nd, N_BASE) @ self.W1).reshape(n, nd, self.h1)
        da1 = dz1 * (1.0 - a1 * a1)[:, None, :]
        dz2 = (da1.reshape(n * nd, self.h1) @ self.W2).reshape(n, nd, self.h2)
        da2 = dz2 * (1.0 - a2 * a2)[:, None, :]
        dY = (da2.reshape(n * nd, self.h2) @ self.W3).reshape(n, nd, N_OUT_ORTH)
        if self.has_residual:
            rdz1 = (Tr.reshape(n * nd, N_RES_CUBIC) @ self.RW1).reshape(n, nd, self.r1)
            rda1 = rdz1 * (1.0 - ra1 * ra1)[:, None, :]
            rdz2 = (rda1.reshape(n * nd, self.r1) @ self.RW2).reshape(n, nd, self.r2)
            rda2 = rdz2 * (1.0 - ra2 * ra2)[:, None, :]
            dY = dY + (rda2.reshape(n * nd, self.r2) @ self.RW3).reshape(n, nd, N_OUT_ORTH)
        return _unpack_orth_spd(Y, self.scale, dY=dY)

    def _predict_local_chunk(self, rho, th, U, need_grad: bool = False):
        Fb, Tb, Fr, Tr = cubic_features_7d(rho, th, U, need_ori=self.has_residual, need_tangent=need_grad)
        n = rho.size
        C_loc = np.zeros((n, 6, 6), dtype=np.float64)
        dC_loc = np.zeros((n, N_DIR, 6, 6), dtype=np.float64) if need_grad else None
        for pidx in range(6):
            inv_p = _S3_VOIGT_INV[pidx]
            bp = _S3_BASE_PERM[pidx]
            rp = _S3_RES_PERM[pidx]
            Fb_p = Fb[:, bp]
            Fr_p = Fr[:, rp] if self.has_residual else None
            if need_grad:
                Tb_p = Tb[:, :, bp]
                Tr_p = Tr[:, :, rp] if self.has_residual else None
                Cp, dCp = self._forward_raw(Fb_p, Fr_p, Tb_p, Tr_p)
                C_loc += Cp[:, inv_p, :][:, :, inv_p]
                dC_loc += dCp[:, :, inv_p, :][:, :, :, inv_p]
            else:
                Cp, _ = self._forward_raw(Fb_p, Fr_p)
                C_loc += Cp[:, inv_p, :][:, :, inv_p]
        C_loc *= (1.0 / 6.0)
        if need_grad:
            dC_loc *= (1.0 / 6.0)
        return C_loc, dC_loc

    # ------------------------------------------------------------ public CPU inference
    def predict(self, rho, thetas, U, return_grad: bool = False, chunk_size: int = 8192):
        rho = np.asarray(rho, dtype=np.float64).ravel()
        th = np.asarray(thetas, dtype=np.float64).reshape(-1, 3)
        U = np.asarray(U, dtype=np.float64).reshape(-1, 3, 3)
        n = rho.size
        C_out = np.empty((n, 6, 6), dtype=np.float64)
        dC_out = np.empty((n, N_DIR, 6, 6), dtype=np.float64) if return_grad else None
        for s0 in range(0, n, chunk_size):
            s1 = min(s0 + chunk_size, n)
            Us = U[s0:s1]
            C_loc, dC_loc = self._predict_local_chunk(rho[s0:s1], th[s0:s1], Us, need_grad=return_grad)
            if return_grad:
                N, dNx, dNy, dNz = sm.rotation_voigt_from_U(Us)
                dNs = (dNx, dNy, dNz)
            else:
                N = sm.rotation_voigt_from_U(Us)[0]
            C_out[s0:s1] = np.einsum("eki,ekl,elj->eij", N, C_loc, N, optimize=True)
            if return_grad:
                # d/d(rho, theta1..3)
                dC_out[s0:s1, :4] = np.einsum("eki,edkl,elj->edij", N, dC_loc[:, :4], N, optimize=True)
                # d/d(omega_x, omega_y, omega_z): exact product rule
                for c in range(3):
                    term = np.einsum("eki,ekl,elj->eij", dNs[c], C_loc, N, optimize=True)
                    dC_w = term + term.transpose(0, 2, 1)
                    if self.has_residual:
                        dC_w = dC_w + np.einsum("eki,ekl,elj->eij", N, dC_loc[:, 4 + c], N, optimize=True)
                    dC_out[s0:s1, 4 + c] = dC_w
        return (C_out, dC_out) if return_grad else C_out

    def contract_grad(self, rho, thetas, U, M: np.ndarray, chunk_size: int = 8192) -> np.ndarray:
        """Memory-lean <dC_glob/dx_d, M_e> -> (n, 7) via local-frame trace cyclicity."""
        rho = np.asarray(rho, dtype=np.float64).ravel()
        th = np.asarray(thetas, dtype=np.float64).reshape(-1, 3)
        U = np.asarray(U, dtype=np.float64).reshape(-1, 3, 3)
        M = np.asarray(M, dtype=np.float64).reshape(-1, 6, 6)
        n = rho.size
        G = np.empty((n, N_DIR), dtype=np.float64)
        for s0 in range(0, n, chunk_size):
            s1 = min(s0 + chunk_size, n)
            Us = U[s0:s1]
            Ms = M[s0:s1]
            C_loc, dC_loc = self._predict_local_chunk(rho[s0:s1], th[s0:s1], Us, need_grad=True)
            N, dNx, dNy, dNz = sm.rotation_voigt_from_U(Us)
            dNs = (dNx, dNy, dNz)
            # Local-frame strain second moment M_loc = N M N^T
            M_loc = np.einsum("eik,ekl,ejl->eij", N, Ms, N, optimize=True)
            G[s0:s1, :4] = np.einsum("edij,eij->ed", dC_loc[:, :4], M_loc, optimize=True)
            M_sym = 0.5 * (Ms + Ms.transpose(0, 2, 1))
            MNt = np.einsum("ekl,ejl->ekj", M_sym, N, optimize=True)
            for c in range(3):
                dN_MNt = np.einsum("eik,ekj->eij", dNs[c], MNt, optimize=True)
                gw = 2.0 * np.einsum("eij,eij->e", C_loc, dN_MNt, optimize=True)
                if self.has_residual:
                    gw = gw + np.einsum("eij,eij->e", dC_loc[:, 4 + c], M_loc, optimize=True)
                G[s0:s1, 4 + c] = gw
        return G

    # ------------------------------------------------------------ GPU inference
    def _ensure_gpu_weights(self):
        import cupy as cp
        if not hasattr(self, "_gpu_w"):
            rw = (
                cp.asarray(self.RW1, dtype=cp.float64),
                cp.asarray(self.Rb1, dtype=cp.float64),
                cp.asarray(self.RW2, dtype=cp.float64),
                cp.asarray(self.Rb2, dtype=cp.float64),
                cp.asarray(self.RW3, dtype=cp.float64),
                cp.asarray(self.Rb3, dtype=cp.float64),
            ) if self.has_residual else None
            self._gpu_w = (
                cp.asarray(self.W1, dtype=cp.float64),
                cp.asarray(self.b1, dtype=cp.float64),
                cp.asarray(self.W2, dtype=cp.float64),
                cp.asarray(self.b2, dtype=cp.float64),
                cp.asarray(self.W3, dtype=cp.float64),
                cp.asarray(self.b3, dtype=cp.float64),
                rw,
                [cp.asarray(v, dtype=cp.int32) for v in _S3_VOIGT_INV],
                [cp.asarray(v, dtype=cp.int32) for v in _S3_BASE_PERM],
                [cp.asarray(v, dtype=cp.int32) for v in _S3_RES_PERM],
            )
        return self._gpu_w

    def _forward_raw_gpu(self, Fb_g, Fr_g=None, Tb_g=None, Tr_g=None):
        import cupy as cp
        W1, b1, W2, b2, W3, b3, rw, _, _, _ = self._ensure_gpu_weights()
        a1 = cp.tanh(Fb_g @ W1 + b1)
        a2 = cp.tanh(a1 @ W2 + b2)
        Y = a2 @ W3 + b3
        if self.has_residual:
            RW1, Rb1, RW2, Rb2, RW3, Rb3 = rw
            ra1 = cp.tanh(Fr_g @ RW1 + Rb1)
            ra2 = cp.tanh(ra1 @ RW2 + Rb2)
            Y = Y + (ra2 @ RW3 + Rb3)

        if Tb_g is None:
            return _unpack_orth_spd_gpu(Y, self.scale)

        n, nd = int(Tb_g.shape[0]), int(Tb_g.shape[1])
        dz1 = (Tb_g.reshape(n * nd, N_BASE) @ W1).reshape(n, nd, self.h1)
        da1 = dz1 * (1.0 - a1 * a1)[:, None, :]
        dz2 = (da1.reshape(n * nd, self.h1) @ W2).reshape(n, nd, self.h2)
        da2 = dz2 * (1.0 - a2 * a2)[:, None, :]
        dY = (da2.reshape(n * nd, self.h2) @ W3).reshape(n, nd, N_OUT_ORTH)
        if self.has_residual:
            rdz1 = (Tr_g.reshape(n * nd, N_RES_CUBIC) @ RW1).reshape(n, nd, self.r1)
            rda1 = rdz1 * (1.0 - ra1 * ra1)[:, None, :]
            rdz2 = (rda1.reshape(n * nd, self.r1) @ RW2).reshape(n, nd, self.r2)
            rda2 = rdz2 * (1.0 - ra2 * ra2)[:, None, :]
            dY = dY + (rda2.reshape(n * nd, self.r2) @ RW3).reshape(n, nd, N_OUT_ORTH)
        return _unpack_orth_spd_gpu(Y, self.scale, dY_g=dY)

    def _predict_local_chunk_gpu(self, rho_g, th_g, U_g, need_grad: bool = False):
        import cupy as cp
        _, _, _, _, _, _, _, inv_list, bp_list, rp_list = self._ensure_gpu_weights()
        Fb, Tb, Fr, Tr = _cubic_features_7d_gpu(rho_g, th_g, U_g, need_ori=self.has_residual, need_tangent=need_grad)
        n = int(rho_g.size)
        C_loc = cp.zeros((n, 6, 6), dtype=cp.float64)
        dC_loc = cp.zeros((n, N_DIR, 6, 6), dtype=cp.float64) if need_grad else None
        for pidx in range(6):
            inv_p = inv_list[pidx]
            Fb_p = Fb[:, bp_list[pidx]]
            Fr_p = Fr[:, rp_list[pidx]] if self.has_residual else None
            if need_grad:
                Tb_p = Tb[:, :, bp_list[pidx]]
                Tr_p = Tr[:, :, rp_list[pidx]] if self.has_residual else None
                Cp, dCp = self._forward_raw_gpu(Fb_p, Fr_p, Tb_p, Tr_p)
                C_loc += Cp[:, inv_p, :][:, :, inv_p]
                dC_loc += dCp[:, :, inv_p, :][:, :, :, inv_p]
            else:
                Cp, _ = self._forward_raw_gpu(Fb_p, Fr_p)
                C_loc += Cp[:, inv_p, :][:, :, inv_p]
        C_loc *= (1.0 / 6.0)
        if need_grad:
            dC_loc *= (1.0 / 6.0)
        return C_loc, dC_loc

    def predict_gpu(self, rho, thetas, U, return_grad: bool = False, chunk_size: int = 8192):
        import cupy as cp
        rho_g = cp.asarray(rho, dtype=cp.float64).ravel()
        th_g = cp.asarray(thetas, dtype=cp.float64).reshape(-1, 3)
        U_g = cp.asarray(U, dtype=cp.float64).reshape(-1, 3, 3)
        n = int(rho_g.size)
        C_out = cp.empty((n, 6, 6), dtype=cp.float64)
        dC_out = cp.empty((n, N_DIR, 6, 6), dtype=cp.float64) if return_grad else None
        for s0 in range(0, n, chunk_size):
            s1 = min(s0 + chunk_size, n)
            Us = U_g[s0:s1]
            C_loc, dC_loc = self._predict_local_chunk_gpu(rho_g[s0:s1], th_g[s0:s1], Us, need_grad=return_grad)
            N, dNs = _rotation_voigt_from_U_gpu(Us, need_deriv=return_grad)
            C_out[s0:s1] = cp.einsum("eki,ekl,elj->eij", N, C_loc, N)
            if return_grad:
                dC_out[s0:s1, :4] = cp.einsum("eki,edkl,elj->edij", N, dC_loc[:, :4], N)
                for c in range(3):
                    term = cp.einsum("eki,ekl,elj->eij", dNs[c], C_loc, N)
                    dC_w = term + term.transpose(0, 2, 1)
                    if self.has_residual:
                        dC_w = dC_w + cp.einsum("eki,ekl,elj->eij", N, dC_loc[:, 4 + c], N)
                    dC_out[s0:s1, 4 + c] = dC_w
        return (C_out, dC_out) if return_grad else C_out

    def contract_grad_gpu(self, rho, thetas, U, M_g, chunk_size: int = 8192):
        import cupy as cp
        rho_g = cp.asarray(rho, dtype=cp.float64).ravel()
        th_g = cp.asarray(thetas, dtype=cp.float64).reshape(-1, 3)
        U_g = cp.asarray(U, dtype=cp.float64).reshape(-1, 3, 3)
        M_dev = cp.asarray(M_g, dtype=cp.float64).reshape(-1, 6, 6)
        n = int(rho_g.size)
        G_out = cp.empty((n, N_DIR), dtype=cp.float64)
        for s0 in range(0, n, chunk_size):
            s1 = min(s0 + chunk_size, n)
            Us = U_g[s0:s1]
            Ms = M_dev[s0:s1]
            C_loc, dC_loc = self._predict_local_chunk_gpu(rho_g[s0:s1], th_g[s0:s1], Us, need_grad=True)
            N, dNs = _rotation_voigt_from_U_gpu(Us, need_deriv=True)
            M_loc = cp.einsum("eik,ekl,ejl->eij", N, Ms, N)
            G_out[s0:s1, :4] = cp.einsum("edij,eij->ed", dC_loc[:, :4], M_loc)
            M_sym = 0.5 * (Ms + Ms.transpose(0, 2, 1))
            MNt = cp.einsum("ekl,ejl->ekj", M_sym, N)
            for c in range(3):
                dN_MNt = cp.einsum("eik,ekj->eij", dNs[c], MNt)
                gw = 2.0 * cp.einsum("eij,eij->e", C_loc, dN_MNt)
                if self.has_residual:
                    gw = gw + cp.einsum("eij,eij->e", dC_loc[:, 4 + c], M_loc)
                G_out[s0:s1, 4 + c] = gw
        return G_out

    # ------------------------------------------------------------ training
    def _init_head_from_data(self, C_glob: np.ndarray, U: np.ndarray):
        N_inv = sm.rotation_voigt_from_U(U.transpose(0, 2, 1))[0]
        C_loc_all = np.einsum("eki,ekl,elj->eij", N_inv, C_glob, N_inv, optimize=True)
        C_mean = np.mean(C_loc_all, axis=0)
        C_mean = 0.5 * (C_mean + C_mean.T)
        self.scale = float(np.median(np.trace(C_glob, axis1=1, axis2=2)) / 6.0)
        Cn = C_mean[:3, :3] / self.scale
        L0 = np.linalg.cholesky(Cn + 1e-9 * np.eye(3))
        y0 = np.zeros(N_OUT_ORTH, dtype=np.float64)
        y0[0] = np.log(max(L0[0, 0], 1e-6))
        y0[1] = np.log(max(L0[1, 1], 1e-6))
        y0[2] = np.log(max(L0[2, 2], 1e-6))
        y0[3] = L0[1, 0]; y0[4] = L0[2, 0]; y0[5] = L0[2, 1]
        y0[6] = np.log(max(C_mean[3, 3] / self.scale, 1e-6))
        y0[7] = np.log(max(C_mean[4, 4] / self.scale, 1e-6))
        y0[8] = np.log(max(C_mean[5, 5] / self.scale, 1e-6))
        self.b3 = y0
        if self.has_residual:
            self.Rb3 = np.zeros(N_OUT_ORTH, dtype=np.float64)

    def _loss_and_grad_precomp(self, wv: np.ndarray, pre: Dict) -> Tuple[float, np.ndarray]:
        self._unpack(wv)
        n = pre["n"]
        Fb_6 = pre["Fb_6"]
        Fr_6 = pre["Fr_6"]
        N = pre["N"]
        N_inv = pre["N_inv"]
        C_true = pre["C_true"]
        S_true = pre["S_true"]
        w_c = pre["w_c"]
        w_s = pre["w_s"]
        inv_w = pre["inv_loss_weight"]
        wd_base = pre["wd_base"]
        wd_res = pre["wd_res"]

        # Exact Reynolds-averaged forward across all 6 S3 permutations
        C_raw_6, cache = self._forward_raw(Fb_6, Fr_6)
        a1, a2, ra1, ra2, (L6, ed6, md6, es6, ms6) = cache
        C_raw = C_raw_6.reshape(6, n, 6, 6)
        C_loc = np.zeros((n, 6, 6), dtype=np.float64)
        for pidx in range(6):
            inv_p = _S3_VOIGT_INV[pidx]
            C_loc += C_raw[pidx][:, inv_p, :][:, :, inv_p]
        C_loc *= (1.0 / 6.0)

        C_pred = np.einsum("eki,ekl,elj->eij", N, C_loc, N, optimize=True)
        R_c = C_pred - C_true
        loss = float(np.mean(w_c * np.sum(R_c * R_c, axis=(1, 2))))
        G_c_glob = (2.0 / n) * w_c[:, None, None] * R_c
        G_c_loc = np.einsum("eik,ekl,ejl->eij", N, G_c_glob, N, optimize=True)

        if inv_w > 0.0:
            S_loc = _inv_orth_spd(C_loc)
            S_pred = np.einsum("eik,ekl,ejl->eij", N_inv, S_loc, N_inv, optimize=True)
            R_s = S_pred - S_true
            loss += inv_w * float(np.mean(w_s * np.sum(R_s * R_s, axis=(1, 2))))
            G_s_glob = (2.0 * inv_w / n) * w_s[:, None, None] * R_s
            G_s_loc = np.einsum("eki,ekl,elj->eij", N_inv, G_s_glob, N_inv, optimize=True)
            G_c_loc = G_c_loc - (S_loc @ G_s_loc @ S_loc)

        G_c_loc = 0.5 * (G_c_loc + G_c_loc.transpose(0, 2, 1))

        # Distribute Reynolds gradient back to each permutation's raw local tensor
        G_raw = np.empty((6, n, 6, 6), dtype=np.float64)
        for pidx in range(6):
            sig_p = _S3_VOIGT_SIGMA[pidx]
            G_raw[pidx] = (1.0 / 6.0) * G_c_loc[:, sig_p, :][:, :, sig_p]
        G_raw_6 = G_raw.reshape(6 * n, 6, 6)

        dL = 2.0 * self.scale * (G_raw_6[:, :3, :3] @ L6)
        dY = np.empty((6 * n, N_OUT_ORTH), dtype=np.float64)
        dY[:, 0] = dL[:, 0, 0] * ed6[:, 0] * md6[:, 0]
        dY[:, 1] = dL[:, 1, 1] * ed6[:, 1] * md6[:, 1]
        dY[:, 2] = dL[:, 2, 2] * ed6[:, 2] * md6[:, 2]
        dY[:, 3] = dL[:, 1, 0]
        dY[:, 4] = dL[:, 2, 0]
        dY[:, 5] = dL[:, 2, 1]
        dY[:, 6] = G_raw_6[:, 3, 3] * self.scale * es6[:, 0] * ms6[:, 0]
        dY[:, 7] = G_raw_6[:, 4, 4] * self.scale * es6[:, 1] * ms6[:, 1]
        dY[:, 8] = G_raw_6[:, 5, 5] * self.scale * es6[:, 2] * ms6[:, 2]

        loss += wd_base * float(np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2) + np.sum(self.W3 ** 2))
        dW3 = a2.T @ dY + 2.0 * wd_base * self.W3
        db3 = dY.sum(axis=0)
        dz2 = (dY @ self.W3.T) * (1.0 - a2 * a2)
        dW2 = a1.T @ dz2 + 2.0 * wd_base * self.W2
        db2 = dz2.sum(axis=0)
        dz1 = (dz2 @ self.W2.T) * (1.0 - a1 * a1)
        dW1 = Fb_6.T @ dz1 + 2.0 * wd_base * self.W1
        db1 = dz1.sum(axis=0)
        grads = [dW1.ravel(), db1, dW2.ravel(), db2, dW3.ravel(), db3]

        if self.has_residual:
            loss += wd_res * float(
                np.sum(self.RW1 ** 2) + np.sum(self.RW2 ** 2) + np.sum(self.RW3 ** 2)
                + np.sum(self.Rb3 ** 2)
            )
            dRW3 = ra2.T @ dY + 2.0 * wd_res * self.RW3
            dRb3 = dY.sum(axis=0) + 2.0 * wd_res * self.Rb3
            rdz2 = (dY @ self.RW3.T) * (1.0 - ra2 * ra2)
            dRW2 = ra1.T @ rdz2 + 2.0 * wd_res * self.RW2
            dRb2 = rdz2.sum(axis=0)
            rdz1 = (rdz2 @ self.RW2.T) * (1.0 - ra1 * ra1)
            dRW1 = Fr_6.T @ rdz1 + 2.0 * wd_res * self.RW1
            dRb1 = rdz1.sum(axis=0)
            grads += [dRW1.ravel(), dRb1, dRW2.ravel(), dRb2, dRW3.ravel(), dRb3]

        return loss, np.concatenate(grads)

    def _loss_and_grad_precomp_gpu(self, wv: np.ndarray, pre: Dict) -> Tuple[float, np.ndarray]:
        import cupy as cp
        self._unpack(wv)
        W1, b1, W2, b2, W3, b3, rw, inv_list, _, _ = self._ensure_gpu_weights()
        n = pre["n"]
        Fb_6 = pre["Fb_6_g"]
        Fr_6 = pre["Fr_6_g"]
        N = pre["N_g"]
        N_inv = pre["N_inv_g"]
        C_true = pre["C_true_g"]
        S_true = pre["S_true_g"]
        w_c = pre["w_c_g"]
        w_s = pre["w_s_g"]
        sig_list = pre["sig_list_g"]
        inv_w = pre["inv_loss_weight"]
        wd_base = pre["wd_base"]
        wd_res = pre["wd_res"]

        a1 = cp.tanh(Fb_6 @ W1 + b1)
        a2 = cp.tanh(a1 @ W2 + b2)
        Y = a2 @ W3 + b3
        if self.has_residual:
            RW1, Rb1, RW2, Rb2, RW3, Rb3 = rw
            ra1 = cp.tanh(Fr_6 @ RW1 + Rb1)
            ra2 = cp.tanh(ra1 @ RW2 + Rb2)
            Y = Y + (ra2 @ RW3 + Rb3)

        C_raw_6, (L6, ed6, md6, es6, ms6) = _unpack_orth_spd_gpu(Y, self.scale)
        C_raw = C_raw_6.reshape(6, n, 6, 6)
        C_loc = cp.zeros((n, 6, 6), dtype=cp.float64)
        for pidx in range(6):
            inv_p = inv_list[pidx]
            C_loc += C_raw[pidx][:, inv_p, :][:, :, inv_p]
        C_loc *= (1.0 / 6.0)

        C_pred = cp.einsum("eki,ekl,elj->eij", N, C_loc, N)
        R_c = C_pred - C_true
        loss_g = cp.mean(w_c * cp.sum(R_c * R_c, axis=(1, 2)))
        G_c_glob = (2.0 / n) * w_c[:, None, None] * R_c
        G_c_loc = cp.einsum("eik,ekl,ejl->eij", N, G_c_glob, N)

        if inv_w > 0.0:
            S_loc = _inv_orth_spd_gpu(C_loc)
            S_pred = cp.einsum("eik,ekl,ejl->eij", N_inv, S_loc, N_inv)
            R_s = S_pred - S_true
            loss_g = loss_g + inv_w * cp.mean(w_s * cp.sum(R_s * R_s, axis=(1, 2)))
            G_s_glob = (2.0 * inv_w / n) * w_s[:, None, None] * R_s
            G_s_loc = cp.einsum("eki,ekl,elj->eij", N_inv, G_s_glob, N_inv)
            G_c_loc = G_c_loc - (S_loc @ G_s_loc @ S_loc)

        G_c_loc = 0.5 * (G_c_loc + G_c_loc.transpose(0, 2, 1))
        G_raw = cp.empty((6, n, 6, 6), dtype=cp.float64)
        for pidx in range(6):
            sig_p = sig_list[pidx]
            G_raw[pidx] = (1.0 / 6.0) * G_c_loc[:, sig_p, :][:, :, sig_p]
        G_raw_6 = G_raw.reshape(6 * n, 6, 6)

        dL = 2.0 * self.scale * (G_raw_6[:, :3, :3] @ L6)
        dY = cp.empty((6 * n, N_OUT_ORTH), dtype=cp.float64)
        dY[:, 0] = dL[:, 0, 0] * ed6[:, 0] * md6[:, 0]
        dY[:, 1] = dL[:, 1, 1] * ed6[:, 1] * md6[:, 1]
        dY[:, 2] = dL[:, 2, 2] * ed6[:, 2] * md6[:, 2]
        dY[:, 3] = dL[:, 1, 0]
        dY[:, 4] = dL[:, 2, 0]
        dY[:, 5] = dL[:, 2, 1]
        dY[:, 6] = G_raw_6[:, 3, 3] * self.scale * es6[:, 0] * ms6[:, 0]
        dY[:, 7] = G_raw_6[:, 4, 4] * self.scale * es6[:, 1] * ms6[:, 1]
        dY[:, 8] = G_raw_6[:, 5, 5] * self.scale * es6[:, 2] * ms6[:, 2]

        loss_g = loss_g + wd_base * (cp.sum(W1 * W1) + cp.sum(W2 * W2) + cp.sum(W3 * W3))
        dW3 = a2.T @ dY + 2.0 * wd_base * W3
        db3 = dY.sum(axis=0)
        dz2 = (dY @ W3.T) * (1.0 - a2 * a2)
        dW2 = a1.T @ dz2 + 2.0 * wd_base * W2
        db2 = dz2.sum(axis=0)
        dz1 = (dz2 @ W2.T) * (1.0 - a1 * a1)
        dW1 = Fb_6.T @ dz1 + 2.0 * wd_base * W1
        db1 = dz1.sum(axis=0)
        grads = [dW1.ravel(), db1, dW2.ravel(), db2, dW3.ravel(), db3]

        if self.has_residual:
            loss_g = loss_g + wd_res * (
                cp.sum(RW1 * RW1) + cp.sum(RW2 * RW2) + cp.sum(RW3 * RW3) + cp.sum(Rb3 * Rb3)
            )
            dRW3 = ra2.T @ dY + 2.0 * wd_res * RW3
            dRb3 = dY.sum(axis=0) + 2.0 * wd_res * Rb3
            rdz2 = (dY @ RW3.T) * (1.0 - ra2 * ra2)
            dRW2 = ra1.T @ rdz2 + 2.0 * wd_res * RW2
            dRb2 = rdz2.sum(axis=0)
            rdz1 = (rdz2 @ RW2.T) * (1.0 - ra1 * ra1)
            dRW1 = Fr_6.T @ rdz1 + 2.0 * wd_res * RW1
            dRb1 = rdz1.sum(axis=0)
            grads += [dRW1.ravel(), dRb1, dRW2.ravel(), dRb2, dRW3.ravel(), dRb3]

        return float(loss_g), cp.asnumpy(cp.concatenate(grads))

    def _prepare_train_cache(
        self, rho, thetas, U, C, wd: float, wd_res: float, inv_loss_weight: float,
        sample_weights: Optional[np.ndarray], use_gpu: bool, rel_eps: float = 0.20,
    ) -> Dict:
        rho = np.asarray(rho, dtype=np.float64).ravel()
        th = np.asarray(thetas, dtype=np.float64).reshape(-1, 3)
        U = np.asarray(U, dtype=np.float64).reshape(-1, 3, 3)
        C = np.asarray(C, dtype=np.float64).reshape(-1, 6, 6)
        n = rho.size

        Fb, _, Fr, _ = cubic_features_7d(rho, th, U, need_ori=self.has_residual, need_tangent=False)
        Fb_6 = np.concatenate([Fb[:, bp] for bp in _S3_BASE_PERM], axis=0)
        Fr_6 = np.concatenate([Fr[:, rp] for rp in _S3_RES_PERM], axis=0) if self.has_residual else None

        N = sm.rotation_voigt_from_U(U)[0]
        N_inv = sm.rotation_voigt_from_U(U.transpose(0, 2, 1))[0]
        S_true = np.linalg.inv(C) if inv_loss_weight > 0.0 else None

        cn2 = np.sum(C * C, axis=(1, 2))
        eps_c2 = (float(rel_eps) * float(np.median(np.sqrt(cn2)))) ** 2
        w_c = 1.0 / (cn2 + eps_c2)
        if sample_weights is not None:
            w_c = w_c * np.asarray(sample_weights, dtype=np.float64).ravel()
        w_c /= float(np.mean(w_c))

        if inv_loss_weight > 0.0:
            sn2 = np.sum(S_true * S_true, axis=(1, 2))
            eps_s2 = (float(rel_eps) * float(np.median(np.sqrt(sn2)))) ** 2
            w_s = 1.0 / (sn2 + eps_s2)
            if sample_weights is not None:
                w_s = w_s * np.asarray(sample_weights, dtype=np.float64).ravel()
            w_s /= float(np.mean(w_s))
        else:
            w_s = None

        pre = dict(
            n=n, Fb_6=Fb_6, Fr_6=Fr_6, N=N, N_inv=N_inv,
            C_true=C, S_true=S_true, w_c=w_c, w_s=w_s,
            inv_loss_weight=float(inv_loss_weight),
            wd_base=float(wd), wd_res=float(wd_res),
            use_gpu=False,
        )
        if use_gpu:
            try:
                import cupy as cp
                if cp.cuda.runtime.getDeviceCount() > 0:
                    pre.update(
                        use_gpu=True,
                        Fb_6_g=cp.asarray(Fb_6, dtype=cp.float64),
                        Fr_6_g=cp.asarray(Fr_6, dtype=cp.float64) if Fr_6 is not None else None,
                        N_g=cp.asarray(N, dtype=cp.float64),
                        N_inv_g=cp.asarray(N_inv, dtype=cp.float64),
                        C_true_g=cp.asarray(C, dtype=cp.float64),
                        S_true_g=cp.asarray(S_true, dtype=cp.float64) if S_true is not None else None,
                        w_c_g=cp.asarray(w_c, dtype=cp.float64),
                        w_s_g=cp.asarray(w_s, dtype=cp.float64) if w_s is not None else None,
                        sig_list_g=[cp.asarray(s, dtype=cp.int32) for s in _S3_VOIGT_SIGMA],
                    )
            except Exception:
                pre["use_gpu"] = False
        return pre

    def fit(
        self,
        rho,
        thetas,
        U,
        C,
        wd: float = 1e-5,
        wd_res: Optional[float] = None,
        res_wd_mult: float = 30.0,
        inv_loss_weight: float = 0.20,
        rel_eps: float = 0.20,
        maxiter: int = 3000,
        sample_weights: Optional[np.ndarray] = None,
        use_gpu: bool = False,
        verbose: bool = True,
    ) -> Dict[str, float]:
        t0 = time.perf_counter()
        C = np.asarray(C, dtype=np.float64).reshape(-1, 6, 6)
        U = np.asarray(U, dtype=np.float64).reshape(-1, 3, 3)
        self._init_head_from_data(C, U)
        wd_r = float(wd_res) if wd_res is not None else float(wd) * float(res_wd_mult)
        pre = self._prepare_train_cache(
            rho, thetas, U, C, wd=wd, wd_res=wd_r,
            inv_loss_weight=inv_loss_weight, sample_weights=sample_weights,
            use_gpu=use_gpu, rel_eps=rel_eps,
        )
        fn = self._loss_and_grad_precomp_gpu if pre["use_gpu"] else self._loss_and_grad_precomp
        res = minimize(
            lambda wv: fn(wv, pre),
            self._pack(),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=int(maxiter), maxfun=2 * int(maxiter), ftol=1e-13, gtol=1e-9),
        )
        self._unpack(res.x)
        m = self.evaluate(rho, thetas, U, C)
        m.update(
            loss=float(res.fun), nit=int(res.nit), sec=float(time.perf_counter() - t0),
            wd=float(wd), wd_res=float(wd_r), inv_loss_weight=float(inv_loss_weight),
            gpu_train=bool(pre["use_gpu"]),
        )
        self.meta.update(
            arch=self.arch, symmetry_mode=self.symmetry_mode,
            hidden=[self.h1, self.h2], res_hidden=[self.r1, self.r2],
            wd=float(wd), wd_res=float(wd_r), inv_loss_weight=float(inv_loss_weight),
        )
        if verbose:
            dev = "GPU" if pre["use_gpu"] else "CPU"
            print(
                f"[s7d-v2:{self.symmetry_mode}:{dev}] h=({self.h1},{self.h2}) r=({self.r1},{self.r2}) "
                f"wd={wd:.0e} wd_r={wd_r:.0e} inv={inv_loss_weight:.2f}: {res.nit} it, {m['sec']:.1f}s | "
                f"train rel-Frob {100*m['rel_mean']:.2f}% (S-inv {100*m['inv_rel_mean']:.2f}%)",
                flush=True,
            )
        return m

    def evaluate(self, rho, thetas, U, C_true) -> Dict[str, float]:
        C_true = np.asarray(C_true, dtype=np.float64).reshape(-1, 6, 6)
        C_pred = self.predict(rho, thetas, U)
        e = _rel_frob(C_pred, C_true)
        e_inv = _rel_frob(np.linalg.inv(C_pred), np.linalg.inv(C_true))
        return dict(
            rel_mean=float(e.mean()),
            rel_median=float(np.median(e)),
            rel_p90=float(np.percentile(e, 90)),
            rel_max=float(e.max()),
            inv_rel_mean=float(e_inv.mean()),
            inv_rel_p90=float(np.percentile(e_inv, 90)),
            min_eig=float(np.min(np.linalg.eigvalsh(C_pred))),
        )

    # ------------------------------------------------------------ io
    def to_state_dict(self, prefix: str = "") -> Dict[str, np.ndarray]:
        d = {
            f"{prefix}arch": np.array(self.arch),
            f"{prefix}symmetry_mode": np.array(self.symmetry_mode),
            f"{prefix}W1": self.W1, f"{prefix}b1": self.b1,
            f"{prefix}W2": self.W2, f"{prefix}b2": self.b2,
            f"{prefix}W3": self.W3, f"{prefix}b3": self.b3,
            f"{prefix}RW1": self.RW1, f"{prefix}Rb1": self.Rb1,
            f"{prefix}RW2": self.RW2, f"{prefix}Rb2": self.Rb2,
            f"{prefix}RW3": self.RW3, f"{prefix}Rb3": self.Rb3,
            f"{prefix}h1": np.array(self.h1), f"{prefix}h2": np.array(self.h2),
            f"{prefix}r1": np.array(self.r1), f"{prefix}r2": np.array(self.r2),
            f"{prefix}scale": np.array(self.scale), f"{prefix}seed": np.array(self.seed),
            f"{prefix}meta": np.array(json.dumps(self.meta)),
        }
        return d

    @classmethod
    def from_state_dict(cls, d, prefix: str = "") -> "LocalResidualSurrogate7D":
        sym = str(d[f"{prefix}symmetry_mode"])
        m = cls(
            hidden=(int(d[f"{prefix}h1"]), int(d[f"{prefix}h2"])),
            res_hidden=(int(d[f"{prefix}r1"]), int(d[f"{prefix}r2"])),
            symmetry_mode=sym,
            seed=int(d[f"{prefix}seed"]),
        )
        for k in ("W1", "b1", "W2", "b2", "W3", "b3", "RW1", "Rb1", "RW2", "Rb2", "RW3", "Rb3"):
            setattr(m, k, np.array(d[f"{prefix}{k}"], dtype=np.float64))
        m.scale = float(d[f"{prefix}scale"])
        mk = f"{prefix}meta"
        m.meta = json.loads(str(d[mk])) if mk in d else {}
        return m

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.to_state_dict())

    @classmethod
    def load(cls, path: str | Path) -> "LocalResidualSurrogate7D":
        with np.load(path, allow_pickle=False) as d:
            return cls.from_state_dict({k: d[k] for k in d.files})


# ============================================================================ Ensemble + LCB
class EnsembleSurrogate7D:
    """K-member ensemble of 7D surrogates with optional smooth lower-confidence-
    bound (LCB) stiffness conservatism `C_eff = clip(1 - kappa * sigma_rel, 0.5, 1) * C_bar`.

    Drop-in replacement for `SpinodoidSurrogate7D` on both CPU and GPU (CuPy FP64).
    """

    arch = "ensemble_v1"

    def __init__(self, members: Sequence, lcb_kappa: float = 0.0, meta: Optional[Dict] = None):
        if not members:
            raise ValueError("EnsembleSurrogate7D requires at least one member")
        self.members: List = list(members)
        self.lcb_kappa = float(lcb_kappa)
        self.meta: Dict = dict(meta or {})
        self.meta.setdefault("arch", self.arch)
        self.meta["n_members"] = len(self.members)
        self.meta["lcb_kappa"] = self.lcb_kappa

    def predict(self, rho, thetas, U, return_grad: bool = False, chunk_size: int = 8192):
        K = len(self.members)
        if not return_grad:
            Cs = [m.predict(rho, thetas, U, return_grad=False, chunk_size=chunk_size) for m in self.members]
            C_bar = sum(Cs) / float(K)
            if self.lcb_kappa <= 0.0 or K == 1:
                return C_bar
            v_num = sum(np.sum((Cm - C_bar) ** 2, axis=(1, 2)) for Cm in Cs) / float(K)
            c2 = np.sum(C_bar * C_bar, axis=(1, 2))
            eps2 = 1e-10
            sig = np.sqrt(v_num / (c2 + eps2) + eps2)
            s = np.clip(1.0 - self.lcb_kappa * sig, 0.5, 1.0)
            return s[:, None, None] * C_bar

        Cs, dCs = [], []
        for m in self.members:
            Cm, dCm = m.predict(rho, thetas, U, return_grad=True, chunk_size=chunk_size)
            Cs.append(Cm); dCs.append(dCm)
        C_bar = sum(Cs) / float(K)
        dC_bar = sum(dCs) / float(K)
        if self.lcb_kappa <= 0.0 or K == 1:
            return C_bar, dC_bar

        v_num = sum(np.sum((Cm - C_bar) ** 2, axis=(1, 2)) for Cm in Cs) / float(K)
        c2 = np.sum(C_bar * C_bar, axis=(1, 2))
        eps2 = 1e-10
        denom = c2 + eps2
        sig = np.sqrt(v_num / denom + eps2)
        raw_s = 1.0 - self.lcb_kappa * sig
        s = np.clip(raw_s, 0.5, 1.0)
        active = ((raw_s > 0.5) & (raw_s < 1.0)).astype(np.float64)

        dv_num = np.zeros((C_bar.shape[0], N_DIR), dtype=np.float64)
        for Cm, dCm in zip(Cs, dCs):
            diff = Cm - C_bar
            dv_num += np.einsum("eij,edij->ed", diff, dCm - dC_bar, optimize=True)
        dv_num *= (2.0 / float(K))
        dc2 = 2.0 * np.einsum("eij,edij->ed", C_bar, dC_bar, optimize=True)
        dsig = (dv_num * denom[:, None] - v_num[:, None] * dc2) / (2.0 * sig[:, None] * (denom[:, None] ** 2))
        ds = (-self.lcb_kappa * active)[:, None] * dsig

        C_eff = s[:, None, None] * C_bar
        dC_eff = ds[:, :, None, None] * C_bar[:, None, :, :] + s[:, None, None, None] * dC_bar
        return C_eff, dC_eff

    def contract_grad(self, rho, thetas, U, M: np.ndarray, chunk_size: int = 8192) -> np.ndarray:
        K = len(self.members)
        M_arr = np.asarray(M, dtype=np.float64).reshape(-1, 6, 6)
        Gs = [m.contract_grad(rho, thetas, U, M_arr, chunk_size=chunk_size) for m in self.members]
        G_bar = sum(Gs) / float(K)
        if self.lcb_kappa <= 0.0 or K == 1:
            return G_bar

        Cs = [m.predict(rho, thetas, U, return_grad=False, chunk_size=chunk_size) for m in self.members]
        C_bar = sum(Cs) / float(K)
        v_num = sum(np.sum((Cm - C_bar) ** 2, axis=(1, 2)) for Cm in Cs) / float(K)
        c2 = np.sum(C_bar * C_bar, axis=(1, 2))
        eps2 = 1e-10
        denom = c2 + eps2
        sig = np.sqrt(v_num / denom + eps2)
        raw_s = 1.0 - self.lcb_kappa * sig
        s = np.clip(raw_s, 0.5, 1.0)
        active = ((raw_s > 0.5) & (raw_s < 1.0)).astype(np.float64)

        # Notice sum_m (Cm - C_bar) = 0 -> sum_m <Cm - C_bar, dCm - dC_bar> = sum_m <Cm - C_bar, dCm>
        dv_num = sum(
            m.contract_grad(rho, thetas, U, Cm - C_bar, chunk_size=chunk_size)
            for m, Cm in zip(self.members, Cs)
        ) * (2.0 / float(K))
        dc2 = sum(
            m.contract_grad(rho, thetas, U, C_bar, chunk_size=chunk_size)
            for m in self.members
        ) * (2.0 / float(K))
        dsig = (dv_num * denom[:, None] - v_num[:, None] * dc2) / (2.0 * sig[:, None] * (denom[:, None] ** 2))
        ds = (-self.lcb_kappa * active)[:, None] * dsig
        c_dot_m = np.einsum("eij,eij->e", C_bar, M_arr, optimize=True)
        return ds * c_dot_m[:, None] + s[:, None] * G_bar

    def predict_gpu(self, rho, thetas, U, return_grad: bool = False, chunk_size: int = 8192):
        import cupy as cp
        K = len(self.members)
        if not return_grad:
            Cs = [m.predict_gpu(rho, thetas, U, return_grad=False, chunk_size=chunk_size) for m in self.members]
            C_bar = sum(Cs) * (1.0 / float(K))
            if self.lcb_kappa <= 0.0 or K == 1:
                return C_bar
            v_num = sum(cp.sum((Cm - C_bar) ** 2, axis=(1, 2)) for Cm in Cs) * (1.0 / float(K))
            c2 = cp.sum(C_bar * C_bar, axis=(1, 2))
            eps2 = 1e-10
            sig = cp.sqrt(v_num / (c2 + eps2) + eps2)
            s = cp.clip(1.0 - self.lcb_kappa * sig, 0.5, 1.0)
            return s[:, None, None] * C_bar

        Cs, dCs = [], []
        for m in self.members:
            Cm, dCm = m.predict_gpu(rho, thetas, U, return_grad=True, chunk_size=chunk_size)
            Cs.append(Cm); dCs.append(dCm)
        C_bar = sum(Cs) * (1.0 / float(K))
        dC_bar = sum(dCs) * (1.0 / float(K))
        if self.lcb_kappa <= 0.0 or K == 1:
            return C_bar, dC_bar

        v_num = sum(cp.sum((Cm - C_bar) ** 2, axis=(1, 2)) for Cm in Cs) * (1.0 / float(K))
        c2 = cp.sum(C_bar * C_bar, axis=(1, 2))
        eps2 = 1e-10
        denom = c2 + eps2
        sig = cp.sqrt(v_num / denom + eps2)
        raw_s = 1.0 - self.lcb_kappa * sig
        s = cp.clip(raw_s, 0.5, 1.0)
        active = ((raw_s > 0.5) & (raw_s < 1.0)).astype(cp.float64)

        dv_num = cp.zeros((int(C_bar.shape[0]), N_DIR), dtype=cp.float64)
        for Cm, dCm in zip(Cs, dCs):
            diff = Cm - C_bar
            dv_num += cp.einsum("eij,edij->ed", diff, dCm - dC_bar)
        dv_num *= (2.0 / float(K))
        dc2 = 2.0 * cp.einsum("eij,edij->ed", C_bar, dC_bar)
        dsig = (dv_num * denom[:, None] - v_num[:, None] * dc2) / (2.0 * sig[:, None] * (denom[:, None] ** 2))
        ds = (-self.lcb_kappa * active)[:, None] * dsig
        C_eff = s[:, None, None] * C_bar
        dC_eff = ds[:, :, None, None] * C_bar[:, None, :, :] + s[:, None, None, None] * dC_bar
        return C_eff, dC_eff

    def contract_grad_gpu(self, rho, thetas, U, M_g, chunk_size: int = 8192):
        import cupy as cp
        K = len(self.members)
        M_dev = cp.asarray(M_g, dtype=cp.float64).reshape(-1, 6, 6)
        Gs = [m.contract_grad_gpu(rho, thetas, U, M_dev, chunk_size=chunk_size) for m in self.members]
        G_bar = sum(Gs) * (1.0 / float(K))
        if self.lcb_kappa <= 0.0 or K == 1:
            return G_bar

        Cs = [m.predict_gpu(rho, thetas, U, return_grad=False, chunk_size=chunk_size) for m in self.members]
        C_bar = sum(Cs) * (1.0 / float(K))
        v_num = sum(cp.sum((Cm - C_bar) ** 2, axis=(1, 2)) for Cm in Cs) * (1.0 / float(K))
        c2 = cp.sum(C_bar * C_bar, axis=(1, 2))
        eps2 = 1e-10
        denom = c2 + eps2
        sig = cp.sqrt(v_num / denom + eps2)
        raw_s = 1.0 - self.lcb_kappa * sig
        s = cp.clip(raw_s, 0.5, 1.0)
        active = ((raw_s > 0.5) & (raw_s < 1.0)).astype(cp.float64)

        dv_num = sum(
            m.contract_grad_gpu(rho, thetas, U, Cm - C_bar, chunk_size=chunk_size)
            for m, Cm in zip(self.members, Cs)
        ) * (2.0 / float(K))
        dc2 = sum(
            m.contract_grad_gpu(rho, thetas, U, C_bar, chunk_size=chunk_size)
            for m in self.members
        ) * (2.0 / float(K))
        dsig = (dv_num * denom[:, None] - v_num[:, None] * dc2) / (2.0 * sig[:, None] * (denom[:, None] ** 2))
        ds = (-self.lcb_kappa * active)[:, None] * dsig
        c_dot_m = cp.einsum("eij,eij->e", C_bar, M_dev)
        return ds * c_dot_m[:, None] + s[:, None] * G_bar

    def uncertainty(self, rho, thetas, U, chunk_size: int = 8192) -> np.ndarray:
        """Per-point relative ensemble standard deviation sigma_rel:(n,)."""
        K = len(self.members)
        Cs = [m.predict(rho, thetas, U, return_grad=False, chunk_size=chunk_size) for m in self.members]
        C_bar = sum(Cs) / float(K)
        v_num = sum(np.sum((Cm - C_bar) ** 2, axis=(1, 2)) for Cm in Cs) / float(K)
        c2 = np.sum(C_bar * C_bar, axis=(1, 2))
        return np.sqrt(v_num / np.maximum(c2, 1e-15))

    def evaluate(self, rho, thetas, U, C_true) -> Dict[str, float]:
        C_true = np.asarray(C_true, dtype=np.float64).reshape(-1, 6, 6)
        C_pred = self.predict(rho, thetas, U)
        e = _rel_frob(C_pred, C_true)
        e_inv = _rel_frob(np.linalg.inv(C_pred), np.linalg.inv(C_true))
        return dict(
            rel_mean=float(e.mean()),
            rel_median=float(np.median(e)),
            rel_p90=float(np.percentile(e, 90)),
            rel_max=float(e.max()),
            inv_rel_mean=float(e_inv.mean()),
            inv_rel_p90=float(np.percentile(e_inv, 90)),
            min_eig=float(np.min(np.linalg.eigvalsh(C_pred))),
        )

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, np.ndarray] = {
            "arch": np.array(self.arch),
            "n_members": np.array(len(self.members)),
            "lcb_kappa": np.array(self.lcb_kappa),
            "meta": np.array(json.dumps(self.meta)),
        }
        for i, m in enumerate(self.members):
            if hasattr(m, "to_state_dict"):
                payload.update(m.to_state_dict(prefix=f"m{i}_"))
            else:
                # Legacy global_mlp_v1 member
                payload.update({
                    f"m{i}_arch": np.array("global_mlp_v1"),
                    f"m{i}_W1": m.W1, f"m{i}_b1": m.b1,
                    f"m{i}_W2": m.W2, f"m{i}_b2": m.b2,
                    f"m{i}_W3": m.W3, f"m{i}_b3": m.b3,
                    f"m{i}_h1": np.array(m.h1), f"m{i}_h2": np.array(m.h2),
                    f"m{i}_scale": np.array(m.scale), f"m{i}_seed": np.array(m.seed),
                    f"m{i}_meta": np.array(json.dumps(m.meta)),
                })
        np.savez(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "EnsembleSurrogate7D":
        from .surrogate7d import SpinodoidSurrogate7D
        with np.load(path, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        n_m = int(data["n_members"])
        kappa = float(data["lcb_kappa"]) if "lcb_kappa" in data else 0.0
        meta = json.loads(str(data["meta"])) if "meta" in data else {}
        members = []
        for i in range(n_m):
            pref = f"m{i}_"
            march = str(data.get(f"{pref}arch", "global_mlp_v1"))
            if march == "local_residual_v2":
                members.append(LocalResidualSurrogate7D.from_state_dict(data, prefix=pref))
            else:
                m = SpinodoidSurrogate7D(hidden=(int(data[f"{pref}h1"]), int(data[f"{pref}h2"])),
                                         seed=int(data[f"{pref}seed"]))
                for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
                    setattr(m, k, np.array(data[f"{pref}{k}"], dtype=np.float64))
                m.scale = float(data[f"{pref}scale"])
                m.meta = json.loads(str(data[f"{pref}meta"])) if f"{pref}meta" in data else {}
                members.append(m)
        return cls(members=members, lcb_kappa=kappa, meta=meta)
