"""
7D data-driven spinodoid surrogate ("approach 1": orientation is a unit-cell
generation parameter).

    (rho, theta1, theta2, theta3, U in SO(3))  ->  full anisotropic 6x6 C^H
                                                   in the GLOBAL frame

trained directly on homogenized, explicitly rotated, strictly periodic RVEs
(`spinodoid_rve.generate_spinodoid_rve(..., periodic=True, alpha, beta, gamma)`).

Design choices
--------------
* Rotation enters through the sign-invariant nematic tensors of the three local
  cone axes, Q_k = u_k u_k^T with u_k = U[:, k]. This representation is smooth on
  all of SO(3) (no Euler gimbal lock, no quaternion double cover) and is exactly
  invariant to u_k -> -u_k (the cones are symmetric about +-u_k).
* Exact invariance under the 24-element octahedral relabelling group
  (theta, U) -> (P theta, U G): the same physical microstructure described with
  permuted/sign-flipped local axes. Sign flips are absorbed by Q_k; the remaining
  S3 permutations are enforced by Reynolds averaging over the 6 joint
  permutations of the (theta_k, Q_k) pairs.
* Strictly SPD output via a 21-entry Cholesky head with log-diagonal.
* Exact forward-mode derivatives w.r.t. rho, theta_k (per degree) and the left
  so(3) perturbation U <- exp([omega]_x) U (the RiemannianSO3Updater convention),
  so the model plugs directly into MMA + SO(3) optimization.

CLI
---
  py -3.13 -m spinodal_pytopo3d.surrogate7d build --n-train 1000 --n-test 64 --workers 22
  py -3.13 -m spinodal_pytopo3d.surrogate7d train
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from . import spinodal_material as sm

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB7D_PATH = REPO_ROOT / "materials" / "spinodoid_db7d_n32.npz"
DEFAULT_SURROGATE7D_PATH = REPO_ROOT / "materials" / "spinodoid_surrogate7d.npz"
DEFAULT_REPORT_DIR = REPO_ROOT / "spinodal_pytopo3d" / "results" / "surrogate7d"

N_FEAT = 22            # rho, theta1..3, Q1(6), Q2(6), Q3(6)
N_DIR = 7              # d/drho, d/dtheta1..3 (per deg), d/domega_x,y,z (per rad)
_PERMS = list(itertools.permutations((0, 1, 2)))
_TRIL = np.tril_indices(6)
_DIAG_POS = np.flatnonzero(_TRIL[0] == _TRIL[1])
_QPAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
_QSCALE = np.array([1.5, 1.5, 1.5, 2.0, 2.0, 2.0])
_QSHIFT = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0])
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _perm_feature_index(perm: Sequence[int]) -> np.ndarray:
    """Feature column index realising the joint permutation of (theta_k, Q_k)."""
    idx = [0] + [1 + perm[k] for k in range(3)]
    for k in range(3):
        idx += [4 + 6 * perm[k] + j for j in range(6)]
    return np.asarray(idx, dtype=np.int64)


_PERM_IDX = [_perm_feature_index(p) for p in _PERMS]


def _cross_axis(c: int, u: np.ndarray) -> np.ndarray:
    """e_c x u for a batch of vectors u:(n,3)."""
    out = np.zeros_like(u)
    if c == 0:
        out[:, 1] = -u[:, 2]; out[:, 2] = u[:, 1]
    elif c == 1:
        out[:, 0] = u[:, 2]; out[:, 2] = -u[:, 0]
    else:
        out[:, 0] = -u[:, 1]; out[:, 1] = u[:, 0]
    return out


def features7d(rho, thetas, U, need_tangent: bool = False):
    """Map physical inputs to the 22 network features (and their 7 tangents).

    rho:(n,), thetas:(n,3) degrees, U:(n,3,3) with local cone axis k = U[:, :, k].
    Returns F:(n,22) and, if requested, T:(n,7,22) = dF/d(rho, t1, t2, t3, w_x, w_y, w_z).
    """
    rho = np.asarray(rho, dtype=np.float64).ravel()
    th = np.asarray(thetas, dtype=np.float64).reshape(-1, 3)
    U = np.asarray(U, dtype=np.float64).reshape(-1, 3, 3)
    n = rho.size
    F = np.empty((n, N_FEAT), dtype=np.float64)
    F[:, 0] = (rho - 0.5) / 0.2
    F[:, 1:4] = (th - 45.0) / 45.0
    for k in range(3):
        u = U[:, :, k]
        for j, (a, b) in enumerate(_QPAIRS):
            F[:, 4 + 6 * k + j] = (u[:, a] * u[:, b] - _QSHIFT[j]) * _QSCALE[j]
    if not need_tangent:
        return F, None
    T = np.zeros((n, N_DIR, N_FEAT), dtype=np.float64)
    T[:, 0, 0] = 1.0 / 0.2
    for k in range(3):
        T[:, 1 + k, 1 + k] = 1.0 / 45.0
    for k in range(3):
        u = U[:, :, k]
        for c in range(3):
            du = _cross_axis(c, u)
            for j, (a, b) in enumerate(_QPAIRS):
                T[:, 4 + c, 4 + 6 * k + j] = (du[:, a] * u[:, b] + u[:, a] * du[:, b]) * _QSCALE[j]
    return F, T


def octahedral_group() -> np.ndarray:
    """The 24 proper signed-permutation matrices G (det = +1)."""
    out = []
    for perm in _PERMS:
        for signs in itertools.product((1.0, -1.0), repeat=3):
            G = np.zeros((3, 3))
            for k in range(3):
                G[perm[k], k] = signs[k]
            if np.linalg.det(G) > 0:
                out.append(G)
    return np.asarray(out)


def rotate_voigt_global(C_loc: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Analytic rotation used in the FEA: C_glob = N^T C_loc N, N = voigt(U^T)."""
    N = sm.rotation_voigt_from_U(np.asarray(U, dtype=np.float64).reshape(-1, 3, 3))[0]
    C = np.asarray(C_loc, dtype=np.float64).reshape(-1, 6, 6)
    return np.einsum("eki,ekl,elj->eij", N, C, N, optimize=True)


# ============================================================================ model
class SpinodoidSurrogate7D:
    """Strictly SPD, octahedral-invariant 7D surrogate C^H_global(rho, theta, U)."""

    def __init__(self, hidden: Tuple[int, int] = (64, 64), seed: int = 0):
        self.h1, self.h2 = int(hidden[0]), int(hidden[1])
        self.seed = int(seed)
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / N_FEAT), (N_FEAT, self.h1))
        self.b1 = np.zeros(self.h1)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / self.h1), (self.h1, self.h2))
        self.b2 = np.zeros(self.h2)
        self.W3 = rng.normal(0.0, 0.01 * np.sqrt(1.0 / self.h2), (self.h2, 21))
        self.b3 = np.zeros(21)
        self.b3[_DIAG_POS] = np.log(0.5)
        self.scale = 0.1
        self.meta: Dict = {}

    # ------------------------------------------------------------ parameters
    def _pack(self) -> np.ndarray:
        return np.concatenate([self.W1.ravel(), self.b1, self.W2.ravel(), self.b2,
                               self.W3.ravel(), self.b3])

    def _unpack(self, w: np.ndarray):
        h1, h2 = self.h1, self.h2
        p = 0
        self.W1 = w[p:p + N_FEAT * h1].reshape(N_FEAT, h1); p += N_FEAT * h1
        self.b1 = w[p:p + h1]; p += h1
        self.W2 = w[p:p + h1 * h2].reshape(h1, h2); p += h1 * h2
        self.b2 = w[p:p + h2]; p += h2
        self.W3 = w[p:p + h2 * 21].reshape(h2, 21); p += h2 * 21
        self.b3 = w[p:p + 21]
        if hasattr(self, "_gpu_w"):
            delattr(self, "_gpu_w")

    # ------------------------------------------------------------ forward
    def _forward(self, F: np.ndarray, T: Optional[np.ndarray] = None):
        """Raw (non-averaged) network: F:(n,22) [, T:(n,nd,22)] -> C [, dC:(n,nd,6,6)]."""
        a1 = np.tanh(F @ self.W1 + self.b1)
        a2 = np.tanh(a1 @ self.W2 + self.b2)
        Y = a2 @ self.W3 + self.b3
        n = F.shape[0]
        y_diag = Y[:, _DIAG_POS]
        ed = np.exp(np.clip(y_diag, -12.0, 6.0))
        m_clip = ((y_diag > -12.0) & (y_diag < 6.0)).astype(np.float64)
        Yl = Y.copy()
        Yl[:, _DIAG_POS] = ed
        L = np.zeros((n, 6, 6), dtype=np.float64)
        L[:, _TRIL[0], _TRIL[1]] = Yl
        C = self.scale * (L @ L.transpose(0, 2, 1))
        if T is None:
            return C, (a1, a2, L, ed, m_clip)
        nd = T.shape[1]
        dz1 = (T.reshape(n * nd, N_FEAT) @ self.W1).reshape(n, nd, self.h1)
        da1 = dz1 * (1.0 - a1 * a1)[:, None, :]
        dz2 = (da1.reshape(n * nd, self.h1) @ self.W2).reshape(n, nd, self.h2)
        da2 = dz2 * (1.0 - a2 * a2)[:, None, :]
        dY = (da2.reshape(n * nd, self.h2) @ self.W3).reshape(n, nd, 21)
        dY[:, :, _DIAG_POS] *= (ed * m_clip)[:, None, :]
        dL = np.zeros((n, nd, 6, 6), dtype=np.float64)
        dL[:, :, _TRIL[0], _TRIL[1]] = dY
        X = dL @ L.transpose(0, 2, 1)[:, None, :, :]
        dC = self.scale * (X + X.transpose(0, 1, 3, 2))
        return C, dC

    def predict(self, rho, thetas, U, return_grad: bool = False, chunk_size: int = 8192):
        """Exactly octahedral-invariant, strictly SPD global C^H:(n,6,6).

        With `return_grad=True` also returns dC:(n,7,6,6) w.r.t.
        (rho, theta1, theta2, theta3 [per degree], omega_x, omega_y, omega_z [per rad]).
        """
        rho = np.asarray(rho, dtype=np.float64).ravel()
        th = np.asarray(thetas, dtype=np.float64).reshape(-1, 3)
        U = np.asarray(U, dtype=np.float64).reshape(-1, 3, 3)
        n = rho.size
        C_out = np.empty((n, 6, 6), dtype=np.float64)
        dC_out = np.empty((n, N_DIR, 6, 6), dtype=np.float64) if return_grad else None
        for s0 in range(0, n, chunk_size):
            s1 = min(s0 + chunk_size, n)
            F, T = features7d(rho[s0:s1], th[s0:s1], U[s0:s1], need_tangent=return_grad)
            Cs = np.zeros((s1 - s0, 6, 6))
            dCs = np.zeros((s1 - s0, N_DIR, 6, 6)) if return_grad else None
            for idx in _PERM_IDX:
                if return_grad:
                    Cp, dCp = self._forward(F[:, idx], T[:, :, idx])
                    dCs += dCp
                else:
                    Cp, _ = self._forward(F[:, idx])
                Cs += Cp
            C_out[s0:s1] = Cs / 6.0
            if return_grad:
                dC_out[s0:s1] = dCs / 6.0
        return (C_out, dC_out) if return_grad else C_out

    def contract_grad(self, rho, thetas, U, M: np.ndarray, chunk_size: int = 8192) -> np.ndarray:
        """Memory-lean <dC/dx_d, M_e> for every element e and direction d -> (n, 7).

        Used by the FEA: dc/dx_d = -E_e * <dC/dx_d, sum_g eps_g eps_g^T>.
        """
        rho = np.asarray(rho, dtype=np.float64).ravel()
        th = np.asarray(thetas, dtype=np.float64).reshape(-1, 3)
        U = np.asarray(U, dtype=np.float64).reshape(-1, 3, 3)
        M = np.asarray(M, dtype=np.float64).reshape(-1, 6, 6)
        n = rho.size
        G = np.empty((n, N_DIR), dtype=np.float64)
        for s0 in range(0, n, chunk_size):
            s1 = min(s0 + chunk_size, n)
            F, T = features7d(rho[s0:s1], th[s0:s1], U[s0:s1], need_tangent=True)
            Gs = np.zeros((s1 - s0, N_DIR))
            Ms = M[s0:s1]
            for idx in _PERM_IDX:
                _, dCp = self._forward(F[:, idx], T[:, :, idx])
                Gs += np.einsum("ndij,nij->nd", dCp, Ms, optimize=True)
            G[s0:s1] = Gs / 6.0
        return G

    # ------------------------------------------------------------ training
    def fit(self, rho, thetas, U, C, wd: float = 1e-5, maxiter: int = 4000,
            verbose: bool = True) -> Dict[str, float]:
        """L-BFGS-B fit on the 6x S3-augmented data with exact backpropagation.

        Loss = mean_i w_i ||C_pred - C_i||_F^2 + wd ||W||^2,
        w_i ~ 1/(||C_i||^2 + eps^2) (relative error, balanced over densities).
        """
        t0 = time.perf_counter()
        F, _ = features7d(rho, thetas, U)
        C = np.asarray(C, dtype=np.float64).reshape(-1, 6, 6)
        Fa = np.concatenate([F[:, idx] for idx in _PERM_IDX], axis=0)
        Ca = np.tile(C, (len(_PERM_IDX), 1, 1))
        N = Fa.shape[0]
        self.scale = float(np.median(np.trace(C, axis1=1, axis2=2)) / 6.0)
        L0 = np.linalg.cholesky(np.mean(C, axis=0) / self.scale)
        y0 = L0[_TRIL].copy()
        y0[_DIAG_POS] = np.log(y0[_DIAG_POS])
        self.b3 = y0
        cn2 = np.sum(Ca * Ca, axis=(1, 2))
        eps2 = (0.05 * float(np.median(np.sqrt(cn2)))) ** 2
        w = 1.0 / (cn2 + eps2)
        w /= float(np.mean(w))

        def loss_grad(wv):
            self._unpack(wv)
            Cp, (a1, a2, L, ed, m_clip) = self._forward(Fa)
            R = Cp - Ca
            loss = float(np.mean(w * np.sum(R * R, axis=(1, 2))))
            loss += wd * float(np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2) + np.sum(self.W3 ** 2))
            G = (2.0 / N) * w[:, None, None] * R
            dLm = 2.0 * self.scale * (G @ L)
            dY = dLm[:, _TRIL[0], _TRIL[1]]
            dY[:, _DIAG_POS] *= ed * m_clip
            dW3 = a2.T @ dY + 2.0 * wd * self.W3
            db3 = dY.sum(0)
            dz2 = (dY @ self.W3.T) * (1.0 - a2 * a2)
            dW2 = a1.T @ dz2 + 2.0 * wd * self.W2
            db2 = dz2.sum(0)
            dz1 = (dz2 @ self.W2.T) * (1.0 - a1 * a1)
            dW1 = Fa.T @ dz1 + 2.0 * wd * self.W1
            db1 = dz1.sum(0)
            return loss, np.concatenate([dW1.ravel(), db1, dW2.ravel(), db2, dW3.ravel(), db3])

        res = minimize(loss_grad, self._pack(), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=int(maxiter), maxfun=2 * int(maxiter),
                                    ftol=1e-13, gtol=1e-9))
        self._unpack(res.x)
        m = self.evaluate(rho, thetas, U, C)
        m.update(loss=float(res.fun), nit=int(res.nit), sec=float(time.perf_counter() - t0))
        if verbose:
            print(f"[s7d] fit hidden=({self.h1},{self.h2}) wd={wd:.0e}: {res.nit} it, "
                  f"{m['sec']:.1f}s | train rel-Frob mean {100*m['rel_mean']:.2f}%", flush=True)
        return m

    def evaluate(self, rho, thetas, U, C_true) -> Dict[str, float]:
        C_pred = self.predict(rho, thetas, U)
        e = rel_frob(C_pred, C_true)
        return dict(rel_mean=float(e.mean()), rel_median=float(np.median(e)),
                    rel_p90=float(np.percentile(e, 90)), rel_max=float(e.max()),
                    min_eig=float(np.min(np.linalg.eigvalsh(C_pred))))

    # ------------------------------------------------------------ GPU inference
    def _ensure_gpu_weights(self):
        import cupy as cp
        if not hasattr(self, "_gpu_w"):
            self._gpu_w = (
                cp.asarray(self.W1, dtype=cp.float64),
                cp.asarray(self.b1, dtype=cp.float64),
                cp.asarray(self.W2, dtype=cp.float64),
                cp.asarray(self.b2, dtype=cp.float64),
                cp.asarray(self.W3, dtype=cp.float64),
                cp.asarray(self.b3, dtype=cp.float64),
                [cp.asarray(idx, dtype=cp.int32) for idx in _PERM_IDX],
                cp.asarray(_TRIL[0], dtype=cp.int32),
                cp.asarray(_TRIL[1], dtype=cp.int32),
                cp.asarray(_DIAG_POS, dtype=cp.int32),
            )
        return self._gpu_w

    @staticmethod
    def _features7d_gpu(rho_g, th_g, U_g, need_tangent: bool = False):
        import cupy as cp
        n = int(rho_g.size)
        F = cp.empty((n, N_FEAT), dtype=cp.float64)
        F[:, 0] = (rho_g - 0.5) / 0.2
        F[:, 1:4] = (th_g - 45.0) / 45.0
        for k in range(3):
            u = U_g[:, :, k]
            for j, (a, b) in enumerate(_QPAIRS):
                F[:, 4 + 6 * k + j] = (u[:, a] * u[:, b] - _QSHIFT[j]) * _QSCALE[j]
        if not need_tangent:
            return F, None
        T = cp.zeros((n, N_DIR, N_FEAT), dtype=cp.float64)
        T[:, 0, 0] = 1.0 / 0.2
        for k in range(3):
            T[:, 1 + k, 1 + k] = 1.0 / 45.0
        for k in range(3):
            u = U_g[:, :, k]
            du_axes = (
                cp.stack([cp.zeros(n, dtype=cp.float64), -u[:, 2], u[:, 1]], axis=1),
                cp.stack([u[:, 2], cp.zeros(n, dtype=cp.float64), -u[:, 0]], axis=1),
                cp.stack([-u[:, 1], u[:, 0], cp.zeros(n, dtype=cp.float64)], axis=1),
            )
            for c, du in enumerate(du_axes):
                for j, (a, b) in enumerate(_QPAIRS):
                    T[:, 4 + c, 4 + 6 * k + j] = (du[:, a] * u[:, b] + u[:, a] * du[:, b]) * _QSCALE[j]
        return F, T

    def _forward_gpu(self, F_g, T_g=None):
        import cupy as cp
        W1, b1, W2, b2, W3, b3, _, tr0, tr1, dpos = self._ensure_gpu_weights()
        a1 = cp.tanh(F_g @ W1 + b1)
        a2 = cp.tanh(a1 @ W2 + b2)
        Y = a2 @ W3 + b3
        n = int(F_g.shape[0])
        y_diag = Y[:, dpos]
        ed = cp.exp(cp.clip(y_diag, -12.0, 6.0))
        m_clip = ((y_diag > -12.0) & (y_diag < 6.0)).astype(cp.float64)
        Yl = Y.copy()
        Yl[:, dpos] = ed
        L = cp.zeros((n, 6, 6), dtype=cp.float64)
        L[:, tr0, tr1] = Yl
        C = self.scale * (L @ L.transpose(0, 2, 1))
        if T_g is None:
            return C, None
        nd = int(T_g.shape[1])
        dz1 = (T_g.reshape(n * nd, N_FEAT) @ W1).reshape(n, nd, self.h1)
        da1 = dz1 * (1.0 - a1 * a1)[:, None, :]
        dz2 = (da1.reshape(n * nd, self.h1) @ W2).reshape(n, nd, self.h2)
        da2 = dz2 * (1.0 - a2 * a2)[:, None, :]
        dY = (da2.reshape(n * nd, self.h2) @ W3).reshape(n, nd, 21)
        dY[:, :, dpos] *= (ed * m_clip)[:, None, :]
        dL = cp.zeros((n, nd, 6, 6), dtype=cp.float64)
        dL[:, :, tr0, tr1] = dY
        X = dL @ L.transpose(0, 2, 1)[:, None, :, :]
        dC = self.scale * (X + X.transpose(0, 1, 3, 2))
        return C, dC

    def predict_gpu(self, rho, thetas, U, return_grad: bool = False, chunk_size: int = 8192):
        """GPU-resident (CuPy FP64) exact octahedral-invariant 7D surrogate
        inference (and optional 7D Jacobian); matches CPU `predict()` to <1e-13."""
        import cupy as cp
        _, _, _, _, _, _, perm_g, _, _, _ = self._ensure_gpu_weights()
        rho_g = cp.asarray(rho, dtype=cp.float64).ravel()
        th_g = cp.asarray(thetas, dtype=cp.float64).reshape(-1, 3)
        U_g = cp.asarray(U, dtype=cp.float64).reshape(-1, 3, 3)
        n = int(rho_g.size)
        C_out = cp.empty((n, 6, 6), dtype=cp.float64)
        dC_out = cp.empty((n, N_DIR, 6, 6), dtype=cp.float64) if return_grad else None
        for s0 in range(0, n, chunk_size):
            s1 = min(s0 + chunk_size, n)
            F_g, T_g = self._features7d_gpu(
                rho_g[s0:s1], th_g[s0:s1], U_g[s0:s1], need_tangent=return_grad
            )
            Cs = cp.zeros((s1 - s0, 6, 6), dtype=cp.float64)
            dCs = cp.zeros((s1 - s0, N_DIR, 6, 6), dtype=cp.float64) if return_grad else None
            for idx_g in perm_g:
                if return_grad:
                    Cp, dCp = self._forward_gpu(F_g[:, idx_g], T_g[:, :, idx_g])
                    dCs += dCp
                else:
                    Cp, _ = self._forward_gpu(F_g[:, idx_g])
                Cs += Cp
            C_out[s0:s1] = Cs * (1.0 / 6.0)
            if return_grad:
                dC_out[s0:s1] = dCs * (1.0 / 6.0)
        return (C_out, dC_out) if return_grad else C_out

    def contract_grad_gpu(self, rho, thetas, U, M_g, chunk_size: int = 8192):
        """GPU-resident memory-lean `<dC/dx_d, M_e>` -> CuPy `(n, 7)`."""
        import cupy as cp
        _, _, _, _, _, _, perm_g, _, _, _ = self._ensure_gpu_weights()
        rho_g = cp.asarray(rho, dtype=cp.float64).ravel()
        th_g = cp.asarray(thetas, dtype=cp.float64).reshape(-1, 3)
        U_g = cp.asarray(U, dtype=cp.float64).reshape(-1, 3, 3)
        M_dev = cp.asarray(M_g, dtype=cp.float64).reshape(-1, 6, 6)
        n = int(rho_g.size)
        G_out = cp.empty((n, N_DIR), dtype=cp.float64)
        for s0 in range(0, n, chunk_size):
            s1 = min(s0 + chunk_size, n)
            F_g, T_g = self._features7d_gpu(
                rho_g[s0:s1], th_g[s0:s1], U_g[s0:s1], need_tangent=True
            )
            Gs = cp.zeros((s1 - s0, N_DIR), dtype=cp.float64)
            Ms = M_dev[s0:s1]
            for idx_g in perm_g:
                _, dCp = self._forward_gpu(F_g[:, idx_g], T_g[:, :, idx_g])
                Gs += cp.einsum("ndij,nij->nd", dCp, Ms)
            G_out[s0:s1] = Gs * (1.0 / 6.0)
        return G_out

    # ------------------------------------------------------------ io
    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, W3=self.W3, b3=self.b3,
                 h1=self.h1, h2=self.h2, scale=self.scale, seed=self.seed,
                 meta=np.array(json.dumps(self.meta)))

    @classmethod
    def load(cls, path: str | Path) -> "SpinodoidSurrogate7D":
        d = np.load(path, allow_pickle=False)
        m = cls(hidden=(int(d["h1"]), int(d["h2"])), seed=int(d["seed"]))
        m.W1, m.b1, m.W2, m.b2, m.W3, m.b3 = (np.array(d[k], dtype=np.float64)
                                              for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
        m.scale = float(d["scale"])
        m.meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
        return m


def rel_frob(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.linalg.norm(A - B, axis=(-2, -1)) / np.maximum(np.linalg.norm(B, axis=(-2, -1)), 1e-15)


# ============================================================================ database
_CLASSIC = ((90.0, 90.0, 90.0), (30.0, 30.0, 30.0), (30.0, 30.0, 0.0), (0.0, 30.0, 0.0))


def _haar_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def sample_design_7d(i: int, seed: int, sum_min: float = 25.0):
    """Deterministic per-index design point (prefix-stable when n grows)."""
    rng = np.random.default_rng([int(seed), int(i)])
    rho = float(rng.uniform(0.3, 0.7))
    while True:
        mode = rng.random()
        if mode < 0.10:
            t = rng.permutation(np.array(_CLASSIC[int(rng.integers(4))]))
        elif mode < 0.30:
            t = rng.permutation(np.array([0.0, rng.uniform(0.0, 90.0), rng.uniform(15.0, 90.0)]))
        elif mode < 0.40:
            t = rng.permutation(np.array([0.0, 0.0, rng.uniform(25.0, 90.0)]))
        else:
            t = rng.uniform(0.0, 90.0, size=3)
        if float(np.sum(t)) >= sum_min:
            break
    return rho, np.asarray(t, dtype=np.float64), _haar_rotation(rng)


def _rve_worker(task):
    (gname, i, r, rho, t, U, seed, res, k, leak, E_void, tol) = task
    from .homogenization import homogenize_rve
    from .spinodoid_rve import generate_spinodoid_rve
    a, b, g = (float(v[0]) for v in sm.rot3_to_euler(U[None]))
    err = float(np.max(np.abs(sm.euler_to_rot3([a], [b], [g])[0] - U)))
    if err > 1e-8:
        raise RuntimeError(f"Euler round-trip failed ({err:.2e})")
    _, vox = generate_spinodoid_rve(
        rho, float(t[0]), float(t[1]), float(t[2]), alpha=a, beta=b, gamma=g,
        resolution=res, wavenumber=k, seed=seed, leakage=leak,
        periodic=True, exact_density=True,
    )
    C = homogenize_rve(vox, E_solid=1.0, nu=0.3, E_void=E_void, solver="fft_pcg",
                       tol=tol, maxiter=400)
    return gname, i, r, 0.5 * (C + C.T)


def build_db7d(out_npz: str | Path = DEFAULT_DB7D_PATH, n_train: int = 1000, n_test: int = 64,
               train_reps: int = 2, test_reps: int = 4, resolution: int = 32,
               wavenumber: float = 5.5, leakage: float = 0.15, E_void: float = 1e-4,
               tol: float = 1e-6, workers: Optional[int] = None, seed: int = 2027,
               log_every: int = 25) -> Dict:
    """Homogenize rotated periodic RVEs for the 7D database (checkpointed, resumable,
    and prefix-extendable: growing `n_train` reuses all finished samples).

    Groups: `train` (rotated), `test` (rotated, held out) and `test_unrot`
    (the same test designs at U = I, for the analytic-rotation oracle).
    """
    out = Path(out_npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = out.with_name(out.stem + ".ckpt.npz")
    gdef = {
        "train": (n_train, train_reps, seed, True),
        "test": (n_test, test_reps, seed + 7919, True),
        "test_unrot": (n_test, test_reps, seed + 7919, False),
    }
    gid = {"train": 1, "test": 2, "test_unrot": 3}
    designs, C_g, done_g = {}, {}, {}
    for g, (n, reps, gseed, rotated) in gdef.items():
        pts = [sample_design_7d(i, gseed) for i in range(n)]
        X = np.array([[p[0], *p[1]] for p in pts]) if n else np.zeros((0, 4))
        if rotated:
            Us = np.array([p[2] for p in pts]) if n else np.zeros((0, 3, 3))
        else:
            Us = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
        designs[g] = (X, Us)
        C_g[g] = np.zeros((n, reps, 6, 6))
        done_g[g] = np.zeros((n, reps), dtype=bool)
    meta_ckpt = dict(
        resolution=int(resolution),
        wavenumber=float(wavenumber),
        leakage=float(leakage),
        E_void=float(E_void),
        seed=int(seed),
    )
    if ckpt.exists():
        with np.load(ckpt) as ck:
            for k, want in meta_ckpt.items():
                if k in ck.files:
                    got = ck[k].item()
                    mismatch = (
                        int(got) != want if isinstance(want, int)
                        else not np.isclose(float(got), want, rtol=1e-12, atol=1e-15)
                    )
                    if mismatch:
                        raise ValueError(
                            f"Checkpoint {ckpt} parameter mismatch for '{k}': "
                            f"checkpoint has {got!r}, requested {want!r}. "
                            "Remove the checkpoint or use a different output path."
                        )
            for g in gdef:
                if f"C_{g}" in ck.files:
                    Cold, dold = ck[f"C_{g}"], ck[f"done_{g}"]
                    if Cold.shape[1] == C_g[g].shape[1]:
                        m = min(Cold.shape[0], C_g[g].shape[0])
                        C_g[g][:m] = Cold[:m]
                        done_g[g][:m] = dold[:m]
        print(f"[db7d] resumed " + ", ".join(f"{g}={int(done_g[g].sum())}/{done_g[g].size}"
                                             for g in gdef), flush=True)

    tasks = []
    for g, (n, reps, gseed, rotated) in gdef.items():
        X, Us = designs[g]
        for i in range(n):
            for r in range(reps):
                if done_g[g][i, r]:
                    continue
                U = Us[i] if rotated else np.eye(3)
                rseed = int((gid[g] * 1_000_003 + 101 * i + 7 * r + seed) % (2 ** 31 - 1))
                tasks.append((g, i, r, float(X[i, 0]), X[i, 1:4].copy(), U.copy(), rseed,
                              resolution, wavenumber, leakage, E_void, tol))
    n_tot = sum(d.size for d in done_g.values())
    n_done0 = n_tot - len(tasks)
    workers = int(workers or max(1, (os.cpu_count() or 2) - 4))
    print(f"[db7d] {len(tasks)} homogenizations pending ({n_done0}/{n_tot} done) | "
          f"N={resolution}^3, k={wavenumber}, workers={workers}", flush=True)

    def _save_ckpt():
        tmp = ckpt.with_name(ckpt.stem + ".tmp.npz")
        np.savez(
            tmp,
            **meta_ckpt,
            **{f"C_{g}": C_g[g] for g in gdef},
            **{f"done_{g}": done_g[g] for g in gdef},
        )
        os.replace(tmp, ckpt)

    t0 = time.perf_counter()
    if tasks:
        old_env = {k: os.environ.get(k) for k in _THREAD_VARS}
        for k in _THREAD_VARS:
            os.environ[k] = "1"
        try:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_rve_worker, t) for t in tasks]
                for cnt, f in enumerate(as_completed(futs), start=1):
                    g, i, r, Cm = f.result()
                    C_g[g][i, r] = Cm
                    done_g[g][i, r] = True
                    if cnt % log_every == 0 or cnt == len(tasks):
                        _save_ckpt()
                        el = time.perf_counter() - t0
                        eta = el / cnt * (len(tasks) - cnt)
                        print(f"[db7d] {n_done0 + cnt:6d}/{n_tot} | {el:8.1f}s | ETA {eta:8.1f}s",
                              flush=True)
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    _save_ckpt()

    payload = dict(resolution=resolution, wavenumber=wavenumber, leakage=leakage,
                   E_void=E_void, seed=seed, train_reps=train_reps, test_reps=test_reps)
    for g in gdef:
        X, Us = designs[g]
        payload[f"X_{g}"] = X
        payload[f"U_{g}"] = Us
        payload[f"C_{g}_reps"] = C_g[g]
        payload[f"C_{g}"] = C_g[g].mean(axis=1) if C_g[g].shape[0] else C_g[g][:, 0]
    np.savez(out, **payload)
    if ckpt.exists():
        ckpt.unlink()
    print(f"[db7d] saved {out} in {time.perf_counter() - t0:.1f}s", flush=True)
    return payload


# ============================================================================ train / eval
def _select_and_fit(rho, th, U, C, hidden_grid, wd_grid, maxiter, seed, verbose=True):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(rho.size)
    nv = max(8, int(0.15 * rho.size))
    va, tr = idx[:nv], idx[nv:]
    best = None
    for hidden in hidden_grid:
        for wd in wd_grid:
            m = SpinodoidSurrogate7D(hidden=hidden, seed=seed)
            m.fit(rho[tr], th[tr], U[tr], C[tr], wd=wd, maxiter=maxiter, verbose=False)
            e = m.evaluate(rho[va], th[va], U[va], C[va])["rel_mean"]
            if verbose:
                print(f"[s7d] select hidden={hidden} wd={wd:.0e}: val rel-Frob {100*e:.2f}%", flush=True)
            if best is None or e < best[0]:
                best = (e, hidden, wd)
    m = SpinodoidSurrogate7D(hidden=best[1], seed=seed)
    m.fit(rho, th, U, C, wd=best[2], maxiter=maxiter, verbose=verbose)
    m.meta.update(hidden=list(best[1]), wd=best[2], val_rel_mean=best[0])
    return m


def train_and_evaluate(db_path: str | Path = DEFAULT_DB7D_PATH,
                       out_model: str | Path = DEFAULT_SURROGATE7D_PATH,
                       report_dir: str | Path = DEFAULT_REPORT_DIR,
                       hidden_grid=((64, 64), (96, 96)), wd_grid=(2e-7, 1e-6, 1e-5),
                       maxiter: int = 5000, seed: int = 0, learning_curve: bool = True) -> Dict:
    from .continuous_fea import DEFAULT_SURROGATE_PATH
    from .surrogate import SpinodoidSurrogate

    d = np.load(db_path)
    Xtr, Utr, Ctr = d["X_train"], d["U_train"], d["C_train"]
    Xte, Ute, Cte, Cte_r = d["X_test"], d["U_test"], d["C_test"], d["C_test_reps"]
    Cun = d["C_test_unrot"]
    if Cte_r.shape[1] >= 2:
        h = Cte_r.shape[1] // 2
        truth_noise = rel_frob(Cte_r[:, :h].mean(1), Cte_r[:, h:].mean(1)) / 2.0
        truth_noise_mean = float(truth_noise.mean())
    else:
        truth_noise = np.full(Cte.shape[0], np.nan, dtype=np.float64)
        truth_noise_mean = None

    sur4 = SpinodoidSurrogate.load(DEFAULT_SURROGATE_PATH)
    C4 = sur4.predict(Xte[:, 0], Xte[:, 1], Xte[:, 2], Xte[:, 3])
    err_4d = rel_frob(rotate_voigt_global(C4, Ute), Cte)
    err_oracle = rel_frob(rotate_voigt_global(Cun, Ute), Cte)

    curve = []
    n_full = Xtr.shape[0]
    sizes = sorted({max(100, n_full // 4), max(200, n_full // 2), n_full}) if learning_curve else [n_full]
    sizes = [s for s in sizes if s <= n_full]
    model = None
    for s in sizes:
        m = _select_and_fit(Xtr[:s, 0], Xtr[:s, 1:4], Utr[:s], Ctr[:s], hidden_grid, wd_grid,
                            maxiter, seed, verbose=(s == n_full))
        e = rel_frob(m.predict(Xte[:, 0], Xte[:, 1:4], Ute), Cte)
        curve.append(dict(n_points=int(s), n_solves=int(s * d["C_train_reps"].shape[1]),
                          mean=float(e.mean()), median=float(np.median(e)),
                          p90=float(np.percentile(e, 90)), hidden=m.meta["hidden"], wd=m.meta["wd"]))
        print(f"[s7d] n_train={s:5d} | 7D test rel-Frob mean {100*e.mean():.2f}% "
              f"median {100*np.median(e):.2f}% p90 {100*np.percentile(e, 90):.2f}%", flush=True)
        model = m
    err_7d = rel_frob(model.predict(Xte[:, 0], Xte[:, 1:4], Ute), Cte)

    # Global-rotation consistency: physics requires C(Q U) = Q * C(U)
    rng = np.random.default_rng(seed + 11)
    Q = np.array([_haar_rotation(rng) for _ in range(Xte.shape[0])])
    C_U = model.predict(Xte[:, 0], Xte[:, 1:4], Ute)
    C_QU = model.predict(Xte[:, 0], Xte[:, 1:4], Q @ Ute)
    eqv = rel_frob(C_QU, rotate_voigt_global(C_U, Q))

    model.meta.update(db=str(Path(db_path).name), n_train=int(n_full),
                      test_rel_mean=float(err_7d.mean()))
    model.save(out_model)
    report = dict(
        n_train=int(n_full), n_test=int(Xte.shape[0]),
        truth_noise_mean=truth_noise_mean,
        surrogate7d=dict(mean=float(err_7d.mean()), median=float(np.median(err_7d)),
                         p90=float(np.percentile(err_7d, 90)), max=float(err_7d.max())),
        surrogate4d_rotated=dict(mean=float(err_4d.mean()), median=float(np.median(err_4d)),
                                 p90=float(np.percentile(err_4d, 90)), max=float(err_4d.max())),
        oracle_rotation=dict(mean=float(err_oracle.mean()), median=float(np.median(err_oracle)),
                             p90=float(np.percentile(err_oracle, 90))),
        equivariance_violation=dict(mean=float(eqv.mean()), max=float(eqv.max())),
        learning_curve=curve, model=model.meta,
    )
    rd = Path(report_dir)
    rd.mkdir(parents=True, exist_ok=True)
    with open(rd / "train_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    np.savez(rd / "test_errors.npz", err_7d=err_7d, err_4d=err_4d, err_oracle=err_oracle,
             truth_noise=truth_noise, eqv=eqv, X_test=Xte)
    tn_str = f"{100*truth_noise_mean:.2f}%" if truth_noise_mean is not None else "n/a"
    print(f"[s7d] held-out rotated test ({Xte.shape[0]} RVEs, {Cte_r.shape[1]}-realization truth noise "
          f"{tn_str}):\n"
          f"      7D surrogate          : {100*err_7d.mean():.2f}% (median {100*np.median(err_7d):.2f}%)\n"
          f"      4D surrogate + N^T C N: {100*err_4d.mean():.2f}% (median {100*np.median(err_4d):.2f}%)\n"
          f"      oracle (homog. C0 rot): {100*err_oracle.mean():.2f}%\n"
          f"      7D global-rotation equivariance violation: mean {100*eqv.mean():.2f}%, "
          f"max {100*eqv.max():.2f}%\n[s7d] saved {out_model}", flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default=str(DEFAULT_DB7D_PATH))
    b.add_argument("--n-train", type=int, default=1000)
    b.add_argument("--n-test", type=int, default=64)
    b.add_argument("--train-reps", type=int, default=2)
    b.add_argument("--test-reps", type=int, default=4)
    b.add_argument("--resolution", type=int, default=32)
    b.add_argument("--wavenumber", type=float, default=5.5)
    b.add_argument("--workers", type=int, default=None)
    b.add_argument("--seed", type=int, default=2027)
    t = sub.add_parser("train")
    t.add_argument("--db", default=str(DEFAULT_DB7D_PATH))
    t.add_argument("--out", default=str(DEFAULT_SURROGATE7D_PATH))
    t.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    t.add_argument("--maxiter", type=int, default=4000)
    t.add_argument("--no-curve", action="store_true")
    args = p.parse_args()
    if args.cmd == "build":
        build_db7d(args.out, n_train=args.n_train, n_test=args.n_test, train_reps=args.train_reps,
                   test_reps=args.test_reps, resolution=args.resolution,
                   wavenumber=args.wavenumber, workers=args.workers, seed=args.seed)
    else:
        train_and_evaluate(args.db, args.out, args.report_dir, maxiter=args.maxiter,
                           learning_curve=not args.no_curve)


if __name__ == "__main__":
    main()
