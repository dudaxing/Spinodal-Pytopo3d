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
    def load(cls, path: str | Path):
        with np.load(path, allow_pickle=False) as d:
            arch = str(d["arch"]) if "arch" in d.files else "global_mlp_v1"
            if arch == "local_residual_v2":
                from .surrogate7d_v2 import LocalResidualSurrogate7D
                return LocalResidualSurrogate7D.from_state_dict({k: d[k] for k in d.files})
            if arch == "ensemble_v1":
                from .surrogate7d_v2 import EnsembleSurrogate7D
                return EnsembleSurrogate7D.load(path)
            m = cls(hidden=(int(d["h1"]), int(d["h2"])), seed=int(d["seed"]))
            m.W1, m.b1, m.W2, m.b2, m.W3, m.b3 = (np.array(d[k], dtype=np.float64)
                                                  for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
            m.scale = float(d["scale"])
            m.meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
            return m


from .surrogate7d_v2 import EnsembleSurrogate7D, LocalResidualSurrogate7D, cubic_features_7d  # noqa: E402,F401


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


def sample_design_7d(i: int, seed: int, sum_min: float = 25.0, sampling: str = "legacy",
                     smooth_cone: float = 0.0):
    """Deterministic per-index design point (prefix-stable when n grows).

    `sampling="opt_focused"` concentrates samples on the sharp lamellar/columnar
    cone boundaries and both low/high density ends where topology optimization
    actively operates, while preserving full simplex coverage. When
    `smooth_cone <= 0.0` (hard-cone periodic lattice), near-zero cone angles in
    the `(0.25, 12)` deg gap are avoided because discrete lattice quantization
    over-predicts stiffness relative to the continuous smooth-cone embedding.
    """
    rng = np.random.default_rng([int(seed), int(i)])
    if sampling == "opt_focused":
        u_rho = rng.random()
        if u_rho < 0.30:
            rho = float(rng.uniform(0.30, 0.45))
        elif u_rho < 0.70:
            rho = float(rng.uniform(0.55, 0.70))
        else:
            rho = float(rng.uniform(0.45, 0.55))
        while True:
            mode = rng.random()
            if mode < 0.10:
                t = rng.permutation(np.array(_CLASSIC[int(rng.integers(4))]))
            elif mode < 0.25:
                # Sharp pure lamellar (2 zero angles)
                t = rng.permutation(np.array([0.0, 0.0, rng.uniform(25.0, 60.0)]))
            elif mode < 0.50:
                # Sharp pure columnar (1 zero angle)
                t = rng.permutation(np.array([0.0, rng.uniform(15.0, 55.0), rng.uniform(15.0, 55.0)]))
            elif mode < 0.62 and smooth_cone > 0.0:
                # Near-boundary lamellar/columnar (only when smooth_cone matches embedding!)
                if rng.random() < 0.5:
                    t = rng.permutation(np.array([rng.uniform(0.0, 6.0), rng.uniform(0.0, 6.0), rng.uniform(25.0, 55.0)]))
                else:
                    t = rng.permutation(np.array([rng.uniform(0.0, 6.0), rng.uniform(15.0, 55.0), rng.uniform(15.0, 55.0)]))
            else:
                t = rng.uniform(15.0 if smooth_cone <= 0.0 else 0.0, 90.0, size=3)
            if float(np.sum(t)) >= sum_min:
                break
        return rho, np.asarray(t, dtype=np.float64), _haar_rotation(rng)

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
    if len(task) == 12:
        (gname, i, r, rho, t, U, seed, res, k, leak, E_void, tol) = task
        solver, smooth_cone = "fft_pcg", 0.0
    else:
        (gname, i, r, rho, t, U, seed, res, k, leak, E_void, tol, solver, smooth_cone) = task
    from .homogenization import homogenize_rve
    from .spinodoid_rve import generate_spinodoid_rve
    a, b, g = (float(v[0]) for v in sm.rot3_to_euler(U[None]))
    err = float(np.max(np.abs(sm.euler_to_rot3([a], [b], [g])[0] - U)))
    if err > 1e-8:
        raise RuntimeError(f"Euler round-trip failed ({err:.2e})")
    _, vox = generate_spinodoid_rve(
        rho, float(t[0]), float(t[1]), float(t[2]), alpha=a, beta=b, gamma=g,
        resolution=res, wavenumber=k, seed=seed, leakage=leak,
        periodic=True, exact_density=True, smooth_cone=smooth_cone,
    )
    C = homogenize_rve(vox, E_solid=1.0, nu=0.3, E_void=E_void, solver=solver,
                       tol=tol, maxiter=400)
    return gname, i, r, 0.5 * (C + C.T)


def build_db7d(out_npz: str | Path = DEFAULT_DB7D_PATH, n_train: int = 1000, n_test: int = 64,
               train_reps: int = 2, test_reps: int = 4, resolution: int = 32,
               wavenumber: float = 5.5, leakage: float = 0.15, E_void: float = 1e-4,
               tol: float = 1e-6, workers: Optional[int] = None, seed: int = 2027,
               log_every: int = 25, solver: str = "fft_pcg",
               low_rho_reps: Optional[int] = None, low_rho_cutoff: float = 0.45,
               sampling: str = "legacy", smooth_cone: float = 0.0) -> Dict:
    """Homogenize rotated periodic RVEs for the 7D database (checkpointed, resumable,
    and prefix-extendable: growing `n_train` reuses all finished samples).

    Groups: `train` (rotated), `test` (rotated, held out) and `test_unrot`
    (the same test designs at U = I, for the analytic-rotation oracle).
    Supports `solver="fft_pcg_gpu"` (in-process CuPy GPU FFT-PCG), extra
    realizations for low-density samples (`low_rho_reps`), and
    `sampling="opt_focused"` for boundary-enriched training coverage.
    """
    out = Path(out_npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = out.with_name(out.stem + ".ckpt.npz")
    max_tr_reps = max(int(train_reps), int(low_rho_reps or train_reps))
    gdef = {
        "train": (n_train, max_tr_reps, seed, True),
        "test": (n_test, test_reps, seed + 7919, True),
        "test_unrot": (n_test, test_reps, seed + 7919, False),
    }
    gid = {"train": 1, "test": 2, "test_unrot": 3}
    designs, C_g, done_g, valid_g = {}, {}, {}, {}
    for g, (n, reps, gseed, rotated) in gdef.items():
        g_samp = sampling if g == "train" else "legacy"
        pts = [sample_design_7d(i, gseed, sampling=g_samp, smooth_cone=smooth_cone) for i in range(n)]
        X = np.array([[p[0], *p[1]] for p in pts]) if n else np.zeros((0, 4))
        if rotated:
            Us = np.array([p[2] for p in pts]) if n else np.zeros((0, 3, 3))
        else:
            Us = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
        designs[g] = (X, Us)
        C_g[g] = np.zeros((n, reps, 6, 6))
        done_g[g] = np.zeros((n, reps), dtype=bool)
        if g == "train" and low_rho_reps is not None and low_rho_reps > train_reps:
            v = np.zeros((n, reps), dtype=bool)
            for i in range(n):
                n_rep_i = int(low_rho_reps) if float(X[i, 0]) <= float(low_rho_cutoff) else int(train_reps)
                v[i, :n_rep_i] = True
            valid_g[g] = v
        else:
            valid_g[g] = np.ones((n, reps), dtype=bool)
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
                    m = min(Cold.shape[0], C_g[g].shape[0])
                    r_m = min(Cold.shape[1], C_g[g].shape[1])
                    C_g[g][:m, :r_m] = Cold[:m, :r_m]
                    done_g[g][:m, :r_m] = dold[:m, :r_m]
        print(f"[db7d] resumed " + ", ".join(
            f"{g}={int((done_g[g] & valid_g[g]).sum())}/{int(valid_g[g].sum())}" for g in gdef
        ), flush=True)

    tasks = []
    for g, (n, reps, gseed, rotated) in gdef.items():
        X, Us = designs[g]
        for i in range(n):
            for r in range(reps):
                if (not valid_g[g][i, r]) or done_g[g][i, r]:
                    continue
                U = Us[i] if rotated else np.eye(3)
                rseed = int((gid[g] * 1_000_003 + 101 * i + 7 * r + seed) % (2 ** 31 - 1))
                tasks.append((g, i, r, float(X[i, 0]), X[i, 1:4].copy(), U.copy(), rseed,
                              resolution, wavenumber, leakage, E_void, tol, solver, float(smooth_cone)))
    n_tot = int(sum(v.sum() for v in valid_g.values()))
    n_done0 = n_tot - len(tasks)
    workers = int(workers or max(1, (os.cpu_count() or 2) - 4))
    print(f"[db7d] {len(tasks)} homogenizations pending ({n_done0}/{n_tot} done) | "
          f"N={resolution}^3, k={wavenumber}, solver={solver}, workers={workers}", flush=True)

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
        if solver == "fft_pcg_gpu":
            # In-process GPU FFT-PCG reuses compiled CuPy FFT plans & device tables
            for cnt, t in enumerate(tasks, start=1):
                g, i, r, Cm = _rve_worker(t)
                C_g[g][i, r] = Cm
                done_g[g][i, r] = True
                if cnt % log_every == 0 or cnt == len(tasks):
                    _save_ckpt()
                    el = time.perf_counter() - t0
                    eta = el / cnt * (len(tasks) - cnt)
                    print(f"[db7d:gpu] {n_done0 + cnt:6d}/{n_tot} | {el:8.1f}s | ETA {eta:8.1f}s",
                          flush=True)
        else:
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
                   E_void=E_void, seed=seed, train_reps=train_reps, test_reps=test_reps,
                   sampling=np.array(sampling), smooth_cone=float(smooth_cone))
    for g in gdef:
        X, Us = designs[g]
        payload[f"X_{g}"] = X
        payload[f"U_{g}"] = Us
        payload[f"C_{g}_reps"] = C_g[g]
        if C_g[g].shape[0]:
            v = valid_g[g]
            cnt_i = np.maximum(v.sum(axis=1), 1)
            C_mean = np.sum(C_g[g] * v[:, :, None, None], axis=1) / cnt_i[:, None, None]
            payload[f"C_{g}"] = C_mean
            if g == "train":
                payload["train_reps_per_point"] = cnt_i.astype(np.int32)
        else:
            payload[f"C_{g}"] = C_g[g][:, 0]
            if g == "train":
                payload["train_reps_per_point"] = np.zeros(0, dtype=np.int32)
    np.savez(out, **payload)
    if ckpt.exists():
        ckpt.unlink()
    print(f"[db7d] saved {out} in {time.perf_counter() - t0:.1f}s", flush=True)
    return payload


def _fps_select_7d(X_cand: np.ndarray, U_cand: np.ndarray, k: int,
                   scores: Optional[np.ndarray] = None, seed: int = 0) -> np.ndarray:
    """Farthest-Point Sampling in octahedral-invariant 7D feature space
    (rho, sorted theta, sorted cubic invariants) with optional uncertainty boost."""
    n = X_cand.shape[0]
    if k >= n:
        return np.arange(n, dtype=np.int64)
    th_s = np.sort(X_cand[:, 1:4], axis=1) / 90.0
    p4 = np.sort(np.sum(U_cand ** 4, axis=1), axis=1)
    feat = np.column_stack([(X_cand[:, 0] - 0.3) / 0.4, 1.5 * th_s, 0.8 * p4])
    rng = np.random.default_rng(seed)
    first = int(np.argmax(scores)) if scores is not None else int(rng.integers(n))
    chosen = [first]
    min_d2 = np.sum((feat - feat[first]) ** 2, axis=1)
    min_d2[first] = -1.0
    s_wt = (1.0 + scores / max(float(np.median(scores)), 1e-9)) if scores is not None else None
    for _ in range(1, k):
        crit = min_d2 * s_wt if s_wt is not None else min_d2
        nxt = int(np.argmax(crit))
        chosen.append(nxt)
        d2 = np.sum((feat - feat[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
        min_d2[nxt] = -1.0
    return np.asarray(chosen, dtype=np.int64)


_OPT_ANCHORS_THETA = (
    (0.0, 0.0, 30.0), (0.0, 0.0, 45.0), (0.0, 0.0, 60.0),
    (0.0, 15.0, 20.0), (0.0, 15.0, 25.0), (0.0, 15.0, 35.0),
    (0.0, 25.0, 25.0), (0.0, 30.0, 30.0), (0.0, 45.0, 45.0),
    (15.0, 30.0, 45.0), (30.0, 30.0, 30.0), (90.0, 90.0, 90.0),
)


def enrich_db7d_from_designs(
    base_db: str | Path,
    design_npzs: Sequence[str | Path],
    out_db: str | Path,
    n_add: int = 250,
    reps: int = 4,
    solver: str = "fft_pcg_gpu",
    workers: Optional[int] = None,
    seed: int = 3031,
    tol: float = 1e-6,
    log_every: int = 25,
    uncertainty_model: Optional[str | Path] = None,
    n_extra_boundary: int = 0,
    anchor_rotations: int = 0,
    smooth_cone: Optional[float] = None,
    rehomogenize_gap_smooth_cone: float = 0.0,
) -> Dict:
    """Active-learning enrichment of a 7D database from actual optimization
    design trajectories (plus optional opt_focused boundary samples and rotated
    density/morphology corner anchors).

    Set `smooth_cone=0.04` (matching `continuous_fea._cone_amplitudes`) and/or
    `rehomogenize_gap_smooth_cone=0.04` to close the small-angle `(0.25, 15)` deg
    RVE-to-embedding physics gap across the full training set.

    Preserves the base database's held-out `test` and `test_unrot` sets
    bit-for-bit so test accuracy comparisons are strictly apples-to-apples.
    """
    import multiprocessing as mp

    with np.load(base_db) as d0:
        base = {k: d0[k].copy() for k in d0.files}

    resolution = int(base["resolution"])
    wavenumber = float(base["wavenumber"])
    leakage = float(base["leakage"])
    E_void = float(base["E_void"])
    sc_val = (
        float(smooth_cone)
        if smooth_cone is not None
        else (float(base["smooth_cone"]) if "smooth_cone" in base else 0.0)
    )

    X_pool, U_pool = [], []
    for p in design_npzs:
        with np.load(p) as dd:
            sol = dd["rho_bar"] >= 0.5
            if not np.any(sol):
                sol = dd["rho_bar"] >= np.median(dd["rho_bar"])
            Fr = np.clip(dd["Frac"][sol], 0.30, 0.70)
            t1 = np.clip(dd["theta1"][sol], 0.0, 90.0)
            t2 = np.clip(dd["theta2"][sol], 0.0, 90.0)
            t3 = np.clip(dd["theta3"][sol], 0.0, 90.0)
            U = sm.euler_to_rot3(dd["alpha"][sol], dd["beta"][sol], dd["gamma"][sol])
            X_pool.append(np.column_stack([Fr, t1, t2, t3]))
            U_pool.append(U)
    X_sel_list, U_sel_list = [], []
    if X_pool and n_add > 0:
        Xc = np.vstack(X_pool)
        Uc = np.vstack(U_pool)
        scores = None
        if uncertainty_model is not None:
            um = SpinodoidSurrogate7D.load(uncertainty_model)
            if hasattr(um, "uncertainty"):
                scores = um.uncertainty(Xc[:, 0], Xc[:, 1:4], Uc)
        idx = _fps_select_7d(Xc, Uc, int(n_add), scores=scores, seed=seed)
        X_sel_list.append(Xc[idx])
        U_sel_list.append(Uc[idx])

    if anchor_rotations > 0:
        arng = np.random.default_rng(seed + 1777)
        xa, ua = [], []
        for rho_a in (0.30, 0.38, 0.50, 0.62, 0.70):
            for th_a in _OPT_ANCHORS_THETA:
                for _ in range(int(anchor_rotations)):
                    tp = arng.permutation(np.array(th_a, dtype=np.float64))
                    xa.append([rho_a, tp[0], tp[1], tp[2]])
                    ua.append(_haar_rotation(arng))
        X_sel_list.append(np.asarray(xa, dtype=np.float64))
        U_sel_list.append(np.asarray(ua, dtype=np.float64))

    if n_extra_boundary > 0:
        pts = [
            sample_design_7d(i, seed + 9001, sampling="opt_focused", smooth_cone=sc_val)
            for i in range(int(n_extra_boundary))
        ]
        X_sel_list.append(np.array([[p[0], *p[1]] for p in pts], dtype=np.float64))
        U_sel_list.append(np.array([p[2] for p in pts], dtype=np.float64))

    if not X_sel_list:
        raise ValueError("No enrichment points selected (provide design_npzs, anchor_rotations, or n_extra_boundary)")

    X_add = np.vstack(X_sel_list)
    U_add = np.vstack(U_sel_list)
    n_new = X_add.shape[0]
    reps = int(reps)

    out = Path(out_db)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = out.with_name(out.stem + ".enrich.ckpt.npz")
    C_add_reps = np.zeros((n_new, reps, 6, 6), dtype=np.float64)
    done_add = np.zeros((n_new, reps), dtype=bool)
    meta_ck = dict(n_new=n_new, reps=reps, resolution=resolution, wavenumber=wavenumber, seed=int(seed))
    if ckpt.exists():
        with np.load(ckpt) as ck:
            if all(ck[k].item() == v for k, v in meta_ck.items() if k in ck.files):
                C_add_reps[:] = ck["C_add_reps"]
                done_add[:] = ck["done_add"]
                print(f"[enrich] resumed {int(done_add.sum())}/{done_add.size} solves", flush=True)

    tasks = []
    for i in range(n_new):
        for r in range(reps):
            if done_add[i, r]:
                continue
            rseed = int((5_000_011 + 131 * i + 17 * r + seed) % (2 ** 31 - 1))
            tasks.append(("enrich", i, r, float(X_add[i, 0]), X_add[i, 1:4].copy(), U_add[i].copy(),
                          rseed, resolution, wavenumber, leakage, E_void, tol, solver, sc_val))

    def _save_ck():
        tmp = ckpt.with_name(ckpt.stem + ".tmp.npz")
        np.savez(tmp, **meta_ck, C_add_reps=C_add_reps, done_add=done_add)
        os.replace(tmp, ckpt)

    t0 = time.perf_counter()
    workers_i = int(workers) if workers is not None else (1 if solver == "fft_pcg_gpu" else max(1, (os.cpu_count() or 2) - 4))
    print(f"[enrich] {len(tasks)} pending solves for {n_new} active points x {reps} reps "
          f"(N={resolution}^3, k={wavenumber}, solver={solver}, workers={workers_i})", flush=True)
    if tasks:
        if workers_i <= 1:
            for cnt, t in enumerate(tasks, start=1):
                _, i, r, Cm = _rve_worker(t)
                C_add_reps[i, r] = Cm
                done_add[i, r] = True
                if cnt % log_every == 0 or cnt == len(tasks):
                    _save_ck()
                    el = time.perf_counter() - t0
                    eta = el / cnt * (len(tasks) - cnt)
                    print(f"[enrich] {cnt:5d}/{len(tasks)} | {el:6.1f}s | ETA {eta:6.1f}s", flush=True)
        else:
            old_env = {k: os.environ.get(k) for k in _THREAD_VARS}
            for k in _THREAD_VARS:
                os.environ[k] = "1"
            try:
                ctx = mp.get_context("spawn") if solver == "fft_pcg_gpu" else None
                with ProcessPoolExecutor(max_workers=workers_i, mp_context=ctx) as ex:
                    futs = [ex.submit(_rve_worker, t) for t in tasks]
                    for cnt, f in enumerate(as_completed(futs), start=1):
                        _, i, r, Cm = f.result()
                        C_add_reps[i, r] = Cm
                        done_add[i, r] = True
                        if cnt % log_every == 0 or cnt == len(tasks):
                            _save_ck()
                            el = time.perf_counter() - t0
                            eta = el / cnt * (len(tasks) - cnt)
                            print(f"[enrich] {cnt:5d}/{len(tasks)} | {el:6.1f}s | ETA {eta:6.1f}s", flush=True)
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
    _save_ck()

    C_add = C_add_reps.mean(axis=1)
    n0 = int(base["X_train"].shape[0])
    reps0 = (
        base["train_reps_per_point"].astype(np.int32)
        if "train_reps_per_point" in base
        else np.full(n0, int(base["C_train_reps"].shape[1]), dtype=np.int32)
    )
    payload = dict(base)
    payload["X_train"] = np.vstack([base["X_train"], X_add])
    payload["U_train"] = np.vstack([base["U_train"], U_add])
    payload["C_train"] = np.vstack([base["C_train"], C_add])
    payload["train_reps_per_point"] = np.concatenate([reps0, np.full(n_new, reps, dtype=np.int32)])
    payload["C_enrich_reps"] = C_add_reps
    payload["n_base_train"] = np.array(n0)
    payload["n_enriched"] = np.array(n_new)

    if float(rehomogenize_gap_smooth_cone) > 0.0:
        sc_gap = float(rehomogenize_gap_smooth_cone)
        th_all = payload["X_train"][:, 1:4]
        gap_idx = np.flatnonzero(np.any((th_all > 0.25) & (th_all < 15.0), axis=1))
        if abs(sc_val - sc_gap) < 1e-12:
            # Newly added points were already solved with sc_val == sc_gap
            gap_idx = gap_idx[gap_idx < n0]
        if gap_idx.size > 0:
            reps_g = max(2, min(reps, 2))
            g_tasks = []
            for ii, gi in enumerate(gap_idx):
                for r in range(reps_g):
                    rseed = int((8_000_009 + 137 * int(gi) + 19 * r + seed) % (2 ** 31 - 1))
                    g_tasks.append((
                        "gap", ii, r, float(payload["X_train"][gi, 0]),
                        payload["X_train"][gi, 1:4].copy(), payload["U_train"][gi].copy(),
                        rseed, resolution, wavenumber, leakage, E_void, tol, solver, sc_gap,
                    ))
            C_gap = np.zeros((gap_idx.size, reps_g, 6, 6), dtype=np.float64)
            print(f"[enrich] re-homogenizing {gap_idx.size} in-gap (0.25<th<15) points x {reps_g} reps "
                  f"with smooth_cone={sc_gap:.3f}", flush=True)
            if workers_i <= 1:
                for t in g_tasks:
                    _, ii, r, Cm = _rve_worker(t)
                    C_gap[ii, r] = Cm
            else:
                old_env = {k: os.environ.get(k) for k in _THREAD_VARS}
                for k in _THREAD_VARS:
                    os.environ[k] = "1"
                try:
                    ctx = mp.get_context("spawn") if solver == "fft_pcg_gpu" else None
                    with ProcessPoolExecutor(max_workers=workers_i, mp_context=ctx) as ex:
                        for f in as_completed([ex.submit(_rve_worker, t) for t in g_tasks]):
                            _, ii, r, Cm = f.result()
                            C_gap[ii, r] = Cm
                finally:
                    for k, v in old_env.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
            payload["C_train"][gap_idx] = C_gap.mean(axis=1)
            payload["train_reps_per_point"][gap_idx] = reps_g
            payload["smooth_cone_gap"] = np.array(sc_gap)

    np.savez(out, **payload)
    if ckpt.exists():
        ckpt.unlink()
    print(f"[enrich] saved {out} (n_train: {n0} -> {n0 + n_new}) in {time.perf_counter() - t0:.1f}s",
          flush=True)
    return payload


# ============================================================================ train / eval
def _select_and_fit(
    rho, th, U, C, hidden_grid, wd_grid, maxiter, seed, verbose=True,
    arch: str = "local_residual_v2", symmetry_mode: str = "cubic_residual",
    res_hidden: Tuple[int, int] = (32, 32), inv_loss_weight: float = 0.35,
    res_wd_mult: float = 30.0, n_ensemble: int = 1, lcb_kappa: float = 0.0,
    sample_weights: Optional[np.ndarray] = None, use_gpu: bool = False,
):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(rho.size)
    nv = max(8, int(0.15 * rho.size))
    va, tr = idx[:nv], idx[nv:]
    sw_tr = sample_weights[tr] if sample_weights is not None else None
    best = None

    def _make_one(hidden, mseed):
        if arch == "local_residual_v2":
            return LocalResidualSurrogate7D(
                hidden=hidden, res_hidden=res_hidden, symmetry_mode=symmetry_mode, seed=mseed
            )
        return SpinodoidSurrogate7D(hidden=hidden, seed=mseed)

    def _fit_one(m, r_i, t_i, u_i, c_i, wd, sw_i, verb):
        if arch == "local_residual_v2":
            return m.fit(
                r_i, t_i, u_i, c_i, wd=wd, res_wd_mult=res_wd_mult,
                inv_loss_weight=inv_loss_weight, maxiter=maxiter,
                sample_weights=sw_i, use_gpu=use_gpu, verbose=verb,
            )
        return m.fit(r_i, t_i, u_i, c_i, wd=wd, maxiter=maxiter, verbose=verb)

    if len(hidden_grid) == 1 and len(wd_grid) == 1:
        val_rel = None
        best_h, best_wd = hidden_grid[0], wd_grid[0]
    else:
        for hidden in hidden_grid:
            for wd in wd_grid:
                m = _make_one(hidden, seed)
                _fit_one(m, rho[tr], th[tr], U[tr], C[tr], wd, sw_tr, False)
                ev = m.evaluate(rho[va], th[va], U[va], C[va])
                score = ev["rel_mean"] + (inv_loss_weight * ev.get("inv_rel_mean", 0.0) if arch == "local_residual_v2" else 0.0)
                if verbose:
                    inv_s = f" S-inv {100*ev['inv_rel_mean']:.2f}%" if "inv_rel_mean" in ev else ""
                    print(f"[s7d] select arch={arch} hidden={hidden} wd={wd:.0e}: "
                          f"val rel-Frob {100*ev['rel_mean']:.2f}%{inv_s}", flush=True)
                if best is None or score < best[0]:
                    best = (score, ev["rel_mean"], hidden, wd)
        _, val_rel, best_h, best_wd = best
    if int(n_ensemble) <= 1:
        m = _make_one(best_h, seed)
        _fit_one(m, rho, th, U, C, best_wd, sample_weights, verbose)
        m.meta.update(hidden=list(best_h), wd=float(best_wd), val_rel_mean=None if val_rel is None else float(val_rel))
        return m

    members = []
    K = int(n_ensemble)
    for k in range(K):
        mseed = int(seed + 101 * k + 7)
        m = _make_one(best_h, mseed)
        if K >= 3:
            # 90% stratified subsampling gives honest epistemic uncertainty for LCB
            sub_rng = np.random.default_rng(mseed + 999)
            n_sub = max(int(0.90 * rho.size), min(rho.size, 16))
            sub = sub_rng.choice(rho.size, size=n_sub, replace=False)
            sw_sub = sample_weights[sub] if sample_weights is not None else None
            _fit_one(m, rho[sub], th[sub], U[sub], C[sub], best_wd, sw_sub, verbose and k == 0)
        else:
            _fit_one(m, rho, th, U, C, best_wd, sample_weights, verbose and k == 0)
        m.meta.update(hidden=list(best_h), wd=float(best_wd), val_rel_mean=None if val_rel is None else float(val_rel))
        members.append(m)
    ens = EnsembleSurrogate7D(
        members=members, lcb_kappa=float(lcb_kappa),
        meta=dict(
            arch="ensemble_v1", member_arch=arch, symmetry_mode=symmetry_mode,
            hidden=list(best_h), res_hidden=list(res_hidden), wd=float(best_wd),
            res_wd_mult=float(res_wd_mult), inv_loss_weight=float(inv_loss_weight),
            val_rel_mean=None if val_rel is None else float(val_rel),
        ),
    )
    return ens


def train_and_evaluate(db_path: str | Path = DEFAULT_DB7D_PATH,
                       out_model: str | Path = DEFAULT_SURROGATE7D_PATH,
                       report_dir: str | Path = DEFAULT_REPORT_DIR,
                       hidden_grid=((64, 64), (96, 96)), wd_grid=(1e-6, 1e-5, 5e-5),
                       maxiter: int = 4000, seed: int = 0, learning_curve: bool = True,
                       arch: str = "local_residual_v2", symmetry_mode: str = "cubic_residual",
                       res_hidden: Tuple[int, int] = (32, 32), inv_loss_weight: float = 0.20,
                       res_wd_mult: float = 150.0, n_ensemble: int = 1, lcb_kappa: float = 0.0,
                       use_gpu: bool = False) -> Dict:
    from .continuous_fea import DEFAULT_SURROGATE_PATH
    from .surrogate import SpinodoidSurrogate

    with np.load(db_path) as d:
        Xtr, Utr, Ctr = d["X_train"].copy(), d["U_train"].copy(), d["C_train"].copy()
        Xte, Ute, Cte, Cte_r = d["X_test"].copy(), d["U_test"].copy(), d["C_test"].copy(), d["C_test_reps"].copy()
        Cun = d["C_test_unrot"].copy()
        reps_per_pt = (
            d["train_reps_per_point"].copy()
            if "train_reps_per_point" in d.files
            else np.full(Xtr.shape[0], int(d["C_train_reps"].shape[1]), dtype=np.int32)
        )
    # Weight samples mildly by sqrt(reps) so 4-rep active/low-rho points carry cleaner weight
    sw_all = np.sqrt(np.maximum(reps_per_pt.astype(np.float64), 1.0))

    if Cte_r.shape[1] >= 2:
        h = Cte_r.shape[1] // 2
        truth_noise = rel_frob(Cte_r[:, :h].mean(1), Cte_r[:, h:].mean(1)) / 2.0
        truth_noise_mean = float(truth_noise.mean())
    else:
        truth_noise = np.full(Cte.shape[0], np.nan, dtype=np.float64)
        truth_noise_mean = None

    sur4 = SpinodoidSurrogate.load(DEFAULT_SURROGATE_PATH)
    C4 = sur4.predict(Xte[:, 0], Xte[:, 1], Xte[:, 2], Xte[:, 3])
    C4_rot = rotate_voigt_global(C4, Ute)
    err_4d = rel_frob(C4_rot, Cte)
    err_4d_inv = rel_frob(np.linalg.inv(C4_rot), np.linalg.inv(Cte))
    err_oracle = rel_frob(rotate_voigt_global(Cun, Ute), Cte)

    curve = []
    n_full = Xtr.shape[0]
    sizes = sorted({max(100, n_full // 4), max(200, n_full // 2), n_full}) if learning_curve else [n_full]
    sizes = [s for s in sizes if s <= n_full]
    model = None
    for s in sizes:
        ens_s = n_ensemble if s == n_full else 1
        m = _select_and_fit(
            Xtr[:s, 0], Xtr[:s, 1:4], Utr[:s], Ctr[:s], hidden_grid, wd_grid,
            maxiter, seed, verbose=(s == n_full),
            arch=arch, symmetry_mode=symmetry_mode, res_hidden=res_hidden,
            inv_loss_weight=inv_loss_weight, res_wd_mult=res_wd_mult,
            n_ensemble=ens_s, lcb_kappa=lcb_kappa,
            sample_weights=sw_all[:s], use_gpu=use_gpu,
        )
        C_s = m.predict(Xte[:, 0], Xte[:, 1:4], Ute)
        e = rel_frob(C_s, Cte)
        e_inv = rel_frob(np.linalg.inv(C_s), np.linalg.inv(Cte))
        curve.append(dict(
            n_points=int(s), n_solves=int(np.sum(reps_per_pt[:s])),
            mean=float(e.mean()), median=float(np.median(e)),
            p90=float(np.percentile(e, 90)), inv_mean=float(e_inv.mean()),
            hidden=m.meta["hidden"], wd=m.meta["wd"],
        ))
        print(f"[s7d] n_train={s:5d} | 7D test rel-Frob mean {100*e.mean():.2f}% "
              f"median {100*np.median(e):.2f}% p90 {100*np.percentile(e, 90):.2f}% "
              f"(S-inv {100*e_inv.mean():.2f}%)", flush=True)
        model = m

    C7_te = model.predict(Xte[:, 0], Xte[:, 1:4], Ute)
    err_7d = rel_frob(C7_te, Cte)
    err_7d_inv = rel_frob(np.linalg.inv(C7_te), np.linalg.inv(Cte))

    # Global SO(3) rotation equivariance check: C(Q U) vs Q * C(U)
    rng = np.random.default_rng(seed + 11)
    Q = np.array([_haar_rotation(rng) for _ in range(Xte.shape[0])])
    C_QU = model.predict(Xte[:, 0], Xte[:, 1:4], Q @ Ute)
    eqv = rel_frob(C_QU, rotate_voigt_global(C7_te, Q))

    # Lab cubic group O_lab equivariance check (24 proper cubic grid rotations)
    G_lab = octahedral_group()
    G_pick = G_lab[rng.integers(0, len(G_lab), size=Xte.shape[0])]
    C_GU = model.predict(Xte[:, 0], Xte[:, 1:4], G_pick @ Ute)
    eqv_cubic = rel_frob(C_GU, rotate_voigt_global(C7_te, G_pick))

    model.meta.update(
        db=str(Path(db_path).name), n_train=int(n_full),
        test_rel_mean=float(err_7d.mean()), test_inv_rel_mean=float(err_7d_inv.mean()),
    )
    model.save(out_model)
    report = dict(
        arch=arch, symmetry_mode=symmetry_mode, n_ensemble=int(n_ensemble),
        lcb_kappa=float(lcb_kappa), inv_loss_weight=float(inv_loss_weight),
        n_train=int(n_full), n_test=int(Xte.shape[0]),
        truth_noise_mean=truth_noise_mean,
        surrogate7d=dict(
            mean=float(err_7d.mean()), median=float(np.median(err_7d)),
            p90=float(np.percentile(err_7d, 90)), max=float(err_7d.max()),
            inv_mean=float(err_7d_inv.mean()), inv_p90=float(np.percentile(err_7d_inv, 90)),
        ),
        surrogate4d_rotated=dict(
            mean=float(err_4d.mean()), median=float(np.median(err_4d)),
            p90=float(np.percentile(err_4d, 90)), max=float(err_4d.max()),
            inv_mean=float(err_4d_inv.mean()),
        ),
        oracle_rotation=dict(mean=float(err_oracle.mean()), median=float(np.median(err_oracle)),
                             p90=float(np.percentile(err_oracle, 90))),
        equivariance_violation=dict(mean=float(eqv.mean()), max=float(eqv.max())),
        cubic_equivariance_violation=dict(mean=float(eqv_cubic.mean()), max=float(eqv_cubic.max())),
        learning_curve=curve, model=model.meta,
    )
    rd = Path(report_dir)
    rd.mkdir(parents=True, exist_ok=True)
    with open(rd / "train_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    np.savez(rd / "test_errors.npz", err_7d=err_7d, err_7d_inv=err_7d_inv, err_4d=err_4d,
             err_oracle=err_oracle, truth_noise=truth_noise, eqv=eqv, eqv_cubic=eqv_cubic, X_test=Xte)
    tn_str = f"{100*truth_noise_mean:.2f}%" if truth_noise_mean is not None else "n/a"
    print(f"[s7d] held-out rotated test ({Xte.shape[0]} RVEs, {Cte_r.shape[1]}-realization truth noise "
          f"{tn_str}):\n"
          f"      7D surrogate          : {100*err_7d.mean():.2f}% (median {100*np.median(err_7d):.2f}%, "
          f"p90 {100*np.percentile(err_7d, 90):.2f}%, S-inv {100*err_7d_inv.mean():.2f}%)\n"
          f"      4D surrogate + N^T C N: {100*err_4d.mean():.2f}% (median {100*np.median(err_4d):.2f}%, "
          f"S-inv {100*err_4d_inv.mean():.2f}%)\n"
          f"      oracle (homog. C0 rot): {100*err_oracle.mean():.2f}%\n"
          f"      SO(3) eqv violation   : mean {100*eqv.mean():.2f}%, max {100*eqv.max():.2f}%\n"
          f"      O_lab cubic eqv viol  : mean {eqv_cubic.mean():.2e}, max {eqv_cubic.max():.2e}\n"
          f"[s7d] saved {out_model}", flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--out", default=str(DEFAULT_DB7D_PATH))
    b.add_argument("--n-train", type=int, default=1000)
    b.add_argument("--n-test", type=int, default=64)
    b.add_argument("--train-reps", type=int, default=2)
    b.add_argument("--low-rho-reps", type=int, default=None)
    b.add_argument("--low-rho-cutoff", type=float, default=0.45)
    b.add_argument("--test-reps", type=int, default=4)
    b.add_argument("--resolution", type=int, default=32)
    b.add_argument("--wavenumber", type=float, default=5.5)
    b.add_argument("--sampling", choices=["legacy", "opt_focused"], default="opt_focused")
    b.add_argument("--smooth-cone", type=float, default=0.0)
    b.add_argument("--solver", choices=["fft_pcg", "fft_pcg_gpu"], default="fft_pcg")
    b.add_argument("--workers", type=int, default=None)
    b.add_argument("--seed", type=int, default=2027)

    e = sub.add_parser("enrich")
    e.add_argument("--base-db", default=str(DEFAULT_DB7D_PATH))
    e.add_argument("--from-npz", nargs="*", default=[])
    e.add_argument("--out", required=True)
    e.add_argument("--n-add", type=int, default=250)
    e.add_argument("--n-extra-boundary", type=int, default=0)
    e.add_argument("--anchor-rotations", type=int, default=0)
    e.add_argument("--reps", type=int, default=4)
    e.add_argument("--solver", choices=["fft_pcg", "fft_pcg_gpu"], default="fft_pcg_gpu")
    e.add_argument("--uncertainty-model", default=None)
    e.add_argument("--smooth-cone", type=float, default=None)
    e.add_argument("--rehomogenize-gap-smooth-cone", type=float, default=0.0)
    e.add_argument("--workers", type=int, default=None)
    e.add_argument("--seed", type=int, default=3031)

    t = sub.add_parser("train")
    t.add_argument("--db", default=str(DEFAULT_DB7D_PATH))
    t.add_argument("--out", default=str(DEFAULT_SURROGATE7D_PATH))
    t.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    t.add_argument("--arch", choices=["local_residual_v2", "global_mlp_v1"], default="local_residual_v2")
    t.add_argument("--symmetry", choices=["cubic_residual", "equivariant"], default="cubic_residual")
    t.add_argument("--inv-loss-weight", type=float, default=0.20)
    t.add_argument("--res-wd-mult", type=float, default=150.0)
    t.add_argument("--ensemble", type=int, default=1)
    t.add_argument("--lcb-kappa", type=float, default=0.0)
    t.add_argument("--use-gpu", action="store_true")
    t.add_argument("--maxiter", type=int, default=4000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--no-curve", action="store_true")

    args = p.parse_args()
    if args.cmd == "build":
        build_db7d(args.out, n_train=args.n_train, n_test=args.n_test, train_reps=args.train_reps,
                   test_reps=args.test_reps, resolution=args.resolution,
                   wavenumber=args.wavenumber, workers=args.workers, seed=args.seed,
                   solver=args.solver, low_rho_reps=args.low_rho_reps,
                   low_rho_cutoff=args.low_rho_cutoff, sampling=args.sampling,
                   smooth_cone=args.smooth_cone)
    elif args.cmd == "enrich":
        enrich_db7d_from_designs(
            args.base_db, args.from_npz, args.out, n_add=args.n_add,
            reps=args.reps, solver=args.solver, workers=args.workers, seed=args.seed,
            uncertainty_model=args.uncertainty_model, n_extra_boundary=args.n_extra_boundary,
            anchor_rotations=args.anchor_rotations, smooth_cone=args.smooth_cone,
            rehomogenize_gap_smooth_cone=args.rehomogenize_gap_smooth_cone,
        )
    else:
        train_and_evaluate(
            args.db, args.out, args.report_dir, maxiter=args.maxiter, seed=args.seed,
            learning_curve=not args.no_curve, arch=args.arch, symmetry_mode=args.symmetry,
            inv_loss_weight=args.inv_loss_weight, res_wd_mult=args.res_wd_mult,
            n_ensemble=args.ensemble, lcb_kappa=args.lcb_kappa, use_gpu=args.use_gpu,
        )


if __name__ == "__main__":
    main()
