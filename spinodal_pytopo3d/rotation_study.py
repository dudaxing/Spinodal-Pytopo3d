"""
Rotated-unit-cell study: approach 1 vs approach 2 for spinodoid orientation.

Approach 1 ("rotate the cell"):
    The orientation (alpha, beta, gamma) is a unit-cell GENERATION parameter.
    Every rotated, strictly periodic RVE is homogenized directly, and a 7D
    surrogate (rho, theta1..3, rotation) -> full 6x6 C^H is learned from data.

Approach 2 ("rotate the tensor", the current pipeline):
    RVEs are generated/homogenized only in the local frame (alpha=beta=gamma=0)
    and orientation is applied analytically:  D = N(U)^T C^H(rho, theta) N(U).

Rotated periodic RVEs are exact: the integer reciprocal-lattice shell is kept
(so PBC stay exact) and each lattice direction u is classified against the
cones in the rotated local frame (u_loc = U^T u).  See
`spinodoid_rve.generate_spinodoid_rve(..., periodic=True, alpha, beta, gamma)`.

Sub-commands
------------
  equiv  : homogenize rotated periodic RVEs and compare against the analytic
           rotation of the unrotated C^H, with a realization-noise floor.
  build  : build a 7D rotated-RVE database (train + held-out test, plus the
           unrotated twins of the test points for an "oracle" comparison).
  train  : train approach-1 surrogates (rotation-matrix or Euler input) on growing
           subsets and compare with approach 2 on the held-out rotated test set.
  report : summary figure + JSON from the saved results.

Examples
--------
  python -m spinodal_pytopo3d.rotation_study equiv --workers 30
  python -m spinodal_pytopo3d.rotation_study build --n-train 600 --n-test 48 --workers 30
  python -m spinodal_pytopo3d.rotation_study train
  python -m spinodal_pytopo3d.rotation_study report
  (add --solver fft_pcg_gpu to run the homogenizations sequentially on a CUDA GPU)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from spinodal_pytopo3d import spinodal_material as sm
from spinodal_pytopo3d.homogenization import homogenize_rve, project_orthotropic
from spinodal_pytopo3d.spinodoid_rve import generate_spinodoid_rve

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "spinodal_pytopo3d" / "results" / "rotation_study"

# Same RVE settings as materials/spinodoid_db_n32.npz (the default surrogate's database)
DB_RES = 32
DB_K = 5.5
DB_LEAK = 0.15
DB_EVOID = 1e-4
DB_TOL = 1e-6

_VOIGT_PAIRS = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


# ======================================================================= tensor helpers
def voigt_to_tensor(C: np.ndarray) -> np.ndarray:
    T = np.zeros((3, 3, 3, 3))
    for I, (i, j) in enumerate(_VOIGT_PAIRS):
        for J, (k, l) in enumerate(_VOIGT_PAIRS):
            v = C[I, J]
            T[i, j, k, l] = T[j, i, k, l] = T[i, j, l, k] = T[j, i, l, k] = v
    return T


def tensor_to_voigt(T: np.ndarray) -> np.ndarray:
    C = np.zeros((6, 6))
    for I, (i, j) in enumerate(_VOIGT_PAIRS):
        for J, (k, l) in enumerate(_VOIGT_PAIRS):
            C[I, J] = T[i, j, k, l]
    return C


def rotate_tensor_voigt(C: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Independent reference: 4th-order tensor rotation C'_ijkl = U_ip U_jq U_kr U_ls C_pqrs."""
    T = voigt_to_tensor(C)
    Tr = np.einsum("ip,jq,kr,ls,pqrs->ijkl", U, U, U, U, T, optimize=True)
    return tensor_to_voigt(Tr)


def rotate_fea(C: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Rotation exactly as used inside the FEA: D = N^T C N with N = voigt(U^T).
    Vectorized over leading dims: C (...,6,6), U (...,3,3)."""
    C = np.asarray(C, float)
    U = np.asarray(U, float)
    Cb = C.reshape(-1, 6, 6)
    Ub = np.broadcast_to(U, Cb.shape[:1] + (3, 3)) if U.ndim == 2 else U.reshape(-1, 3, 3)
    N = sm._voigt(np.ascontiguousarray(Ub.transpose(0, 2, 1)))
    out = np.einsum("eki,ekl,elj->eij", N, Cb, N, optimize=True)
    return out.reshape(C.shape)


def random_rotations(n: int, seed: int) -> np.ndarray:
    """Uniform random rotations on SO(3) (Shoemake quaternions)."""
    rng = np.random.default_rng(seed)
    u1, u2, u3 = rng.random(n), rng.random(n), rng.random(n)
    q = np.column_stack([
        np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
        np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
        np.sqrt(u1) * np.sin(2 * np.pi * u3),
        np.sqrt(u1) * np.cos(2 * np.pi * u3),
    ])
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    U = np.empty((n, 3, 3))
    U[:, 0, 0] = 1 - 2 * (y * y + z * z); U[:, 0, 1] = 2 * (x * y - z * w); U[:, 0, 2] = 2 * (x * z + y * w)
    U[:, 1, 0] = 2 * (x * y + z * w); U[:, 1, 1] = 1 - 2 * (x * x + z * z); U[:, 1, 2] = 2 * (y * z - x * w)
    U[:, 2, 0] = 2 * (x * z - y * w); U[:, 2, 1] = 2 * (y * z + x * w); U[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return U


def euler_of(U: np.ndarray) -> Tuple[float, float, float]:
    a, b, g = sm.rot3_to_euler(U[None])
    a, b, g = float(a[0]), float(b[0]), float(g[0])
    err = float(np.max(np.abs(sm.euler_to_rot3([a], [b], [g])[0] - U)))
    if err > 1e-9:
        raise RuntimeError(f"Euler round-trip failed ({err:.2e})")
    return a, b, g


def rel_fro(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """||A - B||_F / ||B||_F along the last two axes."""
    return np.linalg.norm(A - B, axis=(-2, -1)) / np.linalg.norm(B, axis=(-2, -1))


def fib_dirs(n: int = 400) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)])


def directional_young(C: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """E(d) = 1 / (a^T S a), a = [d1^2, d2^2, d3^2, d2 d3, d1 d3, d1 d2] (engineering-shear Voigt)."""
    S = np.linalg.inv(C)
    d = dirs
    a = np.column_stack([d[:, 0] ** 2, d[:, 1] ** 2, d[:, 2] ** 2,
                         d[:, 1] * d[:, 2], d[:, 0] * d[:, 2], d[:, 0] * d[:, 1]])
    return 1.0 / np.einsum("ni,ij,nj->n", a, S, a)


def non_orthotropic_ratio(C: np.ndarray) -> float:
    return float(np.linalg.norm(C - project_orthotropic(C)) / np.linalg.norm(C))


# ======================================================================= homogenization engine
def _homog_worker(task):
    tid, rho, t1, t2, t3, a, b, g, res, k, seed, solver, tol = task
    _, vox = generate_spinodoid_rve(
        rho, t1, t2, t3, alpha=a, beta=b, gamma=g,
        resolution=res, wavenumber=k, seed=seed, leakage=DB_LEAK,
        periodic=True, exact_density=True,
    )
    C = homogenize_rve(vox, E_solid=1.0, nu=0.3, E_void=DB_EVOID, solver=solver, tol=tol, maxiter=400)
    return tid, C


def run_tasks(tasks: List[tuple], ckpt: Path, workers: int, label: str) -> np.ndarray:
    n = len(tasks)
    C = np.zeros((n, 6, 6))
    done = np.zeros(n, dtype=bool)
    if ckpt.exists():
        ck = np.load(ckpt)
        if ck["C"].shape == C.shape:
            C[:], done[:] = ck["C"], ck["done"]
            print(f"[{label}] resumed {int(done.sum())}/{n} from {ckpt.name}", flush=True)
    pending = [t for t in tasks if not done[t[0]]]
    t0 = time.perf_counter()
    n0 = int(done.sum())
    cnt = n0

    def _store(tid, Cm):
        nonlocal cnt
        C[tid] = Cm
        done[tid] = True
        cnt += 1
        if cnt % 20 == 0 or cnt == n:
            np.savez(ckpt, C=C, done=done)
            el = time.perf_counter() - t0
            rate = el / max(cnt - n0, 1)
            print(f"[{label}] {cnt:5d}/{n} | {el:7.1f}s | ETA {rate * (n - cnt):7.1f}s", flush=True)

    if pending:
        gpu = pending[0][11] == "fft_pcg_gpu"
        if workers <= 1:
            for t in pending:
                _store(*_homog_worker(t))
        else:
            import multiprocessing as mp
            old = {k: os.environ.get(k) for k in _THREAD_VARS}
            for k in _THREAD_VARS:
                os.environ[k] = "1"
            # GPU workers share one device; 'spawn' gives each process its own clean CUDA context
            ctx = mp.get_context("spawn") if gpu else None
            try:
                with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                    futs = [ex.submit(_homog_worker, t) for t in pending]
                    for f in as_completed(futs):
                        _store(*f.result())
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
    np.savez(ckpt, C=C, done=done)
    return C


def _solver_name(args) -> str:
    return "fft_pcg_gpu" if args.solver == "fft_pcg_gpu" else "fft_pcg"


# ======================================================================= 1. equivalence test
MATERIALS = [
    ("columnar", 0.45, (30.0, 30.0, 0.0)),
    ("lamellar", 0.45, (0.0, 30.0, 0.0)),
    ("cubic", 0.45, (30.0, 30.0, 30.0)),
    ("hybrid", 0.40, (15.0, 45.0, 75.0)),
]


def cmd_equiv(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    # Sanity: FEA rotation convention == 4th-order tensor rotation
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6)); Ctest = A @ A.T + 6 * np.eye(6)
    for Ut in random_rotations(5, 3):
        err = np.max(np.abs(rotate_fea(Ctest, Ut) - rotate_tensor_voigt(Ctest, Ut)))
        assert err < 1e-10, f"rotation convention mismatch {err:.2e}"
    print("[equiv] FEA rotation N^T C N == 4th-order tensor rotation (max err < 1e-10)", flush=True)

    rots = [np.eye(3), sm.euler_to_rot3([np.pi / 2], [0.0], [0.0])[0]]
    rots += list(random_rotations(args.n_random, args.seed))
    rot_names = ["identity", "Rz90 (lattice-exact)"] + [f"random-{i + 1}" for i in range(args.n_random)]
    eulers = [euler_of(U) for U in rots]
    nrep = 2 * args.reps
    solver = _solver_name(args)

    tasks = []
    index = {}
    for mi, (_, rho, th) in enumerate(MATERIALS):
        for ri, (a, b, g) in enumerate(eulers):
            for rep in range(nrep):
                tid = len(tasks)
                index[(mi, ri, rep)] = tid
                seed = 100000 + 1000 * mi + 37 * ri + rep
                tasks.append((tid, rho, *th, a, b, g, args.resolution, args.wavenumber, seed, solver, DB_TOL))
    print(f"[equiv] {len(tasks)} homogenizations ({len(MATERIALS)} materials x {len(rots)} rotations x {nrep} realizations), "
          f"N={args.resolution}^3, k={args.wavenumber}, solver={solver}", flush=True)
    C_flat = run_tasks(tasks, out / "equiv_ckpt.npz", args.workers, "equiv")
    C_all = np.zeros((len(MATERIALS), len(rots), nrep, 6, 6))
    for (mi, ri, rep), tid in index.items():
        C_all[mi, ri, rep] = C_flat[tid]

    dirs = fib_dirs(400)
    rows = []
    for mi, (mname, rho, th) in enumerate(MATERIALS):
        C0 = project_orthotropic(C_all[mi, 0].mean(axis=0))          # approach-2 local tensor
        dA0 = np.linalg.norm(C_all[mi, 0, :args.reps].mean(0) - C_all[mi, 0, args.reps:].mean(0))
        for ri, U in enumerate(rots):
            Ctrue = C_all[mi, ri].mean(axis=0)                       # approach 1: rotated cell
            Cana = rotate_fea(C0, U)                                 # approach 2: rotated tensor
            nrm = np.linalg.norm(Ctrue)
            e = float(np.linalg.norm(Ctrue - Cana) / nrm)
            dAr = np.linalg.norm(C_all[mi, ri, :args.reps].mean(0) - C_all[mi, ri, args.reps:].mean(0))
            e_null = float(math.sqrt(dAr ** 2 / 4 + dA0 ** 2 / 4) / nrm)
            Et, Ea = directional_young(Ctrue, dirs), directional_young(Cana, dirs)
            Eerr = float(np.max(np.abs(Et - Ea)) / np.max(Et))
            Cback = rotate_fea(Ctrue, U.T)                           # back to local frame
            rows.append(dict(
                material=mname, rho=rho, thetas=list(th), rotation=rot_names[ri],
                euler_rad=list(eulers[ri]),
                rel_err=e, noise_floor=e_null, ratio=e / max(e_null, 1e-12),
                young_max_err=Eerr,
                non_ortho_local=non_orthotropic_ratio(Cback),
                E_dir_anisotropy=float(Et.max() / Et.min()),
            ))
            print(f"  {mname:9s} {rot_names[ri]:22s} | ||C_cell - U*C0||/||C|| = {100 * e:5.2f}% "
                  f"(noise floor {100 * e_null:5.2f}%, ratio {e / max(e_null, 1e-12):4.2f}) | "
                  f"E(d) max err {100 * Eerr:5.2f}%", flush=True)

    np.savez(out / "equiv_results.npz", C_all=C_all, rots=np.asarray(rots), rot_names=np.asarray(rot_names),
             materials=np.asarray([m[0] for m in MATERIALS]), resolution=args.resolution, wavenumber=args.wavenumber)
    with open(out / "equiv_results.json", "w", encoding="utf-8") as f:
        json.dump(dict(settings=dict(resolution=args.resolution, wavenumber=args.wavenumber, reps_per_half=args.reps,
                                     solver=solver), rows=rows), f, indent=2)
    oblique = [r for r in rows if r["rotation"].startswith("random")]
    print(f"[equiv] oblique rotations: mean rel err {100 * np.mean([r['rel_err'] for r in oblique]):.2f}% vs "
          f"noise floor {100 * np.mean([r['noise_floor'] for r in oblique]):.2f}% "
          f"(mean ratio {np.mean([r['ratio'] for r in oblique]):.2f})", flush=True)


# ======================================================================= 2. 7D database
def sample_7d(n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        rho = float(rng.uniform(0.3, 0.7))
        t = rng.uniform(0.0, 90.0, size=3)
        if rng.random() < 0.25:
            t[rng.integers(0, 3)] = 0.0
        if float(t.sum()) >= 30.0:
            pts.append((rho, *t))
    return np.asarray(pts), random_rotations(n, seed + 1)


def cmd_build(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    solver = _solver_name(args)
    Xtr, Utr = sample_7d(args.n_train, args.seed)
    Xte, Ute = sample_7d(args.n_test, args.seed + 999)
    tasks, slots = [], []

    def add(group, i, rep, X, U, rotate):
        a, b, g = euler_of(U) if rotate else (0.0, 0.0, 0.0)
        tid = len(tasks)
        seed = {"train": 200000, "test": 300000, "test_unrot": 400000}[group] + 17 * i + rep
        tasks.append((tid, float(X[0]), float(X[1]), float(X[2]), float(X[3]), a, b, g,
                      args.resolution, args.wavenumber, seed, solver, DB_TOL))
        slots.append((group, i, rep))

    for i in range(args.n_train):
        for rep in range(args.train_reps):
            add("train", i, rep, Xtr[i], Utr[i], True)
    for i in range(args.n_test):
        for rep in range(args.test_reps):
            add("test", i, rep, Xte[i], Ute[i], True)
            add("test_unrot", i, rep, Xte[i], Ute[i], False)
    print(f"[build] {len(tasks)} homogenizations: train {args.n_train}x{args.train_reps} rotated, "
          f"test {args.n_test}x{args.test_reps} rotated + {args.n_test}x{args.test_reps} unrotated twins | "
          f"N={args.resolution}^3, solver={solver}", flush=True)
    C_flat = run_tasks(tasks, out / "db7d_ckpt.npz", args.workers, "build")

    Ctr = np.zeros((args.n_train, args.train_reps, 6, 6))
    Cte = np.zeros((args.n_test, args.test_reps, 6, 6))
    Cun = np.zeros((args.n_test, args.test_reps, 6, 6))
    for tid, (grp, i, rep) in enumerate(slots):
        {"train": Ctr, "test": Cte, "test_unrot": Cun}[grp][i, rep] = C_flat[tid]
    np.savez(out / "rotation_db_7d.npz", X_train=Xtr, U_train=Utr, C_train_reps=Ctr,
             X_test=Xte, U_test=Ute, C_test_reps=Cte, C_test_unrot_reps=Cun,
             resolution=args.resolution, wavenumber=args.wavenumber)
    print(f"[build] saved {out / 'rotation_db_7d.npz'}", flush=True)


# ======================================================================= 3. approach-1 surrogate
_TRIL = np.tril_indices(6)
_DIAG = _TRIL[0] == _TRIL[1]


class CholMLP:
    """2-hidden-layer tanh MLP -> 21 Cholesky outputs -> strictly SPD full 6x6 C (approach 1)."""

    def __init__(self, hidden=(64, 64), seed: int = 0):
        self.hidden = tuple(hidden)
        self.seed = seed

    def _shapes(self, n_in):
        h1, h2 = self.hidden
        return [(n_in, h1), (h1,), (h1, h2), (h2,), (h2, 21), (21,)]

    def _unpack(self, w):
        out, p = [], 0
        for s in self._shapes(self.n_in):
            k = int(np.prod(s))
            out.append(w[p:p + k].reshape(s))
            p += k
        return out

    @staticmethod
    def _y_to_L(y):
        L = np.zeros((y.shape[0], 6, 6))
        v = y.copy()
        v[:, _DIAG] = np.exp(y[:, _DIAG])
        L[:, _TRIL[0], _TRIL[1]] = v
        return L

    def _forward(self, w, Xn):
        W1, b1, W2, b2, W3, b3 = self._unpack(w)
        h1 = np.tanh(Xn @ W1 + b1)
        h2 = np.tanh(h1 @ W2 + b2)
        y = h2 @ W3 + b3
        L = self._y_to_L(y)
        return (h1, h2, L), L @ L.transpose(0, 2, 1)

    def _loss_grad(self, w, Xn, T, Tn2, wd):
        W1, b1, W2, b2, W3, b3 = self._unpack(w)
        (h1, h2, L), P = self._forward(w, Xn)
        n = Xn.shape[0]
        R = P - T
        loss = float(np.mean(np.sum(R * R, axis=(1, 2)) / Tn2)) + wd * float(
            np.sum(W1 ** 2) + np.sum(W2 ** 2) + np.sum(W3 ** 2))
        dP = 2.0 * R / (Tn2[:, None, None] * n)
        dL = 2.0 * dP @ L
        gy = dL[:, _TRIL[0], _TRIL[1]]
        gy[:, _DIAG] *= L[:, _TRIL[0][_DIAG], _TRIL[1][_DIAG]]
        gW3 = h2.T @ gy + 2 * wd * W3; gb3 = gy.sum(0)
        ga2 = (gy @ W3.T) * (1 - h2 ** 2)
        gW2 = h1.T @ ga2 + 2 * wd * W2; gb2 = ga2.sum(0)
        ga1 = (ga2 @ W2.T) * (1 - h1 ** 2)
        gW1 = Xn.T @ ga1 + 2 * wd * W1; gb1 = ga1.sum(0)
        g = np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2, gW3.ravel(), gb3])
        return loss, g

    def fit(self, X, C, wd=1e-4, maxiter=3000):
        from scipy.optimize import minimize
        self.n_in = X.shape[1]
        self.mu = X.mean(0)
        self.sd = np.maximum(X.std(0), 1e-8)
        self.scale = float(np.median(np.trace(C, axis1=1, axis2=2)) / 3.0)
        Xn = (X - self.mu) / self.sd
        T = C / self.scale
        Tn2 = np.sum(T * T, axis=(1, 2))
        rng = np.random.default_rng(self.seed)
        parts = []
        for s in self._shapes(self.n_in):
            if len(s) == 2:
                parts.append(rng.normal(0, 1 / math.sqrt(s[0]), size=s).ravel())
            else:
                parts.append(np.zeros(s))
        parts[4] *= 0.01
        L0 = np.linalg.cholesky(T.mean(0))
        y0 = L0[_TRIL].copy()
        y0[_DIAG] = np.log(y0[_DIAG])
        parts[5] = y0
        w0 = np.concatenate(parts)
        res = minimize(self._loss_grad, w0, args=(Xn, T, Tn2, wd), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=maxiter, maxfun=2 * maxiter))
        self.w = res.x
        self.train_loss = float(res.fun)
        return self

    def predict(self, X):
        _, P = self._forward(self.w, (X - self.mu) / self.sd)
        return P * self.scale


def features(X: np.ndarray, U: np.ndarray, kind: str) -> np.ndarray:
    base = np.column_stack([X[:, 0], X[:, 1:4] / 90.0])
    if kind == "rotmat":
        return np.column_stack([base, U.reshape(-1, 9)])
    if kind == "euler":
        eul = np.column_stack(sm.rot3_to_euler(U))
        return np.column_stack([base, eul])
    raise ValueError(kind)


def fit_select(F, C, wd_grid, hidden, seed, maxiter):
    """Pick weight decay on an 85/15 split, then refit on all of (F, C)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(F))
    nv = max(4, int(0.15 * len(F)))
    va, tr = idx[:nv], idx[nv:]
    best = None
    for wd in wd_grid:
        m = CholMLP(hidden, seed).fit(F[tr], C[tr], wd=wd, maxiter=maxiter)
        e = float(np.mean(rel_fro(m.predict(F[va]), C[va])))
        if best is None or e < best[0]:
            best = (e, wd)
    model = CholMLP(hidden, seed).fit(F, C, wd=best[1], maxiter=maxiter)
    model.wd = best[1]
    model.val_err = best[0]
    return model


def approach2_solves() -> int:
    d = np.load(REPO / "materials" / "spinodoid_db_n32.npz")
    rho = d["X_base"][:, 0]
    return int(np.sum(np.where(rho <= 0.42, 4, 2)))


def cmd_train(args):
    out = Path(args.out)
    d = np.load(out / "rotation_db_7d.npz")
    Xtr, Utr, Ctr = d["X_train"], d["U_train"], d["C_train_reps"].mean(1)
    Xte, Ute, Cte_r, Cun_r = d["X_test"], d["U_test"], d["C_test_reps"], d["C_test_unrot_reps"]
    Cte = Cte_r.mean(1)
    h = Cte_r.shape[1] // 2
    truth_noise = rel_fro(Cte_r[:, :h].mean(1), Cte_r[:, h:].mean(1)) / 2.0   # noise of the 4-average truth

    # ---- approach 2: existing 4D surrogate + analytic rotation
    from spinodal_pytopo3d.continuous_fea import DEFAULT_SURROGATE_PATH
    from spinodal_pytopo3d.surrogate import SpinodoidSurrogate
    sur = SpinodoidSurrogate.load(DEFAULT_SURROGATE_PATH)
    C4 = sur.predict(Xte[:, 0], Xte[:, 1], Xte[:, 2], Xte[:, 3])
    pred_a2 = rotate_fea(C4, Ute)
    C0_oracle = np.stack([project_orthotropic(c) for c in Cun_r.mean(1)])
    pred_oracle = rotate_fea(C0_oracle, Ute)
    err_a2 = rel_fro(pred_a2, Cte)
    err_oracle = rel_fro(pred_oracle, Cte)
    n_a2 = approach2_solves()
    print(f"[train] test truth noise (4-avg) {100 * truth_noise.mean():.2f}% | approach 2 (4D surrogate + N^T C N): "
          f"{100 * err_a2.mean():.2f}% | oracle rotation-only {100 * err_oracle.mean():.2f}% | approach-2 DB cost {n_a2} solves",
          flush=True)

    # ---- approach 1: 7D surrogates on growing subsets
    n_full = len(Xtr)
    subsets = sorted(set([max(40, n_full // 8), max(80, n_full // 4), max(160, n_full // 2), n_full]))
    subsets = [s for s in subsets if s <= n_full]
    reps = d["C_train_reps"].shape[1]
    curves: Dict[str, list] = {}
    models = {}
    for kind in ("rotmat", "euler"):
        F_tr = features(Xtr, Utr, kind)
        F_te = features(Xte, Ute, kind)
        curves[kind] = []
        for s in subsets:
            t0 = time.perf_counter()
            m = fit_select(F_tr[:s], Ctr[:s], args.wd_grid, tuple(args.hidden), args.seed, args.maxiter)
            e = rel_fro(m.predict(F_te), Cte)
            curves[kind].append(dict(n_points=int(s), n_solves=int(s * reps), mean=float(e.mean()),
                                     median=float(np.median(e)), p90=float(np.percentile(e, 90)), wd=float(m.wd)))
            models[(kind, s)] = m
            print(f"[train] approach 1 ({kind:6s}) n={s:4d} ({s * reps:5d} solves) | test rel err mean "
                  f"{100 * e.mean():5.2f}% median {100 * np.median(e):5.2f}% p90 {100 * np.percentile(e, 90):5.2f}% "
                  f"| wd={m.wd:.0e} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # ---- rotational equivariance violation (physics requires C(QU) = Q * C(U))
    best = models[("rotmat", subsets[-1])]
    Q = random_rotations(len(Xte), args.seed + 5)
    C_U = best.predict(features(Xte, Ute, "rotmat"))
    C_QU = best.predict(features(Xte, Q @ Ute, "rotmat"))
    eqv_a1 = rel_fro(C_QU, rotate_fea(C_U, Q))
    eqv_a2 = rel_fro(rotate_fea(C4, Q @ Ute), rotate_fea(pred_a2, Q))
    # positive definiteness / invariants: eigenvalues of Kelvin-Mandel matrix must be rotation invariant
    print(f"[train] equivariance violation ||C(QU) - Q*C(U)||/||C||: approach 1 mean {100 * eqv_a1.mean():.2f}% "
          f"(max {100 * eqv_a1.max():.2f}%) | approach 2 {eqv_a2.max():.1e}", flush=True)

    res = dict(
        n_test=int(len(Xte)), test_reps=int(Cte_r.shape[1]), train_reps=int(reps),
        truth_noise_mean=float(truth_noise.mean()),
        approach2=dict(mean=float(err_a2.mean()), median=float(np.median(err_a2)),
                       p90=float(np.percentile(err_a2, 90)), n_solves=int(n_a2)),
        oracle_rotation_only=dict(mean=float(err_oracle.mean()), median=float(np.median(err_oracle)),
                                  p90=float(np.percentile(err_oracle, 90))),
        approach1=curves,
        equivariance=dict(approach1_mean=float(eqv_a1.mean()), approach1_max=float(eqv_a1.max()),
                          approach2_max=float(eqv_a2.max())),
    )
    with open(out / "train_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    np.savez(out / "train_preds.npz", err_a2=err_a2, err_oracle=err_oracle, truth_noise=truth_noise,
             eqv_a1=eqv_a1, eqv_a2=eqv_a2,
             err_a1_best=rel_fro(best.predict(features(Xte, Ute, "rotmat")), Cte))
    print(f"[train] saved {out / 'train_results.json'}", flush=True)


# ======================================================================= 4. report
def cmd_report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out)
    eq = json.load(open(out / "equiv_results.json", encoding="utf-8"))
    eqz = np.load(out / "equiv_results.npz")
    tr = json.load(open(out / "train_results.json", encoding="utf-8")) if (out / "train_results.json").exists() else None
    trz = np.load(out / "train_preds.npz") if (out / "train_preds.npz").exists() else None

    fig = plt.figure(figsize=(19.5, 11.5), dpi=150)
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.30, left=0.05, right=0.97, top=0.90, bottom=0.07)

    # (a) unrotated vs rotated RVE slices (columnar)
    ax = fig.add_subplot(gs[0, 0])
    U_demo = eqz["rots"][2]
    a, b, g = euler_of(U_demo)
    _, v0 = generate_spinodoid_rve(0.45, 30, 30, 0, resolution=64, wavenumber=DB_K, seed=7, periodic=True)
    _, v1 = generate_spinodoid_rve(0.45, 30, 30, 0, alpha=a, beta=b, gamma=g, resolution=64, wavenumber=DB_K,
                                   seed=7, periodic=True)
    tile = lambda v: np.tile(v[:, 32, :].T, (2, 2))
    ax.imshow(np.hstack([tile(v0), np.ones((128, 6)), tile(v1)]), cmap="bone_r", origin="lower", interpolation="nearest")
    ax.set_xticks([64, 198]); ax.set_xticklabels(["approach 2 cell\n(alpha=beta=gamma=0)", "approach 1 cell\n(rotated, still periodic)"])
    ax.set_yticks([])
    ax.set_title("(a) Columnar RVE x1-x3 slice, 2x2 periodic tiling", fontsize=11, fontweight="bold")

    # (b) equivalence error vs noise floor
    ax = fig.add_subplot(gs[0, 1])
    rows = eq["rows"]
    mats = list(dict.fromkeys(r["material"] for r in rows))
    rnames = list(dict.fromkeys(r["rotation"] for r in rows))
    width = 0.8 / len(rnames)
    for j, rn in enumerate(rnames):
        vals = [100 * next(r["rel_err"] for r in rows if r["material"] == m and r["rotation"] == rn) for m in mats]
        ax.bar(np.arange(len(mats)) + (j - len(rnames) / 2 + 0.5) * width, vals, width,
               color=plt.cm.viridis(j / max(len(rnames) - 1, 1)), label=rn)
    noise = [100 * np.mean([r["noise_floor"] for r in rows if r["material"] == m]) for m in mats]
    for i, nv in enumerate(noise):
        ax.hlines(nv, i - 0.42, i + 0.42, colors="red", linestyles="--", lw=2,
                  label="realization-noise floor" if i == 0 else None)
    ax.set_xticks(range(len(mats))); ax.set_xticklabels(mats)
    ax.set_ylabel("||C(rotated cell) - N^T C0 N||_F / ||C||_F  (%)")
    ax.set_title("(b) Rotated-cell homogenization vs analytic rotation", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # (c) directional Young's modulus, columnar random-1, x1-x3 plane
    ax = fig.add_subplot(gs[0, 2], projection="polar")
    C_all = eqz["C_all"]
    C0 = project_orthotropic(C_all[0, 0].mean(0))
    U = eqz["rots"][2]
    ang = np.linspace(0, 2 * np.pi, 361)
    dirs = np.column_stack([np.cos(ang), np.zeros_like(ang), np.sin(ang)])
    ax.plot(ang, directional_young(C_all[0, 2].mean(0), dirs), lw=2.5, color="#1f77b4", label="approach 1: homogenize rotated cell")
    ax.plot(ang, directional_young(rotate_fea(C0, U), dirs), lw=2, ls="--", color="#d62728", label="approach 2: N^T C0 N")
    ax.plot(ang, directional_young(C0, dirs), lw=1.2, color="0.6", label="unrotated C0")
    ax.set_title("(c) Columnar, random rotation: E(d) in x1-x3 plane", fontsize=11, fontweight="bold", pad=18)
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.32))

    if tr is not None:
        # (d) learning curve
        ax = fig.add_subplot(gs[1, 0:2])
        for kind, col, lab in (("rotmat", "#2563eb", "approach 1: 7D NN, rotation-matrix input"),
                               ("euler", "#f97316", "approach 1: 7D NN, Euler-angle input")):
            c = tr["approach1"][kind]
            ax.plot([p["n_solves"] for p in c], [100 * p["mean"] for p in c], "o-", lw=2.2, color=col, label=lab)
        ax.plot([tr["approach2"]["n_solves"]], [100 * tr["approach2"]["mean"]], "*", ms=20, color="#16a34a",
                label=f"approach 2: existing 4D surrogate + N^T C N ({tr['approach2']['n_solves']} solves)")
        ax.axhline(100 * tr["oracle_rotation_only"]["mean"], color="#16a34a", ls=":", lw=2,
                   label="approach 2 with exact (homogenized) C0: rotation-only error")
        ax.axhline(100 * tr["truth_noise_mean"], color="red", ls="--", lw=1.5, label="noise of test ground truth")
        ax.set_xscale("log")
        ax.set_xlabel("number of RVE homogenizations used for training")
        ax.set_ylabel("held-out rotated test: mean rel. Frobenius error (%)")
        ax.set_title(f"(d) Accuracy vs data cost on {tr['n_test']} held-out rotated RVEs", fontsize=11, fontweight="bold")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=9)

        # (e) equivariance violation
        ax = fig.add_subplot(gs[1, 2])
        ax.hist(100 * trz["eqv_a1"], bins=20, color="#2563eb", alpha=0.85, label="approach 1 (largest model)")
        ax.axvline(100 * tr["equivariance"]["approach2_max"], color="#16a34a", lw=3, label="approach 2 (exact, ~1e-16)")
        ax.set_xlabel("||C(Q U) - Q * C(U)||_F / ||C||_F  (%)")
        ax.set_ylabel("count")
        ax.set_title("(e) Rotational consistency of the predicted C", fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)

    fig.suptitle("Approach 1 (orientation as unit-cell parameter) vs approach 2 (analytic tensor rotation)",
                 fontsize=15, fontweight="bold")
    png = out / "rotation_study_summary.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print(f"[report] saved {png}", flush=True)


# ======================================================================= CLI
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--solver", choices=["fft_pcg", "fft_pcg_gpu"], default="fft_pcg")
        sp.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                        help="parallel processes (with --solver fft_pcg_gpu they share the GPU)")
        sp.add_argument("--resolution", type=int, default=DB_RES)
        sp.add_argument("--wavenumber", type=float, default=DB_K)
        sp.add_argument("--seed", type=int, default=2026)

    e = sub.add_parser("equiv"); common(e)
    e.add_argument("--n-random", type=int, default=6)
    e.add_argument("--reps", type=int, default=3, help="realizations per half (2*reps total)")
    b = sub.add_parser("build"); common(b)
    b.add_argument("--n-train", type=int, default=600)
    b.add_argument("--n-test", type=int, default=48)
    b.add_argument("--train-reps", type=int, default=2)
    b.add_argument("--test-reps", type=int, default=4)
    t = sub.add_parser("train")
    t.add_argument("--hidden", type=int, nargs=2, default=[64, 64])
    t.add_argument("--wd-grid", type=float, nargs="+", default=[1e-5, 1e-4, 1e-3])
    t.add_argument("--maxiter", type=int, default=3000)
    t.add_argument("--seed", type=int, default=0)
    sub.add_parser("report")
    args = p.parse_args()
    {"equiv": cmd_equiv, "build": cmd_build, "train": cmd_train, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
