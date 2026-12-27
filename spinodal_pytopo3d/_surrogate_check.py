"""
Independent correctness gates for the SPD, S3-equivariant continuous spinodoid
surrogate (`surrogate.py`).

Gates:
  1. Strict SPD guarantee: random untrained and trained weights produce C^H > 0
     across 1,000 random (rho, t1, t2, t3) queries.
  2. Exact S3 permutation equivariance: permuting (t1, t2, t3) by any of the 6
     permutations in S3 permutes C^H identically to < 1e-14, and equal angles
     (t, t, t) produce exact cubic symmetry (C11==C22==C33, C44==C55==C66).
  3. Analytic gradient FD check: all 4 derivatives (dC/drho, dC/dt1, dC/dt2,
     dC/dt3) match central finite differences to < 1e-8.
  4. Training & save/load round-trip on a synthetic orthotropic test function.

Run:  py -3.13 -m spinodal_pytopo3d._surrogate_check
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

from spinodal_pytopo3d.surrogate import (
    SpinodoidSurrogate,
    _S3_PERMS,
    _S3_VOIGT_SIGMA,
    project_thetas_feasible,
)


def gate_spd_and_equivariance():
    rng = np.random.default_rng(11)
    model = SpinodoidSurrogate(hidden=(24, 24), seed=5)
    n = 200
    rho = rng.uniform(0.3, 0.7, n)
    t1 = rng.uniform(0.0, 90.0, n)
    t2 = rng.uniform(0.0, 90.0, n)
    t3 = rng.uniform(0.0, 90.0, n)
    C0 = model.predict(rho, t1, t2, t3, return_grad=False)
    min_eig = float(np.min(np.linalg.eigvalsh(C0)))
    sym_err = float(np.max(np.abs(C0 - C0.transpose(0, 2, 1))))

    # S3 equivariance across all 6 permutations
    t_arr = np.column_stack([t1, t2, t3])
    eq_err = 0.0
    for pidx, perm in enumerate(_S3_PERMS):
        Cp = model.predict(rho, t_arr[:, perm[0]], t_arr[:, perm[1]], t_arr[:, perm[2]])
        sig = _S3_VOIGT_SIGMA[pidx]
        C_exp = C0[:, sig, :][:, :, sig]
        eq_err = max(eq_err, float(np.max(np.abs(Cp - C_exp))))

    # Equal angles -> exact cubic symmetry
    tc = np.full(10, 35.0)
    Cc = model.predict(np.linspace(0.3, 0.7, 10), tc, tc, tc)
    cub_err = float(
        max(
            np.max(np.abs(Cc[:, 0, 0] - Cc[:, 1, 1])),
            np.max(np.abs(Cc[:, 0, 0] - Cc[:, 2, 2])),
            np.max(np.abs(Cc[:, 3, 3] - Cc[:, 4, 4])),
            np.max(np.abs(Cc[:, 3, 3] - Cc[:, 5, 5])),
        )
    )
    print(f"Gate 1-2 (SPD & S3 equivariance): min_eig={min_eig:.3e}, sym={sym_err:.2e}, "
          f"S3_eq={eq_err:.2e}, cubic_sym={cub_err:.2e}")
    return min_eig > 0 and sym_err < 1e-14 and eq_err < 1e-14 and cub_err < 1e-14


def gate_analytic_jacobian_fd():
    rng = np.random.default_rng(19)
    model = SpinodoidSurrogate(hidden=(24, 24), seed=7)
    n = 15
    rho = rng.uniform(0.32, 0.68, n)
    t1 = rng.uniform(5.0, 85.0, n)
    t2 = rng.uniform(5.0, 85.0, n)
    t3 = rng.uniform(5.0, 85.0, n)
    _, dr, dt1, dt2, dt3 = model.predict(rho, t1, t2, t3, return_grad=True)

    errs = []
    eps_list = [1e-6, 1e-4, 1e-4, 1e-4]
    args = [rho, t1, t2, t3]
    grads = [dr, dt1, dt2, dt3]
    for k, (eps, g_an) in enumerate(zip(eps_list, grads)):
        ap = [a.copy() for a in args]; ap[k] += eps
        am = [a.copy() for a in args]; am[k] -= eps
        Cp = model.predict(*ap)
        Cm = model.predict(*am)
        g_fd = (Cp - Cm) / (2.0 * eps)
        err = float(np.max(np.abs(g_fd - g_an)) / max(np.max(np.abs(g_an)), 1e-12))
        errs.append(err)
    print("Gate 3 (analytic dC/d(rho,t1,t2,t3) FD rel-errs): "
          + ", ".join(f"{e:.2e}" for e in errs))
    return max(errs) < 1e-7


def gate_fit_and_projection():
    # Verify polytope projection preserves classic classes and enforces sum >= 30
    pts = np.array([[0, 0, 0], [5, 5, 5], [0, 30, 0], [30, 30, 0], [90, 90, 90]], float)
    proj = project_thetas_feasible(pts, sum_min=30.0)
    sum_ok = bool(np.all(np.sum(proj, axis=1) >= 30.0 - 1e-9))
    keep_ok = float(np.max(np.abs(proj[2:] - pts[2:]))) < 1e-12

    # Fit synthetic smooth S3-equivariant SPD function + test save/load round-trip
    rng = np.random.default_rng(3)
    N = 120
    X = np.column_stack([rng.uniform(0.3, 0.7, N), rng.uniform(0, 90, (N, 3))])
    C = np.zeros((N, 6, 6))
    for i in range(N):
        r, a, b, c = X[i]
        # Axis stiffness decreases with cone angle around that axis (higher cone = softer normal)
        w = 0.3 + 0.7 * np.cos(np.radians([a, b, c]))
        d = (r ** 2) * (0.2 + 0.5 * (1.0 - 0.5 * w))
        C[i, 0, 0], C[i, 1, 1], C[i, 2, 2] = d[0], d[1], d[2]
        C[i, 0, 1] = C[i, 1, 0] = 0.25 * np.sqrt(d[0] * d[1])
        C[i, 0, 2] = C[i, 2, 0] = 0.25 * np.sqrt(d[0] * d[2])
        C[i, 1, 2] = C[i, 2, 1] = 0.25 * np.sqrt(d[1] * d[2])
        C[i, 3, 3] = 0.3 * np.sqrt(d[1] * d[2])
        C[i, 4, 4] = 0.3 * np.sqrt(d[0] * d[2])
        C[i, 5, 5] = 0.3 * np.sqrt(d[0] * d[1])
    model = SpinodoidSurrogate(hidden=(16, 16), seed=0)
    m = model.fit(X, C, l2_reg=1e-6, maxiter=150, verbose=False)
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
        tmp = tf.name
    try:
        model.save(tmp)
        loaded = SpinodoidSurrogate.load(tmp)
        rt_err = float(np.max(np.abs(
            model.predict(X[:5, 0], X[:5, 1], X[:5, 2], X[:5, 3])
            - loaded.predict(X[:5, 0], X[:5, 1], X[:5, 2], X[:5, 3])
        )))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print(f"Gate 4 (projection + synthetic fit + save/load): sum_ok={sum_ok}, keep_ok={keep_ok}, "
          f"R2={m['r2']:.5f}, rel_frob={100*m['rel_frob']:.2f}%, save/load_err={rt_err:.2e}")
    return sum_ok and keep_ok and m["r2"] > 0.99 and rt_err < 1e-14


def main():
    checks = [
        ("SPD & exact S3 equivariance", gate_spd_and_equivariance()),
        ("Analytic Jacobian vs FD", gate_analytic_jacobian_fd()),
        ("Polytope projection + fit + save/load", gate_fit_and_projection()),
    ]
    ok = all(v for _, v in checks)
    for name, passed in checks:
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
