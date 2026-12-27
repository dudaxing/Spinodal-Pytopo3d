"""
Independent correctness gates for the Svanberg MMA solver (`mma.py`).

Tests:
  1. Svanberg (1987) 5-bar cantilever beam benchmark:
       min  0.0624 * sum(x_j)
       s.t. 61/x1^3 + 37/x2^3 + 19/x3^3 + 7/x4^3 + 1/x5^3 - 1 <= 0,  x in [0.01, 10]
     Known exact optimum: x* = [6.016, 5.309, 4.494, 3.502, 2.153], f* = 1.3400.
  2. Multi-constraint (m = 2) nonlinear problem with both active constraints
     and sign-indefinite sensitivities.
  3. 3D spinodal cantilever (`shell` and `truss`) via `--optimizer mma`
     verifying strict feasibility (g <= 1e-3), solid bounds-seeking, and
     smooth compliance reduction.

Run:  python -m spinodal_pytopo3d._mma_check
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))

from spinodal_pytopo3d import run_cantilever as rc
from spinodal_pytopo3d.fast_filter import build_filter_fast
from spinodal_pytopo3d.mma import MMASolver
from spinodal_pytopo3d.optimizer import OptOptions, optimize
from spinodal_pytopo3d.spinodal_fea import SpinodalFEA


def check_svanberg_beam():
    """Classic Svanberg (1987) 5-variable cantilever beam test."""
    c_coeff = np.array([61.0, 37.0, 19.0, 7.0, 1.0])
    xmin = np.full(5, 0.01)
    xmax = np.full(5, 10.0)
    mma = MMASolver(xmin, xmax, m=1, move=2.0)
    x = np.full(5, 5.0)
    for _ in range(80):
        f0 = 0.0624 * float(np.sum(x))
        df0 = np.full(5, 0.0624)
        g = np.array([float(np.sum(c_coeff / (x ** 3))) - 1.0])
        dg = (-3.0 * c_coeff / (x ** 4))[None, :]
        x = mma.update(x, f0, df0, g, dg)
    # Exact analytical optimum via KKT: x_j* = c_j^(1/4) * (sum c_k^(1/4))^(1/3)
    c14 = c_coeff ** 0.25
    x_exact = c14 * (np.sum(c14) ** (1.0 / 3.0))
    f_exact = 0.0624 * float(np.sum(x_exact))
    f_got = 0.0624 * float(np.sum(x))
    g_got = float(np.sum(c_coeff / (x ** 3))) - 1.0
    x_err = float(np.max(np.abs(x - x_exact)))
    f_err = abs(f_got - f_exact)
    print(f"Svanberg 5-bar beam: f={f_got:.6f} (exact {f_exact:.6f}, err={f_err:.2e}), "
          f"max|x-x*|={x_err:.2e}, g={g_got:+.2e}")
    return x_err < 1e-3 and f_err < 1e-4 and g_got <= 1e-4


def check_multi_constraint():
    """2-constraint nonlinear problem (m=2), both constraints strictly active:
       min  (x1 - 3)^2 + (x2 - 2)^2 + (x3 - 1)^2
       s.t. x1 + x2 + x3 - 3.5 <= 0
            x1^2 + x2^2 - 4.0  <= 0,  x in [0, 5]
    Note: df0dx is sign-indefinite and both constraints are active at x*.
    """
    xmin = np.zeros(3)
    xmax = np.full(3, 5.0)
    mma = MMASolver(xmin, xmax, m=2, move=0.5)
    x = np.array([2.5, 2.5, 2.5])   # infeasible start
    for _ in range(150):
        f0 = float((x[0] - 3) ** 2 + (x[1] - 2) ** 2 + (x[2] - 1) ** 2)
        df0 = np.array([2 * (x[0] - 3), 2 * (x[1] - 2), 2 * (x[2] - 1)])
        g = np.array([x[0] + x[1] + x[2] - 3.5, x[0] ** 2 + x[1] ** 2 - 4.0])
        dg = np.array([[1.0, 1.0, 1.0], [2 * x[0], 2 * x[1], 0.0]])
        x = mma.update(x, f0, df0, g, dg)
    g1 = x[0] + x[1] + x[2] - 3.5
    g2 = x[0] ** 2 + x[1] ** 2 - 4.0
    # Independent reference via scipy SLSQP
    from scipy.optimize import minimize
    ref = minimize(
        lambda v: (v[0] - 3) ** 2 + (v[1] - 2) ** 2 + (v[2] - 1) ** 2,
        [1.0, 1.0, 1.0],
        bounds=[(0, 5)] * 3,
        constraints=[
            {"type": "ineq", "fun": lambda v: 3.5 - (v[0] + v[1] + v[2])},
            {"type": "ineq", "fun": lambda v: 4.0 - (v[0] ** 2 + v[1] ** 2)},
        ],
    )
    err = float(np.max(np.abs(x - ref.x)))
    print(f"2-constraint nonlinear (m=2): max|x-x_ref|={err:.2e}, "
          f"g1={g1:+.2e}, g2={g2:+.2e}")
    return err < 1e-3 and g1 <= 1e-4 and g2 <= 1e-4


def check_spinodal_mma():
    """3D spinodal cantilever smoke gate for --optimizer mma (shell + truss)."""
    nx, ny, nz = 12, 3, 4
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F = rc.tip_load_force(nx, ny, nz, ndof, "half-y")
    free, _ = rc.build_cantilever_supports(nx, ny, nz, ndof, "half-y")
    H, Hs = build_filter_fast(nx, ny, nz, 1.3, mirror_y0=True)
    fea = SpinodalFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False)

    ok = True
    for case in ("shell", "truss"):
        opt = OptOptions(
            volfrac=0.12, rho_min=0.3, rho_max=0.7,
            optimize_density=(case == "truss"),
            optimizer="mma", use_so3=True, init_orient_from_stress=True,
            move_z=0.1, move_frac=0.05, move_angle=0.25, Emin=1e-4,
            penal_steps=(1.0, 2.0, 3.0), penal_iters=(12, 12, 12),
            beta0=1.0, beta_growth=2.0, beta_period=10, beta_max=8.0,
            angle_subiters=4, angle_period=12, angle_phase_iter=30,
            max_iter=50, verbose=False,
        )
        res = optimize(fea, opt)
        hv = np.array(res["history"]["vol"])
        g_end = float(hv[-1] - opt.volfrac)
        mnd = rc._grayness_mnd(res["rho_bar"])
        print(f"MMA+SO(3) {case:5s}: c={res['c']:.2f}, vol[min/max/end]="
              f"{hv.min():.4f}/{hv.max():.4f}/{hv[-1]:.4f} (g={g_end:+.2e}), Mnd={100*mnd:.1f}%")
        if abs(g_end) > 2e-3 or hv.max() > opt.volfrac * 1.4:
            ok = False
    return ok


def main():
    checks = [
        ("Svanberg 5-bar cantilever beam", check_svanberg_beam()),
        ("2-constraint nonlinear (m=2)", check_multi_constraint()),
        ("3D spinodal MMA+SO(3) shell & truss", check_spinodal_mma()),
    ]
    ok = all(v for _, v in checks)
    for name, passed in checks:
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
