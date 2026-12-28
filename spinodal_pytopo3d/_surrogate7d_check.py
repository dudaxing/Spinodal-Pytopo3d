"""
Self-test gate for the 7D rotated-RVE surrogate and its FEA integration:
  1. Strict SPD output and exact invariance under the 24-element octahedral
     relabelling group (theta, U) -> (P theta, U G).
  2. Exact forward-mode Jacobian dC/d(rho, theta_k, omega_c) vs central FD,
     and `contract_grad` consistency.
  3. Learnability smoke test: fit synthetic rotated labels N^T C4D N.
  4. ContinuousSpinodoidFEA7D sensitivities (z, Frac, theta, SO(3) omega) vs FD,
     and a short MMA + SO(3) optimization run.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))

from spinodal_pytopo3d import spinodal_material as sm
from spinodal_pytopo3d.continuous_fea import (
    DEFAULT_SURROGATE_PATH,
    ContinuousOptOptions,
    optimize_continuous,
)
from spinodal_pytopo3d.continuous_fea7d import ContinuousSpinodoidFEA7D
from spinodal_pytopo3d.fast_filter import build_filter_fast
from spinodal_pytopo3d.run_cantilever import build_cantilever_supports, tip_load_force
from spinodal_pytopo3d.spinodal_fea import SpinodalParams
from spinodal_pytopo3d.surrogate import SpinodoidSurrogate
from spinodal_pytopo3d.surrogate7d import (
    SpinodoidSurrogate7D,
    _haar_rotation,
    octahedral_group,
    rel_frob,
    rotate_voigt_global,
)


def _random_inputs(n, seed):
    rng = np.random.default_rng(seed)
    rho = rng.uniform(0.3, 0.7, n)
    th = rng.uniform(5.0, 85.0, (n, 3))
    U = np.array([_haar_rotation(rng) for _ in range(n)])
    return rho, th, U


def _toy_model(seed=3):
    m = SpinodoidSurrogate7D(hidden=(24, 24), seed=seed)
    rng = np.random.default_rng(seed + 1)
    m.W3 = rng.normal(0.0, 0.3, m.W3.shape)
    m.b3 = rng.normal(0.0, 0.2, m.b3.shape)
    return m


def gate1_spd_and_octahedral_invariance():
    m = _toy_model()
    rho, th, U = _random_inputs(40, 7)
    C = m.predict(rho, th, U)
    min_eig = float(np.min(np.linalg.eigvalsh(C)))
    err = 0.0
    for G in octahedral_group():
        perm = [int(np.flatnonzero(np.abs(G[:, k]) > 0.5)[0]) for k in range(3)]
        Cg = m.predict(rho, th[:, perm], U @ G)
        err = max(err, float(np.max(rel_frob(Cg, C))))
    print(f"[gate1] min_eig={min_eig:.3e} | 24-element octahedral invariance max rel err={err:.2e}")
    assert min_eig > 0.0 and err < 1e-12


def gate2_jacobian_fd():
    m = _toy_model()
    rho, th, U = _random_inputs(6, 11)
    C, dC = m.predict(rho, th, U, return_grad=True)
    worst = 0.0
    for d in range(7):
        h = 1e-6 if d == 0 else (1e-4 if d < 4 else 1e-6)
        if d == 0:
            Cp = m.predict(rho + h, th, U); Cm = m.predict(rho - h, th, U)
        elif d < 4:
            tp = th.copy(); tp[:, d - 1] += h
            tm = th.copy(); tm[:, d - 1] -= h
            Cp = m.predict(rho, tp, U); Cm = m.predict(rho, tm, U)
        else:
            w = np.zeros((rho.size, 3)); w[:, d - 4] = h
            Cp = m.predict(rho, th, sm.rodrigues_exp(w) @ U)
            Cm = m.predict(rho, th, sm.rodrigues_exp(-w) @ U)
        fd = (Cp - Cm) / (2.0 * h)
        e = float(np.max(np.abs(fd - dC[:, d])) / max(np.max(np.abs(dC[:, d])), 1e-12))
        worst = max(worst, e)
    Mrand = np.random.default_rng(5).normal(size=(rho.size, 6, 6))
    G = m.contract_grad(rho, th, U, Mrand)
    gerr = float(np.max(np.abs(G - np.einsum("ndij,nij->nd", dC, Mrand))))
    print(f"[gate2] dC/d(rho,theta,omega) vs FD max rel err={worst:.2e} | contract_grad err={gerr:.2e}")
    assert worst < 1e-6 and gerr < 1e-12


def gate3_learnability():
    sur4 = SpinodoidSurrogate.load(DEFAULT_SURROGATE_PATH)
    rho, th, U = _random_inputs(500, 21)
    C = rotate_voigt_global(sur4.predict(rho, th[:, 0], th[:, 1], th[:, 2]), U)
    rv, tv, Uv = _random_inputs(100, 22)
    Cv = rotate_voigt_global(sur4.predict(rv, tv[:, 0], tv[:, 1], tv[:, 2]), Uv)
    m = SpinodoidSurrogate7D(hidden=(48, 48), seed=0)
    m.fit(rho, th, U, C, wd=1e-6, maxiter=600, verbose=False)
    e = float(np.mean(rel_frob(m.predict(rv, tv, Uv), Cv)))
    print(f"[gate3] synthetic rotated-4D labels: 600-iter 7D fit held-out rel-Frob={100*e:.2f}%")
    assert e < 0.12


def gate4_fea_sensitivities():
    m = _toy_model()
    nx, ny, nz = 6, 3, 3
    nele = nx * ny * nz
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F = tip_load_force(nx, ny, nz, ndof, "half-y")
    free, _ = build_cantilever_supports(nx, ny, nz, ndof, "half-y")
    H, Hs = build_filter_fast(nx, ny, nz, 1.4, mirror_y0=True)
    fea = ContinuousSpinodoidFEA7D(nx, ny, nz, F, free, H, Hs, use_pardiso=False,
                                   use_gpu=False, surrogate7d=m)
    rng = np.random.default_rng(31)
    z = rng.uniform(0.3, 0.9, nele)
    Fr = rng.uniform(0.35, 0.65, nele)
    t = [rng.uniform(15, 70, nele) for _ in range(3)]
    U = sm.euler_to_rot3(rng.uniform(-1, 1, nele), rng.uniform(-1, 1, nele), rng.uniform(-1, 1, nele))
    p = SpinodalParams(penal=3.0, beta=2.0, Emin=1e-4)
    o = fea.analyze_continuous(z, Fr, *t, p, U)
    idx = 0
    errs = {}

    def c_of(**kw):
        a = dict(z=z, Frac=Fr, t1=t[0], t2=t[1], t3=t[2], U_rot=U)
        a.update(kw)
        return fea.analyze_continuous(a["z"], a["Frac"], a["t1"], a["t2"], a["t3"], p, a["U_rot"])["c"]

    for name, vec, g, h in (("z", z, o["dc_dz"], 1e-6), ("Frac", Fr, o["dc_dFrac"], 1e-6),
                            ("t1", t[0], o["dc_dt1"], 1e-4), ("t2", t[1], o["dc_dt2"], 1e-4),
                            ("t3", t[2], o["dc_dt3"], 1e-4)):
        vp = vec.copy(); vp[idx] += h
        vm = vec.copy(); vm[idx] -= h
        fd = (c_of(**{name: vp}) - c_of(**{name: vm})) / (2 * h)
        errs[name] = abs(fd - g[idx]) / max(abs(fd), abs(g[idx]), 1e-12)
    we = 0.0
    for ax in range(3):
        w = np.zeros((nele, 3)); w[idx, ax] = 1e-6
        fd = (c_of(U_rot=sm.rodrigues_exp(w) @ U) - c_of(U_rot=sm.rodrigues_exp(-w) @ U)) / 2e-6
        we = max(we, abs(fd - o["dc_domega"][idx, ax]) / max(abs(fd), abs(o["dc_domega"][idx, ax]), 1e-12))
    errs["omega"] = we
    print("[gate4] FEA7D FD rel err: " + ", ".join(f"{k}={v:.2e}" for k, v in errs.items()))
    assert max(errs.values()) < 1e-5

    res = optimize_continuous(fea, ContinuousOptOptions(
        volfrac=0.2, max_iter=12, penal_steps=(1.0, 2.0), penal_iters=(6, 6),
        angle_subiters=2, angle_period=5, verbose=False,
    ))
    print(f"[gate4] 12-iter MMA+SO(3) with 7D material: c {res['history']['c'][0]:.4e} -> "
          f"{res['c']:.4e}, vol={res['vol']:.4f}")
    assert np.isfinite(res["c"]) and res["c"] < res["history"]["c"][0]


if __name__ == "__main__":
    gate1_spd_and_octahedral_invariance()
    gate2_jacobian_fd()
    gate3_learnability()
    gate4_fea_sensitivities()
    print("PASS")
