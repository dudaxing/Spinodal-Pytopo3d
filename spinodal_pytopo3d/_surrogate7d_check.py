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


def gate5_clip_jacobian_and_gpu_resident():
    # 1) Clip-bound Jacobian consistency (force diagonal log-cholesky into clip saturation)
    from spinodal_pytopo3d.surrogate7d import _DIAG_POS
    m = _toy_model(seed=9)
    m.b3[_DIAG_POS[0]] = 10.0     # > +6.0 clip
    m.b3[_DIAG_POS[5]] = -16.0    # < -12.0 clip
    rho, th, U = _random_inputs(4, 15)
    C_c, dC_c = m.predict(rho, th, U, return_grad=True)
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
        worst = max(worst, float(np.max(np.abs(fd - dC_c[:, d])) / max(np.max(np.abs(dC_c[:, d])), 1e-12)))
    print(f"[gate5:clip-FD] 7D clip-saturated Jacobian max rel err={worst:.2e}")
    assert worst < 1e-6

    # 2) GPU surrogate predict_gpu / contract_grad_gpu + full GPU-resident FEA7D parity
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() == 0:
            return
    except Exception:
        return

    C_g, dC_g = m.predict_gpu(rho, th, U, return_grad=True)
    c_diff = float(np.max(np.abs(cp.asnumpy(C_g) - C_c)))
    dc_diff = float(np.max(np.abs(cp.asnumpy(dC_g) - dC_c)))
    Mr = np.random.default_rng(19).normal(size=(rho.size, 6, 6))
    G_c = m.contract_grad(rho, th, U, Mr)
    G_g = cp.asnumpy(m.contract_grad_gpu(rho, th, U, Mr))
    g_diff = float(np.max(np.abs(G_g - G_c)))
    print(f"[gate5:sur-gpu] C diff={c_diff:.2e}, dC diff={dc_diff:.2e}, contract diff={g_diff:.2e}")
    assert c_diff < 1e-12 and dc_diff < 1e-12 and g_diff < 1e-12

    from spinodal_pytopo3d.run_continuous_spinodoid import build_bend_torsion_forces
    m_reg = _toy_model(seed=3)
    nx, ny, nz = 8, 3, 4
    nele = nx * ny * nz
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F2 = build_bend_torsion_forces(nx, ny, nz, ndof)
    free, _ = build_cantilever_supports(nx, ny, nz, ndof, "none")
    H, Hs = build_filter_fast(nx, ny, nz, 1.4)
    f_cpu = ContinuousSpinodoidFEA7D(nx, ny, nz, F2, free, H, Hs, use_pardiso=False, use_gpu=False, surrogate7d=m_reg)
    f_gpu = ContinuousSpinodoidFEA7D(nx, ny, nz, F2, free, H, Hs, use_pardiso=False, use_gpu=True, cg_tol=1e-11, surrogate7d=m_reg)
    rng = np.random.default_rng(41)
    z = rng.uniform(0.3, 0.9, nele); Fr = rng.uniform(0.35, 0.65, nele)
    t = [rng.uniform(15, 70, nele) for _ in range(3)]
    U2 = sm.euler_to_rot3(rng.uniform(-1, 1, nele), rng.uniform(-1, 1, nele), rng.uniform(-1, 1, nele))
    p = SpinodalParams(penal=3.0, beta=2.0, Emin=1e-4)
    oc = f_cpu.analyze_continuous(z, Fr, *t, p, U2)
    og = f_gpu.analyze_continuous(z, Fr, *t, p, U2)
    rel_c = abs(oc["c"] - og["c"]) / abs(oc["c"])
    rel_w = float(np.linalg.norm(oc["dc_domega"] - og["dc_domega"]) / max(np.linalg.norm(oc["dc_domega"]), 1e-12))
    print(f"[gate5:fea7d-gpu] 2-LC full-GPU vs CPU: rel_c={rel_c:.2e}, rel_dw={rel_w:.2e}")
    assert rel_c < 1e-9 and rel_w < 1e-8


def gate6_7d_stress_adjoint_tm_and_obstacle():
    from spinodal_pytopo3d.design_domain import box_mask
    from spinodal_pytopo3d.multiphysics import (
        ThermoMechanicalSpinodoidFEA,
        compute_pnorm_stress_and_grad,
        optimize_thermo_mechanical,
    )

    m = _toy_model(seed=5)
    nx, ny, nz = 8, 3, 4
    nele = nx * ny * nz
    nnodes = (nx + 1) * (ny + 1) * (nz + 1)
    ndof = 3 * nnodes
    F = tip_load_force(nx, ny, nz, ndof, "half-y")
    free, _ = build_cantilever_supports(nx, ny, nz, ndof, "half-y")
    H, Hs = build_filter_fast(nx, ny, nz, 1.4, mirror_y0=True)
    fea = ContinuousSpinodoidFEA7D(nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False, surrogate7d=m)

    rng = np.random.default_rng(53)
    z = rng.uniform(0.3, 0.85, nele); Fr = rng.uniform(0.35, 0.65, nele)
    t1, t2, t3 = [rng.uniform(15, 70, nele) for _ in range(3)]
    U = sm.euler_to_rot3(rng.uniform(-1, 1, nele), rng.uniform(-1, 1, nele), rng.uniform(-1, 1, nele))
    p = SpinodalParams(penal=3.0, beta=2.0, Emin=1e-4)

    o0 = fea.analyze_continuous(z, Fr, t1, t2, t3, p, U)
    s0 = compute_pnorm_stress_and_grad(fea, z, Fr, t1, t2, t3, p, U, o0, p_norm=8.0, q_relax=0.5)
    errs = {}
    for name, vec, grad, h in [
        ("z", z, s0["ds_dz"], 1e-6),
        ("Frac", Fr, s0["ds_dFrac"], 1e-6),
        ("t1", t1, s0["ds_dt1"], 1e-4),
        ("t2", t2, s0["ds_dt2"], 1e-4),
        ("t3", t3, s0["ds_dt3"], 1e-4),
    ]:
        idx_v = int(np.argmax(np.abs(grad)))
        vp = vec.copy(); vp[idx_v] += h
        vm = vec.copy(); vm[idx_v] -= h
        kwp = dict(z=z, Frac=Fr, t1=t1, t2=t2, t3=t3); kwp[name] = vp
        kwm = dict(z=z, Frac=Fr, t1=t1, t2=t2, t3=t3); kwm[name] = vm
        op = fea.analyze_continuous(**kwp, params=p, U_rot=U)
        sp_v = compute_pnorm_stress_and_grad(fea, **kwp, params=p, U_rot=U, ana_out=op)["sigma_pn"]
        om = fea.analyze_continuous(**kwm, params=p, U_rot=U)
        sm_v = compute_pnorm_stress_and_grad(fea, **kwm, params=p, U_rot=U, ana_out=om)["sigma_pn"]
        fd = (sp_v - sm_v) / (2.0 * h)
        errs[name] = abs(fd - grad[idx_v]) / max(abs(fd), abs(grad[idx_v]), 1e-10)
    idx_w = int(np.argmax(np.linalg.norm(s0["ds_domega"], axis=1)))
    we = 0.0
    for ax in range(3):
        dw = np.zeros((nele, 3)); dw[idx_w, ax] = 1e-6
        Up, Um = sm.rodrigues_exp(dw) @ U, sm.rodrigues_exp(-dw) @ U
        sp_v = compute_pnorm_stress_and_grad(
            fea, z, Fr, t1, t2, t3, p, Up, fea.analyze_continuous(z, Fr, t1, t2, t3, p, Up)
        )["sigma_pn"]
        sm_v = compute_pnorm_stress_and_grad(
            fea, z, Fr, t1, t2, t3, p, Um, fea.analyze_continuous(z, Fr, t1, t2, t3, p, Um)
        )["sigma_pn"]
        fd = (sp_v - sm_v) / 2e-6
        we = max(we, abs(fd - s0["ds_domega"][idx_w, ax]) / max(abs(fd), abs(s0["ds_domega"][idx_w, ax]), 1e-10))
    errs["omega"] = we
    print("[gate6:7d-stress-FD] " + ", ".join(f"{k}={v:.2e}" for k, v in errs.items()))
    assert max(errs.values()) < 1e-5

    # 7D GPU stress adjoint parity (exercises contract_grad_gpu + GPU adjoint solve)
    try:
        import cupy as cp
        has_gpu = cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        has_gpu = False
    if has_gpu:
        fea_g = ContinuousSpinodoidFEA7D(
            nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=True, cg_tol=1e-11, surrogate7d=m
        )
        og = fea_g.analyze_continuous(z, Fr, t1, t2, t3, p, U)
        sg = compute_pnorm_stress_and_grad(fea_g, z, Fr, t1, t2, t3, p, U, og, p_norm=8.0, q_relax=0.5)
        rel_spn = abs(sg["sigma_pn"] - s0["sigma_pn"]) / max(abs(s0["sigma_pn"]), 1e-12)
        rel_sw = float(
            np.linalg.norm(sg["ds_domega"] - s0["ds_domega"])
            / max(np.linalg.norm(s0["ds_domega"]), 1e-12)
        )
        print(f"[gate6:7d-stress-gpu] rel_sigma_pn={rel_spn:.2e}, rel_ds_domega={rel_sw:.2e}")
        assert rel_spn < 1e-9 and rel_sw < 1e-8

    # 7D stress-constrained MMA (m=2) + passive_void obstacle
    pv = box_mask(nx, ny, nz, 3.0, 5.0, 0.0, 3.0, 1.0, 3.0)
    res_free = optimize_continuous(fea, ContinuousOptOptions(
        volfrac=0.25, max_iter=15, penal_steps=(1.0, 2.0), penal_iters=(7, 8),
        beta_period=10, beta_max=2.0, angle_subiters=0, passive_void=pv, verbose=False,
    ))
    o_f = fea.analyze_continuous(
        res_free["z"], res_free["Frac"], res_free["theta1_raw"], res_free["theta2_raw"],
        res_free["theta3_raw"], res_free["params"], res_free["U_rot"],
    )
    s_free = compute_pnorm_stress_and_grad(
        fea, res_free["z"], res_free["Frac"], res_free["theta1_raw"], res_free["theta2_raw"],
        res_free["theta3_raw"], res_free["params"], res_free["U_rot"], o_f,
    )["sigma_pn"]
    res_con = optimize_continuous(fea, ContinuousOptOptions(
        volfrac=0.25, max_iter=18, penal_steps=(1.0, 2.0), penal_iters=(7, 11),
        beta_period=10, beta_max=2.0, angle_subiters=2, angle_period=9,
        passive_void=pv, max_stress=0.88 * s_free, verbose=False,
    ))
    s_con = res_con["history"]["sigma_pn"][-1]
    assert float(np.max(res_con["rho_bar"][pv])) == 0.0
    assert s_con < s_free and abs(res_con["vol"] - 0.25) < 0.025
    print(f"[gate6:7d-mma2+void] sigma_pn {s_free:.3e} -> {s_con:.3e}, void=0 OK")

    # 7D coupled thermo-mechanical optimization
    fea.set_passive_void(None)
    yy, xx, zz = np.meshgrid(np.arange(ny + 1), np.arange(nx + 1), np.arange(nz + 1), indexing="ij")
    sink = (xx.ravel(order="F") == 0)
    Q = np.full(nnodes, 1.0 / nnodes, dtype=np.float64); Q[sink] = 0.0
    tm7 = ThermoMechanicalSpinodoidFEA(fea, Q, np.flatnonzero(~sink), use_pardiso=False)
    res_tm = optimize_thermo_mechanical(tm7, ContinuousOptOptions(
        volfrac=0.25, max_iter=12, penal_steps=(1.0, 2.0), penal_iters=(6, 6),
        beta_period=6, beta_max=2.0, angle_subiters=0, verbose=False,
    ))
    print(f"[gate6:7d-TM] J={res_tm['J']:.4f}, vol={res_tm['vol']:.4f}")
    assert res_tm["J"] < 1.0 and abs(res_tm["vol"] - 0.25) < 0.02


if __name__ == "__main__":
    gate1_spd_and_octahedral_invariance()
    gate2_jacobian_fd()
    gate3_learnability()
    gate4_fea_sensitivities()
    gate5_clip_jacobian_and_gpu_resident()
    gate6_7d_stress_adjoint_tm_and_obstacle()
    print("PASS")
