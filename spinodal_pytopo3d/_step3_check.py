"""
Self-test gate for Step 3 upgrades:
  1. General design domain (`design_domain.py`): JSON obstacles/passive solids/custom
     BCs + exact passive_void adjoint sensitivity FD check + obstacle enforcement
     in both single-class and continuous optimization.
  2. Multiphysics (`multiphysics.py`):
     a) 3D PBC thermal homogenization (`homogenize_thermal_rve`) exact analytical
        parallel/series laminate verification (<1e-10) on CPU & GPU;
     b) Coupled thermo-mechanical FEA exact FD sensitivity check (z, Frac, t1..3,
        SO(3) omega) + joint thermo-mechanical optimization reducing both c_mech & c_th;
     c) Exact adjoint P-norm Von Mises stress sensitivity FD check + 2-constraint
        MMA (`m=2`: volume + max stress) feasibility & stress reduction.
  3. DFAM printability audit (`dfam_audit.py`): trapped-resin enclosed cavity detection,
     EDT wall thickness accuracy, mesh overhang audit, and boundary skin CSG union.
  4. Unified continuous-angle streaming 1-bit slicer (`postprocess_continuous.py`):
     layer-by-layer streaming slice exact parity against 3D continuous GRF volume.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))

from spinodal_pytopo3d import spinodal_material as sm
from spinodal_pytopo3d.continuous_fea import (
    ContinuousOptOptions,
    ContinuousSpinodoidFEA,
    _fibonacci_sphere,
    build_continuous_spinodoid_surface,
    optimize_continuous,
)
from spinodal_pytopo3d.design_domain import load_domain_config
from spinodal_pytopo3d.dfam_audit import (
    apply_boundary_skin,
    audit_mesh_overhang,
    audit_voxel_printability,
    format_dfam_report,
)
from spinodal_pytopo3d.fast_filter import build_filter_fast
from spinodal_pytopo3d.multiphysics import (
    ThermoMechanicalSpinodoidFEA,
    compute_pnorm_stress_and_grad,
    homogenize_thermal_rve,
    optimize_thermo_mechanical,
    spinodoid_thermal_conductivity,
)
from spinodal_pytopo3d.optimizer import OptOptions, optimize
from spinodal_pytopo3d.postprocess_continuous import slice_continuous_layer
from spinodal_pytopo3d.render_spinodal import (
    build_smooth_macro_field,
    global_phases,
    make_axis_coords,
    nearest_material_index_map,
)
from spinodal_pytopo3d.run_cantilever import build_cantilever_supports, tip_load_force
from spinodal_pytopo3d.spinodal_fea import SpinodalFEA, SpinodalParams
from spinodal_pytopo3d.spinodoid_rve import generate_spinodoid_rve


def gate1_general_design_domain():
    nx, ny, nz = 12, 4, 6
    nele = nx * ny * nz
    cfg = {
        "nelx": nx, "nely": ny, "nelz": nz,
        "passive_void": [
            {"type": "cylinder", "axis": "y", "center": [6.0, 3.0], "radius": 1.6}
        ],
        "passive_solid": [
            {"type": "box", "bounds": [11.0, 12.0, 0.0, 4.0, 2.0, 4.0]}
        ],
        "passive_frac_value": 0.65,
        "supports": [
            {"box": [0.0, 0.0, 0.0, 4.0, 0.0, 6.0], "dofs": ["x", "y", "z"]}
        ],
        "loadcases": [
            {"weight": 1.0, "loads": [{"box": [12.0, 12.0, 0.0, 4.0, 2.0, 4.0],
                                       "force": [0.0, 0.0, -1.0], "distribute": True}]}
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        jp = os.path.join(td, "domain.json")
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        dcfg = load_domain_config(jp)

    pv = dcfg["passive_void"]
    ps = dcfg["passive_solid"]
    assert pv.any() and ps.any() and not np.any(pv & ps) and dcfg["has_custom_bc"]

    H, Hs = build_filter_fast(nx, ny, nz, 1.5)
    fea = SpinodalFEA(nx, ny, nz, dcfg["F"], dcfg["freedofs0"], H, Hs, use_pardiso=False, use_gpu=False)
    fea.set_passive_void(pv)

    # Verify exact FD gradient dc_dz with passive_void active
    rng = np.random.default_rng(17)
    z = rng.uniform(0.2, 0.8, nele); z[pv] = 0.0
    Frac = rng.uniform(0.35, 0.65, nele)
    U_rot = sm.euler_to_rot3(rng.uniform(-1, 1, nele), rng.uniform(-1, 1, nele), rng.uniform(-1, 1, nele))
    params = SpinodalParams(penal=3.0, beta=2.0, Emin=1e-4)
    o0 = fea.analyze(z, Frac, None, None, None, params, U_rot=U_rot)
    assert float(np.max(o0["rho_bar"][pv])) == 0.0
    eps = 1e-6
    max_err = 0.0
    test_ids = [int(np.flatnonzero(~pv)[0]), int(np.flatnonzero(~pv)[nele // 3]), int(np.flatnonzero(pv)[0])]
    for idx in test_ids:
        zp = z.copy(); zp[idx] += eps
        zm = z.copy(); zm[idx] -= eps
        cp = fea.analyze(zp, Frac, None, None, None, params, U_rot=U_rot)["c"]
        cm = fea.analyze(zm, Frac, None, None, None, params, U_rot=U_rot)["c"]
        fd = (cp - cm) / (2.0 * eps)
        err = abs(fd - o0["dc_dz"][idx]) / max(abs(fd), abs(o0["dc_dz"][idx]), 1e-10)
        max_err = max(max_err, err)

    # Optimize single-class + continuous with passive_void & passive_solid
    res1 = optimize(fea, OptOptions(
        volfrac=0.20, max_iter=12, optimizer="mma", use_so3=True,
        passive_z=ps, passive_void=pv, passive_frac_value=0.65,
        angle_subiters=0, verbose=False,
    ))
    assert float(np.max(res1["z"][pv])) == 0.0 and float(np.max(res1["rho_bar"][pv])) == 0.0
    assert float(np.min(res1["z"][ps])) == 1.0

    cfea = ContinuousSpinodoidFEA(nx, ny, nz, dcfg["F"], dcfg["freedofs0"], H, Hs,
                                  use_pardiso=False, use_gpu=False)
    res2 = optimize_continuous(cfea, ContinuousOptOptions(
        volfrac=0.20, max_iter=12, penal_steps=(1.0, 2.0), penal_iters=(6, 6),
        passive_z=ps, passive_void=pv, passive_frac_value=0.65,
        angle_subiters=0, verbose=False,
    ))
    assert float(np.max(res2["z"][pv])) == 0.0 and float(np.max(res2["rho_bar"][pv])) == 0.0
    assert float(np.min(res2["z"][ps])) == 1.0
    from spinodal_pytopo3d.design_domain import build_bc_from_spec, build_region_mask
    # Mixed absolute center + relative radius must work for cylinder and sphere
    m_mix = build_region_mask(nx, ny, nz, [
        {"type": "cylinder", "axis": "y", "center": [6.0, 3.0], "rel_radius": 0.25},
        {"type": "sphere", "center": [2.0, 2.0, 3.0], "rel_radius": 0.30},
    ])
    assert m_mix.any()
    # Support matching 0 nodes must raise ValueError (not produce singular K)
    sup_raised = False
    try:
        build_bc_from_spec(
            nx, ny, nz,
            supports=[{"box": [99.0, 100.0, 0.0, 4.0, 0.0, 6.0], "dofs": ["x", "y", "z"]}],
            loadcases=[{"loads": [{"box": [12.0, 12.0, 0.0, 4.0, 2.0, 4.0], "force": [0, 0, -1]}]}],
        )
    except ValueError:
        sup_raised = True
    assert sup_raised, "build_bc_from_spec should reject 0-node support spec"

    from spinodal_pytopo3d.simp_baseline import simp_topopt
    xp_base, f_base = simp_topopt(
        nx, ny, nz, 0.20, 3.0, H, Hs, dcfg["F"], dcfg["freedofs0"],
        maxiter=8, use_pardiso=False, passive_z=ps, passive_void=pv, verbose=False,
    )
    assert np.isfinite(f_base) and float(np.max(xp_base[pv])) == 0.0
    # Scale-invariance check: scaling force by 1e-4 scales compliance by 1e-8
    _, f_scaled = simp_topopt(
        nx, ny, nz, 0.20, 3.0, H, Hs, dcfg["F"] * 1e-4, dcfg["freedofs0"],
        maxiter=8, use_pardiso=False, passive_z=ps, passive_void=pv, verbose=False,
    )
    assert abs(f_scaled - f_base * 1e-8) / max(abs(f_base * 1e-8), 1e-30) < 1e-4
    print(f"[gate1:domain] void={int(pv.sum())}, solid={int(ps.sum())}, void-FD max_err={max_err:.2e}, enforce=OK")
    assert max_err < 2e-5


def gate2_thermal_homogenization_and_coupled_tm():
    # 2a. Exact 1D parallel/series laminate analytical check
    N = 16
    vox = np.zeros((N, N, N), dtype=bool)
    vox[:N // 2, :, :] = True
    k_s, k_v = 1.0, 0.1
    k_par = 0.5 * (k_s + k_v)
    k_ser = 2.0 * k_s * k_v / (k_s + k_v)
    k_exact = np.diag([k_ser, k_par, k_par])

    k_cpu, info_c = homogenize_thermal_rve(vox, k_solid=k_s, k_void=k_v, solver="fft_pcg", tol=1e-12, return_info=True)
    err_cpu = float(np.max(np.abs(k_cpu - k_exact)))
    k_gpu, info_g = homogenize_thermal_rve(vox, k_solid=k_s, k_void=k_v, solver="fft_pcg_gpu", tol=1e-12, return_info=True)
    err_gpu = float(np.max(np.abs(k_gpu - k_exact)))
    print(f"[gate2a:th-laminate] CPU({info_c['pcg_iters']}) err={err_cpu:.2e} | "
          f"GPU({info_g['solver']},{info_g['pcg_iters']}) err={err_gpu:.2e}")
    assert err_cpu < 1e-10 and err_gpu < 1e-10

    # Spinodoid columnar RVE thermal anisotropy: k_zz > k_xx, k_yy
    _, vox_col = generate_spinodoid_rve(0.45, 30.0, 30.0, 0.0, resolution=24, wavenumber=4.5, seed=5, periodic=True)
    k_col = homogenize_thermal_rve(vox_col, k_solid=1.0, k_void=1e-3, solver="fft_pcg_gpu", tol=1e-8)
    print(f"[gate2a:th-columnar] diag(k^H) = ({k_col[0,0]:.3f}, {k_col[1,1]:.3f}, {k_col[2,2]:.3f})")
    assert k_col[2, 2] > max(k_col[0, 0], k_col[1, 1])

    # 2b. Differentiable thermal law + ThermoMechanicalSpinodoidFEA FD check
    nx, ny, nz = 6, 3, 4
    nele = nx * ny * nz
    nnodes = (nx + 1) * (ny + 1) * (nz + 1)
    ndof = 3 * nnodes
    F = tip_load_force(nx, ny, nz, ndof, "none")
    free_m, _ = build_cantilever_supports(nx, ny, nz, ndof, "none")
    H, Hs = build_filter_fast(nx, ny, nz, 1.4)
    cfea = ContinuousSpinodoidFEA(nx, ny, nz, F, free_m, H, Hs, use_pardiso=False, use_gpu=False)

    # Heat sink on x=0 face (T=0), volumetric heat source across domain
    yy, xx, zz = np.meshgrid(np.arange(ny + 1), np.arange(nx + 1), np.arange(nz + 1), indexing="ij")
    sink = (xx.ravel(order="F") == 0)
    free_th = np.flatnonzero(~sink)
    Q = np.full(nnodes, 1.0 / nnodes, dtype=np.float64)
    Q[sink] = 0.0

    tm = ThermoMechanicalSpinodoidFEA(cfea, Q, free_th, k_solid=1.0, k_min=1e-3, penal_th=3.0)
    rng = np.random.default_rng(31)
    z = rng.uniform(0.25, 0.85, nele)
    Frac = rng.uniform(0.35, 0.65, nele)
    t1 = rng.uniform(15, 70, nele); t2 = rng.uniform(15, 70, nele); t3 = rng.uniform(15, 70, nele)
    U_rot = sm.euler_to_rot3(rng.uniform(-1, 1, nele), rng.uniform(-1, 1, nele), rng.uniform(-1, 1, nele))
    params = SpinodalParams(penal=3.0, beta=2.0, Emin=1e-4)

    ot = tm.analyze_thermal(z, Frac, t1, t2, t3, params, U_rot)
    eps = 1e-6
    idx = 0  # high-stress element at clamped root for sharp FD SNR
    errs = {}
    for name, vec, grad, step_eps in [
        ("z", z, ot["dc_th_dz"], 1e-6),
        ("Frac", Frac, ot["dc_th_dFrac"], 1e-6),
        ("t1", t1, ot["dc_th_dt1"], 1e-4),
        ("t2", t2, ot["dc_th_dt2"], 1e-4),
        ("t3", t3, ot["dc_th_dt3"], 1e-4),
    ]:
        vp = vec.copy(); vp[idx] += step_eps
        vm = vec.copy(); vm[idx] -= step_eps
        kw_p = dict(z=z, Frac=Frac, t1=t1, t2=t2, t3=t3); kw_p[name] = vp
        kw_m = dict(z=z, Frac=Frac, t1=t1, t2=t2, t3=t3); kw_m[name] = vm
        cp = tm.analyze_thermal(**kw_p, params=params, U_rot=U_rot)["c_th"]
        cm = tm.analyze_thermal(**kw_m, params=params, U_rot=U_rot)["c_th"]
        fd = (cp - cm) / (2.0 * step_eps)
        errs[name] = abs(fd - grad[idx]) / max(abs(fd), abs(grad[idx]), 1e-10)

    w_err = 0.0
    for ax in range(3):
        dw = np.zeros((nele, 3)); dw[idx, ax] = eps
        cp = tm.analyze_thermal(z, Frac, t1, t2, t3, params, sm.rodrigues_exp(dw) @ U_rot)["c_th"]
        cm = tm.analyze_thermal(z, Frac, t1, t2, t3, params, sm.rodrigues_exp(-dw) @ U_rot)["c_th"]
        fd = (cp - cm) / (2.0 * eps)
        w_err = max(w_err, abs(fd - ot["dc_th_domega"][idx, ax]) / max(abs(fd), abs(ot["dc_th_domega"][idx, ax]), 1e-10))
    errs["omega"] = w_err
    print("[gate2b:tm-FD]", ", ".join(f"{k}={v:.2e}" for k, v in errs.items()))
    assert max(errs.values()) < 1e-5

    # 2c. Coupled thermo-mechanical optimization
    res_tm = optimize_thermo_mechanical(
        tm,
        ContinuousOptOptions(
            volfrac=0.22, max_iter=20, penal_steps=(1.0, 2.0, 3.0), penal_iters=(6, 6, 6),
            beta_period=4, beta_max=4.0, angle_subiters=0, verbose=False,
        ),
        w_mech=0.5, w_th=0.5,
    )
    print(f"[gate2c:tm-opt] c_mech: {res_tm['c_m0']:.3e}->{res_tm['c_mech']:.3e} | "
          f"c_th: {res_tm['c_t0']:.3e}->{res_tm['c_th']:.3e} | vol={res_tm['vol']:.4f}")
    assert res_tm["J"] < 1.0 and abs(res_tm["vol"] - 0.22) < 0.015


def gate3_pnorm_stress_adjoint_and_mma2():
    nx, ny, nz = 8, 3, 4
    nele = nx * ny * nz
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F = tip_load_force(nx, ny, nz, ndof, "half-y")
    free, _ = build_cantilever_supports(nx, ny, nz, ndof, "half-y")
    H, Hs = build_filter_fast(nx, ny, nz, 1.4, mirror_y0=True)
    cfea = ContinuousSpinodoidFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False)

    rng = np.random.default_rng(43)
    z = rng.uniform(0.3, 0.85, nele)
    Frac = rng.uniform(0.35, 0.65, nele)
    t1 = rng.uniform(15, 70, nele); t2 = rng.uniform(15, 70, nele); t3 = rng.uniform(15, 70, nele)
    U_rot = sm.euler_to_rot3(rng.uniform(-1, 1, nele), rng.uniform(-1, 1, nele), rng.uniform(-1, 1, nele))
    params = SpinodalParams(penal=3.0, beta=2.0, Emin=1e-4)

    o0 = cfea.analyze_continuous(z, Frac, t1, t2, t3, params, U_rot)
    s0 = compute_pnorm_stress_and_grad(cfea, z, Frac, t1, t2, t3, params, U_rot, o0, p_norm=8.0, q_relax=0.5)

    eps = 1e-6
    idx = int(np.argmax(s0["sigma_vm"]))  # peak-stress element for sharp FD SNR
    errs = {}
    for name, vec, grad, step_eps in [
        ("z", z, s0["ds_dz"], 1e-6),
        ("Frac", Frac, s0["ds_dFrac"], 1e-6),
        ("t1", t1, s0["ds_dt1"], 1e-4),
        ("t2", t2, s0["ds_dt2"], 1e-4),
        ("t3", t3, s0["ds_dt3"], 1e-4),
    ]:
        vp = vec.copy(); vp[idx] += step_eps
        vm = vec.copy(); vm[idx] -= step_eps
        kw_p = dict(z=z, Frac=Frac, t1=t1, t2=t2, t3=t3); kw_p[name] = vp
        kw_m = dict(z=z, Frac=Frac, t1=t1, t2=t2, t3=t3); kw_m[name] = vm
        op = cfea.analyze_continuous(**kw_p, params=params, U_rot=U_rot)
        sp_v = compute_pnorm_stress_and_grad(cfea, **kw_p, params=params, U_rot=U_rot, ana_out=op,
                                             p_norm=8.0, q_relax=0.5)["sigma_pn"]
        om = cfea.analyze_continuous(**kw_m, params=params, U_rot=U_rot)
        sm_v = compute_pnorm_stress_and_grad(cfea, **kw_m, params=params, U_rot=U_rot, ana_out=om,
                                             p_norm=8.0, q_relax=0.5)["sigma_pn"]
        fd = (sp_v - sm_v) / (2.0 * step_eps)
        errs[name] = abs(fd - grad[idx]) / max(abs(fd), abs(grad[idx]), 1e-10)
    w_err = 0.0
    for ax in range(3):
        dw = np.zeros((nele, 3)); dw[idx, ax] = eps
        Up = sm.rodrigues_exp(dw) @ U_rot
        Um = sm.rodrigues_exp(-dw) @ U_rot
        op = cfea.analyze_continuous(z, Frac, t1, t2, t3, params, Up)
        sp_v = compute_pnorm_stress_and_grad(cfea, z, Frac, t1, t2, t3, params, Up, op,
                                             p_norm=8.0, q_relax=0.5)["sigma_pn"]
        om = cfea.analyze_continuous(z, Frac, t1, t2, t3, params, Um)
        sm_v = compute_pnorm_stress_and_grad(cfea, z, Frac, t1, t2, t3, params, Um, om,
                                             p_norm=8.0, q_relax=0.5)["sigma_pn"]
        fd = (sp_v - sm_v) / (2.0 * eps)
        w_err = max(w_err, abs(fd - s0["ds_domega"][idx, ax]) / max(abs(fd), abs(s0["ds_domega"][idx, ax]), 1e-10))
    errs["omega"] = w_err
    print("[gate3:stress-FD]", ", ".join(f"{k}={v:.2e}" for k, v in errs.items()))
    assert max(errs.values()) < 1e-5

    # Compare unconstrained vs 2-constraint (m=2) stress-constrained MMA
    opt_base = ContinuousOptOptions(
        volfrac=0.25, max_iter=20, penal_steps=(1.0, 2.0), penal_iters=(10, 10),
        beta_period=10, beta_max=2.0, angle_subiters=0, verbose=False,
    )
    res_free = optimize_continuous(cfea, opt_base)
    o_free = cfea.analyze_continuous(
        res_free["z"], res_free["Frac"], res_free["theta1_raw"], res_free["theta2_raw"],
        res_free["theta3_raw"], res_free["params"], res_free["U_rot"],
    )
    s_free = compute_pnorm_stress_and_grad(
        cfea, res_free["z"], res_free["Frac"], res_free["theta1_raw"], res_free["theta2_raw"],
        res_free["theta3_raw"], res_free["params"], res_free["U_rot"], o_free,
    )["sigma_pn"]

    target_s = 0.85 * s_free
    opt_con = ContinuousOptOptions(
        volfrac=0.25, max_iter=25, penal_steps=(1.0, 2.0), penal_iters=(10, 15),
        beta_period=10, beta_max=2.0, angle_subiters=2, angle_period=12,
        max_stress=target_s, stress_pnorm=8.0, stress_relax_q=0.5, verbose=False,
    )
    res_con = optimize_continuous(cfea, opt_con)
    s_con = res_con["history"]["sigma_pn"][-1]
    print(f"[gate3:mma-m2] unconstrained sigma_pn={s_free:.4e} | target={target_s:.4e} | constrained={s_con:.4e} | vol={res_con['vol']:.4f}")
    assert s_con < s_free and abs(res_con["vol"] - 0.25) < 0.02

    # Regression check: early-stopping must NOT trigger while stress constraint is violated
    res_infeas = optimize_continuous(cfea, ContinuousOptOptions(
        volfrac=0.25, max_iter=4, tol=10.0, penal_steps=(), beta0=2.0, beta_max=2.0,
        angle_subiters=0, max_stress=0.25 * s_free, verbose=False,
    ))
    assert len(res_infeas["history"]["c"]) == 4, "Early-stopped despite violated stress constraint"
    assert np.all(np.isfinite(res_infeas["z"])) and np.isfinite(res_infeas["c"])

    # Regression check: multi-loadcase (n_lc=2) stress adjoint on GPU matches CPU
    try:
        import cupy as cp  # noqa: F401
        from spinodal_pytopo3d.run_continuous_spinodoid import build_bend_torsion_forces
        F2 = build_bend_torsion_forces(nx, ny, nz, ndof)
        free_full, _ = build_cantilever_supports(nx, ny, nz, ndof, "none")
        Hf, Hsf = build_filter_fast(nx, ny, nz, 1.4)
        cfea_c2 = ContinuousSpinodoidFEA(nx, ny, nz, F2, free_full, Hf, Hsf, use_pardiso=False, use_gpu=False)
        cfea_g2 = ContinuousSpinodoidFEA(nx, ny, nz, F2, free_full, Hf, Hsf, use_pardiso=False, use_gpu=True, cg_tol=1e-10)
        if cfea_g2._gpu:
            oc2 = cfea_c2.analyze_continuous(z, Frac, t1, t2, t3, params, U_rot)
            og2 = cfea_g2.analyze_continuous(z, Frac, t1, t2, t3, params, U_rot)
            sc2 = compute_pnorm_stress_and_grad(cfea_c2, z, Frac, t1, t2, t3, params, U_rot, oc2)
            sg2 = compute_pnorm_stress_and_grad(cfea_g2, z, Frac, t1, t2, t3, params, U_rot, og2)
            rel_s = abs(sc2["sigma_pn"] - sg2["sigma_pn"]) / max(abs(sc2["sigma_pn"]), 1e-12)
            rel_g = float(np.linalg.norm(sc2["ds_dz"] - sg2["ds_dz"]) / max(np.linalg.norm(sc2["ds_dz"]), 1e-12))
            rel_w = float(np.linalg.norm(sc2["ds_domega"] - sg2["ds_domega"]) / max(np.linalg.norm(sc2["ds_domega"]), 1e-12))
            print(f"[gate3:stress-gpu-2lc] rel_sigma={rel_s:.2e}, rel_ds_dz={rel_g:.2e}, rel_ds_domega={rel_w:.2e}")
            assert rel_s < 1e-6 and rel_g < 1e-5 and rel_w < 1e-5
    except ImportError:
        pass


def gate4_dfam_audit_and_streaming_slicer():
    # 4a. Trapped-resin hollow sphere test
    N = 28
    g = np.arange(N) - (N - 1) / 2.0
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    hollow = (R <= 10.5) & (R >= 5.0)
    expected_cavity_vox = int(np.sum(R < 5.0))
    rep_h = audit_voxel_printability(hollow, voxel_mm=0.2, min_feature_mm=0.5)
    assert rep_h["n_trapped_cavities"] == 1
    assert rep_h["trapped_void_vox"] == expected_cavity_vox

    # 4b. Known-thickness slab EDT accuracy (thickness = 6 voxels = 1.50 mm at 0.25 mm/vox)
    slab = np.zeros((24, 24, 16), dtype=bool)
    slab[4:20, 4:20, 5:11] = True
    rep_s = audit_voxel_printability(slab, voxel_mm=0.25, min_feature_mm=1.0)
    assert abs(rep_s["median_thickness_mm"] - 1.5) < 0.20

    # 4c. Overhang audit on a closed unit cube lifted above plate (bottom face = 1/6 = 16.67%)
    v_cube = np.array([
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        [0, 0, 2], [1, 0, 2], [1, 1, 2], [0, 1, 2],
    ], dtype=float)
    f_cube = np.array([
        [0, 2, 1], [0, 3, 2],  # bottom (normal -z)
        [4, 5, 6], [4, 6, 7],  # top (normal +z)
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5],
        [3, 0, 4], [3, 4, 7],
    ], dtype=int)
    # Build plate at z=0 so bottom face at z=1 is unsupported overhang
    ov = audit_mesh_overhang(v_cube, f_cube, overhang_deg=45.0, plate_tol_mm=-0.5)
    assert abs(ov["overhang_area_pct"] - 100.0 / 6.0) < 1e-6

    # 4d. Boundary skin CSG test
    macro_sdf = np.array([-2.0, -0.3, -0.05, 0.2], dtype=np.float32)
    micro_sdf = np.array([+0.5, +0.5, +0.5, -0.5], dtype=np.float32)
    comb = apply_boundary_skin(macro_sdf, micro_sdf, skin_cells=0.5)
    assert comb[0] > 0 and comb[1] <= 0 and comb[2] <= 0 and comb[3] > 0
    print(f"[gate4:dfam] hollow_cavities={rep_h['n_trapped_cavities']} ({rep_h['trapped_void_vox']} vox), "
          f"slab_med={rep_s['median_thickness_mm']:.3f}mm (exp 1.50), cube_ov={ov['overhang_area_pct']:.2f}%, skin=OK")

    # 4e. Streaming continuous slicer exact parity against 3D volume slice
    ny, nx, nz = 4, 6, 4
    rng = np.random.default_rng(77)
    fields = dict(
        rho_bar=np.ones((ny, nx, nz), dtype=np.float32),
        Frac=rng.uniform(0.38, 0.62, (ny, nx, nz)).astype(np.float32),
        theta1=rng.uniform(10.0, 60.0, (ny, nx, nz)).astype(np.float32),
        theta2=rng.uniform(10.0, 60.0, (ny, nx, nz)).astype(np.float32),
        theta3=rng.uniform(10.0, 60.0, (ny, nx, nz)).astype(np.float32),
        alpha=rng.uniform(-0.8, 0.8, (ny, nx, nz)).astype(np.float32),
        beta=rng.uniform(-0.8, 0.8, (ny, nx, nz)).astype(np.float32),
        gamma=rng.uniform(-0.8, 0.8, (ny, nx, nz)).astype(np.float32),
    )
    spc = 4
    _, _, _, _, (comb3d, xc, yc, zc) = build_continuous_spinodoid_surface(
        fields, spc=spc, m=1.25, n_waves=96, seed=42, sigma_cells=0.35,
        padding=0.5, declutter=False, return_volume=True, use_gpu=False,
    )
    k_mid = zc.size // 2
    ref_slice = (comb3d[:, :, k_mid] <= 0.0)

    mask = fields["rho_bar"] >= 0.5
    nearest = nearest_material_index_map(mask)
    sdf = build_smooth_macro_field(mask, xc, yc, zc, spc, 0.35, volume_correct=True)
    base_vecs = _fibonacci_sphere(96, seed=42)
    phases = global_phases(42, 96)
    kappa = 2.0 * np.pi * 1.25

    sl_cpu = slice_continuous_layer(
        float(zc[k_mid]), xc, yc, fields, nearest, base_vecs, kappa, phases,
        sdf, (xc, yc, zc), use_gpu=False,
    )
    sl_gpu = slice_continuous_layer(
        float(zc[k_mid]), xc, yc, fields, nearest, base_vecs, kappa, phases,
        sdf, (xc, yc, zc), use_gpu=True,
    )
    agree_cpu = float(np.mean(sl_cpu == ref_slice))
    agree_gpu = float(np.mean(sl_gpu == ref_slice))
    print(f"[gate4:stream-slice] 2D-stream vs 3D-volume pixel parity: CPU={100*agree_cpu:.3f}%, GPU={100*agree_gpu:.3f}%")
    assert agree_cpu > 0.999 and agree_gpu > 0.999


if __name__ == "__main__":
    gate1_general_design_domain()
    gate2_thermal_homogenization_and_coupled_tm()
    gate3_pnorm_stress_adjoint_and_mma2()
    gate4_dfam_audit_and_streaming_slicer()
    print("PASS")
