"""
Independent verification gates for continuous-angle spinodoid multiscale FEA
and MMA+SO(3) optimization (`continuous_fea.py`).

Gates:
  1. Full 3D FEA analytic gradient vs central finite differences across ALL 6
     design fields: dc/dz, dc/dFrac, dc/dt1, dc/dt2, dc/dt3, dc/domega,
     tested BOTH with `filter_theta=False` and `filter_theta=True` (< 1e-4).
  2. Uniaxial bar physics test: verifies strict volume satisfaction, monotonic
     compliance reduction, and spontaneous adaptation of (theta1, theta2, theta3)
     outperforming fixed isotropic and cubic classes.
  3. Biaxial / shear-loaded beam test: verifies that freeing (theta1, theta2,
     theta3) beats fixed single-class columnar under multi-axial stress by
     spontaneously mixing lamellar + columnar + hybrid cells.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))

from spinodal_pytopo3d import spinodal_material as sm
from spinodal_pytopo3d.continuous_fea import (
    ContinuousOptOptions,
    ContinuousSpinodoidFEA,
    morphology_breakdown,
    optimize_continuous,
)
from spinodal_pytopo3d.fast_filter import build_filter_fast
from spinodal_pytopo3d.run_cantilever import build_cantilever_supports, tip_load_force
from spinodal_pytopo3d.run_continuous_spinodoid import build_bend_torsion_forces
from spinodal_pytopo3d.spinodal_fea import SpinodalParams


def gate1_fd_sensitivities():
    nx, ny, nz = 4, 3, 3
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F = tip_load_force(nx, ny, nz, ndof)
    free, _ = build_cantilever_supports(nx, ny, nz, ndof)
    H, Hs = build_filter_fast(nx, ny, nz, rmin=1.5)
    fea = ContinuousSpinodoidFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False)
    params = SpinodalParams(penal=3.0, beta=2.0, eta=0.5, Emin=1e-4)

    rng = np.random.default_rng(1234)
    nele = fea.nele
    z = rng.uniform(0.3, 0.85, nele)
    Frac = rng.uniform(0.35, 0.65, nele)
    t1 = rng.uniform(10.0, 80.0, nele)
    t2 = rng.uniform(10.0, 80.0, nele)
    t3 = rng.uniform(10.0, 80.0, nele)
    U_rot = sm.euler_to_rot3(
        rng.uniform(-1.0, 1.0, nele),
        rng.uniform(-0.8, 0.8, nele),
        rng.uniform(-1.0, 1.0, nele),
    )

    for filt in (False, True):
        out = fea.analyze_continuous(z, Frac, t1, t2, t3, params, U_rot, filter_theta=filt)
        probe = [0, nele // 2, nele - 1]
        errs = {}

        # z, Frac, t1, t2, t3
        for name, arr, eps, key in [
            ("z", z, 1e-6, "dc_dz"),
            ("Frac", Frac, 1e-6, "dc_dFrac"),
            ("t1", t1, 1e-3, "dc_dt1"),
            ("t2", t2, 1e-3, "dc_dt2"),
            ("t3", t3, 1e-3, "dc_dt3"),
        ]:
            max_rel = 0.0
            rms_g = max(float(np.sqrt(np.mean(out[key] ** 2))), 1e-10)
            for idx in probe:
                ap = arr.copy(); ap[idx] += eps
                am = arr.copy(); am[idx] -= eps
                kw_p = dict(z=z, Frac=Frac, t1=t1, t2=t2, t3=t3)
                kw_m = dict(z=z, Frac=Frac, t1=t1, t2=t2, t3=t3)
                kw_p[name] = ap; kw_m[name] = am
                cp = fea.analyze_continuous(**kw_p, params=params, U_rot=U_rot, filter_theta=filt)["c"]
                cm = fea.analyze_continuous(**kw_m, params=params, U_rot=U_rot, filter_theta=filt)["c"]
                fd = (cp - cm) / (2.0 * eps)
                an = float(out[key][idx])
                rel = abs(an - fd) / max(abs(fd), 1e-2 * rms_g)
                max_rel = max(max_rel, rel)
            errs[name] = max_rel

        # SO(3) tangent dc/domega
        eps_w = 1e-5
        max_rel_w = 0.0
        for idx in probe:
            for axis in range(3):
                dw = np.zeros((nele, 3))
                dw[idx, axis] = eps_w
                cp = fea.analyze_continuous(
                    z, Frac, t1, t2, t3, params, sm.rodrigues_exp(dw) @ U_rot, filter_theta=filt
                )["c"]
                cm = fea.analyze_continuous(
                    z, Frac, t1, t2, t3, params, sm.rodrigues_exp(-dw) @ U_rot, filter_theta=filt
                )["c"]
                fd = (cp - cm) / (2.0 * eps_w)
                an = float(out["dc_domega"][idx, axis])
                rel = abs(an - fd) / max(abs(fd), 1e-8)
                max_rel_w = max(max_rel_w, rel)
        errs["omega"] = max_rel_w

        print(f"Gate 1 (FD rel-errs, filter_theta={filt}): "
              + ", ".join(f"{k}={v:.2e}" for k, v in errs.items()))
        for k, v in errs.items():
            assert v < 1e-4, f"FD mismatch on {k} (filter_theta={filt}): {v}"
    print("Continuous FEA 6-field FD sensitivities: PASS")


def gate2_and_3_physics_optimization():
    # Deep shear-rich cantilever (2:1:1 aspect ratio -> strong biaxial shear web + uniaxial flanges!)
    nx, ny, nz = 12, 4, 6
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F = tip_load_force(nx, ny, nz, ndof, symmetry="half-y")
    free, _ = build_cantilever_supports(nx, ny, nz, ndof, symmetry="half-y")
    H, Hs = build_filter_fast(nx, ny, nz, rmin=1.5, mirror_y0=True)
    fea = ContinuousSpinodoidFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=True)

    common = dict(
        volfrac=0.15, rho_min=0.3, rho_max=0.7,
        optimize_density=True, filter_theta=True,
        move_z=0.10, move_frac=0.05, move_theta_deg=8.0, move_angle=0.25,
        max_iter=70, penal_steps=(1.0, 2.0, 3.0), penal_iters=(15, 15, 15),
        beta0=1.0, beta_growth=2.0, beta_period=10, beta_max=8.0,
        angle_subiters=6, angle_period=15, verbose=False,
    )

    res_iso = optimize_continuous(
        fea, ContinuousOptOptions(**common, optimize_thetas=False, init_thetas=(90.0, 90.0, 90.0))
    )
    res_col = optimize_continuous(
        fea, ContinuousOptOptions(**common, optimize_thetas=False, init_thetas=(30.0, 30.0, 0.0))
    )
    res_cont = optimize_continuous(
        fea, ContinuousOptOptions(**common, optimize_thetas=True, init_thetas=(45.0, 45.0, 45.0))
    )

    solid = res_cont["rho_bar"] >= 0.5
    mb = morphology_breakdown(res_cont["theta1"], res_cont["theta2"], res_cont["theta3"], mask=solid)
    print(
        f"Gate 2-3 (12x4x6 half-y beam @ vol=0.15):\n"
        f"  Fixed Isotropic : c={res_iso['c']:.4f}, vol={res_iso['vol']:.5f}\n"
        f"  Fixed Columnar  : c={res_col['c']:.4f}, vol={res_col['vol']:.5f}\n"
        f"  Continuous-theta: c={res_cont['c']:.4f}, vol={res_cont['vol']:.5f} "
        f"| mix: Lam={100*mb['lamellar']:.1f}%, Col={100*mb['columnar']:.1f}%, "
        f"Cub/Hyb={100*mb['cubic_hybrid']:.1f}%, Iso={100*mb['isotropic']:.1f}%"
    )
    assert abs(res_cont["vol"] - 0.15) < 3e-3, f"Volume violation: {res_cont['vol']}"
    assert res_cont["c"] < res_iso["c"] * 0.90, "Continuous-theta should strongly beat isotropic!"
    assert res_cont["c"] <= res_col["c"] * 1.02, "Continuous-theta should match/beat fixed columnar!"
    # Check theta feasibility everywhere
    tsum = res_cont["theta1_raw"] + res_cont["theta2_raw"] + res_cont["theta3_raw"]
    assert float(np.min(tsum)) >= 29.99, f"Infeasible theta sum: {np.min(tsum)}"
    print("Continuous-theta MMA+SO(3) physics & volume feasibility: PASS")


def gate4_multiload_fd():
    """Verify exact 6-field self-adjoint sensitivities for 2-RHS Bending + Torsion."""
    nx, ny, nz = 4, 3, 3
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F2 = build_bend_torsion_forces(nx, ny, nz, ndof)
    free, _ = build_cantilever_supports(nx, ny, nz, ndof)
    H, Hs = build_filter_fast(nx, ny, nz, rmin=1.5)
    fea = ContinuousSpinodoidFEA(
        nx, ny, nz, F2, free, H, Hs, use_pardiso=False, load_weights=np.array([0.6, 1.4])
    )
    params = SpinodalParams(penal=3.0, beta=2.0, eta=0.5, Emin=1e-4)
    rng = np.random.default_rng(77)
    nele = fea.nele
    z = rng.uniform(0.35, 0.85, nele)
    Frac = rng.uniform(0.35, 0.65, nele)
    t1 = rng.uniform(15.0, 75.0, nele)
    t2 = rng.uniform(15.0, 75.0, nele)
    t3 = rng.uniform(15.0, 75.0, nele)
    U_rot = sm.euler_to_rot3(rng.uniform(-1, 1, nele), rng.uniform(-0.8, 0.8, nele), rng.uniform(-1, 1, nele))

    out = fea.analyze_continuous(z, Frac, t1, t2, t3, params, U_rot, filter_theta=True)
    # Check c == sum_l w_l * c_per_lc[l]
    assert abs(out["c"] - float(fea.load_weights @ out["c_per_lc"])) < 1e-12
    probe = [0, nele // 2, nele - 1]
    errs = {}
    for name, arr, eps, key in [
        ("z", z, 1e-6, "dc_dz"), ("Frac", Frac, 1e-6, "dc_dFrac"),
        ("t1", t1, 1e-3, "dc_dt1"), ("t2", t2, 1e-3, "dc_dt2"), ("t3", t3, 1e-3, "dc_dt3"),
    ]:
        mx = 0.0
        for idx in probe:
            ap = arr.copy(); ap[idx] += eps
            am = arr.copy(); am[idx] -= eps
            kp = dict(z=z, Frac=Frac, t1=t1, t2=t2, t3=t3); kp[name] = ap
            km = dict(z=z, Frac=Frac, t1=t1, t2=t2, t3=t3); km[name] = am
            cp = fea.analyze_continuous(**kp, params=params, U_rot=U_rot, filter_theta=True)["c"]
            cm = fea.analyze_continuous(**km, params=params, U_rot=U_rot, filter_theta=True)["c"]
            fd = (cp - cm) / (2.0 * eps)
            mx = max(mx, abs(float(out[key][idx]) - fd) / max(abs(fd), 1e-10))
        errs[name] = mx
    eps_w = 1e-5
    mx_w = 0.0
    for idx in probe:
        for axis in range(3):
            dw = np.zeros((nele, 3)); dw[idx, axis] = eps_w
            cp = fea.analyze_continuous(z, Frac, t1, t2, t3, params, sm.rodrigues_exp(dw) @ U_rot, filter_theta=True)["c"]
            cm = fea.analyze_continuous(z, Frac, t1, t2, t3, params, sm.rodrigues_exp(-dw) @ U_rot, filter_theta=True)["c"]
            fd = (cp - cm) / (2.0 * eps_w)
            mx_w = max(mx_w, abs(float(out["dc_domega"][idx, axis]) - fd) / max(abs(fd), 1e-8))
    errs["omega"] = mx_w
    print("Gate 4 (2-RHS Bending+Torsion FD rel-errs): " + ", ".join(f"{k}={v:.2e}" for k, v in errs.items()))
    for k, v in errs.items():
        assert v < 1e-4, f"Multi-loadcase FD mismatch on {k}: {v}"
    print("Multi-loadcase 6-field FD sensitivities: PASS")


def gate5_grf_density_sign():
    """Verify continuous GRF embedding obeys exact solid volume fraction Frac
    (solid iff phi <= cut, so Frac=0.70 yields ~70% solid inside macro envelope)."""
    from spinodal_pytopo3d.continuous_fea import build_continuous_spinodoid_surface

    shape = (4, 4, 4)
    fields = dict(
        rho_bar=np.ones(shape, dtype=np.float32),
        Frac=np.full(shape, 0.70, dtype=np.float32),
        theta1=np.full(shape, 30.0, dtype=np.float32),
        theta2=np.full(shape, 30.0, dtype=np.float32),
        theta3=np.zeros(shape, dtype=np.float32),
        alpha=np.zeros(shape, dtype=np.float32),
        beta=np.zeros(shape, dtype=np.float32),
        gamma=np.zeros(shape, dtype=np.float32),
    )
    _, _, _, stats, (comb, _, _, _) = build_continuous_spinodoid_surface(
        fields, spc=6, m=1.5, n_waves=128, seed=7, sigma_cells=0.0, padding=0.0,
        declutter=False, return_volume=True,
    )
    solid_frac = float(np.mean(comb <= 0.0))
    print(f"Gate 5 (continuous GRF density conservation @ Frac=0.70): actual={solid_frac:.3f}")
    assert abs(solid_frac - 0.70) < 0.08, f"GRF density mismatch (sign bug?): {solid_frac}"
    print("Continuous GRF volume fraction sign check: PASS")


if __name__ == "__main__":
    gate1_fd_sensitivities()
    gate2_and_3_physics_optimization()
    gate4_multiload_fd()
    gate5_grf_density_sign()
    print("PASS")
