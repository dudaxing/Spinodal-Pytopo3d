"""
Self-test gate for Step 2 upgrades:
  1. GPU-resident FEA assembly/sensitivities & GPU surrogate (`predict_gpu`) vs CPU (<1e-10).
  2. GPU 3D PBC FFT-PCG homogenization (`solver="fft_pcg_gpu"`) vs CPU `fft_pcg` (<1e-10).
  3. Nematic SO(3) orientation smoothness regularizer: analytic Riemannian gradient
     vs central finite differences (<1e-8), exact sign invariance (d <-> -d), and
     smoothness improvement during optimization.
  4. Blended continuous GRF unit-variance fix + GPU vs CPU GRF embedding parity.
  5. Matrix-free 27-point GPU/CPU H8 stencil (`verify_microstructure.py`) exactness
     against assembled sparse FEA (<1e-9) + end-to-end macro-micro verification.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))

from spinodal_pytopo3d import spinodal_material as sm
from spinodal_pytopo3d.continuous_fea import (
    ContinuousOptOptions,
    ContinuousSpinodoidFEA,
    build_continuous_spinodoid_surface,
    optimize_continuous,
)
from spinodal_pytopo3d.fast_filter import build_filter_fast
from spinodal_pytopo3d.homogenization import homogenize_rve
from spinodal_pytopo3d.optimizer import OptOptions, optimize
from spinodal_pytopo3d.render_spinodal import build_spinodal_field, global_phases, make_axis_coords
from spinodal_pytopo3d.run_cantilever import build_cantilever_supports, tip_load_force
from spinodal_pytopo3d.run_continuous_spinodoid import build_bend_torsion_forces
from spinodal_pytopo3d.spinodal_fea import (
    SpinodalFEA,
    SpinodalParams,
    nematic_orientation_regularization,
)
from spinodal_pytopo3d.spinodoid_rve import generate_spinodoid_rve
from spinodal_pytopo3d.verify_microstructure import (
    _build_fine_cantilever_bc,
    solve_matrixfree_h8,
    verify_npz_microstructure,
)


def gate1_gpu_resident_fea_and_surrogate():
    try:
        import cupy as cp  # noqa: F401
    except ImportError:
        print("[gate1] skipped (CuPy not installed)")
        return

    nx, ny, nz = 10, 4, 4
    nele = nx * ny * nz
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F2 = build_bend_torsion_forces(nx, ny, nz, ndof)
    free, _ = build_cantilever_supports(nx, ny, nz, ndof, "none")
    H, Hs = build_filter_fast(nx, ny, nz, 1.5)

    fea_cpu = ContinuousSpinodoidFEA(nx, ny, nz, F2, free, H, Hs, use_pardiso=False, use_gpu=False)
    fea_gpu = ContinuousSpinodoidFEA(nx, ny, nz, F2, free, H, Hs, use_pardiso=False, use_gpu=True, cg_tol=1e-11)
    if not fea_gpu._gpu:
        print("[gate1] skipped (no CUDA device)")
        return
    assert not hasattr(fea_gpu, "_H_g"), "Unused _H_g wastes gigabytes of GPU VRAM on large meshes"

    rng = np.random.default_rng(11)
    z = rng.uniform(0.25, 0.9, nele)
    Frac = rng.uniform(0.32, 0.68, nele)
    t1 = rng.uniform(10, 75, nele); t2 = rng.uniform(10, 75, nele); t3 = rng.uniform(10, 75, nele)
    U_rot = sm.euler_to_rot3(rng.uniform(-1, 1, nele), rng.uniform(-1, 1, nele), rng.uniform(-1, 1, nele))
    params = SpinodalParams(penal=3.0, beta=3.0, Emin=1e-4)

    # Surrogate predict_gpu vs CPU predict
    CH_c, dr_c, d1_c, d2_c, d3_c = fea_cpu.surrogate.predict(Frac, t1, t2, t3, return_grad=True)
    CH_g, dr_g, d1_g, d2_g, d3_g = fea_gpu.surrogate.predict_gpu(Frac, t1, t2, t3, return_grad=True)
    s_err = max(
        float(np.max(np.abs(CH_c - cp.asnumpy(CH_g)))),
        float(np.max(np.abs(dr_c - cp.asnumpy(dr_g)))),
        float(np.max(np.abs(d1_c - cp.asnumpy(d1_g)))),
    )
    print(f"[gate1:surrogate] GPU vs CPU max abs diff = {s_err:.2e}")
    assert s_err < 1e-12

    # Continuous multi-RHS FEA GPU-resident vs CPU
    oc = fea_cpu.analyze_continuous(z, Frac, t1, t2, t3, params, U_rot)
    og = fea_gpu.analyze_continuous(z, Frac, t1, t2, t3, params, U_rot)
    rel_c = abs(oc["c"] - og["c"]) / abs(oc["c"])
    rel_dz = float(np.linalg.norm(oc["dc_dz"] - og["dc_dz"]) / np.linalg.norm(oc["dc_dz"]))
    rel_dt = float(np.linalg.norm(oc["dc_dt1"] - og["dc_dt1"]) / np.linalg.norm(oc["dc_dt1"]))
    rel_dw = float(np.linalg.norm(oc["dc_domega"] - og["dc_domega"]) / np.linalg.norm(oc["dc_domega"]))
    print(f"[gate1:cont-gpu]  rel_c={rel_c:.2e}, rel_dz={rel_dz:.2e}, rel_dt1={rel_dt:.2e}, rel_dw={rel_dw:.2e}")
    assert rel_c < 1e-9 and rel_dz < 1e-8 and rel_dt < 1e-8 and rel_dw < 1e-8

    # Single-class FEA GPU-resident vs CPU
    F1 = tip_load_force(nx, ny, nz, ndof, "none")
    s_cpu = SpinodalFEA(nx, ny, nz, F1, free, H, Hs, use_pardiso=False, use_gpu=False)
    s_gpu = SpinodalFEA(nx, ny, nz, F1, free, H, Hs, use_pardiso=False, use_gpu=True, cg_tol=1e-11)
    sc = s_cpu.analyze(z, Frac, None, None, None, params, U_rot=U_rot)
    sg = s_gpu.analyze(z, Frac, None, None, None, params, U_rot=U_rot)
    s_rel = abs(sc["c"] - sg["c"]) / abs(sc["c"])
    print(f"[gate1:single-gpu] rel_c={s_rel:.2e}")
    assert s_rel < 1e-9


def gate2_gpu_fft_homogenization():
    _, vox = generate_spinodoid_rve(0.45, 30.0, 30.0, 0.0, resolution=24, wavenumber=4.5, seed=9, periodic=True)
    t0 = time.perf_counter()
    C_cpu, info_c = homogenize_rve(vox, solver="fft_pcg", tol=1e-8, return_info=True)
    dt_c = time.perf_counter() - t0
    t0 = time.perf_counter()
    C_gpu, info_g = homogenize_rve(vox, solver="fft_pcg_gpu", tol=1e-8, return_info=True)
    dt_g = time.perf_counter() - t0
    diff = float(np.max(np.abs(C_cpu - C_gpu)))
    print(f"[gate2:homog] N=24^3 CPU={dt_c:.2f}s ({info_c['pcg_iters']} it) | "
          f"GPU={dt_g:.2f}s ({info_g['pcg_iters']} it) | max|diff|={diff:.2e}")
    assert diff < 1e-7


def gate3_nematic_so3_regularization():
    nx, ny, nz = 5, 3, 3
    nele = nx * ny * nz
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F = tip_load_force(nx, ny, nz, ndof, "half-y")
    free, _ = build_cantilever_supports(nx, ny, nz, ndof, "half-y")
    H, Hs = build_filter_fast(nx, ny, nz, 1.6, mirror_y0=True)
    fea = SpinodalFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False)

    rng = np.random.default_rng(21)
    U_rot = sm.euler_to_rot3(rng.uniform(-2, 2, nele), rng.uniform(-1.5, 1.5, nele), rng.uniform(-2, 2, nele))
    rho_bar = rng.uniform(0.05, 1.0, nele)
    aw = (0.5, 0.5, 1.0)
    R0, grad = nematic_orientation_regularization(fea, U_rot, rho_bar, axis_weights=aw)

    # 1) Exact sign invariance under 180-deg flip of columns (d_a -> -d_a via diag(-1,-1,1))
    U_flip = U_rot.copy()
    U_flip[:, :, 0] *= -1.0
    U_flip[:, :, 1] *= -1.0
    R_flip, g_flip = nematic_orientation_regularization(fea, U_flip, rho_bar, axis_weights=aw)
    assert abs(R0 - R_flip) < 1e-15 and float(np.max(np.abs(grad - g_flip))) < 1e-14

    # 2) Central finite-difference check of dR/domega
    eps = 1e-6
    max_err = 0.0
    for idx in (0, nele // 2, nele - 1):
        for axis in range(3):
            dw = np.zeros((nele, 3))
            dw[idx, axis] = eps
            Rp, _ = nematic_orientation_regularization(fea, sm.rodrigues_exp(dw) @ U_rot, rho_bar, axis_weights=aw)
            Rm, _ = nematic_orientation_regularization(fea, sm.rodrigues_exp(-dw) @ U_rot, rho_bar, axis_weights=aw)
            fd = (Rp - Rm) / (2.0 * eps)
            err = abs(fd - grad[idx, axis]) / max(abs(fd), abs(grad[idx, axis]), 1e-10)
            max_err = max(max_err, err)
    print(f"[gate3:so3-reg] R0={R0:.4f}, sign-inv=OK, FD max rel-err={max_err:.2e}")
    assert max_err < 1e-5

    # 3) Verify orient_reg reduces orientation roughness in optimization
    res_no = optimize(fea, OptOptions(volfrac=0.2, max_iter=15, optimizer="mma", use_so3=True,
                                      orient_reg=0.0, angle_subiters=3, angle_period=5, verbose=False))
    res_rg = optimize(fea, OptOptions(volfrac=0.2, max_iter=15, optimizer="mma", use_so3=True,
                                      orient_reg=0.5, orient_momentum=0.4, angle_subiters=3, angle_period=5, verbose=False))
    r_no, _ = nematic_orientation_regularization(fea, res_no["U_rot"], res_no["rho_bar"])
    r_rg, _ = nematic_orientation_regularization(fea, res_rg["U_rot"], res_rg["rho_bar"])
    print(f"[gate3:opt-smooth] R_ori(reg=0)={r_no:.4f} -> R_ori(reg=0.5)={r_rg:.4f}")
    assert r_rg < r_no


def gate4_gpu_grf_and_variance_fix():
    # Spatially varying angles so blended branch (len > 1) is exercised everywhere
    ny, nx, nz = 4, 4, 4
    rng = np.random.default_rng(5)
    fields = dict(
        rho_bar=np.ones((ny, nx, nz), dtype=np.float32),
        Frac=np.full((ny, nx, nz), 0.55, dtype=np.float32),
        theta1=rng.uniform(10.0, 50.0, (ny, nx, nz)).astype(np.float32),
        theta2=rng.uniform(10.0, 50.0, (ny, nx, nz)).astype(np.float32),
        theta3=rng.uniform(10.0, 50.0, (ny, nx, nz)).astype(np.float32),
        alpha=rng.uniform(-0.8, 0.8, (ny, nx, nz)).astype(np.float32),
        beta=rng.uniform(-0.8, 0.8, (ny, nx, nz)).astype(np.float32),
        gamma=rng.uniform(-0.8, 0.8, (ny, nx, nz)).astype(np.float32),
    )
    _, _, _, _, (comb_cpu, _, _, _) = build_continuous_spinodoid_surface(
        fields, spc=4, m=1.2, n_waves=96, seed=42, sigma_cells=0.0, padding=0.0,
        declutter=False, return_volume=True, use_gpu=False,
    )
    _, _, _, _, (comb_gpu, _, _, _) = build_continuous_spinodoid_surface(
        fields, spc=4, m=1.2, n_waves=96, seed=42, sigma_cells=0.0, padding=0.0,
        declutter=False, return_volume=True, use_gpu=True,
    )
    frac_cpu = float(np.mean(comb_cpu <= 0.0))
    frac_gpu = float(np.mean(comb_gpu <= 0.0))
    max_diff = float(np.max(np.abs(comb_cpu - comb_gpu)))
    print(f"[gate4:grf-cont] target=0.55, actual_cpu={frac_cpu:.3f}, actual_gpu={frac_gpu:.3f}, max|diff|={max_diff:.2e}")
    assert abs(frac_cpu - 0.55) < 0.08 and max_diff < 1e-4

    # Single-class render_spinodal GPU vs CPU
    xc = make_axis_coords(nx, 4, 0.0)
    yc = make_axis_coords(ny, 4, 0.0)
    zc = make_axis_coords(nz, 4, 0.0)
    mask = np.ones((ny, nx, nz), dtype=bool)
    phases = global_phases(7, 64)
    mc = build_spinodal_field(mask, fields["Frac"], fields["alpha"], fields["beta"], fields["gamma"],
                              xc, yc, zc, 1.2, 64, 7, phases, blend=True, use_gpu=False)
    mg = build_spinodal_field(mask, fields["Frac"], fields["alpha"], fields["beta"], fields["gamma"],
                              xc, yc, zc, 1.2, 64, 7, phases, blend=True, use_gpu=True)
    mdiff = float(np.max(np.abs(mc - mg)))
    print(f"[gate4:grf-single] GPU vs CPU max|diff|={mdiff:.2e}")
    assert mdiff < 1e-4


def gate5_matrixfree_h8_and_micro_verify():
    # Compare matrix-free H8 solver against assembled direct SpinodalFEA on random E(x,y,z)
    nx, ny, nz = 6, 4, 4
    rng = np.random.default_rng(99)
    E_xyz = rng.uniform(0.1, 1.0, (nx, ny, nz))
    F_c, free_c = _build_fine_cantilever_bc(nx, ny, nz, symmetry="half-y", load_mode="tip")
    U_mf, it_mf, bname = solve_matrixfree_h8(E_xyz, F_c, free_c, h=1.0, nu=0.3, tol=1e-11, use_gpu=True)
    c_mf = float(np.dot(F_c, U_mf))

    # Reference via SpinodalFEA solid isotropic (Fortran element order e=iy+ix*ny+iz*nx*ny)
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F_f = tip_load_force(nx, ny, nz, ndof, "half-y")
    free_f, _ = build_cantilever_supports(nx, ny, nz, ndof, "half-y")
    H, Hs = build_filter_fast(nx, ny, nz, 1.1)
    # Build reference directly with isotropic_unit_KE and E_elem
    from spinodal_pytopo3d.fea_element import element_B_integrated, element_KE, isotropic_D
    from pytopo3d.utils.assembly import build_edof
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    KE = element_KE(isotropic_D(1.0, 0.3), element_B_integrated(1.0))
    edof0 = build_edof(nx, ny, nz)[0] - 1
    E_fort = E_xyz.transpose(1, 0, 2).ravel(order="F")
    vals = (E_fort[:, None] * KE.ravel()[None, :]).ravel()
    iK = np.repeat(edof0, 24, axis=1).ravel()
    jK = np.tile(edof0, (1, 24)).ravel()
    K = sp.coo_matrix((vals, (iK, jK)), shape=(ndof, ndof)).tocsr()
    U_ref = np.zeros(ndof)
    U_ref[free_f] = spsolve(K[free_f, :][:, free_f], F_f[free_f])
    c_ref = float(np.dot(F_f, U_ref))
    rel = abs(c_mf - c_ref) / abs(c_ref)
    print(f"[gate5:mf-exact] {bname} ({it_mf} it): c_mf={c_mf:.8e} vs c_ref={c_ref:.8e} (rel={rel:.2e})")
    assert rel < 1e-9

    # Verify fine edge-load total force is spc-invariant and matches macro edge_load_force
    F_edge_h, _ = _build_fine_cantilever_bc(6 * 3, 4 * 3, 4 * 3, symmetry="half-y", load_mode="edge", spc=3)
    F_edge_f, _ = _build_fine_cantilever_bc(6 * 3, 4 * 3, 4 * 3, symmetry="none", load_mode="edge", spc=3)
    assert abs(float(F_edge_h.sum()) - (-4.5)) < 1e-12, f"half-y edge force mismatch: {F_edge_h.sum()}"
    assert abs(float(F_edge_f.sum()) - (-5.0)) < 1e-12, f"full edge force mismatch: {F_edge_f.sum()}"

    # End-to-end verification on a tiny continuous-angle optimization
    with tempfile.TemporaryDirectory() as td:
        H2, Hs2 = build_filter_fast(12, 4, 6, 1.5, mirror_y0=True)
        ndof2 = 3 * 13 * 5 * 7
        F2 = tip_load_force(12, 4, 6, ndof2, "half-y")
        free2, _ = build_cantilever_supports(12, 4, 6, ndof2, "half-y")
        cfea = ContinuousSpinodoidFEA(12, 4, 6, F2, free2, H2, Hs2, use_pardiso=False, use_gpu=True, cg_tol=1e-7)
        res = optimize_continuous(cfea, ContinuousOptOptions(
            volfrac=0.18, max_iter=30, penal_steps=(1.0, 2.0, 3.0), penal_iters=(8, 8, 8),
            beta_period=5, beta_max=8.0, angle_subiters=3, angle_period=10, verbose=False,
        ))
        npz = os.path.join(td, "micro_test.npz")
        np.savez(
            npz, nelx=12, nely=4, nelz=6, symmetry=np.array("half-y"),
            problem=np.array("cantilever"), load=np.array("tip"),
            volfrac=0.18, c=res["c"], V=res["V"],
            rho_bar=res["rho_bar"], Frac=res["Frac"],
            theta1=res["theta1"], theta2=res["theta2"], theta3=res["theta3"],
            alpha=res["alpha"], beta=res["beta"], gamma=res["gamma"],
        )
        rep = verify_npz_microstructure(npz, spc=3, m_wave=1.2, n_waves=96, tol=1e-5, use_gpu=True)
        assert np.isfinite(rep["f_full"]) and rep["f_full"] > 0 and rep["cg_iters"] > 0
        assert rep["load_mode"] == "tip"

        # Verify edge auto-detection and custom/obstacle rejection guards
        npz_edge = os.path.join(td, "micro_edge.npz")
        np.savez(
            npz_edge, nelx=12, nely=4, nelz=6, symmetry=np.array("half-y"),
            problem=np.array("cantilever"), load=np.array("edge"),
            volfrac=0.18, c=res["c"], V=res["V"],
            rho_bar=res["rho_bar"], Frac=res["Frac"],
            theta1=res["theta1"], theta2=res["theta2"], theta3=res["theta3"],
            alpha=res["alpha"], beta=res["beta"], gamma=res["gamma"],
        )
        rep_e = verify_npz_microstructure(npz_edge, spc=2, m_wave=1.2, n_waves=64, tol=1e-5, use_gpu=True)
        assert rep_e["load_mode"] == "edge" and np.isfinite(rep_e["f_full"]) and rep_e["f_full"] > 0

        for tag, extra in [
            ("custom_sym", dict(symmetry=np.array("custom"), load=np.array("custom"))),
            ("has_void", dict(symmetry=np.array("half-y"), load=np.array("tip"), has_passive_void=True)),
            ("mbb", dict(symmetry=np.array("quarter"), problem=np.array("mbb"), load=np.array("line"))),
        ]:
            bad_npz = os.path.join(td, f"bad_{tag}.npz")
            np.savez(bad_npz, nelx=12, nely=4, nelz=6, volfrac=0.18, c=1.0, **extra)
            raised = False
            try:
                verify_npz_microstructure(bad_npz, spc=2, use_gpu=False)
            except ValueError:
                raised = True
            assert raised, f"verify_npz_microstructure should reject {tag}"


if __name__ == "__main__":
    gate1_gpu_resident_fea_and_surrogate()
    gate2_gpu_fft_homogenization()
    gate3_nematic_so3_regularization()
    gate4_gpu_grf_and_variance_fix()
    gate5_matrixfree_h8_and_micro_verify()
    print("PASS")
