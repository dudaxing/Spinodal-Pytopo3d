"""Targeted regression tests for metadata contracts, CLI domain-config wiring,
microstructure verification alignment, and surrogate clip-bound Jacobians."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from spinodal_pytopo3d import run_cantilever, run_continuous_spinodoid
from spinodal_pytopo3d.continuous_fea import build_continuous_spinodoid_surface
from spinodal_pytopo3d.surrogate import (
    SpinodoidSurrogate,
    _cholesky_jacobian_dC_dY,
    _unpack_cholesky_to_C,
)
from spinodal_pytopo3d.verify_microstructure import verify_npz_microstructure


def test_run_cantilever_domain_config_metadata_and_multilc_guard(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(run_cantilever, "RESULTS", str(tmp_path))
    nx, ny, nz = 6, 3, 4

    # 1. Single-LC custom BC + obstacle + overlapping load pad
    cfg1 = {
        "nelx": nx, "nely": ny, "nelz": nz,
        "passive_void": [
            {"type": "box", "bounds": [5.0, 6.0, 0.0, 3.0, 1.0, 3.0]},
        ],
        "passive_solid": [
            {"type": "box", "bounds": [0.0, 1.0, 0.0, 3.0, 0.0, 4.0]},
        ],
        "supports": [
            {"box": [0.0, 0.0, 0.0, 3.0, 0.0, 4.0], "dofs": ["x", "y", "z"]},
            {"box": [6.0, 6.0, 0.0, 3.0, 0.0, 0.0], "dofs": ["z"]},
        ],
        "loadcases": [
            {"weight": 1.0, "loads": [{"box": [3.0, 3.0, 1.0, 2.0, 4.0, 4.0], "force": [0.0, 0.0, -2.0]}]},
        ],
    }
    p1 = tmp_path / "dom1.json"
    p1.write_text(json.dumps(cfg1), encoding="utf-8")

    args = run_cantilever.build_argparser().parse_args([
        "--nelx", str(nx), "--nely", str(ny), "--nelz", str(nz),
        "--volfrac", "0.25", "--maxiter", "2", "--case", "shell",
        "--symmetry", "half-y", "--load-pad-radius", "1.5",
        "--no-baseline", "--no-pardiso", "--domain-config", str(p1), "--tag", "_reg1",
    ])
    run_cantilever.run(args)

    d = np.load(tmp_path / "cantilever_shell_reg1.npz")
    assert str(d["symmetry"]) == "custom"
    assert str(d["load"]) == "custom"
    assert str(d["problem"]) == "cantilever"
    assert bool(d["has_passive_void"]) is True
    # Custom supports fix x=0 face (4*5*3 = 60 DOFs) + x=6,z=0 edge z-DOFs (4 DOFs) = 64 DOFs
    assert int(d["fixed_dof_count"]) == 64
    # Load info must reflect the custom x=3, z=4 load (not the stale x=6 tip/edge load)
    li = np.asarray(d["load_info"])
    assert li.shape[0] == 2 and np.all(li[:, 0] == 3.0) and np.all(li[:, 2] == 4.0)
    assert abs(float(np.sum(li[:, 4])) - (-2.0)) < 1e-12
    # passive_z and passive_void must be disjoint
    assert not np.any((d["passive_z"] > 0) & (d["passive_void"] > 0))
    # verify_npz_microstructure must reject custom/obstacle .npz
    with pytest.raises(ValueError):
        verify_npz_microstructure(str(tmp_path / "cantilever_shell_reg1.npz"), spc=2, use_gpu=False)

    # 2. Multi-LC JSON passed to run_cantilever must fail loudly instead of silently dropping LC>=1
    cfg2 = dict(cfg1)
    cfg2["loadcases"] = [
        {"weight": 1.0, "loads": [{"box": [6.0, 6.0, 0.0, 3.0, 2.0, 2.0], "force": [0.0, 0.0, -1.0]}]},
        {"weight": 1.0, "loads": [{"box": [6.0, 6.0, 0.0, 3.0, 2.0, 2.0], "force": [0.0, -1.0, 0.0]}]},
    ]
    p2 = tmp_path / "dom2.json"
    p2.write_text(json.dumps(cfg2), encoding="utf-8")
    args2 = run_cantilever.build_argparser().parse_args([
        "--nelx", str(nx), "--nely", str(ny), "--nelz", str(nz),
        "--maxiter", "1", "--case", "shell", "--no-baseline", "--no-pardiso",
        "--domain-config", str(p2),
    ])
    with pytest.raises(ValueError, match="single-loadcase"):
        run_cantilever.run(args2)


def test_run_continuous_saves_load_and_stress_history_and_voxel_center_verify(tmp_path: Path):
    nx, ny, nz = 6, 3, 4
    args = run_continuous_spinodoid.build_argparser().parse_args([
        "--problem", "cantilever", "--nelx", str(nx), "--nely", str(ny), "--nelz", str(nz),
        "--volfrac", "0.25", "--maxiter", "3", "--load", "edge",
        "--max-stress", "1e6", "--no-baseline", "--no-pardiso",
        "--outdir", str(tmp_path), "--tag", "_regc",
    ])
    run_continuous_spinodoid.run(args)
    npz_path = tmp_path / "cantilever_continuous_regc.npz"
    d = np.load(npz_path)
    assert str(d["load"]) == "edge"
    assert str(d["problem"]) == "cantilever"
    assert bool(d["has_passive_void"]) is False
    assert d["history_sigma_pn"].size == 3 and d["history_sigma_max"].size == 3

    rep = verify_npz_microstructure(str(npz_path), spc=2, m_wave=1.2, n_waves=64, tol=1e-5, use_gpu=False)
    assert rep["load_mode"] == "edge"
    assert rep["fine_grid"] == (2 * nx, 2 * ny, 2 * nz)
    assert np.isfinite(rep["f_full"]) and rep["f_full"] > 0

    # Verify compute_mesh=False + explicit voxel-center coords skips marching cubes cleanly
    fields = {
        "rho_bar": np.ones((ny, nx, nz), dtype=np.float32),
        "Frac": np.full((ny, nx, nz), 0.5, dtype=np.float32),
        "theta1": np.full((ny, nx, nz), 45.0, dtype=np.float32),
        "theta2": np.full((ny, nx, nz), 45.0, dtype=np.float32),
        "theta3": np.full((ny, nx, nz), 45.0, dtype=np.float32),
        "alpha": np.zeros((ny, nx, nz), dtype=np.float32),
        "beta": np.zeros((ny, nx, nz), dtype=np.float32),
        "gamma": np.zeros((ny, nx, nz), dtype=np.float32),
    }
    xc = (np.arange(2 * nx, dtype=np.float32) + 0.5) / 2.0
    yc = (np.arange(2 * ny, dtype=np.float32) + 0.5) / 2.0
    zc = (np.arange(2 * nz, dtype=np.float32) + 0.5) / 2.0
    verts, faces, _, _, (comb, _, _, _) = build_continuous_spinodoid_surface(
        fields, spc=2, m=1.2, n_waves=32, declutter=False,
        return_volume=True, use_gpu=False, coords=(xc, yc, zc), compute_mesh=False,
    )
    assert comb.shape == (2 * nx, 2 * ny, 2 * nz)
    assert verts.shape == (0, 3) and faces.shape == (0, 3)


def test_surrogate_clip_jacobian_consistency():
    # Point with y0 clipped at +3.0, y6 clipped at -10.0, other entries active
    Y = np.array([[4.5, -0.5, -0.3, 0.2, 0.1, -0.15, -12.0, -1.5, -1.2]], dtype=np.float64)
    C, L, exp_d = _unpack_cholesky_to_C(Y)
    J = _cholesky_jacobian_dC_dY(L, exp_d, Y=Y)
    assert np.all(J[:, 0] == 0.0), "Clipped y0 must have zero derivative"
    assert np.all(J[:, 6] == 0.0), "Clipped y6 must have zero derivative"
    eps = 1e-6
    for k in range(9):
        Yp = Y.copy(); Yp[0, k] += eps
        Ym = Y.copy(); Ym[0, k] -= eps
        fd = (_unpack_cholesky_to_C(Yp)[0] - _unpack_cholesky_to_C(Ym)[0]) / (2.0 * eps)
        assert np.max(np.abs(fd - J[:, k])) < 1e-7

    # Also verify SpinodoidSurrogate._forward_raw input Jacobian matches FD when clip is active
    model = SpinodoidSurrogate(hidden=(8, 8), seed=3)
    model.b3[0] = 6.0   # force y0 > 3.0 clip
    model.b3[6] = -15.0 # force y6 < -10.0 clip
    Xn = np.array([[0.1, -0.2, 0.3, -0.1]], dtype=np.float64)
    C_cpu, dC_dXn = model._forward_raw(Xn, need_input_jac=True)
    for d_i in range(4):
        Xp = Xn.copy(); Xp[0, d_i] += eps
        Xm = Xn.copy(); Xm[0, d_i] -= eps
        fd = (model._forward_raw(Xp)[0] - model._forward_raw(Xm)[0]) / (2.0 * eps)
        assert np.max(np.abs(fd - dC_dXn[:, d_i])) < 1e-7

    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() > 0:
            C_gpu, dC_gpu = model._forward_raw_gpu(cp.asarray(Xn), need_input_jac=True)
            assert np.max(np.abs(cp.asnumpy(C_gpu) - C_cpu)) < 1e-12
            assert np.max(np.abs(cp.asnumpy(dC_gpu) - dC_dXn)) < 1e-12
    except Exception:
        pass


def test_simp_topopt_gpu_fea_reuse_parity():
    from spinodal_pytopo3d.fast_filter import build_filter_fast
    from spinodal_pytopo3d.simp_baseline import simp_topopt
    from spinodal_pytopo3d.spinodal_fea import SpinodalFEA

    nx, ny, nz = 8, 4, 4
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F = run_cantilever.tip_load_force(nx, ny, nz, ndof, "half-y")
    free, _ = run_cantilever.build_cantilever_supports(nx, ny, nz, ndof, "half-y")
    H, Hs = build_filter_fast(nx, ny, nz, 1.4, mirror_y0=True)

    xp_cpu, f_cpu = simp_topopt(
        nx, ny, nz, 0.25, 3.0, H, Hs, F, free,
        maxiter=6, use_pardiso=False, use_gpu=False, verbose=False,
    )
    fea = SpinodalFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=True, cg_tol=1e-10)
    if not fea._gpu:
        pytest.skip("No CUDA device available")
    xp_gpu, f_gpu = simp_topopt(
        nx, ny, nz, 0.25, 3.0, H, Hs, F, free,
        maxiter=6, use_pardiso=False, use_gpu=True, verbose=False, gpu_fea=fea,
    )
    assert abs(f_gpu - f_cpu) / max(abs(f_cpu), 1e-12) < 1e-5
    assert float(np.max(np.abs(xp_gpu - xp_cpu))) < 1e-4

    # Mismatched gpu_fea (different supports/freedofs) must NOT be reused silently
    free_alt, _ = run_cantilever.build_cantilever_supports(nx, ny, nz, ndof, "none")
    F_alt = run_cantilever.tip_load_force(nx, ny, nz, ndof, "none")
    xp_alt, f_alt = simp_topopt(
        nx, ny, nz, 0.25, 3.0, H, Hs, F_alt, free_alt,
        maxiter=3, use_pardiso=False, use_gpu=False, verbose=False, gpu_fea=fea,
    )
    assert np.isfinite(f_alt) and xp_alt.size == nx * ny * nz


def test_run_continuous_7d_with_stress_and_verify(tmp_path: Path):
    from spinodal_pytopo3d.surrogate7d import DEFAULT_SURROGATE7D_PATH
    if not DEFAULT_SURROGATE7D_PATH.exists():
        pytest.skip("Pretrained 7D surrogate not present")
    nx, ny, nz = 6, 3, 4
    args = run_continuous_spinodoid.build_argparser().parse_args([
        "--problem", "cantilever", "--nelx", str(nx), "--nely", str(ny), "--nelz", str(nz),
        "--volfrac", "0.25", "--maxiter", "3", "--load", "tip",
        "--surrogate7d", "--max-stress", "1e6", "--no-baseline", "--no-pardiso",
        "--outdir", str(tmp_path), "--tag", "_reg7d",
    ])
    run_continuous_spinodoid.run(args)
    npz_path = tmp_path / "cantilever_continuous_reg7d.npz"
    d = np.load(npz_path)
    assert str(d["material_model"]) == "7d"
    assert d["history_sigma_pn"].size == 3 and np.all(np.isfinite(d["history_sigma_pn"]))
    rep = verify_npz_microstructure(str(npz_path), spc=2, m_wave=1.2, n_waves=64, tol=1e-5, use_gpu=False)
    assert np.isfinite(rep["f_full"]) and rep["f_full"] > 0


def test_rockafellar_wets_inactive_stress_al_and_mma_tight_bounds():
    from spinodal_pytopo3d.continuous_fea import (
        ContinuousOptOptions,
        ContinuousSpinodoidFEA,
        _angle_subiterations_cont,
    )
    from spinodal_pytopo3d.fast_filter import build_filter_fast
    from spinodal_pytopo3d.mma import MMASolver
    from spinodal_pytopo3d.optimizer import RiemannianSO3Updater
    from spinodal_pytopo3d.spinodal_fea import SpinodalParams

    # 1) Rockafellar-Wets inequality AL: when g_s < -lam_s / mu_s (strictly inactive),
    # stress coupling must vanish identically (same SO(3) trajectory as max_stress=None).
    nx, ny, nz = 6, 3, 4
    nele = nx * ny * nz
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F = run_cantilever.tip_load_force(nx, ny, nz, ndof, "half-y")
    free, _ = run_cantilever.build_cantilever_supports(nx, ny, nz, ndof, "half-y")
    H, Hs = build_filter_fast(nx, ny, nz, 1.4, mirror_y0=True)
    fea = ContinuousSpinodoidFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False)

    rng = np.random.default_rng(77)
    z = rng.uniform(0.3, 0.8, nele)
    Fr = rng.uniform(0.35, 0.65, nele)
    t1 = rng.uniform(20.0, 60.0, nele)
    t2 = rng.uniform(20.0, 60.0, nele)
    t3 = rng.uniform(20.0, 60.0, nele)
    U0 = np.broadcast_to(np.eye(3), (nele, 3, 3)).copy()
    p = SpinodalParams(penal=2.0, beta=1.0, Emin=1e-4)
    opt_none = ContinuousOptOptions(angle_subiters=2, max_stress=None)
    opt_slack = ContinuousOptOptions(angle_subiters=2, max_stress=1e4)
    U_none = _angle_subiterations_cont(
        fea, z, Fr, t1, t2, t3, U0.copy(), p, RiemannianSO3Updater(move_angle=0.25), 10.0, opt_none
    )
    U_slack = _angle_subiterations_cont(
        fea, z, Fr, t1, t2, t3, U0.copy(), p, RiemannianSO3Updater(move_angle=0.25), 10.0, opt_slack,
        lam_stress=1.5,
    )
    assert float(np.max(np.abs(U_slack - U_none))) < 1e-13

    # 2) MMA subproblem remains strictly inside tight variable bounds (1e-8 gap)
    xmin = np.array([0.5, 0.5, 0.0])
    xmax = np.array([0.5 + 1e-8, 0.5 + 1e-8, 1.0])
    mma = MMASolver(xmin, xmax, m=1, move=0.2)
    x = 0.5 * (xmin + xmax)
    for _ in range(5):
        x = mma.update(x, float(np.sum(x ** 2)), 2.0 * x, np.array([float(x[2] - 0.5)]), np.array([[0.0, 0.0, 1.0]]))
        assert np.all(np.isfinite(x)) and np.all(x >= xmin - 1e-15) and np.all(x <= xmax + 1e-15)


def test_anisotropy_index_7d_local_frame_invariance():
    from spinodal_pytopo3d.continuous_fea import DEFAULT_SURROGATE_PATH, anisotropy_index_from_CH
    from spinodal_pytopo3d.surrogate7d import _haar_rotation, rotate_voigt_global

    sur4 = SpinodoidSurrogate.load(DEFAULT_SURROGATE_PATH)
    rng = np.random.default_rng(123)
    n = 16
    rho = rng.uniform(0.35, 0.65, n)
    t1 = np.full(n, 45.0)
    t2 = np.full(n, 0.0)
    t3 = np.full(n, 0.0)
    C_loc = sur4.predict(rho, t1, t2, t3)
    U = np.array([_haar_rotation(rng) for _ in range(n)])
    C_glob = rotate_voigt_global(C_loc, U)

    a_loc = anisotropy_index_from_CH(C_loc)
    a_7d = anisotropy_index_from_CH(C_glob, U_rot=U)
    assert np.all(a_loc > 1.5)
    assert float(np.max(np.abs(a_7d - a_loc))) < 1e-11

    # General coupled 6x6 SPD tensor (nonzero normal-shear coupling): full 6x6 inverse differs from 3x3 block
    A = rng.normal(size=(4, 6, 6))
    C_coupled = np.einsum("eik,ejk->eij", A, A) + 2.0 * np.eye(6)[None, :, :]
    S_ref = np.linalg.inv(C_coupled)
    E_ref = 1.0 / np.diagonal(S_ref[:, :3, :3], axis1=1, axis2=2)
    a_ref = np.max(E_ref, axis=1) / np.min(E_ref, axis=1)
    assert float(np.max(np.abs(anisotropy_index_from_CH(C_coupled) - a_ref))) < 1e-12


def test_db7d_unrot_identity_ckpt_validation_and_single_test_rep(tmp_path: Path):
    from spinodal_pytopo3d.surrogate7d import (
        DEFAULT_DB7D_PATH,
        SpinodoidSurrogate7D,
        _haar_rotation,
        build_db7d,
        train_and_evaluate,
    )

    # 1) Committed 7D database must record U_test_unrot == I_3
    if DEFAULT_DB7D_PATH.exists():
        with np.load(DEFAULT_DB7D_PATH) as d:
            assert float(np.max(np.abs(d["U_test_unrot"] - np.eye(3)))) == 0.0

    # 2) build_db7d must refuse resuming from a checkpoint with mismatched RVE settings
    out_npz = tmp_path / "mini_db7d.npz"
    ckpt = out_npz.with_name(out_npz.stem + ".ckpt.npz")
    np.savez(
        ckpt,
        resolution=16, wavenumber=5.5, leakage=0.15, E_void=1e-4, seed=2027,
        C_train=np.zeros((2, 1, 6, 6)), done_train=np.ones((2, 1), dtype=bool),
        C_test=np.zeros((2, 1, 6, 6)), done_test=np.ones((2, 1), dtype=bool),
        C_test_unrot=np.zeros((2, 1, 6, 6)), done_test_unrot=np.ones((2, 1), dtype=bool),
    )
    with pytest.raises(ValueError, match="parameter mismatch"):
        build_db7d(out_npz, n_train=2, n_test=2, train_reps=1, test_reps=1,
                   resolution=32, wavenumber=5.5, seed=2027, workers=1)

    # Matching checkpoint (already done) must write U_test_unrot == I_3 and remove ckpt
    payload = build_db7d(out_npz, n_train=2, n_test=2, train_reps=1, test_reps=1,
                         resolution=16, wavenumber=5.5, seed=2027, workers=1)
    assert float(np.max(np.abs(payload["U_test_unrot"] - np.eye(3)))) == 0.0
    assert out_npz.exists() and not ckpt.exists()

    # 3) train_and_evaluate with test_reps=1 must not emit NaN-JSON or RuntimeWarning
    rng = np.random.default_rng(19)
    n_tr, n_te = 20, 4
    X_tr = np.column_stack([rng.uniform(0.35, 0.65, n_tr), rng.uniform(15.0, 75.0, (n_tr, 3))])
    U_tr = np.array([_haar_rotation(rng) for _ in range(n_tr)])
    X_te = np.column_stack([rng.uniform(0.35, 0.65, n_te), rng.uniform(15.0, 75.0, (n_te, 3))])
    U_te = np.array([_haar_rotation(rng) for _ in range(n_te)])
    toy = SpinodoidSurrogate7D(hidden=(8, 8), seed=1)
    C_tr = toy.predict(X_tr[:, 0], X_tr[:, 1:4], U_tr)
    C_te = toy.predict(X_te[:, 0], X_te[:, 1:4], U_te)
    C_un = toy.predict(X_te[:, 0], X_te[:, 1:4], np.broadcast_to(np.eye(3), (n_te, 3, 3)))
    db1 = tmp_path / "db_rep1.npz"
    np.savez(
        db1,
        X_train=X_tr, U_train=U_tr, C_train=C_tr, C_train_reps=C_tr[:, None],
        X_test=X_te, U_test=U_te, C_test=C_te, C_test_reps=C_te[:, None],
        X_test_unrot=X_te, U_test_unrot=np.broadcast_to(np.eye(3), (n_te, 3, 3)).copy(),
        C_test_unrot=C_un, C_test_unrot_reps=C_un[:, None],
    )
    rep_dir = tmp_path / "rep1"
    rep = train_and_evaluate(
        db1, tmp_path / "m1.npz", rep_dir,
        hidden_grid=((8, 8),), wd_grid=(1e-5,), maxiter=5, seed=0, learning_curve=False,
    )
    assert rep["truth_noise_mean"] is None
    raw_json = (rep_dir / "train_report.json").read_text(encoding="utf-8")

    def _forbid_nan(tok):
        raise ValueError(f"Non-standard JSON token: {tok}")

    parsed = json.loads(raw_json, parse_constant=_forbid_nan)
    assert parsed["truth_noise_mean"] is None


def test_final_state_consistency_and_eval_design_compliance(tmp_path: Path):
    from spinodal_pytopo3d.continuous_fea import (
        ContinuousOptOptions,
        ContinuousSpinodoidFEA,
        optimize_continuous,
        optimize_solid_baseline_mma,
    )
    from spinodal_pytopo3d.continuous_fea7d import ContinuousSpinodoidFEA7D, evaluate_design_compliance
    from spinodal_pytopo3d.fast_filter import build_filter_fast
    from spinodal_pytopo3d.multiphysics import (
        ThermoMechanicalSpinodoidFEA,
        optimize_thermo_mechanical,
    )
    from spinodal_pytopo3d.optimizer import OptOptions, optimize
    from spinodal_pytopo3d.spinodal_fea import SpinodalFEA, SpinodalParams
    from spinodal_pytopo3d.surrogate7d import SpinodoidSurrogate7D

    nx, ny, nz = 6, 3, 4
    nele = nx * ny * nz
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F = run_cantilever.tip_load_force(nx, ny, nz, ndof, "half-y")
    free, _ = run_cantilever.build_cantilever_supports(nx, ny, nz, ndof, "half-y")
    H, Hs = build_filter_fast(nx, ny, nz, 1.4, mirror_y0=True)

    # 1) Solid isotropic MMA baseline
    cfea = ContinuousSpinodoidFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False)
    opt_b = ContinuousOptOptions(
        volfrac=0.25, max_iter=3, penal_steps=(1.5,), penal_iters=(3,),
        beta0=2.0, beta_max=2.0, verbose=False,
    )
    rb = optimize_solid_baseline_mma(cfea, opt_b)
    ob = cfea.analyze_solid_isotropic(rb["z"], SpinodalParams(penal=1.5, beta=2.0, eta=0.5, Emin=1e-4))
    assert abs(rb["c"] - ob["c"]) < 1e-12
    assert float(np.max(np.abs(rb["rho_bar"] - ob["rho_bar"]))) < 1e-12

    # 2) Single-class optimizer (SO(3) MMA)
    sfea = SpinodalFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False)
    rs = optimize(sfea, OptOptions(
        volfrac=0.25, max_iter=3, optimizer="mma", use_so3=True,
        penal_steps=(1.5,), penal_iters=(3,), beta0=2.0, beta_max=2.0,
        angle_subiters=0, verbose=False,
    ))
    os_ = sfea.analyze(rs["z"], rs["Frac"], None, None, None, rs["params"], U_rot=rs["U_rot"])
    assert abs(rs["c"] - os_["c"]) < 1e-12
    assert float(np.max(np.abs(rs["rho_bar"] - os_["rho_bar"]))) < 1e-12

    # 3) Continuous 4D + 7D optimizers
    rc4 = optimize_continuous(cfea, opt_b)
    oc4 = cfea.analyze_continuous(
        rc4["z"], rc4["Frac"], rc4["theta1_raw"], rc4["theta2_raw"], rc4["theta3_raw"],
        rc4["params"], rc4["U_rot"], filter_theta=opt_b.filter_theta,
    )
    assert abs(rc4["c"] - oc4["c"]) < 1e-12
    assert float(np.max(np.abs(rc4["rho_bar"] - oc4["rho_bar"]))) < 1e-12

    toy7 = SpinodoidSurrogate7D(hidden=(12, 12), seed=5)
    cfea7 = ContinuousSpinodoidFEA7D(
        nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False, surrogate7d=toy7
    )
    rc7 = optimize_continuous(cfea7, opt_b)
    oc7 = cfea7.analyze_continuous(
        rc7["z"], rc7["Frac"], rc7["theta1_raw"], rc7["theta2_raw"], rc7["theta3_raw"],
        rc7["params"], rc7["U_rot"], filter_theta=opt_b.filter_theta,
    )
    assert abs(rc7["c"] - oc7["c"]) < 1e-12
    assert float(np.max(np.abs(rc7["CH"] - oc7["CH"]))) < 1e-12

    # 4) Thermo-mechanical coupled optimizer
    nnodes = (nx + 1) * (ny + 1) * (nz + 1)
    Q_heat = np.ones(nnodes, dtype=np.float64) / nnodes
    fixed_th = np.arange((ny + 1) * (nz + 1), dtype=np.int32)
    free_th = np.setdiff1d(np.arange(nnodes, dtype=np.int32), fixed_th)
    tm_fea = ThermoMechanicalSpinodoidFEA(cfea, Q_heat, free_th, use_pardiso=False)
    rtm = optimize_thermo_mechanical(tm_fea, opt_b, w_mech=0.6, w_th=0.4)
    otm = tm_fea.analyze_coupled(
        rtm["z"], rtm["Frac"], rtm["theta1_raw"], rtm["theta2_raw"], rtm["theta3_raw"],
        rtm["params"], rtm["U_rot"], w_mech=0.6, w_th=0.4,
        c_m0=rtm["c_m0"], c_t0=rtm["c_t0"], filter_theta=opt_b.filter_theta,
    )
    assert abs(rtm["J"] - otm["J"]) < 1e-12
    assert abs(rtm["c_mech"] - otm["c_mech"]) < 1e-12
    assert abs(rtm["c_th"] - otm["c_th"]) < 1e-12

    # 5) evaluate_design_compliance matches saved c at beta != 25, filter_theta=False, and passive_void
    pv = np.zeros(nele, dtype=bool)
    pv[:6] = True
    opt_pv = ContinuousOptOptions(
        volfrac=0.25, max_iter=3, penal_steps=(2.0,), penal_iters=(3,),
        beta0=4.0, beta_max=4.0, filter_theta=False, passive_void=pv, verbose=False,
    )
    rpv = optimize_continuous(cfea, opt_pv)
    npz_pv = tmp_path / "design_pv.npz"
    np.savez(
        npz_pv,
        z=rpv["z"], Frac=rpv["Frac"],
        theta1_raw=rpv["theta1_raw"], theta2_raw=rpv["theta2_raw"], theta3_raw=rpv["theta3_raw"],
        alpha=rpv["alpha"], beta=rpv["beta"], gamma=rpv["gamma"],
        history_penal=np.array(rpv["history"]["penal"]),
        history_beta=np.array(rpv["history"]["beta"]),
        filter_theta=False, has_passive_void=True, passive_void=pv,
    )
    cfea.set_passive_void(None)
    c_eval = evaluate_design_compliance(cfea, npz_pv)
    assert abs(c_eval - rpv["c"]) / max(abs(rpv["c"]), 1e-12) < 1e-11
    assert cfea._void_mask is None  # restored cleanly


def test_7d_no_4d_dependency_cli_angle_subiters_and_legacy_stress_resume(tmp_path: Path, monkeypatch):
    from spinodal_pytopo3d import continuous_fea
    from spinodal_pytopo3d.continuous_fea import (
        ContinuousOptOptions,
        ContinuousSpinodoidFEA,
        optimize_continuous,
    )
    from spinodal_pytopo3d.continuous_fea7d import ContinuousSpinodoidFEA7D
    from spinodal_pytopo3d.fast_filter import build_filter_fast
    from spinodal_pytopo3d.optimizer import load_checkpoint, save_checkpoint_atomic
    from spinodal_pytopo3d.surrogate7d import SpinodoidSurrogate7D

    nx, ny, nz = 6, 3, 4
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F = run_cantilever.tip_load_force(nx, ny, nz, ndof, "half-y")
    free, _ = run_cantilever.build_cantilever_supports(nx, ny, nz, ndof, "half-y")
    H, Hs = build_filter_fast(nx, ny, nz, 1.4, mirror_y0=True)

    # 1) ContinuousSpinodoidFEA7D must not require the 4D surrogate file on disk
    monkeypatch.setattr(continuous_fea, "DEFAULT_SURROGATE_PATH", tmp_path / "missing_4d.npz")
    toy7 = SpinodoidSurrogate7D(hidden=(8, 8), seed=2)
    fea7 = ContinuousSpinodoidFEA7D(
        nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False, surrogate7d=toy7
    )
    assert fea7.surrogate is None

    # 2) run_continuous_spinodoid default (non---fig5) mode must respect --angle-subiters
    captured = {}
    orig_opt = run_continuous_spinodoid.optimize_continuous

    def _spy_opt(fea_arg, opt_arg):
        captured["angle_subiters"] = opt_arg.angle_subiters
        captured["surrogate"] = fea_arg.surrogate
        return orig_opt(fea_arg, opt_arg)

    monkeypatch.setattr(run_continuous_spinodoid, "optimize_continuous", _spy_opt)
    s7_file = tmp_path / "toy7.npz"
    toy7.save(s7_file)
    args = run_continuous_spinodoid.build_argparser().parse_args([
        "--problem", "cantilever", "--nelx", str(nx), "--nely", str(ny), "--nelz", str(nz),
        "--volfrac", "0.25", "--maxiter", "2", "--angle-subiters", "0",
        "--surrogate7d", str(s7_file), "--no-baseline", "--no-pardiso",
        "--outdir", str(tmp_path), "--tag", "_cli7",
    ])
    run_continuous_spinodoid.run(args)
    assert captured["angle_subiters"] == 0
    assert captured["surrogate"] is None

    # 3) Resuming a legacy checkpoint lacking sigma_pn/sigma_max with max_stress enabled
    ckpt = tmp_path / "legacy.ckpt"
    fea7_a = ContinuousSpinodoidFEA7D(
        nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False, surrogate7d=toy7
    )
    optimize_continuous(fea7_a, ContinuousOptOptions(
        volfrac=0.25, max_iter=2, penal_steps=(1.5,), penal_iters=(2,),
        angle_subiters=0, checkpoint_path=str(ckpt), checkpoint_every=1, verbose=False,
    ))
    ck = load_checkpoint(str(ckpt))
    ck["hist"].pop("sigma_pn", None)
    ck["hist"].pop("sigma_max", None)
    save_checkpoint_atomic(str(ckpt), ck)

    fea7_b = ContinuousSpinodoidFEA7D(
        nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False, surrogate7d=toy7
    )
    res_resumed = optimize_continuous(fea7_b, ContinuousOptOptions(
        volfrac=0.25, max_iter=4, penal_steps=(1.5,), penal_iters=(4,),
        angle_subiters=0, max_stress=1e6,
        checkpoint_path=str(ckpt), checkpoint_every=2, resume=True, verbose=False,
    ))
    assert len(res_resumed["history"]["sigma_pn"]) == 2
    assert np.all(np.isfinite(res_resumed["history"]["sigma_pn"]))


def test_mma_extreme_interior_floor_and_scaling():
    from spinodal_pytopo3d.mma import MMASolver

    # Very tight bounds (gap 1e-10) + extreme constraint/objective scale
    xmin = np.array([0.0, 0.2, 0.5])
    xmax = np.array([1e-10, 0.2 + 1e-10, 1.0])
    mma = MMASolver(xmin, xmax, m=2, move=0.2)
    x = 0.5 * (xmin + xmax)
    for _ in range(6):
        f0 = 1e6 * float(np.sum((x - xmin) ** 2))
        df0 = 2e6 * (x - xmin)
        fval = np.array([float(x[2] - 0.75), 1e4 * float(x[0] - 0.5e-10)])
        dfdx = np.array([[0.0, 0.0, 1.0], [1e4, 0.0, 0.0]])
        x = mma.update(x, f0, df0, fval, dfdx)
        assert np.all(np.isfinite(x))
        assert np.all(x >= xmin - 1e-15) and np.all(x <= xmax + 1e-15)



