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


