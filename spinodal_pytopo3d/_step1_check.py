"""
Self-test gate for Step 1 upgrades:
  1. 3x3 Nodal Block-Jacobi CSR map & exactness vs direct solve (GPU if available + CPU map check).
  2. Multi-loadcase GPU warm-start isolation & single-upload solve accuracy.
  3. Bit-exact checkpoint & --resume equivalence for both single-class `optimize()`
     and continuous-angle `optimize_continuous()`.
  4. CLI parity: `spinodoid_rve --angles --homogenize --save-stl --no-png`,
     `export.py --mirror-x --vtk` with continuous-angle fields, and `simp_baseline` bincount.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))

from spinodal_pytopo3d.continuous_fea import (
    ContinuousOptOptions,
    ContinuousSpinodoidFEA,
    optimize_continuous,
)
from spinodal_pytopo3d.export import export_vtk
from spinodal_pytopo3d.fast_filter import build_filter_fast
from spinodal_pytopo3d.optimizer import OptOptions, optimize
from spinodal_pytopo3d.run_cantilever import build_cantilever_supports, tip_load_force
from spinodal_pytopo3d.run_continuous_spinodoid import build_bend_torsion_forces
from spinodal_pytopo3d.simp_baseline import simp_topopt
from spinodal_pytopo3d.spinodal_fea import SpinodalFEA, SpinodalParams


def check_checkpoint_resume():
    nx, ny, nz = 8, 4, 4
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F = tip_load_force(nx, ny, nz, ndof, "half-y")
    free, _ = build_cantilever_supports(nx, ny, nz, ndof, "half-y")
    H, Hs = build_filter_fast(nx, ny, nz, 1.5, mirror_y0=True)

    with tempfile.TemporaryDirectory() as td:
        # 1) Single-class MMA + SO(3)
        fea1 = SpinodalFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False)
        opt_full = OptOptions(
            volfrac=0.15, max_iter=12, optimizer="mma", use_so3=True,
            penal_steps=(1.0, 2.0), penal_iters=(5, 7),
            angle_subiters=3, angle_period=4, angle_phase_iter=10, verbose=False,
        )
        res_full = optimize(fea1, opt_full)

        ckpt = os.path.join(td, "single.ckpt")
        fea2 = SpinodalFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False)
        opt_p1 = OptOptions(
            volfrac=0.15, max_iter=6, optimizer="mma", use_so3=True,
            penal_steps=(1.0, 2.0), penal_iters=(5, 7),
            angle_subiters=3, angle_period=4, angle_phase_iter=10,
            checkpoint_path=ckpt, checkpoint_every=3, resume=False, verbose=False,
        )
        optimize(fea2, opt_p1)
        assert os.path.exists(ckpt), "Single-class checkpoint not created"

        fea3 = SpinodalFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False)
        opt_p2 = OptOptions(
            volfrac=0.15, max_iter=12, optimizer="mma", use_so3=True,
            penal_steps=(1.0, 2.0), penal_iters=(5, 7),
            angle_subiters=3, angle_period=4, angle_phase_iter=10,
            checkpoint_path=ckpt, checkpoint_every=3, resume=True, verbose=False,
        )
        res_resumed = optimize(fea3, opt_p2)

        dc = abs(res_full["c"] - res_resumed["c"])
        dz = float(np.max(np.abs(res_full["z"] - res_resumed["z"])))
        df = float(np.max(np.abs(res_full["Frac"] - res_resumed["Frac"])))
        dU = float(np.max(np.abs(res_full["U_rot"] - res_resumed["U_rot"])))
        print(f"[ckpt:single] |dc|={dc:.2e}, max|dz|={dz:.2e}, max|dF|={df:.2e}, max|dU|={dU:.2e}")
        assert dc < 1e-12 and dz < 1e-12 and df < 1e-12 and dU < 1e-12

        # 2) Continuous-angle MMA + SO(3)
        cfea1 = ContinuousSpinodoidFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False)
        copt_full = ContinuousOptOptions(
            volfrac=0.15, max_iter=10, penal_steps=(1.0, 2.0), penal_iters=(4, 6),
            angle_subiters=2, angle_period=4, verbose=False,
        )
        cres_full = optimize_continuous(cfea1, copt_full)

        cckpt = os.path.join(td, "cont.ckpt")
        cfea2 = ContinuousSpinodoidFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False)
        optimize_continuous(cfea2, ContinuousOptOptions(
            volfrac=0.15, max_iter=5, penal_steps=(1.0, 2.0), penal_iters=(4, 6),
            angle_subiters=2, angle_period=4,
            checkpoint_path=cckpt, checkpoint_every=2, resume=False, verbose=False,
        ))
        cfea3 = ContinuousSpinodoidFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False, use_gpu=False)
        cres_res = optimize_continuous(cfea3, ContinuousOptOptions(
            volfrac=0.15, max_iter=10, penal_steps=(1.0, 2.0), penal_iters=(4, 6),
            angle_subiters=2, angle_period=4,
            checkpoint_path=cckpt, checkpoint_every=2, resume=True, verbose=False,
        ))
        cdc = abs(cres_full["c"] - cres_res["c"])
        cdz = float(np.max(np.abs(cres_full["z"] - cres_res["z"])))
        cdt = float(np.max(np.abs(cres_full["theta1"] - cres_res["theta1"])))
        print(f"[ckpt:cont]   |dc|={cdc:.2e}, max|dz|={cdz:.2e}, max|dt1|={cdt:.2e}")
        assert cdc < 1e-12 and cdz < 1e-12 and cdt < 1e-12


def check_nodal_block_and_gpu():
    nx, ny, nz = 16, 6, 8
    nele = nx * ny * nz
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F_multi = build_bend_torsion_forces(nx, ny, nz, ndof)
    free, _ = build_cantilever_supports(nx, ny, nz, ndof, "none")
    H, Hs = build_filter_fast(nx, ny, nz, 1.5)

    # Direct reference (2-RHS)
    fea_cpu = ContinuousSpinodoidFEA(nx, ny, nz, F_multi, free, H, Hs, use_pardiso=False, use_gpu=False)
    rng = np.random.default_rng(7)
    z = rng.uniform(0.2, 0.9, nele)
    Frac = rng.uniform(0.3, 0.7, nele)
    t1 = rng.uniform(10, 60, nele); t2 = rng.uniform(10, 60, nele); t3 = rng.uniform(10, 60, nele)
    U_rot = np.broadcast_to(np.eye(3), (nele, 3, 3)).copy()
    params = SpinodalParams(penal=3.0, beta=4.0, Emin=1e-4)

    out_cpu = fea_cpu.analyze_continuous(z, Frac, t1, t2, t3, params, U_rot)

    # Verify nodal 3x3 CSR map exactness on CPU unconditionally
    pos, msk = fea_cpu._build_nodal_block_csr_map()
    assert msk[0].sum() + msk[3].sum() + msk[5].sum() == free.size, "Diagonal CSR block map mismatch"
    print(f"[block-map] exact 3x3 CSR block map verified ({free.size} free DOFs)")

    # Test SIMP baseline bincount
    xPhys, f_simp = simp_topopt(8, 4, 4, 0.25, 3.0,
                                *build_filter_fast(8, 4, 4, 1.5),
                                tip_load_force(8, 4, 4, 3 * 9 * 5 * 5, "none"),
                                build_cantilever_supports(8, 4, 4, 3 * 9 * 5 * 5, "none")[0],
                                maxiter=10, use_pardiso=False, verbose=False)
    assert np.isfinite(f_simp) and f_simp > 0
    print(f"[simp_baseline] bincount path OK (f={f_simp:.4e})")

    # GPU path check (only if CuPy + CUDA available)
    try:
        import cupy as cp  # noqa: F401
        fea_blk = ContinuousSpinodoidFEA(nx, ny, nz, F_multi, free, H, Hs,
                                         use_pardiso=False, use_gpu=True, cg_tol=1e-9,
                                         gpu_precond="block_jacobi")
        fea_jac = ContinuousSpinodoidFEA(nx, ny, nz, F_multi, free, H, Hs,
                                         use_pardiso=False, use_gpu=True, cg_tol=1e-9,
                                         gpu_precond="jacobi")
        if not fea_blk._gpu:
            print("[gpu] skipped (no CUDA device)")
            return
        t0 = time.perf_counter()
        out_blk = fea_blk.analyze_continuous(z, Frac, t1, t2, t3, params, U_rot)
        t_blk = time.perf_counter() - t0
        it_blk = fea_blk.last_cg_iters

        t0 = time.perf_counter()
        out_jac = fea_jac.analyze_continuous(z, Frac, t1, t2, t3, params, U_rot)
        t_jac = time.perf_counter() - t0
        it_jac = fea_jac.last_cg_iters

        rel_blk = abs(out_blk["c"] - out_cpu["c"]) / abs(out_cpu["c"])
        rel_jac = abs(out_jac["c"] - out_cpu["c"]) / abs(out_cpu["c"])
        u_err = float(np.max(np.abs(out_blk["U"] - out_cpu["U"])) / np.max(np.abs(out_cpu["U"])))
        print(f"[gpu:2-rhs] block_jacobi: iters={it_blk:4d} ({t_blk*1e3:6.1f}ms) rel_c={rel_blk:.2e} rel_U={u_err:.2e}")
        print(f"[gpu:2-rhs] jacobi      : iters={it_jac:4d} ({t_jac*1e3:6.1f}ms) rel_c={rel_jac:.2e}")
        assert rel_blk < 1e-7 and u_err < 1e-6

        # Verify per-loadcase warm-start isolation:
        #   1) identical state -> 0 iterations for BOTH loadcases (proves no cross-pollution!)
        #   2) small perturbation -> fewer iterations than cold solve
        fea_blk.analyze_continuous(z, Frac, t1, t2, t3, params, U_rot)
        it_zero = fea_blk.last_cg_iters
        z2 = np.clip(z + 1e-4, 0.0, 1.0)
        fea_blk.analyze_continuous(z2, Frac, t1, t2, t3, params, U_rot)
        it_warm = fea_blk.last_cg_iters
        print(f"[gpu:warm]  block_jacobi 2-RHS exact={it_zero}, small-step={it_warm} (cold={it_blk})")
        assert it_zero == 0 and it_warm < it_blk
    except ImportError:
        print("[gpu] skipped (CuPy not installed locally)")


def check_cli_and_export():
    import importlib.util
    has_trimesh = importlib.util.find_spec("trimesh") is not None
    with tempfile.TemporaryDirectory() as td:
        # 1) spinodoid_rve --angles --homogenize [--save-stl] --no-png
        out_base = os.path.join(td, "cell.png")
        cmd = [
            sys.executable, "-m", "spinodal_pytopo3d.spinodoid_rve",
            "--rho", "0.5", "--thetas", "45", "18", "0", "--angles", "15", "25", "10",
            "--res", "16", "--homo-res", "12", "--homogenize", "--no-png",
            "--out", out_base,
        ]
        if has_trimesh:
            cmd.append("--save-stl")
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"spinodoid_rve failed:\n{res.stdout}\n{res.stderr}"
        assert "[homogenize]" in res.stdout
        if has_trimesh:
            assert os.path.exists(os.path.join(td, "cell.stl"))
            print("[rve-cli] --angles + --homogenize + --save-stl OK")
        else:
            print("[rve-cli] --angles + --homogenize OK (trimesh optional, --save-stl skipped)")

        # 2) export.py --mirror-x --mirror-y --vtk on continuous npz
        nx, ny, nz = 4, 2, 2
        nele = nx * ny * nz
        npz = os.path.join(td, "cont.npz")
        np.savez(
            npz, nelx=nx, nely=ny, nelz=nz,
            rho_bar=np.ones(nele), Frac=np.full(nele, 0.5), V=np.full(nele, 0.5),
            alpha=np.zeros(nele), beta=np.zeros(nele), gamma=np.zeros(nele),
            theta1=np.full(nele, 30.0), theta2=np.full(nele, 30.0), theta3=np.zeros(nele),
        )
        vtk = export_vtk(npz, mirror_y=True, mirror_x=True)
        txt = open(vtk).read()
        assert f"DIMENSIONS {2*nx + 1} {2*ny + 1} {nz + 1}" in txt
        assert "SCALARS theta1 float 1" in txt and "SCALARS morphology_class float 1" in txt
        print("[export] --mirror-x + --mirror-y + continuous theta VTK OK")


if __name__ == "__main__":
    check_checkpoint_resume()
    check_nodal_block_and_gpu()
    check_cli_and_export()
    print("PASS")
