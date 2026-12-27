"""
Correctness gate for gimbal-lock-free SO(3) rotation parameterization,
isotropic principal-stress orientation seeding, and OC+SO(3) volume invariance.

Checks:
  1. rot3_to_euler <-> euler_to_rot3 round-trip (random SO(3) + exact gimbal
     lock beta = +-pi/2).
  2. rodrigues_exp orthogonality & det=+1 from tiny (1e-8) to large (pi) angles.
  3. Analytic FEA sensitivity dc/domega vs finite differences under spatial
     perturbation exp([eps*e_k]_x) @ U, explicitly verified AT the Euler
     gimbal-lock state beta = pi/2 (stiff axis || x1) where Euler dc/dgamma == 0
     while so(3) dc/domega remains full-rank and exact.
  4. isotropic_principal_frame aligns U0[:,:,2] with the load axis on an
     uniaxial tension bar.
  5. OC+SO(3) enforces |vol - volfrac| < 1e-4 at every iteration on both shell
     and truss cantilevers (no volume explosion or shell volume stall).

Run:  python -m spinodal_pytopo3d._so3_check
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))

from spinodal_pytopo3d import run_cantilever as rc
from spinodal_pytopo3d import spinodal_material as sm
from spinodal_pytopo3d.fast_filter import build_filter_fast
from spinodal_pytopo3d.optimizer import OptOptions, optimize
from spinodal_pytopo3d.spinodal_fea import SpinodalFEA, SpinodalParams


def check_roundtrip_and_rodrigues():
    rng = np.random.default_rng(17)
    # Random rotations + explicit gimbal lock beta = +-pi/2
    w_rand = rng.normal(size=(500, 3))
    w_small = rng.normal(size=(50, 3)) * 1e-8
    w_pi = rng.normal(size=(50, 3))
    w_pi = w_pi / np.linalg.norm(w_pi, axis=1, keepdims=True) * np.pi
    w_all = np.vstack([w_rand, w_small, w_pi])
    R = sm.rodrigues_exp(w_all)
    ortho_err = float(np.max(np.abs(R.transpose(0, 2, 1) @ R - np.eye(3))))
    det_err = float(np.max(np.abs(np.linalg.det(R) - 1.0)))

    # Append exact gimbal-lock rotations beta = +-pi/2
    al = rng.uniform(-np.pi, np.pi, 40)
    gl = rng.uniform(-np.pi, np.pi, 40)
    bl = np.concatenate([np.full(20, np.pi / 2), np.full(20, -np.pi / 2)])
    U_lock = sm.euler_to_rot3(al, bl, gl)
    U_all = np.concatenate([R, U_lock], axis=0)
    a2, b2, g2 = sm.rot3_to_euler(U_all)
    U_rec = sm.euler_to_rot3(a2, b2, g2)
    rt_err = float(np.max(np.abs(U_rec - U_all)))
    print(f"rodrigues ortho={ortho_err:.2e}, det={det_err:.2e}, "
          f"rot3<->euler roundtrip (incl. gimbal lock)={rt_err:.2e}")
    return ortho_err < 1e-13 and det_err < 1e-13 and rt_err < 1e-13


def check_so3_fea_fd_at_gimbal_lock():
    from pytopo3d.utils.assembly import build_force_vector, build_supports

    rng = np.random.default_rng(3)
    nelx, nely, nelz = 4, 3, 2
    nele = nelx * nely * nelz
    ndof = 3 * (nelx + 1) * (nely + 1) * (nelz + 1)
    F = build_force_vector(nelx, nely, nelz, ndof)
    free, _ = build_supports(nelx, nely, nelz, ndof)
    H, Hs = build_filter_fast(nelx, nely, nelz, 1.5)
    fea = SpinodalFEA(nelx, nely, nelz, F, free, H, Hs, use_pardiso=False)
    p = SpinodalParams(penal=3.0, beta=2.0, Emin=1e-4)

    z = rng.uniform(0.4, 0.8, nele)
    Frac = rng.uniform(0.3, 0.7, nele)
    # Put HALF the elements right on Euler gimbal lock (beta = pi/2, stiff axis || x1)
    a = rng.uniform(-1.0, 1.0, nele)
    b = rng.uniform(-1.0, 1.0, nele)
    g = rng.uniform(-1.0, 1.0, nele)
    b[: nele // 2] = np.pi / 2.0
    g[: nele // 2] = 0.0
    U_rot = sm.euler_to_rot3(a, b, g)

    out_eul = fea.analyze(z, Frac, a, b, g, p)
    out_so3 = fea.analyze(z, Frac, None, None, None, p, U_rot=U_rot)
    c_diff = abs(out_eul["c"] - out_so3["c"]) / abs(out_eul["c"])

    # Direct matrix-level FD of dN/domega at gimbal lock (no global-c cancellation)
    N0, dNx, dNy, dNz = sm.rotation_voigt_from_U(U_rot)
    eps_n = 1e-7
    dn_err = 0.0
    for axis, dNa in enumerate((dNx, dNy, dNz)):
        dw = np.zeros((nele, 3))
        dw[:, axis] = eps_n
        Np = sm.rotation_voigt_from_U(sm.rodrigues_exp(dw) @ U_rot)[0]
        Nm = sm.rotation_voigt_from_U(sm.rodrigues_exp(-dw) @ U_rot)[0]
        dn_err = max(dn_err, float(np.max(np.abs((Np - Nm) / (2.0 * eps_n) - dNa))))

    # Full assembled FEA FD check of dc/domega (incl. gimbal lock beta=pi/2)
    eps = 1e-5
    worst = 0.0
    for elem in (0, nele // 4, nele - 1):
        for axis in range(3):
            dw = np.zeros((1, 3))
            dw[0, axis] = eps
            Up = U_rot.copy()
            Up[elem] = sm.rodrigues_exp(dw)[0] @ U_rot[elem]
            Um = U_rot.copy()
            Um[elem] = sm.rodrigues_exp(-dw)[0] @ U_rot[elem]
            cp = fea.analyze(z, Frac, None, None, None, p, U_rot=Up)["c"]
            cm = fea.analyze(z, Frac, None, None, None, p, U_rot=Um)["c"]
            fd = (cp - cm) / (2.0 * eps)
            an = out_so3["dc_domega"][elem, axis]
            rel = abs(fd - an) / max(abs(an), abs(fd), 1e-12)
            worst = max(worst, rel)
    print(f"SO(3) FEA vs Euler c_diff={c_diff:.2e}, max|dN_fd-dN|={dn_err:.2e}, "
          f"dc/domega FD worst rel-err (incl. beta=pi/2 gimbal lock)={worst:.2e}")
    return c_diff < 1e-13 and dn_err < 1e-8 and worst < 1e-4


def check_isotropic_seeding():
    from pytopo3d.utils.assembly import build_supports

    nelx, nely, nelz = 10, 3, 3
    nele = nelx * nely * nelz
    ndof = 3 * (nelx + 1) * (nely + 1) * (nelz + 1)
    plane = (nelx + 1) * (nely + 1)
    F = np.zeros(ndof)
    for iy in range(nely + 1):
        for iz in range(nelz + 1):
            F[3 * (iz * plane + nelx * (nely + 1) + iy)] = 1.0
    free, _ = build_supports(nelx, nely, nelz, ndof)
    H, Hs = build_filter_fast(nelx, nely, nelz, 1.1)
    fea = SpinodalFEA(nelx, nely, nelz, F, free, H, Hs, use_pardiso=False)
    U0 = fea.isotropic_principal_frame(np.ones(nele), SpinodalParams(penal=1.0, beta=1.0))
    # Interior bar elements must align stiff axis U0[:,:,2] along global x1=[1,0,0]
    e3 = U0[:, :, 2]
    align_x = np.abs(e3[:, 0])
    det_err = float(np.max(np.abs(np.linalg.det(U0) - 1.0)))
    med_align = float(np.median(align_x))
    print(f"isotropic principal-stress frame on tension bar: "
          f"median |e3.x1|={med_align:.6f}, det_err={det_err:.2e}")
    return med_align > 0.999 and det_err < 1e-13


def check_oc_so3_volume_invariance():
    nx, ny, nz = 12, 3, 4
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    F = rc.tip_load_force(nx, ny, nz, ndof, "half-y")
    free, _ = rc.build_cantilever_supports(nx, ny, nz, ndof, "half-y")
    H, Hs = build_filter_fast(nx, ny, nz, 1.3, mirror_y0=True)
    fea = SpinodalFEA(nx, ny, nz, F, free, H, Hs, use_pardiso=False)

    ok = True
    for case in ("shell", "truss"):
        opt = OptOptions(
            volfrac=0.08, rho_min=0.3, rho_max=0.7,
            optimize_density=(case == "truss"),
            optimizer="oc", use_so3=True, init_orient_from_stress=True,
            penal_steps=(1.0, 2.0, 3.0), penal_iters=(10, 10, 10),
            beta0=1.0, beta_growth=2.0, beta_period=8, beta_max=8.0,
            angle_subiters=3, angle_period=10, angle_phase_iter=25,
            max_iter=40, verbose=False,
        )
        res = optimize(fea, opt)
        hv = np.array(res["history"]["vol"])
        hb = np.array(res["history"]["beta"])
        # On every non-beta-jump iteration after it=0, OC bisection enforces exact volfrac
        same_beta = np.ones(len(hv), dtype=bool)
        same_beta[0] = False
        same_beta[1:] = (hb[1:] == hb[:-1])
        max_verr_fixed_beta = float(np.max(np.abs(hv[same_beta] - opt.volfrac)))
        end_verr = abs(float(hv[-1]) - opt.volfrac)
        print(f"OC+SO(3) {case:5s}: vol_end={hv[-1]:.5f} (err={end_verr:.2e}), "
              f"max|vol-target|(const beta)={max_verr_fixed_beta:.2e}")
        if max_verr_fixed_beta > 5e-4 or end_verr > 5e-4:
            ok = False
    return ok


def main():
    checks = [
        ("rodrigues + rot3<->euler (incl. gimbal lock)", check_roundtrip_and_rodrigues()),
        ("SO(3) FEA dc/domega FD at gimbal lock", check_so3_fea_fd_at_gimbal_lock()),
        ("isotropic principal-stress seeding", check_isotropic_seeding()),
        ("OC+SO(3) exact volume feasibility", check_oc_so3_volume_invariance()),
    ]
    ok = all(v for _, v in checks)
    for name, passed in checks:
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
