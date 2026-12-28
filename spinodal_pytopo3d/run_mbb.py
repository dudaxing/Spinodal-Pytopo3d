"""
3D Spinodal MBB Beam compliance minimization on the PyTopo3D backbone.

Models a classic 3D simply-supported MBB beam of full span 2*nelx, full width
2*nely (in quarter-symmetry mode), and height nelz (default 48x8x16 quarter
domain -> 96x16x16 full 6:1:1 beam):

  * Symmetry plane x = 0 (mid-span):  u_x = 0
  * Symmetry plane y = 0 (centerline, quarter mode):  u_y = 0
  * Roller support at bottom outer edge (x = nelx, z = 0, all y):  u_z = 0
  * Downward vertical load (-x3) at top mid-span (x = 0, z = nelz):
      - `--load line` (default): uniform line load across beam width y
        (trapezoidal half-weights at symmetry/outer corners -> no point-load
        singularity, crisp 3D arched truss/shell)
      - `--load point`: concentrated point load at (x = 0, y = center, z = nelz)

Uses mirror-symmetric density filtering (`mirror_x0=True`, `mirror_y0=True`)
so the quarter-domain FEA + filter is bit-exact equivalent to the full 3D beam
(4x compute saving). Default optimizer: Svanberg MMA + gimbal-lock-free SO(3)
with isotropic principal-stress orientation seeding.

Run from repo root, e.g.:
  py -3.13 -m spinodal_pytopo3d.run_mbb --nelx 48 --nely 8 --nelz 16 \
      --volfrac 0.08 --maxiter 300 --case both --tag _mbb48
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))

from spinodal_pytopo3d.fast_filter import build_filter_fast
from spinodal_pytopo3d.optimizer import OptOptions, optimize
from spinodal_pytopo3d.run_cantilever import (
    RESULTS,
    _format_frac_summary,
    _frac_summary,
    _grayness_mnd,
    _save_plots,
    load_summary,
    node_id0,
)
from spinodal_pytopo3d.spinodal_fea import SpinodalFEA


def build_mbb_supports(nelx: int, nely: int, nelz: int, ndof: int,
                       symmetry: str = "quarter"):
    """Build 0-based (freedofs0, fixeddof0) for a 3D MBB beam.

    symmetry:
      * 'quarter': solves [0,nelx] x [0,nely] x [0,nelz] (1/4 of full 2*nelx x 2*nely x nelz beam)
          - x = 0 plane: u_x = 0
          - y = 0 plane: u_y = 0
          - x = nelx, z = 0 edge: u_z = 0 (roller support)
      * 'half-x': solves [0,nelx] x [0,nely] x [0,nelz] (1/2 span, full width)
          - x = 0 plane: u_x = 0
          - x = nelx, z = 0 edge: u_z = 0 (roller support)
          - single center node (x=0, y=nely//2, z=0): u_y = 0 (suppress y rigid translation)
      * 'none': solves full span [0,nelx] x [0,nely] x [0,nelz]
          - x = 0, z = 0 edge: u_z = 0; x = nelx, z = 0 edge: u_z = 0
          - mid-span bottom center node (x=nelx//2, y=nely//2, z=0): u_x = u_y = 0
    """
    fixed = []
    if symmetry == "quarter":
        # u_x = 0 on x = 0 symmetry plane
        for iz in range(nelz + 1):
            for iy in range(nely + 1):
                fixed.append(3 * node_id0(0, iy, iz, nelx, nely, nelz) + 0)
        # u_y = 0 on y = 0 symmetry plane
        for iz in range(nelz + 1):
            for ix in range(nelx + 1):
                fixed.append(3 * node_id0(ix, 0, iz, nelx, nely, nelz) + 1)
        # u_z = 0 along bottom-right roller support edge (x = nelx, z = 0)
        for iy in range(nely + 1):
            fixed.append(3 * node_id0(nelx, iy, 0, nelx, nely, nelz) + 2)
    elif symmetry == "half-x":
        for iz in range(nelz + 1):
            for iy in range(nely + 1):
                fixed.append(3 * node_id0(0, iy, iz, nelx, nely, nelz) + 0)
        for iy in range(nely + 1):
            fixed.append(3 * node_id0(nelx, iy, 0, nelx, nely, nelz) + 2)
        # Suppress rigid-body y translation without over-constraining Poisson expansion
        fixed.append(3 * node_id0(0, nely // 2, 0, nelx, nely, nelz) + 1)
    elif symmetry == "none":
        for iy in range(nely + 1):
            fixed.append(3 * node_id0(0, iy, 0, nelx, nely, nelz) + 2)
            fixed.append(3 * node_id0(nelx, iy, 0, nelx, nely, nelz) + 2)
        # Suppress rigid-body x/y translation and z-rotation symmetrically
        for iz in (0, nelz):
            fixed.append(3 * node_id0(nelx // 2, nely // 2, iz, nelx, nely, nelz) + 0)
        fixed.append(3 * node_id0(0, nely // 2, 0, nelx, nely, nelz) + 1)
        fixed.append(3 * node_id0(nelx, nely // 2, 0, nelx, nely, nelz) + 1)
    else:
        raise ValueError(f"Unsupported symmetry mode: {symmetry}")

    fixeddof0 = np.unique(np.asarray(fixed, dtype=int))
    all_dofs0 = np.arange(ndof, dtype=int)
    freedofs0 = all_dofs0[~np.isin(all_dofs0, fixeddof0, assume_unique=True)]
    return freedofs0, fixeddof0


def build_mbb_force(nelx: int, nely: int, nelz: int, ndof: int,
                    symmetry: str = "quarter", load_mode: str = "line"):
    """Downward (-x3) load at top mid-span, scaled consistently with symmetry.

    Total full-beam load magnitude is 1.0:
      * 'quarter' carries 0.25 of full load (1/2 in x, 1/2 in y),
      * 'half-x' carries 0.50 of full load,
      * 'none' carries 1.00 of full load.
    So quarter/half/full models produce the EXACT same nodal displacements!
    """
    F = np.zeros(ndof, dtype=float)
    ix = 0 if symmetry in ("quarter", "half-x") else nelx // 2
    iz = nelz
    total_quarter_factor = {"quarter": 0.25, "half-x": 0.5, "none": 1.0}[symmetry]

    if load_mode == "point":
        iy = 0 if symmetry == "quarter" else nely // 2
        nid = node_id0(ix, iy, iz, nelx, nely, nelz)
        F[3 * nid + 2] = -total_quarter_factor
    elif load_mode == "line":
        # Trapezoidal weights across y so continuous line load integrates identically
        # on quarter, half-x, and full models (half weight on outer & symmetry endpoints)
        weights = np.ones(nely + 1, dtype=float)
        weights[0] = 0.5
        weights[-1] = 0.5
        weights /= float(np.sum(weights))
        for iy in range(nely + 1):
            nid = node_id0(ix, iy, iz, nelx, nely, nelz)
            F[3 * nid + 2] = -total_quarter_factor * weights[iy]
    else:
        raise ValueError(f"Unsupported load_mode: {load_mode}")
    return F


def run(args):
    out_dir = args.outdir or RESULTS
    os.makedirs(out_dir, exist_ok=True)
    nx, ny, nz = args.nelx, args.nely, args.nelz
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)

    mirror_x0 = args.symmetry in ("quarter", "half-x")
    mirror_y0 = args.symmetry == "quarter"
    rmin = args.rmin if args.rmin > 0 else max(1.5, nx / 30.0)
    Emin = 1e-4

    F = build_mbb_force(nx, ny, nz, ndof, args.symmetry, args.load)
    free, fixed = build_mbb_supports(nx, ny, nz, ndof, args.symmetry)
    H, Hs = build_filter_fast(nx, ny, nz, rmin, mirror_y0=mirror_y0, mirror_x0=mirror_x0)
    fea = SpinodalFEA(nx, ny, nz, F, free, H, Hs,
                      spinodal_class=args.spinodal_class, use_pardiso=not args.no_pardiso,
                      use_gpu=args.use_gpu, cg_tol=args.cg_tol, gpu_precond=args.gpu_precond)

    eff_nx = 2 * nx if mirror_x0 else nx
    eff_ny = 2 * ny if mirror_y0 else ny
    print(f"[mbb] domain {nx}x{ny}x{nz} ({args.symmetry} -> full {eff_nx}x{eff_ny}x{nz}), "
          f"class={args.spinodal_class}, rmin={rmin:.2f}, load={args.load}, "
          f"optimizer={args.optimizer}, solver={fea.solver_name}")
    print(f"[mbb] fixed DOFs={fixed.size}, free DOFs={free.size}, sum(F)={F.sum():.4f}")

    p_steps = (1.0, 1.5, 2.0, 2.5, 3.0)
    # Allocate ~55% of iterations to p-continuation, ~45% to beta sharpening -> 25
    n_cont = int(0.52 * args.maxiter)
    w_p = np.array([0.30, 0.22, 0.22, 0.13, 0.13])
    p_iters = tuple(max(5, int(round(n_cont * w))) for w in w_p)
    n_beta = max(25, args.maxiter - sum(p_iters))
    beta_period = max(8, n_beta // 6)

    if args.no_baseline:
        f0 = float("nan")
    else:
        print("=" * 60, "\n[baseline] 3D MBB solid-isotropic (rho=1)\n", "=" * 60, sep="")
        fea.reset_gpu_warmstart()
        opt0 = OptOptions(
            volfrac=args.volfrac, rho_min=1.0, rho_max=1.0, optimize_density=False,
            optimizer=args.optimizer, use_so3=False,
            move_z=0.08, move_frac=0.0, move_angle=0.0, Emin=Emin, angle_subiters=0,
            penal_steps=p_steps, penal_iters=p_iters,
            beta0=1.0, beta_growth=2.0, beta_period=beta_period, beta_max=25.0,
            checkpoint_path=(os.path.join(args.checkpoint_dir, f"mbb_baseline{args.tag}.ckpt")
                             if args.checkpoint_dir else None),
            checkpoint_every=args.checkpoint_every, resume=args.resume,
            max_iter=args.maxiter, verbose=False,
        )
        res0 = optimize(fea, opt0)
        f0 = res0["c"]
        print(f"[baseline] f0 = {f0:.6e} | vol = {res0['vol']:.5f} | M_nd = {100*_grayness_mnd(res0['rho_bar']):.2f}%\n")

    cases = ["shell", "truss"] if args.case == "both" else [args.case]
    summary = {"f0": f0}
    for case in cases:
        print("=" * 60, f"\n[mbb:{case}] optimizer={args.optimizer}+SO(3)\n", "=" * 60, sep="")
        fea.reset_gpu_warmstart()
        opt = OptOptions(
            volfrac=args.volfrac, rho_min=0.3, rho_max=0.7,
            optimize_density=(case == "truss"),
            optimizer=args.optimizer, use_so3=True,
            init_orient_from_stress=not args.no_stress_seed,
            move_z=0.08, move_frac=0.05, move_angle=0.25, Emin=Emin,
            penal_steps=p_steps, penal_iters=p_iters,
            beta0=1.0, beta_growth=2.0, beta_period=beta_period, beta_max=25.0,
            angle_subiters=12, angle_period=25, angle_phase_iter=sum(p_iters),
            checkpoint_path=(os.path.join(args.checkpoint_dir, f"mbb_{case}{args.tag}.ckpt")
                             if args.checkpoint_dir else None),
            checkpoint_every=args.checkpoint_every, resume=args.resume,
            max_iter=args.maxiter, verbose=True, log_every=25,
        )
        res = optimize(fea, opt)
        f = res["c"]
        ratio = f / f0
        solid_mask = res["rho_bar"] >= 0.5
        fs_all = _frac_summary(res["Frac"])
        fs_sol = _frac_summary(res["Frac"], mask=solid_mask)
        mnd = _grayness_mnd(res["rho_bar"])
        print(f"\n[mbb:{case}] f={f:.6e} | f/f0={ratio:.4f} | meanV={float(np.mean(res['V'])):.5f} "
              f"| M_nd={100*mnd:.2f}% | solid(n={int(solid_mask.sum())}) {_format_frac_summary(fs_sol)}")
        summary[case] = dict(f=f, ratio=ratio, mean_V=float(np.mean(res["V"])),
                             grayness_mnd=mnd, solid_count=int(solid_mask.sum()),
                             frac_summary=fs_sol)

        label = f"{case}{args.tag}"
        npz_path = os.path.join(out_dir, f"mbb_{label}.npz")
        np.savez(
            npz_path,
            z=res["z"], Frac=res["Frac"], alpha=res["alpha"], beta=res["beta"],
            gamma=res["gamma"], rho_bar=res["rho_bar"], V=res["V"],
            c=f, f0=f0, ratio=ratio,
            history_c=np.array(res["history"]["c"]),
            history_vol=np.array(res["history"]["vol"]),
            history_g=np.array(res["history"]["g"]),
            history_change=np.array(res["history"]["change"]),
            history_beta=np.array(res["history"]["beta"]),
            history_penal=np.array(res["history"]["penal"]),
            frac_min=fs_all["min"], frac_max=fs_all["max"],
            frac_p10=fs_all["p10"], frac_p50=fs_all["p50"],
            frac_p90=fs_all["p90"], frac_hi065=fs_all["hi065"],
            frac_lo035=fs_all["lo035"],
            solid_frac_min=fs_sol["min"], solid_frac_max=fs_sol["max"],
            solid_frac_p10=fs_sol["p10"], solid_frac_p50=fs_sol["p50"],
            solid_frac_p90=fs_sol["p90"], solid_frac_hi065=fs_sol["hi065"],
            solid_frac_lo035=fs_sol["lo035"],
            solid_count=int(solid_mask.sum()),
            grayness_mnd=float(mnd),
            load_info=np.array(load_summary(F, nx, ny, nz), dtype=float),
            fixed_dof_count=int(fixed.size),
            symmetry=np.array(args.symmetry),
            problem=np.array("mbb"),
            load=np.array(args.load),
            nelx=nx, nely=ny, nelz=nz, volfrac=args.volfrac,
        )
        print(f"saved {npz_path}")
    return summary


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nelx", type=int, default=48, help="half-span elements (quarter mode -> full 2*nelx)")
    p.add_argument("--nely", type=int, default=8, help="half-width elements (quarter mode -> full 2*nely)")
    p.add_argument("--nelz", type=int, default=16, help="beam height elements")
    p.add_argument("--volfrac", type=float, default=0.08)
    p.add_argument("--rmin", type=float, default=0.0, help="filter radius (0=auto max(1.5, nelx/30))")
    p.add_argument("--maxiter", type=int, default=300)
    p.add_argument("--case", choices=["shell", "truss", "both"], default="both")
    p.add_argument("--symmetry", choices=["quarter", "half-x", "none"], default="quarter")
    p.add_argument("--load", choices=["line", "point"], default="line")
    p.add_argument("--optimizer", choices=["mma", "oc", "al", "si"], default="mma")
    p.add_argument("--spinodal-class", choices=["columnar", "isotropic", "lamellar", "cubic"],
                   default="columnar", help="single-class spinodal polynomial material")
    p.add_argument("--no-stress-seed", action="store_true")
    p.add_argument("--no-pardiso", action="store_true")
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--gpu-precond", choices=["block_jacobi", "jacobi"], default="block_jacobi")
    p.add_argument("--cg-tol", type=float, default=1e-8)
    p.add_argument("--checkpoint-dir", default=None)
    p.add_argument("--checkpoint-every", type=int, default=20)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--outdir", default=None)
    p.add_argument("--tag", default="")
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
