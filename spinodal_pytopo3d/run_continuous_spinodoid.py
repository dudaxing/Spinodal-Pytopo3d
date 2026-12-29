"""
CLI driver for data-driven continuous-angle spinodoid multiscale 3D topology
optimization (Kumar et al. 2020; Zheng, Kumar & Kochmann CMAME 2021).

Optimizes macro presence z, spinodoid density rho in [0.3, 0.7], continuous
wave-vector cone angles (theta1, theta2, theta3) in [0, 90]^3 deg (sum >= 30),
and gimbal-lock-free 3D local orientation U in SO(3) simultaneously via
Svanberg MMA + Riemannian SO(3).

Examples:
  py -3.13 -m spinodal_pytopo3d.run_continuous_spinodoid \
      --problem cantilever --nelx 36 --nely 8 --nelz 16 --volfrac 0.10 \
      --maxiter 180 --compare --tag _demo
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))

from spinodal_pytopo3d.continuous_fea import (
    DEFAULT_SURROGATE_PATH,
    ContinuousOptOptions,
    ContinuousSpinodoidFEA,
    anisotropy_index_from_CH,
    build_continuous_spinodoid_surface,
    export_continuous_slices,
    export_continuous_stl,
    morphology_breakdown,
    optimize_continuous,
    optimize_solid_baseline_mma,
)
from spinodal_pytopo3d.fast_filter import build_filter_fast
from spinodal_pytopo3d.render_spinodal import to_field_yxz
from spinodal_pytopo3d.run_cantilever import (
    RESULTS,
    _format_frac_summary,
    _frac_summary,
    _grayness_mnd,
    build_cantilever_supports,
    edge_load_force,
    node_id0,
    tip_load_force,
)
from spinodal_pytopo3d.run_mbb import build_mbb_force, build_mbb_supports


def build_bend_torsion_forces(nelx: int, nely: int, nelz: int, ndof: int) -> np.ndarray:
    """Two independent loadcases on a full-domain 3D clamped cantilever box beam:
      * Loadcase 0 (Vertical Bending): uniform downward (-z) load distributed
        across the free-end face x = nelx (normalized to sum = -1.0).
      * Loadcase 1 (Pure Torsion about x-axis): tangential shear force couple
        around the perimeter of the free-end face x = nelx (+z on y=0 edge,
        -z on y=nely edge, +y on z=nelz edge, -y on z=0 edge), producing pure
        torque with zero net force.
    """
    F = np.zeros((ndof, 2), dtype=np.float64)
    # Loadcase 0: distributed downward -z across free-end perimeter/face
    n_face = (nely + 1) * (nelz + 1)
    for iz in range(nelz + 1):
        for iy in range(nely + 1):
            nid = node_id0(nelx, iy, iz, nelx, nely, nelz)
            F[3 * nid + 2, 0] = -1.0 / n_face

    # Loadcase 1: pure torsion couple around the free-end perimeter
    cy, cz = 0.5 * nely, 0.5 * nelz
    for iz in range(nelz + 1):
        for iy in range(nely + 1):
            on_edge = (iy == 0) or (iy == nely) or (iz == 0) or (iz == nelz)
            if not on_edge:
                continue
            nid = node_id0(nelx, iy, iz, nelx, nely, nelz)
            dy, dz = iy - cy, iz - cz
            # Tangential vector (-dz, +dy) produces positive torque T_x = sum(dy*Fz - dz*Fy)
            F[3 * nid + 1, 1] = -dz
            F[3 * nid + 2, 1] = +dy
    # Normalize torsion force vector to unit L2 norm (balance_load_weights balances energy)
    norm_t = float(np.linalg.norm(F[:, 1]))
    if norm_t > 0:
        F[:, 1] /= norm_t
    return F

CLASS_THETAS = {
    "isotropic": (90.0, 90.0, 90.0),
    "cubic":     (30.0, 30.0, 30.0),
    "columnar":  (30.0, 30.0,  0.0),
    "lamellar":  ( 0.0, 30.0,  0.0),
}


def run(args):
    out_dir = args.outdir or RESULTS
    os.makedirs(out_dir, exist_ok=True)
    nx, ny, nz = args.nelx, args.nely, args.nelz
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)

    if args.problem == "cantilever":
        sym = args.symmetry or "half-y"
        load_kind = args.load
        F = (tip_load_force(nx, ny, nz, ndof, sym) if args.load == "tip"
             else edge_load_force(nx, ny, nz, ndof, sym))
        free, fixed = build_cantilever_supports(nx, ny, nz, ndof, sym)
        mirror_x0, mirror_y0 = False, (sym == "half-y")
    elif args.problem == "mbb":
        sym = args.symmetry or "quarter"
        load_mode = "point" if args.load == "tip" else "line"
        load_kind = load_mode
        F = build_mbb_force(nx, ny, nz, ndof, sym, load_mode)
        free, fixed = build_mbb_supports(nx, ny, nz, ndof, sym)
        mirror_x0 = sym in ("quarter", "half-x")
        mirror_y0 = (sym == "quarter")
    elif args.problem == "bend_torsion":
        sym = "none"
        load_kind = "bend_torsion"
        F = build_bend_torsion_forces(nx, ny, nz, ndof)
        free, fixed = build_cantilever_supports(nx, ny, nz, ndof, symmetry="none")
        mirror_x0, mirror_y0 = False, False
    else:
        raise ValueError(f"Unsupported problem: {args.problem}")

    passive_z = None
    passive_void = None
    passive_frac_value = None
    custom_weights = None
    if args.domain_config:
        from spinodal_pytopo3d.design_domain import load_domain_config
        dcfg = load_domain_config(args.domain_config, nelx=nx, nely=ny, nelz=nz)
        if dcfg["passive_void"].any():
            passive_void = dcfg["passive_void"]
            print(f"[domain] passive_void obstacle elements = {int(passive_void.sum())} "
                  f"({100.0 * passive_void.mean():.1f}%)", flush=True)
        if dcfg["passive_solid"].any():
            passive_z = dcfg["passive_solid"]
            passive_frac_value = dcfg["passive_frac_value"]
            print(f"[domain] passive_solid elements = {int(passive_z.sum())}", flush=True)
        if dcfg["has_custom_bc"]:
            F = dcfg["F"]
            free = dcfg["freedofs0"]
            custom_weights = dcfg["load_weights"]
            sym = "custom"
            load_kind = "custom"
            mirror_x0, mirror_y0 = False, False
            print(f"[domain] loaded custom supports/loads from {args.domain_config}", flush=True)

    if args.fig5:
        rmin = nx / 36.0
        p_steps = (1.0, 1.5, 2.0, 2.5, 3.0)
        n_cont = int(0.58 * args.maxiter)
        w_p = np.array([0.30, 0.22, 0.22, 0.13, 0.13])
        p_iters = tuple(max(8, int(round(n_cont * w))) for w in w_p)
        n_beta = max(30, args.maxiter - sum(p_iters))
        beta_period = args.beta_period if args.beta_period is not None else max(10, n_beta // 8)
        base_kw = dict(
            volfrac=args.volfrac, rho_min=0.3, rho_max=0.7,
            optimize_density=not args.fixed_density,
            filter_theta=not args.no_filter_theta,
            move_z=0.05, move_frac=0.05, move_theta_deg=args.move_theta,
            move_angle=0.25, Emin=1e-4,
            penal_steps=p_steps, penal_iters=p_iters,
            beta0=1.0, beta_add=0.0, beta_growth=1.65, beta_period=beta_period, beta_max=args.beta_max,
            angle_subiters=args.angle_subiters if args.angle_subiters is not None else 20,
            angle_period=25, angle_phase_iter=sum(p_iters),
            angle_late_subiters=args.angle_late_subiters, angle_late_scale=args.angle_late_scale,
            orient_reg=args.orient_reg, orient_momentum=args.orient_momentum,
            passive_z=passive_z, passive_void=passive_void, passive_frac_value=passive_frac_value,
            max_stress=args.max_stress, stress_pnorm=args.stress_pnorm, stress_relax_q=args.stress_q,
            max_iter=args.maxiter, verbose=True, log_every=20,
        )
    else:
        rmin = args.rmin if args.rmin > 0 else max(1.5, nx / 24.0)
        p_steps = (1.0, 1.5, 2.0, 2.5, 3.0)
        n_cont = int(0.55 * args.maxiter)
        w_p = np.array([0.28, 0.22, 0.22, 0.14, 0.14])
        p_iters = tuple(max(5, int(round(n_cont * w))) for w in w_p)
        n_beta = max(20, args.maxiter - sum(p_iters))
        beta_period = args.beta_period if args.beta_period is not None else max(8, n_beta // 5)
        base_kw = dict(
            volfrac=args.volfrac, rho_min=0.3, rho_max=0.7,
            optimize_density=not args.fixed_density,
            filter_theta=not args.no_filter_theta,
            move_z=0.08, move_frac=0.05, move_theta_deg=args.move_theta,
            move_angle=0.25, Emin=1e-4,
            penal_steps=p_steps, penal_iters=p_iters,
            beta0=1.0, beta_growth=2.0, beta_period=beta_period, beta_max=args.beta_max,
            angle_subiters=args.angle_subiters if args.angle_subiters is not None else 10,
            angle_period=25, angle_phase_iter=sum(p_iters),
            angle_late_subiters=args.angle_late_subiters, angle_late_scale=args.angle_late_scale,
            orient_reg=args.orient_reg, orient_momentum=args.orient_momentum,
            passive_z=passive_z, passive_void=passive_void, passive_frac_value=passive_frac_value,
            max_stress=args.max_stress, stress_pnorm=args.stress_pnorm, stress_relax_q=args.stress_q,
            max_iter=args.maxiter, verbose=True, log_every=20,
        )

    H, Hs = build_filter_fast(nx, ny, nz, rmin, mirror_y0=mirror_y0, mirror_x0=mirror_x0)
    fea_kwargs = dict(
        use_pardiso=not args.no_pardiso,
        use_gpu=args.use_gpu,
        cg_tol=args.cg_tol,
        gpu_precond=args.gpu_precond,
        load_weights=custom_weights,
    )
    if args.surrogate7d:
        from spinodal_pytopo3d.continuous_fea7d import ContinuousSpinodoidFEA7D
        from spinodal_pytopo3d.surrogate7d import DEFAULT_SURROGATE7D_PATH
        s7_path = DEFAULT_SURROGATE7D_PATH if args.surrogate7d == "default" else args.surrogate7d
        fea = ContinuousSpinodoidFEA7D(nx, ny, nz, F, free, H, Hs, surrogate7d=s7_path, **fea_kwargs)
        if args.lcb_kappa is not None and hasattr(fea.surrogate7d, "lcb_kappa"):
            fea.surrogate7d.lcb_kappa = float(args.lcb_kappa)
        print(f"[cont] material model: 7D rotated-RVE surrogate ({s7_path})", flush=True)
    else:
        fea = ContinuousSpinodoidFEA(
            nx, ny, nz, F, free, H, Hs,
            surrogate=args.surrogate or DEFAULT_SURROGATE_PATH,
            **fea_kwargs,
        )
    material_model = "7d" if args.surrogate7d else "4d"
    if fea.n_lc > 1 and custom_weights is None:
        from spinodal_pytopo3d.spinodal_fea import SpinodalParams
        z_bal = np.full(fea.nele, min(args.volfrac, 1.0))
        w_bal = fea.balance_load_weights(z_bal, SpinodalParams(penal=1.0, beta=1.0, eta=0.5, Emin=1e-4))
        print(f"[multi-lc] balanced {fea.n_lc} loadcases (50/50 initial strain energy), weights={w_bal}",
              flush=True)
    elif fea.n_lc > 1:
        print(f"[multi-lc] using custom domain load weights={fea.load_weights}", flush=True)
    print(f"[cont] problem={args.problem} ({nx}x{ny}x{nz}, sym={sym}, n_lc={fea.n_lc}, fig5={args.fig5}), "
          f"vol={args.volfrac}, rmin={rmin:.2f}, solver={fea.solver_name}", flush=True)

    if args.no_baseline:
        f0 = float("nan")
    else:
        t0 = time.perf_counter()
        print("=" * 64, "\n[baseline] Solid-isotropic SIMP (rho=1, E=1, MMA)\n", "=" * 64, sep="")
        fea.reset_gpu_warmstart()
        res0 = optimize_solid_baseline_mma(fea, ContinuousOptOptions(**base_kw))
        f0 = res0["c"]
        print(f"[baseline] f0={f0:.6e} | vol={res0['vol']:.5f} | "
              f"M_nd={100*_grayness_mnd(res0['rho_bar']):.2f}% ({time.perf_counter()-t0:.1f}s)\n")

    if args.compare:
        modes = ["isotropic", "columnar", "lamellar", "continuous"]
    else:
        modes = [args.mode]

    summary = {"f0": f0}
    for mode in modes:
        t0 = time.perf_counter()
        print("=" * 64, f"\n[run] mode = {mode}\n", "=" * 64, sep="")
        fea.reset_gpu_warmstart()
        ckpt_path = (os.path.join(args.checkpoint_dir, f"{args.problem}_{mode}{args.tag}.ckpt")
                     if args.checkpoint_dir else None)
        if mode == "continuous":
            opt = ContinuousOptOptions(
                **base_kw, optimize_thetas=True, init_thetas=(45.0, 45.0, 45.0),
                checkpoint_path=ckpt_path, checkpoint_every=args.checkpoint_every,
                resume=args.resume,
            )
        else:
            opt = ContinuousOptOptions(
                **base_kw, optimize_thetas=False, init_thetas=CLASS_THETAS[mode],
                checkpoint_path=ckpt_path, checkpoint_every=args.checkpoint_every,
                resume=args.resume,
            )
        res = optimize_continuous(fea, opt)
        f = res["c"]
        ratio = f / f0
        solid = res["rho_bar"] >= 0.5
        fs_sol = _frac_summary(res["Frac"], mask=solid)
        mnd = _grayness_mnd(res["rho_bar"])
        mb = morphology_breakdown(res["theta1"], res["theta2"], res["theta3"], mask=solid)
        aniso = (
            float(np.mean(anisotropy_index_from_CH(
                res["CH"][solid],
                U_rot=res["U_rot"][solid] if material_model == "7d" else None,
            )))
            if np.any(solid) else 1.0
        )

        print(f"\n[{mode}] f={f:.6e} | f/f0={ratio:.4f} | vol={res['vol']:.5f} | "
              f"M_nd={100*mnd:.2f}% | Emax/Emin={aniso:.2f} | ({time.perf_counter()-t0:.1f}s)")
        print(f"[{mode}] Frac(solid, n={int(solid.sum())}): {_format_frac_summary(fs_sol)}")
        print(f"[{mode}] Morphology mix: Lam={100*mb['lamellar']:.1f}%, Col={100*mb['columnar']:.1f}%, "
              f"Cub/Hyb={100*mb['cubic_hybrid']:.1f}%, Iso={100*mb['isotropic']:.1f}%\n")

        summary[mode] = dict(f=f, ratio=ratio, vol=res["vol"], mnd=mnd, aniso=aniso,
                             morphology=mb, frac_summary=fs_sol)

        npz_path = os.path.join(out_dir, f"{args.problem}_{mode}{args.tag}.npz")
        h = res["history"]
        np.savez(
            npz_path,
            z=res["z"], Frac=res["Frac"],
            theta1=res["theta1"], theta2=res["theta2"], theta3=res["theta3"],
            theta1_raw=res["theta1_raw"], theta2_raw=res["theta2_raw"], theta3_raw=res["theta3_raw"],
            alpha=res["alpha"], beta=res["beta"], gamma=res["gamma"],
            rho_bar=res["rho_bar"], V=res["V"],
            c=f, c_per_lc=res["c_per_lc"], load_weights=fea.load_weights, f0=f0, ratio=ratio,
            history_c=np.array(h["c"]),
            history_vol=np.array(h["vol"]),
            history_g=np.array(h["g"]),
            history_beta=np.array(h["beta"]),
            history_penal=np.array(h["penal"]),
            history_lamellar=np.array(h["frac_lamellar"]),
            history_columnar=np.array(h["frac_columnar"]),
            history_cubic=np.array(h["frac_cubic"]),
            history_isotropic=np.array(h["frac_isotropic"]),
            history_aniso=np.array(h["mean_aniso"]),
            history_t1=np.array(h["mean_t1"]),
            history_t2=np.array(h["mean_t2"]),
            history_t3=np.array(h["mean_t3"]),
            history_sigma_pn=np.array(h.get("sigma_pn", []), dtype=float),
            history_sigma_max=np.array(h.get("sigma_max", []), dtype=float),
            grayness_mnd=float(mnd),
            solid_count=int(solid.sum()),
            has_passive_void=bool(passive_void is not None and passive_void.any()),
            passive_void=(
                np.asarray(passive_void, dtype=bool)
                if passive_void is not None else np.zeros(fea.nele, dtype=bool)
            ),
            filter_theta=bool(opt.filter_theta),
            symmetry=np.array(sym),
            problem=np.array(args.problem),
            load=np.array(load_kind),
            material_model=np.array(material_model),
            mode=np.array(mode),
            nelx=nx, nely=ny, nelz=nz, volfrac=args.volfrac,
        )
        print(f"Saved {npz_path}")

        if (args.save_stl or args.slice_dir) and mode == "continuous":
            fields = {
                k: to_field_yxz(res[k], nx, ny, nz)
                for k in ("rho_bar", "Frac", "theta1", "theta2", "theta3", "alpha", "beta", "gamma")
            }
            verts, faces, _, mstats, (comb, _, _, _) = build_continuous_spinodoid_surface(
                fields, spc=args.spc, m=args.m_wave, n_waves=192, seed=42,
                mirror_y=mirror_y0, mirror_x=mirror_x0, declutter=True, return_volume=True,
                use_gpu=args.use_gpu,
            )
            if args.save_stl:
                stl_path = os.path.join(out_dir, f"{args.problem}_{mode}{args.tag}.stl")
                stl_info = export_continuous_stl(verts, faces, stl_path, cell_size_mm=args.cell_mm)
                print(f"[stl] {stl_info}")
            if args.slice_dir:
                sl_info = export_continuous_slices(comb, args.slice_dir, z_stride=args.slice_stride)
                print(f"[slices] {sl_info}")

    print("\n" + "=" * 64, "\nCOMPARISON SUMMARY\n", "=" * 64, sep="")
    print(f"Solid-isotropic SIMP f0 = {f0:.6e}")
    for mode in modes:
        s = summary[mode]
        mb = s["morphology"]
        print(f"  {mode:12s}: f={s['f']:.6e} | f/f0={s['ratio']:.4f} | vol={s['vol']:.5f} "
              f"| M_nd={100*s['mnd']:.2f}% | Lam={100*mb['lamellar']:4.1f}% "
              f"Col={100*mb['columnar']:4.1f}% Cub={100*mb['cubic_hybrid']:4.1f}% Iso={100*mb['isotropic']:4.1f}%")
    return summary


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--problem", choices=["cantilever", "mbb", "bend_torsion"], default="cantilever")
    p.add_argument("--nelx", type=int, default=32)
    p.add_argument("--nely", type=int, default=8)
    p.add_argument("--nelz", type=int, default=16)
    p.add_argument("--volfrac", type=float, default=0.10)
    p.add_argument("--rmin", type=float, default=0.0)
    p.add_argument("--maxiter", type=int, default=160)
    p.add_argument("--load", choices=["tip", "edge"], default="tip")
    p.add_argument("--symmetry", default=None)
    p.add_argument("--mode", choices=["continuous", "columnar", "lamellar", "cubic", "isotropic"],
                   default="continuous")
    p.add_argument("--compare", action="store_true",
                   help="run isotropic, columnar, lamellar, and continuous side-by-side")
    p.add_argument("--move-theta", type=float, default=8.0, help="deg/iter move limit for theta_k")
    p.add_argument("--fixed-density", action="store_true", help="pin Frac=rho_min (shell mode)")
    p.add_argument("--fig5", action="store_true",
                   help="Adv.Mater.2022 Fig.5 setup (rmin=nelx/36, proportional p=[1..3] continuation, multiplicative beta->25)")
    p.add_argument("--no-filter-theta", action="store_true")
    p.add_argument("--surrogate", default=None)
    p.add_argument("--surrogate7d", nargs="?", const="default", default=None,
                   help="use the 7D rotated-RVE surrogate C(rho, theta, U) instead of 4D + analytic "
                        "rotation (optional path; default materials/spinodoid_surrogate7d.npz)")
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--no-pardiso", action="store_true")
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--gpu-precond", choices=["block_jacobi", "jacobi"], default="block_jacobi")
    p.add_argument("--cg-tol", type=float, default=1e-8, help="GPU CG relative residual tolerance")
    p.add_argument("--checkpoint-dir", default=None, help="directory for periodic checkpoints")
    p.add_argument("--checkpoint-every", type=int, default=20, help="iterations between checkpoint saves")
    p.add_argument("--resume", action="store_true", help="resume from existing checkpoints in --checkpoint-dir")
    p.add_argument("--angle-subiters", type=int, default=None, help="override periodic SO(3) sub-iterations")
    p.add_argument("--angle-late-subiters", type=int, default=0,
                   help="gentle SO(3) refinement sub-iterations during the beta ramp")
    p.add_argument("--angle-late-scale", type=float, default=0.35,
                   help="step-size multiplier for late-stage SO(3) refinement")
    p.add_argument("--lcb-kappa", type=float, default=None,
                   help="override conservative LCB uncertainty multiplier on 7D ensemble surrogate")
    p.add_argument("--beta-max", type=float, default=25.0, help="maximum Heaviside projection beta")
    p.add_argument("--beta-period", type=int, default=None, help="override iterations between beta increases")
    p.add_argument("--orient-reg", type=float, default=0.0,
                   help="nematic SO(3) spatial orientation smoothness regularization weight (0=off)")
    p.add_argument("--orient-momentum", type=float, default=0.0,
                   help="Riemannian heavy-ball momentum for SO(3) updates in [0, 0.95)")
    p.add_argument("--domain-config", default=None,
                   help="JSON general-domain config (passive_void obstacles, passive_solid, custom BCs)")
    p.add_argument("--max-stress", type=float, default=None,
                   help="enable 2nd MMA inequality constraint on p-norm relaxed Von Mises stress")
    p.add_argument("--stress-pnorm", type=float, default=8.0, help="p-norm exponent for stress aggregation")
    p.add_argument("--stress-q", type=float, default=0.5, help="qp stress relaxation exponent")
    p.add_argument("--save-stl", action="store_true", help="export printable binary STL of continuous design")
    p.add_argument("--slice-dir", default=None, help="directory to write 1-bit PNG print slices")
    p.add_argument("--spc", type=int, default=5, help="samples per coarse cell for STL/slice embedding")
    p.add_argument("--m-wave", type=float, default=1.15, help="spinodoid wave frequency per coarse cell")
    p.add_argument("--cell-mm", type=float, default=2.0, help="physical mm per macro element in STL")
    p.add_argument("--slice-stride", type=int, default=2, help="z-voxel stride between exported print slices")
    p.add_argument("--outdir", default=None)
    p.add_argument("--tag", default="")
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
