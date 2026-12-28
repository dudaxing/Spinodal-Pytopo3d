"""
Reproduce the spinodal cantilever of Senhora, Sanders & Paulino (Adv. Mater. 2022),
Fig. 5, on the PyTopo3D backbone (single columnar class, CPU).

Pipeline:
  1. standard solid-isotropic SIMP baseline  -> compliance f0  (via PyTopo3D top3d)
  2. spinodal compliance minimization        -> compliance f
        * "shell": spinodal density fixed at rho_min (=0.3)
        * "truss": spinodal density free in [0.3, 0.7]
  3. report f/f0  (paper: truss < 1 beats solid; shell > 1)

Run from project root, e.g.:
  python -m spinodal_pytopo3d.run_cantilever --nelx 32 --nely 16 --nelz 16 \
         --volfrac 0.05 --rmin 1.5 --maxiter 300 --case both
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PyTopo3D-main"))
from pytopo3d.utils.assembly import build_force_vector, build_supports  # noqa: E402

# vectorized drop-in for pytopo3d.utils.filter.build_filter (same H/Hs, gated
# by _filter_check); the upstream Python-loop builder needs >15 GB at the
# paper's 324k-element mesh with R=5 elements.
from spinodal_pytopo3d.fast_filter import build_filter_fast as build_filter
from spinodal_pytopo3d.spinodal_fea import SpinodalFEA
from spinodal_pytopo3d.simp_baseline import simp_topopt
from spinodal_pytopo3d.optimizer import OptOptions, optimize

RESULTS = os.path.join(os.path.dirname(__file__), "results")


def node_id0(ix, iy, iz, nelx, nely, nelz):
    """0-based node id for PyTopo3D's Fortran-order node numbering."""
    if not (0 <= ix <= nelx and 0 <= iy <= nely and 0 <= iz <= nelz):
        raise ValueError(f"node ({ix}, {iy}, {iz}) outside grid {nelx}x{nely}x{nelz}")
    return iy + ix * (nely + 1) + iz * (nelx + 1) * (nely + 1)


def tip_load_force(nelx, nely, nelz, ndof, symmetry="none"):
    """Concentrated -x3 nodal load at the center of the free-end face.

    In `half-y` symmetry mode, the load node lies on the y=0 symmetry plane so
    the half-domain carries half the total load (-0.5), matching full-domain
    displacement identically (and giving c_half = 0.5 * c_full).
    """
    F = np.zeros(ndof)
    ix = nelx
    iy = 0 if symmetry == "half-y" else nely // 2
    iz = nelz // 2
    nid = node_id0(ix, iy, iz, nelx, nely, nelz)
    F[3 * nid + 2] = -0.5 if symmetry == "half-y" else -1.0
    return F


def edge_load_force(nelx, nely, nelz, ndof, symmetry="none"):
    """Distributed -x3 load along the free-end lower edge (x=nelx, z=0).

    In `half-y` mode, the node on the symmetry plane (iy=0) receives half
    nodal weight (-0.5) so the half-domain load matches the symmetric full edge.
    """
    F = build_force_vector(nelx, nely, nelz, ndof)
    if symmetry == "half-y":
        nid0 = node_id0(nelx, 0, 0, nelx, nely, nelz)
        F[3 * nid0 + 2] *= 0.5
    return F


def load_summary(F, nelx, nely, nelz):
    """Return loaded nodal coordinates and force components for diagnostics."""
    out = []
    for dof in np.flatnonzero(np.abs(F) > 0):
        nid, comp = divmod(int(dof), 3)
        plane = (nelx + 1) * (nely + 1)
        iz = nid // plane
        rem = nid - iz * plane
        ix = rem // (nely + 1)
        iy = rem - ix * (nely + 1)
        out.append((ix, iy, iz, comp, float(F[dof])))
    return out


def make_load_pad_mask(nelx, nely, nelz, radius, symmetry="none"):
    """Element mask for a small passive pad around the free-end center load node."""
    mask = np.zeros(nelx * nely * nelz, dtype=bool)
    if radius <= 0:
        return mask
    cx = float(nelx)
    cy = 0.0 if symmetry == "half-y" else float(nely) / 2.0
    cz = float(nelz) / 2.0
    r2 = float(radius) ** 2
    for elz in range(nelz):
        for elx in range(nelx):
            for ely in range(nely):
                x, y, z = elx + 0.5, ely + 0.5, elz + 0.5
                if (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= r2:
                    mask[ely + elx * nely + elz * nelx * nely] = True
    return mask


def build_cantilever_supports(nelx, nely, nelz, ndof, symmetry="none"):
    """Left-face clamp plus optional half-domain symmetry constraints.

    `half-y` represents the paper's half-width computational domain. The
    symmetry plane is y=0, parallel to x1-x3, so only the normal displacement
    component u_y is fixed there. The left face remains fully clamped.
    """
    freedofs0, fixeddof0 = build_supports(nelx, nely, nelz, ndof)
    if symmetry == "none":
        return freedofs0, fixeddof0
    if symmetry != "half-y":
        raise ValueError(f"unsupported symmetry mode: {symmetry}")

    sym_nodes = []
    for iz in range(nelz + 1):
        for ix in range(nelx + 1):
            sym_nodes.append(node_id0(ix, 0, iz, nelx, nely, nelz))
    sym_dofs = 3 * np.asarray(sym_nodes, dtype=int) + 1
    fixeddof0 = np.unique(np.concatenate([fixeddof0, sym_dofs]))
    all_dofs0 = np.arange(ndof)
    freedofs0 = all_dofs0[~np.isin(all_dofs0, fixeddof0, assume_unique=True)]
    return freedofs0, fixeddof0


def run(args):
    os.makedirs(RESULTS, exist_ok=True)
    nelx, nely, nelz = args.nelx, args.nely, args.nelz
    ndof = 3 * (nelx + 1) * (nely + 1) * (nelz + 1)

    rmin, Emin = args.rmin, 1e-9
    if args.fig5:
        args.load = "tip"
        rmin = nelx / 36.0            # R=0.4cm on a 14.4cm (=nelx el) beam
        Emin = 1e-4
        print(f"[fig5] faithful: 3:1:1 domain, tip load, rmin={rmin:.2f} (R=0.4cm), Ersatz={Emin}")
    opt_mode = "si" if (args.si_schedule and args.optimizer == "al") else args.optimizer
    si = (opt_mode == "si")
    use_so3 = bool(args.so3 or opt_mode in ("oc", "mma"))
    beta0 = 0.1 if si else 1.0
    cont_tol = 0.02 if si else 0.0
    if opt_mode == "mma":
        print("[opt] Svanberg MMA (general multi-constraint convex approx) + gimbal-lock-free SO(3)")
    elif opt_mode == "oc":
        print("[opt] coupled OC (exact volume bisection) + gimbal-lock-free SO(3) orientation")
    elif si:
        print("[si] SI-exact schedule (Eq. S11/S12): mu*=1.25 every 5 iters, "
              "tau=0.99^k decay, xi0=0.1, continuation tol=0.02")
    if use_so3 and opt_mode not in ("oc", "mma"):
        print("[orient] gimbal-lock-free SO(3) exponential-map updates enabled")
    if args.symmetry == "half-y":
        print("[symmetry] half-y: solve half-width domain with u_y=0 on the x1-x3 center plane")

    sym = args.symmetry
    load_kind = args.load
    F = (tip_load_force(nelx, nely, nelz, ndof, sym) if args.load == "tip"
         else edge_load_force(nelx, nely, nelz, ndof, sym))
    freedofs0, fixeddof0 = build_cantilever_supports(nelx, nely, nelz, ndof, sym)
    passive_z = make_load_pad_mask(nelx, nely, nelz, args.load_pad_radius, sym)
    passive_void = None
    passive_frac_value = args.load_pad_frac if passive_z.any() else None
    if args.domain_config:
        from spinodal_pytopo3d.design_domain import load_domain_config
        dcfg = load_domain_config(args.domain_config, nelx=nelx, nely=nely, nelz=nelz)
        if dcfg["passive_void"].any():
            passive_void = dcfg["passive_void"]
            passive_z = passive_z & ~passive_void
            print(f"[domain] passive_void obstacle elements = {int(passive_void.sum())} "
                  f"({100.0 * passive_void.mean():.1f}%)")
        if dcfg["passive_solid"].any():
            passive_z = passive_z | dcfg["passive_solid"]
            if passive_void is not None:
                passive_z = passive_z & ~passive_void
            if dcfg["passive_frac_value"] is not None:
                passive_frac_value = float(dcfg["passive_frac_value"])
            elif passive_frac_value is None:
                passive_frac_value = args.load_pad_frac
            print(f"[domain] passive_solid elements = {int(passive_z.sum())}")
        if dcfg["has_custom_bc"]:
            F_cfg = dcfg["F"]
            if F_cfg.ndim == 2 and F_cfg.shape[1] > 1:
                raise ValueError(
                    f"run_cantilever.py supports single-loadcase problems only "
                    f"(got {F_cfg.shape[1]} loadcases in {args.domain_config}); "
                    f"use run_continuous_spinodoid.py --domain-config instead."
                )
            F = F_cfg if F_cfg.ndim == 1 else F_cfg[:, 0]
            freedofs0 = dcfg["freedofs0"]
            fixed_mask = np.ones(ndof, dtype=bool)
            fixed_mask[freedofs0] = False
            fixeddof0 = np.flatnonzero(fixed_mask)
            sym = "custom"
            load_kind = "custom"
            print(f"[domain] loaded custom supports/loads from {args.domain_config}")
    load_info = load_summary(F, nelx, nely, nelz)
    print(f"[load] nonzero nodal loads: {load_info}")
    print(f"[support] fixed DOFs: {fixeddof0.size}")
    if passive_z.any():
        pad_vol = passive_z.sum() * (passive_frac_value or 1.0) / (nelx * nely * nelz)
        print(f"[load-pad] passive elements={int(passive_z.sum())}, radius={args.load_pad_radius:g}, "
              f"Frac={passive_frac_value}, minimum volume contribution={pad_vol:.5f}")
    mirror_filter = (sym == "half-y")
    H, Hs = build_filter(nelx, nely, nelz, rmin, mirror_y0=mirror_filter)
    if mirror_filter:
        print("[filter] y=0 mirror-symmetric density filter enabled for half-y domain")

    fea = SpinodalFEA(nelx, nely, nelz, F, freedofs0, H, Hs,
                      spinodal_class=args.spinodal_class, use_pardiso=not args.no_pardiso,
                      use_gpu=args.use_gpu, cg_tol=args.cg_tol, gpu_precond=args.gpu_precond)
    print(f"[solver] {fea.solver_name} | class={args.spinodal_class}")

    if args.fig5 and opt_mode in ("mma", "oc"):
        # MMA/OC converge each p-stage much faster than legacy AL; allocate ~58%
        # of iterations to p-continuation [1, 1.5, 2, 2.5, 3] and ~42% to
        # multiplicative beta -> 25 so BOTH f0 and spinodal reach crisp M_nd < 1%.
        n_cont = int(0.58 * args.maxiter)
        w_p = np.array([0.30, 0.22, 0.22, 0.13, 0.13])
        fig5_p_iters = tuple(max(8, int(round(n_cont * w))) for w in w_p)
        n_beta = max(30, args.maxiter - sum(fig5_p_iters))
        fig5_beta_add = 0.0
        fig5_beta_growth = 1.65
        fig5_beta_period = max(10, n_beta // 8)
        fig5_ang_end = sum(fig5_p_iters)
    else:
        fig5_p_iters = (150, 100, 100, 50, 50)
        fig5_beta_add = 0.5
        fig5_beta_growth = 1.25
        fig5_beta_period = 15
        fig5_ang_end = 150

    # ---- baseline f0 (skippable) ----
    if args.no_baseline:
        f0 = float("nan")
        print("[baseline] skipped (--no-baseline); f/f0 will be NaN")
    elif args.fig5:
        # CONSISTENT baseline: solid isotropic via the SAME optimizer. Columnar Dᴴ at
        # rho=1 is the isotropic solid base, so f0 and the spinodal c share identical
        # continuation/convergence -> fair f/f0 (basic-OC simp_topopt under-converges).
        print("=" * 60, "\n[baseline] solid-isotropic via spinodal optimizer (rho=1)\n", "=" * 60, sep="")
        fea.reset_gpu_warmstart()
        opt0 = OptOptions(
            volfrac=args.volfrac, rho_min=1.0, rho_max=1.0, optimize_density=False,
            move_z=0.05, move_frac=0.0, move_angle=0.0, Emin=Emin, angle_subiters=0,
            penal_steps=(1.0, 1.5, 2.0, 2.5, 3.0), penal_iters=fig5_p_iters,
            beta0=beta0, beta_add=fig5_beta_add, beta_growth=fig5_beta_growth,
            beta_period=fig5_beta_period, beta_max=25.0,
            optimizer=opt_mode, use_so3=False,
            si_schedule=si, scale_dg=not args.no_scale_dg, cont_tol=cont_tol,
            passive_z=passive_z, passive_void=passive_void,
            passive_frac_value=1.0 if passive_z.any() else None,
            checkpoint_path=(os.path.join(args.checkpoint_dir, f"cantilever_baseline{args.tag}.ckpt")
                             if args.checkpoint_dir else None),
            checkpoint_every=args.checkpoint_every, resume=args.resume,
            max_iter=args.maxiter, verbose=False,
        )
        res0 = optimize(fea, opt0)
        f0 = res0["c"]
        print(f"\n[baseline] f0 = {f0:.6e} | vol = {res0['vol']:.5f} | "
              f"M_nd = {100*_grayness_mnd(res0['rho_bar']):.2f}%\n")
    else:
        print("=" * 60, "\n[baseline] standard solid-isotropic SIMP\n", "=" * 60, sep="")
        fea.reset_gpu_warmstart()
        xPhys0, f0 = simp_topopt(nelx, nely, nelz, args.volfrac, args.penal, H, Hs,
                                 F, freedofs0, maxiter=max(args.maxiter, 300),
                                 use_pardiso=not args.no_pardiso,
                                 use_gpu=args.use_gpu, cg_tol=args.cg_tol,
                                 passive_z=passive_z, passive_void=passive_void,
                                 Emin=Emin, gpu_fea=(fea if args.use_gpu else None))
        fea.reset_gpu_warmstart()
        print(f"\n[baseline] f0 = {f0:.6e}\n")

    cases = ["shell", "truss"] if args.case == "both" else [args.case]
    summary = {"f0": f0}
    for case in cases:
        print("=" * 60, f"\n[spinodal] case = {case}\n", "=" * 60, sep="")
        fea.reset_gpu_warmstart()
        ckpt_path = (os.path.join(args.checkpoint_dir, f"cantilever_{case}{args.tag}.ckpt")
                     if args.checkpoint_dir else None)
        if args.fig5:
            opt = OptOptions(
                volfrac=args.volfrac, rho_min=0.3, rho_max=0.7,
                optimize_density=(case == "truss"),
                move_z=0.05, move_frac=0.05, move_angle=0.25, Emin=Emin,
                penal_steps=(1.0, 1.5, 2.0, 2.5, 3.0), penal_iters=fig5_p_iters,
                beta0=beta0, beta_add=fig5_beta_add, beta_growth=fig5_beta_growth,
                beta_period=fig5_beta_period, beta_max=25.0,
                optimizer=opt_mode, use_so3=use_so3,
                si_schedule=si, scale_dg=not args.no_scale_dg, cont_tol=cont_tol,
                angle_subiters=(args.angle_subiters if args.angle_subiters is not None
                                else (20 if opt_mode in ("mma", "oc") else 30)),
                angle_period=25, angle_phase_iter=fig5_ang_end,
                orient_reg=args.orient_reg, orient_momentum=args.orient_momentum,
                init_orient_from_stress=args.init_orient_from_stress,
                passive_z=passive_z, passive_void=passive_void, passive_frac_value=passive_frac_value,
                checkpoint_path=ckpt_path, checkpoint_every=args.checkpoint_every,
                resume=args.resume,
                max_iter=args.maxiter,
            )
        else:
            opt = OptOptions(
                volfrac=args.volfrac, penal=args.penal,
                rho_min=0.3, rho_max=0.7,
                optimize_density=(case == "truss"),
                optimizer=opt_mode, use_so3=use_so3,
                orient_reg=args.orient_reg, orient_momentum=args.orient_momentum,
                beta0=beta0, si_schedule=si, scale_dg=not args.no_scale_dg,
                init_orient_from_stress=args.init_orient_from_stress,
                passive_z=passive_z, passive_void=passive_void, passive_frac_value=passive_frac_value,
                checkpoint_path=ckpt_path, checkpoint_every=args.checkpoint_every,
                resume=args.resume,
                max_iter=args.maxiter,
                beta_start_iter=min(150, args.maxiter // 3),
            )
        res = optimize(fea, opt)
        f = res["c"]
        ratio = f / f0
        verdict = "beats solid (f/f0<1)" if ratio < 1 else "porous trade-off (f/f0>1)"
        solid_mask = res["rho_bar"] >= 0.5
        frac_summary_all = _frac_summary(res["Frac"])
        frac_summary_solid = _frac_summary(res["Frac"], mask=solid_mask)
        mnd = _grayness_mnd(res["rho_bar"])
        print(f"\n[spinodal:{case}] f = {f:.6e} | f/f0 = {ratio:.4f} | "
              f"meanV = {float(np.mean(res['V'])):.4f} | M_nd = {100*mnd:.1f}%  -> {verdict}")
        print(f"[spinodal:{case}] Frac (solid, n={int(solid_mask.sum())}): "
              f"{_format_frac_summary(frac_summary_solid)}")
        print(f"[spinodal:{case}] Frac (all elements): "
              f"{_format_frac_summary(frac_summary_all)}")
        summary[case] = {"f": f, "ratio": ratio,
                         "mean_V": float(np.mean(res["V"])),
                         "grayness_mnd": mnd,
                         "solid_count": int(solid_mask.sum()),
                         "frac_summary": frac_summary_solid,
                         "frac_summary_all": frac_summary_all}

        label = f"{case}{args.tag}"
        np.savez(
            os.path.join(RESULTS, f"cantilever_{label}.npz"),
            z=res["z"], Frac=res["Frac"], alpha=res["alpha"], beta=res["beta"],
            gamma=res["gamma"], rho_bar=res["rho_bar"], V=res["V"],
            c=f, f0=f0, ratio=ratio,
            history_c=np.array(res["history"]["c"]),
            history_vol=np.array(res["history"]["vol"]),
            history_g=np.array(res["history"]["g"]),
            history_change=np.array(res["history"]["change"]),
            history_beta=np.array(res["history"]["beta"]),
            history_penal=np.array(res["history"]["penal"]),
            # legacy all-element keys preserved for backward compatibility
            frac_min=frac_summary_all["min"], frac_max=frac_summary_all["max"],
            frac_p10=frac_summary_all["p10"], frac_p50=frac_summary_all["p50"],
            frac_p90=frac_summary_all["p90"], frac_hi065=frac_summary_all["hi065"],
            frac_lo035=frac_summary_all["lo035"],
            # solid-masked (rho_bar >= 0.5) physical Frac statistics + grayness
            solid_frac_min=frac_summary_solid["min"], solid_frac_max=frac_summary_solid["max"],
            solid_frac_p10=frac_summary_solid["p10"], solid_frac_p50=frac_summary_solid["p50"],
            solid_frac_p90=frac_summary_solid["p90"], solid_frac_hi065=frac_summary_solid["hi065"],
            solid_frac_lo035=frac_summary_solid["lo035"],
            solid_count=int(solid_mask.sum()),
            grayness_mnd=float(mnd),
            load_info=np.array(load_info, dtype=float),
            fixed_dof_count=int(fixeddof0.size),
            passive_z=passive_z.astype(np.uint8),
            passive_void=(passive_void.astype(np.uint8) if passive_void is not None
                          else np.zeros(nelx * nely * nelz, dtype=np.uint8)),
            has_passive_void=bool(passive_void is not None and passive_void.any()),
            load_pad_radius=float(args.load_pad_radius),
            load_pad_frac=float(passive_frac_value) if passive_frac_value is not None else np.nan,
            symmetry=np.array(sym),
            problem=np.array("cantilever"),
            load=np.array(load_kind),
            nelx=nelx, nely=nely, nelz=nelz, volfrac=args.volfrac,
        )
        _save_plots(res, label, f0)
        npz = os.path.join(RESULTS, f"cantilever_{label}.npz")
        try:
            from spinodal_pytopo3d.visualize import visualize
            visualize(npz, quiver_stride=max(1, (nelx * nely * nelz) // 1500))
        except Exception as exc:  # visualization is best-effort
            print(f"[viz] skipped ({exc})")
        if args.stl or args.vtk:
            from spinodal_pytopo3d import export as _ex
            if args.stl:
                try:
                    _ex.export_stl(npz)
                except Exception as exc:
                    print(f"[stl] skipped ({exc})")
            if args.vtk:
                _ex.export_vtk(npz)

    print("\n" + "=" * 60, "\nSUMMARY\n", "=" * 60, sep="")
    print(f"f0 (solid SIMP)         = {f0:.6e}")
    for case in cases:
        s = summary[case]
        print(f"{case:6s}: f = {s['f']:.6e}  f/f0 = {s['ratio']:.4f}  "
              f"meanV = {s['mean_V']:.4f}  M_nd = {100*s['grayness_mnd']:.1f}%  "
              f"Frac(solid) {_format_frac_summary(s['frac_summary'])}")
    return summary


def _grayness_mnd(rho_bar) -> float:
    """Sigmund's measure of non-discreteness: 0 = crisp 0/1, 1 = all 0.5 gray."""
    rb = np.asarray(rho_bar, dtype=float).ravel()
    return float(np.mean(4.0 * rb * (1.0 - rb)))


def _frac_summary(frac, mask=None):
    frac = np.asarray(frac, dtype=float).ravel()
    if mask is not None:
        mask = np.asarray(mask, dtype=bool).ravel()
        frac = frac[mask]
    if frac.size == 0:
        return {"min": float("nan"), "max": float("nan"), "p10": float("nan"),
                "p50": float("nan"), "p90": float("nan"),
                "hi065": float("nan"), "lo035": float("nan")}
    p10, p50, p90 = np.percentile(frac, [10, 50, 90])
    return {
        "min": float(np.min(frac)),
        "max": float(np.max(frac)),
        "p10": float(p10),
        "p50": float(p50),
        "p90": float(p90),
        "hi065": float(np.mean(frac >= 0.65)),
        "lo035": float(np.mean(frac <= 0.35)),
    }


def _format_frac_summary(s):
    return (f"min={s['min']:.3f} p10={s['p10']:.3f} p50={s['p50']:.3f} "
            f"p90={s['p90']:.3f} max={s['max']:.3f} "
            f"hi>=0.65={100*s['hi065']:.1f}% lo<=0.35={100*s['lo035']:.1f}%")


def _save_plots(res, case, f0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = res["history"]
    c = np.array(h["c"]); vol = np.array(h["vol"])
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(c / f0, "b-", label="f/f0")
    ax1.set_xlabel("iteration"); ax1.set_ylabel("f / f0", color="b")
    ax1.axhline(1.0, color="b", ls=":", lw=0.8)
    ax2 = ax1.twinx()
    ax2.plot(vol, "r-", label="vol")
    ax2.set_ylabel("volume fraction", color="r")
    ax1.set_title(f"Spinodal cantilever ({case}): convergence")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, f"cantilever_{case}_convergence.png"), dpi=130)
    plt.close(fig)


def build_argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nelx", type=int, default=32)
    p.add_argument("--nely", type=int, default=16)
    p.add_argument("--nelz", type=int, default=16)
    p.add_argument("--volfrac", type=float, default=0.05)
    p.add_argument("--penal", type=float, default=3.0)
    p.add_argument("--rmin", type=float, default=1.5)
    p.add_argument("--maxiter", type=int, default=300)
    p.add_argument("--case", choices=["shell", "truss", "both"], default="both")
    p.add_argument("--tag", default="", help="suffix for output names (e.g. _64 to avoid overwrite)")
    p.add_argument("--load", choices=["edge", "tip"], default="edge",
                   help="edge=distributed free-end edge (default); tip=nodal point load at free-end center")
    p.add_argument("--load-pad-radius", type=float, default=0.0,
                   help="passive macro pad radius around the free-end center load node, in elements")
    p.add_argument("--load-pad-frac", type=float, default=0.7,
                   help="spinodal solid fraction pinned inside the passive load pad")
    p.add_argument("--symmetry", choices=["none", "half-y"], default="none",
                   help="half-y solves the half-width Fig.5 domain with u_y=0 on y=0")
    p.add_argument("--fig5", action="store_true",
                   help="faithful Adv.Mater.2022 Fig.5 setup (tip load, R=0.4cm, paper "
                        "p-continuation, additive beta->25, Ersatz 1e-4)")
    p.add_argument("--optimizer", choices=["al", "si", "oc", "mma"], default="al",
                   help="al=augmented Lagrangian (default); si=SI Eq.S11/S12 AL; "
                        "oc=exact-volume coupled OC + SO(3); "
                        "mma=Svanberg MMA (general multi-constraint) + SO(3)")
    p.add_argument("--so3", action="store_true",
                   help="use gimbal-lock-free so(3) exponential-map orientation updates "
                        "(automatically enabled for --optimizer oc and --optimizer mma)")
    p.add_argument("--si-schedule", action="store_true",
                   help="alias for --optimizer si (SI-exact AL schedule Eq. S11/S12)")
    p.add_argument("--no-scale-dg", action="store_true",
                   help="disable mesh-invariant dg normalization in AL/SI updaters (legacy behavior)")
    p.add_argument("--init-orient-from-stress", action="store_true",
                   help="seed columnar orientation from the principal-strain direction "
                        "of one initial solve instead of starting all angles at 0; "
                        "mitigates orientation local minima (Senhora 2022 S2.2)")
    p.add_argument("--spinodal-class", choices=["columnar", "isotropic", "lamellar", "cubic"],
                   default="columnar", help="single-class spinodal polynomial material")
    p.add_argument("--no-pardiso", action="store_true")
    p.add_argument("--no-baseline", action="store_true",
                   help="skip the solid-SIMP baseline (f/f0=NaN); saves time on large meshes")
    p.add_argument("--use-gpu", action="store_true", help="GPU CG solve (cupy/RTX/L4)")
    p.add_argument("--gpu-precond", choices=["block_jacobi", "jacobi"], default="block_jacobi",
                   help="GPU CG preconditioner (default: 3x3 nodal block_jacobi)")
    p.add_argument("--cg-tol", type=float, default=1e-8, help="GPU CG relative residual tolerance")
    p.add_argument("--checkpoint-dir", default=None,
                   help="directory for periodic optimizer checkpoints (enables --resume)")
    p.add_argument("--checkpoint-every", type=int, default=20,
                   help="iterations between checkpoint saves")
    p.add_argument("--resume", action="store_true",
                   help="resume from existing checkpoints in --checkpoint-dir")
    p.add_argument("--angle-subiters", type=int, default=None,
                   help="override periodic orientation sub-iterations (default: 20 MMA/OC, 30 AL)")
    p.add_argument("--orient-reg", type=float, default=0.0,
                   help="nematic SO(3) spatial orientation smoothness regularization weight (0=off)")
    p.add_argument("--orient-momentum", type=float, default=0.0,
                   help="Riemannian heavy-ball momentum for SO(3) updates in [0, 0.95)")
    p.add_argument("--domain-config", default=None,
                   help="JSON general-domain config (passive_void obstacles, passive_solid, custom BCs)")
    p.add_argument("--stl", action="store_true", help="export STL of each design")
    p.add_argument("--vtk", action="store_true", help="export VTK (density + orientation)")
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())
