"""Sanity checks for spinodal microstructure thresholding.

Run from project root:
  python -m spinodal_pytopo3d._micro_check

The paper's rho is solid volume fraction, so the generated solid set should use
phi <= sqrt(2)*erfinv(2*rho-1). These checks guard against accidentally flipping
the level-set sign in render/slice post-processing.
"""

from __future__ import annotations

import numpy as np
import scipy.special as special

from spinodal_pytopo3d.render_spinodal import (
    build_smooth_macro_field,
    build_spinodal_field,
    global_phases,
    make_axis_coords,
    mirror_fields_y,
    nearest_material_index_map,
    sample_columnar_wave_vectors_z,
)
from spinodal_pytopo3d.slice_print import slice_layer


def _cutoff(rho):
    return np.sqrt(2.0) * special.erfinv(2.0 * rho - 1.0)


def check_wave_vector_caps():
    """Columnar sampling must follow Eq. S4: >=85% of vectors inside the
    theta1=theta2=30deg cones around +-e1/+-e2 (15% uniform leakage, of which
    ~27% lands inside the cones by chance -> expected in-cone share ~89%)."""
    base = sample_columnar_wave_vectors_z(20000, 123)
    cos_t = np.cos(np.radians(30.0))
    in_cones = (np.abs(base[:, 0]) > cos_t) | (np.abs(base[:, 1]) > cos_t)
    frac = float(in_cones.mean())
    zmax = float(np.abs(base[in_cones, 2]).max())
    print(f"columnar wave vectors: {frac*100:.1f}% in Eq. S4 cones "
          f"(expect ~89%), max |v.e3| in cones = {zmax:.3f} (<= sin30 = 0.5)")
    return 0.85 <= frac <= 0.95 and zmax <= 0.5 + 1e-6


def check_normal_threshold():
    rng = np.random.default_rng(123)
    phi = rng.normal(size=1_000_000)
    errs = []
    for rho in (0.3, 0.5, 0.7):
        solid = float((phi <= _cutoff(rho)).mean())
        err = abs(solid - rho)
        errs.append(err)
        print(f"normal rho={rho:.1f}: solid={solid:.4f} err={err:.2e}")
    return max(errs) < 2e-3


def _one_cell_fields(frac_value):
    shape = (1, 1, 1)
    return {
        "Frac": np.full(shape, frac_value, dtype=np.float32),
        "alpha": np.zeros(shape, dtype=np.float32),
        "beta": np.zeros(shape, dtype=np.float32),
        "gamma": np.zeros(shape, dtype=np.float32),
    }


def check_build_spinodal_field():
    mask = np.ones((1, 1, 1), dtype=bool)
    spc = 24
    coords = [make_axis_coords(1, spc, 0.0) for _ in range(3)]
    phases = global_phases(20260608, 256)
    solids = []
    for rho in (0.3, 0.7):
        f = _one_cell_fields(rho)
        micro = build_spinodal_field(
            mask, f["Frac"], f["alpha"], f["beta"], f["gamma"],
            coords[0], coords[1], coords[2], m=3.0, n_waves=256,
            seed=20260608, phases=phases,
        )
        solid = float((micro >= 0).mean())
        solids.append(solid)
        print(f"field rho={rho:.1f}: solid={solid:.4f}")
    return solids[1] > solids[0] + 0.2


def check_slice_layer():
    mask = np.ones((1, 1, 1), dtype=bool)
    nearest = nearest_material_index_map(mask)
    n = 240
    xpx = (np.arange(n) + 0.5) / n
    ypx = (np.arange(n) + 0.5) / n
    sdf = -np.ones((2, 2, 2), dtype=np.float32)
    sdf_coords = (
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float32),
    )
    base = sample_columnar_wave_vectors_z(256, 20260608)
    phases = global_phases(20260608, 256)
    solids = []
    for rho in (0.3, 0.7):
        cured = slice_layer(
            0.5, xpx, ypx, _one_cell_fields(rho), nearest, base,
            np.float32(2 * np.pi * 3.0), 256, phases, sdf, sdf_coords,
        )
        solid = float(cured.mean())
        solids.append(solid)
        print(f"slice rho={rho:.1f}: solid={solid:.4f}")
    return solids[1] > solids[0] + 0.2


def check_seamless_blending():
    """Verify C^1 blended GRF removes cell-face phase seams across a 45deg
    orientation jump AND preserves exact solid fraction via variance normalization."""
    mask = np.ones((1, 2, 1), dtype=bool)
    spc = 20
    # Shift coordinates far from origin (x in [100, 102])? Use x in [0, 2] with
    # sharp 45 deg jump at x=1.0: cell 0 has beta=0, cell 1 has beta=pi/4.
    xc = make_axis_coords(2, spc, 0.0)
    yc = make_axis_coords(1, spc, 0.0)
    zc = make_axis_coords(1, spc, 0.0)
    phases = global_phases(20260608, 128)

    def make_fields(rho_val):
        f = {
            "Frac": np.full((1, 2, 1), rho_val, dtype=np.float32),
            "alpha": np.zeros((1, 2, 1), dtype=np.float32),
            "beta": np.array([[[0.0], [np.pi / 4.0]]], dtype=np.float32),
            "gamma": np.zeros((1, 2, 1), dtype=np.float32),
        }
        return f

    # Compare cross-boundary jump at x=1.0 (index spc-1 -> spc)
    f05 = make_fields(0.5)
    m_raw = build_spinodal_field(mask, f05["Frac"], f05["alpha"], f05["beta"], f05["gamma"],
                                 xc, yc, zc, m=2.0, n_waves=128, seed=20260608,
                                 phases=phases, blend=False)
    m_bld = build_spinodal_field(mask, f05["Frac"], f05["alpha"], f05["beta"], f05["gamma"],
                                 xc, yc, zc, m=2.0, n_waves=128, seed=20260608,
                                 phases=phases, blend=True)
    # Max jump across cell boundary x=1.0 vs typical interior step
    jump_raw = float(np.mean(np.abs(m_raw[spc] - m_raw[spc - 1])))
    jump_bld = float(np.mean(np.abs(m_bld[spc] - m_bld[spc - 1])))
    interior_step = float(np.mean(np.abs(m_bld[spc + 2] - m_bld[spc + 1])))

    # Solid fraction inside the blended transition band x in [0.5, 1.5]
    band = (xc >= 0.5) & (xc <= 1.5)
    sol_errs = []
    for rho in (0.3, 0.7):
        fr = make_fields(rho)
        mb = build_spinodal_field(mask, fr["Frac"], fr["alpha"], fr["beta"], fr["gamma"],
                                  xc, yc, zc, m=3.0, n_waves=256, seed=20260608,
                                  phases=global_phases(20260608, 256), blend=True)
        sol = float((mb[band] >= 0).mean())
        sol_errs.append(abs(sol - rho))
        print(f"blended transition rho={rho:.1f}: solid={sol:.4f} (err={abs(sol-rho):.3f})")

    print(f"boundary mean|dphi|: unblended={jump_raw:.3f}, blended={jump_bld:.3f} "
          f"(interior step={interior_step:.3f})")
    return jump_bld < 0.6 * jump_raw and max(sol_errs) < 0.05


def check_void_skip_equivalence():
    """Verify active_macro void-skipping produces bit-exact solid mask inside macro body."""
    mask = np.zeros((4, 6, 4), dtype=bool)
    mask[1:3, 1:5, 1:3] = True
    rng = np.random.default_rng(9)
    frac = rng.uniform(0.3, 0.7, mask.shape).astype(np.float32)
    a = rng.uniform(-1, 1, mask.shape).astype(np.float32)
    b = rng.uniform(-1, 1, mask.shape).astype(np.float32)
    g = rng.uniform(-1, 1, mask.shape).astype(np.float32)
    spc = 4
    xc = make_axis_coords(6, spc, 1.0)
    yc = make_axis_coords(4, spc, 1.0)
    zc = make_axis_coords(4, spc, 1.0)
    macro_solid = -build_smooth_macro_field(mask, xc, yc, zc, spc, 0.65, True)
    phases = global_phases(20260608, 32)
    m_full = build_spinodal_field(mask, frac, a, b, g, xc, yc, zc, 1.5, 32,
                                  20260608, phases, blend=True, active_macro=None)
    m_skip = build_spinodal_field(mask, frac, a, b, g, xc, yc, zc, 1.5, 32,
                                  20260608, phases, blend=True, active_macro=macro_solid)
    fin_full = np.minimum(m_full, macro_solid)
    fin_skip = np.minimum(m_skip, macro_solid)
    # Everywhere macro_solid >= 0 (and 1-voxel boundary), final must be bit-exact
    solid_diff = int(np.sum((fin_full >= 0) != (fin_skip >= 0)))
    inside_diff = float(np.max(np.abs(fin_full[macro_solid >= 0] - fin_skip[macro_solid >= 0])))
    print(f"void-skip equivalence: solid voxel diff={solid_diff}, max inside diff={inside_diff:.2e}")
    return solid_diff == 0 and inside_diff == 0.0


def check_mirror_so3():
    """Verify mirror_fields_y reflects the full SO(3) frame (e1, e2, e3) symmetrically."""
    from spinodal_pytopo3d import spinodal_material as sm

    rng = np.random.default_rng(5)
    shape = (3, 4, 2)
    fields = {
        "rho_bar": rng.uniform(0, 1, shape).astype(np.float32),
        "Frac": rng.uniform(0.3, 0.7, shape).astype(np.float32),
        "alpha": rng.uniform(-np.pi, np.pi, shape).astype(np.float32),
        "beta": rng.uniform(-1.2, 1.2, shape).astype(np.float32),
        "gamma": rng.uniform(-np.pi, np.pi, shape).astype(np.float32),
    }
    full = mirror_fields_y(fields)
    ny = shape[0]
    Sy = np.diag([1.0, -1.0, 1.0])
    # Compare mirrored half y=ny-1-j against original half y=ny+j
    R_orig = sm.euler_to_rot3(
        full["alpha"][ny:].ravel("F"), full["beta"][ny:].ravel("F"), full["gamma"][ny:].ravel("F")
    )
    R_mir = sm.euler_to_rot3(
        full["alpha"][:ny][::-1].ravel("F"), full["beta"][:ny][::-1].ravel("F"),
        full["gamma"][:ny][::-1].ravel("F")
    )
    R_expected = np.einsum("ij,njk,kl->nil", Sy, R_orig, Sy)
    err = float(np.max(np.abs(R_mir - R_expected)))
    print(f"mirror_fields_y full SO(3) reflection error = {err:.2e}")
    return err < 1e-5


def main():
    checks = [
        ("wave vector cones (Eq. S4)", check_wave_vector_caps()),
        ("normal threshold", check_normal_threshold()),
        ("3D micro field", check_build_spinodal_field()),
        ("2D slice", check_slice_layer()),
        ("seamless C^1 variance-normalized blending", check_seamless_blending()),
        ("void-skip bit-exact equivalence", check_void_skip_equivalence()),
        ("mirror_fields_y full SO(3) symmetry", check_mirror_so3()),
    ]
    ok = all(v for _, v in checks)
    for name, passed in checks:
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
