"""
3D Periodic-Boundary-Condition (PBC) Asymptotic Homogenization for Voxel RVEs.

Computes the effective 6x6 homogenized elasticity matrix C^H of any 3D periodic
two-phase (solid/void or multi-modulus) cubic voxel grid `voxel` of shape
`(N, N, N)`, using exact trilinear H8 hexahedral elements and the repository's
engineering-shear Voigt convention:

    strain = [exx, eyy, ezz, gyz, gxz, gxy]

Mathematical formulation (Asymptotic Homogenization, e.g. Dong et al. 2019):
  For each unit macroscopic strain basis e^(k) (k = 0..5), solve the periodic
  cell problem for the periodic displacement fluctuation chi^(k):
      K_per * chi^(k) = F_per^(k) = sum_e E_e * (int B_e^T D_0 e^(k) dV),
  then evaluate the homogenized constitutive matrix via mutual strain energy:
      C^H_{ij} = (1 / |Y|) sum_e E_e * (u0^(i) - chi_e^(i))^T K_E (u0^(j) - chi_e^(j)),
  where u0^(k) is the element nodal displacement producing uniform strain e^(k).

Two exact H8-FEM linear solvers are provided (both solve the exact same discrete
H8 periodic system):
  * `solver="fft_pcg"` (default): Matrix-free/fast Conjugate Gradient on K_per
    preconditioned by the EXACT discrete periodic homogeneous inverse K_0^{-1}
    evaluated in O(N^3 log N) via 3D FFT! Mesh-independent iteration count (~20-70
    iters), minimal RAM, scales cleanly to N=32, 48, 64 on CPU.
  * `solver="direct"`: Direct sparse solve via PyPardiso (or SciPy spsolve) with
    1 corner node pinned to remove the 3 rigid-body translations. Useful as an
    exact machine-precision reference for small/medium N <= 24.

Independently validated by `_homo_check.py` against:
  1. Uniform solid exact isotropic tensor (< 1e-12),
  2. Exact closed-form 1D periodic laminate analytical solution (all 9 entries < 1e-10),
  3. Symmetry, positive-definiteness, Voigt-Reuss & Hashin-Shtrikman bounds,
  4. 90-degree RVE rotation permutation invariance (< 1e-12),
  5. Cross-check of the 4 classic spinodoid classes against `materials/coefficients_3d.mat`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.fft as sp_fft
import scipy.sparse as sp

from spinodal_pytopo3d.fea_element import element_B_integrated, element_KE, isotropic_D

# Element-local corner coordinates (dx, dy, dz) in {0, 1} matching fea_element._NAT
# (y-first bottom ring, then top ring).
_CORNERS = np.array(
    [
        [0, 0, 0],  # n0
        [0, 1, 0],  # n1
        [1, 1, 0],  # n2
        [1, 0, 0],  # n3
        [0, 0, 1],  # n4
        [0, 1, 1],  # n5
        [1, 1, 1],  # n6
        [1, 0, 1],  # n7
    ],
    dtype=np.int32,
)


def _unit_strain_nodal_displacements(h: float = 1.0) -> np.ndarray:
    """Element nodal displacements u0:(24, 6) generating each of the 6 unit
    engineering Voigt strains [exx, eyy, ezz, gyz, gxz, gxy] inside a cube of side h."""
    coords = _CORNERS.astype(np.float64) * h     # (8, 3): x, y, z
    u0 = np.zeros((24, 6), dtype=np.float64)
    # 0: exx = 1 -> ux = x
    u0[0::3, 0] = coords[:, 0]
    # 1: eyy = 1 -> uy = y
    u0[1::3, 1] = coords[:, 1]
    # 2: ezz = 1 -> uz = z
    u0[2::3, 2] = coords[:, 2]
    # 3: gyz = duy/dz + duz/dy = 1 -> uy = 0.5*z, uz = 0.5*y
    u0[1::3, 3] = 0.5 * coords[:, 2]
    u0[2::3, 3] = 0.5 * coords[:, 1]
    # 4: gxz = dux/dz + duz/dx = 1 -> ux = 0.5*z, uz = 0.5*x
    u0[0::3, 4] = 0.5 * coords[:, 2]
    u0[2::3, 4] = 0.5 * coords[:, 0]
    # 5: gxy = dux/dy + duy/dx = 1 -> ux = 0.5*y, uy = 0.5*x
    u0[0::3, 5] = 0.5 * coords[:, 1]
    u0[1::3, 5] = 0.5 * coords[:, 0]
    return u0


def _build_homogeneous_fft_inv(N: int, KE: np.ndarray) -> np.ndarray:
    """Exact Fourier-space 3x3 inverse of the homogeneous periodic H8 operator K_0.

    For uniform E=1 on an N^3 periodic grid, K_0 acts by 3D circular convolution
    with a 27-neighbor 3x3 matrix stencil S[dx, dy, dz]. Its exact 3D DFT
    S_hat(qx, qy, qz) is Hermitian positive definite for all q != 0; at q = 0
    (rigid translation mode) the inverse is set to 0 (enforcing zero-mean chi).
    Returns S_hat_inv:(N, N, N, 3, 3) complex128.
    """
    # Build the 27-point stencil in circular array layout (N, N, N, 3, 3):
    # A pair of local nodes (a, b) with offsets c_a, c_b contributes KE[a, b]
    # to the coupling from node i to node i + (c_b - c_a) mod N!
    stencil = np.zeros((N, N, N, 3, 3), dtype=np.float64)
    for a in range(8):
        ca = _CORNERS[a]
        for b in range(8):
            cb = _CORNERS[b]
            d = (cb - ca) % N
            stencil[d[0], d[1], d[2]] += KE[3 * a:3 * a + 3, 3 * b:3 * b + 3]

    # Note: circular convolution (K0 u)[p] = sum_d stencil[d] @ u[(p + d) % N]
    # corresponds in FFT to S_hat(q) = sum_d stencil[d] * exp(+2pi i q.d / N),
    # which is N^3 * ifftn(stencil) = conj(fftn(stencil))!
    S_hat = np.conj(np.fft.fftn(stencil, axes=(0, 1, 2)))
    # Symmetrize Hermitian numerical noise
    S_hat = 0.5 * (S_hat + np.conj(np.swapaxes(S_hat, -1, -2)))

    # Invert all nonzero frequency 3x3 blocks in one vectorized batch
    flat = S_hat.reshape(-1, 3, 3)
    inv_flat = np.zeros_like(flat)
    inv_flat[1:] = np.linalg.inv(flat[1:])
    return inv_flat.reshape(N, N, N, 3, 3)


def _periodic_edof(N: int) -> np.ndarray:
    """Build 0-based periodic DOF connectivity `edof0:(N^3, 24)` for an N^3 cube.

    Node ordering is C-order: nid(ix, iy, iz) = (ix * N + iy) * N + iz.
    Element ordering matches C-order of `voxel.ravel()`.
    """
    ix, iy, iz = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing="ij")
    ix = ix.ravel(); iy = iy.ravel(); iz = iz.ravel()
    nele = N * N * N
    edof0 = np.empty((nele, 24), dtype=np.int32)
    for a in range(8):
        dx, dy, dz = _CORNERS[a]
        nid = (((ix + dx) % N) * N + ((iy + dy) % N)) * N + ((iz + dz) % N)
        edof0[:, 3 * a] = 3 * nid
        edof0[:, 3 * a + 1] = 3 * nid + 1
        edof0[:, 3 * a + 2] = 3 * nid + 2
    return edof0


@dataclass
class _HomogCache:
    N: int
    nu: float
    KE: np.ndarray           # (24, 24) unit-modulus H8 stiffness (h = 1/N)
    u0: np.ndarray           # (24, 6) unit macroscopic strain nodal displacements
    FE: np.ndarray           # (24, 6) KE @ u0 (unit macroscopic nodal load)
    edof0: np.ndarray        # (N^3, 24) periodic 0-based DOF map
    flat_dof: np.ndarray     # (N^3 * 24,) contiguous flattened edof0
    S_hat_inv_r: np.ndarray  # (N, N, N//2+1, 3, 3) exact rfft Fourier inverse of K_0
    # Cached sparse scatter pattern for direct solver (built lazily)
    i_u: Optional[np.ndarray] = None
    j_u: Optional[np.ndarray] = None
    dup: Optional[np.ndarray] = None


_CACHE: Dict[Tuple[int, float], _HomogCache] = {}


def _get_cache(N: int, nu: float) -> _HomogCache:
    key = (int(N), round(float(nu), 8))
    if key in _CACHE:
        return _CACHE[key]
    h = 1.0 / N
    B_int = element_B_integrated(h)
    KE = np.ascontiguousarray(element_KE(isotropic_D(1.0, nu), B_int))
    u0 = _unit_strain_nodal_displacements(h)
    FE = KE @ u0                                 # (24, 6)
    edof0 = np.ascontiguousarray(_periodic_edof(N))
    S_hat_inv = _build_homogeneous_fft_inv(N, KE)
    S_hat_inv_r = np.ascontiguousarray(S_hat_inv[:, :, :N // 2 + 1, :, :])
    cache = _HomogCache(
        N=N, nu=nu, KE=KE, u0=u0, FE=FE, edof0=edof0,
        flat_dof=edof0.ravel(), S_hat_inv_r=S_hat_inv_r,
    )
    _CACHE[key] = cache
    return cache


def _matvec_periodic(v_flat: np.ndarray, E_elem: np.ndarray, cache: _HomogCache) -> np.ndarray:
    """Matrix-free exact periodic H8 matvec `K_per @ v` for single or multi-RHS.

    Uses per-column contiguous gather -> BLAS DGEMM -> bincount scatter
    (6x lower peak RAM and zero 3D transpose copy).
    """
    single = (v_flat.ndim == 1)
    V = v_flat[:, None] if single else v_flat
    ndof, k = V.shape
    edof0 = cache.edof0
    flat_dof = cache.flat_dof
    KE = cache.KE                                        # symmetric: KE == KE.T

    out = np.empty((ndof, k), dtype=np.float64)
    for col in range(k):
        # V[:, col][edof0] directly yields contiguous (nele, 24) without copying all k cols
        ke_v = V[:, col][edof0] @ KE
        ke_v *= E_elem[:, None]
        out[:, col] = np.bincount(flat_dof, weights=ke_v.ravel(), minlength=ndof)
    return out[:, 0] if single else out


def _apply_fft_precond(r_flat: np.ndarray, cache: _HomogCache, scale: float) -> np.ndarray:
    """Apply exact homogeneous periodic inverse `scale * K_0^{-1} r` via 3D real FFT."""
    single = (r_flat.ndim == 1)
    R = r_flat[:, None] if single else r_flat
    N = cache.N
    k = R.shape[1]
    R4 = R.reshape(N, N, N, 3, k)
    R_hat = sp_fft.rfftn(R4, axes=(0, 1, 2), workers=1)
    # Batched (N, N, N//2+1, 3, 3) @ (N, N, N//2+1, 3, k) -> (N, N, N//2+1, 3, k)
    Z_hat = cache.S_hat_inv_r @ R_hat
    Z = sp_fft.irfftn(Z_hat, s=(N, N, N), axes=(0, 1, 2), workers=1)
    Z *= scale
    Z_flat = Z.reshape(-1, k)
    return Z_flat[:, 0] if single else Z_flat


def _solve_fft_pcg(E_elem: np.ndarray, F_rhs: np.ndarray, cache: _HomogCache,
                   tol: float = 1e-7, maxiter: int = 250) -> Tuple[np.ndarray, int]:
    """Simultaneous 6-RHS Preconditioned Conjugate Gradient with exact H8-FFT K_0^{-1}
    and active-column deflation (converged RHS columns drop out immediately)."""
    ndof, k = F_rhs.shape
    e_ref = float(np.mean(E_elem))
    p_scale = 1.0 / max(e_ref, 1e-12)

    X = np.zeros((ndof, k), dtype=np.float64)
    R = F_rhs.copy()
    R3 = R.reshape(-1, 3, k)
    R3 -= R3.mean(axis=0, keepdims=True)
    R = R3.reshape(ndof, k)

    b_norm = np.linalg.norm(R, axis=0)
    b_norm = np.where(b_norm > 1e-15, b_norm, 1.0)
    Z = _apply_fft_precond(R, cache, p_scale)
    P = Z.copy()
    rz = np.sum(R * Z, axis=0)

    active = (np.linalg.norm(R, axis=0) / b_norm) > tol
    n_iters = 0
    for it in range(1, maxiter + 1):
        act_idx = np.flatnonzero(active)
        if act_idx.size == 0:
            break
        n_iters = it
        P_act = P[:, act_idx]
        AP_act = _matvec_periodic(P_act, E_elem, cache)
        pAp = np.sum(P_act * AP_act, axis=0)
        safe = pAp > 1e-30
        alpha = np.where(safe, rz[act_idx] / np.where(safe, pAp, 1.0), 0.0)
        X[:, act_idx] += P_act * alpha[None, :]
        R[:, act_idx] -= AP_act * alpha[None, :]

        rel_act = np.linalg.norm(R[:, act_idx], axis=0) / b_norm[act_idx]
        still = rel_act > tol
        if not np.any(still):
            active[act_idx] = False
            break
        # Deflate newly converged columns before next FFT preconditioner call
        next_idx = act_idx[still]
        active[:] = False
        active[next_idx] = True

        Z_next = _apply_fft_precond(R[:, next_idx], cache, p_scale)
        rz_new = np.sum(R[:, next_idx] * Z_next, axis=0)
        safe_rz = rz[next_idx] > 1e-30
        beta = np.where(safe_rz, rz_new / np.where(safe_rz, rz[next_idx], 1.0), 0.0)
        P[:, next_idx] = Z_next + P[:, next_idx] * beta[None, :]
        rz[next_idx] = rz_new
    return X, n_iters


def _solve_fft_pcg_gpu(E_elem: np.ndarray, F_rhs: np.ndarray, cache: _HomogCache,
                       tol: float = 1e-7, maxiter: int = 250) -> Tuple[np.ndarray, int]:
    """GPU-accelerated (CuPy cuFFT + cuBLAS DGEMM + scatter_add) 6-RHS PBC FFT-PCG.

    Mathematically identical to CPU `_solve_fft_pcg` (FP64, active-column deflation)
    while accelerating large N=32^3..64^3 RVE homogenizations by ~5-15x on GPU.
    """
    import cupy as cp
    import cupyx
    import cupyx.scipy.fft as cp_fft

    N = cache.N
    ndof, k = F_rhs.shape
    e_ref = float(np.mean(E_elem))
    p_scale = 1.0 / max(e_ref, 1e-12)

    # Cache static per-(N, nu) GPU tables on cache instance
    if not hasattr(cache, "_gpu_tables"):
        cache._gpu_tables = (
            cp.asarray(cache.KE, dtype=cp.float64),
            cp.asarray(cache.edof0, dtype=cp.int32),
            cp.asarray(cache.flat_dof, dtype=cp.int32),
            cp.asarray(cache.S_hat_inv_r),
        )
    KE_g, edof0_g, flat_dof_g, S_inv_g = cache._gpu_tables
    E_g = cp.asarray(E_elem, dtype=cp.float64)

    def matvec_gpu(V_g):
        ncols = V_g.shape[1]
        out_g = cp.zeros((ndof, ncols), dtype=cp.float64)
        for col in range(ncols):
            ke_v = V_g[:, col][edof0_g] @ KE_g
            ke_v *= E_g[:, None]
            cupyx.scatter_add(out_g[:, col], flat_dof_g, ke_v.ravel())
        return out_g

    def precond_gpu(R_g):
        ncols = R_g.shape[1]
        R4 = R_g.reshape(N, N, N, 3, ncols)
        R_hat = cp_fft.rfftn(R4, axes=(0, 1, 2))
        Z_hat = S_inv_g @ R_hat
        Z = cp_fft.irfftn(Z_hat, s=(N, N, N), axes=(0, 1, 2))
        Z *= p_scale
        return Z.reshape(ndof, ncols)

    X = cp.zeros((ndof, k), dtype=cp.float64)
    R = cp.asarray(F_rhs, dtype=cp.float64)
    R3 = R.reshape(-1, 3, k)
    R3 -= R3.mean(axis=0, keepdims=True)
    R = R3.reshape(ndof, k)

    b_norm = cp.linalg.norm(R, axis=0)
    b_norm = cp.where(b_norm > 1e-15, b_norm, 1.0)
    Z = precond_gpu(R)
    P = Z.copy()
    rz = cp.sum(R * Z, axis=0)

    active = (cp.asnumpy(cp.linalg.norm(R, axis=0) / b_norm)) > tol
    n_iters = 0
    for it in range(1, maxiter + 1):
        act_idx = np.flatnonzero(active)
        if act_idx.size == 0:
            break
        n_iters = it
        act_g = cp.asarray(act_idx, dtype=cp.int32)
        P_act = P[:, act_g]
        AP_act = matvec_gpu(P_act)
        pAp = cp.sum(P_act * AP_act, axis=0)
        safe = pAp > 1e-30
        alpha = cp.where(safe, rz[act_g] / cp.where(safe, pAp, 1.0), 0.0)
        X[:, act_g] += P_act * alpha[None, :]
        R[:, act_g] -= AP_act * alpha[None, :]

        rel_act = cp.asnumpy(cp.linalg.norm(R[:, act_g], axis=0) / b_norm[act_g])
        still = rel_act > tol
        if not np.any(still):
            active[act_idx] = False
            break
        next_idx = act_idx[still]
        active[:] = False
        active[next_idx] = True
        nxt_g = cp.asarray(next_idx, dtype=cp.int32)

        Z_next = precond_gpu(R[:, nxt_g])
        rz_new = cp.sum(R[:, nxt_g] * Z_next, axis=0)
        safe_rz = rz[nxt_g] > 1e-30
        beta = cp.where(safe_rz, rz_new / cp.where(safe_rz, rz[nxt_g], 1.0), 0.0)
        P[:, nxt_g] = Z_next + P[:, nxt_g] * beta[None, :]
        rz[nxt_g] = rz_new

    return cp.asnumpy(X), n_iters


def _solve_direct(E_elem: np.ndarray, F_rhs: np.ndarray, cache: _HomogCache) -> np.ndarray:
    """Exact direct sparse solve of periodic H8 system (pinning node 0)."""
    ndof = 3 * (cache.N ** 3)
    if cache.i_u is None:
        iK = np.repeat(cache.edof0, 24, axis=1).ravel()
        jK = np.tile(cache.edof0, (1, 24)).ravel()
        # Drop DOFs 0, 1, 2 (node 0 pinned to remove 3 rigid-body translations)
        act = (iK >= 3) & (jK >= 3)
        ri = iK[act] - 3
        rj = jK[act] - 3
        nfree = ndof - 3
        lin = ri.astype(np.int64) * nfree + rj
        uniq, dup = np.unique(lin, return_inverse=True)
        cache.i_u = (uniq // nfree).astype(np.int32)
        cache.j_u = (uniq % nfree).astype(np.int32)
        cache.dup = dup.astype(np.int32)
        cache._act = act

    nfree = ndof - 3
    elem_vals = (E_elem[:, None] * cache.KE.ravel()[None, :]).ravel()
    data = np.bincount(cache.dup, weights=elem_vals[cache._act], minlength=cache.i_u.size)
    Kff = sp.csr_matrix((data, (cache.i_u, cache.j_u)), shape=(nfree, nfree))
    try:
        import pypardiso
        Uf = pypardiso.spsolve(Kff, F_rhs[3:])
    except Exception:
        from scipy.sparse.linalg import spsolve
        Uf = spsolve(Kff, F_rhs[3:])
    U = np.zeros((ndof, 6), dtype=np.float64)
    U[3:] = Uf
    return U


def homogenize_rve(
    voxel: np.ndarray,
    E_solid: float = 1.0,
    nu: float = 0.3,
    E_void: float = 1e-4,
    solver: str = "fft_pcg",
    tol: float = 1e-7,
    maxiter: int = 250,
    return_info: bool = False,
):
    """Compute the 6x6 effective (homogenized) elasticity matrix C^H of a 3D
    periodic cubic voxel RVE.

    Parameters
    ----------
    voxel : ndarray, shape (N, N, N)
        Boolean solid mask (True=solid, False=void), OR continuous float
        modulus field (if float with values outside {0, 1} treated as relative
        stiffness multiplier in [E_void, E_solid] when `E_solid=1` or direct E
        if `E_void is None`). For standard binary RVEs, pass bool or 0/1 array.
    E_solid : float
        Young's modulus of the solid phase (default 1.0).
    nu : float
        Poisson's ratio of both phases (default 0.3).
    E_void : float
        Ersatz stiffness of void phase (default 1e-4; small enough for <0.1%
        void artifact while keeping FFT-PCG fast). Pass 1e-6 with solver="direct"
        for ultra-sharp void contrast.
    solver : {"fft_pcg", "direct"}
        Linear solver for the 6 periodic cell problems.
    tol : float
        Relative residual tolerance for `fft_pcg`.
    return_info : bool
        If True, returns `(CH, info_dict)` with iteration count & anisotropy metrics.

    Returns
    -------
    CH : ndarray, shape (6, 6)
        Symmetric homogenized elasticity matrix in Voigt order [xx,yy,zz,yz,xz,xy].
    """
    arr = np.asarray(voxel)
    if arr.ndim != 3 or not (arr.shape[0] == arr.shape[1] == arr.shape[2]):
        raise ValueError(f"Expected cubic 3D voxel array (N,N,N), got {arr.shape}")
    N = arr.shape[0]
    cache = _get_cache(N, nu)
    ndof = 3 * (N ** 3)

    if arr.dtype == bool:
        E_elem = np.where(arr.ravel(), float(E_solid), float(E_void))
    else:
        af = arr.astype(np.float64).ravel()
        if E_void is None:
            E_elem = af * float(E_solid)
        else:
            E_elem = float(E_void) + af * (float(E_solid) - float(E_void))

    # Assemble 6 macroscopic RHS load vectors F_per[:, k] = sum_e E_e * FE[:, k]
    F_rhs = np.zeros((ndof, 6), dtype=np.float64)
    flat_dof = cache.edof0.ravel()
    for k in range(6):
        fe_k = (E_elem[:, None] * cache.FE[None, :, k]).ravel()
        F_rhs[:, k] = np.bincount(flat_dof, weights=fe_k, minlength=ndof)

    # Solve K_per * chi = F_rhs
    iters = 0
    if solver == "direct":
        chi = _solve_direct(E_elem, F_rhs, cache)
    elif solver == "fft_pcg":
        chi, iters = _solve_fft_pcg(E_elem, F_rhs, cache, tol=tol, maxiter=maxiter)
    elif solver == "fft_pcg_gpu":
        try:
            chi, iters = _solve_fft_pcg_gpu(E_elem, F_rhs, cache, tol=tol, maxiter=maxiter)
        except Exception as exc:
            print(f"[homog:gpu] unavailable, falling back to CPU fft_pcg ({exc})")
            chi, iters = _solve_fft_pcg(E_elem, F_rhs, cache, tol=tol, maxiter=maxiter)
    else:
        raise ValueError(f"Unsupported solver '{solver}'; choose 'fft_pcg', 'fft_pcg_gpu', or 'direct'")

    # Evaluate C^H_{ij} = (1/|Y|) sum_e E_e * (u0^(i) - chi_e^(i))^T KE (u0^(j) - chi_e^(j))
    # Here |Y| = 1.0 since h = 1/N (total cube volume = N^3 * h^3 = 1.0).
    diff = cache.u0[None, :, :] - chi[cache.edof0]      # (nele, 24, 6)
    # Kdiff = KE @ diff  -> (nele, 24, 6)
    Kdiff = np.einsum("ab,ebj->eaj", cache.KE, diff, optimize=True)
    CH = np.einsum("e,eai,eaj->ij", E_elem, diff, Kdiff, optimize=True)
    # Enforce exact floating-point symmetry
    CH = 0.5 * (CH + CH.T)

    if not return_info:
        return CH
    eigvals = np.linalg.eigvalsh(CH)
    S = np.linalg.inv(CH)
    Ex, Ey, Ez = 1.0 / S[0, 0], 1.0 / S[1, 1], 1.0 / S[2, 2]
    info = dict(
        N=N, solver=solver, pcg_iters=iters,
        rho=float(np.mean(arr)), min_eig=float(eigvals.min()),
        Ex=float(Ex), Ey=float(Ey), Ez=float(Ez),
        Gyz=float(1.0 / S[3, 3]), Gxz=float(1.0 / S[4, 4]), Gxy=float(1.0 / S[5, 5]),
    )
    return CH, info


def project_orthotropic(CH: np.ndarray) -> np.ndarray:
    """Extract the 9 orthotropic components (zeroing shear-normal & shear-shear
    couplings from finite-RVE stochastic fluctuations) and enforce symmetry."""
    C = 0.5 * (CH + CH.T)
    out = np.zeros((6, 6), dtype=np.float64)
    out[:3, :3] = C[:3, :3]
    out[3, 3] = C[3, 3]
    out[4, 4] = C[4, 4]
    out[5, 5] = C[5, 5]
    return out


def engineering_constants(CH: np.ndarray) -> Dict[str, float]:
    """Compute directional Young's moduli, shear moduli, and Poisson's ratios from C^H."""
    S = np.linalg.inv(0.5 * (CH + CH.T))
    Ex, Ey, Ez = 1.0 / S[0, 0], 1.0 / S[1, 1], 1.0 / S[2, 2]
    return dict(
        E1=float(Ex), E2=float(Ey), E3=float(Ez),
        G23=float(1.0 / S[3, 3]), G13=float(1.0 / S[4, 4]), G12=float(1.0 / S[5, 5]),
        nu12=float(-S[0, 1] * Ex), nu13=float(-S[0, 2] * Ex), nu23=float(-S[1, 2] * Ey),
    )
