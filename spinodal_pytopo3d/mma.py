"""
Method of Moving Asymptotes (MMA) solver (Svanberg 1987, 2002, 2007).

Pure NumPy implementation of Krister Svanberg's `mmasub` + primal-dual
interior-point `subsolv`, supporting:
  * arbitrary number of general nonlinear inequality constraints m >= 1
    (f_i(x) <= 0), with sign-indefinite sensitivities;
  * per-variable box bounds [xmin, xmax] and move limits `move_vec`;
  * passive / pinned variables (xmin == xmax or move == 0) handled cleanly;
  * O(m^2 * n) vectorized Schur-complement Newton steps (milliseconds per
    iteration even at hundreds of thousands of topology variables).

Validated independently by `_mma_check.py` on Svanberg's classic 5-bar
cantilever beam benchmark, a 2-constraint nonlinear problem, and 3D spinodal
shell/truss topology optimization.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def _subsolv(
    m: int,
    n: int,
    epsimin: float,
    low: np.ndarray,
    upp: np.ndarray,
    alfa: np.ndarray,
    beta: np.ndarray,
    p0: np.ndarray,
    q0: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    a0: float,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Primal-dual interior-point Newton solver for the convex separable MMA
    subproblem (Svanberg 2007 `subsolv`).

    Shapes:
      low, upp, alfa, beta, p0, q0 : (n,)
      P, Q                         : (m, n)
      a, b, c, d                   : (m,)
    Returns (xmma, ymma, zmma, lamma).
    """
    x = 0.5 * (alfa + beta)
    y = np.ones(m, dtype=float)
    z = 1.0
    lam = np.ones(m, dtype=float)
    xsi = np.maximum(1.0, 1.0 / (x - alfa))
    eta = np.maximum(1.0, 1.0 / (beta - x))
    mu = np.maximum(1.0, 0.5 * c)
    zet = 1.0
    s = np.ones(m, dtype=float)

    epsi = 1.0
    while epsi > epsimin:
        ux1 = upp - x
        xl1 = x - low
        ux2 = ux1 * ux1
        xl2 = xl1 * xl1
        uxinv1 = 1.0 / ux1
        xlinv1 = 1.0 / xl1

        plam = p0 + lam @ P
        qlam = q0 + lam @ Q
        gvec = P @ uxinv1 + Q @ xlinv1
        dpsidx = plam / ux2 - qlam / xl2

        rex = dpsidx - xsi + eta
        rey = c + d * y - mu - lam
        rez = a0 - zet - float(a @ lam)
        relam = gvec - a * z - y + s - b
        rexsi = xsi * (x - alfa) - epsi
        reeta = eta * (beta - x) - epsi
        remu = mu * y - epsi
        rezet = zet * z - epsi
        res = lam * s - epsi

        residu = np.concatenate([rex, rey, [rez], relam, rexsi, reeta, remu, [rezet], res])
        residunorm = float(np.linalg.norm(residu))
        residumax = float(np.max(np.abs(residu)))

        ittt = 0
        while residumax > 0.9 * epsi and ittt < 200:
            ittt += 1
            ux1 = upp - x
            xl1 = x - low
            ux2 = ux1 * ux1
            xl2 = xl1 * xl1
            ux3 = ux1 * ux2
            xl3 = xl1 * xl2
            uxinv1 = 1.0 / ux1
            xlinv1 = 1.0 / xl1

            plam = p0 + lam @ P
            qlam = q0 + lam @ Q
            gvec = P @ uxinv1 + Q @ xlinv1
            GG = P / ux2[None, :] - Q / xl2[None, :]
            dpsidx = plam / ux2 - qlam / xl2

            xa_d = np.maximum(x - alfa, 1e-300)
            bx_d = np.maximum(beta - x, 1e-300)
            y_d = np.maximum(y, 1e-300)
            z_d = max(z, 1e-300)
            lam_d = np.maximum(lam, 1e-300)
            xsi_d = np.maximum(xsi, 1e-300)
            eta_d = np.maximum(eta, 1e-300)
            mu_d = np.maximum(mu, 1e-300)
            zet_d = max(zet, 1e-300)
            s_d = np.maximum(s, 1e-300)

            delx = dpsidx - epsi / xa_d + epsi / bx_d
            dely = c + d * y - lam - epsi / y_d
            delz = a0 - float(a @ lam) - epsi / z_d
            dellam = gvec - a * z - y - b + epsi / lam_d

            diagx = 2.0 * (plam / ux3 + qlam / xl3) + xsi / xa_d + eta / bx_d
            diagxinv = 1.0 / diagx
            diagy = d + mu / y_d
            diagyinv = 1.0 / diagy
            diaglam = s / lam_d
            diaglamyi = diaglam + diagyinv

            # Schur-complement reduced (m+1) x (m+1) linear system (optimal for m << n)
            blam = dellam + dely * diagyinv - GG @ (delx * diagxinv)
            bb = np.empty(m + 1, dtype=float)
            bb[:m] = blam
            bb[m] = delz

            Alam = (GG * diagxinv[None, :]) @ GG.T
            Alam[np.diag_indices(m)] += diaglamyi
            AA = np.empty((m + 1, m + 1), dtype=float)
            AA[:m, :m] = Alam
            AA[:m, m] = a
            AA[m, :m] = a
            AA[m, m] = -zet / z_d

            try:
                solut = np.linalg.solve(AA, bb)
            except np.linalg.LinAlgError:
                solut = np.linalg.lstsq(AA, bb, rcond=None)[0]
            if not np.all(np.isfinite(solut)):
                break
            dlam = solut[:m]
            dz = float(solut[m])

            dx = -(delx + dlam @ GG) * diagxinv
            dy = -(dely - dlam) * diagyinv
            dxsi = -xsi + epsi / xa_d - (xsi * dx) / xa_d
            deta = -eta + epsi / bx_d + (eta * dx) / bx_d
            dmu = -mu + epsi / y_d - (mu * dy) / y_d
            dzet = -zet + epsi / z_d - (zet * dz) / z_d
            ds = -s + epsi / lam_d - (s * dlam) / lam_d
            if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(dy)) and np.all(np.isfinite(dlam))):
                break

            # Fraction-to-the-boundary step length keeping all iterates strictly interior
            # (use true gaps with tiny 1e-300 floor so no iterate can step past a bound)
            stmxx = max(
                float(np.max(-1.01 * dx / np.maximum(x - alfa, 1e-300))),
                float(np.max(1.01 * dx / np.maximum(beta - x, 1e-300))),
                float(np.max(-1.01 * dy / np.maximum(y, 1e-300))),
                -1.01 * dz / max(z, 1e-300),
                float(np.max(-1.01 * dlam / np.maximum(lam, 1e-300))),
                float(np.max(-1.01 * dxsi / np.maximum(xsi, 1e-300))),
                float(np.max(-1.01 * deta / np.maximum(eta, 1e-300))),
                float(np.max(-1.01 * dmu / np.maximum(mu, 1e-300))),
                -1.01 * dzet / max(zet, 1e-300),
                float(np.max(-1.01 * ds / np.maximum(s, 1e-300))),
                1.0,
            )
            step = 1.0 / stmxx

            # Backtracking line search on KKT residual norm
            xold, yold, zold, lamold = x, y, z, lam
            xsiold, etaold, muold, zetold, sold = xsi, eta, mu, zet, s
            resinew = residunorm
            for _ in range(50):
                x = xold + step * dx
                y = yold + step * dy
                z = zold + step * dz
                lam = lamold + step * dlam
                xsi = xsiold + step * dxsi
                eta = etaold + step * deta
                mu = muold + step * dmu
                zet = zetold + step * dzet
                s = sold + step * ds

                if not (
                    np.all(x > alfa) and np.all(x < beta)
                    and np.all(y > 0.0) and z > 0.0 and np.all(lam > 0.0)
                    and np.all(xsi > 0.0) and np.all(eta > 0.0)
                    and np.all(mu > 0.0) and zet > 0.0 and np.all(s > 0.0)
                ):
                    step *= 0.5
                    continue

                ux1 = upp - x
                xl1 = x - low
                ux2 = ux1 * ux1
                xl2 = xl1 * xl1
                plam = p0 + lam @ P
                qlam = q0 + lam @ Q
                gvec = P @ (1.0 / ux1) + Q @ (1.0 / xl1)
                dpsidx = plam / ux2 - qlam / xl2

                rex = dpsidx - xsi + eta
                rey = c + d * y - mu - lam
                rez = a0 - zet - float(a @ lam)
                relam = gvec - a * z - y + s - b
                rexsi = xsi * (x - alfa) - epsi
                reeta = eta * (beta - x) - epsi
                remu = mu * y - epsi
                rezet = zet * z - epsi
                res = lam * s - epsi

                residu = np.concatenate([rex, rey, [rez], relam, rexsi, reeta, remu, [rezet], res])
                resinew = float(np.linalg.norm(residu))
                if np.isfinite(resinew) and resinew <= 2.0 * residunorm:
                    break
                step *= 0.5
            else:
                x, y, z, lam = xold, yold, zold, lamold
                xsi, eta, mu, zet, s = xsiold, etaold, muold, zetold, sold
                break

            residunorm = resinew
            residumax = float(np.max(np.abs(residu)))

        epsi *= 0.1

    return x, y, z, lam


class MMASolver:
    """Stateful Method of Moving Asymptotes (MMA) optimizer.

    Tracks the previous two design vectors (`xold1`, `xold2`) and asymptotes
    (`low`, `upp`) across outer iterations. Supports arbitrary m >= 1 inequality
    constraints `fval[i] <= 0` and per-variable move limits.
    """

    def __init__(
        self,
        xmin: np.ndarray,
        xmax: np.ndarray,
        m: int = 1,
        move: float | np.ndarray = 0.2,
        asyinit: float = 0.5,
        asyincr: float = 1.2,
        asydecr: float = 0.7,
        albefa: float = 0.1,
        raa0: float = 1e-5,
        epsimin: float = 1e-7,
        a0: float = 1.0,
        a: Optional[np.ndarray] = None,
        c: Optional[np.ndarray] = None,
        d: Optional[np.ndarray] = None,
    ):
        self.xmin = np.asarray(xmin, dtype=float).ravel()
        self.xmax = np.asarray(xmax, dtype=float).ravel()
        self.n = self.xmin.size
        self.m = int(m)
        if np.ndim(move) == 0:
            self.move = np.full(self.n, float(move), dtype=float)
        else:
            self.move = np.asarray(move, dtype=float).ravel()
        self.asyinit = float(asyinit)
        self.asyincr = float(asyincr)
        self.asydecr = float(asydecr)
        self.albefa = float(albefa)
        self.raa0 = float(raa0)
        self.epsimin = float(epsimin)
        self.a0 = float(a0)
        self.a = np.zeros(self.m, dtype=float) if a is None else np.asarray(a, float).ravel()
        self.c = np.full(self.m, 1000.0, dtype=float) if c is None else np.asarray(c, float).ravel()
        self.d = np.zeros(self.m, dtype=float) if d is None else np.asarray(d, float).ravel()

        self.iter = 0
        self.xold1: Optional[np.ndarray] = None
        self.xold2: Optional[np.ndarray] = None
        self.low: Optional[np.ndarray] = None
        self.upp: Optional[np.ndarray] = None
        self.last_lam: Optional[np.ndarray] = None

    def reset_asymptotes(self):
        """Reset oscillation history (useful after sudden continuation jumps)."""
        self.iter = 0
        self.xold1 = None
        self.xold2 = None
        self.low = None
        self.upp = None

    def state_dict(self) -> dict:
        """Serialize internal MMA history for exact checkpoint/resume."""
        return {
            "iter": int(self.iter),
            "xold1": None if self.xold1 is None else self.xold1.copy(),
            "xold2": None if self.xold2 is None else self.xold2.copy(),
            "low": None if self.low is None else self.low.copy(),
            "upp": None if self.upp is None else self.upp.copy(),
            "last_lam": None if self.last_lam is None else self.last_lam.copy(),
        }

    def load_state_dict(self, state: dict):
        """Restore internal MMA history saved by `state_dict()`."""
        self.iter = int(state["iter"])
        self.xold1 = None if state.get("xold1") is None else np.asarray(state["xold1"], dtype=float).copy()
        self.xold2 = None if state.get("xold2") is None else np.asarray(state["xold2"], dtype=float).copy()
        self.low = None if state.get("low") is None else np.asarray(state["low"], dtype=float).copy()
        self.upp = None if state.get("upp") is None else np.asarray(state["upp"], dtype=float).copy()
        self.last_lam = None if state.get("last_lam") is None else np.asarray(state["last_lam"], dtype=float).copy()

    def update(
        self,
        xval: np.ndarray,
        f0val: float,
        df0dx: np.ndarray,
        fval: np.ndarray,
        dfdx: np.ndarray,
        move_vec: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute one MMA outer iteration xval -> xnew.

        Parameters
        ----------
        xval  : (n,) current design vector
        f0val : scalar objective value
        df0dx : (n,) objective gradient
        fval  : (m,) constraint values (feasible iff fval <= 0)
        dfdx  : (m, n) constraint Jacobian
        move_vec : optional (n,) override for per-variable move limits
        """
        x = np.asarray(xval, dtype=float).ravel()
        df0 = np.asarray(df0dx, dtype=float).ravel()
        fv = np.asarray(fval, dtype=float).reshape(self.m)
        df = np.asarray(dfdx, dtype=float).reshape(self.m, self.n)
        mv = self.move if move_vec is None else np.asarray(move_vec, dtype=float).ravel()

        self.iter += 1
        xmami = np.maximum(self.xmax - self.xmin, 1e-5)

        # --- 1. Update moving asymptotes (low, upp) -------------------------
        if self.iter <= 2 or self.low is None or self.xold1 is None or self.xold2 is None:
            low = x - self.asyinit * xmami
            upp = x + self.asyinit * xmami
        else:
            zzz = (x - self.xold1) * (self.xold1 - self.xold2)
            factor = np.ones(self.n, dtype=float)
            factor[zzz > 0.0] = self.asyincr
            factor[zzz < 0.0] = self.asydecr
            low = x - factor * (self.xold1 - self.low)
            upp = x + factor * (self.upp - self.xold1)
            low = np.clip(low, x - 10.0 * xmami, x - 0.01 * xmami)
            upp = np.clip(upp, x + 0.01 * xmami, x + 10.0 * xmami)

        # --- 2. Local move limits [alfa, beta] ------------------------------
        alfa = np.maximum(self.xmin, np.maximum(low + self.albefa * (x - low), x - mv))
        beta = np.minimum(self.xmax, np.minimum(upp - self.albefa * (upp - x), x + mv))

        # Active (non-pinned) variables avoid zero-width box singularities
        active = (beta - alfa) > 1e-12
        xnew = x.copy()
        if not np.any(active):
            self.xold2 = self.xold1
            self.xold1 = x.copy()
            self.low, self.upp = low, upp
            return xnew

        xa = x[active]
        la, ua = low[active], upp[active]
        aa, ba = alfa[active], beta[active]
        xm = xmami[active]
        ux = ua - xa
        xl = xa - la
        ux2 = ux * ux
        xl2 = xl * xl
        raa = self.raa0 / xm

        # --- 3. Convex separable subproblem coefficients --------------------
        df0a = df0[active]
        df0p = np.maximum(df0a, 0.0)
        df0m = np.maximum(-df0a, 0.0)
        p0 = ux2 * (1.001 * df0p + 0.001 * df0m + raa)
        q0 = xl2 * (0.001 * df0p + 1.001 * df0m + raa)

        dfa = df[:, active]
        dfp = np.maximum(dfa, 0.0)
        dfm = np.maximum(-dfa, 0.0)
        P = ux2[None, :] * (1.001 * dfp + 0.001 * dfm + raa[None, :])
        Q = xl2[None, :] * (0.001 * dfp + 1.001 * dfm + raa[None, :])
        b = P @ (1.0 / ux) + Q @ (1.0 / xl) - fv

        # --- 4. Solve subproblem via primal-dual Newton ---------------------
        xmma, _, _, lam = _subsolv(
            self.m, int(xa.size), self.epsimin,
            la, ua, aa, ba, p0, q0, P, Q,
            self.a0, self.a, b, self.c, self.d,
        )
        xnew[active] = np.clip(xmma, self.xmin[active], self.xmax[active])

        self.xold2 = self.xold1
        self.xold1 = x.copy()
        self.low, self.upp = low, upp
        self.last_lam = lam
        return xnew
