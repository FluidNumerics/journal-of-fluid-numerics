"""DGiT (nodal DG in time) integrator, following SELF/paper/dgit_paper.tex Sec. 2 and Sec. 9 (Newton).

Stage system (per particle, state s in R^d):
    sum_i G_ji s_i - dt/2 f(s_j, t_j) = Phi_j s^k,   s^{k+1} = sum_i e_i s_i
G, Phi, e depend only on the node set. Lobatto == Lobatto IIIC, right-Radau == Radau IIA.

Newton: full (N+1)d x (N+1)d Jacobian per particle, G (x) I_d - dt/2 blockdiag(J_j), solved batched over
particles with np.linalg.solve. J_j by central differences of f. f is called once per stage (not on a
flattened stage array) so the same code works with Parcels' fieldset.UV[..., particles].
"""

import numpy as np
from numpy.polynomial import legendre as leg


def nodes(N, family):
    if family == "lobatto":
        # roots of (1 - xi^2) P_N'
        if N == 0:
            raise ValueError("Lobatto needs N >= 1")
        inner = leg.legroots(leg.legder([0] * N + [1])) if N > 1 else np.array([])
        return np.concatenate([[-1.0], np.sort(inner), [1.0]])
    if family == "radau":
        # right Radau: roots of P_N - P_{N+1} (includes xi = +1)
        c = np.zeros(N + 2)
        c[N], c[N + 1] = 1.0, -1.0
        return np.sort(leg.legroots(c).real)
    if family == "gauss":
        return leg.leggauss(N + 1)[0]
    raise ValueError(family)


def _lagrange(xn):
    """Return functions: l(x) -> (len(x), N+1) values, and D[i, j] = l_j'(xn_i)."""
    n = len(xn)
    w = np.array([1.0 / np.prod([xn[j] - xn[k] for k in range(n) if k != j]) for j in range(n)])

    def l(x):
        x = np.atleast_1d(x)
        out = np.empty((len(x), n))
        for j in range(n):
            out[:, j] = np.prod([(x - xn[k]) / (xn[j] - xn[k]) for k in range(n) if k != j], axis=0)
        return out

    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                D[i, j] = (w[j] / w[i]) / (xn[i] - xn[j])
        D[i, i] = -D[i].sum()
    return l, D


def operators(N, family):
    xn = nodes(N, family)
    l, D = _lagrange(xn)
    # quadrature weights: sigma_j = int_{-1}^{1} l_j  (exact by Gauss-Legendre with plenty of points)
    gx, gw = leg.leggauss(N + 4)
    sigma = gw @ l(gx)
    e = l(1.0)[0]
    lm1 = l(-1.0)[0]
    # G_ji = l_i(1) l_j(1)/sigma_j - l_j'(xi_i) sigma_i / sigma_j
    G = (np.outer(e, e) - D.T * sigma[None, :]) / sigma[:, None]
    Phi = lm1 / sigma
    return xn, G, Phi, e


def transfer(z, N, family):
    _, G, Phi, e = operators(N, family)
    z = np.atleast_1d(z).astype(complex)
    I = np.eye(N + 1)
    return np.array([e @ np.linalg.solve(G - zz / 2 * I, Phi) for zz in z])


def _fd_jac(f, t, s, h):
    """s: (P, d) -> J: (P, d, d) with J[p, a, b] = d f_a / d s_b."""
    P, d = s.shape
    J = np.empty((P, d, d))
    for b in range(d):
        sp, sm = s.copy(), s.copy()
        sp[:, b] += h[b]
        sm[:, b] -= h[b]
        J[:, :, b] = (f(t, sp) - f(t, sm)) / (2 * h[b])
    return J


class DGiT:
    def __init__(self, N, family="lobatto"):
        self.N, self.family = N, family
        self.xn, self.G, self.Phi, self.e = operators(N, family)
        self.c = 0.5 * (self.xn + 1.0)

    def step(self, f, t, s0, dt, tol, maxiter, h, jacobian="full"):
        """f(t, s) with s (P, d) -> (P, d). Returns s1, iters (P,), converged (P,).

        jacobian="full":   exact Newton, stage-dependent J_j re-evaluated every iteration.
        jacobian="frozen": inexact (chord) Newton, one J at (s^k, t^k) for all stages and iterations
                           (paper Sec. 9 remedy; makes the iteration matrix G(x)I - dt/2 I(x)J diagonalizable).
        """
        P, d = s0.shape
        n = self.N + 1
        dt = np.broadcast_to(np.asarray(dt, dtype=float), (P,))
        t = np.broadcast_to(np.asarray(t, dtype=float), (P,))
        tj = [t + self.c[j] * dt for j in range(n)]
        f0 = f(t, s0)
        S = np.stack([s0 + self.c[j] * dt[:, None] * f0 for j in range(n)], axis=1)  # Euler predictor (P,n,d)
        rhs = self.Phi[None, :, None] * s0[:, None, :]
        GI = np.kron(self.G, np.eye(d))  # (n d, n d)
        active = np.ones(P, dtype=bool)
        iters = np.zeros(P, dtype=int)
        if jacobian == "frozen":
            J0 = _fd_jac(f, t, s0, h)
            Jac0 = np.broadcast_to(GI, (P, n * d, n * d)).copy()
            for j in range(n):
                Jac0[:, j * d:(j + 1) * d, j * d:(j + 1) * d] -= 0.5 * dt[:, None, None] * J0
        for _ in range(maxiter):
            F = np.stack([f(tj[j], S[:, j]) for j in range(n)], axis=1)
            B = np.einsum("ji,pid->pjd", self.G, S) - 0.5 * dt[:, None, None] * F - rhs
            if jacobian == "frozen":
                Jac = Jac0
            else:
                Jac = np.broadcast_to(GI, (P, n * d, n * d)).copy()
                for j in range(n):
                    Jj = _fd_jac(f, tj[j], S[:, j], h)
                    Jac[:, j * d:(j + 1) * d, j * d:(j + 1) * d] -= 0.5 * dt[:, None, None] * Jj
            dS = -np.linalg.solve(Jac, B.reshape(P, n * d, 1)).reshape(P, n, d)
            S = np.where(active[:, None, None], S + dS, S)
            iters += active
            active &= np.abs(dS).max(axis=(1, 2)) > tol
            if not active.any():
                break
        s1 = np.einsum("i,pid->pd", self.e, S)
        return s1, iters, ~active


def advection_rhs(vel):
    """Wrap vel(t, x, y) -> (u, v) as f(t, s) for s = (x, y)."""

    def f(t, s):
        u, v = vel(t, s[:, 0], s[:, 1])
        return np.stack([u, v], axis=1)

    return f


def make_parcels_kernel(N, family="lobatto", jacobian="full"):
    """Parcels kernel factory. Needs fieldset context NEWTON_tol, NEWTON_maxiter, NEWTON_h."""
    integ = DGiT(N, family)

    def AdvectionDGiT(particles, fieldset):  # pragma: no cover
        f = advection_rhs(lambda t, x, y: fieldset.UV[t, particles.z, y, x, particles])
        s0 = np.stack([np.asarray(particles.x, float), np.asarray(particles.y, float)], axis=1)
        h = np.array([fieldset.NEWTON_h, fieldset.NEWTON_h])
        s1, iters, _ = integ.step(f, particles.t, s0, particles.dt, fieldset.NEWTON_tol,
                                  int(fieldset.NEWTON_maxiter), h, jacobian)
        particles.dx += s1[:, 0] - s0[:, 0]
        particles.dy += s1[:, 1] - s0[:, 1]
        particles.newton_iters += iters

    AdvectionDGiT.__name__ = f"AdvectionDGiT_{family}{N}_{jacobian}"
    return AdvectionDGiT


if __name__ == "__main__":
    # Checks against the paper.
    z = np.array([-0.3 + 0.2j, 1.5j, -4.0])
    T1L = transfer(z, 1, "lobatto")
    print("Lobatto N=1 vs 2/(z^2-2z+2):", np.max(np.abs(T1L - 2 / (z**2 - 2 * z + 2))))
    T2R = transfer(z, 2, "radau")
    pade = (1 + 2 * z / 5 + z**2 / 20) / (1 - 3 * z / 5 + 3 * z**2 / 20 - z**3 / 60)
    print("Radau N=2 vs (2,3) Pade:", np.max(np.abs(T2R - pade)))
    print("Gauss N=2 vs Radau N=2:", np.max(np.abs(transfer(z, 2, "gauss") - T2R)))
    _, G, Phi, _ = operators(2, "radau")
    A = 0.5 * np.linalg.inv(G)
    print("Radau N=2 c:", 0.5 * (nodes(2, "radau") + 1), " b:", A[-1])
    for N in (1, 2, 3, 4):
        _, G, Phi, _ = operators(N, "lobatto")
        print(f"Lobatto N={N}: consistency |G^-1 Phi - 1| = {np.abs(np.linalg.solve(G, Phi) - 1).max():.1e};"
              f"  |T(-1e4)|*1e8/(N(N+1)) = {abs(transfer(-1e4, N, 'lobatto')[0]) * 1e8 / (N * (N + 1)):.4f}")
