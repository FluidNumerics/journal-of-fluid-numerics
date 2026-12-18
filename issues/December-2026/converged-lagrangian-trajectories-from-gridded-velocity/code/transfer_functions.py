"""Leading per-step errors of each integrator on the linear model problem (Table tab:integrators).

For a Runge--Kutta method with transfer (stability) function R(z):
    area, rotation   |R(iy)|^2 - 1      = Q(iy) - 1,  Q(z) = R(z) R(-z)
    area, strain     R(x) R(-x) - 1     = Q(x)  - 1
    phase            arg R(iy) - y      = Im log R(iy) - y
All series are computed with exact rational arithmetic (fractions), so the leading coefficients carry no round-off.

usage: python transfer_functions.py
"""

from fractions import Fraction as F

N = 12  # series length


def mul(a, b):
    out = [F(0)] * N
    for i, x in enumerate(a[:N]):
        for j, y in enumerate(b[: N - i]):
            out[i + j] += x * y
    return out


def div(a, b):
    """Power series a / b, b[0] != 0."""
    out = [F(0)] * N
    for k in range(N):
        s = (a[k] if k < len(a) else F(0)) - sum(out[j] * (b[k - j] if k - j < len(b) else F(0)) for j in range(k))
        out[k] = s / b[0]
    return out


def pad(a):
    return [F(x) for x in a] + [F(0)] * (N - len(a))


def neg(a):
    return [c * (-1) ** k for k, c in enumerate(a)]


def log_series(f):
    """g = log f for f[0] = 1, from f g' = f'."""
    fp = [(k + 1) * f[k + 1] for k in range(N - 1)] + [F(0)]
    gp = div(fp, f)
    return [F(0)] + [gp[k - 1] / k for k in range(1, N)]


def explicit_rk(A, b):
    """R(z) = 1 + sum_k z^{k+1} b^T A^k 1 for an explicit method."""
    s = len(b)
    v, R = [F(1)] * s, [F(1)]
    for _ in range(N - 1):
        R.append(sum(F(b[i]) * v[i] for i in range(s)))
        v = [sum(F(A[i][j]) * v[j] for j in range(s)) for i in range(s)]
    return pad(R[:N])


METHODS = {
    "AdvectionEE (Euler)": explicit_rk([[0]], [1]),
    "AdvectionRK2 (explicit midpoint)": explicit_rk([[0, 0], [F(1, 2), 0]], [0, 1]),
    "AdvectionRK4": explicit_rk(
        [[0, 0, 0, 0], [F(1, 2), 0, 0, 0], [0, F(1, 2), 0, 0], [0, 0, 1, 0]], [F(1, 6), F(1, 3), F(1, 3), F(1, 6)]
    ),
    # R(z) = (1 + z/2) / (1 - z/2)
    "implicit midpoint (1-stage Gauss)": div(pad([1, F(1, 2)]), pad([1, F(-1, 2)])),
    # R(z) = (1 + z/2 + z^2/12) / (1 - z/2 + z^2/12)
    "2-stage Gauss": div(pad([1, F(1, 2), F(1, 12)]), pad([1, F(-1, 2), F(1, 12)])),
}


def leading(series, var, imag=False):
    """First nonzero term of sum c_k (i var)^k (imag=True) or sum c_k var^k, as a string."""
    for k, c in enumerate(series):
        if k == 0 or c == 0:
            continue
        if imag:
            ik = [1, 1j, -1, -1j][k % 4]
            if ik.imag:
                continue  # odd powers of i are imaginary; Q is even so these vanish anyway
            c = c * int(ik.real)
        return f"{'+' if c > 0 else '-'}{abs(c)} {var}^{k}"
    return "0"


def phase(R):
    g = log_series(R)
    # Im of sum g_k (iy)^k: contributions from odd k, with i^k = i (k = 1 mod 4) or -i (k = 3 mod 4)
    im = [F(0)] * N
    for k in range(1, N, 2):
        im[k] = g[k] * (1 if k % 4 == 1 else -1)
    im[1] -= 1  # subtract y
    for k, c in enumerate(im):
        if c != 0:
            return f"{'+' if c > 0 else '-'}{abs(c)} y^{k}"
    return "0"


if __name__ == "__main__":
    print(f"{'method':36s} {'|R(iy)|^2-1':>16s} {'arg R(iy)-y':>16s} {'R(x)R(-x)-1':>16s}")
    for name, R in METHODS.items():
        Q = mul(R, neg(R))
        print(f"{name:36s} {leading(Q, 'y', imag=True):>16s} {phase(R):>16s} {leading(Q, 'x'):>16s}")
