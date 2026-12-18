"""Which length sets the Courant number C = |u| dt / h_? in the order-reduction argument?

Candidates: grid (data) spacing, knot spacing of the piecewise polynomial, stencil width, or the flow scale L.

Experiments (all steady Gaussian eddy, A-grid point values, 64 particles, 30 days, RK2 and RK4 at
dt = 15 s * 2^m, m = 0..8, each against RK4 at 3.75 s on the same interpolated field):
    exp1  vary h at fixed L = 30 km:         h = 0.5, 1, 2, 4 km;  bilinear, keys
    exp2  vary L at fixed h = 1 km:          L = 15, 60 km (omega0 * L fixed, so peak |u| fixed); bilinear, keys
    exp3  same knots, wider stencil:         h = 1, 2 km; cubic Hermite with 4th- and 6th-order FD slopes
                                             (keys = Hermite with 2nd-order slopes: 4/6/8-point stencils, all C1, knots on grid)
    exp4  same data, finer knots:            data at h = 2 km, quintic-spline upsampled to h/m (m = 2, 4), bilinear there

Per run we also log knot crossings per step (|d floor(x/hk)| + |d floor(y/hk)|, a lower bound).

usage: NPROC=46 python run_courant.py   ->  courant_results.json
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.interpolate import RectBivariateSpline

DAY = 86400.0
T = 30 * DAY
L_REF = 30e3
OMEGA_REF = 2 * np.pi / DAY
NPART = 64
DTS = [15.0 * 2**m for m in range(9)]
DT_REF = 3.75

SLOPES = {  # centred FD weights for h * f'(x_j), offsets -R..R
    "keys": [-0.5, 0.0, 0.5],
    "herm4": [1 / 12, -2 / 3, 0.0, 2 / 3, -1 / 12],
    "herm6": [-1 / 60, 3 / 20, -3 / 4, 0.0, 3 / 4, -3 / 20, 1 / 60],
}


def eddy(L):
    om0 = OMEGA_REF * L_REF / L  # keeps peak speed om0 * L * e^{-1/2} = 1.32 m/s
    D = 200e3 * max(1.0, L / L_REF)
    c = D / 2

    def vel(x, y):
        w = om0 * np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2 * L**2))
        return w * (y - c), -w * (x - c)

    return vel, D, c, om0


def weights(kind, s):
    """1D kernel weights (npart, W) and the offset of the first weight."""
    if kind == "bilinear":
        return np.stack([1 - s, s], -1), 0
    c = np.array(SLOPES[kind])
    R = (len(c) - 1) // 2
    off = np.arange(-R, R + 2)  # offsets -R .. R+1
    w = np.zeros(s.shape + (len(off),))
    H00 = 2 * s**3 - 3 * s**2 + 1
    H01 = -2 * s**3 + 3 * s**2
    H10 = s**3 - 2 * s**2 + s
    H11 = s**3 - s**2
    w[..., R] += H00
    w[..., R + 1] += H01
    for l, cl in enumerate(c):
        w[..., l] += H10 * cl  # slope at j uses f_{j-R+l}  -> index l
        w[..., l + 1] += H11 * cl  # slope at j+1 uses f_{j+1-R+l} -> index l+1
    return w, -R


def make_interp(kind, U, V, h):
    n = U.shape[0]

    def F(x, y):
        gx, gy = x / h, y / h
        ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int)
        wx, o = weights(kind, gx - ix)
        wy, _ = weights(kind, gy - iy)
        W = wx.shape[-1]
        r = np.arange(W) + o
        I = np.clip(ix[:, None] + r, 0, n - 1)
        J = np.clip(iy[:, None] + r, 0, n - 1)
        w2 = wx[:, :, None] * wy[:, None, :]
        Ug = U[I[:, :, None], J[:, None, :]]
        Vg = V[I[:, :, None], J[:, None, :]]
        return (w2 * Ug).sum((1, 2)), (w2 * Vg).sum((1, 2))

    return F


def build(task):
    vel, D, c, om0 = eddy(task["L"])
    h = task["h"]
    xs = np.linspace(0, D, int(round(D / h)) + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    U, V = vel(X, Y)
    m = task.get("up", 1)
    if m > 1:  # quintic upsample of the h-data to h/m, then bilinear there
        xf = np.linspace(0, D, int(round(D / (h / m))) + 1)
        U = RectBivariateSpline(xs, xs, U, kx=5, ky=5)(xf, xf)
        V = RectBivariateSpline(xs, xs, V, kx=5, ky=5)(xf, xf)
        return make_interp(task["interp"], U, V, h / m), h / m, c, om0
    return make_interp(task["interp"], U, V, h), h, c, om0


def step(F, x, y, dt, scheme):
    if scheme == "RK2":
        u1, v1 = F(x, y)
        u2, v2 = F(x + 0.5 * dt * u1, y + 0.5 * dt * v1)
        return x + dt * u2, y + dt * v2
    u1, v1 = F(x, y)
    u2, v2 = F(x + 0.5 * dt * u1, y + 0.5 * dt * v1)
    u3, v3 = F(x + 0.5 * dt * u2, y + 0.5 * dt * v2)
    u4, v4 = F(x + dt * u3, y + dt * v3)
    return x + dt / 6 * (u1 + 2 * u2 + 2 * u3 + u4), y + dt / 6 * (v1 + 2 * v2 + 2 * v3 + v4)


def integrate(F, x0, y0, dt, scheme, hk, Tend):
    x, y = x0.copy(), y0.copy()
    n = int(round(Tend / dt))
    cross_sum, ge2 = 0.0, 0
    for _ in range(n):
        xn, yn = step(F, x, y, dt, scheme)
        k = np.abs(np.floor(xn / hk) - np.floor(x / hk)) + np.abs(np.floor(yn / hk) - np.floor(y / hk))
        cross_sum += k.sum()
        ge2 += int((k >= 2).sum())
        x, y = xn, yn
    tot = n * len(x0)
    return x, y, cross_sum / tot, ge2 / tot


def run(task):
    F, hk, c, om0 = build(task)
    rng = np.random.default_rng(1)
    L = task["L"]
    th = rng.uniform(0, 2 * np.pi, NPART)
    r0 = rng.uniform(0.2 * L, 2.0 * L, NPART)
    x0, y0 = c + r0 * np.cos(th), c + r0 * np.sin(th)
    Tend = task.get("T", T)
    xr, yr, _, _ = integrate(F, x0, y0, DT_REF, "RK4", hk, Tend)
    out = dict(task, hk=hk, om0=om0, runs=[])
    for scheme in ("RK2", "RK4"):
        for dt in DTS:
            x, y, cps, f2 = integrate(F, x0, y0, dt, scheme, hk, Tend)
            e = float(np.sqrt(np.mean((x - xr) ** 2 + (y - yr) ** 2)))
            out["runs"].append(dict(scheme=scheme, dt=dt, eT=e, cross_per_step=cps, frac_ge2=f2))
    print(task, flush=True)
    return out


def tasks():
    t = []
    for h in (0.5e3, 1e3, 2e3, 4e3):
        for k in ("bilinear", "keys"):
            t.append(dict(exp="exp1", L=30e3, h=h, interp=k))
    for L in (15e3, 60e3):
        for k in ("bilinear", "keys"):
            t.append(dict(exp="exp2", L=L, h=1e3, interp=k))
    for h in (1e3, 2e3):
        for k in ("herm4", "herm6"):
            t.append(dict(exp="exp3", L=30e3, h=h, interp=k))
    for m in (2, 4):
        t.append(dict(exp="exp4", L=30e3, h=2e3, interp="bilinear", up=m))
    return t


if __name__ == "__main__":
    ts = tasks()
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        ts = [dict(t, T=0.25 * DAY) for t in ts]
    # longest first: fine grids and the 8-point stencil
    ts.sort(key=lambda t: -(t.get("up", 1) ** 2 / t["h"] ** 2 + (t["interp"] == "herm6") * 1e-6))
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        res = p.map(run, ts, chunksize=1)
    out = "courant_results_smoke.json" if len(sys.argv) > 1 else "courant_results.json"
    json.dump(res, open(out, "w"))
