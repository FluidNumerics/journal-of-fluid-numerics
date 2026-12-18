"""Where does the loss of area (volume) preservation come from: the interpolant or the integrator?

2D incompressible flow is Hamiltonian (H = psi), so the exact trajectory map of a divergence-free field preserves
area, and a symplectic integrator (implicit midpoint) preserves it for the discrete map too. This script crosses

    fields       exact (analytic), linear (= XLinear, A-grid point values), rt0 (= CGrid_Velocity on flux data),
                 comp3 (cubic B-spline per component of flux data), psi5 (quintic spline of rebuilt streamfunction)
    integrators  RK2 (= AdvectionRK2), RK4 (= AdvectionRK4), IMP (implicit midpoint, Newton to TOL)

at h = 1 km, 256 particles, 30 days, dt = 4, 16, 64 min, and records along each discrete path

    lnJ_map   sum over steps of log det(D Phi_step): the log area change of the discrete map. D Phi_step is a
              central difference of the one-step map with offsets EPS (re-seeded around the particle each step,
              so the one-step map is near-identity and the difference is accurate).
    lnJ_div   trapezoid integral of div(I_h u) at the particle: the part the interpolated field itself imposes.

The patch measure assumes the one-step map is differentiable. With a discontinuous field (rt0) the RK one-step map
is itself discontinuous (stages on either side of a face get different tangential velocities) and can tear or fold
a finite patch, which an infinitesimal patch cannot see. So a second measure follows finite material circles:

    circle    NC circles of radius R_C (well below h) with NV vertices, advected for T_C; ln(A/A0) of the
              shoelace area. The exact field gives the polygon-discretization baseline.

usage: [NPROC=..] run_volume.py -> volume_results.json
"""

import json
import os
import time
from multiprocessing import Pool

import numpy as np

from eddies import velocity
from integrators import implicit_midpoint_newton, rk2, rk4
from interp import fd_divergence, gridded_velocity
from run_rk2_rk4 import T_SPACE, X0, Y0

RES = 1e3
FIELDS = ["exact", "linear", "rt0", "comp3", "psi5"]
SCHEMES = ["RK2", "RK4", "IMP"]
DTS = [240, 960, 3840]
EPS = 1.0  # [m] patch offset for smooth fields
EPS_ROUGH = 0.01  # [m] also run for the C0 / discontinuous fields
NC, NV, R_C, T_C = 64, 2000, 250.0, 2 * 86400.0
TOL, MAXIT, HJ = 5e-11, 60, 1.0


def field(name):
    if name == "exact":
        return velocity("gaussian")
    return gridded_velocity(name, res=RES)


def step(vel, scheme, t, x, y, dt):
    if scheme == "RK2":
        return rk2(vel, t, x, y, dt) + (0, 0)
    if scheme == "RK4":
        return rk4(vel, t, x, y, dt) + (0, 0)
    x1, y1, it, conv = implicit_midpoint_newton(vel, t, x, y, dt, TOL, MAXIT, HJ)
    return x1, y1, int((~conv).sum()), int(it.sum())


def circle_task(args):
    name, scheme, dt = args
    vel = field(name)
    th = np.linspace(0, 2 * np.pi, NV, endpoint=False)
    cx, cy = X0[:NC], Y0[:NC]
    x = (cx[:, None] + R_C * np.cos(th)[None, :]).ravel()
    y = (cy[:, None] + R_C * np.sin(th)[None, :]).ravel()

    def area(x, y):
        x, y = x.reshape(NC, NV), y.reshape(NC, NV)
        return 0.5 * np.abs(np.sum(x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y, 1))

    a0 = area(x, y)
    n = int(round(T_C / dt))
    unconv = 0
    tic = time.perf_counter()
    for k in range(n):
        x, y, u, _ = step(vel, scheme, k * dt, x, y, dt)
        unconv += u
    return {"kind": "circle", "field": name, "scheme": scheme, "dt": dt, "lnA": np.log(area(x, y) / a0).tolist(),
            "unconverged": unconv, "wall": time.perf_counter() - tic}


def task(args):
    if args[0] == "circle":
        return circle_task(args[1:])
    name, scheme, dt, eps = args
    vel = field(name)
    n = int(round(T_SPACE / dt))
    dt = T_SPACE / n
    x, y = X0.copy(), Y0.copy()
    npart = len(x)
    off = np.array([[0, 0], [eps, 0], [-eps, 0], [0, eps], [0, -eps]], float)
    lnj_map = np.zeros(npart)
    lnj_div = np.zeros(npart)
    lnj_map_max = np.zeros(npart)
    unconv = 0
    iters = 0
    div0 = fd_divergence(vel, x, y) if name != "exact" else np.zeros(npart)
    tic = time.perf_counter()
    for k in range(n):
        X = (x[None, :] + off[:, 0:1]).ravel()
        Y = (y[None, :] + off[:, 1:2]).ravel()
        X1, Y1, u_, it_ = step(vel, scheme, k * dt, X, Y, dt)
        unconv += u_
        iters += it_
        X1, Y1 = X1.reshape(5, npart), Y1.reshape(5, npart)
        a = (X1[1] - X1[2]) / (2 * eps)
        b = (X1[3] - X1[4]) / (2 * eps)
        c = (Y1[1] - Y1[2]) / (2 * eps)
        d = (Y1[3] - Y1[4]) / (2 * eps)
        lnj_map += np.log(np.abs(a * d - b * c))
        lnj_map_max = np.maximum(lnj_map_max, np.abs(lnj_map))
        x, y = X1[0], Y1[0]
        div1 = fd_divergence(vel, x, y) if name != "exact" else np.zeros(npart)
        lnj_div += 0.5 * dt * (div0 + div1)
        div0 = div1
    return {"kind": "patch", "eps": eps, "field": name, "scheme": scheme, "dt": dt, "lnJ_map": lnj_map.tolist(), "lnJ_map_max": lnj_map_max.tolist(),
            "lnJ_div": lnj_div.tolist(), "x": x.tolist(), "y": y.tolist(), "unconverged": unconv,
            "newton_iters": iters, "wall": time.perf_counter() - tic}


if __name__ == "__main__":
    tasks = [(f, s_, dt, EPS) for f in FIELDS for s_ in SCHEMES for dt in DTS]
    tasks += [(f, s_, dt, EPS_ROUGH) for f in ("linear", "rt0") for s_ in SCHEMES for dt in DTS]
    tasks += [("circle", f, s_, dt) for f in FIELDS for s_ in SCHEMES for dt in DTS]
    w = {"RK2": 2, "RK4": 4, "IMP": 25}

    def cost(t):
        if t[0] == "circle":
            return w[t[2]] / t[3] * NV * NC / 256 * T_C / T_SPACE * (6 if t[1] == "psi5" else 1)
        return 5 * w[t[1]] / t[2] * (6 if t[0] == "psi5" else 1)

    tasks.sort(key=lambda t: -cost(t))
    out = []
    tic = time.perf_counter()
    with Pool(int(os.environ.get("NPROC", os.cpu_count()))) as pool:
        for r in pool.imap_unordered(task, tasks):
            out.append(r)
            v = r["lnA"] if r["kind"] == "circle" else r["lnJ_map"]
            print(f"[{time.perf_counter() - tic:6.0f}s] {len(out)}/{len(tasks)} {r['kind']} {r['field']} {r['scheme']} "
                  f"dt={r['dt']} eps={r.get('eps', '-')} rms={np.sqrt(np.mean(np.square(v))):.2e} "
                  f"unconv={r['unconverged']} wall={r['wall']:.0f}", flush=True)
    json.dump(out, open("volume_results.json", "w"))
