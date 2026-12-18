"""Q3: is a smooth interpolant that preserves the model's (zero) divergence worth having?

Model data are C-grid face fluxes of the Gaussian eddy built from its streamfunction (interp.flux_data), so the
discrete divergence of every cell vanishes to round-off. Four interpolants see only those fluxes (interp.Q3_KINDS):
rt0 (= CGrid_Velocity), comp3 (cubic B-spline per component), psi3 / psi5 (cubic / quintic spline of the
streamfunction rebuilt from the fluxes, u = curl psi).

Same protocol as run_rk2_rk4.py (256 particles, 30 days, h = 1, 2, 4 km, RK2/RK4 at 15 s ... 64 min, reference RK4
at 3.75 s on the same interpolated field). In addition, a 'jac' task integrates RK4 at 15 s and accumulates
ln J = int div(I_h u)(Y(t)) dt along each path (trapezoid), the log area change the particles feel (eq:jacobian),
and records the pointwise divergence on random points.

usage: [NPROC=..] run_q3.py -> q3_results.json
"""

import json
import os
import time
from multiprocessing import Pool

import numpy as np

from eddies import DAY, OMEGA0
from integrators import rk4
from interp import Q3_KINDS, fd_divergence, gridded_velocity
from run_rk2_rk4 import DT_REF, DTS, RES, T_SPACE, X0, Y0, integrate

DT_JAC = 15.0


def space_task(args):
    res, kind, scheme, dt = args
    vel = gridded_velocity(kind, res=res)
    tic = time.perf_counter()
    x, y = integrate(vel, scheme, dt, T_SPACE)
    return {"exp": "space", "res": res, "interp": kind, "scheme": scheme, "dt": dt,
            "x": x.tolist(), "y": y.tolist(), "wall": time.perf_counter() - tic}


def jac_task(args):
    res, kind = args
    vel = gridded_velocity(kind, res=res)
    rng = np.random.default_rng(0)
    px = 100e3 + rng.uniform(-70e3, 70e3, 20000)
    py = 100e3 + rng.uniform(-70e3, 70e3, 20000)
    d = fd_divergence(vel, px, py) / OMEGA0
    n = int(round(T_SPACE / DT_JAC))
    x, y = X0.copy(), Y0.copy()
    lnj = np.zeros_like(x)
    lnj_max = np.zeros_like(x)
    div0 = fd_divergence(vel, x, y)
    tic = time.perf_counter()
    for k in range(n):
        x, y = rk4(vel, k * DT_JAC, x, y, DT_JAC)
        div1 = fd_divergence(vel, x, y)
        lnj += 0.5 * DT_JAC * (div0 + div1)
        lnj_max = np.maximum(lnj_max, np.abs(lnj))
        div0 = div1
    return {"exp": "jac", "res": res, "interp": kind, "div_rms": float(np.sqrt(np.mean(d**2))),
            "div_max": float(np.abs(d).max()), "lnJ": lnj.tolist(), "lnJ_max": lnj_max.tolist(),
            "wall": time.perf_counter() - tic}


def dispatch(t):
    return t[0](t[1])


if __name__ == "__main__":
    tasks = []
    for res in RES:
        for kind in Q3_KINDS:
            tasks.append((space_task, (res, kind, "RK4", DT_REF)))
            tasks.append((jac_task, (res, kind)))
            for scheme in ("RK2", "RK4"):
                for dt in DTS:
                    tasks.append((space_task, (res, kind, scheme, dt)))
    per_eval = {"rt0": 1, "comp3": 2, "psi3": 5, "psi5": 6}

    def cost(t):
        f, a = t
        if f is jac_task:
            return T_SPACE / DT_JAC * 5 * per_eval[a[1]]
        return T_SPACE / a[3] * (4 if a[2] == "RK4" else 2) * per_eval[a[1]]

    tasks.sort(key=lambda t: -cost(t))
    out = []
    tic = time.perf_counter()
    with Pool(int(os.environ.get("NPROC", os.cpu_count()))) as pool:
        for r in pool.imap_unordered(dispatch, tasks):
            out.append(r)
            print(f"[{time.perf_counter() - tic:7.0f}s] {len(out)}/{len(tasks)} "
                  + " ".join(f"{k}={r[k]}" for k in ("exp", "res", "interp", "scheme", "dt", "wall") if k in r),
                  flush=True)
    json.dump({"X0": X0.tolist(), "Y0": Y0.tolist(), "runs": out}, open(os.environ.get("OUT", "q3_results.json"), "w"))
