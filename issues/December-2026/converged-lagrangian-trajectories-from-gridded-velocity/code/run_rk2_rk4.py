"""RK2 vs RK4 on interpolated velocity fields: does interpolant smoothness make RK4's extra cost pointless?

Hypothesis: an interpolant that is C^k (jump in D^{k+1}u across cell edges) caps the observed order of any
one-step method at min(p, k+2) while each step crosses at most one cell edge (Courant number |u|dt/h < 1).
Parcels' XLinear is C^0, so RK2 and RK4 should both converge at second order and RK4's two extra velocity
evaluations per step buy only a smaller constant.

Experiments (all numpy, same interpolants as interp.py; RK2 is explicit midpoint = parcels AdvectionRK2):

  space   Steady Gaussian eddy sampled on a grid of spacing h in {1, 2, 4} km, 30 days, ensemble of NP
          particles. Interpolants linear (C0), keys (C1), bspline3 (C2). For each (h, interp, scheme, dt):
          trajectories are stored so that the self-convergence differences |Y_dt - Y_dt/2| can be formed,
          and the error against a fine-dt RK4 reference on the same interpolated field (time error eT) and
          against the exact trajectory (total error) are recorded.

  time    Gaussian eddy translating at constant c, exact in space, sampled in time every DT_S and linearly
          interpolated between snapshots (what Parcels does). Linear-in-time interpolation is C0 in t, with
          kinks at the snapshot times. Steps that divide DT_S never straddle a kink; others do.

usage: [EXPS=space,time] [NPROC=..] run_rk2_rk4.py   -> rk2_rk4_results.json
"""

import json
import os
import time
from multiprocessing import Pool

import numpy as np

from eddies import DAY, L, XC0, YC0, exact, velocity
from integrators import rk2, rk4
from interp import gridded_velocity

NP = 256
rng = np.random.default_rng(1)
R0 = L * rng.uniform(0.2, 2.5, NP)
TH0 = rng.uniform(0, 2 * np.pi, NP)
X0, Y0 = XC0 + R0 * np.cos(TH0), YC0 + R0 * np.sin(TH0)

T_SPACE = 30 * DAY
RES = [1e3, 2e3, 4e3]
INTERPS = os.environ.get("INTERPS", "linear,keys,bspline3").split(",")
DTS = [15 * 2**k for k in range(9)]  # 15 s ... 3840 s
DT_REF = 3.75

T_TIME = 10 * DAY
DT_S = 6 * 3600.0
C = np.array([0.2, 0.1])  # eddy translation velocity [m/s]
DTS_TIME = [60, 120, 240, 480, 900, 1800, 3600]  # all divide DT_S


def integrate(vel, scheme, dt, T, x0=X0, y0=Y0):
    n = int(round(T / dt))
    dt = T / n
    step = rk4 if scheme == "RK4" else rk2
    x, y = x0.copy(), y0.copy()
    for k in range(n):
        x, y = step(vel, k * dt, x, y, dt)
    return x, y


# ------------------------------------------------------------------------- space experiment
def space_task(args):
    res, interp, scheme, dt = args
    vel = gridded_velocity(interp, res=res)
    tic = time.perf_counter()
    x, y = integrate(vel, scheme, dt, T_SPACE)
    return {"exp": "space", "res": res, "interp": interp, "scheme": scheme, "dt": dt,
            "x": x.tolist(), "y": y.tolist(), "wall": time.perf_counter() - tic}


def dispatch(t):
    return t[0](t[1])


# ------------------------------------------------------------------------- time experiment
def translating_vel_snapshots(t, x, y):
    """Translating Gaussian eddy, exact in space, linear interpolation in time between snapshots DT_S apart."""
    m = np.floor(t / DT_S + 1e-12)
    a = t / DT_S - m
    v0 = velocity("gaussian")
    u_a, v_a = v0(0, x - C[0] * m * DT_S, y - C[1] * m * DT_S)
    u_b, v_b = v0(0, x - C[0] * (m + 1) * DT_S, y - C[1] * (m + 1) * DT_S)
    return C[0] + (1 - a) * u_a + a * u_b, C[1] + (1 - a) * v_a + a * v_b


def translating_vel_exact(t, x, y):
    u, v = velocity("gaussian")(0, x - C[0] * t, y - C[1] * t)
    return C[0] + u, C[1] + v


def time_task(args):
    field, scheme, n = args
    vel = translating_vel_snapshots if field == "snap" else translating_vel_exact
    dt = T_TIME / n
    tic = time.perf_counter()
    x, y = integrate(vel, scheme, dt, T_TIME)
    return {"exp": "time", "field": field, "scheme": scheme, "n": n, "dt": dt,
            "x": x.tolist(), "y": y.tolist(), "wall": time.perf_counter() - tic}


if __name__ == "__main__":
    exps = os.environ.get("EXPS", "space,time").split(",")
    tasks = []
    if "space" in exps:
        for res in RES:
            for interp in INTERPS:
                tasks.append((space_task, (res, interp, "RK4", DT_REF)))
                for scheme in ("RK2", "RK4"):
                    for dt in DTS:
                        tasks.append((space_task, (res, interp, scheme, dt)))
    if "time" in exps:
        ns = []
        for dt in DTS_TIME:
            n = int(round(T_TIME / dt))
            ns += [n, n + 1]  # aligned (dt divides DT_S) and misaligned (kinks fall inside steps)
        for field in ("snap", "exact"):
            tasks.append((time_task, (field, "RK4", int(T_TIME / 2.0))))
            for scheme in ("RK2", "RK4"):
                for n in ns:
                    tasks.append((time_task, (field, scheme, n)))
    # longest first (keys is ~4x slower per evaluation)
    def cost(t):
        f, a = t
        return (T_SPACE / a[3] * (4 if a[1] == "keys" else 1)) if f is space_task else a[2]
    tasks.sort(key=lambda t: -cost(t))
    out = []
    tic = time.perf_counter()
    with Pool(int(os.environ.get("NPROC", os.cpu_count()))) as pool:
        for r in pool.imap_unordered(dispatch, tasks):
            out.append(r)
            print(f"[{time.perf_counter() - tic:7.0f}s] {len(out)}/{len(tasks)} "
                  + " ".join(f"{k}={r[k]}" for k in r if k not in ("x", "y")), flush=True)
    json.dump({"X0": X0.tolist(), "Y0": Y0.tolist(), "runs": out}, open(os.environ.get("OUT", "rk2_rk4_results.json"), "w"))
