"""Does a smoother interpolant restore integrator order, and how far does the trajectory-error floor drop?

Gaussian eddy, 30 days, particles at r0 = 0.5, 1, 1.5, 2 L.
MESH=structured (default; interp.py interpolants) or MESH=unstructured (uinterp.py, jittered Delaunay mesh).
  floor:  |X_ref(interp) - X_exact|, X_ref = RK4 at dt_ref on the interpolated field (pure interpolation error).
  order:  |X(scheme, dt) - X_ref(interp)| for RK4 and DGiT Lobatto N=3 (frozen Jacobian), same interpolated field.
"""

import json
import os
import sys
import time

import numpy as np

from dgit import DGiT, advection_rhs
from eddies import DAY, L, XC0, YC0, exact
from integrators import rk4
from interp import KINDS, gridded_velocity
from uinterp import UKINDS, mesh_velocity

MESH = os.environ.get("MESH", "structured")

R0 = np.array([0.5, 1.0, 1.5, 2.0]) * L
T_END = 30 * DAY
DT_REF = 60.0
DTS = [300, 600, 1200, 2400, 4800, 9600]
LOB3 = DGiT(3, "lobatto")


NONCONV = {"steps": 0}  # Newton failures (particle-steps) in the most recent integrate() call


def integrate(vel, scheme, dt):
    NONCONV["steps"] = 0
    x, y = XC0 + R0, YC0 + 0 * R0
    n = int(round(T_END / dt))
    f = advection_rhs(vel)
    for k in range(n):
        if scheme == "RK4":
            x, y = rk4(vel, k * dt, x, y, dt)
        else:
            s, _, conv = LOB3.step(f, k * dt, np.stack([x, y], 1), dt, 1e-7, 50, np.array([1.0, 1.0]), "frozen")
            NONCONV["steps"] += int((~conv).sum())  # e.g. discontinuous (face-constant) fields
            x, y = s[:, 0], s[:, 1]
    return x, y


def main(resolutions):
    xe, ye = exact("gaussian", XC0 + R0, YC0 + 0 * R0, T_END)
    out = []
    for res in resolutions:
        for kind in (UKINDS if MESH == "unstructured" else KINDS):
            vel = mesh_velocity(kind, res=res) if MESH == "unstructured" else gridded_velocity(kind, res=res)
            tic = time.perf_counter()
            xr, yr = integrate(vel, "RK4", DT_REF)
            xr2, yr2 = integrate(vel, "RK4", 2 * DT_REF)
            floor = np.hypot(xr - xe, yr - ye)
            ref_err = np.hypot(xr - xr2, yr - yr2)  # reference's own time error (~16x its actual error)
            row = {"res": res, "interp": kind, "floor_m": floor.tolist(), "ref_selfcheck_m": ref_err.tolist(), "runs": {}}
            print(f"\nh={res / 1e3:.0f} km  {kind:9s} floor |X_ref - X_exact| [m] = "
                  + " ".join(f"{e:9.3g}" for e in floor) + f"   (ref dt=60 vs 120: {ref_err.max():.1e} m)", flush=True)
            if res == 1e3:
                for scheme in ("RK4", "LOB3f"):
                    errs = []
                    for dt in DTS:
                        x, y = integrate(vel, scheme, dt)
                        e = np.hypot(x - xr, y - yr)
                        errs.append(e)
                        row["runs"][f"{scheme}_{dt}"] = e.tolist()
                        if NONCONV["steps"]:
                            row["runs"][f"{scheme}_{dt}_nonconverged_particle_steps"] = NONCONV["steps"]
                            print(f"  {scheme} dt={dt}: Newton did not converge in {NONCONV['steps']} particle-steps", flush=True)
                    errs = np.array(errs)  # (ndt, npart)
                    print(f"  {scheme:5s} |X - X_ref| at r0=L [m] by dt " + " ".join(f"{d:>8d}" for d in DTS))
                    print(f"  {'':5s} {'':27s}" + " ".join(f"{e:8.2g}" for e in errs[:, 1]))
                    slopes = np.log2(np.maximum(errs[1:, 1], 1e-12) / np.maximum(errs[:-1, 1], 1e-12))
                    print(f"  {'':5s} {'observed order':27s}" + "         " + " ".join(f"{s:8.2f}" for s in slopes), flush=True)
            print(f"  ({time.perf_counter() - tic:.0f} s)", flush=True)
            out.append(row)
    json.dump(out, open(f"interp_results_{MESH}.json", "w"), indent=1)


if __name__ == "__main__":
    main([float(r) * 1e3 for r in sys.argv[1:]] or [1e3, 2e3, 4e3])
