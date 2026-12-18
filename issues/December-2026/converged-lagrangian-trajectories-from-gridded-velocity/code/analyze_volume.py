"""Tables from volume_results.json (run_volume.py): where particles lose area, interpolant or integrator.

usage: analyze_volume.py > volume_analysis.txt
"""

import json

import numpy as np

R = json.load(open("volume_results.json"))
FIELDS = ["exact", "linear", "rt0", "comp3", "psi5"]
SCHEMES = ["RK2", "RK4", "IMP"]
DTS = [240, 960, 3840]


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def get(kind, f, s, dt, eps=None):
    for r in R:
        if r["kind"] == kind and r["field"] == f and r["scheme"] == s and abs(r["dt"] - dt) < 1e-6:
            if eps is None or r.get("eps") == eps:
                return r


for eps in (1.0, 0.01):
    print(f"\n=== infinitesimal patches, eps = {eps} m, 30 days: RMS over 256 paths of")
    print("    map = ln J of the discrete map;  div = int div(I_h u) dt (interpolant);  map-div = integrator")
    print(f"{'field':7s} {'scheme':4s} " + " ".join(f"{'dt=' + str(d // 60) + 'min':>32s}" for d in DTS))
    for f in FIELDS:
        for s in SCHEMES:
            cells = []
            for dt in DTS:
                r = get("patch", f, s, dt, eps)
                if r is None:
                    cells.append(f"{'-':>32s}")
                    continue
                m, d = np.array(r["lnJ_map"]), np.array(r["lnJ_div"])
                cells.append(f"{rms(m):9.1e} {rms(d):9.1e} {rms(m - d):9.1e}" + (f"*{r['unconverged']}" if r["unconverged"] else "  "))
            print(f"{f:7s} {s:4s} " + " ".join(cells))

print("\n=== finite material circles (radius 250 m, 2000 vertices, 64 circles), 2 days: RMS and max |ln(A/A0)|")
print(f"{'field':7s} {'scheme':4s} " + " ".join(f"{'dt=' + str(d // 60) + 'min':>22s}" for d in DTS))
for f in FIELDS:
    for s in SCHEMES:
        cells = []
        for dt in DTS:
            r = get("circle", f, s, dt)
            a = np.abs(r["lnA"])
            cells.append(f"{rms(a):9.1e} {a.max():9.1e}" + (f"*{r['unconverged']}" if r["unconverged"] else "  "))
        print(f"{f:7s} {s:4s} " + " ".join(cells))
print("\n* = number of particle-steps where Newton did not reach tolerance")

# --- trajectory error of each integrator (patch runs, eps = 1 m) against each field's RK4 reference at 3.75 s
from eddies import XC0, YC0, exact  # noqa: E402
from run_rk2_rk4 import T_SPACE, X0, Y0  # noqa: E402

q3 = json.load(open("q3_results.json"))["runs"]
rk = json.load(open("rk2_rk4_results.json"))["runs"]


def _ref(f):
    if f == "exact":
        return exact("gaussian", X0, Y0, T_SPACE)
    pool = rk if f == "linear" else q3
    r = next(r for r in pool if r.get("interp") == f and r.get("res") == 1000.0 and r.get("dt") == 3.75)
    return np.array(r["x"]), np.array(r["y"])


print("\n=== trajectory error after 30 days vs each field's RK4 reference (3.75 s): RMS eT [radial part], m")
print(f"{'field':7s} {'scheme':4s} " + " ".join(f"{'dt=' + str(d // 60) + 'min':>22s}" for d in DTS))
for f in FIELDS:
    xr, yr = _ref(f)
    rr = np.hypot(xr - XC0, yr - YC0)
    for s in SCHEMES:
        cells = []
        for d in DTS:
            r = get("patch", f, s, d, 1.0)
            x, y = np.array(r["x"]), np.array(r["y"])
            e = np.sqrt(np.mean((x - xr) ** 2 + (y - yr) ** 2))
            rad = np.sqrt(np.mean((np.hypot(x - XC0, y - YC0) - rr) ** 2))
            cells.append(f"{e:10.3g} [{rad:9.3g}]")
        print(f"{f:7s} {s:4s} " + " ".join(cells))
