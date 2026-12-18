"""Tables from courant_results.json (run_courant.py): which length controls where the asymptotic order breaks down?

For each task and scheme:
  local slopes  log2(eT(2dt)/eT(dt)) between successive steps
  p_small       least-squares slope over the four smallest steps (15-120 s)
  dt*           first step where eT departs from the small-step power law A dt^p_small by more than a factor 2
  C*_knot       1.32 m/s * dt* / knot spacing;   C*_grid  same with data spacing;   (omega0 dt*)

usage: analyze_courant.py > courant_analysis.txt
"""

import json

import numpy as np

R = json.load(open("courant_results.json"))
UMAX = 1.32
STENCIL = {"bilinear": 2, "keys": 4, "herm4": 6, "herm6": 8}


def label(t):
    s = f"{t['exp']} {t['interp']:8s} L={t['L'] / 1e3:4.0f}km h={t['h'] / 1e3:3.1f}km"
    if t.get("up", 1) > 1:
        s += f" up{t['up']}"
    return s


def onset(dts, e, p, A, fac=2.0):
    for d, v in zip(dts, e):
        if abs(np.log(v / (A * d**p))) > np.log(fac):
            return d
    return None


order = {"exp1": 0, "exp2": 1, "exp3": 2, "exp4": 3}
R.sort(key=lambda t: (order[t["exp"]], t["interp"], t["L"], t["h"], t.get("up", 1)))
for scheme in ("RK4", "RK2"):
    print(f"\n===== {scheme} =====")
    print(f"{'task':44s} {'hk':>5s} {'sten':>4s} {'p_small':>7s} {'dt*':>6s} {'C*knot':>6s} {'C*grid':>6s} {'w0dt*':>6s}   local slopes (15s->64min)")
    for t in R:
        runs = [r for r in t["runs"] if r["scheme"] == scheme]
        dts = np.array([r["dt"] for r in runs])
        e = np.array([r["eT"] for r in runs])
        p, lnA = np.polyfit(np.log(dts[:4]), np.log(e[:4]), 1)
        ds = onset(dts, e, p, np.exp(lnA))
        sl = np.log2(e[1:] / e[:-1])
        st = STENCIL[t["interp"]] * (1 if t.get("up", 1) == 1 else 1)
        if ds is None:
            cs = "  >max"
            ck = cg = wd = float("nan")
        else:
            cs = f"{ds / 60:6.1f}"
            ck, cg, wd = UMAX * ds / t["hk"], UMAX * ds / t["h"], t["om0"] * ds
        print(f"{label(t):44s} {t['hk'] / 1e3:5.2f} {st:4d} {p:7.2f} {cs} {ck:6.2f} {cg:6.2f} {wd:6.3f}   "
              + " ".join(f"{x:5.2f}" for x in sl))

print("\n===== eT (m), RK4 =====")
dts = [r["dt"] for r in R[0]["runs"] if r["scheme"] == "RK4"]
print(f"{'task':44s} " + " ".join(f"{d / 60:>8.2f}" for d in dts))
for t in R:
    e = [r["eT"] for r in t["runs"] if r["scheme"] == "RK4"]
    print(f"{label(t):44s} " + " ".join(f"{x:8.2g}" for x in e))

print("\n===== knot crossings per step, RK4 (mean | fraction of steps with >= 2) =====")
for t in R:
    rr = [r for r in t["runs"] if r["scheme"] == "RK4"]
    print(f"{label(t):44s} " + " ".join(f"{r['cross_per_step']:5.2f}|{r['frac_ge2']:4.2f}" for r in rr))
