"""Tables and figure for Q3 from q3_results.json (run_q3.py).

usage: analyze_q3.py > q3_analysis.txt ; writes ../paper/fig_q3.pdf
"""

import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eddies import XC0, YC0, exact
from interp import Q3_KINDS
from run_rk2_rk4 import DT_REF, T_SPACE

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
COL = {"RK2": BLUE, "RK4": ORANGE}
NAME = {"rt0": r"RT$_0$ = C-grid ($C^{-1}$, div-free)", "comp3": r"cubic per component ($C^2$)",
        "psi3": r"cubic $\psi$ ($C^1$, div-free)", "psi5": r"quintic $\psi$ ($C^3$, div-free)"}
KSM = {"rt0": -1, "comp3": 2, "psi3": 1, "psi5": 3}
EVAL_US = None
UMAX = 1.32

D = json.load(open("q3_results.json"))
X0, Y0 = np.array(D["X0"]), np.array(D["Y0"])
R0 = np.hypot(X0 - XC0, Y0 - YC0)
XE = exact("gaussian", X0, Y0, T_SPACE)


def stat(e):
    return float(np.sqrt(np.mean(np.asarray(e) ** 2)))


def dist(a, b):
    return np.hypot(a[0] - b[0], a[1] - b[1])


S = defaultdict(dict)
J = {}
for r in D["runs"]:
    if r["exp"] == "space":
        S[(r["res"], r["interp"])][(r["scheme"], r["dt"])] = (np.array(r["x"]), np.array(r["y"]))
    else:
        J[(r["res"], r["interp"])] = r

ress = sorted({k[0] for k in S})
summary = {}
print("=== per (h, interpolant): floor, reference radial drift, divergence, ln J")
print(f"{'h':>4s} {'interp':6s} | {'eI RMS [m]':>10s} {'radial [m]':>10s} | {'div/w0 RMS':>10s} {'max':>9s} | "
      f"{'lnJ(T) RMS':>10s} {'max|lnJ|':>9s}")
for res in ress:
    for k in Q3_KINDS:
        ref = S[(res, k)][("RK4", DT_REF)]
        floor = stat(dist(ref, XE))
        radial = stat(np.hypot(ref[0] - XC0, ref[1] - YC0) - R0)
        j = J[(res, k)]
        summary[(res, k)] = {"floor": floor, "radial": radial}
        print(f"{res / 1e3:4.0f} {k:6s} | {floor:10.3g} {radial:10.3g} | {j['div_rms']:10.2e} {j['div_max']:9.2e} | "
              f"{stat(j['lnJ']):10.2e} {np.max(j['lnJ_max']):9.2e}")

print("\n=== distance between references (RMS m), and to the A-grid point-value cubic B-spline is not comparable")
for res in ress:
    line = []
    for a in Q3_KINDS:
        for b in Q3_KINDS:
            if a < b:
                line.append(f"{a}-{b} {stat(dist(S[(res, a)][('RK4', DT_REF)], S[(res, b)][('RK4', DT_REF)])):.3g}")
    print(f"h={res / 1e3:.0f} km: " + "  ".join(line))

print("\n=== RMS eT [m] vs dt, RK4/RK2 ratio")
for res in ress:
    for k in Q3_KINDS:
        runs = S[(res, k)]
        ref = runs[("RK4", DT_REF)]
        dts = sorted(dt for s, dt in runs if s == "RK2")
        tab = {dt: {s: stat(dist(runs[(s, dt)], ref)) for s in ("RK2", "RK4")} for dt in dts}
        summary[(res, k)].update(tab=tab, dts=dts)
        print(f"h={res / 1e3:.0f} km {k:6s} " + "  ".join(
            f"{dt}s:{tab[dt]['RK2']:.2g}/{tab[dt]['RK4']:.2g}" for dt in dts))

print("\n=== least-squares observed order (dt 15 s - 8 min; 1-16 min where the predicted order is 4)")
for res in ress:
    out = []
    for k in Q3_KINDS:
        sm = summary[(res, k)]
        for s, p in (("RK2", 2), ("RK4", 4)):
            pe = min(p, KSM[k] + 2)
            lo, hi = (60, 960) if pe == 4 else (15, 480)
            d = np.array([dt for dt in sm["dts"] if lo <= dt <= hi], float)
            e = np.array([sm["tab"][dt][s] for dt in d])
            sl = np.polyfit(np.log(d), np.log(e), 1)[0]
            sm["p_" + s] = sl
            out.append(f"{k}-{s} {sl:.2f} (pred {pe})")
    print(f"h={res / 1e3:.0f} km: " + "  ".join(out))

print("\n=== evaluations per particle to reach RMS eT <= tol")
for tol in (1000.0, 100.0, 10.0, 1.0, 0.1):
    print(f"tol = {tol} m")
    for res in ress:
        for k in Q3_KINDS:
            sm = summary[(res, k)]
            out = []
            for s, nev in (("RK2", 2), ("RK4", 4)):
                dts = np.array(sm["dts"], float)
                e = np.array([sm["tab"][d][s] for d in sm["dts"]])
                ok = np.where(e <= tol)[0]
                if len(ok) == 0:
                    out.append(np.nan)
                    continue
                j = ok.max()
                if j + 1 < len(dts) and e[j + 1] > tol:
                    dt_tol = np.exp(np.interp(np.log(tol), np.log([e[j], e[j + 1]]), np.log([dts[j], dts[j + 1]])))
                else:
                    dt_tol = dts[j]
                out.append(nev * T_SPACE / dt_tol)
            print(f"  h={res / 1e3:.0f}km {k:6s} RK2 {out[0]:10.3g}  RK4 {out[1]:10.3g}  RK4/RK2 {out[1] / out[0]:5.2f}")

print("\n=== wall time of the RK4 reference run [s] (same 256 particles, 691200 steps)")
for res in ress:
    print(f"h={res / 1e3:.0f} km " + "  ".join(
        f"{k} {[r for r in D['runs'] if r['exp'] == 'space' and r['res'] == res and r['interp'] == k and r['dt'] == DT_REF][0]['wall']:.0f}"
        for k in Q3_KINDS))

fig, axs = plt.subplots(len(Q3_KINDS), len(ress), figsize=(2.6 * len(ress), 2.3 * len(Q3_KINDS)), sharex=True, sharey="row")
for a, k in enumerate(Q3_KINDS):
    for b, res in enumerate(ress):
        ax = axs[a, b]
        sm = summary[(res, k)]
        dts = np.array(sm["dts"]) / 60
        for s in ("RK2", "RK4"):
            ax.loglog(dts, [sm["tab"][d][s] for d in sm["dts"]], "o-", color=COL[s], lw=2, ms=4, label=s)
        ax.axhline(sm["floor"], color=GREY, ls="--", lw=1.2, label=r"floor $\varepsilon_I$")
        ax.axvline(res / UMAX / 60, color=GREY, ls=":", lw=1.2, label=r"$C_{\max}=1$")
        for s, pnom in (("RK2", 2), ("RK4", 4)):
            pe = min(pnom, KSM[k] + 2)
            d0, e0 = dts[1], sm["tab"][sm["dts"][1]][s] * 0.25
            seg = dts[1:5]
            ax.loglog(seg, e0 * (seg / d0) ** pe, color="k", lw=0.8)
            ax.text(seg[-1], e0 * (seg[-1] / d0) ** pe, f" {pe}", fontsize=7, va="center")
        if a == 0:
            ax.set_title(f"$h$ = {res / 1e3:.0f} km", fontsize=9)
        if b == 0:
            ax.set_ylabel(f"{NAME[k]}\nRMS $\\varepsilon_T$ [m]", fontsize=7)
        if a == len(Q3_KINDS) - 1:
            ax.set_xlabel(r"$\Delta t$ [min]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
axs[0, 0].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout()
os.makedirs("writeup", exist_ok=True)
fig.savefig("../paper/fig_q3.pdf")
