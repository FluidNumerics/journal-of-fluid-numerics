"""Tables and figures from rk2_rk4_results.json (and rk2_rk4_parcels_res1000.json if present).

usage: analyze_rk2_rk4.py  -> printed tables, ../paper/fig_rk2_rk4_space.pdf, ../paper/fig_rk2_rk4_time.pdf
"""

import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eddies import XC0, YC0, exact, omega
from run_rk2_rk4 import C, DT_REF, DT_S, T_SPACE, T_TIME

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
COL = {"RK2": BLUE, "RK4": ORANGE}
NAME = {"cgrid": "C-grid ($C^{-1}$)", "linear": "bilinear ($C^0$)", "keys": "Keys bicubic ($C^1$)", "bspline3": "cubic B-spline ($C^2$)"}
KSM = {"cgrid": -1, "linear": 0, "keys": 1, "bspline3": 2}
UMAX = 1.32  # max eddy speed [m/s], at r = L

D = json.load(open("rk2_rk4_results.json"))
if os.path.exists("rk2_rk4_results_cgrid.json"):
    D["runs"] += json.load(open("rk2_rk4_results_cgrid.json"))["runs"]
X0, Y0 = np.array(D["X0"]), np.array(D["Y0"])
R0 = np.hypot(X0 - XC0, Y0 - YC0)
SPEED = omega("gaussian", R0) * R0


def stat(e):
    return float(np.sqrt(np.mean(e**2)))  # RMS over the ensemble


def pos(r):
    return np.array(r["x"]), np.array(r["y"])


def dist(a, b):
    return np.hypot(a[0] - b[0], a[1] - b[1])


# ------------------------------------------------------------------ space
S = defaultdict(dict)  # (res, interp) -> {(scheme, dt): (x, y)}
for r in D["runs"]:
    if r["exp"] == "space":
        S[(r["res"], r["interp"])][(r["scheme"], r["dt"])] = pos(r)

xe = exact("gaussian", X0, Y0, T_SPACE)
summary = {}
for (res, interp), runs in sorted(S.items()):
    ref = runs[("RK4", DT_REF)]
    floor = dist(ref, xe)
    dts = sorted(dt for s, dt in runs if s == "RK2")
    print(f"\n=== h = {res / 1e3:.0f} km, {interp}: floor eI RMS = {stat(floor):.3g} m (median {np.median(floor):.3g})")
    print(f"{'dt[s]':>6s} {'Cmax':>6s} | {'eT RK2':>9s} {'p':>5s} {'eT RK4':>9s} {'p':>5s} | {'RK4/RK2':>7s} "
          f"| {'|RK2-RK4|':>9s} | {'selfest RK2':>11s} {'selfest RK4':>11s}")
    tab = {}
    for i, dt in enumerate(dts):
        row = {"cmax": UMAX * dt / res}
        for s in ("RK2", "RK4"):
            e = dist(runs[(s, dt)], ref)
            row[s] = stat(e)
            if i > 0:
                row["p_" + s] = np.log2(row[s] / tab[dts[i - 1]][s]) if tab[dts[i - 1]][s] > 0 else np.nan
            # self-convergence estimate of eT(dt) from (dt, dt/2) pair, using measured p from (dt/2, dt/4)... use p=2
            if i > 0:
                d = stat(dist(runs[(s, dt)], runs[(s, dts[i - 1])]))
                row["self_" + s] = d
        row["diff"] = stat(dist(runs[("RK2", dt)], runs[("RK4", dt)]))
        tab[dt] = row
        print(f"{dt:6d} {row['cmax']:6.2f} | {row['RK2']:9.3g} {row.get('p_RK2', np.nan):5.2f} {row['RK4']:9.3g} "
              f"{row.get('p_RK4', np.nan):5.2f} | {row['RK4'] / row['RK2']:7.3f} | {row['diff']:9.3g} | "
              f"{row.get('self_RK2', np.nan):11.3g} {row.get('self_RK4', np.nan):11.3g}")
    summary[(res, interp)] = {"floor": stat(floor), "tab": tab, "dts": dts}

# Q1: self-convergence (Richardson) estimate of eT(dt/4) from dt, dt/2, dt/4, against the true eT(dt/4)
print("\n=== Richardson estimate of eT(dt) from (4dt, 2dt, dt): est/true with measured p, and with nominal p")
for (res, interp), sm in sorted(summary.items()):
    runs = S[(res, interp)]
    for s_ in ("RK2", "RK4"):
        pnom = {"RK2": 2, "RK4": 4}[s_]
        line = []
        for i in range(len(sm["dts"]) - 2):
            d0, d1, d2 = sm["dts"][i], sm["dts"][i + 1], sm["dts"][i + 2]
            a = stat(dist(runs[(s_, d2)], runs[(s_, d1)]))
            b = stat(dist(runs[(s_, d1)], runs[(s_, d0)]))
            pm = np.log2(a / b)
            true = sm["tab"][d0][s_]
            line.append(f"{d0}s:p={pm:4.2f},{b / (2**pm - 1) / true:5.2f}/{b / (2**pnom - 1) / true:5.2f}")
        print(f"  h={res / 1e3:.0f}km {interp:9s} {s_}: " + "  ".join(line))

# cost to reach a time-error tolerance: velocity evaluations per particle
print("\n=== evaluations per particle to reach RMS eT <= tol (log-log interpolation in dt)")
for tol in (3000.0, 1000.0, 100.0, 10.0, 1.0, 0.1):
    print(f"tol = {tol} m")
    for (res, interp), sm in sorted(summary.items()):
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
                ldt = np.interp(np.log(tol), np.log([e[j], e[j + 1]]), np.log([dts[j], dts[j + 1]]))
                dt_tol = np.exp(ldt)
            else:
                dt_tol = dts[j]
            out.append(nev * T_SPACE / dt_tol)
        print(f"  h={res / 1e3:.0f}km {interp:9s} RK2 {out[0]:10.3g}  RK4 {out[1]:10.3g}  RK4/RK2 cost {out[1] / out[0]:5.2f}")

# figure: eT vs dt, rows = interp, cols = res
ress = sorted({k[0] for k in S})
interps = [i for i in NAME if any(k[1] == i for k in S)]
fig, axs = plt.subplots(len(interps), len(ress), figsize=(2.6 * len(ress), 2.3 * len(interps)), sharex=True, sharey="row")
for a, interp in enumerate(interps):
    for b, res in enumerate(ress):
        ax = axs[a, b]
        sm = summary[(res, interp)]
        dts = np.array(sm["dts"]) / 60
        for s in ("RK2", "RK4"):
            ax.loglog(dts, [sm["tab"][d][s] for d in sm["dts"]], "o-", color=COL[s], lw=2, ms=4, label=s)
        ax.axhline(sm["floor"], color=GREY, ls="--", lw=1.2, label=r"floor $\varepsilon_I$")
        ax.axvline(res / UMAX / 60, color=GREY, ls=":", lw=1.2, label=r"$C_{\max}=1$")
        # predicted slopes p_eff = min(p, k+2), anchored below each curve's second point
        k = KSM[interp]
        for s, pnom, fac in (("RK2", 2, 0.25), ("RK4", 4, 0.25)):
            pe = min(pnom, k + 2)
            d0, e0 = dts[1], sm["tab"][sm["dts"][1]][s] * fac
            seg = dts[1:5]
            ax.loglog(seg, e0 * (seg / d0) ** pe, color="k", lw=0.8)
            ax.text(seg[-1], e0 * (seg[-1] / d0) ** pe, f" {pe}", fontsize=7, va="center")
        if a == 0:
            ax.set_title(f"$h$ = {res / 1e3:.0f} km", fontsize=9)
        if b == 0:
            ax.set_ylabel(f"{NAME[interp]}\nRMS $\\varepsilon_T$ [m]", fontsize=8)
        if a == len(interps) - 1:
            ax.set_xlabel(r"$\Delta t$ [min]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
axs[0, 0].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout()
os.makedirs("writeup", exist_ok=True)
fig.savefig("../paper/fig_rk2_rk4_space.pdf")

# ------------------------------------------------------------------ time
T = defaultdict(dict)
for r in D["runs"]:
    if r["exp"] == "time":
        T[r["field"]][(r["scheme"], r["n"])] = (pos(r), r["dt"])
if T:
    xt = exact("gaussian", X0, Y0, T_TIME)
    xt = (xt[0] + C[0] * T_TIME, xt[1] + C[1] * T_TIME)
    nref = int(T_TIME / 2.0)
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for k, field in enumerate(("exact", "snap")):
        runs = T[field]
        ref = runs[("RK4", nref)][0]
        print(f"\n=== time experiment, field={field}: |ref - exact| RMS = {stat(dist(ref, xt)):.3g} m")
        ns = sorted({n for s, n in runs if s == "RK2"})
        for s in ("RK2", "RK4"):
            for aligned, mk, ls in ((True, "o", "-"), (False, "s", "--")):
                pts = []
                for n in ns:
                    dt = T_TIME / n
                    al = abs(DT_S / dt - round(DT_S / dt)) < 1e-9
                    if al == aligned:
                        pts.append((dt, stat(dist(runs[(s, n)][0], ref))))
                pts.sort()
                print(f"  {s} {'aligned   ' if aligned else 'misaligned'} " + " ".join(f"{d:7.0f}s:{e:9.3g}" for d, e in pts))
                ax[k].loglog([p[0] / 60 for p in pts], [p[1] for p in pts], mk + ls, color=COL[s], lw=2 if aligned else 1.2,
                             ms=4, mfc=COL[s] if aligned else "white",
                             label=f"{s}, " + (r"$\Delta t \mid \Delta t_s$" if aligned else r"$\Delta t \nmid \Delta t_s$"))
        ax[k].set_title("exact in time" if field == "exact" else r"linear between snapshots, $\Delta t_s$ = 6 h", fontsize=9)
        ax[k].set_xlabel(r"$\Delta t$ [min]", fontsize=8)
        ax[k].tick_params(labelsize=7)
        ax[k].grid(True, which="major", color="#e6e6e6", lw=0.6)
        for sp in ("top", "right"):
            ax[k].spines[sp].set_visible(False)
    ax[0].set_ylabel(r"RMS $\varepsilon_T$ [m]", fontsize=8)
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig("../paper/fig_rk2_rk4_time.pdf")

# ------------------------------------------------------------------ Parcels check
for fn, kind in (("rk2_rk4_parcels_res1000.json", "linear"), ("rk2_rk4_parcels_cgrid_res1000.json", "cgrid")):
    if not os.path.exists(fn) or (1e3, kind) not in S:
        continue
    P = json.load(open(fn))
    runs = S[(1e3, kind)]
    ref = runs[("RK4", DT_REF)]
    n = len(P[0]["x"])
    print(f"\n=== Parcels ({fn}) vs numpy harness {kind}, h = 1 km, first", n, "particles")
    print(f"{'scheme':6s} {'dt':>6s} {'eT parcels':>11s} {'eT numpy':>10s} {'|parcels-numpy|':>16s} {'wall':>6s}")
    for p in P:
        xp = (np.array(p["x"]), np.array(p["y"]))
        refn = (ref[0][:n], ref[1][:n])
        xn = runs[(p["scheme"], p["dt"])]
        xn = (xn[0][:n], xn[1][:n])
        print(f"{p['scheme']:6s} {p['dt']:6d} {stat(dist(xp, refn)):11.3g} {stat(dist(xn, refn)):10.3g} "
              f"{stat(dist(xp, xn)):16.3g} {p['wall']:6.1f}")
