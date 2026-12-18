"""Can we estimate the interpolation (spatial) error from a single fixed-resolution realization?

We pretend the 1 km field is all we have (as with model output) and estimate the trajectory error caused by
interpolating it, using only coarsened copies of that same field. The exact trajectory is used only to score
the estimates.

Structured (nested subsampling of the 1 km grid):
  - Richardson across levels h, 2h, 4h:   E(h) ~ |y_h - y_2h| / (2^q - 1),  q observed from three levels
  - offset bootstrap at 2h: the four subgrids U[a::2, b::2], a, b in {0, 1}, are four distinct 2h realizations;
    their spread estimates E(2h), scaled to h by 2^-q
  - cross-interpolant: |y_h(low order) - y_h(high order)| ~ E_h(low order)
Unstructured (nested random node subsets, re-triangulated):
  - Richardson across the full mesh, a 25 % subset (~2h) and a 25 % subset of that (~4h)
  - bootstrap over 4 independent 25 % subsets

Usage: run_spatial_estimate.py [structured] [unstructured]  -> spatial_estimate_{part}.json
Trajectories: RK4, dt = 60 s, 30 days (time error far below every interpolation error here).
"""

import json
import sys

import numpy as np
from scipy.spatial import Delaunay

from eddies import DAY, DOMAIN, L, XC0, YC0, exact, velocity
from integrators import rk4
from interp import grid_interpolant
from uinterp import make_mesh, mesh_velocity

R0 = np.array([0.5, 1.0, 1.5, 2.0]) * L
T_END, DT = 30 * DAY, 60.0
H = 1e3


def trajectory(vel):
    x, y = XC0 + R0, YC0 + 0 * R0
    for k in range(int(round(T_END / DT))):
        x, y = rk4(vel, k * DT, x, y, DT)
    return np.stack([x, y], 1)


def dist(a, b):
    return np.hypot(*(a - b).T)


def richardson(y1, y2, y4, q_nominal):
    d12, d24 = dist(y1, y2), dist(y2, y4)
    q_obs = np.log2(d24 / d12)
    q = np.where(np.isfinite(q_obs) & (q_obs > 0.5), q_obs, q_nominal)
    return d12 / (2**q - 1), q_obs


def report(name, true, est, label):
    ratio = est / true
    print(f"  {label:34s}" + " ".join(f"{e:9.3g}" for e in est) + "   est/true " + " ".join(f"{r:6.2f}" for r in ratio))
    return {"estimate_m": est.tolist(), "ratio": ratio.tolist()}


def structured(xe):
    n = int(round(DOMAIN / H)) + 1
    xs = np.linspace(0, DOMAIN, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    U, V = velocity("gaussian")(0.0, X, Y)  # the single "model output" realization
    out, finest = {}, {}
    for kind, q_nom in (("linear", 2), ("keys", 3), ("bspline3", 4), ("bspline5", 6)):
        y1 = trajectory(grid_interpolant(kind, U, V, H))
        y2 = trajectory(grid_interpolant(kind, U[::2, ::2], V[::2, ::2], 2 * H))
        y4 = trajectory(grid_interpolant(kind, U[::4, ::4], V[::4, ::4], 4 * H))
        boots = [y2] + [trajectory(grid_interpolant(kind, U[a::2, b::2], V[a::2, b::2], 2 * H, origin=(a * H, b * H)))
                        for a, b in ((1, 0), (0, 1), (1, 1))]
        finest[kind] = y1
        true = dist(y1, xe)
        print(f"\nstructured {kind}   true E(h=1 km) [m]          " + " ".join(f"{e:9.3g}" for e in true))
        rich, q_obs = richardson(y1, y2, y4, q_nom)
        print(f"  {'observed spatial order q':34s}" + " ".join(f"{q:9.2f}" for q in q_obs) + f"   (nominal {q_nom})")
        r = {"true_m": true.tolist(), "q_obs": q_obs.tolist()}
        r["richardson"] = report(kind, true, rich, "Richardson h,2h,4h")
        B = np.stack(boots)  # (4, P, 2)
        spread = np.sqrt(np.mean(np.sum((B - B.mean(0)) ** 2, axis=2), axis=0))  # rms spread of the 4 realizations
        q = np.where(np.isfinite(q_obs) & (q_obs > 0.5), q_obs, q_nom)
        r["bootstrap"] = report(kind, true, spread / 2**q, "offset bootstrap (spread at 2h)/2^q")
        out[kind] = r
    print("\ncross-interpolant estimate at h = 1 km: |y(low) - y(bspline5)| as an estimate of E(low)")
    for kind in ("linear", "keys", "bspline3"):
        true = dist(finest[kind], xe)
        out[kind]["cross_interp"] = report(kind, true, dist(finest[kind], finest["bspline5"]), f"{kind} vs bspline5")
    return out


def mis_coarsen(pts, idx, rng):
    """Greedy maximal independent set of the Delaunay graph on pts[idx], in random vertex order.

    Standard algebraic-multigrid-style coarsening: keeps mesh quality and coarsens h by roughly 2x. The four
    domain corners are visited first so the coarse mesh still covers the square. Returns the kept indices.
    """
    tri = Delaunay(pts[idx])
    indptr, nbrs = tri.vertex_neighbor_vertices
    p = pts[idx]
    corners = [int(np.argmin(np.hypot(p[:, 0] - cx, p[:, 1] - cy))) for cx in (0, DOMAIN) for cy in (0, DOMAIN)]
    order = np.concatenate([corners, rng.permutation(len(idx))])
    state = np.zeros(len(idx), np.int8)  # 0 undecided, 1 kept, -1 excluded
    for v in order:
        if state[v] == 0:
            state[v] = 1
            nb = nbrs[indptr[v]:indptr[v + 1]]
            state[nb[state[nb] == 0]] = -1
    return idx[state == 1]


def unstructured(xe, seed=3):
    """Nested MIS coarsening of the jittered 1 km mesh: Richardson across levels, bootstrap over orderings."""
    tri = make_mesh(H)
    rng = np.random.default_rng(seed)
    out, finest = {}, {}
    pts = tri.points
    all_idx = np.arange(len(pts))
    s2 = [mis_coarsen(pts, all_idx, rng) for _ in range(4)]  # four distinct ~2h meshes
    s4 = mis_coarsen(pts, s2[0], rng)
    r12 = np.sqrt(len(all_idx) / len(s2[0]))
    r24 = np.sqrt(len(s2[0]) / len(s4))
    r = np.sqrt(r12 * r24)  # mean coarsening ratio in h
    print(f"\nunstructured MIS coarsening: nodes {len(all_idx)} -> {len(s2[0])} -> {len(s4)}; "
          f"h ratio {r12:.2f}, {r24:.2f}")
    for kind, q_nom in (("ulinear", 2), ("uclough_lsq", 3)):
        y1 = trajectory(mesh_velocity(kind, res=H, tri=tri))
        y2s = [trajectory(mesh_velocity(kind, res=r12 * H, tri=Delaunay(pts[i]))) for i in s2]
        y4 = trajectory(mesh_velocity(kind, res=r12 * r24 * H, tri=Delaunay(pts[s4])))
        finest[kind] = y1
        true = dist(y1, xe)
        print(f"\nunstructured {kind}   true E(h=1 km) [m]      " + " ".join(f"{e:9.3g}" for e in true))
        d12, d24 = dist(y1, y2s[0]), dist(y2s[0], y4)
        q_obs = np.log(d24 / d12) / np.log(r)
        print(f"  {'observed spatial order q':34s}" + " ".join(f"{q:9.2f}" for q in q_obs) + f"   (nominal {q_nom})")
        q = np.where(np.isfinite(q_obs) & (q_obs > 0.5), q_obs, q_nom)
        res = {"true_m": true.tolist(), "q_obs": q_obs.tolist(), "h_ratio": [r12, r24]}
        res["richardson"] = report(kind, true, d12 / (r12**q - 1), "Richardson (nested MIS coarsening)")
        B = np.stack(y2s)
        spread = np.sqrt(np.mean(np.sum((B - B.mean(0)) ** 2, axis=2), axis=0))
        res["bootstrap"] = report(kind, true, spread / r12**q, "MIS-ordering bootstrap /r^q")
        out[kind] = res
    print("\ncross-interpolant estimate at h = 1 km: |y(ulinear) - y(uclough_lsq)| as an estimate of E(ulinear)")
    out["ulinear"]["cross_interp"] = report("ulinear", dist(finest["ulinear"], xe),
                                            dist(finest["ulinear"], finest["uclough_lsq"]), "ulinear vs uclough_lsq")
    return out


if __name__ == "__main__":
    xe = np.stack(exact("gaussian", XC0 + R0, YC0 + 0 * R0, T_END), 1)
    parts = sys.argv[1:] or ["structured", "unstructured"]
    for part in parts:
        res = {"structured": structured, "unstructured": unstructured}[part](xe)
        json.dump(res, open(f"spatial_estimate_{part}.json", "w"), indent=1)
