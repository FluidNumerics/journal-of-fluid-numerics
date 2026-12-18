"""Unstructured-mesh interpolants of the gridded Gaussian eddy, as vel(t, x, y) callables (steady fields).

Mesh: square lattice with spacing h, interior nodes jittered by up to +-0.3 h, Delaunay-triangulated.

    uconst     face-constant: exact field at the triangle centroid     discontinuous  (~ Parcels UxConstantFace*)
    ulinear    barycentric linear on nodes                              C0, O(h^2)     (~ Parcels UxLinearNode*)
    uclough      Clough-Tocher cubic on the 3-way split of each triangle, C1, with scipy's own node gradients
                 (global curvature-minimizing estimate). Those gradients are only ~O(h) accurate, which caps the
                 interpolant at ~O(h^2) -- barely better than linear in rate (measured order 1.78 at h=1 km).
    uclough_lsq  Same C1 interpolant with node gradients from a local least-squares cubic fit (20 nearest nodes).
                 Restores O(h^3) and matches Clough-Tocher with exact analytic gradients.

Gradients are estimated from node values only, as they would have to be for model output.
"""

import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator, LinearNDInterpolator
from scipy.spatial import Delaunay, cKDTree

from eddies import DOMAIN, velocity

UKINDS = ("uconst", "ulinear", "uclough", "uclough_lsq")


def lsq_gradients(points, vals, res, k=20):
    """Node gradients from a local least-squares cubic fit over the k nearest nodes.

    points (N, 2), vals (N, C) -> (N, C, 2), the layout of CloughTocher2DInterpolator.grad.
    """
    _, idx = cKDTree(points).query(points, k=k)
    dx = (points[idx, 0] - points[:, None, 0]) / res
    dy = (points[idx, 1] - points[:, None, 1]) / res
    A = np.stack([np.ones_like(dx), dx, dy, dx * dx, dx * dy, dy * dy, dx**3, dx * dx * dy, dx * dy * dy, dy**3], -1)
    AtA = np.einsum("nki,nkj->nij", A, A)
    AtA += 1e-10 * np.eye(A.shape[-1])  # guards near-collinear stencils (e.g. along a domain edge)
    g = np.empty((len(points), vals.shape[1], 2))
    for c in range(vals.shape[1]):
        coef = np.linalg.solve(AtA, np.einsum("nki,nk->ni", A, vals[idx, c])[..., None])[..., 0]
        g[:, c, 0] = coef[:, 1] / res
        g[:, c, 1] = coef[:, 2] / res
    return g


def make_mesh(res, seed=0):
    n = int(round(DOMAIN / res)) + 1
    xs = np.linspace(0, DOMAIN, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    interior = (pts[:, 0] > 0) & (pts[:, 0] < DOMAIN) & (pts[:, 1] > 0) & (pts[:, 1] < DOMAIN)
    rng = np.random.default_rng(seed)
    pts[interior] += rng.uniform(-0.3 * res, 0.3 * res, (interior.sum(), 2))
    return Delaunay(pts)


def mesh_velocity(kind, eddy="gaussian", res=1e3, tri=None):
    tri = tri if tri is not None else make_mesh(res)
    vel_exact = velocity(eddy)

    if kind == "uconst":
        cent = tri.points[tri.simplices].mean(axis=1)
        uc, vc = vel_exact(0.0, cent[:, 0], cent[:, 1])

        def vel(t, x, y):
            s = tri.find_simplex(np.stack([np.ravel(x), np.ravel(y)], axis=1))
            return uc[s].reshape(np.shape(x)), vc[s].reshape(np.shape(x))

        return vel

    un, vn = vel_exact(0.0, tri.points[:, 0], tri.points[:, 1])
    vals = np.stack([un, vn], axis=1)
    if kind == "ulinear":
        ip = LinearNDInterpolator(tri, vals)
    elif kind in ("uclough", "uclough_lsq"):
        ip = CloughTocher2DInterpolator(tri, vals)
        if kind == "uclough_lsq":
            ip.grad = lsq_gradients(tri.points, vals, res)  # replaces scipy's estimate; evaluation reads ip.grad
    else:
        raise ValueError(kind)

    def vel(t, x, y):
        uv = ip(np.ravel(x), np.ravel(y))
        return uv[:, 0].reshape(np.shape(x)), uv[:, 1].reshape(np.shape(x))

    return vel


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    px = 100e3 + rng.uniform(-70e3, 70e3, 20000)
    py = 100e3 + rng.uniform(-70e3, 70e3, 20000)
    ue, ve = velocity("gaussian")(0.0, px, py)
    print(f"{'interp':9s} " + " ".join(f"{'h=' + str(int(r / 1e3)) + 'km':>10s}" for r in (4e3, 2e3, 1e3)) + "   observed order")
    for k in UKINDS:
        errs = []
        for r in (4e3, 2e3, 1e3):
            u, v = mesh_velocity(k, res=r)(0.0, px, py)
            errs.append(np.max(np.hypot(u - ue, v - ve)))
        print(f"{k:9s} " + " ".join(f"{e:10.2e}" for e in errs) + f"   {np.log2(errs[1] / errs[2]):5.2f}")
