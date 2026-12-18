"""Gridded-field interpolants of increasing smoothness, as vel(t, x, y) callables (steady fields).

    linear    bilinear (= Parcels XLinear on an A-grid)        C0, O(h^2)
    keys      Keys (a = -1/2) bicubic convolution             C1, O(h^3)
    bspline3  prefiltered cubic B-spline                      C2, O(h^4)
    bspline5  prefiltered quintic B-spline                    C4, O(h^6)
    cgrid     Parcels CGrid_Velocity on a uniform C-grid: u linear in x between the x-faces of the cell
              and constant in y within the cell (v likewise). Discontinuous: u jumps across y-faces.

Divergence-preserving test (Q3). Model data are C-grid face fluxes built from the streamfunction at cell
corners, U = (psi_N - psi_S)/h on x-faces and V = -(psi_E - psi_W)/h on y-faces, so the discrete divergence
of every cell is zero (to round-off). Each interpolant sees only U and V:

    rt0       CGrid_Velocity (lowest-order Raviart-Thomas) on the flux data       C-1, div-free
    comp3     cubic B-spline of each component on its staggered grid              C2,  not div-free
    psi3      psi rebuilt at corners by summing fluxes, cubic spline, u = curl    C1,  div-free
    psi5      same with a quintic spline                                          C3,  div-free

Fields are sampled on the same node grid as eddies.dataset(). B-spline coefficients are computed once
(scipy.ndimage.spline_filter, one tridiagonal-type recursive filter per grid line), then evaluated locally.
"""

import numpy as np
from scipy import ndimage
from scipy.interpolate import RectBivariateSpline

from eddies import DOMAIN, streamfunction, velocity

KINDS = ("linear", "keys", "bspline3", "bspline5")
Q3_KINDS = ("rt0", "comp3", "psi3", "psi5")


def _keys_weights(t):
    """Keys cubic convolution weights for offsets -1, 0, 1, 2 at fractional position t in [0, 1)."""
    a = -0.5
    def w_near(s):  # |s| <= 1
        return (a + 2) * s**3 - (a + 3) * s**2 + 1
    def w_far(s):  # 1 < |s| < 2
        return a * s**3 - 5 * a * s**2 + 8 * a * s - 4 * a
    return np.stack([w_far(1 + t), w_near(t), w_near(1 - t), w_far(2 - t)])


def gridded_velocity(kind, eddy="gaussian", res=1e3):
    n = int(round(DOMAIN / res)) + 1
    xs = np.linspace(0, DOMAIN, n)
    if kind == "cgrid":
        return cgrid_velocity(velocity(eddy), xs, res)
    if kind in Q3_KINDS:
        U, V = flux_data(eddy, xs, res)
        return flux_interpolant(kind, U, V, res)
    X, Y = np.meshgrid(xs, xs, indexing="ij")  # arrays indexed [ix, iy]
    U, V = velocity(eddy)(0.0, X, Y)
    return grid_interpolant(kind, U, V, res)


def grid_interpolant(kind, U, V, res, origin=(0.0, 0.0)):
    """Interpolant of node data U, V (indexed [ix, iy]) on a uniform grid with spacing res whose node (0, 0)
    sits at `origin`. Used directly to interpolate coarsened (subsampled) realizations of a field."""
    n = U.shape[0]
    ox, oy = origin

    if kind in ("linear", "bspline3", "bspline5"):
        order = {"linear": 1, "bspline3": 3, "bspline5": 5}[kind]
        if order > 1:
            U = ndimage.spline_filter(U, order=order, mode="mirror")
            V = ndimage.spline_filter(V, order=order, mode="mirror")

        def vel(t, x, y):
            c = np.stack([(np.ravel(x) - ox) / res, (np.ravel(y) - oy) / res])
            u = ndimage.map_coordinates(U, c, order=order, prefilter=False, mode="mirror")
            v = ndimage.map_coordinates(V, c, order=order, prefilter=False, mode="mirror")
            return u.reshape(np.shape(x)), v.reshape(np.shape(x))

        return vel

    if kind == "keys":
        def vel(t, x, y):
            fx, fy = (np.ravel(x) - ox) / res, (np.ravel(y) - oy) / res
            ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
            wx, wy = _keys_weights(fx - ix), _keys_weights(fy - iy)  # (4, P)
            u = np.zeros_like(fx)
            v = np.zeros_like(fx)
            for a in range(4):
                ii = np.clip(ix - 1 + a, 0, n - 1)
                for b in range(4):
                    jj = np.clip(iy - 1 + b, 0, n - 1)
                    w = wx[a] * wy[b]
                    u += w * U[ii, jj]
                    v += w * V[ii, jj]
            return u.reshape(np.shape(x)), v.reshape(np.shape(x))

        return vel

    raise ValueError(kind)


def cgrid_velocity(vel_exact, xs, res):
    """C-grid samples: U at x-faces (x_i, y_{j+1/2}), V at y-faces (x_{i+1/2}, y_j). In cell (i, j),
    u = (1 - xi) U[i, j] + xi U[i+1, j],  v = (1 - eta) V[i, j] + eta V[i, j+1]  (Parcels CGrid_Velocity, flat mesh)."""
    xc = xs[:-1] + 0.5 * res
    Xf, Yc = np.meshgrid(xs, xc, indexing="ij")  # U points, [i, j]
    U, _ = vel_exact(0.0, Xf, Yc)
    Xc, Yf = np.meshgrid(xc, xs, indexing="ij")  # V points, [i, j]
    _, V = vel_exact(0.0, Xc, Yf)
    nc = len(xc)

    def vel(t, x, y):
        fx, fy = np.ravel(x) / res, np.ravel(y) / res
        i = np.clip(np.floor(fx).astype(int), 0, nc - 1)
        j = np.clip(np.floor(fy).astype(int), 0, nc - 1)
        xi, eta = fx - i, fy - j
        u = (1 - xi) * U[i, j] + xi * U[i + 1, j]
        v = (1 - eta) * V[i, j] + eta * V[i, j + 1]
        return u.reshape(np.shape(x)), v.reshape(np.shape(x))

    return vel


def flux_data(eddy, xs, res):
    """C-grid face-averaged normal velocities from the streamfunction at the corners (x_i, y_j).
    U[i, j] on the x-face at x_i spanning [y_j, y_j+1]; V[i, j] on the y-face at y_j spanning [x_i, x_i+1]."""
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    psi = streamfunction(eddy)(X, Y)
    U = (psi[:, 1:] - psi[:, :-1]) / res
    V = -(psi[1:, :] - psi[:-1, :]) / res
    return U, V


def discrete_divergence(U, V, res):
    return (U[1:, :] - U[:-1, :]) / res + (V[:, 1:] - V[:, :-1]) / res


def rebuild_psi(U, V, res):
    """Corner streamfunction from the fluxes: along the bottom row with V, then up each column with U.
    Path-independent because the discrete divergence vanishes."""
    n = U.shape[0]
    psi = np.zeros((n, n))
    psi[1:, 0] = np.cumsum(-res * V[:, 0])
    psi[:, 1:] = psi[:, :1] + np.cumsum(res * U, axis=1)
    return psi


def _rt0(U, V, res):
    nc = U.shape[1]

    def vel(t, x, y):
        fx, fy = np.ravel(x) / res, np.ravel(y) / res
        i = np.clip(np.floor(fx).astype(int), 0, nc - 1)
        j = np.clip(np.floor(fy).astype(int), 0, nc - 1)
        xi, eta = fx - i, fy - j
        u = (1 - xi) * U[i, j] + xi * U[i + 1, j]
        v = (1 - eta) * V[i, j] + eta * V[i, j + 1]
        return u.reshape(np.shape(x)), v.reshape(np.shape(x))

    return vel


def flux_interpolant(kind, U, V, res):
    if kind == "rt0":
        vel = _rt0(U, V, res)
        dd = discrete_divergence(U, V, res)
        nc = dd.shape[0]

        def div(x, y):  # inside a cell the RT0 divergence is that cell's discrete divergence
            i = np.clip(np.floor(np.ravel(x) / res).astype(int), 0, nc - 1)
            j = np.clip(np.floor(np.ravel(y) / res).astype(int), 0, nc - 1)
            return dd[i, j].reshape(np.shape(x))

        vel.div = div
        return vel
    if kind == "comp3":
        cU = ndimage.spline_filter(U, order=3, mode="mirror")  # U nodes at (i h, (j + 1/2) h)
        cV = ndimage.spline_filter(V, order=3, mode="mirror")  # V nodes at ((i + 1/2) h, j h)

        def vel(t, x, y):
            fx, fy = np.ravel(x) / res, np.ravel(y) / res
            u = ndimage.map_coordinates(cU, np.stack([fx, fy - 0.5]), order=3, prefilter=False, mode="mirror")
            v = ndimage.map_coordinates(cV, np.stack([fx - 0.5, fy]), order=3, prefilter=False, mode="mirror")
            return u.reshape(np.shape(x)), v.reshape(np.shape(x))

        return vel
    if kind in ("psi3", "psi5"):
        k = 3 if kind == "psi3" else 5
        n = U.shape[0]
        xs = np.arange(n) * res
        spl = RectBivariateSpline(xs, xs, rebuild_psi(U, V, res), kx=k, ky=k, s=0)

        def vel(t, x, y):
            xr, yr = np.ravel(x), np.ravel(y)
            u = spl.ev(xr, yr, dx=0, dy=1)
            v = -spl.ev(xr, yr, dx=1, dy=0)
            return u.reshape(np.shape(x)), v.reshape(np.shape(x))

        return vel
    raise ValueError(kind)


def fd_divergence(vel, x, y, d=1.0):
    """Pointwise divergence of an interpolated field: rt0's exact cell formula, else centred differences
    (a centred stencil that straddles an rt0 face would mix two cells' derivatives)."""
    if hasattr(vel, "div"):
        return vel.div(x, y)
    up, _ = vel(0.0, x + d, y)
    um, _ = vel(0.0, x - d, y)
    _, vp = vel(0.0, x, y + d)
    _, vm = vel(0.0, x, y - d)
    return (up - um) / (2 * d) + (vp - vm) / (2 * d)


if __name__ == "__main__":
    # Pointwise field error and smoothness check: max |u_interp - u_exact| over random points, per resolution.
    rng = np.random.default_rng(0)
    px = 100e3 + rng.uniform(-70e3, 70e3, 20000)
    py = 100e3 + rng.uniform(-70e3, 70e3, 20000)
    ue, ve = velocity("gaussian")(0.0, px, py)
    print(f"{'interp':9s} " + " ".join(f"{'h=' + str(int(r / 1e3)) + 'km':>10s}" for r in (4e3, 2e3, 1e3)) + "   observed order")
    for k in KINDS:
        errs = []
        for r in (4e3, 2e3, 1e3):
            u, v = gridded_velocity(k, res=r)(0.0, px, py)
            errs.append(np.max(np.hypot(u - ue, v - ve)))
        p = np.log2(errs[1] / errs[2])
        print(f"{k:9s} " + " ".join(f"{e:10.2e}" for e in errs) + f"   {p:5.2f}")
