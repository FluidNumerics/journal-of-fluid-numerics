"""Steady eddies: analytic velocity, exact trajectories, and SGRID datasets for Parcels (flat mesh, metres)."""

import numpy as np
import xarray as xr

import parcels._sgrid as sgrid

DAY = 86400.0
L = 30e3  # eddy radius scale [m]
OMEGA0 = 2 * np.pi / DAY  # angular velocity at centre: one revolution per day
XC0 = YC0 = 100e3  # eddy centre
DOMAIN = 200e3


def omega(kind, r):
    if kind == "solid":
        return OMEGA0 * np.ones_like(r)
    if kind == "gaussian":
        return OMEGA0 * np.exp(-(r**2) / (2 * L**2))
    raise ValueError(kind)


def velocity(kind):
    """Clockwise rotation u = omega(r)*(y-y0), v = -omega(r)*(x-x0). Divergence-free for any omega(r)."""

    def vel(t, x, y):
        dx, dy = x - XC0, y - YC0
        w = omega(kind, np.hypot(dx, dy))
        return w * dy, -w * dx

    return vel


def streamfunction(kind):
    """psi with u = dpsi/dy, v = -dpsi/dx for velocity(kind)."""

    def psi(x, y):
        r2 = (x - XC0) ** 2 + (y - YC0) ** 2
        if kind == "solid":
            return 0.5 * OMEGA0 * r2
        if kind == "gaussian":
            return -OMEGA0 * L**2 * np.exp(-r2 / (2 * L**2))
        raise ValueError(kind)

    return psi


def exact(kind, x0, y0, t):
    dx, dy = x0 - XC0, y0 - YC0
    r = np.hypot(dx, dy)
    th = np.arctan2(dy, dx) - omega(kind, r) * t
    return XC0 + r * np.cos(th), YC0 + r * np.sin(th)


def dataset(kind, res=1e3, days=400):
    n = int(round(DOMAIN / res)) + 1
    xs = np.linspace(0, DOMAIN, n)
    X, Y = np.meshgrid(xs, xs)  # (y, x)
    u, v = velocity(kind)(0.0, X, Y)
    U = np.broadcast_to(u, (2, 1, n, n)).copy()
    V = np.broadcast_to(v, (2, 1, n, n)).copy()
    return xr.Dataset(
        {"U": (["time", "depth", "YG", "XG"], U), "V": (["time", "depth", "YG", "XG"], V)},
        coords={
            "time": (["time"], [np.timedelta64(0, "s"), np.timedelta64(days, "D")], {"axis": "T"}),
            "depth": (["depth"], np.array([0.0]), {"axis": "Z"}),
            "YC": (["YC"], np.arange(n) + 0.5, {"axis": "Y"}),
            "YG": (["YG"], np.arange(n), {"axis": "Y"}),
            "XC": (["XC"], np.arange(n) + 0.5, {"axis": "X"}),
            "XG": (["XG"], np.arange(n), {"axis": "X"}),
            "lat": (["YG"], xs, {"axis": "Y", "units": "m"}),
            "lon": (["XG"], xs, {"axis": "X", "units": "m"}),
        },
    ).pipe(
        sgrid._attach_sgrid_metadata,
        sgrid.SGrid2DMetadata(
            cf_role="grid_topology",
            topology_dimension=2,
            node_dimensions=("XG", "YG"),
            node_coordinates=("lon", "lat"),
            face_dimensions=(
                sgrid.FaceNodePadding("XC", "XG", sgrid.Padding.LOW),
                sgrid.FaceNodePadding("YC", "YG", sgrid.Padding.HIGH),
            ),
            vertical_dimensions=(sgrid.FaceNodePadding("ZC", "depth", sgrid.Padding.BOTH),),
        ),
    )
