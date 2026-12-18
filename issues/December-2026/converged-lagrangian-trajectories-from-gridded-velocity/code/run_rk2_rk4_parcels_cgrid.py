"""Parcels check of the C-grid result in run_rk2_rk4.py: AdvectionRK2 / AdvectionRK4 with CGrid_Velocity.

U is sampled at the west face of each cell (x_i, y_{j-1/2}) and V at the south face (x_{i-1/2}, y_j), with the
NEMO-style index layout of parcels._datasets.structured.generated.peninsula_dataset(grid_type="C").
First checks that fieldset.UV matches interp.cgrid_velocity pointwise, then runs the same particles.

usage: run_rk2_rk4_parcels_cgrid.py [RES_M]  -> rk2_rk4_parcels_cgrid_res{RES}.json
"""

import json
import sys
import time

import numpy as np
import xarray as xr

import parcels
import parcels._sgrid as sgrid
from eddies import DOMAIN, velocity
from interp import gridded_velocity
from run_rk2_rk4 import DTS, T_SPACE, X0, Y0

NP_PARCELS = 64
RES = float(sys.argv[1]) if len(sys.argv) > 1 else 1e3
KERNELS = {"RK2": parcels.kernels.AdvectionRK2, "RK4": parcels.kernels.AdvectionRK4}


def cgrid_dataset(res):
    n = int(round(DOMAIN / res)) + 1
    xs = np.linspace(0, DOMAIN, n)
    vel = velocity("gaussian")
    U = np.zeros((n, n))  # [j, i]
    V = np.zeros((n, n))
    Xg, Ym = np.meshgrid(xs, xs[1:] - 0.5 * res)  # (j, i): x_i, y_{j-1/2}
    U[1:, :] = vel(0, Xg, Ym)[0]
    Xm, Yg = np.meshgrid(xs[1:] - 0.5 * res, xs)  # x_{i-1/2}, y_j
    V[:, 1:] = vel(0, Xm, Yg)[1]
    ds = xr.Dataset(
        {"U": (["YG", "XC"], U), "V": (["YC", "XG"], V)},
        coords={
            "YC": (["YC"], np.arange(n) - 0.5, {"axis": "Y"}),
            "YG": (["YG"], np.arange(n), {"axis": "Y"}),
            "XC": (["XC"], np.arange(n) - 0.5, {"axis": "X"}),
            "XG": (["XG"], np.arange(n), {"axis": "X"}),
            "lat": (["YG"], xs, {"axis": "Y", "units": "m"}),
            "lon": (["XG"], xs, {"axis": "X", "units": "m"}),
        },
    ).pipe(
        sgrid._attach_sgrid_metadata,
        sgrid.SGrid2DMetadata(
            cf_role="grid_topology", topology_dimension=2, node_dimensions=("XG", "YG"),
            node_coordinates=("lon", "lat"),
            face_dimensions=(sgrid.FaceNodePadding("XC", "XG", sgrid.Padding.LOW),
                             sgrid.FaceNodePadding("YC", "YG", sgrid.Padding.LOW)),
        ),
    )
    fs = parcels.FieldSet.from_sgrid_conventions(ds)
    fs.UV.interp_method = parcels.interpolators.CGrid_Velocity()
    return fs


def check(fs):
    rng = np.random.default_rng(3)
    x = 100e3 + rng.uniform(-60e3, 60e3, 200)
    y = 100e3 + rng.uniform(-60e3, 60e3, 200)
    pset = parcels.ParticleSet(fs, x=x, y=y)
    up, vp = fs.UV[np.zeros(len(x)), np.zeros(len(x)), pset.y, pset.x, pset]
    uh, vh = gridded_velocity("cgrid", res=RES)(0, np.asarray(pset.x, float), np.asarray(pset.y, float))
    return float(np.max(np.hypot(np.asarray(up) - uh, np.asarray(vp) - vh)))


def run(fs, scheme, dt):
    pset = parcels.ParticleSet(fs, x=X0[:NP_PARCELS], y=Y0[:NP_PARCELS])
    tic = time.perf_counter()
    pset.execute(KERNELS[scheme], runtime=np.timedelta64(int(T_SPACE), "s"), dt=np.timedelta64(int(dt), "s"),
                 verbose_progress=False)
    return {"scheme": scheme, "dt": dt, "res": RES, "x": np.asarray(pset.x, dtype=float).tolist(),
            "y": np.asarray(pset.y, dtype=float).tolist(), "wall": time.perf_counter() - tic}


if __name__ == "__main__":
    fs = cgrid_dataset(RES)
    print(f"max |UV_parcels - interp.cgrid| over 200 points = {check(fs):.3g} m/s", flush=True)
    if len(sys.argv) > 2 and sys.argv[2] == "check":
        sys.exit()
    out = []
    for scheme in KERNELS:
        for dt in [d for d in DTS if d >= 60]:
            out.append(run(fs, scheme, dt))
            print(f"{scheme} dt={dt:5d} wall={out[-1]['wall']:.1f}s", flush=True)
    json.dump(out, open(f"rk2_rk4_parcels_cgrid_res{int(RES)}.json", "w"))
