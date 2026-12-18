"""Parcels check for run_rk2_rk4.py: AdvectionRK2 / AdvectionRK4 on the bilinear (XLinear) A-grid Gaussian eddy.

Same particles as run_rk2_rk4.py (first NP_PARCELS of them). Confirms the numpy harness's "linear" results carry
over to Parcels' own kernels and interpolator.

usage: run_rk2_rk4_parcels.py [RES_M]  -> rk2_rk4_parcels_res{RES}.json
"""

import json
import sys
import time

import numpy as np

import parcels
from eddies import DAY, dataset
from run_rk2_rk4 import DTS, T_SPACE, X0, Y0

NP_PARCELS = 64
RES = float(sys.argv[1]) if len(sys.argv) > 1 else 1e3
KERNELS = {"RK2": parcels.kernels.AdvectionRK2, "RK4": parcels.kernels.AdvectionRK4}


def run(scheme, dt):
    fs = parcels.FieldSet.from_sgrid_conventions(dataset("gaussian", res=RES, days=int(T_SPACE / DAY) + 2))
    pset = parcels.ParticleSet(fs, x=X0[:NP_PARCELS], y=Y0[:NP_PARCELS])
    tic = time.perf_counter()
    pset.execute(KERNELS[scheme], runtime=np.timedelta64(int(T_SPACE), "s"), dt=np.timedelta64(int(dt), "s"))
    return {"scheme": scheme, "dt": dt, "res": RES, "x": np.asarray(pset.x, dtype=float).tolist(),
            "y": np.asarray(pset.y, dtype=float).tolist(), "wall": time.perf_counter() - tic,
            "x_dtype": str(np.asarray(pset.x).dtype)}


if __name__ == "__main__":
    out = []
    for scheme in KERNELS:
        for dt in [d for d in DTS if d >= 60]:
            r = run(scheme, dt)
            out.append(r)
            print(f"{scheme} dt={dt:5d} wall={r['wall']:.1f}s dtype={r['x_dtype']}", flush=True)
    json.dump(out, open(f"rk2_rk4_parcels_res{int(RES)}.json", "w"))
