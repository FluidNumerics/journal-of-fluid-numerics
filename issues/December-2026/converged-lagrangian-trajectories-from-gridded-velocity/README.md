# Converged Lagrangian Trajectories from Gridded Velocity: Choosing an Interpolant and a Time Integrator

**Authors:** Joseph Schoonover¹, Wyatt Sieminski¹, Erik van Sebille², Daniel Lizarbe³, Willi Rath³

1. Fluid Numerics LLC, Hickory, North Carolina, USA
2. Utrecht University, Utrecht, the Netherlands
3. GEOMAR Helmholtz Centre for Ocean Research Kiel, Kiel, Germany

**Status:** draft, December 2026.

## Summary

Particles in Parcels follow an interpolated velocity field, not the model grid. This note studies how the choice of interpolant and time integrator controls what a converged trajectory means.

It addresses four questions:

1. How do we know a trajectory has converged in Δt?
2. Which pairing of interpolant and integrator reaches a converged trajectory most cheaply?
3. How can an interpolant be both smooth and divergence-free?
4. Where do particles lose area: in the interpolant or in the integrator?

The note shows the following.

- **Smoothness caps the order.** The smoothness `k` of the interpolant caps the observed order at `min(p, k+2)`. On Parcels' `CGrid_Velocity`, the lowest-order Raviart–Thomas interpolant, RK2 and RK4 are therefore both first order.
- **A smooth divergence-free interpolant exists.** A spline of the streamfunction, rebuilt from C-grid fluxes, is smooth and exactly divergence-free, and keeps RK4 at fourth order.
- **Area loss has two separable sources.** The interpolant loses area if it isn't divergence-free. The integrator loses area if it isn't symplectic. A symplectic integrator on a smooth divergence-free interpolant removes both.

## Layout

| Path | Contents |
|---|---|
| `paper/paper.tex`, `paper/paper.pdf` | The note (LaTeX source and compiled PDF) |
| `paper/fig_rk2_rk4_space.pdf`, `paper/fig_q3.pdf` | Figures, produced by `code/analyze_rk2_rk4.py` and `code/analyze_q3.py` |
| `code/` | Every script that produces a number in the note, the raw results (`*.json`) and the printed analyses (`*_analysis.txt`) |
| `code/environment/` | Full package lists of the two Python environments used |
| `supplemental_materials/handwritten-derivation-notes.pdf` | Scanned handwritten notes (6 pages) sketching the interpolation and time-integration error derivations that §2.1 and §2.4 follow |

### Scripts and what they produce

| Script | Produces | Section of the note |
|---|---|---|
| `eddies.py` | Gaussian eddy: velocity, streamfunction, exact solution | Methods |
| `interp.py`, `uinterp.py` | Structured and unstructured interpolants, including RT₀ and the ψ-splines | Methods |
| `integrators.py` | RK2, RK4 and implicit midpoint (Newton) | Methods |
| `dgit.py` | DGiT integrator, used only as an additional reference method inside `run_interp.py` | — |
| `transfer_functions.py` | Leading amplitude, phase and area coefficients in Table `tab:integrators` (exact rational arithmetic) | Theory: transfer functions |
| `run_rk2_rk4.py` → `rk2_rk4_results*.json`; `analyze_rk2_rk4.py` → `rk2_rk4_analysis.txt`, `fig_rk2_rk4_space.pdf` | RK2 vs RK4 on four interpolants, Q1 and Q2 | Results: RK2 vs RK4, Q1, Q2 |
| `run_rk2_rk4_parcels.py`, `run_rk2_rk4_parcels_cgrid.py` → `rk2_rk4_parcels*_res1000.json` | Same comparison through Parcels' own kernels and interpolators | Results: through Parcels |
| `run_courant.py` → `courant_results.json`; `analyze_courant.py` → `courant_analysis.txt` | Which length sets the step size: grid spacing, stencil width or eddy size | Results: what sets the step size |
| `run_q3.py` → `q3_results.json`; `analyze_q3.py` → `q3_analysis.txt`, `fig_q3.pdf` | Smooth divergence-free interpolants | Results: Q3 |
| `run_volume.py` → `volume_results.json`, `volume_rt0_small_dt.json`; `analyze_volume.py` → `volume_analysis.txt` | Area loss: interpolant vs integrator, and implicit-midpoint trajectory accuracy | Results: Q4 |
| `run_interp.py` → `interp_results_*.json` | Interpolation floor against time-step error | Results: interpolation error |
| `run_spatial_estimate.py` → `spatial_estimate_*.json` | Single-realization estimators of interpolation error | Results: interpolation error |

Run everything from `code/`, for example `python analyze_volume.py > volume_analysis.txt`. The run scripts parallelize with `multiprocessing`, and the worker count is set with `NPROC`.

## Software versions

### Parcels

The Parcels runs used Parcels **v4 (development), commit [`2d29809c`](https://github.com/Parcels-code/Parcels/commit/2d29809cb21ef6baf3574131ef98f4b1bf82bdf7)** on `main` (`git describe`: `v4.0.2-35-g2d29809c`, 2026-10-28). These are `run_rk2_rk4_parcels.py` and `run_rk2_rk4_parcels_cgrid.py`.

The source was imported from a copy placed on `PYTHONPATH`. We identified the commit by matching the git blob hash of every file in that copy against the Parcels history. All files match `2d29809c` except the build-generated `_version_setup.py`.

The environment's own installed Parcels metadata reads `4.0.4.dev11`. That metadata belongs to a different checkout and was not the code imported. Every other script imports Parcels only indirectly: `eddies.py` imports `parcels._sgrid` at module level, and uses it only to build the SGRID dataset that the Parcels runs read. Their computations use NumPy and SciPy alone.

### Python environments

| Environment | Python | NumPy | SciPy | xarray | matplotlib | Full list |
|---|---|---|---|---|---|---|
| Cluster runs (Galapagos, node `luna`) | 3.13.18 | 2.5.4 | 1.18.1 | 2026.9.0 | 3.11.2 | `code/environment/galapagos-luna.txt` |
| Workstation (analysis, figures) | 3.14.3 | 2.3.5 | 1.17.1 | 2026.2.0 | 3.10.8 | `code/environment/workstation.txt` |

Both environments are [pixi](https://pixi.sh) environments built from the Parcels repository's `pixi.toml`.

## Compute systems

| System | Hardware | OS | Used for |
|---|---|---|---|
| Fluid Numerics **Galapagos** cluster, Slurm partition `cpu`, node `luna` | 2 × Intel Xeon E5-2650 v4 @ 2.20 GHz (24 cores, 48 threads), 128 GB RAM | Ubuntu 24.04.4 container on a Rocky Linux 9.8 host (kernel 5.14) | All trajectory runs for RK2 vs RK4, Q3 and Q4: `rk2_rk4_results*.json`, `rk2_rk4_parcels*.json` (2026-12-04), `q3_results.json` and `volume_results.json`, `volume_rt0_small_dt.json` (2026-12-17/18), `courant_results.json` (2026-12-18, 18 workers) |
| Workstation | Intel Core i5-1235U (10 cores, 12 threads), 38 GB RAM | Rocky Linux 9.8 | `interp_results_*.json` and `spatial_estimate_*.json` (before 2026-11-28), all analysis scripts, figures, `transfer_functions.py`, and the LaTeX build |

Runs are single-threaded per task (`OMP_NUM_THREADS=1`), parallelized over tasks with `multiprocessing`: 18–46 workers on `luna`.

## Known gaps in reproducibility

- **Workstation runs:** `interp_results_*.json` and `spatial_estimate_*.json` came from the workstation before 2026-11-28. The exact Parcels commit and package versions at that time were not recorded; the versions listed above are the workstation's current environment. Their computations use NumPy and SciPy alone, not Parcels.
- **Re-run planned:** we plan to pin Parcels and all dependencies, then re-run every script to confirm that the published numbers reproduce.
