"""Implicit trajectory integrators (Crank-Nicolson, implicit midpoint) with a vectorized Newton solve.

Every integrator takes a velocity callable ``vel(t, x, y) -> (u, v)`` operating on arrays, so the same
code drives both the analytic-field harness and the Parcels kernels (where ``vel`` wraps ``fieldset.UV``).
"""

import numpy as np


class EvalCounter:
    """Wraps a velocity callable and counts calls (each call = one vectorized field evaluation)."""

    def __init__(self, vel):
        self.vel = vel
        self.n = 0

    def __call__(self, t, x, y):
        self.n += 1
        return self.vel(t, x, y)


def _jacobian(vel, t, x, y, h):
    """Central-difference velocity gradient: returns (du/dx, du/dy, dv/dx, dv/dy)."""
    uxp, vxp = vel(t, x + h, y)
    uxm, vxm = vel(t, x - h, y)
    uyp, vyp = vel(t, x, y + h)
    uym, vym = vel(t, x, y - h)
    inv = 1.0 / (2.0 * h)
    return (uxp - uxm) * inv, (uyp - uym) * inv, (vxp - vxm) * inv, (vyp - vym) * inv


def _newton_step(fx, fy, ux, uy, vx, vy, s):
    """Solve (I - s*grad u) delta = -F for the 2x2 system, closed form."""
    a = 1.0 - s * ux
    b = -s * uy
    c = -s * vx
    d = 1.0 - s * vy
    det = a * d - b * c
    return -(d * fx - b * fy) / det, -(-c * fx + a * fy) / det


def crank_nicolson_newton(vel, t, x0, y0, dt, tol, maxiter, h):
    """x1 = x0 + dt/2 [u(x0, t) + u(x1, t+dt)], solved by Newton with an Euler predictor.

    Returns (x1, y1, iterations_per_particle, converged_mask).
    """
    u0, v0 = vel(t, x0, y0)
    t1 = t + dt
    x = x0 + dt * u0
    y = y0 + dt * v0
    active = np.ones(np.shape(x0), dtype=bool)
    iters = np.zeros(np.shape(x0), dtype=int)
    for _ in range(maxiter):
        u1, v1 = vel(t1, x, y)
        fx = x - x0 - 0.5 * dt * (u0 + u1)
        fy = y - y0 - 0.5 * dt * (v0 + v1)
        ux, uy, vx, vy = _jacobian(vel, t1, x, y, h)
        ddx, ddy = _newton_step(fx, fy, ux, uy, vx, vy, 0.5 * dt)
        x = np.where(active, x + ddx, x)
        y = np.where(active, y + ddy, y)
        iters += active
        active &= np.hypot(ddx, ddy) > tol
        if not active.any():
            break
    return x, y, iters, ~active


def implicit_midpoint_newton(vel, t, x0, y0, dt, tol, maxiter, h):
    """x1 = x0 + dt u((x0+x1)/2, t+dt/2), solved by Newton with an Euler predictor. Symplectic."""
    u0, v0 = vel(t, x0, y0)
    tm = t + 0.5 * dt
    x = x0 + dt * u0
    y = y0 + dt * v0
    active = np.ones(np.shape(x0), dtype=bool)
    iters = np.zeros(np.shape(x0), dtype=int)
    for _ in range(maxiter):
        xm = 0.5 * (x0 + x)
        ym = 0.5 * (y0 + y)
        um, vm = vel(tm, xm, ym)
        fx = x - x0 - dt * um
        fy = y - y0 - dt * vm
        ux, uy, vx, vy = _jacobian(vel, tm, xm, ym, h)
        # dF/dx1 = I - dt * grad u(xm) * 1/2
        ddx, ddy = _newton_step(fx, fy, ux, uy, vx, vy, 0.5 * dt)
        x = np.where(active, x + ddx, x)
        y = np.where(active, y + ddy, y)
        iters += active
        active &= np.hypot(ddx, ddy) > tol
        if not active.any():
            break
    return x, y, iters, ~active


def rk4(vel, t, x0, y0, dt):
    k1u, k1v = vel(t, x0, y0)
    k2u, k2v = vel(t + 0.5 * dt, x0 + 0.5 * dt * k1u, y0 + 0.5 * dt * k1v)
    k3u, k3v = vel(t + 0.5 * dt, x0 + 0.5 * dt * k2u, y0 + 0.5 * dt * k2v)
    k4u, k4v = vel(t + dt, x0 + dt * k3u, y0 + dt * k3v)
    return (
        x0 + dt * (k1u + 2 * k2u + 2 * k3u + k4u) / 6.0,
        y0 + dt * (k1v + 2 * k2v + 2 * k3v + k4v) / 6.0,
    )


def rk2(vel, t, x0, y0, dt):
    """Explicit midpoint (Parcels' AdvectionRK2)."""
    u, v = vel(t, x0, y0)
    um, vm = vel(t + 0.5 * dt, x0 + 0.5 * dt * u, y0 + 0.5 * dt * v)
    return x0 + dt * um, y0 + dt * vm


# ---------------------------------------------------------------------------------------------
# Parcels kernels wrapping the same solvers. Need fieldset context: NEWTON_tol, NEWTON_maxiter, NEWTON_h.
# Iteration counts are accumulated into an optional particle Variable "newton_iters".


def _parcels_vel(fieldset, particles):
    return lambda t, x, y: fieldset.UV[t, particles.z, y, x, particles]


def _apply(particles, x1, y1, iters):
    particles.dx += x1 - particles.x
    particles.dy += y1 - particles.y
    try:
        particles.newton_iters += iters
    except (AttributeError, KeyError):
        pass


def AdvectionCN_Newton(particles, fieldset):  # pragma: no cover
    x1, y1, iters, _ = crank_nicolson_newton(
        _parcels_vel(fieldset, particles), particles.t, particles.x, particles.y, particles.dt,
        fieldset.NEWTON_tol, int(fieldset.NEWTON_maxiter), fieldset.NEWTON_h,
    )
    _apply(particles, x1, y1, iters)


def AdvectionIMP_Newton(particles, fieldset):  # pragma: no cover
    x1, y1, iters, _ = implicit_midpoint_newton(
        _parcels_vel(fieldset, particles), particles.t, particles.x, particles.y, particles.dt,
        fieldset.NEWTON_tol, int(fieldset.NEWTON_maxiter), fieldset.NEWTON_h,
    )
    _apply(particles, x1, y1, iters)
