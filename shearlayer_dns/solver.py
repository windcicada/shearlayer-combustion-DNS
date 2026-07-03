"""Small finite-volume solver for MOM shear-layer smoke tests."""

from __future__ import annotations

import numpy as np

from .boundary import apply_boundary
from .config import CaseConfig
from .eos import conservative_to_primitive, conservative_to_primitive_z2
from .flux import max_wave_speed, rusanov_flux_x, rusanov_flux_y
from .initial import initial_conservative, mom_reproduction_conservative
from .source_terms import scalar_source_rhs
from .transport import effective_transport
from .viscous_flux import scalar_diffusion_divergence, viscous_momentum_energy_rhs
from .weno import reconstruct_left_nonperiodic, reconstruct_right_nonperiodic


def compute_dt(U, cfg: CaseConfig):
    """Return a finite positive CFL step with configured diffusion caps."""

    speed = max_wave_speed(U, cfg)
    h = min(cfg.dx, cfg.dy)
    dt = cfg.cfl * h / speed
    U = np.asarray(U, dtype=float)
    if _is_mom_state(U, cfg):
        rho, u, v, _p, _temperature, _z, _yvar, _z2 = conservative_to_primitive_z2(
            U, cfg
        )
        coeffs = effective_transport(rho, u, v, cfg)
        nu_eff = coeffs["mu_eff"] / rho
        max_nu = float(np.max(nu_eff))
        max_d = float(np.max(coeffs["d_eff"]))
        if max_nu > 0.0:
            dt = min(dt, 0.25 * h * h / max_nu)
        if max_d > 0.0:
            dt = min(dt, 0.25 * h * h / max_d)
    elif cfg.diffusivity > 0.0:
        dt = min(dt, 0.25 * h * h / cfg.diffusivity)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("time step must be finite positive")
    return float(dt)


def _is_mom_state(U, cfg: CaseConfig):
    U = np.asarray(U)
    return cfg.case_family == "mom_reproduction" or U.shape[0] == 7


def _scalar_laplacian(q, cfg: CaseConfig):
    q = np.asarray(q, dtype=float)
    q_top = np.empty_like(q)
    q_bottom = np.empty_like(q)
    q_top[:-1, :] = q[1:, :]
    q_top[-1, :] = q[-1, :]
    q_bottom[1:, :] = q[:-1, :]
    q_bottom[0, :] = q[0, :]
    return (
        (np.roll(q, -1, axis=1) - 2.0 * q + np.roll(q, 1, axis=1)) / (cfg.dx * cfg.dx)
        + (q_top - 2.0 * q + q_bottom) / (cfg.dy * cfg.dy)
    )


def _rhs_inviscid_first_order(U, cfg: CaseConfig, t=0.0):
    Ub = apply_boundary(U, cfg, t=t)

    Fx_face = np.zeros_like(Ub)
    if cfg.nx > 1:
        Fx_face[:, :, :-1] = rusanov_flux_x(Ub[:, :, :-1], Ub[:, :, 1:], cfg)
    div_x = np.zeros_like(Ub)
    if cfg.nx > 2:
        div_x[:, :, 1:-1] = (Fx_face[:, :, 1:-1] - Fx_face[:, :, 0:-2]) / cfg.dx

    Fy_face = np.zeros_like(Ub)
    if cfg.ny > 1:
        Fy_face[:, :-1, :] = rusanov_flux_y(Ub[:, :-1, :], Ub[:, 1:, :], cfg)
    div_y = np.zeros_like(Ub)
    if cfg.ny > 2:
        div_y[:, 1:-1, :] = (Fy_face[:, 1:-1, :] - Fy_face[:, 0:-2, :]) / cfg.dy

    return -(div_x + div_y)


def _rhs_first_order(U, cfg: CaseConfig, t=0.0):
    Ub = apply_boundary(U, cfg, t=t)
    dU = _rhs_inviscid_first_order(U, cfg, t=t)

    if cfg.diffusivity > 0.0:
        rho, _u, _v, _p, z, yvar = conservative_to_primitive(Ub, cfg)
        dU[4] += cfg.diffusivity * rho * _scalar_laplacian(z, cfg)
        dU[5] += cfg.diffusivity * rho * _scalar_laplacian(yvar, cfg)

    return dU


def _rhs_inviscid_weno(U, cfg: CaseConfig, t=0.0):
    """Return a non-periodic WENO/Rusanov RHS with first-order smoke fallback.

    WENO can overshoot on very short or deliberately rough smoke states and
    produce invalid reconstructed density or pressure at an interface.  In that
    case the whole RHS falls back to the first-order path so short validation
    runs stay stable while preserving the higher-order option for benign states.
    """

    Ub = apply_boundary(U, cfg, t=t)

    try:
        Fx_face = np.zeros_like(Ub)
        if cfg.nx > 1:
            ULx = reconstruct_left_nonperiodic(
                Ub, axis=2, variant=cfg.weno_variant
            )[:, :, :-1]
            URx = reconstruct_right_nonperiodic(
                Ub, axis=2, variant=cfg.weno_variant
            )[:, :, :-1]
            Fx_face[:, :, :-1] = rusanov_flux_x(ULx, URx, cfg)
        div_x = np.zeros_like(Ub)
        if cfg.nx > 2:
            div_x[:, :, 1:-1] = (Fx_face[:, :, 1:-1] - Fx_face[:, :, 0:-2]) / cfg.dx

        Fy_face = np.zeros_like(Ub)
        if cfg.ny > 1:
            ULy = reconstruct_left_nonperiodic(
                Ub, axis=1, variant=cfg.weno_variant
            )[:, :-1, :]
            URy = reconstruct_right_nonperiodic(
                Ub, axis=1, variant=cfg.weno_variant
            )[:, :-1, :]
            Fy_face[:, :-1, :] = rusanov_flux_y(ULy, URy, cfg)
        div_y = np.zeros_like(Ub)
        if cfg.ny > 2:
            div_y[:, 1:-1, :] = (Fy_face[:, 1:-1, :] - Fy_face[:, 0:-2, :]) / cfg.dy
    except ValueError:
        return _rhs_inviscid_first_order(U, cfg, t=t)

    return -(div_x + div_y)


def _rhs_weno(U, cfg: CaseConfig, t=0.0):
    Ub = apply_boundary(U, cfg, t=t)
    dU = _rhs_inviscid_weno(U, cfg, t=t)

    if cfg.diffusivity > 0.0:
        rho, _u, _v, _p, z, yvar = conservative_to_primitive(Ub, cfg)
        dU[4] += cfg.diffusivity * rho * _scalar_laplacian(z, cfg)
        dU[5] += cfg.diffusivity * rho * _scalar_laplacian(yvar, cfg)

    return dU


def _rhs_inviscid(U, cfg: CaseConfig, t=0.0):
    if cfg.flux_scheme == "first_order":
        return _rhs_inviscid_first_order(U, cfg, t=t)
    if cfg.flux_scheme == "weno":
        return _rhs_inviscid_weno(U, cfg, t=t)
    raise ValueError(f"unknown flux_scheme: {cfg.flux_scheme}")


def rhs_mom_reproduction(U, cfg: CaseConfig, t=0.0):
    """Return the full seven-variable MOM reproduction right-hand side."""

    U = np.asarray(U, dtype=float)
    if U.shape[0] != 7:
        raise ValueError("MOM reproduction RHS requires seven conservative variables")

    dU = _rhs_inviscid(U, cfg, t=t)
    Ub = apply_boundary(U, cfg, t=t)
    primitives = conservative_to_primitive_z2(Ub, cfg)
    rho, u, v, _p, temperature, z, yvar, z2 = primitives
    coeffs = effective_transport(rho, u, v, cfg)

    if cfg.viscous_terms:
        viscous_coeffs = coeffs
        if not cfg.heat_diffusion:
            viscous_coeffs = dict(coeffs)
            viscous_coeffs["k_eff"] = np.zeros_like(coeffs["k_eff"])
        rhs_u, rhs_v, rhs_energy = viscous_momentum_energy_rhs(
            rho, u, v, temperature, viscous_coeffs, cfg
        )
        dU[1] += rhs_u
        dU[2] += rhs_v
        dU[3] += rhs_energy
        dU[4] += scalar_diffusion_divergence(
            rho, coeffs["d_eff"], z, cfg.dx, cfg.dy
        )
        dU[5] += scalar_diffusion_divergence(
            rho, coeffs["d_eff"], yvar, cfg.dx, cfg.dy
        )
        dU[6] += scalar_diffusion_divergence(
            rho, coeffs["d_eff"], z2, cfg.dx, cfg.dy
        )

    dU += scalar_source_rhs(Ub, cfg, primitives, coeffs)
    return dU


def rhs(U, cfg: CaseConfig, t=0.0):
    """Return the configured finite-volume right-hand side."""

    if _is_mom_state(U, cfg):
        return rhs_mom_reproduction(U, cfg, t=t)
    if cfg.flux_scheme == "first_order":
        return _rhs_first_order(U, cfg, t=t)
    if cfg.flux_scheme == "weno":
        return _rhs_weno(U, cfg, t=t)
    raise ValueError(f"unknown flux_scheme: {cfg.flux_scheme}")


def _check_positive_state(U, cfg: CaseConfig):
    if np.asarray(U).shape[0] == 7:
        rho, _u, _v, p, _temperature, _z, _yvar, _z2 = conservative_to_primitive_z2(
            U, cfg
        )
    else:
        rho, _u, _v, p, _z, _yvar = conservative_to_primitive(U, cfg)
    if np.any(~np.isfinite(U)) or np.any(~np.isfinite(rho)) or np.any(~np.isfinite(p)):
        raise ValueError("state must remain finite")
    if np.any(rho <= 0.0) or np.any(p <= 0.0):
        raise ValueError("density and pressure must remain positive")


def _check_finite_positive_density(U):
    if np.any(~np.isfinite(U)):
        raise ValueError("state must remain finite")
    if np.any((~np.isfinite(U[0])) | (U[0] <= 0.0)):
        raise ValueError("density must remain finite positive")


def _sanitize_state(U, cfg: CaseConfig, t=0.0):
    U = apply_boundary(np.asarray(U, dtype=float), cfg, t=t)
    _check_finite_positive_density(U)
    U[4] = np.clip(U[4], 0.0, U[0])
    U[5] = np.clip(U[5], 0.0, U[0])
    if U.shape[0] == 7:
        rho = U[0]
        z = U[4] / rho
        z2 = U[6] / rho
        z2 = np.clip(z2, z * z, z)
        U[6] = rho * z2
    _check_positive_state(U, cfg)
    return U


def step_euler(U, cfg: CaseConfig, dt=None, t=0.0):
    """Advance one explicit Euler step.

    The passive-scalar conservative fields are clipped to ``[0, rho]`` after the
    update as a smoke-test stability guard for this deliberately first-order
    baseline.
    """

    if dt is None:
        dt = compute_dt(U, cfg)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite positive")

    return _sanitize_state(
        np.asarray(U, dtype=float) + float(dt) * rhs(U, cfg, t=t),
        cfg,
        t=float(t) + float(dt),
    )


def step_rk3(U, cfg: CaseConfig, dt=None, t=0.0):
    """Advance one SSP-RK3 step with boundary, scalar, and positivity checks."""

    if dt is None:
        dt = compute_dt(U, cfg)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite positive")

    U0 = np.asarray(U, dtype=float)
    dt = float(dt)
    t0 = float(t)
    # SSP-RK3 stage states approximate times t+dt, t+0.5*dt, and t+dt.
    U1 = _sanitize_state(U0 + dt * rhs(U0, cfg, t=t0), cfg, t=t0 + dt)
    U2 = _sanitize_state(
        0.75 * U0 + 0.25 * (U1 + dt * rhs(U1, cfg, t=t0 + dt)),
        cfg,
        t=t0 + 0.5 * dt,
    )
    return _sanitize_state(
        (1.0 / 3.0) * U0 + (2.0 / 3.0) * (U2 + dt * rhs(U2, cfg, t=t0 + 0.5 * dt)),
        cfg,
        t=t0 + dt,
    )


def _history_entry(t, dt, U, cfg: CaseConfig):
    if np.asarray(U).shape[0] == 7:
        rho, _u, _v, p, _temperature, z, yvar, z2 = conservative_to_primitive_z2(
            U, cfg
        )
    else:
        rho, _u, _v, p, z, yvar = conservative_to_primitive(U, cfg)
        z2 = None
    entry = {
        "t": float(t),
        "dt": float(dt),
        "min_rho": float(np.min(rho)),
        "min_p": float(np.min(p)),
        "max_speed": float(max_wave_speed(U, cfg)),
        "min_z": float(np.min(z)),
        "max_z": float(np.max(z)),
        "min_y": float(np.min(yvar)),
        "max_y": float(np.max(yvar)),
    }
    if z2 is not None:
        zvar = z2 - z * z
        entry.update(
            {
                "min_z2": float(np.min(z2)),
                "max_z2": float(np.max(z2)),
                "min_zvar": float(np.min(zvar)),
                "max_zvar": float(np.max(zvar)),
            }
        )
    return entry


def run_case(
    cfg: CaseConfig,
    t_end=0.1,
    max_steps=100,
    progress_interval=None,
    progress_callback=None,
):
    """Run a small configured explicit case and return ``(U, history)``."""

    if progress_interval is not None:
        progress_interval = int(progress_interval)
        if progress_interval <= 0:
            raise ValueError("progress_interval must be positive")

    if cfg.case_family == "mom_reproduction" or cfg.track_z2:
        U = apply_boundary(mom_reproduction_conservative(cfg), cfg, t=0.0)
    else:
        U = apply_boundary(initial_conservative(cfg), cfg, t=0.0)
    history = []
    t = 0.0
    steps = 0

    while t < t_end and steps < max_steps:
        dt = min(compute_dt(U, cfg), t_end - t)
        if cfg.time_integrator == "euler":
            U = step_euler(U, cfg, dt=dt, t=t)
        elif cfg.time_integrator == "rk3":
            U = step_rk3(U, cfg, dt=dt, t=t)
        else:
            raise ValueError(f"unknown time_integrator: {cfg.time_integrator}")
        t += dt
        steps += 1
        entry = _history_entry(t, dt, U, cfg)
        entry["step"] = int(steps)
        history.append(entry)
        if (
            progress_callback is not None
            and progress_interval is not None
            and steps % progress_interval == 0
        ):
            progress_callback(history[-1])

    return U, history
