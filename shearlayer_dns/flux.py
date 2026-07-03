"""Euler and local Lax-Friedrichs flux helpers for phase-2 shear-layer work."""

from __future__ import annotations

import numpy as np

from .config import CaseConfig
from .eos import conservative_to_primitive, conservative_to_primitive_z2


def _as_state(U):
    U = np.asarray(U, dtype=float)
    if U.shape[0] not in (6, 7):
        raise ValueError("U must have six or seven conservative components on axis 0")
    if np.any(~np.isfinite(U)):
        raise ValueError("U must be finite")
    return U


def _primitive(U, cfg: CaseConfig):
    U = _as_state(U)
    if U.shape[0] == 7:
        rho, u, v, p, _temperature, z, yvar, z2 = conservative_to_primitive_z2(
            U, cfg
        )
        return rho, u, v, p, z, yvar, z2
    return conservative_to_primitive(U, cfg)


def euler_flux_x(U, cfg: CaseConfig):
    """Return inviscid Euler flux in the x direction with passive scalars."""

    U = _as_state(U)
    rho, u, v, p = _primitive(U, cfg)[:4]
    flux = np.empty_like(U, dtype=float)
    flux[0] = U[1]
    flux[1] = rho * u * u + p
    flux[2] = rho * u * v
    flux[3] = (U[3] + p) * u
    flux[4] = U[4] * u
    flux[5] = U[5] * u
    if U.shape[0] == 7:
        flux[6] = U[6] * u
    return flux


def euler_flux_y(U, cfg: CaseConfig):
    """Return inviscid Euler flux in the y direction with passive scalars."""

    U = _as_state(U)
    rho, u, v, p = _primitive(U, cfg)[:4]
    flux = np.empty_like(U, dtype=float)
    flux[0] = U[2]
    flux[1] = rho * u * v
    flux[2] = rho * v * v + p
    flux[3] = (U[3] + p) * v
    flux[4] = U[4] * v
    flux[5] = U[5] * v
    if U.shape[0] == 7:
        flux[6] = U[6] * v
    return flux


def max_wave_speed(U, cfg: CaseConfig):
    """Return global acoustic-advection speed max(|u|+c, |v|+c)."""

    rho, u, v, p = _primitive(U, cfg)[:4]
    c = np.sqrt(cfg.gamma * p / rho)
    speed = np.maximum(np.abs(u) + c, np.abs(v) + c)
    max_speed = float(np.max(speed))
    if not np.isfinite(max_speed) or max_speed <= 0.0:
        raise ValueError("max wave speed must be finite positive")
    return max_speed


def _directional_speed(U, cfg: CaseConfig, axis: str):
    rho, u, v, p = _primitive(U, cfg)[:4]
    c = np.sqrt(cfg.gamma * p / rho)
    velocity = u if axis == "x" else v
    return np.abs(velocity) + c


def rusanov_flux_x(UL, UR, cfg: CaseConfig):
    """Return Rusanov interface flux in x using left/right conservative states."""

    UL = _as_state(UL)
    UR = _as_state(UR)
    alpha = np.maximum(_directional_speed(UL, cfg, "x"), _directional_speed(UR, cfg, "x"))
    return 0.5 * (euler_flux_x(UL, cfg) + euler_flux_x(UR, cfg)) - 0.5 * alpha * (UR - UL)


def rusanov_flux_y(UL, UR, cfg: CaseConfig):
    """Return Rusanov interface flux in y using left/right conservative states."""

    UL = _as_state(UL)
    UR = _as_state(UR)
    alpha = np.maximum(_directional_speed(UL, cfg, "y"), _directional_speed(UR, cfg, "y"))
    return 0.5 * (euler_flux_y(UL, cfg) + euler_flux_y(UR, cfg)) - 0.5 * alpha * (UR - UL)
