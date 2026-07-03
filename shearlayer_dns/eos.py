"""Ideal-gas primitive/conservative variable conversions."""

from __future__ import annotations

import numpy as np

from .config import CaseConfig


def pressure_to_temperature(rho, p, cfg: CaseConfig):
    """Return nondimensional temperature from density and pressure."""

    rho, p = np.broadcast_arrays(
        np.asarray(rho, dtype=float),
        np.asarray(p, dtype=float),
    )
    if np.any((~np.isfinite(rho)) | (rho <= 0.0)):
        raise ValueError("rho must be finite positive")
    if np.any((~np.isfinite(p)) | (p <= 0.0)):
        raise ValueError("pressure must be finite positive")
    return cfg.gamma * cfg.mach**2 * p / rho


def temperature_to_pressure(rho, temperature, cfg: CaseConfig):
    """Return nondimensional pressure from density and temperature."""

    rho, temperature = np.broadcast_arrays(
        np.asarray(rho, dtype=float),
        np.asarray(temperature, dtype=float),
    )
    if np.any((~np.isfinite(rho)) | (rho <= 0.0)):
        raise ValueError("rho must be finite positive")
    if np.any((~np.isfinite(temperature)) | (temperature <= 0.0)):
        raise ValueError("temperature must be finite positive")
    return rho * temperature / (cfg.gamma * cfg.mach**2)


def primitive_to_conservative(rho, u, v, p, z, yvar, cfg: CaseConfig):
    """Convert primitive fields to ``(rho, rho*u, rho*v, rho*E, rho*Z, rho*Y)``."""

    rho, u, v, p, z, yvar = np.broadcast_arrays(
        np.asarray(rho, dtype=float),
        np.asarray(u, dtype=float),
        np.asarray(v, dtype=float),
        np.asarray(p, dtype=float),
        np.asarray(z, dtype=float),
        np.asarray(yvar, dtype=float),
    )
    if np.any((~np.isfinite(rho)) | (rho <= 0.0)):
        raise ValueError("rho must be finite positive")
    if np.any((~np.isfinite(p)) | (p <= 0.0)):
        raise ValueError("pressure must be finite positive")

    specific_total_energy = p / ((cfg.gamma - 1.0) * rho) + 0.5 * (u * u + v * v)
    return np.stack(
        (
            rho,
            rho * u,
            rho * v,
            rho * specific_total_energy,
            rho * z,
            rho * yvar,
        ),
        axis=0,
    )


def primitive_to_conservative_z2(rho, u, v, p, z, yvar, z2, cfg: CaseConfig):
    """Convert primitive fields to conservative fields including ``rho*Z2``."""

    base = primitive_to_conservative(rho, u, v, p, z, yvar, cfg)
    rho_b, z2_b = np.broadcast_arrays(
        np.asarray(rho, dtype=float),
        np.asarray(z2, dtype=float),
    )
    if np.any(~np.isfinite(z2_b)):
        raise ValueError("z2 must be finite")
    return np.concatenate((base, (rho_b * z2_b)[None, ...]), axis=0)


def conservative_to_primitive(U, cfg: CaseConfig):
    """Convert conservative fields back to ``rho, u, v, p, z, yvar``."""

    U = np.asarray(U, dtype=float)
    if U.shape[0] != 6:
        raise ValueError("U must have six conservative components on axis 0")
    if np.any(~np.isfinite(U)):
        raise ValueError("U must be finite")

    rho = U[0]
    if np.any((~np.isfinite(rho)) | (rho <= 0.0)):
        raise ValueError("rho component must be finite positive")

    inv_rho = 1.0 / rho
    u = U[1] * inv_rho
    v = U[2] * inv_rho
    specific_total_energy = U[3] * inv_rho
    kinetic = 0.5 * (u * u + v * v)
    p = (cfg.gamma - 1.0) * rho * (specific_total_energy - kinetic)
    if np.any((~np.isfinite(p)) | (p <= 0.0)):
        raise ValueError("pressure must be finite positive")
    z = U[4] * inv_rho
    yvar = U[5] * inv_rho
    return rho, u, v, p, z, yvar


def conservative_to_primitive_z2(U, cfg: CaseConfig):
    """Convert seven-component conservative fields back to MOM primitives."""

    U = np.asarray(U, dtype=float)
    if U.shape[0] != 7:
        raise ValueError("U must have seven conservative components on axis 0")
    if np.any(~np.isfinite(U)):
        raise ValueError("U must be finite")

    rho = U[0]
    if np.any((~np.isfinite(rho)) | (rho <= 0.0)):
        raise ValueError("rho component must be finite positive")

    inv_rho = 1.0 / rho
    u = U[1] * inv_rho
    v = U[2] * inv_rho
    specific_total_energy = U[3] * inv_rho
    kinetic = 0.5 * (u * u + v * v)
    p = (cfg.gamma - 1.0) * rho * (specific_total_energy - kinetic)
    if np.any((~np.isfinite(p)) | (p <= 0.0)):
        raise ValueError("pressure must be finite positive")

    temperature = pressure_to_temperature(rho, p, cfg)
    z = U[4] * inv_rho
    yvar = U[5] * inv_rho
    z2 = U[6] * inv_rho
    return rho, u, v, p, temperature, z, yvar, z2
