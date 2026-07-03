"""Low-resolution scalar viscous/diffusive helpers."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .config import CaseConfig


def physical_mu(cfg: CaseConfig) -> float:
    """Return nondimensional molecular viscosity, using ``mu = 1 / Re``."""

    mu = 1.0 / float(cfg.reynolds)
    if not np.isfinite(mu) or mu <= 0.0:
        raise ValueError("physical viscosity must be finite positive")
    return mu


def scalar_diffusivity(cfg: CaseConfig, mu: Optional[float] = None) -> float:
    """Return scalar diffusivity, preferring cfg.diffusivity when positive."""

    if getattr(cfg, "diffusivity", 0.0) > 0.0 and mu is None:
        diffusivity = float(cfg.diffusivity)
    else:
        if mu is None:
            mu = physical_mu(cfg)
        diffusivity = float(mu) / float(cfg.prandtl)
    if not np.isfinite(diffusivity) or diffusivity < 0.0:
        raise ValueError("scalar diffusivity must be finite non-negative")
    return diffusivity


def laplacian_periodic_x_neumann_y(q, dx: float, dy: float):
    """Second-order scalar Laplacian with x-periodic and y zero-gradient edges."""

    q = np.asarray(q, dtype=float)
    if q.ndim < 2:
        raise ValueError("q must have at least y and x dimensions")
    if np.any(~np.isfinite(q)):
        raise ValueError("q must be finite")
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError("dx and dy must be positive")

    q_xx = (np.roll(q, -1, axis=-1) - 2.0 * q + np.roll(q, 1, axis=-1)) / (dx * dx)

    q_pad = np.pad(q, [(0, 0)] * (q.ndim - 2) + [(1, 1), (0, 0)], mode="edge")
    center = q_pad[..., 1:-1, :]
    q_yy = (q_pad[..., 2:, :] - 2.0 * center + q_pad[..., :-2, :]) / (dy * dy)
    return q_xx + q_yy
