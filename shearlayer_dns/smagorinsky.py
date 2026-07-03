"""Smagorinsky eddy-viscosity utility."""

from __future__ import annotations

import numpy as np

from .transport import strain_components


def smagorinsky_mu_t(rho, u, v, dx, dy, cs):
    """Return non-negative Smagorinsky turbulent viscosity."""

    rho, u, v = np.broadcast_arrays(
        np.asarray(rho, dtype=float),
        np.asarray(u, dtype=float),
        np.asarray(v, dtype=float),
    )
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError("dx and dy must be positive")
    if cs < 0.0:
        raise ValueError("cs must be non-negative")
    if np.any((~np.isfinite(rho)) | (rho < 0.0)):
        raise ValueError("rho must be finite non-negative")

    _s11, _s22, _s12, _div_u, strain_magnitude = strain_components(u, v, dx, dy)
    filter_width = np.sqrt(dx * dy)
    mu_t = rho * (cs * filter_width) ** 2 * strain_magnitude
    return np.maximum(mu_t, 0.0)
