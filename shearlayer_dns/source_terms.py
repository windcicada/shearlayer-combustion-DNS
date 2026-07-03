"""Independent scalar source-term helpers for MOM shear-layer validation."""

from __future__ import annotations

import numpy as np

from mom_shear_layer_validation.reaction import mom_progress_source


def _require_finite_nonnegative(name: str, value):
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    if np.any(array < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return array


def z2_dissipation_source(rho, z, z2, d_eff, cfg):
    """Return the modeled negative dissipation source for the Z2 equation."""

    rho = _require_finite_nonnegative("rho", rho)
    d_eff = _require_finite_nonnegative("d_eff", d_eff)
    z = np.asarray(z, dtype=float)
    z2 = np.asarray(z2, dtype=float)
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(z2)):
        raise ValueError("z and z2 must be finite")
    if cfg.c_phi <= 0.0:
        raise ValueError("c_phi must be positive")
    if cfg.dx <= 0.0 or cfg.dy <= 0.0:
        raise ValueError("dx and dy must be positive")

    zvar = np.maximum(z2 - z * z, 0.0)
    delta2 = cfg.dx * cfg.dy
    chi = 2.0 * cfg.c_phi * d_eff * zvar / delta2
    return -rho * chi


def scalar_source_rhs(U, cfg, primitives, coeffs):
    """Build a conservative RHS array containing only scalar source terms."""

    rhs = np.zeros_like(U, dtype=float)
    if len(primitives) < 8:
        raise ValueError(
            "primitives must include (rho,u,v,p,temperature,z,yvar,z2)"
        )

    rho = np.asarray(primitives[0], dtype=float)
    z = np.asarray(primitives[5], dtype=float)
    yvar = np.asarray(primitives[6], dtype=float)
    z2 = np.asarray(primitives[7], dtype=float)

    if cfg.reaction_source:
        if rhs.shape[0] <= 5:
            raise ValueError("reaction source requires U with at least 6 variables")
        rhs[5] += rho * mom_progress_source(z, yvar, cfg.k_react, cfg.z_st)

    if cfg.track_z2:
        if rhs.shape[0] <= 6:
            raise ValueError("track_z2 requires U with at least 7 variables")
        if "d_eff" not in coeffs:
            raise ValueError("coeffs must include d_eff when track_z2 is enabled")
        rhs[6] += z2_dissipation_source(rho, z, z2, coeffs["d_eff"], cfg)

    return rhs
