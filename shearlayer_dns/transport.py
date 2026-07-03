"""Transport coefficient utilities for MOM shear-layer validation."""

from __future__ import annotations

import numpy as np


def _validate_spacing(dx, dy):
    dx = float(dx)
    dy = float(dy)
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError("dx and dy must be positive")
    return dx, dy


def gradient_centered(q, dx, dy):
    """Return dq/dx and dq/dy using centered NumPy gradients."""

    dx, dy = _validate_spacing(dx, dy)
    q = np.asarray(q, dtype=float)
    dq_dy, dq_dx = np.gradient(q, dy, dx, edge_order=1)
    return dq_dx, dq_dy


def strain_components(u, v, dx, dy):
    """Return strain tensor components, divergence, and |S|."""

    dx, dy = _validate_spacing(dx, dy)
    u, v = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(v, dtype=float))

    du_dx, du_dy = gradient_centered(u, dx, dy)
    dv_dx, dv_dy = gradient_centered(v, dx, dy)

    s11 = du_dx
    s22 = dv_dy
    s12 = 0.5 * (du_dy + dv_dx)
    div_u = du_dx + dv_dy
    strain_magnitude = np.sqrt(2.0 * (s11 * s11 + s22 * s22 + 2.0 * s12 * s12))
    return s11, s22, s12, div_u, strain_magnitude


def _validate_density(rho):
    rho = np.asarray(rho, dtype=float)
    if np.any((~np.isfinite(rho)) | (rho < 0.0)):
        raise ValueError("rho must be finite non-negative")
    return rho


def effective_transport(rho, u, v, cfg):
    """Return molecular, turbulent, and effective transport coefficients."""

    rho = _validate_density(rho)
    u, v, rho = np.broadcast_arrays(
        np.asarray(u, dtype=float), np.asarray(v, dtype=float), rho
    )
    dx, dy = _validate_spacing(cfg.dx, cfg.dy)

    mu = np.full_like(rho, 1.0 / float(cfg.reynolds), dtype=float)
    if cfg.sgs_model == "smagorinsky":
        _s11, _s22, _s12, _div_u, strain_magnitude = strain_components(u, v, dx, dy)
        filter_width = np.sqrt(dx * dy)
        mu_t = rho * (float(cfg.cs) * filter_width) ** 2 * strain_magnitude
        mu_t = np.maximum(mu_t, 0.0)
    else:
        mu_t = np.zeros_like(rho, dtype=float)

    mu_eff = mu + mu_t
    d_mol = np.zeros_like(rho, dtype=float)
    d_t = np.zeros_like(rho, dtype=float)
    positive_rho = rho > 0.0
    d_mol[positive_rho] = mu[positive_rho] / (
        rho[positive_rho] * float(cfg.scalar_schmidt)
    )
    d_t[positive_rho] = mu_t[positive_rho] / (
        rho[positive_rho] * float(cfg.turbulent_schmidt)
    )
    d_eff = d_mol + d_t

    heat_scale = (float(cfg.gamma) - 1.0) * float(cfg.mach) ** 2
    k_eff = mu / (float(cfg.prandtl) * heat_scale) + mu_t / (
        float(cfg.turbulent_prandtl) * heat_scale
    )

    return {
        "mu": mu,
        "mu_t": mu_t,
        "mu_eff": mu_eff,
        "d_eff": d_eff,
        "k_eff": k_eff,
    }
