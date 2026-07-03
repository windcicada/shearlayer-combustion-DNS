"""Second-order centered viscous flux utilities."""

from __future__ import annotations

import numpy as np


def _validate_spacing(dx, dy):
    dx = float(dx)
    dy = float(dy)
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError("dx and dy must be positive")
    return dx, dy


def _as_finite_array(name, value):
    arr = np.asarray(value, dtype=float)
    if np.any(~np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _as_nonnegative_array(name, value):
    arr = _as_finite_array(name, value)
    if np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return arr


def _as_positive_array(name, value):
    arr = _as_finite_array(name, value)
    if np.any(arr <= 0.0):
        raise ValueError(f"{name} must be positive")
    return arr


def _gradient_centered(q, dx, dy):
    dx, dy = _validate_spacing(dx, dy)
    q = _as_finite_array("q", q)
    dq_dy, dq_dx = np.gradient(q, dy, dx, edge_order=1)
    return dq_dx, dq_dy


def divergence_centered(fx, fy, dx, dy):
    """Return dfx/dx + dfy/dy with non-periodic centered gradients."""

    dx, dy = _validate_spacing(dx, dy)
    fx, fy = np.broadcast_arrays(
        _as_finite_array("fx", fx), _as_finite_array("fy", fy)
    )
    _dfx_dy, dfx_dx = np.gradient(fx, dy, dx, edge_order=1)
    dfy_dy, _dfy_dx = np.gradient(fy, dy, dx, edge_order=1)
    return dfx_dx + dfy_dy


def stress_tensor(mu_eff, u, v, dx, dy):
    """Return Newtonian stress components tau_xx, tau_xy, and tau_yy."""

    dx, dy = _validate_spacing(dx, dy)
    mu_eff, u, v = np.broadcast_arrays(
        _as_nonnegative_array("mu_eff", mu_eff),
        _as_finite_array("u", u),
        _as_finite_array("v", v),
    )
    du_dx, du_dy = _gradient_centered(u, dx, dy)
    dv_dx, dv_dy = _gradient_centered(v, dx, dy)
    div_u = du_dx + dv_dy

    tau_xx = mu_eff * (2.0 * du_dx - (2.0 / 3.0) * div_u)
    tau_yy = mu_eff * (2.0 * dv_dy - (2.0 / 3.0) * div_u)
    tau_xy = mu_eff * (du_dy + dv_dx)
    return tau_xx, tau_xy, tau_yy


def heat_flux(k_eff, temperature, dx, dy):
    """Return qx, qy where q = -k_eff grad(T)."""

    dx, dy = _validate_spacing(dx, dy)
    k_eff, temperature = np.broadcast_arrays(
        _as_nonnegative_array("k_eff", k_eff),
        _as_finite_array("temperature", temperature),
    )
    dT_dx, dT_dy = _gradient_centered(temperature, dx, dy)
    return -k_eff * dT_dx, -k_eff * dT_dy


def scalar_diffusion_divergence(rho, d_eff, phi, dx, dy):
    """Return div(rho * d_eff * grad(phi)) for a positive RHS diffusion term."""

    dx, dy = _validate_spacing(dx, dy)
    rho, d_eff, phi = np.broadcast_arrays(
        _as_nonnegative_array("rho", rho),
        _as_nonnegative_array("d_eff", d_eff),
        _as_finite_array("phi", phi),
    )
    dphi_dx, dphi_dy = _gradient_centered(phi, dx, dy)
    coeff = rho * d_eff
    return divergence_centered(coeff * dphi_dx, coeff * dphi_dy, dx, dy)


def viscous_momentum_energy_rhs(rho, u, v, temperature, coeffs, cfg):
    """Return viscous RHS terms for x-momentum, y-momentum, and energy."""

    dx, dy = _validate_spacing(cfg.dx, cfg.dy)
    rho, u, v, temperature = np.broadcast_arrays(
        _as_positive_array("rho", rho),
        _as_finite_array("u", u),
        _as_finite_array("v", v),
        _as_finite_array("temperature", temperature),
    )
    mu_eff = _as_nonnegative_array("mu_eff", coeffs["mu_eff"])
    k_eff = _as_nonnegative_array("k_eff", coeffs["k_eff"])
    mu_eff, k_eff, u, v, temperature = np.broadcast_arrays(
        mu_eff, k_eff, u, v, temperature
    )

    tau_xx, tau_xy, tau_yy = stress_tensor(mu_eff, u, v, dx, dy)
    qx, qy = heat_flux(k_eff, temperature, dx, dy)

    rhs_mom_u = divergence_centered(tau_xx, tau_xy, dx, dy)
    rhs_mom_v = divergence_centered(tau_xy, tau_yy, dx, dy)
    rhs_energy = divergence_centered(
        u * tau_xx + v * tau_xy - qx,
        u * tau_xy + v * tau_yy - qy,
        dx,
        dy,
    )
    return rhs_mom_u, rhs_mom_v, rhs_energy
