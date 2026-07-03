"""Initial conditions for the MOM shear-layer validation case."""

from __future__ import annotations

import numpy as np

from .config import CaseConfig
from .eos import primitive_to_conservative, primitive_to_conservative_z2
from .grid import make_grid


def base_velocity(cfg: CaseConfig, y):
    """Return the hyperbolic-tangent streamwise base velocity."""

    y = np.asarray(y, dtype=float)
    R = (1.0 - cfg.u2) / (1.0 + cfg.u2)
    return (1.0 + R * np.tanh(2.0 * y)) / (1.0 + R)


def initial_primitive(cfg: CaseConfig, perturbation_amplitude=None):
    """Return ``rho, u, v, p, Z, Y`` initial primitive fields."""

    x, y = make_grid(cfg)
    shape = x.shape
    amplitude = (
        cfg.perturbation_amplitude
        if perturbation_amplitude is None
        else float(perturbation_amplitude)
    )

    rho = np.ones(shape, dtype=float)
    p = np.full(shape, 1.0 / cfg.gamma, dtype=float)
    z = 0.5 * (np.tanh(2.0 * y) + 1.0)
    yvar = 1.0 - z
    u = base_velocity(cfg, y)
    v = np.zeros(shape, dtype=float)

    if amplitude > 0.0 and cfg.perturbation_mode == "random":
        rng = np.random.default_rng(cfg.random_seed)
        local_scale = amplitude * np.maximum(np.abs(u), 1.0e-12)
        u = u + local_scale * rng.uniform(-1.0, 1.0, size=shape)
        v = v + local_scale * rng.uniform(-1.0, 1.0, size=shape)
    elif amplitude > 0.0 and cfg.perturbation_mode == "sinusoidal":
        x_inlet = x - x[:, :1]
        v = v + amplitude * np.sin(
            2.0 * np.pi * x_inlet / cfg.perturbation_wavelength
            + cfg.perturbation_phase
        ) * np.exp(-(y / cfg.perturbation_width) ** 2)

    return rho, u, v, p, z, yvar


def initial_conservative(cfg: CaseConfig, perturbation_amplitude=None):
    """Return conservative initial fields with six components."""

    return primitive_to_conservative(
        *initial_primitive(cfg, perturbation_amplitude=perturbation_amplitude),
        cfg,
    )


def mom_pressure(cfg: CaseConfig):
    """Return the uniform MOM_TPDF reproduction pressure."""

    return 1.0 / (cfg.gamma * cfg.mach**2)


def mom_temperature(cfg: CaseConfig, u):
    """Return the MOM_TPDF reproduction temperature profile."""

    u = np.asarray(u, dtype=float)
    denominator = 1.0 - cfg.u2
    return (
        (1.0 - u) / denominator
        + (u - cfg.u2) / denominator
        + 0.5 * (cfg.gamma - 1.0) * cfg.mach**2 * (1.0 - u) * (u - cfg.u2)
    )


def mom_reproduction_primitive(cfg: CaseConfig, perturbation_amplitude=None):
    """Return ``rho, u, v, p, T, Z, Y, Z2`` for MOM_TPDF reproduction."""

    x, y = make_grid(cfg)
    shape = y.shape
    amplitude = (
        cfg.perturbation_amplitude
        if perturbation_amplitude is None
        else float(perturbation_amplitude)
    )

    z = 0.5 * (np.tanh(2.0 * y) + 1.0)
    yvar = 1.0 - z
    z2 = z * z
    u = base_velocity(cfg, y)
    v = np.zeros(shape, dtype=float)

    if amplitude > 0.0 and cfg.perturbation_mode == "random":
        rng = np.random.default_rng(cfg.random_seed)
        local_scale = amplitude * np.maximum(np.abs(u), 1.0e-12)
        u = u + local_scale * rng.uniform(-1.0, 1.0, size=shape)
        v = v + local_scale * rng.uniform(-1.0, 1.0, size=shape)
    elif amplitude > 0.0 and cfg.perturbation_mode == "sinusoidal":
        x_inlet = x - x[:, :1]
        v = v + amplitude * np.sin(
            2.0 * np.pi * x_inlet / cfg.perturbation_wavelength
            + cfg.perturbation_phase
        ) * np.exp(-(y / cfg.perturbation_width) ** 2)

    temperature = mom_temperature(cfg, u)
    p = np.full(shape, mom_pressure(cfg), dtype=float)
    rho = cfg.gamma * cfg.mach**2 * p / temperature

    return rho, u, v, p, temperature, z, yvar, z2


def mom_reproduction_conservative(cfg: CaseConfig, perturbation_amplitude=None):
    """Return seven-component conservative MOM_TPDF reproduction fields."""

    rho, u, v, p, _temperature, z, yvar, z2 = mom_reproduction_primitive(
        cfg, perturbation_amplitude=perturbation_amplitude
    )
    return primitive_to_conservative_z2(rho, u, v, p, z, yvar, z2, cfg)
