"""Boundary-condition helpers for no-ghost-cell arrays."""

from __future__ import annotations

import numpy as np

from .config import CaseConfig
from .eos import conservative_to_primitive_z2, primitive_to_conservative_z2
from .grid import make_grid
from .initial import initial_conservative, mom_reproduction_conservative


def inlet_forcing_velocity(y, t, cfg: CaseConfig):
    """Return deterministic transverse inlet forcing for coordinate ``y`` and time ``t``."""

    y = np.asarray(y, dtype=float)
    if cfg.inlet_forcing_mode == "none" or cfg.inlet_forcing_amplitude == 0.0:
        return np.zeros_like(y, dtype=float)

    envelope = np.exp(-((y / cfg.inlet_forcing_width) ** 2))
    omega_t = 2.0 * np.pi * cfg.inlet_forcing_frequency * float(t)
    phase = omega_t + cfg.inlet_forcing_phase
    if cfg.inlet_forcing_mode == "sine":
        waveform = np.sin(phase)
    elif cfg.inlet_forcing_mode == "multi_sine":
        waveform = (
            np.sin(phase)
            + 0.5 * np.sin(2.0 * omega_t + cfg.inlet_forcing_phase + 2.1)
            + 0.25 * np.sin(3.0 * omega_t + cfg.inlet_forcing_phase + 4.2)
        ) / 1.75
    else:
        raise ValueError(f"unknown inlet_forcing_mode: {cfg.inlet_forcing_mode}")
    return cfg.inlet_forcing_amplitude * envelope * waveform


def _apply_mom_inlet_forcing(init, cfg: CaseConfig, t):
    if cfg.inlet_forcing_mode == "none" or cfg.inlet_forcing_amplitude == 0.0:
        return init[:, :, 0]

    _x, y = make_grid(cfg)
    rho, u, _v, p, _temperature, z, yvar, z2 = conservative_to_primitive_z2(
        init, cfg
    )
    forced_v = inlet_forcing_velocity(y[:, 0], t, cfg)
    return primitive_to_conservative_z2(
        rho[:, 0], u[:, 0], forced_v, p[:, 0], z[:, 0], yvar[:, 0], z2[:, 0], cfg
    )


def apply_boundary(U, cfg: CaseConfig, t=0.0):
    """Apply simple inlet, outlet, and far-field boundaries to a copy of ``U``."""

    bounded = np.array(U, dtype=float, copy=True)
    if bounded.shape not in ((6, cfg.ny, cfg.nx), (7, cfg.ny, cfg.nx)):
        raise ValueError("U shape must be (6 or 7, cfg.ny, cfg.nx)")

    if bounded.shape[0] == 7:
        init = mom_reproduction_conservative(cfg)
        inlet = _apply_mom_inlet_forcing(init, cfg, t)
    else:
        init = initial_conservative(cfg)
        inlet = init[:, :, 0]
    bounded[:, :, 0] = inlet
    if cfg.nx > 1:
        bounded[:, :, -1] = bounded[:, :, -2]

    bounded[:, 0, :] = init[:, 0, :]
    bounded[:, -1, :] = init[:, -1, :]
    if cfg.nx > 1:
        bounded[:, :, -1] = bounded[:, :, -2]

    return bounded
