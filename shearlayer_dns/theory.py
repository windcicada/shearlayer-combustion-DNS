"""Analytic phase-1 reference relations."""

from __future__ import annotations

import numpy as np


def diffuse_fourier_mode(amplitude, diffusivity: float, wave_number: float, time: float):
    """Return Fourier-mode amplitude after diffusion: ``A exp(-D k^2 t)``."""

    return np.asarray(amplitude, dtype=float) * np.exp(
        -float(diffusivity) * float(wave_number) ** 2 * float(time)
    )


def reaction_moment_reference(stats, k_react: float, z_st: float):
    """Evaluate the block-mean quadratic source from block moments.

    Required stats keys are ``z_mean``, ``y_mean``, ``z_var``, ``y_var``, and
    ``zy_cov``.
    """

    if not 0.0 < z_st < 1.0:
        raise ValueError("z_st must lie strictly between 0 and 1")

    z_mean = _stat(stats, "z_mean")
    y_mean = _stat(stats, "y_mean")
    z_var = _stat(stats, "z_var")
    y_var = _stat(stats, "y_var")
    zy_cov = _stat(stats, "zy_cov")

    z2_mean = z_var + z_mean * z_mean
    y2_mean = y_var + y_mean * y_mean
    zy_mean = zy_cov + z_mean * y_mean

    z_st_comp = 1.0 - z_st
    source_mean = (
        (z_mean - z2_mean) / (z_st * z_st_comp)
        - y_mean / z_st_comp
        + zy_mean * (1.0 / z_st_comp - 1.0 / z_st)
        + y2_mean
    )
    return float(k_react) * source_mean


def _stat(stats, name: str):
    if isinstance(stats, dict):
        value = stats[name]
    else:
        value = getattr(stats, name)
    return np.asarray(value, dtype=float)
