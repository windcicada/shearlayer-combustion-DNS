"""Quadratic reaction source used by the MOM_TPDF reference checks."""

from __future__ import annotations

import numpy as np


def reaction_source(z, yvar, k_react: float, z_st: float):
    """Evaluate ``K * (Z/Zst - Y) * ((1-Z)/(1-Zst) - Y)`` pointwise."""

    if not 0.0 < z_st < 1.0:
        raise ValueError("z_st must lie strictly between 0 and 1")
    z = np.asarray(z, dtype=float)
    yvar = np.asarray(yvar, dtype=float)
    first = z / z_st - yvar
    second = (1.0 - z) / (1.0 - z_st) - yvar
    return float(k_react) * first * second


def mom_progress_source(z, yvar, k_react: float = 0.1, z_st: float = 0.5):
    """Evaluate the clipped MOM_TPDF progress-variable source."""

    if not 0.0 < z_st < 1.0:
        raise ValueError("z_st must lie strictly between 0 and 1")
    if k_react < 0.0:
        raise ValueError("k_react must be non-negative")
    z = np.clip(np.asarray(z, dtype=float), 0.0, 1.0)
    yvar = np.asarray(yvar, dtype=float)
    first = z / z_st - yvar
    second = (1.0 - z) / (1.0 - z_st) - yvar
    source = float(k_react) * first * second
    return np.maximum(source, 0.0)
