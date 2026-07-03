"""Structured-grid helpers."""

from __future__ import annotations

import numpy as np

from .config import CaseConfig


def make_grid(cfg: CaseConfig):
    """Return cell-centered ``x, y`` meshgrids for the configured domain."""

    x = (np.arange(cfg.nx, dtype=float) + 0.5) * cfg.dx
    y = cfg.y_min + (np.arange(cfg.ny, dtype=float) + 0.5) * cfg.dy
    return np.meshgrid(x, y, indexing="xy")
