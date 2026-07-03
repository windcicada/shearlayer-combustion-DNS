"""Morphology diagnostics for shear-layer validation outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _as_y_grid(y, z_shape):
    y_array = np.asarray(y, dtype=float)
    if y_array.ndim == 1:
        if y_array.shape[0] != z_shape[0]:
            raise ValueError("1D y length must match the first dimension of Z")
        return np.broadcast_to(y_array[:, None], z_shape)
    if y_array.shape != z_shape:
        raise ValueError("2D y must have the same shape as Z")
    return y_array


def _as_x_line(x, z_shape):
    x_array = np.asarray(x, dtype=float)
    if x_array.ndim == 1:
        if x_array.shape[0] != z_shape[1]:
            raise ValueError("1D x length must match the second dimension of Z")
        return x_array
    if x_array.shape != z_shape:
        raise ValueError("2D x must have the same shape as Z")
    return x_array[0, :]


def mixing_band_x_variation(Z, y, y_abs_max=5.0):
    """Return the mean row-wise x standard deviation inside ``|y| < y_abs_max``."""

    z = np.asarray(Z, dtype=float)
    y_grid = _as_y_grid(y, z.shape)
    mask = np.any(np.abs(y_grid) < float(y_abs_max), axis=1)
    if not np.any(mask):
        return float("nan")
    return float(np.nanmean(np.nanstd(z[mask, :], axis=1)))


def interface_y_at_level(Z, y, level=0.5):
    """Estimate the y-location where each x-column crosses ``Z == level``."""

    z = np.asarray(Z, dtype=float)
    y_grid = _as_y_grid(y, z.shape)
    nx = z.shape[1]
    interface_y = np.full(nx, np.nan, dtype=float)
    target = float(level)

    for ix in range(nx):
        z_col = z[:, ix]
        y_col = y_grid[:, ix]
        finite = np.isfinite(z_col) & np.isfinite(y_col)
        if np.count_nonzero(finite) < 2:
            continue

        z_valid = z_col[finite]
        y_valid = y_col[finite]
        delta = z_valid - target
        exact = np.flatnonzero(delta == 0.0)
        if exact.size:
            interface_y[ix] = y_valid[exact[0]]
            continue

        brackets = np.flatnonzero(delta[:-1] * delta[1:] < 0.0)
        if not brackets.size:
            continue

        i0 = brackets[0]
        z0 = z_valid[i0]
        z1 = z_valid[i0 + 1]
        y0 = y_valid[i0]
        y1 = y_valid[i0 + 1]
        interface_y[ix] = y0 + (target - z0) * (y1 - y0) / (z1 - z0)

    return interface_y


def interface_displacement_std(Z, y, level=0.5):
    """Return the nan-aware standard deviation of the interface y-location."""

    return float(np.nanstd(interface_y_at_level(Z, y, level=level)))


def interface_waviness_std(Z, x, y, level=0.5, trend_degree=1):
    """Return interface waviness after removing a polynomial streamwise trend."""

    z = np.asarray(Z, dtype=float)
    x_line = _as_x_line(x, z.shape)
    interface_y = interface_y_at_level(z, y, level=level)
    valid = np.isfinite(x_line) & np.isfinite(interface_y)
    degree = int(trend_degree)
    if degree < 0:
        raise ValueError("trend_degree must be non-negative")
    if np.count_nonzero(valid) < degree + 2:
        return float("nan")
    coeffs = np.polyfit(x_line[valid], interface_y[valid], degree)
    trend = np.polyval(coeffs, x_line[valid])
    return float(np.nanstd(interface_y[valid] - trend))


def interface_waviness_peak_to_peak(Z, x, y, level=0.5, trend_degree=1):
    """Return peak-to-peak interface waviness after trend removal."""

    z = np.asarray(Z, dtype=float)
    x_line = _as_x_line(x, z.shape)
    interface_y = interface_y_at_level(z, y, level=level)
    valid = np.isfinite(x_line) & np.isfinite(interface_y)
    degree = int(trend_degree)
    if degree < 0:
        raise ValueError("trend_degree must be non-negative")
    if np.count_nonzero(valid) < degree + 2:
        return float("nan")
    coeffs = np.polyfit(x_line[valid], interface_y[valid], degree)
    residual = interface_y[valid] - np.polyval(coeffs, x_line[valid])
    return float(np.nanmax(residual) - np.nanmin(residual))


def diagnose_npz(npz_path):
    """Load a validation NPZ and return morphology acceptance metrics."""

    with np.load(Path(npz_path)) as data:
        z = data["Z"]
        x = data["x"]
        y = data["y"]
        interface_y = interface_y_at_level(z, y, level=0.5)
        valid = np.isfinite(interface_y)
        return {
            "z_x_metric": mixing_band_x_variation(z, y),
            "interface_std": float(np.nanstd(interface_y)),
            "interface_waviness_std": interface_waviness_std(z, x, y),
            "interface_waviness_peak_to_peak": interface_waviness_peak_to_peak(z, x, y),
            "valid_interface_fraction": float(np.count_nonzero(valid) / interface_y.size),
        }
