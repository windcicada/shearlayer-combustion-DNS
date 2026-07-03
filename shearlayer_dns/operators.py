"""Small analytic operators used by phase-1 tests."""

from __future__ import annotations

import numpy as np


def constant_state_residual(U):
    """Return a periodic variation residual that is exactly zero for constants."""

    arr = np.asarray(U, dtype=float)
    residual = np.zeros_like(arr, dtype=float)
    if arr.ndim == 2:
        residual += np.roll(arr, -1, axis=-1) - np.roll(arr, 1, axis=-1)
    elif arr.ndim >= 3:
        residual += np.roll(arr, -1, axis=-1) - np.roll(arr, 1, axis=-1)
        residual += np.roll(arr, -1, axis=-2) - np.roll(arr, 1, axis=-2)
    return residual


def advect_periodic_1d(phi, u: float, dx: float, dt: float):
    """Advect a periodic 1D field by the exact displacement ``u * dt``.

    Integer-cell displacements use ``np.roll`` exactly. Fractional-cell
    displacements use a Fourier shift, which is exact for resolved periodic
    Fourier modes.
    """

    if dx <= 0.0:
        raise ValueError("dx must be positive")
    arr = np.asarray(phi, dtype=float)
    if arr.shape[-1] == 0:
        raise ValueError("phi must contain at least one point")

    shift_cells = float(u) * float(dt) / float(dx)
    integer_shift = int(np.rint(shift_cells))
    if np.isclose(shift_cells, integer_shift, rtol=0.0, atol=1e-12):
        return np.roll(arr, integer_shift, axis=-1)

    n = arr.shape[-1]
    frequencies = np.fft.fftfreq(n)
    phase = np.exp(-2.0j * np.pi * frequencies * shift_cells)
    shape = (1,) * (arr.ndim - 1) + (n,)
    shifted = np.fft.ifft(np.fft.fft(arr, axis=-1) * phase.reshape(shape), axis=-1)
    return np.real_if_close(shifted, tol=1000)
