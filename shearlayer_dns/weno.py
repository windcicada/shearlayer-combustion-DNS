"""Small periodic fifth-order WENO reconstruction utilities.

The functions below implement scalar WENO-JS and WENO-Z reconstruction.  They
reconstruct the left and right states at the positive face of each cell along
``axis``; for example index ``i`` is the face between cell ``i`` and periodic
cell ``i + 1``.
"""

from __future__ import annotations

import numpy as np


def _validate(q, axis: int):
    q = np.asarray(q, dtype=float)
    if q.ndim == 0:
        raise ValueError("q must be an array")
    axis = np.core.numeric.normalize_axis_index(axis, q.ndim)
    if q.shape[axis] < 5:
        raise ValueError("WENO5 reconstruction needs at least five points")
    if np.any(~np.isfinite(q)):
        raise ValueError("q must be finite")
    return q, axis


def _validate_nonperiodic(q, axis: int):
    q = np.asarray(q, dtype=float)
    if q.ndim == 0:
        raise ValueError("q must be an array")
    axis = np.core.numeric.normalize_axis_index(axis, q.ndim)
    if np.any(~np.isfinite(q)):
        raise ValueError("q must be finite")
    return q, axis


def _validate_variant(variant: str):
    if variant not in {"js", "z"}:
        raise ValueError(f"unknown WENO variant: {variant}")
    return variant


def _weno_left(qm2, qm1, q0, qp1, qp2, epsilon: float, variant: str):
    variant = _validate_variant(variant)

    p0 = (2.0 * qm2 - 7.0 * qm1 + 11.0 * q0) / 6.0
    p1 = (-qm1 + 5.0 * q0 + 2.0 * qp1) / 6.0
    p2 = (2.0 * q0 + 5.0 * qp1 - qp2) / 6.0

    beta0 = (
        (13.0 / 12.0) * (qm2 - 2.0 * qm1 + q0) ** 2
        + 0.25 * (qm2 - 4.0 * qm1 + 3.0 * q0) ** 2
    )
    beta1 = (
        (13.0 / 12.0) * (qm1 - 2.0 * q0 + qp1) ** 2
        + 0.25 * (qm1 - qp1) ** 2
    )
    beta2 = (
        (13.0 / 12.0) * (q0 - 2.0 * qp1 + qp2) ** 2
        + 0.25 * (3.0 * q0 - 4.0 * qp1 + qp2) ** 2
    )

    if variant == "js":
        a0 = 0.1 / (epsilon + beta0) ** 2
        a1 = 0.6 / (epsilon + beta1) ** 2
        a2 = 0.3 / (epsilon + beta2) ** 2
    else:
        tau5 = np.abs(beta0 - beta2)
        a0 = 0.1 * (1.0 + (tau5 / (beta0 + epsilon)) ** 2)
        a1 = 0.6 * (1.0 + (tau5 / (beta1 + epsilon)) ** 2)
        a2 = 0.3 * (1.0 + (tau5 / (beta2 + epsilon)) ** 2)
    asum = a0 + a1 + a2
    return (a0 * p0 + a1 * p1 + a2 * p2) / asum


def reconstruct_left_periodic(
    q, axis: int = -1, epsilon: float = 1.0e-6, variant: str = "js"
):
    """Return WENO left states at positive periodic faces along ``axis``."""

    q, axis = _validate(q, axis)
    variant = _validate_variant(variant)
    qm2 = np.roll(q, 2, axis=axis)
    qm1 = np.roll(q, 1, axis=axis)
    q0 = q
    qp1 = np.roll(q, -1, axis=axis)
    qp2 = np.roll(q, -2, axis=axis)

    return _weno_left(qm2, qm1, q0, qp1, qp2, epsilon, variant)


def reconstruct_right_periodic(
    q, axis: int = -1, epsilon: float = 1.0e-6, variant: str = "js"
):
    """Return WENO right states at positive periodic faces along ``axis``."""

    q, axis = _validate(q, axis)
    variant = _validate_variant(variant)
    reversed_q = np.flip(q, axis=axis)
    reconstructed = reconstruct_left_periodic(
        reversed_q, axis=axis, epsilon=epsilon, variant=variant
    )
    return np.flip(np.roll(reconstructed, 1, axis=axis), axis=axis)


def reconstruct_left_nonperiodic(
    q, axis: int = -1, epsilon: float = 1.0e-6, variant: str = "js"
):
    """Return WENO left states at positive non-periodic faces along ``axis``."""

    q, axis = _validate_nonperiodic(q, axis)
    variant = _validate_variant(variant)
    moved = np.moveaxis(q, axis, -1)
    out = moved.copy()
    n = moved.shape[-1]

    if n > 1:
        out[..., :-1] = moved[..., :-1]
    if n >= 5:
        out[..., 2 : n - 2] = _weno_left(
            moved[..., 0 : n - 4],
            moved[..., 1 : n - 3],
            moved[..., 2 : n - 2],
            moved[..., 3 : n - 1],
            moved[..., 4:n],
            epsilon,
            variant,
        )

    return np.moveaxis(out, -1, axis)


def reconstruct_right_nonperiodic(
    q, axis: int = -1, epsilon: float = 1.0e-6, variant: str = "js"
):
    """Return WENO right states at positive non-periodic faces along ``axis``."""

    q, axis = _validate_nonperiodic(q, axis)
    variant = _validate_variant(variant)
    moved = np.moveaxis(q, axis, -1)
    out = moved.copy()
    n = moved.shape[-1]

    if n > 1:
        out[..., :-1] = moved[..., 1:n]
    if n >= 5:
        out[..., 1 : n - 3] = _weno_left(
            moved[..., 4:n],
            moved[..., 3 : n - 1],
            moved[..., 2 : n - 2],
            moved[..., 1 : n - 3],
            moved[..., 0 : n - 4],
            epsilon,
            variant,
        )

    return np.moveaxis(out, -1, axis)
