"""Block filtering and low-order moment statistics."""

from __future__ import annotations

import numpy as np


def block_mean(arr, by: int, bx: int):
    """Average the last two axes of ``arr`` over non-overlapping ``by`` x ``bx`` blocks."""

    if by <= 0 or bx <= 0:
        raise ValueError("by and bx must be positive")
    arr = np.asarray(arr, dtype=float)
    if arr.ndim < 2:
        raise ValueError("arr must have at least two dimensions")

    ny, nx = arr.shape[-2:]
    if ny % by != 0 or nx % bx != 0:
        raise ValueError("array shape must be divisible by the block size")

    blocked_shape = arr.shape[:-2] + (ny // by, by, nx // bx, bx)
    blocked = arr.reshape(blocked_shape)
    return blocked.mean(axis=(-3, -1))


def block_stats(z, yvar, cfg_or_block):
    """Return block means, variances, and covariance for ``Z`` and ``Y``."""

    by, bx = _parse_block_size(cfg_or_block)
    z = np.asarray(z, dtype=float)
    yvar = np.asarray(yvar, dtype=float)
    if z.shape != yvar.shape:
        raise ValueError("z and yvar must have the same shape")

    z_mean = block_mean(z, by, bx)
    y_mean = block_mean(yvar, by, bx)
    zz_mean = block_mean(z * z, by, bx)
    yy_mean = block_mean(yvar * yvar, by, bx)
    zy_mean = block_mean(z * yvar, by, bx)
    return {
        "z_mean": z_mean,
        "y_mean": y_mean,
        "z_var": zz_mean - z_mean * z_mean,
        "y_var": yy_mean - y_mean * y_mean,
        "zy_cov": zy_mean - z_mean * y_mean,
    }


def _parse_block_size(cfg_or_block):
    if isinstance(cfg_or_block, int):
        return int(cfg_or_block), int(cfg_or_block)
    if isinstance(cfg_or_block, (tuple, list)) and len(cfg_or_block) == 2:
        return int(cfg_or_block[0]), int(cfg_or_block[1])

    by = getattr(cfg_or_block, "block_y", None)
    bx = getattr(cfg_or_block, "block_x", None)
    if by is None:
        by = getattr(cfg_or_block, "filter_by", None)
    if bx is None:
        bx = getattr(cfg_or_block, "filter_bx", None)
    if by is None or bx is None:
        raise TypeError("cfg_or_block must be an int, (by, bx), or expose block sizes")
    return int(by), int(bx)
