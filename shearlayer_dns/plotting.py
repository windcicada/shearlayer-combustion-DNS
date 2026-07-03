"""Plotting helpers for local debug NPZ outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .config import CaseConfig
from .smagorinsky import smagorinsky_mu_t
from .viscous import physical_mu


DEFAULT_NPZ_PATH = (
    Path(__file__).resolve().parent
    / "outputs"
    / "local_debug"
    / "local_debug_smoke.npz"
)


def _load_required_arrays(npz_path):
    required = ("x", "y", "Z", "Y", "u", "v", "rho", "p", "history_t", "history_dt")
    optional = ("cfg_dx", "cfg_dy", "cfg_reynolds", "cfg_cs")
    with np.load(npz_path) as data:
        arrays = {key: data[key] for key in required}
        arrays.update({key: data[key] for key in optional if key in data})
    return arrays


def _as_scalar(value):
    return float(np.asarray(value).reshape(-1)[0])


def _estimate_spacing(coord, axis):
    values = np.asarray(coord, dtype=float)
    if values.ndim == 1:
        line = values
    elif axis == "x":
        line = values[0, :]
    else:
        line = values[:, 0]
    diffs = np.diff(line)
    diffs = diffs[np.isfinite(diffs) & (np.abs(diffs) > 0.0)]
    if diffs.size == 0:
        raise ValueError(f"cannot estimate positive {axis} spacing")
    return float(np.median(np.abs(diffs)))


def _debug_plot_parameters(arrays):
    dx = _as_scalar(arrays["cfg_dx"]) if "cfg_dx" in arrays else _estimate_spacing(arrays["x"], "x")
    dy = _as_scalar(arrays["cfg_dy"]) if "cfg_dy" in arrays else _estimate_spacing(arrays["y"], "y")
    reynolds = _as_scalar(arrays["cfg_reynolds"]) if "cfg_reynolds" in arrays else 600.0
    cs = _as_scalar(arrays["cfg_cs"]) if "cfg_cs" in arrays else 0.14
    return dx, dy, reynolds, cs


def _finite_upper(values, percentile=99.0):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 1.0
    upper = float(np.percentile(finite, percentile))
    if not np.isfinite(upper) or upper <= 0.0:
        upper = float(np.max(finite))
    if not np.isfinite(upper) or upper <= 0.0:
        upper = 1.0
    return upper


def _plot_field(ax, x, y, values, title, *, vmin=None, vmax=None, cmap="RdBu_r"):
    mesh = ax.pcolormesh(x, y, values, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_facecolor("white")
    ax.tick_params(direction="in", top=True, right=True)
    return mesh


def plot_local_debug(npz_path=None, output_dir=None):
    """Create minimal diagnostic plots from a local debug NPZ file."""

    npz = Path(npz_path) if npz_path is not None else DEFAULT_NPZ_PATH
    out_dir = Path(output_dir) if output_dir is not None else npz.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    arrays = _load_required_arrays(npz)
    x = arrays["x"]
    y = arrays["y"]
    z = arrays["Z"]
    yvar = arrays["Y"]
    dx, dy, reynolds, cs = _debug_plot_parameters(arrays)
    cfg = CaseConfig(reynolds=reynolds, cs=cs)
    mu_ratio = smagorinsky_mu_t(arrays["rho"], arrays["u"], arrays["v"], dx, dy, cs) / physical_mu(cfg)
    mu_ratio_vmax = _finite_upper(mu_ratio, percentile=99.0)

    fields_path = out_dir / "local_debug_fields.png"
    fig, axes = plt.subplots(4, 1, figsize=(10.0, 8.0), constrained_layout=True)
    fig.patch.set_facecolor("white")
    field_specs = (
        (z, "local debug diagnostic Z", 0.0, 1.0),
        (yvar, "local debug diagnostic Y", 0.0, 1.0),
        (z * (1.0 - z), "local debug diagnostic Z(1-Z)", 0.0, 0.25),
        (mu_ratio, "local debug diagnostic mu_t/mu", 0.0, mu_ratio_vmax),
    )
    for ax, (values, title, vmin, vmax) in zip(axes, field_specs):
        mesh = _plot_field(ax, x, y, values, title, vmin=vmin, vmax=vmax)
        fig.colorbar(mesh, ax=ax)
    fig.savefig(fields_path, dpi=150)
    plt.close(fig)

    history_path = out_dir / "local_debug_history.png"
    fig, ax = plt.subplots(figsize=(7.0, 4.0), constrained_layout=True)
    ax.plot(arrays["history_t"], arrays["history_dt"], marker="o", linewidth=1.2)
    ax.set_title("debug diagnostic history dt")
    ax.set_xlabel("history_t")
    ax.set_ylabel("history_dt")
    ax.grid(True, alpha=0.3)
    fig.savefig(history_path, dpi=150)
    plt.close(fig)

    return {"figures": [str(fields_path), str(history_path)]}


def main():
    summary = plot_local_debug()
    for figure_path in summary["figures"]:
        print(figure_path)
    return summary


if __name__ == "__main__":
    main()
