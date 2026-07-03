"""Plot local MOM reproduction fields and time-step history from NPZ output."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _load_required_arrays(npz_path):
    required = (
        "x",
        "y",
        "Z",
        "Y",
        "Zvar",
        "mu",
        "mu_t",
        "history_t",
        "history_dt",
        "history_min_rho",
        "history_min_p",
    )
    with np.load(npz_path) as data:
        return {key: data[key] for key in required}


def _finite_upper(values, default=1.0, percentile=99.0):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float(default)
    upper = float(np.percentile(finite, percentile))
    if not np.isfinite(upper) or upper <= 0.0:
        upper = float(np.max(finite))
    if not np.isfinite(upper) or upper <= 0.0:
        upper = float(default)
    return upper


def _plot_field(ax, x, y, values, title, *, vmin, vmax, cmap):
    mesh = ax.pcolormesh(x, y, values, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.tick_params(direction="in", top=True, right=True)
    return mesh


def plot_mom_reproduction(npz_path, output_dir=None):
    """Create MOM reproduction field and history PNGs, returning figure paths."""

    npz = Path(npz_path)
    out_dir = Path(output_dir) if output_dir is not None else npz.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    arrays = _load_required_arrays(npz)
    x = arrays["x"]
    y = arrays["y"]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu_ratio = np.where(arrays["mu"] > 0.0, arrays["mu_t"] / arrays["mu"], 0.0)
    mu_ratio_vmax = min(2.0, max(0.1, _finite_upper(mu_ratio, default=2.0)))

    fields_path = out_dir / "mom_reproduction_fields.png"
    fig, axes = plt.subplots(4, 1, figsize=(10.0, 8.5), constrained_layout=True)
    fig.patch.set_facecolor("white")
    field_specs = (
        (arrays["Z"], "MOM reproduction Z", 0.0, 1.0, "viridis"),
        (arrays["Y"], "MOM reproduction Y", 0.0, 1.0, "magma"),
        (arrays["Zvar"], "MOM reproduction Zvar", 0.0, 0.2, "plasma"),
        (mu_ratio, "MOM reproduction mu_t/mu", 0.0, mu_ratio_vmax, "cividis"),
    )
    for ax, (values, title, vmin, vmax, cmap) in zip(axes, field_specs):
        mesh = _plot_field(ax, x, y, values, title, vmin=vmin, vmax=vmax, cmap=cmap)
        fig.colorbar(mesh, ax=ax)
    fig.savefig(fields_path, dpi=150)
    plt.close(fig)

    history_path = out_dir / "mom_reproduction_history.png"
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 7.0), sharex=True, constrained_layout=True)
    fig.patch.set_facecolor("white")
    axes[0].plot(arrays["history_t"], arrays["history_dt"], marker="o", linewidth=1.2)
    axes[0].set_ylabel("dt")
    axes[1].plot(arrays["history_t"], arrays["history_min_rho"], marker="o", linewidth=1.2)
    axes[1].set_ylabel("min rho")
    axes[2].plot(arrays["history_t"], arrays["history_min_p"], marker="o", linewidth=1.2)
    axes[2].set_ylabel("min p")
    axes[2].set_xlabel("t")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.tick_params(direction="in", top=True, right=True)
    fig.savefig(history_path, dpi=150)
    plt.close(fig)

    return [str(fields_path), str(history_path)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz_path")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)

    figures = plot_mom_reproduction(args.npz_path, output_dir=args.output_dir)
    for figure in figures:
        print(figure)
    return figures


if __name__ == "__main__":
    main()
