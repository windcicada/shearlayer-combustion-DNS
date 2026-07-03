"""Driver and postprocessing for long-domain baseline-random LES morphology runs."""

from __future__ import annotations

import argparse
import csv
import json
import shlex
from pathlib import Path

import numpy as np

from .config import CaseConfig
from .diagnostics import interface_y_at_level
from .eos import conservative_to_primitive_z2
from .grid import make_grid
from .parallel.runner import run_parallel_physics_case
from .transport import effective_transport


PRESETS = {
    "baseline_random_L150": {"nx": 300, "ny": 80, "lx": 150.0, "px": 16, "py": 8},
    "baseline_random_L225": {"nx": 450, "ny": 80, "lx": 225.0, "px": 16, "py": 8},
    "baseline_random_L300": {"nx": 600, "ny": 80, "lx": 300.0, "px": 16, "py": 8},
}

MPI_RANKS = 128
DEFAULT_T_END = 400.0
DEFAULT_MAX_STEPS = 1_000_000


def _load_pyplot():
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    return plt


def _format_float(value):
    return f"{float(value):g}"


def build_mpiexec_command(
    preset,
    *,
    output_dir=None,
    t_end=DEFAULT_T_END,
    max_steps=None,
    time_integrator="rk3",
    python_executable="python3",
    inlet_forcing_mode=None,
    inlet_forcing_amplitude=None,
    inlet_forcing_frequency=None,
    inlet_forcing_width=None,
    inlet_forcing_phase=None,
):
    """Return the recommended 128-rank MPI launch command for a preset."""

    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    out_dir = output_dir or f"outputs/{preset}"
    parts = [
        "mpiexec",
        "-n",
        str(MPI_RANKS),
        python_executable,
        "-m",
        "mom_shear_layer_validation.run_parallel_baseline_random",
        "--preset",
        preset,
        "--output-dir",
        str(out_dir),
        "--t-end",
        _format_float(t_end),
        "--time-integrator",
        time_integrator,
    ]
    if max_steps is not None:
        parts.extend(["--max-steps", str(int(max_steps))])
    optional_forcing = (
        ("--inlet-forcing-mode", inlet_forcing_mode, str),
        ("--inlet-forcing-amplitude", inlet_forcing_amplitude, _format_float),
        ("--inlet-forcing-frequency", inlet_forcing_frequency, _format_float),
        ("--inlet-forcing-width", inlet_forcing_width, _format_float),
        ("--inlet-forcing-phase", inlet_forcing_phase, _format_float),
    )
    for flag, value, formatter in optional_forcing:
        if value is not None:
            parts.extend([flag, formatter(value)])
    return " ".join(shlex.quote(str(part)) for part in parts)


def run_baseline_random_preset(
    preset,
    *,
    output_dir=None,
    t_end=DEFAULT_T_END,
    max_steps=None,
    time_integrator="rk3",
    inlet_forcing_mode="none",
    inlet_forcing_amplitude=0.0,
    inlet_forcing_frequency=0.02,
    inlet_forcing_width=3.0,
    inlet_forcing_phase=0.0,
):
    """Run one long-domain baseline-random LES preset in an MPI launch."""

    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    controls = PRESETS[preset]
    out_dir = Path(output_dir) if output_dir is not None else Path("outputs") / preset
    step_cap = DEFAULT_MAX_STEPS if max_steps is None else int(max_steps)
    return run_parallel_physics_case(
        output_dir=out_dir,
        nx=controls["nx"],
        ny=controls["ny"],
        lx=controls["lx"],
        px=controls["px"],
        py=controls["py"],
        t_end=float(t_end),
        max_steps=step_cap,
        time_integrator=time_integrator,
        perturbation_mode="random",
        perturbation_amplitude=0.2,
        sgs_model="smagorinsky",
        reaction_source=True,
        viscous_terms=True,
        heat_diffusion=True,
        flux_scheme="weno",
        weno_variant="z",
        inlet_forcing_mode=inlet_forcing_mode,
        inlet_forcing_amplitude=float(inlet_forcing_amplitude),
        inlet_forcing_frequency=float(inlet_forcing_frequency),
        inlet_forcing_width=float(inlet_forcing_width),
        inlet_forcing_phase=float(inlet_forcing_phase),
    )


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cfg_from_metadata(metadata, U):
    base = CaseConfig()
    return CaseConfig(
        case_family="mom_reproduction",
        track_z2=True,
        nx=int(metadata.get("nx", U.shape[2])),
        ny=int(metadata.get("ny", U.shape[1])),
        lx=float(metadata.get("lx", base.lx)),
        y_min=float(metadata.get("y_min", base.y_min)),
        y_max=float(metadata.get("y_max", base.y_max)),
        gamma=float(metadata.get("gamma", base.gamma)),
        mach=float(metadata.get("mach", base.mach)),
        reynolds=float(metadata.get("reynolds", base.reynolds)),
        prandtl=float(metadata.get("prandtl", base.prandtl)),
        cs=float(metadata.get("cs", base.cs)),
        sgs_model=str(metadata.get("sgs_model", "smagorinsky")),
        viscous_terms=bool(metadata.get("viscous_terms", True)),
        heat_diffusion=bool(metadata.get("heat_diffusion", True)),
        reaction_source=bool(metadata.get("reaction_source", True)),
        perturbation_mode=str(metadata.get("perturbation_mode", "random")),
        perturbation_amplitude=float(metadata.get("perturbation_amplitude", base.perturbation_amplitude)),
        inlet_forcing_mode=str(metadata.get("inlet_forcing_mode", base.inlet_forcing_mode)),
        inlet_forcing_amplitude=float(metadata.get("inlet_forcing_amplitude", base.inlet_forcing_amplitude)),
        inlet_forcing_frequency=float(metadata.get("inlet_forcing_frequency", base.inlet_forcing_frequency)),
        inlet_forcing_width=float(metadata.get("inlet_forcing_width", base.inlet_forcing_width)),
        inlet_forcing_phase=float(metadata.get("inlet_forcing_phase", base.inlet_forcing_phase)),
        time_integrator=str(metadata.get("time_integrator", "rk3")),
        flux_scheme=str(metadata.get("flux_scheme", "first_order")),
        weno_variant=str(metadata.get("weno_variant", base.weno_variant)),
    )


def _load_reconstructed_fields(npz_path, metadata):
    with np.load(npz_path, allow_pickle=False) as data:
        if "U" in data:
            U = np.asarray(data["U"], dtype=float)
            if U.shape[0] != 7:
                raise ValueError("baseline-random postprocessing requires seven-variable U")
            cfg = _cfg_from_metadata(metadata, U)
            rho, u, v, p, temperature, z, yvar, z2 = conservative_to_primitive_z2(U, cfg)
            zvar = z2 - z * z
            transport = effective_transport(rho, u, v, cfg)
            x_grid, y_grid = make_grid(cfg)
            x = x_grid[0, :]
            y = y_grid[:, 0]
            return {
                "x": x,
                "y": y,
                "rho": rho,
                "u": u,
                "v": v,
                "p": p,
                "T": temperature,
                "Z": z,
                "Y": yvar,
                "Z2": z2,
                "Zvar": zvar,
                "mu": transport["mu"],
                "mu_t": transport["mu_t"],
                "cfg": cfg,
            }

        required = ("x", "y", "rho", "u", "v", "p", "T", "Z", "Y", "Z2", "Zvar", "mu", "mu_t")
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"NPZ output is missing required field(s): {', '.join(missing)}")
        cfg = _cfg_from_metadata(metadata, np.zeros((7, data["Z"].shape[0], data["Z"].shape[1])))
        fields = {key: np.asarray(data[key], dtype=float) for key in required}
        fields["cfg"] = cfg
        return fields


def _load_history(history_path):
    path = Path(history_path)
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    history = {}
    for key in rows[0].keys() if rows else ():
        values = []
        for row in rows:
            raw = row.get(key, "")
            try:
                values.append(float(raw))
            except (TypeError, ValueError):
                values.append(np.nan)
        history[key] = np.asarray(values, dtype=float)
    return history


def _finite_upper(values, default=1.0, percentile=99.0):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float(default)
    value = float(np.percentile(finite, percentile))
    if not np.isfinite(value) or value <= 0.0:
        value = float(np.max(finite))
    if not np.isfinite(value) or value <= 0.0:
        value = float(default)
    return value


def _save_derived_npz(path, fields, history):
    payload = {
        key: value
        for key, value in fields.items()
        if key != "cfg" and isinstance(value, np.ndarray)
    }
    cfg = fields["cfg"]
    payload.update(
        {
            "history_t": history.get("t", np.array([], dtype=float)),
            "history_dt": history.get("dt", np.array([], dtype=float)),
            "history_min_rho": history.get("min_rho", np.array([], dtype=float)),
            "history_min_p": history.get("min_p", np.array([], dtype=float)),
            "cfg_nx": np.asarray(cfg.nx),
            "cfg_ny": np.asarray(cfg.ny),
            "cfg_sgs_model": np.asarray(cfg.sgs_model),
            "cfg_inlet_forcing_mode": np.asarray(cfg.inlet_forcing_mode),
            "cfg_inlet_forcing_amplitude": np.asarray(cfg.inlet_forcing_amplitude),
            "cfg_inlet_forcing_frequency": np.asarray(cfg.inlet_forcing_frequency),
            "cfg_inlet_forcing_width": np.asarray(cfg.inlet_forcing_width),
            "cfg_inlet_forcing_phase": np.asarray(cfg.inlet_forcing_phase),
            "cfg_case_name": np.asarray("parallel_baseline_random"),
        }
    )
    np.savez(path, **payload)


def _plot_fields(fields, output_dir):
    plt = _load_pyplot()
    x = fields["x"]
    y = fields["y"]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu_ratio = np.where(fields["mu"] > 0.0, fields["mu_t"] / fields["mu"], 0.0)
    mu_ratio_vmax = min(2.0, max(0.1, _finite_upper(mu_ratio, default=2.0)))

    path = Path(output_dir) / "baseline_random_mom_tpdf_fields.png"
    fig, axes = plt.subplots(4, 1, figsize=(11.0, 8.5), constrained_layout=True)
    specs = (
        (fields["Z"], "LES morphology reproduction Z", 0.0, 1.0, "viridis"),
        (fields["Y"], "LES morphology reproduction Y", 0.0, 1.0, "magma"),
        (fields["Zvar"], "LES morphology reproduction Zvar", 0.0, 0.2, "plasma"),
        (mu_ratio, "LES morphology reproduction mu_t/mu", 0.0, mu_ratio_vmax, "cividis"),
    )
    for ax, (values, title, vmin, vmax, cmap) in zip(axes, specs):
        mesh = ax.pcolormesh(x, y, values, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.tick_params(direction="in", top=True, right=True)
        fig.colorbar(mesh, ax=ax)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def _plot_interface(fields, output_dir):
    plt = _load_pyplot()
    interface_y = interface_y_at_level(fields["Z"], fields["y"], level=0.5)
    path = Path(output_dir) / "baseline_random_interface_curve.png"
    fig, ax = plt.subplots(figsize=(9.0, 3.2), constrained_layout=True)
    ax.plot(fields["x"], interface_y, linewidth=1.4)
    ax.set_title("LES morphology reproduction Z=0.5 interface")
    ax.set_xlabel("x")
    ax.set_ylabel("interface y")
    ax.grid(True, alpha=0.3)
    ax.tick_params(direction="in", top=True, right=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def _plot_history(history, output_dir):
    plt = _load_pyplot()
    path = Path(output_dir) / "baseline_random_history.png"
    t = history.get("t", np.arange(len(next(iter(history.values()))) if history else 0))
    fig, axes = plt.subplots(5, 1, figsize=(8.0, 8.0), sharex=True, constrained_layout=True)
    specs = (
        ("dt", "dt"),
        ("min_rho", "min rho"),
        ("min_p", "min p"),
        ("max_mu_t_over_mu", "max mu_t/mu"),
        ("max_zvar", "max Zvar"),
    )
    for ax, (key, label) in zip(axes, specs):
        values = history.get(key, np.full_like(t, np.nan, dtype=float))
        ax.plot(t, values, marker="o", linewidth=1.2)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        ax.tick_params(direction="in", top=True, right=True)
    axes[-1].set_xlabel("t")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def _write_report(path, *, npz_path, metadata_path, history_path, fields, history, figure_paths):
    zvar = np.asarray(fields["Zvar"], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu_ratio = np.where(fields["mu"] > 0.0, fields["mu_t"] / fields["mu"], np.nan)
    cfg = fields["cfg"]
    final_t = float(history.get("t", np.array([np.nan], dtype=float))[-1]) if history.get("t", np.array([])).size else float("nan")
    lines = [
        "# LES morphology reproduction report",
        "",
        "This is a LES morphology reproduction, not a DNS reference.",
        "",
        f"- Source NPZ: `{Path(npz_path)}`",
        f"- Metadata: `{Path(metadata_path)}`",
        f"- History CSV: `{Path(history_path)}`",
        f"- Grid: {cfg.nx} x {cfg.ny}, Lx = {_format_float(cfg.lx)}",
        f"- SGS model: {cfg.sgs_model}",
        f"- Perturbation: {cfg.perturbation_mode}",
        f"- Inlet forcing: {cfg.inlet_forcing_mode}, amplitude = {_format_float(cfg.inlet_forcing_amplitude)}, frequency = {_format_float(cfg.inlet_forcing_frequency)}, width = {_format_float(cfg.inlet_forcing_width)}, phase = {_format_float(cfg.inlet_forcing_phase)}",
        f"- Final history time: {_format_float(final_t) if np.isfinite(final_t) else 'nan'}",
        "",
        "## Diagnostics",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| min_rho | {_format_float(np.nanmin(fields['rho']))} |",
        f"| min_p | {_format_float(np.nanmin(fields['p']))} |",
        f"| max_Zvar | {_format_float(np.nanmax(zvar))} |",
        f"| max_mu_t_over_mu | {_format_float(np.nanmax(mu_ratio))} |",
        "",
        "## Figures",
        "",
    ]
    for figure_path in figure_paths:
        lines.append(f"- `{Path(figure_path).name}`")
    report_path = Path(path)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(report_path)


def postprocess_parallel_baseline_random(npz_path, metadata_path, history_path, output_dir):
    """Create LES morphology plots, derived NPZ, and Markdown report."""

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = _load_json(metadata_path)
    fields = _load_reconstructed_fields(npz_path, metadata)
    history = _load_history(history_path)
    derived_npz_path = out_dir / "baseline_random_derived_fields.npz"
    _save_derived_npz(derived_npz_path, fields, history)
    fields_path = _plot_fields(fields, out_dir)
    interface_path = _plot_interface(fields, out_dir)
    history_plot_path = _plot_history(history, out_dir)
    report_path = _write_report(
        out_dir / "baseline_random_les_morphology_report.md",
        npz_path=npz_path,
        metadata_path=metadata_path,
        history_path=history_path,
        fields=fields,
        history=history,
        figure_paths=(fields_path, interface_path, history_plot_path),
    )
    return {
        "derived_npz_path": str(derived_npz_path),
        "fields_path": fields_path,
        "interface_path": interface_path,
        "history_path": history_plot_path,
        "report_path": report_path,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=tuple(PRESETS), default="baseline_random_L150")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--t-end", type=float, default=DEFAULT_T_END)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--time-integrator", choices=("euler", "rk3"), default="rk3")
    parser.add_argument("--inlet-forcing-mode", choices=("none", "sine", "multi_sine"), default="none")
    parser.add_argument("--inlet-forcing-amplitude", type=float, default=0.0)
    parser.add_argument("--inlet-forcing-frequency", type=float, default=0.02)
    parser.add_argument("--inlet-forcing-width", type=float, default=3.0)
    parser.add_argument("--inlet-forcing-phase", type=float, default=0.0)
    parser.add_argument("--print-command", action="store_true")
    parser.add_argument("--python-executable", default="python3")
    parser.add_argument("--postprocess-npz", default=None)
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--history", default=None)
    args = parser.parse_args(argv)

    if args.postprocess_npz:
        npz_path = Path(args.postprocess_npz)
        metadata_path = Path(args.metadata) if args.metadata else npz_path.parent / "parallel_metadata.json"
        history_path = Path(args.history) if args.history else npz_path.parent / "parallel_history.csv"
        output_dir = Path(args.output_dir) if args.output_dir else npz_path.parent / "baseline_random_postprocess"
        result = postprocess_parallel_baseline_random(npz_path, metadata_path, history_path, output_dir)
        print(result["report_path"])
        return result

    if args.print_command:
        command = build_mpiexec_command(
            args.preset,
            output_dir=args.output_dir,
            t_end=args.t_end,
            max_steps=args.max_steps,
            time_integrator=args.time_integrator,
            python_executable=args.python_executable,
            inlet_forcing_mode=(
                args.inlet_forcing_mode if args.inlet_forcing_mode != "none" else None
            ),
            inlet_forcing_amplitude=(
                args.inlet_forcing_amplitude
                if args.inlet_forcing_mode != "none"
                else None
            ),
            inlet_forcing_frequency=(
                args.inlet_forcing_frequency
                if args.inlet_forcing_mode != "none"
                else None
            ),
            inlet_forcing_width=(
                args.inlet_forcing_width if args.inlet_forcing_mode != "none" else None
            ),
            inlet_forcing_phase=(
                args.inlet_forcing_phase if args.inlet_forcing_mode != "none" else None
            ),
        )
        print(command)
        return {"command": command}

    summary = run_baseline_random_preset(
        args.preset,
        output_dir=args.output_dir,
        t_end=args.t_end,
        max_steps=args.max_steps,
        time_integrator=args.time_integrator,
        inlet_forcing_mode=args.inlet_forcing_mode,
        inlet_forcing_amplitude=args.inlet_forcing_amplitude,
        inlet_forcing_frequency=args.inlet_forcing_frequency,
        inlet_forcing_width=args.inlet_forcing_width,
        inlet_forcing_phase=args.inlet_forcing_phase,
    )
    if summary.get("rank") == 0 and summary.get("history_path"):
        print(f"history_path={summary['history_path']}")
    return summary


if __name__ == "__main__":
    main()
