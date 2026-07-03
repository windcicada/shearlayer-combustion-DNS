"""Driver and postprocessing for long-domain H2/O2 reactive LES prototypes."""

from __future__ import annotations

import argparse
import csv
import json
import shlex
from pathlib import Path

import numpy as np

from .config import CaseConfig
from .grid import make_grid
from .parallel.h2o2 import (
    h2o2_primitives_from_conservative,
    h2o2_reaction_source,
)
from .parallel.runner import run_parallel_h2o2_case


H2O2_CASES = {
    "h2o2_L150_reactive_smoke": {
        "nx": 300,
        "ny": 80,
        "lx": 150.0,
        "px": 16,
        "py": 8,
        "t_end": 2.0,
    },
    "h2o2_L300_reactive_baseline": {
        "nx": 600,
        "ny": 80,
        "lx": 300.0,
        "px": 16,
        "py": 8,
        "t_end": 400.0,
    },
}

MPI_RANKS = 128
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
    t_end=None,
    max_steps=None,
    time_integrator="rk3",
    python_executable="python3",
):
    """Return the recommended 128-rank MPI launch command for an H2/O2 preset."""

    if preset not in H2O2_CASES:
        raise ValueError(f"unknown preset {preset!r}")
    controls = H2O2_CASES[preset]
    out_dir = output_dir or f"outputs/{preset}"
    final_t_end = controls["t_end"] if t_end is None else float(t_end)
    parts = [
        "mpiexec",
        "-n",
        str(MPI_RANKS),
        python_executable,
        "-m",
        "mom_shear_layer_validation.run_parallel_h2o2_cases",
        "--preset",
        preset,
        "--output-dir",
        str(out_dir),
        "--t-end",
        _format_float(final_t_end),
        "--time-integrator",
        time_integrator,
    ]
    if max_steps is not None:
        parts.extend(["--max-steps", str(int(max_steps))])
    return " ".join(shlex.quote(str(part)) for part in parts)


def run_h2o2_preset(
    preset,
    *,
    output_dir=None,
    t_end=None,
    max_steps=None,
    time_integrator="rk3",
):
    """Run one long-domain H2/O2 reactive prototype preset in an MPI launch."""

    if preset not in H2O2_CASES:
        raise ValueError(f"unknown preset {preset!r}")
    controls = H2O2_CASES[preset]
    out_dir = Path(output_dir) if output_dir is not None else Path("outputs") / preset
    final_t_end = controls["t_end"] if t_end is None else float(t_end)
    step_cap = DEFAULT_MAX_STEPS if max_steps is None else int(max_steps)
    return run_parallel_h2o2_case(
        output_dir=out_dir,
        nx=controls["nx"],
        ny=controls["ny"],
        lx=controls["lx"],
        px=controls["px"],
        py=controls["py"],
        t_end=final_t_end,
        max_steps=step_cap,
        time_integrator=time_integrator,
        perturbation_mode="random",
        perturbation_amplitude=0.2,
        sgs_model="smagorinsky",
        reaction_source=True,
        viscous_terms=True,
        heat_diffusion=True,
        flux_scheme="first_order",
    )


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cfg_from_metadata(metadata, U):
    base = CaseConfig()
    return CaseConfig(
        case_family="h2o2",
        track_z2=True,
        nx=int(metadata.get("nx", U.shape[2])),
        ny=int(metadata.get("ny", U.shape[1])),
        lx=float(metadata.get("lx", base.lx)),
        y_min=float(metadata.get("y_min", base.y_min)),
        y_max=float(metadata.get("y_max", base.y_max)),
        sgs_model=str(metadata.get("sgs_model", "smagorinsky")),
        viscous_terms=bool(metadata.get("viscous_terms", True)),
        heat_diffusion=bool(metadata.get("heat_diffusion", True)),
        reaction_source=bool(metadata.get("reaction_source", True)),
        perturbation_mode=str(metadata.get("perturbation_mode", "random")),
        perturbation_amplitude=float(
            metadata.get("perturbation_amplitude", base.perturbation_amplitude)
        ),
        time_integrator=str(metadata.get("time_integrator", "rk3")),
        flux_scheme=str(metadata.get("flux_scheme", "first_order")),
        h2o2_A=float(metadata.get("h2o2_A", base.h2o2_A)),
        h2o2_Ea=float(metadata.get("h2o2_Ea", base.h2o2_Ea)),
        h2o2_Q_H2_mass=float(metadata.get("h2o2_Q_H2_mass", base.h2o2_Q_H2_mass)),
        h2o2_cp=float(metadata.get("h2o2_cp", base.h2o2_cp)),
        h2o2_initial_temperature=float(
            metadata.get("h2o2_initial_temperature", base.h2o2_initial_temperature)
        ),
        h2o2_initial_pressure=float(
            metadata.get("h2o2_initial_pressure", base.h2o2_initial_pressure)
        ),
    )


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
            try:
                values.append(float(row.get(key, "")))
            except (TypeError, ValueError):
                values.append(np.nan)
        history[key] = np.asarray(values, dtype=float)
    return history


def _load_fields(npz_path, metadata):
    with np.load(npz_path, allow_pickle=False) as data:
        if "U" not in data:
            required = (
                "x",
                "y",
                "rho",
                "u",
                "v",
                "p",
                "temperature",
                "Y_H2",
                "Y_O2",
                "Y_H2O",
                "Z",
                "Z2",
                "Zvar",
            )
            missing = [key for key in required if key not in data]
            if missing:
                raise KeyError(f"NPZ output is missing required field(s): {', '.join(missing)}")
            fields = {key: np.asarray(data[key], dtype=float) for key in required}
            U_shape = (9, fields["Z"].shape[0], fields["Z"].shape[1])
            cfg = _cfg_from_metadata(metadata, np.zeros(U_shape, dtype=float))
            fields["cfg"] = cfg
            fields["heat_release_surrogate"] = np.zeros_like(fields["Z"])
            return fields

        U = np.asarray(data["U"], dtype=float)
        if U.shape[0] != 9:
            raise ValueError("H2/O2 postprocessing requires nine-variable U")
        cfg = _cfg_from_metadata(metadata, U)
        rho, u, v, p, temperature, Y_H2, Y_O2, Y_H2O, Z, Z2 = (
            h2o2_primitives_from_conservative(U, cfg)
        )
        zvar = Z2 - Z * Z
        reaction_rhs, _diag = h2o2_reaction_source(U, cfg, dt_for_limiter=None)
        heat_release = np.maximum(reaction_rhs[3], 0.0)
        x_grid, y_grid = make_grid(cfg)
        return {
            "x": x_grid[0, :],
            "y": y_grid[:, 0],
            "rho": rho,
            "u": u,
            "v": v,
            "p": p,
            "temperature": temperature,
            "Y_H2": Y_H2,
            "Y_O2": Y_O2,
            "Y_H2O": Y_H2O,
            "Z": Z,
            "Z2": Z2,
            "Zvar": zvar,
            "heat_release_surrogate": heat_release,
            "cfg": cfg,
        }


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
            "cfg_lx": np.asarray(cfg.lx),
            "cfg_sgs_model": np.asarray(cfg.sgs_model),
            "cfg_case_name": np.asarray("parallel_h2o2_reactive_prototype"),
        }
    )
    np.savez(path, **payload)


def _plot_fields(fields, output_dir):
    plt = _load_pyplot()
    x = fields["x"]
    y = fields["y"]
    heat_vmax = _finite_upper(fields["heat_release_surrogate"], default=1.0)
    temp_vmax = _finite_upper(fields["temperature"], default=1200.0)
    path = Path(output_dir) / "h2o2_reactive_fields.png"
    fig, axes = plt.subplots(6, 1, figsize=(11.0, 11.0), constrained_layout=True)
    specs = (
        (fields["Y_H2"], "H2/O2 prototype Y_H2", 0.0, 0.08, "viridis"),
        (fields["Y_O2"], "H2/O2 prototype Y_O2", 0.0, 0.6, "magma"),
        (fields["Y_H2O"], "H2/O2 prototype Y_H2O", 0.0, 1.0, "cividis"),
        (fields["temperature"], "H2/O2 prototype temperature", None, temp_vmax, "inferno"),
        (fields["Zvar"], "H2/O2 prototype Zvar", 0.0, 0.2, "plasma"),
        (
            fields["heat_release_surrogate"],
            "H2/O2 prototype heat-release surrogate",
            0.0,
            heat_vmax,
            "hot",
        ),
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


def _plot_history(history, output_dir):
    plt = _load_pyplot()
    path = Path(output_dir) / "h2o2_reactive_history.png"
    t = history.get("t", np.arange(len(next(iter(history.values()))) if history else 0))
    fig, axes = plt.subplots(4, 1, figsize=(8.0, 6.8), sharex=True, constrained_layout=True)
    specs = (
        ("dt", "dt"),
        ("min_rho", "min rho"),
        ("min_p", "min p"),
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
    cfg = fields["cfg"]
    final_t = (
        float(history["t"][-1])
        if history.get("t", np.array([], dtype=float)).size
        else float("nan")
    )
    lines = [
        "# H2/O2 smoke/LES real-property prototype report",
        "",
        "This is a smoke/LES real-property prototype, not DNS.",
        "Fixed unforced H2/O2 inlet boundary handling is used; MOM transverse inlet forcing is not applied to this nine-variable state.",
        "",
        f"- Source NPZ: `{Path(npz_path)}`",
        f"- Metadata: `{Path(metadata_path)}`",
        f"- History CSV: `{Path(history_path)}`",
        f"- Grid: {cfg.nx} x {cfg.ny}, Lx = {_format_float(cfg.lx)}",
        f"- SGS model: {cfg.sgs_model}",
        f"- Reaction source: {cfg.reaction_source}",
        f"- Final history time: {_format_float(final_t) if np.isfinite(final_t) else 'nan'}",
        "",
        "## Diagnostics",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| min_rho | {_format_float(np.nanmin(fields['rho']))} |",
        f"| min_p | {_format_float(np.nanmin(fields['p']))} |",
        f"| max_temperature | {_format_float(np.nanmax(fields['temperature']))} |",
        f"| max_Zvar | {_format_float(np.nanmax(fields['Zvar']))} |",
        f"| max_heat_release_surrogate | {_format_float(np.nanmax(fields['heat_release_surrogate']))} |",
        "",
        "## Figures",
        "",
    ]
    for figure_path in figure_paths:
        lines.append(f"- `{Path(figure_path).name}`")
    report_path = Path(path)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(report_path)


def postprocess_h2o2(npz, metadata, history, outdir):
    """Create H2/O2 prototype figures, derived NPZ, and Markdown report."""

    out_dir = Path(outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata_payload = _load_json(metadata)
    fields = _load_fields(npz, metadata_payload)
    history_payload = _load_history(history)
    derived_npz_path = out_dir / "h2o2_derived_fields.npz"
    _save_derived_npz(derived_npz_path, fields, history_payload)
    fields_path = _plot_fields(fields, out_dir)
    history_plot_path = _plot_history(history_payload, out_dir)
    report_path = _write_report(
        out_dir / "h2o2_smoke_les_prototype_report.md",
        npz_path=npz,
        metadata_path=metadata,
        history_path=history,
        fields=fields,
        history=history_payload,
        figure_paths=(fields_path, history_plot_path),
    )
    return {
        "derived_npz_path": str(derived_npz_path),
        "fields_path": fields_path,
        "history_path": history_plot_path,
        "report_path": report_path,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=tuple(H2O2_CASES), default="h2o2_L150_reactive_smoke")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--t-end", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--time-integrator", choices=("euler", "rk3"), default="rk3")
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
        output_dir = Path(args.output_dir) if args.output_dir else npz_path.parent / "h2o2_postprocess"
        result = postprocess_h2o2(npz_path, metadata_path, history_path, output_dir)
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
        )
        print(command)
        return {"command": command}

    summary = run_h2o2_preset(
        args.preset,
        output_dir=args.output_dir,
        t_end=args.t_end,
        max_steps=args.max_steps,
        time_integrator=args.time_integrator,
    )
    if summary.get("rank") == 0 and summary.get("history_path"):
        print(f"history_path={summary['history_path']}")
    return summary


if __name__ == "__main__":
    main()
