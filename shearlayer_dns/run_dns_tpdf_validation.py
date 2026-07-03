"""DNS and LES-TPDF prior-validation driver presets."""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path

from .parallel.runner import run_parallel_physics_case


MPI_RANKS = 128
DEFAULT_MAX_STEPS = 1_000_000

CASE_PRESETS = {
    "dns_4096x720": {
        "nx": 4096,
        "ny": 720,
        "lx": 225.0,
        "px": 16,
        "py": 8,
        "t_end": 400.0,
        "snapshot_times": [100.0, 200.0, 300.0, 400.0],
    },
    "precheck_1024x180": {
        "nx": 1024,
        "ny": 180,
        "lx": 225.0,
        "px": 16,
        "py": 8,
        "t_end": 10.0,
        "snapshot_times": None,
    },
    "precheck_2048x360": {
        "nx": 2048,
        "ny": 360,
        "lx": 225.0,
        "px": 16,
        "py": 8,
        "t_end": 25.0,
        "snapshot_times": None,
    },
    "precheck_3072x540": {
        "nx": 3072,
        "ny": 540,
        "lx": 225.0,
        "px": 16,
        "py": 8,
        "t_end": 50.0,
        "snapshot_times": None,
    },
}


def _format_float(value):
    return f"{float(value):g}"


def parse_snapshot_times(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null"}:
        return None
    return [float(part.strip()) for part in text.split(",") if part.strip()]


def format_snapshot_times(values):
    if values is None:
        return None
    return ",".join(_format_float(value) for value in values)


def case_config(case_name, *, t_end=None, snapshot_times=None):
    if case_name not in CASE_PRESETS:
        raise ValueError(f"unknown case {case_name!r}")
    config = dict(CASE_PRESETS[case_name])
    if t_end is not None:
        config["t_end"] = float(t_end)
    if snapshot_times is not None:
        config["snapshot_times"] = list(snapshot_times)
    return config


def build_mpiexec_command(
    case_name,
    *,
    output_dir=None,
    t_end=None,
    max_steps=None,
    snapshot_times=None,
    python_executable="python3",
):
    config = case_config(case_name, t_end=t_end, snapshot_times=snapshot_times)
    out_dir = output_dir or f"outputs/{case_name}"
    parts = [
        "mpiexec",
        "-n",
        str(MPI_RANKS),
        python_executable,
        "-m",
        "mom_shear_layer_validation.run_dns_tpdf_validation",
        "--case",
        case_name,
        "--output-dir",
        str(out_dir),
        "--t-end",
        _format_float(config["t_end"]),
    ]
    if max_steps is not None:
        parts.extend(["--max-steps", str(int(max_steps))])
    snapshot_text = format_snapshot_times(config["snapshot_times"])
    if snapshot_text is not None:
        parts.extend(["--snapshot-times", snapshot_text])
    return " ".join(shlex.quote(str(part)) for part in parts)


def run_case(
    case_name,
    *,
    output_dir,
    t_end=None,
    max_steps=None,
    snapshot_times=None,
):
    config = case_config(case_name, t_end=t_end, snapshot_times=snapshot_times)
    return run_parallel_physics_case(
        output_dir=Path(output_dir),
        nx=config["nx"],
        ny=config["ny"],
        lx=config["lx"],
        px=config["px"],
        py=config["py"],
        t_end=config["t_end"],
        max_steps=DEFAULT_MAX_STEPS if max_steps is None else int(max_steps),
        time_integrator="rk3",
        perturbation_mode="random",
        perturbation_amplitude=0.2,
        sgs_model="none",
        reaction_source=True,
        viscous_terms=True,
        heat_diffusion=True,
        flux_scheme="weno",
        weno_variant="z",
        inlet_forcing_mode="multi_sine",
        inlet_forcing_amplitude=0.2,
        inlet_forcing_frequency=0.02,
        inlet_forcing_width=3.0,
        inlet_forcing_phase=0.0,
        snapshot_times=config["snapshot_times"],
        snapshot_prefix="mpi_physics_case",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASE_PRESETS), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--t-end", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--snapshot-times", default=None)
    parser.add_argument("--print-command", action="store_true")
    parser.add_argument("--python-executable", default="python3")
    args = parser.parse_args(argv)

    snapshot_times = parse_snapshot_times(args.snapshot_times)
    if args.print_command:
        command = build_mpiexec_command(
            args.case,
            output_dir=args.output_dir,
            t_end=args.t_end,
            max_steps=args.max_steps,
            snapshot_times=snapshot_times,
            python_executable=args.python_executable,
        )
        print(command)
        return {"command": command}

    summary = run_case(
        args.case,
        output_dir=args.output_dir,
        t_end=args.t_end,
        max_steps=args.max_steps,
        snapshot_times=snapshot_times,
    )
    if summary.get("rank") == 0 and summary.get("history_path"):
        print(f"history_path={summary['history_path']}")
    return summary


if __name__ == "__main__":
    main()
