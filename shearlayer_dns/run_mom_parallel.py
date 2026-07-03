"""CLI for MPI + Numba MOM shear-layer runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from .parallel.env import detected_mpi_world_size
from .parallel.runner import (
    run_parallel_case,
    run_parallel_h2o2_case,
    run_parallel_mpi,
    run_parallel_physics_case,
    run_parallel_smoke_serial,
)


def _str_to_bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=(
            "serial_smoke",
            "mpi_smoke",
            "mpi_case",
            "mpi_physics_case",
            "mpi_h2o2_case",
        ),
        default="serial_smoke",
        help="Run a serial smoke, MPI topology smoke, inviscid MPI case, physics MPI case, or H2/O2 MPI case.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nx", type=int, default=12)
    parser.add_argument("--ny", type=int, default=6)
    parser.add_argument("--lx", type=float, default=None)
    parser.add_argument("--px", type=int, default=None)
    parser.add_argument("--py", type=int, default=None)
    parser.add_argument("--nghost", type=int, default=3)
    parser.add_argument("--t-end", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument(
        "--time-integrator",
        choices=("euler", "rk3"),
        default="euler",
        help="Time integrator for mpi_physics_case.",
    )
    parser.add_argument(
        "--perturbation-mode",
        choices=("random", "sinusoidal", "none"),
        default="random",
    )
    parser.add_argument("--perturbation-amplitude", type=float, default=0.2)
    parser.add_argument(
        "--inlet-forcing-mode",
        choices=("none", "sine", "multi_sine"),
        default="none",
    )
    parser.add_argument("--inlet-forcing-amplitude", type=float, default=0.0)
    parser.add_argument("--inlet-forcing-frequency", type=float, default=0.02)
    parser.add_argument("--inlet-forcing-width", type=float, default=3.0)
    parser.add_argument("--inlet-forcing-phase", type=float, default=0.0)
    parser.add_argument(
        "--sgs-model",
        choices=("none", "smagorinsky"),
        default="smagorinsky",
    )
    parser.add_argument("--reaction-source", type=_str_to_bool, default=True)
    parser.add_argument("--viscous-terms", type=_str_to_bool, default=True)
    parser.add_argument("--heat-diffusion", type=_str_to_bool, default=True)
    parser.add_argument(
        "--flux-scheme",
        choices=("first_order", "weno"),
        default="first_order",
        help="Flux scheme selector recorded by mpi_physics_case.",
    )
    parser.add_argument("--h2o2-A", dest="h2o2_A", type=float, default=None)
    parser.add_argument("--h2o2-Ea", dest="h2o2_Ea", type=float, default=None)
    parser.add_argument(
        "--h2o2-Q-H2-mass", dest="h2o2_Q_H2_mass", type=float, default=None
    )
    parser.add_argument(
        "--h2o2-initial-temperature",
        dest="h2o2_initial_temperature",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--h2o2-initial-pressure",
        dest="h2o2_initial_pressure",
        type=float,
        default=None,
    )
    args = parser.parse_args(argv)
    mpi_size = detected_mpi_world_size()
    if args.mode == "serial_smoke" and mpi_size > 1:
        raise SystemExit(
            "serial_smoke refuses MPI multi-rank launch; use --mode mpi_smoke"
        )
    if args.mode == "mpi_smoke":
        try:
            summary = run_parallel_mpi(
                output_dir=Path(args.output_dir),
                nx=args.nx,
                ny=args.ny,
                px=args.px,
                py=args.py,
                nghost=args.nghost,
            )
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from None
        if summary["rank"] == 0:
            print(f"metadata_path={summary['metadata_path']}")
        return summary
    if args.mode == "mpi_case":
        try:
            summary = run_parallel_case(
                output_dir=Path(args.output_dir),
                nx=args.nx,
                ny=args.ny,
                px=args.px,
                py=args.py,
                nghost=args.nghost,
                t_end=args.t_end,
                max_steps=args.max_steps,
            )
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from None
        if summary["rank"] == 0:
            print(f"history_path={summary['history_path']}")
        return summary
    if args.mode == "mpi_physics_case":
        try:
            summary = run_parallel_physics_case(
                output_dir=Path(args.output_dir),
                nx=args.nx,
                ny=args.ny,
                lx=args.lx,
                px=args.px,
                py=args.py,
                nghost=args.nghost,
                t_end=args.t_end,
                max_steps=args.max_steps,
                time_integrator=args.time_integrator,
                perturbation_mode=args.perturbation_mode,
                perturbation_amplitude=args.perturbation_amplitude,
                sgs_model=args.sgs_model,
                reaction_source=args.reaction_source,
                viscous_terms=args.viscous_terms,
                heat_diffusion=args.heat_diffusion,
                flux_scheme=args.flux_scheme,
                inlet_forcing_mode=args.inlet_forcing_mode,
                inlet_forcing_amplitude=args.inlet_forcing_amplitude,
                inlet_forcing_frequency=args.inlet_forcing_frequency,
                inlet_forcing_width=args.inlet_forcing_width,
                inlet_forcing_phase=args.inlet_forcing_phase,
            )
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from None
        if summary["rank"] == 0:
            print(f"history_path={summary['history_path']}")
        return summary
    if args.mode == "mpi_h2o2_case":
        try:
            summary = run_parallel_h2o2_case(
                output_dir=Path(args.output_dir),
                nx=args.nx,
                ny=args.ny,
                lx=args.lx,
                px=args.px,
                py=args.py,
                nghost=args.nghost,
                t_end=args.t_end,
                max_steps=args.max_steps,
                time_integrator=args.time_integrator,
                perturbation_mode=args.perturbation_mode,
                perturbation_amplitude=args.perturbation_amplitude,
                sgs_model=args.sgs_model,
                reaction_source=args.reaction_source,
                viscous_terms=args.viscous_terms,
                heat_diffusion=args.heat_diffusion,
                flux_scheme=args.flux_scheme,
                h2o2_A=args.h2o2_A,
                h2o2_Ea=args.h2o2_Ea,
                h2o2_Q_H2_mass=args.h2o2_Q_H2_mass,
                h2o2_initial_temperature=args.h2o2_initial_temperature,
                h2o2_initial_pressure=args.h2o2_initial_pressure,
            )
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from None
        if summary["rank"] == 0:
            print(f"history_path={summary['history_path']}")
        return summary

    summary = run_parallel_smoke_serial(
        output_dir=Path(args.output_dir), nx=args.nx, ny=args.ny
    )
    print(f"metadata_path={summary['metadata_path']}")
    return summary


if __name__ == "__main__":
    main()
