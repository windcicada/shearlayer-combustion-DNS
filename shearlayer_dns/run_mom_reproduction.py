"""Local low-resolution MOM reproduction runner with plotting-ready NPZ output."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import CaseConfig
from .eos import conservative_to_primitive_z2
from .grid import make_grid
from .solver import run_case
from .transport import effective_transport


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "mom_reproduction_local"


def _history_array(history, key):
    return np.asarray([item[key] for item in history], dtype=float)


def _default_config_kwargs(nx, ny, lx, y_min, y_max):
    return {
        "case_family": "mom_reproduction",
        "track_z2": True,
        "nx": int(nx),
        "ny": int(ny),
        "lx": float(lx),
        "y_min": float(y_min),
        "y_max": float(y_max),
        "reynolds": 600.0,
        "mach": 0.8,
        "gamma": 1.4,
        "prandtl": 0.75,
        "scalar_schmidt": 1.0,
        "turbulent_schmidt": 1.0,
        "turbulent_prandtl": 1.0,
        "cs": 0.14,
        "cfl": 0.3,
        "perturbation_mode": "random",
        "perturbation_amplitude": 0.2,
        "viscous_terms": True,
        "heat_diffusion": True,
        "reaction_source": True,
        "sgs_model": "smagorinsky",
        "flux_scheme": "weno",
        "weno_variant": "z",
        "time_integrator": "rk3",
    }


def run_mom_reproduction(
    output_dir=None,
    nx=60,
    ny=24,
    lx=4.0,
    y_min=-1.5,
    y_max=1.5,
    t_end=0.2,
    max_steps=200,
    case_name="mom_reproduction_local",
    sgs_model=None,
    viscous_terms=None,
    heat_diffusion=None,
    reaction_source=None,
    flux_scheme=None,
    weno_variant=None,
    time_integrator=None,
    cfl=None,
    perturbation_mode=None,
    perturbation_amplitude=None,
    perturbation_wavelength=None,
    perturbation_width=None,
    perturbation_phase=None,
    inlet_forcing_mode=None,
    inlet_forcing_amplitude=None,
    inlet_forcing_frequency=None,
    inlet_forcing_width=None,
    inlet_forcing_phase=None,
    random_seed=None,
    **overrides,
):
    """Run a local MOM reproduction case and save a plotting-ready NPZ file."""

    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_kwargs = _default_config_kwargs(nx, ny, lx, y_min, y_max)
    explicit_overrides = {
        "sgs_model": sgs_model,
        "viscous_terms": viscous_terms,
        "heat_diffusion": heat_diffusion,
        "reaction_source": reaction_source,
        "flux_scheme": flux_scheme,
        "weno_variant": weno_variant,
        "time_integrator": time_integrator,
        "cfl": cfl,
        "perturbation_mode": perturbation_mode,
        "perturbation_amplitude": perturbation_amplitude,
        "perturbation_wavelength": perturbation_wavelength,
        "perturbation_width": perturbation_width,
        "perturbation_phase": perturbation_phase,
        "inlet_forcing_mode": inlet_forcing_mode,
        "inlet_forcing_amplitude": inlet_forcing_amplitude,
        "inlet_forcing_frequency": inlet_forcing_frequency,
        "inlet_forcing_width": inlet_forcing_width,
        "inlet_forcing_phase": inlet_forcing_phase,
        "random_seed": random_seed,
    }
    cfg_kwargs.update(
        {key: value for key, value in explicit_overrides.items() if value is not None}
    )
    cfg_kwargs.update(overrides)
    cfg = CaseConfig(**cfg_kwargs)

    U, history = run_case(cfg, t_end=float(t_end), max_steps=int(max_steps))
    rho, u, v, p, temperature, z, yvar, z2 = conservative_to_primitive_z2(U, cfg)
    zvar = z2 - z * z
    coeffs = effective_transport(rho, u, v, cfg)
    x, y = make_grid(cfg)

    history_t = _history_array(history, "t")
    history_dt = _history_array(history, "dt")
    history_min_rho = _history_array(history, "min_rho")
    history_min_p = _history_array(history, "min_p")
    final_t = float(history_t[-1]) if history_t.size else 0.0

    npz_path = out_dir / f"{case_name}.npz"
    np.savez(
        npz_path,
        U=U,
        x=x,
        y=y,
        rho=rho,
        u=u,
        v=v,
        p=p,
        T=temperature,
        Z=z,
        Y=yvar,
        Z2=z2,
        Zvar=zvar,
        mu=coeffs["mu"],
        mu_t=coeffs["mu_t"],
        mu_eff=coeffs["mu_eff"],
        D_eff=coeffs["d_eff"],
        k_eff=coeffs["k_eff"],
        history_t=history_t,
        history_dt=history_dt,
        history_min_rho=history_min_rho,
        history_min_p=history_min_p,
        cfg_nx=cfg.nx,
        cfg_ny=cfg.ny,
        cfg_lx=cfg.lx,
        cfg_y_min=cfg.y_min,
        cfg_y_max=cfg.y_max,
        cfg_reynolds=cfg.reynolds,
        cfg_mach=cfg.mach,
        cfg_gamma=cfg.gamma,
        cfg_prandtl=cfg.prandtl,
        cfg_cs=cfg.cs,
        cfg_cfl=cfg.cfl,
        cfg_perturbation_mode=cfg.perturbation_mode,
        cfg_perturbation_amplitude=cfg.perturbation_amplitude,
        cfg_perturbation_wavelength=cfg.perturbation_wavelength,
        cfg_perturbation_width=cfg.perturbation_width,
        cfg_perturbation_phase=cfg.perturbation_phase,
        cfg_inlet_forcing_mode=cfg.inlet_forcing_mode,
        cfg_inlet_forcing_amplitude=cfg.inlet_forcing_amplitude,
        cfg_inlet_forcing_frequency=cfg.inlet_forcing_frequency,
        cfg_inlet_forcing_width=cfg.inlet_forcing_width,
        cfg_inlet_forcing_phase=cfg.inlet_forcing_phase,
        cfg_random_seed=cfg.random_seed,
        cfg_sgs_model=cfg.sgs_model,
        cfg_viscous_terms=cfg.viscous_terms,
        cfg_heat_diffusion=cfg.heat_diffusion,
        cfg_reaction_source=cfg.reaction_source,
        cfg_flux_scheme=cfg.flux_scheme,
        cfg_weno_variant=cfg.weno_variant,
        cfg_time_integrator=cfg.time_integrator,
        cfg_case_name=case_name,
        cfg_t_end=float(t_end),
        cfg_max_steps=int(max_steps),
    )

    return {
        "npz_path": str(npz_path),
        "output_dir": str(out_dir),
        "steps": int(len(history)),
        "final_t": final_t,
    }


def _add_optional_bool(parser, positive_name, negative_name, dest):
    parser.add_argument(positive_name, dest=dest, action="store_true", default=None)
    parser.add_argument(negative_name, dest=dest, action="store_false")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=60)
    parser.add_argument("--ny", type=int, default=24)
    parser.add_argument("--lx", type=float, default=4.0)
    parser.add_argument("--y-min", type=float, default=-1.5)
    parser.add_argument("--y-max", type=float, default=1.5)
    parser.add_argument("--t-end", type=float, default=0.2)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--case-name", default="mom_reproduction_local")
    parser.add_argument("--sgs-model", choices=("none", "smagorinsky"), default=None)
    _add_optional_bool(
        parser, "--viscous-terms", "--no-viscous-terms", "viscous_terms"
    )
    _add_optional_bool(
        parser, "--heat-diffusion", "--no-heat-diffusion", "heat_diffusion"
    )
    _add_optional_bool(
        parser, "--reaction-source", "--no-reaction-source", "reaction_source"
    )
    parser.add_argument("--flux-scheme", choices=("first_order", "weno"), default=None)
    parser.add_argument("--weno-variant", choices=("js", "z"), default=None)
    parser.add_argument("--time-integrator", choices=("euler", "rk3"), default=None)
    parser.add_argument("--cfl", type=float, default=None)
    parser.add_argument(
        "--perturbation-mode", choices=("random", "sinusoidal", "none"), default=None
    )
    parser.add_argument("--perturbation-amplitude", type=float, default=None)
    parser.add_argument("--perturbation-wavelength", type=float, default=None)
    parser.add_argument("--perturbation-width", type=float, default=None)
    parser.add_argument("--perturbation-phase", type=float, default=None)
    parser.add_argument(
        "--inlet-forcing-mode", choices=("none", "sine", "multi_sine"), default=None
    )
    parser.add_argument("--inlet-forcing-amplitude", type=float, default=None)
    parser.add_argument("--inlet-forcing-frequency", type=float, default=None)
    parser.add_argument("--inlet-forcing-width", type=float, default=None)
    parser.add_argument("--inlet-forcing-phase", type=float, default=None)
    parser.add_argument("--random-seed", type=int, default=None)
    args = parser.parse_args(argv)

    summary = run_mom_reproduction(
        output_dir=args.output_dir,
        nx=args.nx,
        ny=args.ny,
        lx=args.lx,
        y_min=args.y_min,
        y_max=args.y_max,
        t_end=args.t_end,
        max_steps=args.max_steps,
        case_name=args.case_name,
        sgs_model=args.sgs_model,
        viscous_terms=args.viscous_terms,
        heat_diffusion=args.heat_diffusion,
        reaction_source=args.reaction_source,
        flux_scheme=args.flux_scheme,
        weno_variant=args.weno_variant,
        time_integrator=args.time_integrator,
        cfl=args.cfl,
        perturbation_mode=args.perturbation_mode,
        perturbation_amplitude=args.perturbation_amplitude,
        perturbation_wavelength=args.perturbation_wavelength,
        perturbation_width=args.perturbation_width,
        perturbation_phase=args.perturbation_phase,
        inlet_forcing_mode=args.inlet_forcing_mode,
        inlet_forcing_amplitude=args.inlet_forcing_amplitude,
        inlet_forcing_frequency=args.inlet_forcing_frequency,
        inlet_forcing_width=args.inlet_forcing_width,
        inlet_forcing_phase=args.inlet_forcing_phase,
        random_seed=args.random_seed,
    )
    print(
        "mom reproduction: "
        f"steps={summary['steps']} "
        f"final_t={summary['final_t']:.6g} "
        f"npz={summary['npz_path']}"
    )
    return summary


if __name__ == "__main__":
    main()
