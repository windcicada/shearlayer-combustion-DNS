"""Small local debug run that writes plotting-ready NPZ output."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import CaseConfig
from .eos import conservative_to_primitive
from .grid import make_grid
from .solver import run_case


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "local_debug"
NPZ_NAME = "local_debug_smoke.npz"


def _history_array(history, key):
    return np.asarray([item[key] for item in history], dtype=float)


def run_debug(
    output_dir=None,
    nx=60,
    ny=24,
    t_end=0.2,
    max_steps=200,
    lx=4.0,
    y_min=-1.5,
    y_max=1.5,
    cfl=0.25,
    diffusivity=None,
    reynolds=None,
    prandtl=None,
    cs=None,
    u2=None,
    perturbation_amplitude=None,
    perturbation_mode=None,
    perturbation_wavelength=None,
    perturbation_width=None,
    perturbation_phase=None,
    flux_scheme=None,
    time_integrator=None,
    case_name="local_debug_smoke",
    progress_interval=None,
    progress_log_path=None,
):
    """Run a small local case and save ``local_debug_smoke.npz``.

    The defaults are intentionally modest so the command is suitable as a fast
    local smoke check before larger validation or plotting work.
    """

    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_kwargs = {
        "nx": int(nx),
        "ny": int(ny),
        "lx": float(lx),
        "y_min": float(y_min),
        "y_max": float(y_max),
        "cfl": float(cfl),
    }
    if diffusivity is not None:
        cfg_kwargs["diffusivity"] = float(diffusivity)
    if reynolds is not None:
        cfg_kwargs["reynolds"] = float(reynolds)
    if prandtl is not None:
        cfg_kwargs["prandtl"] = float(prandtl)
    if cs is not None:
        cfg_kwargs["cs"] = float(cs)
    if u2 is not None:
        cfg_kwargs["u2"] = float(u2)
    if perturbation_amplitude is not None:
        cfg_kwargs["perturbation_amplitude"] = float(perturbation_amplitude)
    if perturbation_mode is not None:
        cfg_kwargs["perturbation_mode"] = str(perturbation_mode)
    if perturbation_wavelength is not None:
        cfg_kwargs["perturbation_wavelength"] = float(perturbation_wavelength)
    if perturbation_width is not None:
        cfg_kwargs["perturbation_width"] = float(perturbation_width)
    if perturbation_phase is not None:
        cfg_kwargs["perturbation_phase"] = float(perturbation_phase)
    if flux_scheme is not None:
        cfg_kwargs["flux_scheme"] = str(flux_scheme)
    if time_integrator is not None:
        cfg_kwargs["time_integrator"] = str(time_integrator)

    cfg = CaseConfig(**cfg_kwargs)
    progress_callback = None
    effective_progress_interval = progress_interval
    if progress_log_path is not None:
        log_path = Path(progress_log_path)
        if not log_path.is_absolute():
            log_path = out_dir / log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            "step,t,dt,min_rho,min_p,max_speed,min_z,max_z,min_y,max_y\n",
            encoding="utf-8",
        )
        effective_progress_interval = (
            int(progress_interval) if progress_interval is not None else 1
        )

        def progress_callback(entry):
            values = (
                entry["step"],
                entry["t"],
                entry["dt"],
                entry["min_rho"],
                entry["min_p"],
                entry["max_speed"],
                entry["min_z"],
                entry["max_z"],
                entry["min_y"],
                entry["max_y"],
            )
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(",".join(str(value) for value in values) + "\n")

    U, history = run_case(
        cfg,
        t_end=float(t_end),
        max_steps=int(max_steps),
        progress_interval=effective_progress_interval,
        progress_callback=progress_callback,
    )
    rho, u, v, p, z, yvar = conservative_to_primitive(U, cfg)
    x, y = make_grid(cfg)

    history_t = _history_array(history, "t")
    history_dt = _history_array(history, "dt")
    final_t = float(history_t[-1]) if history_t.size else 0.0

    npz_path = out_dir / NPZ_NAME
    np.savez(
        npz_path,
        U=U,
        history_t=history_t,
        history_dt=history_dt,
        x=x,
        y=y,
        rho=rho,
        u=u,
        v=v,
        p=p,
        Z=z,
        Y=yvar,
        cfg_nx=cfg.nx,
        cfg_ny=cfg.ny,
        cfg_lx=cfg.lx,
        cfg_dx=cfg.dx,
        cfg_dy=cfg.dy,
        cfg_y_min=cfg.y_min,
        cfg_y_max=cfg.y_max,
        cfg_cfl=cfg.cfl,
        cfg_reynolds=cfg.reynolds,
        cfg_prandtl=cfg.prandtl,
        cfg_diffusivity=cfg.diffusivity,
        cfg_cs=cfg.cs,
        cfg_u2=cfg.u2,
        cfg_perturbation_amplitude=cfg.perturbation_amplitude,
        cfg_perturbation_mode=cfg.perturbation_mode,
        cfg_perturbation_wavelength=cfg.perturbation_wavelength,
        cfg_perturbation_width=cfg.perturbation_width,
        cfg_perturbation_phase=cfg.perturbation_phase,
        cfg_flux_scheme=cfg.flux_scheme,
        cfg_time_integrator=cfg.time_integrator,
        cfg_case_name=case_name,
        cfg_t_end=float(t_end),
        cfg_max_steps=int(max_steps),
    )

    return {
        "steps": int(len(history)),
        "final_t": final_t,
        "min_rho": float(np.min(rho)),
        "min_p": float(np.min(p)),
        "min_Z": float(np.min(z)),
        "max_Z": float(np.max(z)),
        "min_Y": float(np.min(yvar)),
        "max_Y": float(np.max(yvar)),
        "npz_path": str(npz_path),
    }


def _format_summary(summary):
    return (
        "local debug: "
        f"steps={summary['steps']} "
        f"final_t={summary['final_t']:.6g} "
        f"min_rho={summary['min_rho']:.6g} "
        f"min_p={summary['min_p']:.6g} "
        f"Z=[{summary['min_Z']:.6g}, {summary['max_Z']:.6g}] "
        f"Y=[{summary['min_Y']:.6g}, {summary['max_Y']:.6g}] "
        f"npz={summary['npz_path']}"
    )


def main():
    summary = run_debug()
    print(_format_summary(summary))
    return summary


if __name__ == "__main__":
    main()
