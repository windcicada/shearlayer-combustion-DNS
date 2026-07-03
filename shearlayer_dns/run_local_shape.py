"""Local MOM_TPDF-style spatial shear-layer shape-debug entrypoint."""

from __future__ import annotations

from pathlib import Path

from .run_local_debug import _format_summary, run_debug


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "local_shape"


def run_shape(
    output_dir=None,
    nx=150,
    ny=40,
    lx=150.0,
    y_min=-20.0,
    y_max=20.0,
    t_end=1.0,
    max_steps=2000,
    cfl=0.2,
    reynolds=600.0,
    prandtl=0.75,
    cs=0.14,
    u2=1.0 / 3.0,
    diffusivity=None,
    perturbation_amplitude=0.05,
    perturbation_wavelength=30.0,
    perturbation_width=2.0,
    flux_scheme="weno",
    time_integrator="rk3",
):
    """Run a small local shape-debug case, not a DNS reference calculation.

    This is a workstation-friendly MOM_TPDF-style spatial shear-layer entrypoint
    for checking domain shape, metadata, and output plumbing. A localized
    sinusoidal cross-stream perturbation is used to seed shear-layer roll-up.
    The default ``t_end`` is deliberately short and must not be interpreted as
    a DNS target.
    """

    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    if diffusivity is None:
        diffusivity = 1.0 / (float(reynolds) * float(prandtl))

    return run_debug(
        output_dir=out_dir,
        nx=nx,
        ny=ny,
        lx=lx,
        y_min=y_min,
        y_max=y_max,
        cfl=cfl,
        t_end=t_end,
        max_steps=max_steps,
        reynolds=reynolds,
        prandtl=prandtl,
        cs=cs,
        u2=u2,
        diffusivity=diffusivity,
        perturbation_amplitude=perturbation_amplitude,
        perturbation_mode="sinusoidal",
        perturbation_wavelength=perturbation_wavelength,
        perturbation_width=perturbation_width,
        flux_scheme=flux_scheme,
        time_integrator=time_integrator,
        case_name="local_shape",
    )


def main():
    summary = run_shape()
    print(_format_summary(summary))
    return summary


if __name__ == "__main__":
    main()
