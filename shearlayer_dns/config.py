"""Configuration objects for the MOM shear-layer validation workflow."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CaseConfig:
    """Small immutable parameter bundle shared by phase-1 reference utilities."""

    case_family: str = "smoke"
    track_z2: bool = False
    sgs_model: str = "none"
    viscous_terms: bool = False
    heat_diffusion: bool = False
    reaction_source: bool = False
    scalar_schmidt: float = 1.0
    turbulent_schmidt: float = 1.0
    turbulent_prandtl: float = 1.0
    c_phi: float = 2.0
    weno_variant: str = "js"
    nx: int = 300
    ny: int = 80
    lx: float = 100.0
    y_min: float = -20.0
    y_max: float = 20.0
    gamma: float = 1.4
    u2: float = 1.0 / 3.0
    perturbation_amplitude: float = 0.2
    perturbation_mode: str = "random"
    perturbation_wavelength: float = 30.0
    perturbation_width: float = 2.0
    perturbation_phase: float = 0.0
    inlet_forcing_mode: str = "none"
    inlet_forcing_amplitude: float = 0.0
    inlet_forcing_frequency: float = 0.02
    inlet_forcing_width: float = 3.0
    inlet_forcing_phase: float = 0.0
    random_seed: int = 1
    cs: float = 0.14
    mach: float = 0.8
    reynolds: float = 600.0
    prandtl: float = 0.75
    k_react: float = 0.1
    z_st: float = 0.5
    h2o2_A: float = 1.0e-3
    h2o2_Ea: float = 0.0
    h2o2_h2_exp: float = 1.0
    h2o2_o2_exp: float = 0.5
    h2o2_Q_H2_mass: float = 1.2e8
    h2o2_cp: float = 1.5e4
    h2o2_lower_h2: float = 0.06
    h2o2_upper_o2: float = 0.48
    h2o2_initial_temperature: float = 1200.0
    h2o2_initial_pressure: float = 101325.0
    diffusivity: float = 1.0
    cfl: float = 0.5
    flux_scheme: str = "first_order"
    time_integrator: str = "euler"

    @property
    def dx(self) -> float:
        return self.lx / self.nx

    @property
    def dy(self) -> float:
        return (self.y_max - self.y_min) / self.ny

    def __post_init__(self) -> None:
        if self.case_family not in {"smoke", "mom_reproduction", "h2o2"}:
            raise ValueError("case_family must be one of: smoke, mom_reproduction, h2o2")
        if self.sgs_model not in {"none", "smagorinsky"}:
            raise ValueError("sgs_model must be one of: none, smagorinsky")
        if self.scalar_schmidt <= 0.0:
            raise ValueError("scalar_schmidt must be positive")
        if self.turbulent_schmidt <= 0.0:
            raise ValueError("turbulent_schmidt must be positive")
        if self.turbulent_prandtl <= 0.0:
            raise ValueError("turbulent_prandtl must be positive")
        if self.c_phi <= 0.0:
            raise ValueError("c_phi must be positive")
        if self.weno_variant not in {"js", "z"}:
            raise ValueError("weno_variant must be one of: js, z")
        if self.nx <= 0 or self.ny <= 0:
            raise ValueError("nx and ny must be positive")
        if self.lx <= 0.0:
            raise ValueError("lx must be positive")
        if self.y_max <= self.y_min:
            raise ValueError("y_max must be greater than y_min")
        if self.gamma <= 1.0:
            raise ValueError("gamma must be greater than 1")
        if self.u2 <= 0.0:
            raise ValueError("u2 must be positive")
        if self.perturbation_amplitude < 0.0:
            raise ValueError("perturbation_amplitude must be non-negative")
        if self.perturbation_mode not in {"random", "sinusoidal", "none"}:
            raise ValueError("perturbation_mode must be one of: random, sinusoidal, none")
        if self.perturbation_wavelength <= 0.0:
            raise ValueError("perturbation_wavelength must be positive")
        if self.perturbation_width <= 0.0:
            raise ValueError("perturbation_width must be positive")
        if not math.isfinite(self.perturbation_phase):
            raise ValueError("perturbation_phase must be finite")
        if self.inlet_forcing_mode not in {"none", "sine", "multi_sine"}:
            raise ValueError("inlet_forcing_mode must be one of: none, sine, multi_sine")
        if self.inlet_forcing_amplitude < 0.0:
            raise ValueError("inlet_forcing_amplitude must be non-negative")
        if self.inlet_forcing_frequency <= 0.0:
            raise ValueError("inlet_forcing_frequency must be positive")
        if self.inlet_forcing_width <= 0.0:
            raise ValueError("inlet_forcing_width must be positive")
        if not math.isfinite(self.inlet_forcing_phase):
            raise ValueError("inlet_forcing_phase must be finite")
        if self.cs < 0.0:
            raise ValueError("cs must be non-negative")
        if self.mach <= 0.0:
            raise ValueError("mach must be positive")
        if self.reynolds <= 0.0:
            raise ValueError("reynolds must be positive")
        if self.prandtl <= 0.0:
            raise ValueError("prandtl must be positive")
        if self.cfl <= 0.0:
            raise ValueError("cfl must be positive")
        if self.k_react < 0.0:
            raise ValueError("k_react must be non-negative")
        if not 0.0 < self.z_st < 1.0:
            raise ValueError("z_st must lie strictly between 0 and 1")
        if self.h2o2_A < 0.0:
            raise ValueError("h2o2_A must be non-negative")
        if self.h2o2_Ea < 0.0:
            raise ValueError("h2o2_Ea must be non-negative")
        if self.h2o2_h2_exp < 0.0:
            raise ValueError("h2o2_h2_exp must be non-negative")
        if self.h2o2_o2_exp < 0.0:
            raise ValueError("h2o2_o2_exp must be non-negative")
        if self.h2o2_Q_H2_mass <= 0.0:
            raise ValueError("h2o2_Q_H2_mass must be positive")
        if self.h2o2_cp <= 0.0:
            raise ValueError("h2o2_cp must be positive")
        if not 0.0 <= self.h2o2_lower_h2 <= 1.0:
            raise ValueError("h2o2_lower_h2 must lie between 0 and 1")
        if not 0.0 <= self.h2o2_upper_o2 <= 1.0:
            raise ValueError("h2o2_upper_o2 must lie between 0 and 1")
        if self.h2o2_initial_temperature <= 0.0:
            raise ValueError("h2o2_initial_temperature must be positive")
        if self.h2o2_initial_pressure <= 0.0:
            raise ValueError("h2o2_initial_pressure must be positive")
        if self.diffusivity < 0.0:
            raise ValueError("diffusivity must be non-negative")
        if self.flux_scheme not in {"first_order", "weno"}:
            raise ValueError("flux_scheme must be one of: first_order, weno")
        if self.time_integrator not in {"euler", "rk3"}:
            raise ValueError("time_integrator must be one of: euler, rk3")
