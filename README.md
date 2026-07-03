# ShearLayer-Combustion DNS

A 2-D compressible shear-layer DNS solver for turbulent combustion research, featuring the **Turbulence-Chemistry Recursive (TCR)** micro-mixing model validation framework.

## Overview

This code implements a finite-volume solver for the **2-D temporally-developing shear layer** — a canonical configuration for studying turbulence-chemistry interactions. The solver supports:

- **Compressible Navier-Stokes** with calorically perfect gas EOS
- **Scalar transport** for mixture fraction ($Z$) and reaction progress variable ($Y$)
- **Multi-species reaction modeling** (H₂/O₂ chemistry)
- **WENO / first-order** flux reconstruction
- **RK3 / Euler** time integration
- **Smagorinsky SGS** model
- **TCR micro-mixing model** diagnostics
- **ESF-TPDF prior analysis** for turbulence-chemistry closure evaluation

## Governing Equations

### Compressible Navier-Stokes (2-D)

$$
\frac{\partial \mathbf{U}}{\partial t} 
+ \frac{\partial \mathbf{F}_x}{\partial x} 
+ \frac{\partial \mathbf{F}_y}{\partial y} 
= \mathbf{S}
$$

where $\mathbf{U} = [\rho, \rho u, \rho v, \rho E, \rho Z, \rho Y, \rho Z^2]^T$, with $Z$ the mixture fraction and $Y$ the reaction progress variable.

### Shear Layer Initial Condition

Streamwise velocity profile:

$$u(y) = u_1 + \frac{u_2 - u_1}{2} \left[ 1 + \tanh\left( \frac{y}{2\delta_\omega} \right) \right]$$

Seeded with a localized sinusoidal or random perturbation to trigger Kelvin–Helmholtz roll-up.

### TCR Micro-Mixing Model

The TCR model uses a multi-layer partitioned reactor concept:

$$\kappa = \frac{\tilde{\omega}_c}{\omega_c(\tilde{\phi})}$$

where $\kappa$ dynamically determines the mixing mode (flamelet-like vs. well-mixed reactor), eliminating the need for empirical calibration.

## Code Structure

```
shearlayer_combustion_dns/
├── shearlayer_dns/           # Core Python package
│   ├── config.py             # CaseConfig dataclass (all run parameters)
│   ├── solver.py             # Main solver time-step driver
│   ├── state.py              # State vector helpers
│   ├── flux.py               # Rusanov numerical flux
│   ├── grid.py               # Mesh utilities
│   ├── weno.py               # WENO reconstruction (JS / Z variants)
│   ├── boundary.py           # Boundary condition implementation
│   ├── initial.py            # Initial condition generators
│   ├── eos.py                # Equation of state (calorically perfect gas)
│   ├── reaction.py           # Finite-rate chemistry (H₂/O₂ mechanism)
│   ├── transport.py          # Effective transport coefficients
│   ├── viscous.py            # Molecular viscosity (Sutherland)
│   ├── viscous_flux.py       # Viscous flux divergence
│   ├── source_terms.py       # Scalar source term RHS
│   ├── operators.py          # Finite difference operators
│   ├── filtering.py          # Spatial filtering
│   ├── smagorinsky.py        # Smagorinsky SGS model
│   ├── diagnostics.py        # Run-time diagnostics and statistics
│   ├── theory.py             # Analytic reference relations
│   ├── ms_tcr_physo.py       # Multi-scale TCR physics-constrained optimization
│   ├── tcr_cd_diagnostics.py       # TCR C_D diagnostics
│   ├── tcr_cd_kappa_sensitivity.py # TCR κ sensitivity analysis
│   ├── scale_constrained_prior.py   # Scale-constrained mixing prior
│   ├── esf_tpdf_prior.py     # ESF-TPDF prior analysis
│   ├── plotting.py           # Visualization utilities
│   │
│   ├── run_local_shape.py     # Workstation-friendly shape-debug runs
│   ├── run_local_debug.py     # Debug entrypoint
│   ├── run_mom_parallel.py    # Parallel MPI execution
│   ├── run_mom_reproduction.py # MOM reproduction cases
│   ├── run_dns_tpdf_validation.py # DNS vs TPDF validation
│   ├── run_grid_convergence.py   # Grid convergence study
│   └── ...
│   └── tests/                # Test suite (pytest)
│       ├── test_solver_smoke.py
│       ├── test_esf_tpdf_prior.py
│       ├── test_tcr_cd_diagnostics.py
│       └── ...
└── README.md                 # This file
```

## Quick Start

### Requirements

- Python 3.10+
- NumPy
- Matplotlib (for plotting)
- MPI4Py (for parallel runs, optional)

### Run a Local Smoke Test

```bash
# From the repo root
python -m shearlayer_dns.run_local_shape
```

This runs a small 150×40 domain with WENO + RK3, a sinusoidal perturbation, and outputs diagnostic plots.

### Run a Production Case

```bash
# 300×80 shear layer with MOM configuration
python -m shearlayer_dns.run_mom_reproduction \
    --nx 300 --ny 80 --lx 100.0 \
    --t-end 400 --cfl 0.5 --flux weno --integrator rk3
```

### Run H₂/O₂ Reacting Case

```bash
python -m shearlayer_dns.run_parallel_h2o2_cases
```

## Results

Detailed validation results, including DNS–TPDF comparison plots and TCR micro-mixing diagnostics, are available in the [companion article](https://wangyudong.netlify.app/posts/shear-layer-combustion-dns/).

## Citation

If you use this code in academic work, please cite:

```bibtex
@software{wang_shearlayer_dns_2026,
  author = {Wang, Yudong},
  title = {ShearLayer-Combustion DNS: A Compressible Shear-Layer DNS for TCR Model Validation},
  year = {2026},
  url = {https://github.com/windcicada/shearlayer-combustion-DNS}
}
```

## License

MIT License — see [LICENSE](LICENSE) for details.
