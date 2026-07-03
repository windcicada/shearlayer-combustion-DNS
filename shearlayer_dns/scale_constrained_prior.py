"""Physics-scale constrained prior analysis for IEM/TCR comparisons."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from shear2d_tcr_validation.models import (
    classify_kappa_status,
    covariance_after_iem,
    covariance_after_tcr,
    estimate_kappa_from_ratio,
    reaction_psr,
    safe_reaction_ratio,
    variance_after_iem,
    variance_after_tcr,
)

from .config import CaseConfig
from .eos import conservative_to_primitive_z2
from .grid import make_grid
from .reaction import mom_progress_source
from .transport import gradient_centered, strain_components


def _load_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _as_1d_coordinate(values, axis):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        return values
    if axis == "x":
        return values[0, :]
    return values[:, 0]


def _cfg_from_metadata(metadata, U):
    base = CaseConfig()
    return CaseConfig(
        case_family="mom_reproduction",
        track_z2=True,
        reaction_source=bool(metadata.get("reaction_source", True)),
        viscous_terms=bool(metadata.get("viscous_terms", True)),
        heat_diffusion=bool(metadata.get("heat_diffusion", True)),
        sgs_model=str(metadata.get("sgs_model", "none")),
        nx=int(metadata.get("nx", U.shape[2])),
        ny=int(metadata.get("ny", U.shape[1])),
        lx=float(metadata.get("lx", base.lx)),
        y_min=float(metadata.get("y_min", base.y_min)),
        y_max=float(metadata.get("y_max", base.y_max)),
        gamma=float(metadata.get("gamma", base.gamma)),
        mach=float(metadata.get("mach", base.mach)),
        reynolds=float(metadata.get("reynolds", base.reynolds)),
        prandtl=float(metadata.get("prandtl", base.prandtl)),
        scalar_schmidt=float(metadata.get("scalar_schmidt", base.scalar_schmidt)),
        turbulent_schmidt=float(
            metadata.get("turbulent_schmidt", base.turbulent_schmidt)
        ),
        turbulent_prandtl=float(
            metadata.get("turbulent_prandtl", base.turbulent_prandtl)
        ),
        c_phi=float(metadata.get("c_phi", base.c_phi)),
        cs=float(metadata.get("cs", base.cs)),
        k_react=float(metadata.get("k_react", base.k_react)),
        z_st=float(metadata.get("z_st", base.z_st)),
        perturbation_mode=str(metadata.get("perturbation_mode", base.perturbation_mode)),
        perturbation_amplitude=float(
            metadata.get("perturbation_amplitude", base.perturbation_amplitude)
        ),
        inlet_forcing_mode=str(
            metadata.get("inlet_forcing_mode", base.inlet_forcing_mode)
        ),
        inlet_forcing_amplitude=float(
            metadata.get("inlet_forcing_amplitude", base.inlet_forcing_amplitude)
        ),
        inlet_forcing_frequency=float(
            metadata.get("inlet_forcing_frequency", base.inlet_forcing_frequency)
        ),
        inlet_forcing_width=float(
            metadata.get("inlet_forcing_width", base.inlet_forcing_width)
        ),
        inlet_forcing_phase=float(
            metadata.get("inlet_forcing_phase", base.inlet_forcing_phase)
        ),
        flux_scheme=str(metadata.get("flux_scheme", base.flux_scheme)),
        weno_variant=str(metadata.get("weno_variant", base.weno_variant)),
        time_integrator=str(metadata.get("time_integrator", base.time_integrator)),
    )


def load_reconstructed_case(case_dir):
    """Load a seven-variable MOM reconstructed case directory."""

    case_dir = Path(case_dir)
    metadata_path = case_dir / "parallel_metadata.json"
    reconstructed_path = case_dir / "reconstructed.npz"
    if not metadata_path.exists():
        raise FileNotFoundError(f"missing metadata file: {metadata_path}")
    if not reconstructed_path.exists():
        raise FileNotFoundError(f"missing reconstructed NPZ: {reconstructed_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(reconstructed_path, allow_pickle=False) as data:
        U = np.asarray(data["U"], dtype=float)
    if U.shape[0] != 7:
        raise ValueError("scale-constrained prior analysis expects seven-variable MOM U")

    cfg = _cfg_from_metadata(metadata, U)
    rho, u, v, p, temperature, z, yvar, z2 = conservative_to_primitive_z2(U, cfg)
    x_grid, y_grid = make_grid(cfg)
    fields = {
        "x": x_grid[0, :],
        "y": y_grid[:, 0],
        "rho": rho,
        "u": u,
        "v": v,
        "p": p,
        "T": temperature,
        "Z": z,
        "Y": yvar,
        "Z2": z2,
        "Zvar": z2 - z * z,
    }
    return fields, cfg, metadata


def _finite_stats(values, mask=None):
    values = np.asarray(values, dtype=float)
    if mask is not None:
        values = values[np.asarray(mask, dtype=bool)]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"min": np.nan, "p05": np.nan, "median": np.nan, "max": np.nan}
    return {
        "min": float(np.min(values)),
        "p05": float(np.percentile(values, 5.0)),
        "median": float(np.median(values)),
        "max": float(np.max(values)),
    }


def _active_mask(omega_y, chi_z, zvar, fraction):
    masks = []
    for values in (omega_y, chi_z, zvar):
        finite = np.asarray(values, dtype=float)
        peak = float(np.nanmax(np.abs(finite))) if finite.size else 0.0
        if np.isfinite(peak) and peak > 0.0:
            masks.append(np.abs(finite) >= float(fraction) * peak)
    if not masks:
        return np.ones_like(omega_y, dtype=bool)
    active = np.zeros_like(omega_y, dtype=bool)
    for mask in masks:
        active |= mask
    return active


def _reaction_thickness_by_x(omega_y, dy, fraction):
    omega = np.maximum(np.asarray(omega_y, dtype=float), 0.0)
    column_peak = np.nanmax(omega, axis=0)
    global_peak = float(np.nanmax(column_peak)) if column_peak.size else 0.0
    thickness = np.full(column_peak.shape, np.nan, dtype=float)
    if not np.isfinite(global_peak) or global_peak <= 0.0:
        return thickness
    active_columns = column_peak >= float(fraction) * global_peak
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:
        integrate = np.trapz
    integral = integrate(omega, dx=float(dy), axis=0)
    thickness[active_columns] = integral[active_columns] / column_peak[active_columns]
    return thickness


def compute_physical_scale_diagnostics(fields, cfg, active_fraction=0.01, sc=None):
    """Compute epsilon, Kolmogorov, Batchelor, scalar-dissipation, and reaction scales."""

    rho = np.asarray(fields["rho"], dtype=float)
    u = np.asarray(fields["u"], dtype=float)
    v = np.asarray(fields["v"], dtype=float)
    z = np.asarray(fields["Z"], dtype=float)
    yvar = np.asarray(fields["Y"], dtype=float)
    zvar = np.asarray(fields.get("Zvar", np.zeros_like(z)), dtype=float)
    if rho.shape != z.shape:
        raise ValueError("field arrays must share the same two-dimensional shape")

    dx = float(cfg.dx)
    dy = float(cfg.dy)
    schmidt = float(cfg.scalar_schmidt if sc is None else sc)
    if schmidt <= 0.0:
        raise ValueError("Schmidt number must be positive")

    s11, s22, s12, div_u, strain_mag = strain_components(u, v, dx, dy)
    dynamic_mu = 1.0 / float(cfg.reynolds)
    nu = dynamic_mu / rho
    epsilon = 2.0 * nu * (s11 * s11 + s22 * s22 + 2.0 * s12 * s12)
    epsilon = np.where(epsilon > 0.0, epsilon, np.nan)
    eta_k = (nu**3 / epsilon) ** 0.25
    eta_b = eta_k / math.sqrt(schmidt)

    dz_dx, dz_dy = gradient_centered(z, dx, dy)
    diffusivity = nu / schmidt
    chi_z = 2.0 * diffusivity * (dz_dx * dz_dx + dz_dy * dz_dy)
    omega_y = mom_progress_source(z, yvar, cfg.k_react, cfg.z_st)
    active = _active_mask(omega_y, chi_z, zvar, active_fraction)
    reaction_thickness_x = _reaction_thickness_by_x(omega_y, dy, active_fraction)
    finite_delta = reaction_thickness_x[np.isfinite(reaction_thickness_x)]
    reaction_thickness_min = float(np.min(finite_delta)) if finite_delta.size else np.nan
    reaction_thickness_median = (
        float(np.median(finite_delta)) if finite_delta.size else np.nan
    )

    return {
        "nu": nu,
        "epsilon": epsilon,
        "eta_K": eta_k,
        "eta_B": eta_b,
        "chi_Z": chi_z,
        "omega_Y": omega_y,
        "strain_magnitude": strain_mag,
        "div_u": div_u,
        "active_mask": active,
        "reaction_thickness_x": reaction_thickness_x,
        "reaction_thickness_min": reaction_thickness_min,
        "reaction_thickness_median": reaction_thickness_median,
        "stats": {
            "epsilon": _finite_stats(epsilon, active),
            "eta_K": _finite_stats(eta_k, active),
            "eta_B": _finite_stats(eta_b, active),
            "chi_Z": _finite_stats(chi_z, active),
            "omega_Y": _finite_stats(omega_y, active),
            "nu": _finite_stats(nu, active),
        },
    }


def radial_spectrum(field, dx, dy, bins=None, window=True):
    """Return a radially binned two-dimensional spectrum."""

    q = np.asarray(field, dtype=float)
    if q.ndim != 2:
        raise ValueError("radial_spectrum expects a two-dimensional array")
    q = np.where(np.isfinite(q), q, 0.0)
    q = q - np.mean(q)
    ny, nx = q.shape
    if window:
        q = q * np.hanning(ny)[:, None] * np.hanning(nx)[None, :]
    fft = np.fft.fft2(q)
    power = np.abs(fft) ** 2 / max(nx * ny, 1)
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=float(dx))
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=float(dy))
    kk = np.sqrt(kx[None, :] ** 2 + ky[:, None] ** 2)
    if bins is None:
        bins = max(8, min(nx, ny) // 2)
    edges = np.linspace(0.0, float(np.max(kk)), int(bins) + 1)
    which = np.digitize(kk.ravel(), edges) - 1
    energy = np.zeros(int(bins), dtype=float)
    for idx, value in zip(which, power.ravel()):
        if 0 <= idx < int(bins):
            energy[idx] += float(value)
    k = 0.5 * (edges[:-1] + edges[1:])
    total = float(np.sum(energy))
    cumulative = np.cumsum(energy) / total if total > 0.0 else np.zeros_like(energy)
    return {"k": k, "energy": energy, "cumulative": cumulative}


def _combined_velocity_spectrum(fields, cfg):
    u_spectrum = radial_spectrum(fields["u"], cfg.dx, cfg.dy)
    v_spectrum = radial_spectrum(fields["v"], cfg.dx, cfg.dy)
    energy = u_spectrum["energy"] + v_spectrum["energy"]
    total = float(np.sum(energy))
    cumulative = np.cumsum(energy) / total if total > 0.0 else np.zeros_like(energy)
    return {"k": u_spectrum["k"], "energy": energy, "cumulative": cumulative}


def _cutoff_wavenumber(spectrum, fraction):
    cumulative = np.asarray(spectrum["cumulative"], dtype=float)
    k = np.asarray(spectrum["k"], dtype=float)
    if cumulative.size == 0 or not np.any(cumulative >= fraction):
        return np.nan
    idx = int(np.argmax(cumulative >= fraction))
    return float(k[idx])


def _safe_delta_from_k(k):
    return float(np.pi / k) if np.isfinite(k) and k > 0.0 else np.nan


def estimate_interface_wavelength(fields):
    """Estimate the dominant Z=0.5 interface wavelength in x."""

    z = np.asarray(fields["Z"], dtype=float)
    x = _as_1d_coordinate(fields["x"], "x")
    y = _as_1d_coordinate(fields["y"], "y")
    interface = np.full(x.shape, np.nan, dtype=float)
    for i in range(z.shape[1]):
        column = z[:, i]
        idx = int(np.nanargmin(np.abs(column - 0.5)))
        interface[i] = y[idx]
    if interface.size < 8 or np.nanstd(interface) <= 1.0e-12:
        return np.nan
    signal = interface - np.nanmean(interface)
    spectrum = np.abs(np.fft.rfft(signal * np.hanning(signal.size))) ** 2
    freqs = np.fft.rfftfreq(signal.size, d=float(np.median(np.diff(x))))
    if spectrum.size <= 1:
        return np.nan
    idx = int(np.argmax(spectrum[1:]) + 1)
    return float(1.0 / freqs[idx]) if freqs[idx] > 0.0 else np.nan


def recommend_dns_and_les_scales(fields, cfg, diagnostics, energy_fractions=(0.8, 0.9, 0.95)):
    """Recommend DNS spacing and LES filter widths from physical scales and spectra."""

    stats = diagnostics["stats"]
    eta_k_p05 = stats["eta_K"]["p05"]
    eta_b_p05 = stats["eta_B"]["p05"]
    delta_r_min = diagnostics["reaction_thickness_min"]
    constraints = {
        "0.5_eta_K_p05": 0.5 * eta_k_p05 if np.isfinite(eta_k_p05) else np.nan,
        "0.5_eta_B_p05": 0.5 * eta_b_p05 if np.isfinite(eta_b_p05) else np.nan,
        "0.1_delta_R_min": 0.1 * delta_r_min if np.isfinite(delta_r_min) else np.nan,
    }
    finite_constraints = [v for v in constraints.values() if np.isfinite(v) and v > 0.0]
    dx_target = float(min(finite_constraints)) if finite_constraints else np.nan
    nx_required = int(math.ceil(cfg.lx / dx_target)) if np.isfinite(dx_target) else 0
    ny_required = (
        int(math.ceil((cfg.y_max - cfg.y_min) / dx_target))
        if np.isfinite(dx_target)
        else 0
    )

    energy_spectrum = _combined_velocity_spectrum(fields, cfg)
    scalar_spectrum = radial_spectrum(fields["Z"], cfg.dx, cfg.dy)
    les_candidates = []
    eta_ref = np.nanmax([eta_k_p05, eta_b_p05])
    kh_wavelength = estimate_interface_wavelength(fields)
    for fraction in energy_fractions:
        k_e = _cutoff_wavenumber(energy_spectrum, fraction)
        k_z = _cutoff_wavenumber(scalar_spectrum, fraction)
        k_c = np.nanmax([k_e, k_z])
        delta = _safe_delta_from_k(k_c)
        les_candidates.append(
            {
                "energy_fraction": float(fraction),
                "k_energy": k_e,
                "k_scalar": k_z,
                "k_cutoff": k_c,
                "delta_les": delta,
                "delta_over_eta_ref": float(delta / eta_ref)
                if np.isfinite(delta) and np.isfinite(eta_ref) and eta_ref > 0.0
                else np.nan,
                "delta_over_delta_R": float(delta / delta_r_min)
                if np.isfinite(delta) and np.isfinite(delta_r_min) and delta_r_min > 0.0
                else np.nan,
                "delta_over_KH_wavelength": float(delta / kh_wavelength)
                if np.isfinite(delta) and np.isfinite(kh_wavelength) and kh_wavelength > 0.0
                else np.nan,
            }
        )

    return {
        "dns": {
            "dx_target": dx_target,
            "nx_required": nx_required,
            "ny_required": ny_required,
            "eta_K_p05": eta_k_p05,
            "eta_B_p05": eta_b_p05,
            "delta_R_min": delta_r_min,
            "constraints": constraints,
        },
        "spectra": {
            "energy": energy_spectrum,
            "scalar_Z": scalar_spectrum,
        },
        "les_candidates": les_candidates,
        "kh_wavelength": kh_wavelength,
    }


def _crop_for_blocks(a, by, bx):
    a = np.asarray(a, dtype=float)
    ny = (a.shape[0] // by) * by
    nx = (a.shape[1] // bx) * bx
    if ny == 0 or nx == 0:
        raise ValueError("block size is larger than the field")
    return a[:ny, :nx]


def _block_mean(a, by, bx):
    a = _crop_for_blocks(a, by, bx)
    ny, nx = a.shape
    return a.reshape(ny // by, by, nx // bx, bx).mean(axis=(1, 3))


def _reaction_moment_from_stats(cfg, stats):
    zst = float(cfg.z_st)
    k = float(cfg.k_react)
    zbar = stats["zbar"]
    ybar = stats["ybar"]
    z2 = stats["z2bar"]
    y2 = stats["y2bar"]
    zy = stats["zybar"]
    return k * (
        (zbar - z2) / (zst * (1.0 - zst))
        - zy / zst
        - (ybar - zy) / (1.0 - zst)
        + y2
    )


def _block_stats(fields, cfg, block_y, block_x):
    z = _crop_for_blocks(fields["Z"], block_y, block_x)
    yvar = _crop_for_blocks(fields["Y"], block_y, block_x)
    zbar = _block_mean(z, block_y, block_x)
    ybar = _block_mean(yvar, block_y, block_x)
    z2bar = _block_mean(z * z, block_y, block_x)
    y2bar = _block_mean(yvar * yvar, block_y, block_x)
    zybar = _block_mean(z * yvar, block_y, block_x)
    s_ref = _block_mean(mom_progress_source(z, yvar, cfg.k_react, cfg.z_st), block_y, block_x)
    zvar = np.maximum(z2bar - zbar * zbar, 0.0)
    yvar_var = np.maximum(y2bar - ybar * ybar, 0.0)
    zycov = zybar - zbar * ybar
    return {
        "zbar": zbar,
        "ybar": ybar,
        "z2bar": z2bar,
        "y2bar": y2bar,
        "zybar": zybar,
        "zvar": zvar,
        "yvar": yvar_var,
        "zycov": zycov,
        "s_ref": s_ref,
    }


def compare_iem_tcr_blocks(fields, cfg, block_x=8, block_y=8, theta=0.8, eta=0.25, kappa_branch="small"):
    """Compare IEM and TCR closures on block-filtered reference samples."""

    if block_x <= 0 or block_y <= 0:
        raise ValueError("block sizes must be positive")
    x = np.broadcast_to(_as_1d_coordinate(fields["x"], "x")[None, :], fields["Z"].shape)
    y = np.broadcast_to(_as_1d_coordinate(fields["y"], "y")[:, None], fields["Z"].shape)
    stats = _block_stats(fields, cfg, block_y, block_x)
    s_psr = reaction_psr(cfg.k_react, cfg.z_st, stats["zbar"], stats["ybar"])
    ratio, active_mask = safe_reaction_ratio(stats, s_psr)
    kappa = estimate_kappa_from_ratio(ratio, eta=eta, branch=kappa_branch)
    kappa_status = classify_kappa_status(ratio, eta=eta, active_mask=active_mask)

    zvar_iem = variance_after_iem(stats["zvar"], theta)
    yvar_iem = variance_after_iem(stats["yvar"], theta)
    zycov_iem = covariance_after_iem(stats["zycov"], theta)
    stats_iem = {
        **stats,
        "z2bar": stats["zbar"] * stats["zbar"] + zvar_iem,
        "y2bar": stats["ybar"] * stats["ybar"] + yvar_iem,
        "zybar": stats["zbar"] * stats["ybar"] + zycov_iem,
        "zvar": zvar_iem,
        "yvar": yvar_iem,
        "zycov": zycov_iem,
    }
    s_iem = _reaction_moment_from_stats(cfg, stats_iem)

    zvar_tcr = variance_after_tcr(stats["zvar"], theta, kappa)
    yvar_tcr = variance_after_tcr(stats["yvar"], theta, kappa)
    zycov_tcr = covariance_after_tcr(stats["zycov"], theta, kappa)
    stats_tcr = {
        **stats,
        "z2bar": stats["zbar"] * stats["zbar"] + zvar_tcr,
        "y2bar": stats["ybar"] * stats["ybar"] + yvar_tcr,
        "zybar": stats["zbar"] * stats["ybar"] + zycov_tcr,
        "zvar": zvar_tcr,
        "yvar": yvar_tcr,
        "zycov": zycov_tcr,
    }
    s_tcr = _reaction_moment_from_stats(cfg, stats_tcr)

    s_peak = float(np.nanmax(np.abs(stats["s_ref"]))) if stats["s_ref"].size else 0.0
    reaction_mask = np.abs(stats["s_ref"]) >= 0.01 * s_peak if s_peak > 0.0 else active_mask
    err_iem = s_iem - stats["s_ref"]
    err_tcr = s_tcr - stats["s_ref"]
    return {
        "x_les": _block_mean(x, block_y, block_x),
        "y_les": _block_mean(y, block_y, block_x),
        **stats,
        "s_psr": s_psr,
        "reaction_ratio": ratio,
        "active_mask": active_mask,
        "reaction_mask": reaction_mask,
        "kappa": kappa,
        "kappa_status": kappa_status,
        "zvar_iem": zvar_iem,
        "zvar_tcr": zvar_tcr,
        "s_iem": s_iem,
        "s_tcr": s_tcr,
        "err_s_iem": err_iem,
        "err_s_tcr": err_tcr,
        "advantage_s": np.abs(err_iem) - np.abs(err_tcr),
        "err_zvar_iem": zvar_iem - stats["zvar"],
        "err_zvar_tcr": zvar_tcr - stats["zvar"],
        "advantage_zvar": np.abs(zvar_iem - stats["zvar"])
        - np.abs(zvar_tcr - stats["zvar"]),
        "theta": float(theta),
        "eta": float(eta),
        "kappa_branch": kappa_branch,
        "block_x": int(block_x),
        "block_y": int(block_y),
    }


def _field_mesh(fields):
    x = _as_1d_coordinate(fields["x"], "x")
    y = _as_1d_coordinate(fields["y"], "y")
    return np.meshgrid(x, y)


def _plot_map(ax, x, y, values, title, *, cmap="RdBu_r", vmin=None, vmax=None):
    mesh = ax.pcolormesh(x, y, values, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.tick_params(direction="in", top=True, right=True)
    return mesh


def _finite_abs_percentile(values, percentile=99.0, default=1.0):
    finite = np.asarray(values, dtype=float)
    finite = np.abs(finite[np.isfinite(finite)])
    if finite.size == 0:
        return float(default)
    value = float(np.percentile(finite, percentile))
    return value if np.isfinite(value) and value > 0.0 else float(default)


def _masked(values, mask):
    values = np.asarray(values, dtype=float).copy()
    values[~np.asarray(mask, dtype=bool)] = np.nan
    return values


def _relative_l2(candidate, baseline, reference, mask):
    candidate = np.asarray(candidate, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    reference = np.asarray(reference, dtype=float)
    active = np.asarray(mask, dtype=bool)
    finite = active & np.isfinite(candidate) & np.isfinite(baseline) & np.isfinite(reference)
    if not np.any(finite):
        return np.nan
    numerator = np.linalg.norm(candidate[finite] - reference[finite])
    denominator = np.linalg.norm(baseline[finite] - reference[finite])
    if denominator <= 0.0 or not np.isfinite(denominator):
        return np.nan
    return float(numerator / denominator)


def compute_acceptance_metrics(comparison, reference_label="pilot_LES_reference"):
    """Return LES-TPDF IEM/TCR acceptance ratios on the reactive block set."""

    mask = np.asarray(comparison["reaction_mask"], dtype=bool)
    r_s = _relative_l2(
        comparison["s_tcr"],
        comparison["s_iem"],
        comparison["s_ref"],
        mask,
    )
    r_zvar = _relative_l2(
        comparison["zvar_tcr"],
        comparison["zvar_iem"],
        comparison["zvar"],
        mask,
    )
    passes = (
        np.isfinite(r_s)
        and np.isfinite(r_zvar)
        and r_s < 1.0
        and r_zvar < 1.0
        and min(r_s, r_zvar) <= 0.85
    )
    return {
        "R_s": float(r_s),
        "R_zvar": float(r_zvar),
        "passes_acceptance": bool(passes),
        "conclusion_allowed": reference_label == "DNS_reference",
        "reference_label": reference_label,
        "rule": "R_s < 1 and R_zvar < 1 and at least one ratio <= 0.85",
    }


def _scatter_with_identity(ax, reference, values, mask, label, color):
    reference = np.asarray(reference, dtype=float)
    values = np.asarray(values, dtype=float)
    active = np.asarray(mask, dtype=bool) & np.isfinite(reference) & np.isfinite(values)
    ax.scatter(reference[active], values[active], s=16, alpha=0.65, label=label, color=color)
    if np.any(active):
        lower = float(np.nanmin([np.nanmin(reference[active]), np.nanmin(values[active])]))
        upper = float(np.nanmax([np.nanmax(reference[active]), np.nanmax(values[active])]))
        if np.isfinite(lower) and np.isfinite(upper) and upper > lower:
            ax.plot([lower, upper], [lower, upper], color="black", lw=1.0, ls="--")
    ax.set_xlabel("reference")
    ax.set_ylabel(label)
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(fontsize=8)


def make_prior_figures(fields, cfg, diagnostics, recommendation, comparison, output_dir):
    """Write paper-oriented scale and IEM/TCR comparison figures."""

    plt = _load_pyplot()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    x, y = _field_mesh(fields)
    baseline_path = output_dir / "prior_baseline_four_panel.png"
    fig, axes = plt.subplots(4, 1, figsize=(10.0, 8.4), constrained_layout=True)
    fields_to_plot = (
        (fields["Z"], r"$\widetilde{Z}$", 0.0, 1.0, "RdBu_r"),
        (fields["Y"], r"$\widetilde{Y}$", 0.0, 1.0, "RdBu_r"),
        (fields.get("Zvar", np.zeros_like(fields["Z"])), r"$Z_{var}$", 0.0, None, "Blues"),
        (diagnostics["chi_Z"], r"$\chi_Z$", 0.0, None, "Blues"),
    )
    for ax, (values, title, vmin, vmax, cmap) in zip(axes, fields_to_plot):
        if vmax is None:
            vmax = _finite_abs_percentile(values, 99.0)
        mesh = _plot_map(ax, x, y, values, title, cmap=cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(mesh, ax=ax)
    fig.savefig(baseline_path, dpi=180)
    plt.close(fig)
    paths["baseline_four_panel"] = baseline_path

    spectra_path = output_dir / "prior_spectral_scale_argument.png"
    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    for label, spectrum in (
        ("velocity energy", recommendation["spectra"]["energy"]),
        ("scalar Z", recommendation["spectra"]["scalar_Z"]),
    ):
        mask = spectrum["k"] > 0.0
        ax.loglog(spectrum["k"][mask], spectrum["energy"][mask], lw=1.2, label=label)
    dns_dx = recommendation["dns"]["dx_target"]
    if np.isfinite(dns_dx) and dns_dx > 0.0:
        ax.axvline(np.pi / dns_dx, color="black", ls="--", lw=1.0, label=r"$\pi/\Delta_{DNS}$")
    for name, scale in (
        (r"$\eta_K^{5\%}$", recommendation["dns"]["eta_K_p05"]),
        (r"$\eta_B^{5\%}$", recommendation["dns"]["eta_B_p05"]),
        (r"$\delta_R^{min}$", recommendation["dns"]["delta_R_min"]),
    ):
        if np.isfinite(scale) and scale > 0.0:
            ax.axvline(2.0 * np.pi / scale, lw=0.9, alpha=0.7, label=name)
    for candidate in recommendation["les_candidates"]:
        k_cutoff = candidate["k_cutoff"]
        if np.isfinite(k_cutoff) and k_cutoff > 0.0:
            ax.axvline(k_cutoff, color="gray", alpha=0.35, lw=0.8)
    ax.set_xlabel("wavenumber")
    ax.set_ylabel("spectrum")
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(fontsize=8)
    fig.savefig(spectra_path, dpi=180)
    plt.close(fig)
    paths["spectral_scale_argument"] = spectra_path

    hist_path = output_dir / "prior_scale_adequacy_histograms.png"
    active = diagnostics["active_mask"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), constrained_layout=True)
    ratios = (
        (cfg.dx / diagnostics["eta_K"], r"$\Delta/\eta_K$", 0.5),
        (cfg.dx / diagnostics["eta_B"], r"$\Delta/\eta_B$", 0.5),
        (
            np.full_like(diagnostics["eta_K"], cfg.dx / diagnostics["reaction_thickness_min"]),
            r"$\Delta/\delta_R$",
            0.1,
        ),
    )
    for ax, (values, label, limit) in zip(axes, ratios):
        vals = values[active & np.isfinite(values)]
        ax.hist(vals, bins=32, color="#4C78A8", alpha=0.85)
        ax.axvline(limit, color="black", ls="--", lw=1.0)
        ax.set_xlabel(label)
        ax.set_ylabel("count")
        ax.tick_params(direction="in", top=True, right=True)
    fig.savefig(hist_path, dpi=180)
    plt.close(fig)
    paths["scale_adequacy_histograms"] = hist_path

    maps_path = output_dir / "prior_iem_tcr_error_maps.png"
    mask = comparison["reaction_mask"]
    x_les = comparison["x_les"]
    y_les = comparison["y_les"]
    vmax = _finite_abs_percentile(
        np.concatenate(
            [
                comparison["err_s_iem"].ravel(),
                comparison["err_s_tcr"].ravel(),
                comparison["advantage_s"].ravel(),
            ]
        ),
        98.0,
    )
    fig, axes = plt.subplots(4, 1, figsize=(10.0, 8.2), constrained_layout=True)
    map_specs = (
        (comparison["s_ref"], r"reference $\widetilde{\omega}_Y$", "Reds", None, None),
        (_masked(comparison["err_s_iem"], mask), r"IEM error", "RdBu_r", -vmax, vmax),
        (_masked(comparison["err_s_tcr"], mask), r"TCR error", "RdBu_r", -vmax, vmax),
        (_masked(comparison["advantage_s"], mask), r"TCR advantage", "RdBu_r", -vmax, vmax),
    )
    for ax, (values, title, cmap, vmin, vmax_i) in zip(axes, map_specs):
        mesh = _plot_map(ax, x_les, y_les, values, title, cmap=cmap, vmin=vmin, vmax=vmax_i)
        fig.colorbar(mesh, ax=ax)
    fig.savefig(maps_path, dpi=180)
    plt.close(fig)
    paths["method_error_maps"] = maps_path

    profile_path = output_dir / "prior_profile_comparison.png"
    x_line = comparison["x_les"][0, :]
    targets = [value for value in (30.0, 50.0, 100.0, 150.0) if x_line.min() <= value <= x_line.max()]
    if not targets:
        targets = list(np.linspace(float(x_line.min()), float(x_line.max()), 3))
    fig, axes = plt.subplots(len(targets), 3, figsize=(11.4, 2.4 * len(targets)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    y_line = comparison["y_les"][:, 0]
    for row, target in enumerate(targets):
        idx = int(np.argmin(np.abs(x_line - target)))
        axes[row, 0].plot(comparison["zbar"][:, idx], y_line, color="black", lw=1.2, label="reference")
        axes[row, 0].set_title(f"x = {x_line[idx]:.1f}: Z mean")
        axes[row, 0].set_xlabel(r"$\widetilde{Z}$")
        axes[row, 0].set_ylabel("y")
        axes[row, 1].plot(comparison["zvar"][:, idx], y_line, color="black", lw=1.2, label="reference")
        axes[row, 1].plot(comparison["zvar_iem"][:, idx], y_line, color="#1b9e77", lw=1.1, label="IEM")
        axes[row, 1].plot(comparison["zvar_tcr"][:, idx], y_line, color="#d95f02", lw=1.1, label="TCR")
        axes[row, 1].set_title(f"x = {x_line[idx]:.1f}: Z variance")
        axes[row, 1].set_xlabel(r"$Z_{var}$")
        axes[row, 2].plot(comparison["s_ref"][:, idx], y_line, color="black", lw=1.2, label="reference")
        axes[row, 2].plot(comparison["s_iem"][:, idx], y_line, color="#1b9e77", lw=1.1, label="IEM")
        axes[row, 2].plot(comparison["s_tcr"][:, idx], y_line, color="#d95f02", lw=1.1, label="TCR")
        axes[row, 2].set_title(f"x = {x_line[idx]:.1f}: reaction rate")
        axes[row, 2].set_xlabel(r"$\widetilde{\omega}_Y$")
        for ax in axes[row]:
            ax.tick_params(direction="in", top=True, right=True)
            ax.legend(fontsize=7)
    fig.savefig(profile_path, dpi=180)
    plt.close(fig)
    paths["profile_comparison"] = profile_path

    scatter_mask = comparison["reaction_mask"]
    zvar_scatter_path = output_dir / "prior_zvar_scatter.png"
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), constrained_layout=True)
    _scatter_with_identity(
        axes[0],
        comparison["zvar"],
        comparison["zvar_iem"],
        scatter_mask,
        "IEM Zvar",
        "#1b9e77",
    )
    axes[0].set_title("DNS-sampled Zvar vs IEM")
    _scatter_with_identity(
        axes[1],
        comparison["zvar"],
        comparison["zvar_tcr"],
        scatter_mask,
        "TCR Zvar",
        "#d95f02",
    )
    axes[1].set_title("DNS-sampled Zvar vs TCR")
    fig.savefig(zvar_scatter_path, dpi=180)
    plt.close(fig)
    paths["zvar_scatter"] = zvar_scatter_path

    reaction_scatter_path = output_dir / "prior_reaction_rate_scatter.png"
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), constrained_layout=True)
    _scatter_with_identity(
        axes[0],
        comparison["s_ref"],
        comparison["s_iem"],
        scatter_mask,
        "IEM reaction rate",
        "#1b9e77",
    )
    axes[0].set_title("DNS reaction rate vs IEM")
    _scatter_with_identity(
        axes[1],
        comparison["s_ref"],
        comparison["s_tcr"],
        scatter_mask,
        "TCR reaction rate",
        "#d95f02",
    )
    axes[1].set_title("DNS reaction rate vs TCR")
    fig.savefig(reaction_scatter_path, dpi=180)
    plt.close(fig)
    paths["reaction_rate_scatter"] = reaction_scatter_path

    return paths


def _write_report(
    path,
    cfg,
    diagnostics,
    recommendation,
    comparison,
    figure_paths,
    reference_label,
    acceptance_metrics,
):
    stats = diagnostics["stats"]
    dns = recommendation["dns"]
    active = comparison["reaction_mask"]
    def _masked_mean(values):
        values = np.asarray(values, dtype=float)
        vals = values[active & np.isfinite(values)]
        return float(np.mean(np.abs(vals))) if vals.size else np.nan
    verdict = "PASS" if acceptance_metrics["passes_acceptance"] else "FAIL"
    conclusion_scope = (
        "DNS_reference: acceptance conclusion is enabled."
        if acceptance_metrics["conclusion_allowed"]
        else "Non-DNS reference: workflow check only, not a final acceptance conclusion."
    )

    lines = [
        "# 鍩轰簬鐗╃悊灏哄害绾︽潫鐨凾CR/IEM鍏堥獙璇婃柇鎶ュ憡",
        "",
        f"- 鍙傝€冩暟鎹爣绛撅細`{reference_label}`銆?,
        f"- 缃戞牸锛歚{cfg.nx} x {cfg.ny}`锛宍Lx={cfg.lx:g}`锛宍Ly={cfg.y_max - cfg.y_min:g}`锛宍dx={cfg.dx:g}`锛宍dy={cfg.dy:g}`銆?,
        f"- 娴佸姩鍙傛暟锛歚Re={cfg.reynolds:g}`锛宍Ma={cfg.mach:g}`锛宍Pr={cfg.prandtl:g}`锛宍Sc={cfg.scalar_schmidt:g}`銆?,
        "",
        "## 灏哄害璇婃柇",
        "",
        "| 閲?| 鏈€灏忓€?| 5%鍒嗕綅 | 涓綅鏁?| 鏈€澶у€?|",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (
        ("epsilon", r"$\epsilon$"),
        ("eta_K", r"$\eta_K$"),
        ("eta_B", r"$\eta_B$"),
        ("chi_Z", r"$\chi_Z$"),
        ("omega_Y", r"$\omega_Y$"),
    ):
        row = stats[key]
        lines.append(
            f"| {label} | {row['min']:.6g} | {row['p05']:.6g} | {row['median']:.6g} | {row['max']:.6g} |"
        )
    lines.extend(
        [
            "",
            f"- 绛夋晥鍙嶅簲鍖哄帤搴︽渶灏忓€硷細`{diagnostics['reaction_thickness_min']:.6g}`銆?,
            f"- 绛夋晥鍙嶅簲鍖哄帤搴︿腑浣嶆暟锛歚{diagnostics['reaction_thickness_median']:.6g}`銆?,
            f"- DNS鐩爣缃戞牸闂磋窛锛歚{dns['dx_target']:.6g}`锛屽搴斿缓璁綉鏍肩害涓?`{dns['nx_required']} x {dns['ny_required']}`銆?,
            "",
            "## LES婊ゆ尝灏哄害鍊欓€?,
            "",
            "| 绱鑳介噺/鏂瑰樊姣斾緥 | 鎴娉㈡暟 | 婊ゆ尝瀹藉害 | `Delta/eta_ref` | `Delta/delta_R` |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in recommendation["les_candidates"]:
        lines.append(
            f"| {row['energy_fraction']:.2f} | {row['k_cutoff']:.6g} | {row['delta_les']:.6g} | {row['delta_over_eta_ref']:.6g} | {row['delta_over_delta_R']:.6g} |"
        )
    lines.extend(
        [
            "",
            "## IEM/TCR鍏堥獙姣旇緝",
            "",
            f"- 娲绘€у弽搴斿尯鍐匢EM鍙嶅簲鐜囧钩鍧囩粷瀵硅宸細`{_masked_mean(comparison['err_s_iem']):.6g}`銆?,
            f"- 娲绘€у弽搴斿尯鍐匱CR鍙嶅簲鐜囧钩鍧囩粷瀵硅宸細`{_masked_mean(comparison['err_s_tcr']):.6g}`銆?,
            f"- `kappa`鏈夋晥鍖哄煙鏁伴噺锛歚{int(np.isfinite(comparison['kappa']).sum())}`銆?,
            "",
            "## LES-TPDF acceptance metrics",
            "",
            f"- Reactive-zone `R_s = ||s_tcr - s_ref|| / ||s_iem - s_ref||`: `{acceptance_metrics['R_s']:.6g}`.",
            f"- Reactive-zone `R_zvar = ||zvar_tcr - zvar_ref|| / ||zvar_iem - zvar_ref||`: `{acceptance_metrics['R_zvar']:.6g}`.",
            f"- Acceptance rule: {acceptance_metrics['rule']}.",
            f"- Acceptance verdict: `{verdict}`.",
            f"- Conclusion scope: {conclusion_scope}",
            "",
            "## 鍥剧粍",
            "",
        ]
    )
    for name, fig_path in figure_paths.items():
        lines.append(f"- `{name}`: `{fig_path}`")
    lines.extend(
        [
            "",
            "## 浣跨敤闄愬埗",
            "",
            "鑻ュ弬鑰冩暟鎹爣绛句笉鏄?`DNS_reference`锛屾湰鎶ュ憡鍙兘鐢ㄤ簬妫€鏌ュ昂搴﹁瘖鏂€佹护娉㈠昂搴﹂€夋嫨鍜屽浘缁勭敓鎴愭祦绋嬶紝涓嶈兘浣滀负璁烘枃涓殑TCR/IEM鏈€缁堣宸粨璁恒€?,
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_scale_constrained_prior(
    case_dir,
    output_dir,
    block_x=8,
    block_y=8,
    theta=0.8,
    eta=0.25,
    reference_label="pilot_LES_reference",
):
    """Run the full scale-constrained prior diagnostic workflow on an existing case."""

    fields, cfg, metadata = load_reconstructed_case(case_dir)
    diagnostics = compute_physical_scale_diagnostics(fields, cfg)
    recommendation = recommend_dns_and_les_scales(fields, cfg, diagnostics)
    comparison = compare_iem_tcr_blocks(
        fields, cfg, block_x=block_x, block_y=block_y, theta=theta, eta=eta
    )
    acceptance_metrics = compute_acceptance_metrics(
        comparison, reference_label=reference_label
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figure_paths = make_prior_figures(
        fields, cfg, diagnostics, recommendation, comparison, figures_dir
    )
    npz_path = output_dir / "scale_constrained_prior_data.npz"
    np.savez_compressed(
        npz_path,
        epsilon=diagnostics["epsilon"],
        eta_K=diagnostics["eta_K"],
        eta_B=diagnostics["eta_B"],
        chi_Z=diagnostics["chi_Z"],
        omega_Y=diagnostics["omega_Y"],
        active_mask=diagnostics["active_mask"],
        reaction_thickness_x=diagnostics["reaction_thickness_x"],
        x_les=comparison["x_les"],
        y_les=comparison["y_les"],
        s_ref=comparison["s_ref"],
        s_iem=comparison["s_iem"],
        s_tcr=comparison["s_tcr"],
        err_s_iem=comparison["err_s_iem"],
        err_s_tcr=comparison["err_s_tcr"],
        advantage_s=comparison["advantage_s"],
        zvar=comparison["zvar"],
        zvar_iem=comparison["zvar_iem"],
        zvar_tcr=comparison["zvar_tcr"],
        R_s=np.asarray(acceptance_metrics["R_s"]),
        R_zvar=np.asarray(acceptance_metrics["R_zvar"]),
        kappa=comparison["kappa"],
        kappa_status=comparison["kappa_status"],
    )
    metadata_path = output_dir / "scale_constrained_prior_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "source_case_dir": str(Path(case_dir)),
                "reference_label": reference_label,
                "block_x": int(block_x),
                "block_y": int(block_y),
                "theta": float(theta),
                "eta": float(eta),
                "case_metadata": metadata,
                "dns_recommendation": recommendation["dns"],
                "les_candidates": recommendation["les_candidates"],
                "kh_wavelength": recommendation["kh_wavelength"],
                "acceptance_metrics": acceptance_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    report_path = output_dir / "scale_constrained_prior_report.md"
    _write_report(
        report_path,
        cfg,
        diagnostics,
        recommendation,
        comparison,
        figure_paths,
        reference_label,
        acceptance_metrics,
    )
    return {
        "data": npz_path,
        "metadata": metadata_path,
        "report": report_path,
        "figures": figure_paths,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run physics-scale constrained TCR/IEM prior diagnostics."
    )
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--block-x", type=int, default=8)
    parser.add_argument("--block-y", type=int, default=8)
    parser.add_argument("--theta", type=float, default=0.8)
    parser.add_argument("--eta", type=float, default=0.25)
    parser.add_argument("--reference-label", default="pilot_LES_reference")
    args = parser.parse_args(argv)
    outputs = run_scale_constrained_prior(
        args.case_dir,
        args.output_dir,
        block_x=args.block_x,
        block_y=args.block_y,
        theta=args.theta,
        eta=args.eta,
        reference_label=args.reference_label,
    )
    for key, value in outputs.items():
        if key == "figures":
            for figure_name, path in value.items():
                print(f"{figure_name}: {path}")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
