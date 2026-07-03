"""PhySO-oriented regression workflow for unified MS-TCR corrections.

This module builds a regression dataset for multi-source consistent TCR
corrections.  The learned correction acts on one shared mixing-strength
variable, ``a = kappa ** (1/3)``, so all transported scalars keep the same
micro-mixing operator.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .tcr_cd_kappa_sensitivity import reaction_source_from_moments


FEATURE_NAMES = (
    "a_tcr",
    "R_dcdt0",
    "Da_c",
    "V_c",
    "V_Z",
    "rho_Zc",
    "Q_dcdt",
    "chi_c_star",
)
PHYSO_FEATURE_NAMES = ("a", "Rdc0", "Dac", "Vc", "VZ", "rZc", "Qdc", "chic")

DEFAULT_SCALES = ("block_30x30", "fraction_0p90", "fraction_0p95")
EPS = 1.0e-12


@dataclass(frozen=True)
class RegressionCandidate:
    """A fitted expression candidate used when PhySO is unavailable."""

    model_type: str
    name: str
    expression: str
    latex: str
    coefficients: tuple[float, ...]
    intercept: float
    feature_names: tuple[str, ...]
    train_rmse: float
    validation_rmse: float
    note: str


def _as_array(value) -> np.ndarray:
    return np.asarray(value, dtype=float)


def _safe_clip01(value) -> np.ndarray:
    return np.clip(np.nan_to_num(value, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def _safe_percentile(value, percentile: float, default: float = 1.0) -> float:
    arr = np.asarray(value, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(default)
    out = float(np.nanpercentile(np.abs(arr), percentile))
    return out if out > EPS else float(default)


def _finite_mask(*arrays) -> np.ndarray:
    mask = None
    for array in arrays:
        current = np.isfinite(np.asarray(array, dtype=float))
        mask = current if mask is None else mask & current
    return mask


def _field(fields: dict[str, np.ndarray], primary: str, fallback: str | None = None) -> np.ndarray:
    if primary in fields:
        return _as_array(fields[primary])
    if fallback is not None and fallback in fields:
        return _as_array(fields[fallback])
    raise KeyError(f"Missing required field: {primary}")


def _a_tcr_from_kappa(kappa: np.ndarray) -> np.ndarray:
    kappa_safe = np.nan_to_num(_as_array(kappa), nan=1.0, posinf=1.0, neginf=0.0)
    return np.cbrt(np.clip(kappa_safe, 0.0, 1.0))


def apply_multiplicative_ms_tcr(a_tcr: np.ndarray, correction: np.ndarray) -> np.ndarray:
    """Apply a multiplicative MS-TCR correction and enforce 0 <= a <= 1."""

    return np.clip(_as_array(a_tcr) * _as_array(correction), 0.0, 1.0)


def apply_additive_ms_tcr(a_tcr: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Apply an additive MS-TCR correction and enforce 0 <= a <= 1."""

    return np.clip(_as_array(a_tcr) + _as_array(delta), 0.0, 1.0)


def update_moments_with_unified_a(
    fields: dict[str, np.ndarray],
    *,
    theta: float,
    a_ms: np.ndarray,
) -> dict[str, np.ndarray]:
    """Update all second moments with one shared MS-TCR decay factor.

    The same factor is applied to the variances and covariance.  This preserves
    the scalar correlation structure and prevents introducing different
    micro-mixing rates for different scalars.
    """

    factor = np.exp(-float(theta) * np.clip(_as_array(a_ms), 0.0, 1.0))
    zvar = np.maximum(_field(fields, "esf0_zvar") * factor, 0.0)
    yvar = np.maximum(_field(fields, "esf0_yvar") * factor, 0.0)
    zycov = _field(fields, "esf0_zycov") * factor
    cov_bound = np.sqrt(np.maximum(zvar * yvar, 0.0))
    zycov = np.clip(zycov, -cov_bound, cov_bound)

    zbar = _field(fields, "les_zbar", "dns_zbar")
    ybar = _field(fields, "les_ybar", "dns_ybar")
    source = reaction_source_from_moments(zbar, ybar, zvar, yvar, zycov)
    return {
        "factor": factor,
        "zvar": zvar,
        "yvar": yvar,
        "zycov": zycov,
        "source": source,
    }


def _relative_l2(candidate: np.ndarray, baseline: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> float:
    candidate = _as_array(candidate)
    baseline = _as_array(baseline)
    reference = _as_array(reference)
    active = np.asarray(mask, dtype=bool) & _finite_mask(candidate, baseline, reference)
    if not np.any(active):
        return float("nan")
    numerator = float(np.sqrt(np.nanmean((candidate[active] - reference[active]) ** 2)))
    denominator = float(np.sqrt(np.nanmean((baseline[active] - reference[active]) ** 2)))
    return numerator / (denominator + EPS)


def compute_effect_metrics(fields: dict[str, np.ndarray], *, theta: float, a_ms: np.ndarray) -> dict[str, float]:
    """Evaluate a shared-a MS-TCR candidate after moment/source reconstruction."""

    updated = update_moments_with_unified_a(fields, theta=theta, a_ms=a_ms)
    mask = np.asarray(fields.get("reaction_mask", np.ones_like(_field(fields, "dns_zvar"), dtype=bool)), dtype=bool)
    metrics = {
        "R_zvar_vs_iem": _relative_l2(updated["zvar"], _field(fields, "iem_zvar"), _field(fields, "dns_zvar"), mask),
        "R_yvar_vs_iem": _relative_l2(updated["yvar"], _field(fields, "iem_yvar"), _field(fields, "dns_yvar"), mask),
        "R_source_vs_iem": _relative_l2(updated["source"], _field(fields, "iem_s"), _field(fields, "dns_sref"), mask),
        "R_zvar_vs_tcr": _relative_l2(updated["zvar"], _field(fields, "tcr_zvar"), _field(fields, "dns_zvar"), mask),
        "R_yvar_vs_tcr": _relative_l2(updated["yvar"], _field(fields, "tcr_yvar"), _field(fields, "dns_yvar"), mask),
        "R_source_vs_tcr": _relative_l2(updated["source"], _field(fields, "tcr_s"), _field(fields, "dns_sref"), mask),
    }
    active = mask & _finite_mask(updated["zvar"], updated["yvar"], updated["source"])
    if np.any(active):
        metrics.update({
            "rmse_zvar": float(np.sqrt(np.nanmean((updated["zvar"][active] - _field(fields, "dns_zvar")[active]) ** 2))),
            "rmse_yvar": float(np.sqrt(np.nanmean((updated["yvar"][active] - _field(fields, "dns_yvar")[active]) ** 2))),
            "rmse_source": float(np.sqrt(np.nanmean((updated["source"][active] - _field(fields, "dns_sref")[active]) ** 2))),
        })
    else:
        metrics.update({"rmse_zvar": float("nan"), "rmse_yvar": float("nan"), "rmse_source": float("nan")})
    return metrics


def _feature_dict_from_X(X: np.ndarray) -> dict[str, np.ndarray]:
    X = np.asarray(X, dtype=float)
    return {name: X[i] for i, name in enumerate(FEATURE_NAMES)}


def _eta_from_logit(raw_eta: float) -> float:
    # Keep eta away from singular endpoints.
    return 0.02 + 0.96 / (1.0 + math.exp(-float(raw_eta)))


def direct_kappa_formula_a(features: dict[str, np.ndarray], params: np.ndarray) -> np.ndarray:
    """Structure-preserving direct optimization of the original TCR root form.

    Parameters are ``[eta_logit, C0, C1, C2, C3]`` and the optimized ratio is
    built from progress-source features:

    ``R_hat = C0 + C1 R_dcdt0 + C2 Q_dcdt + C3 Da_c/(1+Da_c)``.

    The original small-root relation is then applied to obtain
    ``a = kappa ** (1/3)``.
    """

    params = np.asarray(params, dtype=float)
    if params.shape[0] != 5:
        raise ValueError("direct kappa formula expects five parameters")
    eta = _eta_from_logit(params[0])
    rdc = _as_array(features["R_dcdt0"])
    qdc = _as_array(features["Q_dcdt"])
    dac = _as_array(features["Da_c"])
    dac_sat = dac / (1.0 + np.maximum(dac, 0.0))
    ratio_hat = params[1] + params[2] * rdc + params[3] * qdc + params[4] * dac_sat
    ratio_max = 1.0 / (4.0 * eta * (1.0 - eta) + EPS)
    ratio_hat = np.clip(np.nan_to_num(ratio_hat, nan=0.0), 0.0, ratio_max)
    discriminant = np.maximum(1.0 - 4.0 * eta * (1.0 - eta) * ratio_hat, 0.0)
    if abs(1.0 - eta) < 1.0e-8:
        kappa = ratio_hat
    else:
        kappa = (1.0 - np.sqrt(discriminant)) / (2.0 * (1.0 - eta))
    return np.cbrt(np.clip(kappa, 0.0, 1.0))


def fit_direct_kappa_formula(
    dataset: dict[str, np.ndarray],
    *,
    maxiter: int = 120,
    seed: int = 0,
) -> dict[str, np.ndarray | float | str]:
    """Fit the direct root-form candidate against the oracle a-star target."""

    X = np.asarray(dataset["X"], dtype=float)
    y = np.asarray(dataset["a_star"], dtype=float)
    features = _feature_dict_from_X(X)
    valid = np.all(np.isfinite(X), axis=0) & np.isfinite(y)
    X_valid = X[:, valid]
    y_valid = y[valid]
    features_valid = _feature_dict_from_X(X_valid)
    eta0 = math.log((0.25 - 0.02) / (0.98 - 0.25))
    initial = np.array([eta0, 0.0, 1.0, 0.0, 0.0], dtype=float)

    def loss(params):
        pred = direct_kappa_formula_a(features_valid, params)
        return float(np.nanmean((pred - y_valid) ** 2) + 1.0e-4 * np.sum(np.asarray(params[1:]) ** 2))

    bounds = [(-6.0, 6.0), (-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)]
    try:
        from scipy.optimize import minimize

        result = minimize(
            loss,
            initial,
            method="Nelder-Mead",
            options={"maxiter": int(maxiter), "xatol": 1.0e-5, "fatol": 1.0e-7, "disp": False},
        )
        params = np.asarray(result.x, dtype=float)
        params = np.array([np.clip(params[i], bounds[i][0], bounds[i][1]) for i in range(5)])
        status = f"scipy_minimize_success={bool(result.success)}; message={result.message}"
    except Exception as exc:  # noqa: BLE001 - keep workflow usable without scipy.
        params = initial
        rng = np.random.default_rng(seed)
        best = loss(params)
        for _ in range(max(20, int(maxiter) * 5)):
            trial = np.array([rng.uniform(lo, hi) for lo, hi in bounds])
            current = loss(trial)
            if current < best:
                best = current
                params = trial
        status = f"random_search_fallback; reason={type(exc).__name__}: {exc}"

    pred = direct_kappa_formula_a(features_valid, params)
    return {
        "params": params,
        "eta": float(_eta_from_logit(params[0])),
        "train_rmse": float(np.sqrt(np.nanmean((pred - y_valid) ** 2))),
        "status": status,
        "expression": (
            "a = root_small(C0 + C1*R_dcdt0 + C2*Q_dcdt + "
            "C3*Da_c/(1+Da_c), eta)"
        ),
    }


def compute_oracle_a_star(
    fields: dict[str, np.ndarray],
    *,
    theta: float,
    n_grid: int = 501,
    w_regularization: float = 0.05,
) -> dict[str, np.ndarray]:
    """Compute a bounded oracle target for the shared MS-TCR strength.

    The oracle minimizes a combined target for mixture-fraction variance,
    progress-variable variance and reaction-rate consistency.  DNS quantities
    enter only here as supervised targets and are not used as model inputs.
    """

    n_grid = max(int(n_grid), 3)
    a_grid = np.linspace(0.0, 1.0, n_grid)
    z0 = _field(fields, "esf0_zvar")
    c0 = _field(fields, "esf0_yvar")
    cov0 = _field(fields, "esf0_zycov")
    dns_zvar = _field(fields, "dns_zvar")
    dns_cvar = _field(fields, "dns_yvar")
    dns_source = _field(fields, "dns_sref")
    zbar = _field(fields, "les_zbar", "dns_zbar")
    cbar = _field(fields, "les_ybar", "dns_ybar")
    a_tcr = _a_tcr_from_kappa(_field(fields, "kappa"))

    z_scale = _safe_percentile(dns_zvar, 95)
    c_scale = _safe_percentile(dns_cvar, 95)
    source_scale = _safe_percentile(dns_source, 95)
    reaction_strength = np.clip(np.abs(dns_source) / (source_scale + EPS), 0.0, 1.0)
    w_source = 0.25 + 1.75 * reaction_strength

    best_loss = np.full_like(dns_zvar, np.inf, dtype=float)
    best_a = np.zeros_like(dns_zvar, dtype=float)

    for a in a_grid:
        factor = math.exp(-float(theta) * float(a))
        zvar = np.maximum(z0 * factor, 0.0)
        cvar = np.maximum(c0 * factor, 0.0)
        cov = cov0 * factor
        bound = np.sqrt(np.maximum(zvar * cvar, 0.0))
        cov = np.clip(cov, -bound, bound)
        source = reaction_source_from_moments(zbar, cbar, zvar, cvar, cov)
        e_sigma = ((zvar - dns_zvar) / (z_scale + EPS)) ** 2
        e_sigma += ((cvar - dns_cvar) / (c_scale + EPS)) ** 2
        e_source = ((source - dns_source) / (source_scale + EPS)) ** 2
        loss = e_sigma + w_source * e_source + float(w_regularization) * (a - a_tcr) ** 2
        better = np.isfinite(loss) & (loss < best_loss)
        best_loss[better] = loss[better]
        best_a[better] = a

    valid = np.isfinite(best_loss)
    return {
        "a_star": np.clip(best_a, 0.0, 1.0),
        "objective_min": best_loss,
        "valid_oracle": valid,
        "w_source": w_source,
        "a_tcr": a_tcr,
    }


def _coordinate_vectors(fields: dict[str, np.ndarray], shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    if "x_les" in fields:
        x = _as_array(fields["x_les"])
        x_vec = x[0, :] if x.ndim == 2 else x
    else:
        x_vec = np.arange(shape[-1], dtype=float)
    if "y_les" in fields:
        y = _as_array(fields["y_les"])
        y_vec = y[:, 0] if y.ndim == 2 else y
    else:
        y_vec = np.arange(shape[0], dtype=float)
    if x_vec.size != shape[-1]:
        x_vec = np.arange(shape[-1], dtype=float)
    if y_vec.size != shape[0]:
        y_vec = np.arange(shape[0], dtype=float)
    return x_vec, y_vec


def _gradient_square(field: np.ndarray, fields: dict[str, np.ndarray]) -> np.ndarray:
    arr = _as_array(field)
    if arr.ndim != 2 or min(arr.shape) < 2:
        return np.zeros_like(arr)
    x_vec, y_vec = _coordinate_vectors(fields, arr.shape)
    try:
        dc_dy, dc_dx = np.gradient(arr, y_vec, x_vec, edge_order=1)
    except Exception:
        dc_dy, dc_dx = np.gradient(arr, edge_order=1)
    return dc_dx * dc_dx + dc_dy * dc_dy


def build_feature_table(
    fields: dict[str, np.ndarray],
    *,
    theta: float,
    a_star: np.ndarray,
    scale_label: str,
) -> dict[str, np.ndarray]:
    """Build the dimensionless PhySO input table for one LES scale."""

    zbar = _field(fields, "les_zbar", "dns_zbar")
    cbar = _field(fields, "les_ybar", "dns_ybar")
    zvar0 = _field(fields, "esf0_zvar")
    cvar0 = _field(fields, "esf0_yvar")
    zycov0 = _field(fields, "esf0_zycov")
    source_psr = _field(fields, "s_psr")
    kappa = _field(fields, "kappa")
    a_tcr = _a_tcr_from_kappa(kappa)
    source0 = reaction_source_from_moments(zbar, cbar, zvar0, cvar0, zycov0)

    z_capacity = np.maximum(zbar * (1.0 - zbar), 0.0)
    c_capacity = np.maximum(cbar * (1.0 - cbar), 0.0)
    rho_corr = zycov0 / (np.sqrt(np.maximum(zvar0 * cvar0, 0.0)) + EPS)
    gamma = _field(fields, "gamma_t") if "gamma_t" in fields else np.zeros_like(cbar)
    rho = _field(fields, "rho_bar") if "rho_bar" in fields else np.ones_like(cbar)
    chi_c = 2.0 * np.maximum(gamma / (rho + EPS), 0.0) * _gradient_square(cbar, fields)

    features = {
        "a_tcr": a_tcr,
        "R_dcdt0": source0 / (source_psr + EPS),
        "Da_c": float(theta) * np.abs(source0) / (c_capacity + EPS),
        "V_c": cvar0 / (c_capacity + EPS),
        "V_Z": zvar0 / (z_capacity + EPS),
        "rho_Zc": np.clip(rho_corr, -1.0, 1.0),
        "Q_dcdt": np.abs(source0 - source_psr) / (np.abs(source0) + np.abs(source_psr) + EPS),
        "chi_c_star": float(theta) * chi_c / (cvar0 + EPS),
    }

    feature_stack = np.vstack([np.ravel(np.nan_to_num(features[name], nan=0.0)) for name in FEATURE_NAMES])
    # Keep finite values bounded enough for symbolic regression without changing
    # their sign or relative ordering in the physically relevant range.
    feature_stack = np.clip(feature_stack, -1.0e6, 1.0e6)
    a_star_flat = np.ravel(np.clip(_as_array(a_star), 0.0, 1.0))
    a_tcr_flat = np.ravel(a_tcr)
    target_mult = a_star_flat / (a_tcr_flat + EPS)
    target_add = a_star_flat - a_tcr_flat
    target_mult = np.clip(np.nan_to_num(target_mult, nan=1.0, posinf=10.0, neginf=0.0), 0.0, 10.0)
    target_add = np.clip(np.nan_to_num(target_add, nan=0.0), -1.0, 1.0)

    base_valid = np.all(np.isfinite(feature_stack), axis=0)
    base_valid &= np.isfinite(a_star_flat) & np.isfinite(target_mult) & np.isfinite(target_add)
    if "reaction_mask" in fields:
        mask = np.ravel(np.asarray(fields["reaction_mask"], dtype=bool))
        if np.any(mask):
            base_valid &= mask

    return {
        "feature_names": np.array(FEATURE_NAMES),
        "X": feature_stack[:, base_valid],
        "target_mult": target_mult[base_valid],
        "target_add": target_add[base_valid],
        "a_star": a_star_flat[base_valid],
        "a_tcr": a_tcr_flat[base_valid],
        "source0": np.ravel(source0)[base_valid],
        "source_psr": np.ravel(source_psr)[base_valid],
        "scale": np.array([scale_label] * int(np.count_nonzero(base_valid))),
        "flat_index": np.flatnonzero(base_valid),
        "valid_mask_flat": base_valid,
    }


def _load_npz_fields(scale_dir: Path) -> dict[str, np.ndarray]:
    path = scale_dir / "esf_tpdf_prior_fields.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing prior field file: {path}")
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def _stack_tables(tables: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not tables:
        raise ValueError("No regression tables were built.")
    return {
        "feature_names": np.array(FEATURE_NAMES),
        "X": np.concatenate([table["X"] for table in tables], axis=1),
        "target_mult": np.concatenate([table["target_mult"] for table in tables]),
        "target_add": np.concatenate([table["target_add"] for table in tables]),
        "a_star": np.concatenate([table["a_star"] for table in tables]),
        "a_tcr": np.concatenate([table["a_tcr"] for table in tables]),
        "scale": np.concatenate([table["scale"] for table in tables]),
    }


def build_dataset(
    case_dir: Path,
    *,
    scales: Iterable[str] = DEFAULT_SCALES,
    theta: float = 2.0,
    n_grid: int = 501,
    w_regularization: float = 0.05,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Build the combined MS-TCR regression dataset."""

    tables: list[dict[str, np.ndarray]] = []
    scale_results: dict[str, dict[str, np.ndarray]] = {}
    for scale in scales:
        fields = _load_npz_fields(Path(case_dir) / scale)
        oracle = compute_oracle_a_star(
            fields,
            theta=theta,
            n_grid=n_grid,
            w_regularization=w_regularization,
        )
        table = build_feature_table(fields, theta=theta, a_star=oracle["a_star"], scale_label=scale)
        tables.append(table)
        scale_results[scale] = {
            "fields": fields,
            "oracle": oracle,
            "table": table,
        }
    return _stack_tables(tables), scale_results


def _split_train_validation(dataset: dict[str, np.ndarray], *, mode: str, holdout: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    n = dataset["X"].shape[1]
    indices = np.arange(n)
    scales = np.asarray(dataset["scale"])
    if mode == "scale_leave_one" and holdout is not None:
        val = scales == holdout
        train = ~val
    elif mode == "deterministic_20pct":
        val = indices % 5 == 0
        train = ~val
    else:
        val = indices % 5 == 0
        train = ~val
    if not np.any(train) or not np.any(val):
        val = indices % 5 == 0
        train = ~val
    return train, val


def _fit_linear_candidate(
    dataset: dict[str, np.ndarray],
    *,
    model_type: str,
    target_name: str,
    validation_mode: str = "deterministic_20pct",
    holdout: str | None = None,
) -> RegressionCandidate:
    """Fit a transparent fallback candidate when PhySO cannot run."""

    X = np.asarray(dataset["X"], dtype=float).T
    y = np.asarray(dataset[target_name], dtype=float)
    train, val = _split_train_validation(dataset, mode=validation_mode, holdout=holdout)
    mu = np.nanmean(X[train], axis=0)
    sigma = np.nanstd(X[train], axis=0) + EPS
    Xn = (X - mu) / sigma
    design = np.column_stack([np.ones(np.count_nonzero(train)), Xn[train]])
    coef, *_ = np.linalg.lstsq(design, y[train], rcond=None)
    pred_train = np.column_stack([np.ones(np.count_nonzero(train)), Xn[train]]) @ coef
    pred_val = np.column_stack([np.ones(np.count_nonzero(val)), Xn[val]]) @ coef
    train_rmse = float(np.sqrt(np.mean((pred_train - y[train]) ** 2)))
    val_rmse = float(np.sqrt(np.mean((pred_val - y[val]) ** 2)))
    terms = []
    latex_terms = []
    for name, c, m, s in zip(FEATURE_NAMES, coef[1:], mu, sigma):
        if abs(c) > 1.0e-10:
            terms.append(f"({c:.6g})*(({name}-{m:.6g})/{s:.6g})")
            latex_terms.append(rf"{c:.3g}\frac{{{name}-{m:.3g}}}{{{s:.3g}}}")
    expression = f"{coef[0]:.6g}" + (" + " + " + ".join(terms) if terms else "")
    latex = f"{coef[0]:.3g}" + ("+" + "+".join(latex_terms) if latex_terms else "")
    return RegressionCandidate(
        model_type=model_type,
        name=f"fallback_linear_{validation_mode}",
        expression=expression,
        latex=latex,
        coefficients=tuple(float(x) for x in coef[1:]),
        intercept=float(coef[0]),
        feature_names=FEATURE_NAMES,
        train_rmse=train_rmse,
        validation_rmse=val_rmse,
        note="Fallback linear regression; not a PhySO symbolic-regression result.",
    )


def _a_from_model_output(model_type: str, a_tcr: np.ndarray, output: np.ndarray) -> np.ndarray:
    if model_type == "multiplicative":
        return apply_multiplicative_ms_tcr(a_tcr, output)
    if model_type == "additive":
        return apply_additive_ms_tcr(a_tcr, output)
    if model_type == "direct_root":
        return np.clip(_as_array(output), 0.0, 1.0)
    raise ValueError(f"Unknown model_type: {model_type}")


def _evaluate_a_prediction(a_pred: np.ndarray, a_star: np.ndarray) -> dict[str, float]:
    a_pred = np.asarray(a_pred, dtype=float)
    a_star = np.asarray(a_star, dtype=float)
    valid = _finite_mask(a_pred, a_star)
    if not np.any(valid):
        return {"a_rmse": float("nan"), "a_mae": float("nan"), "a_bias": float("nan")}
    return {
        "a_rmse": float(np.sqrt(np.nanmean((a_pred[valid] - a_star[valid]) ** 2))),
        "a_mae": float(np.nanmean(np.abs(a_pred[valid] - a_star[valid]))),
        "a_bias": float(np.nanmean(a_pred[valid] - a_star[valid])),
    }


def _evaluate_prediction_on_scales(
    scale_results: dict[str, dict[str, np.ndarray]],
    dataset: dict[str, np.ndarray],
    *,
    theta: float,
    model_name: str,
    a_pred: np.ndarray,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    a_pred = np.asarray(a_pred, dtype=float)
    scales = np.asarray(dataset["scale"])
    for scale, result in scale_results.items():
        fields = result["fields"]
        table = result["table"]
        scale_mask = scales == scale
        pred_scale = a_pred[scale_mask]
        a_field = np.array(result["oracle"]["a_tcr"], copy=True)
        flat = a_field.ravel()
        n_assign = min(pred_scale.size, table["flat_index"].size)
        flat[table["flat_index"][:n_assign]] = pred_scale[:n_assign]
        a_field = flat.reshape(a_field.shape)
        metrics = compute_effect_metrics(fields, theta=theta, a_ms=a_field)
        target_metrics = _evaluate_a_prediction(pred_scale[:n_assign], table["a_star"][:n_assign])
        rows.append({
            "model": model_name,
            "scale": scale,
            **target_metrics,
            **metrics,
        })
    return rows


def _baseline_effect_rows(
    scale_results: dict[str, dict[str, np.ndarray]],
    *,
    theta: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for scale, result in scale_results.items():
        fields = result["fields"]
        for model_name, a_field in [
            ("IEM", np.ones_like(result["oracle"]["a_tcr"])),
            ("TCR", result["oracle"]["a_tcr"]),
            ("Oracle", result["oracle"]["a_star"]),
        ]:
            rows.append({
                "model": model_name,
                "scale": scale,
                "a_rmse": np.nan if model_name != "Oracle" else 0.0,
                "a_mae": np.nan if model_name != "Oracle" else 0.0,
                "a_bias": np.nan if model_name != "Oracle" else 0.0,
                **compute_effect_metrics(fields, theta=theta, a_ms=a_field),
            })
    return rows


def _write_effect_metrics(rows: list[dict[str, object]], output_dir: Path) -> None:
    path = output_dir / "candidate_effect_metrics.csv"
    if not rows:
        return
    fieldnames = [
        "model",
        "scale",
        "a_rmse",
        "a_mae",
        "a_bias",
        "R_zvar_vs_iem",
        "R_yvar_vs_iem",
        "R_source_vs_iem",
        "R_zvar_vs_tcr",
        "R_yvar_vs_tcr",
        "R_source_vs_tcr",
        "rmse_zvar",
        "rmse_yvar",
        "rmse_source",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def check_physo_environment(physo_path: Path | None) -> dict[str, object]:
    """Try importing PhySO in an isolated sys.path scope and record the result."""

    info: dict[str, object] = {
        "attempted": physo_path is not None,
        "physo_path": str(physo_path) if physo_path is not None else None,
        "available": False,
        "numpy_version": np.__version__,
    }
    if physo_path is None:
        info["reason"] = "No PhySO source path was provided."
        return info
    if not Path(physo_path).exists():
        info["reason"] = "Provided PhySO source path does not exist."
        return info
    original = list(sys.path)
    try:
        sys.path.insert(0, str(physo_path))
        physo = importlib.import_module("physo")
        info["available"] = True
        info["module_file"] = getattr(physo, "__file__", None)
    except Exception as exc:  # noqa: BLE001 - environment diagnostics should catch all import failures.
        info["reason"] = f"{type(exc).__name__}: {exc}"
        info["traceback"] = traceback.format_exc(limit=6)
    finally:
        sys.path[:] = original
    return info


def run_physo_symbolic_regression(
    dataset: dict[str, np.ndarray],
    *,
    model_type: str,
    target_name: str,
    output_dir: Path,
    physo_path: Path,
    epochs: int = 20,
    max_samples: int = 2000,
    seed: int = 0,
) -> dict[str, object]:
    """Run a PhySO SR task when an isolated compatible environment is available."""

    status: dict[str, object] = {
        "model_type": model_type,
        "target_name": target_name,
        "attempted": True,
        "success": False,
        "epochs": int(epochs),
        "max_samples": int(max_samples),
        "physo_path": str(physo_path),
    }
    original_path = list(sys.path)
    try:
        sys.path.insert(0, str(physo_path))
        import torch  # type: ignore
        import physo  # type: ignore
        import physo.learn.monitoring as monitoring  # type: ignore

        np.random.seed(seed)
        torch.manual_seed(seed)
        X_all = np.asarray(dataset["X"], dtype=float)
        y_all = np.asarray(dataset[target_name], dtype=float)
        finite = np.all(np.isfinite(X_all), axis=0) & np.isfinite(y_all)
        X = X_all[:, finite]
        y = y_all[finite]
        if X.shape[1] > max_samples:
            rng = np.random.default_rng(seed)
            selected = np.sort(rng.choice(X.shape[1], size=max_samples, replace=False))
            X = X[:, selected]
            y = y[selected]

        log_path = output_dir / f"physo_{model_type}.log"
        curve_path = output_dir / f"physo_{model_type}_curves.png"
        run_logger = lambda: monitoring.RunLogger(save_path=str(log_path), do_save=True)
        run_visualiser = lambda: monitoring.RunVisualiser(
            epoch_refresh_rate=1,
            save_path=str(curve_path),
            do_show=False,
            do_prints=True,
            do_save=True,
        )
        expression, _logs = physo.SR(
            X,
            y,
            X_names=list(PHYSO_FEATURE_NAMES),
            X_units=[[0, 0, 0] for _ in FEATURE_NAMES],
            y_name="G" if model_type == "multiplicative" else "Delta_a",
            y_units=[0, 0, 0],
            fixed_consts=[1.0],
            fixed_consts_units=[[0, 0, 0]],
            free_consts_names=["C1", "C2", "C3"],
            free_consts_units=[[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            op_names=["add", "sub", "mul", "div", "inv", "n2", "sqrt", "log", "exp"],
            get_run_logger=run_logger,
            get_run_visualiser=run_visualiser,
            run_config=physo.config.config0.config0,
            parallel_mode=False,
            epochs=int(epochs),
        )
        status.update({
            "success": True,
            "n_samples": int(X.shape[1]),
            "expression_pretty": _safe_expression_string(expression, "get_infix_pretty"),
            "expression_latex": _safe_expression_string(expression, "get_infix_latex"),
            "log_path": str(log_path),
            "curve_path": str(curve_path),
        })
        X_eval = torch.tensor(X_all[:, finite], dtype=torch.float64)
        raw_pred = expression.execute(X_eval).detach().cpu().numpy()
        raw_pred = np.asarray(raw_pred, dtype=float)
        a_tcr_eval = np.asarray(dataset["a_tcr"], dtype=float)[finite]
        a_star_eval = np.asarray(dataset["a_star"], dtype=float)[finite]
        a_pred = _a_from_model_output(model_type, a_tcr_eval, raw_pred)
        pred_metrics = _evaluate_a_prediction(a_pred, a_star_eval)
        target_rmse = float(np.sqrt(np.nanmean((raw_pred - y_all[finite]) ** 2)))
        status.update({
            "target_rmse": target_rmse,
            **pred_metrics,
        })
        pred_path = output_dir / f"physo_{model_type}_predictions.npz"
        np.savez_compressed(
            pred_path,
            finite_mask=finite,
            raw_pred=raw_pred,
            a_pred=a_pred,
            a_star=a_star_eval,
            a_tcr=a_tcr_eval,
        )
        status["prediction_path"] = str(pred_path)
    except Exception as exc:  # noqa: BLE001 - record SR failures as diagnostics.
        status.update({
            "success": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=12),
        })
    finally:
        sys.path[:] = original_path
    (output_dir / f"physo_{model_type}_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return status


def _safe_expression_string(expression, method_name: str) -> str:
    try:
        method = getattr(expression, method_name)
        return str(method())
    except Exception as exc:  # noqa: BLE001
        return f"<unavailable: {type(exc).__name__}: {exc}>"


def _write_dataset_npz(dataset: dict[str, np.ndarray], output_dir: Path) -> None:
    np.savez_compressed(
        output_dir / "ms_tcr_physo_dataset.npz",
        X=dataset["X"],
        feature_names=np.array(FEATURE_NAMES),
        target_mult=dataset["target_mult"],
        target_add=dataset["target_add"],
        a_star=dataset["a_star"],
        a_tcr=dataset["a_tcr"],
        scale=dataset["scale"],
    )


def _write_dataset_csv(dataset: dict[str, np.ndarray], output_dir: Path) -> None:
    path = output_dir / "ms_tcr_physo_dataset.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([*FEATURE_NAMES, "target_mult", "target_add", "a_star", "a_tcr", "scale"])
        x = dataset["X"].T
        for i in range(x.shape[0]):
            writer.writerow([
                *[f"{value:.12g}" for value in x[i]],
                f"{dataset['target_mult'][i]:.12g}",
                f"{dataset['target_add'][i]:.12g}",
                f"{dataset['a_star'][i]:.12g}",
                f"{dataset['a_tcr'][i]:.12g}",
                str(dataset["scale"][i]),
            ])


def _write_candidate_table(candidates: list[RegressionCandidate], output_dir: Path) -> None:
    path = output_dir / "pareto_expressions.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model_type",
                "name",
                "expression",
                "latex",
                "train_rmse",
                "validation_rmse",
                "note",
            ],
        )
        writer.writeheader()
        for candidate in candidates:
            writer.writerow({
                "model_type": candidate.model_type,
                "name": candidate.name,
                "expression": candidate.expression,
                "latex": candidate.latex,
                "train_rmse": candidate.train_rmse,
                "validation_rmse": candidate.validation_rmse,
                "note": candidate.note,
            })


def _append_physo_status_rows(output_dir: Path, statuses: list[dict[str, object]]) -> None:
    if not statuses:
        return
    path = output_dir / "pareto_expressions.csv"
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model_type",
                "name",
                "expression",
                "latex",
                "train_rmse",
                "validation_rmse",
                "note",
            ],
        )
        if not exists:
            writer.writeheader()
        for status in statuses:
            if status.get("success"):
                note = "PhySO symbolic-regression result; validate before using in the thesis."
                expression = str(status.get("expression_pretty", ""))
                latex = str(status.get("expression_latex", ""))
            else:
                note = f"PhySO run unavailable: {status.get('reason', 'unknown')}"
                expression = ""
                latex = ""
            writer.writerow({
                "model_type": status.get("model_type"),
                "name": "physo_SR",
                "expression": expression,
                "latex": latex,
                "train_rmse": "",
                "validation_rmse": "",
                "note": note,
            })


def _write_scale_oracle_outputs(scale_results: dict[str, dict[str, np.ndarray]], output_dir: Path) -> None:
    for scale, result in scale_results.items():
        scale_dir = output_dir / scale
        scale_dir.mkdir(parents=True, exist_ok=True)
        oracle = result["oracle"]
        np.savez_compressed(
            scale_dir / "ms_tcr_oracle_fields.npz",
            a_star=oracle["a_star"],
            a_tcr=oracle["a_tcr"],
            objective_min=oracle["objective_min"],
            w_source=oracle["w_source"],
            valid_oracle=oracle["valid_oracle"],
        )


def _plot_outputs(dataset: dict[str, np.ndarray], scale_results: dict[str, dict[str, np.ndarray]], output_dir: Path) -> list[str]:
    figure_paths: list[str] = []
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return figure_paths

    for target_name, label in [("target_mult", r"$G^\star$"), ("target_add", r"$\Delta a^\star$")]:
        fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=180)
        ax.scatter(dataset["a_tcr"], dataset[target_name], s=4, alpha=0.35, linewidths=0)
        ax.set_xlabel(r"$a_{\mathrm{TCR}}$")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        path = output_dir / f"target_{target_name}_scatter.png"
        fig.savefig(path)
        plt.close(fig)
        figure_paths.append(str(path))

    for scale, result in scale_results.items():
        oracle = result["oracle"]
        fields = result["fields"]
        fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.0), dpi=180, constrained_layout=True)
        for ax, data, title in [
            (axes[0], oracle["a_tcr"], r"$a_{\mathrm{TCR}}$"),
            (axes[1], oracle["a_star"], r"$a^\star$"),
            (axes[2], oracle["a_star"] - oracle["a_tcr"], r"$a^\star-a_{\mathrm{TCR}}$"),
        ]:
            image = ax.imshow(data, origin="lower", aspect="auto", cmap="viridis")
            ax.set_title(title)
            ax.set_xlabel("LES cell index")
            ax.set_ylabel("LES cell index")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
        path = output_dir / f"{scale}_oracle_a_fields.png"
        fig.savefig(path)
        plt.close(fig)
        figure_paths.append(str(path))

        updated = update_moments_with_unified_a(fields, theta=2.0, a_ms=oracle["a_star"])
        fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.0), dpi=180, constrained_layout=True)
        for ax, data, ref, title in [
            (axes[0], updated["zvar"], fields["dns_zvar"], r"$Z''^2$ oracle"),
            (axes[1], updated["yvar"], fields["dns_yvar"], r"$c''^2$ oracle"),
            (axes[2], updated["source"], fields["dns_sref"], r"$\widetilde{\dot c}$ oracle"),
        ]:
            denom = _safe_percentile(ref, 95)
            image = ax.imshow((data - ref) / (denom + EPS), origin="lower", aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
            ax.set_title(title)
            ax.set_xlabel("LES cell index")
            ax.set_ylabel("LES cell index")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
        path = output_dir / f"{scale}_oracle_normalized_errors.png"
        fig.savefig(path)
        plt.close(fig)
        figure_paths.append(str(path))
    return figure_paths


def _summary_statistics(dataset: dict[str, np.ndarray], scale_results: dict[str, dict[str, np.ndarray]]) -> dict[str, object]:
    stats: dict[str, object] = {
        "n_samples": int(dataset["X"].shape[1]),
        "n_features": int(dataset["X"].shape[0]),
        "feature_names": list(FEATURE_NAMES),
        "target_mult_median": float(np.nanmedian(dataset["target_mult"])),
        "target_add_median": float(np.nanmedian(dataset["target_add"])),
        "a_star_median": float(np.nanmedian(dataset["a_star"])),
        "a_tcr_median": float(np.nanmedian(dataset["a_tcr"])),
        "scales": {},
    }
    for scale, result in scale_results.items():
        oracle = result["oracle"]
        valid = np.asarray(oracle["valid_oracle"], dtype=bool)
        stats["scales"][scale] = {
            "valid_points": int(np.count_nonzero(valid)),
            "a_star_median": float(np.nanmedian(oracle["a_star"][valid])) if np.any(valid) else None,
            "a_tcr_median": float(np.nanmedian(oracle["a_tcr"][valid])) if np.any(valid) else None,
            "mean_abs_delta_a": float(np.nanmean(np.abs((oracle["a_star"] - oracle["a_tcr"])[valid]))) if np.any(valid) else None,
        }
    return stats


def _write_report(
    *,
    output_dir: Path,
    case_dir: Path,
    stats: dict[str, object],
    physo_info: dict[str, object],
    candidates: list[RegressionCandidate],
    figure_paths: list[str],
    physo_statuses: list[dict[str, object]] | None = None,
    direct_fit: dict[str, object] | None = None,
    effect_rows: list[dict[str, object]] | None = None,
) -> None:
    lines = [
        "# MS-TCR PhySO Regression Dataset Report",
        "",
        "## Purpose",
        "",
        "This workflow constructs a supervised symbolic-regression dataset for a multi-source consistent TCR correction. The correction acts on one shared mixing-strength variable \\(a_{\\mathrm{MS}}=\\kappa_{\\mathrm{MS}}^{1/3}\\). It does not assign different mixing coefficients to different scalars.",
        "",
        "## Input",
        "",
        f"- Case directory: `{case_dir}`",
        f"- Samples: `{stats['n_samples']}`",
        f"- Features: `{', '.join(stats['feature_names'])}`",
        "",
        "DNS-filtered quantities are used only to construct the supervised oracle target and to evaluate errors. They are not included in the PhySO input feature vector.",
        "",
        "## Oracle Target",
        "",
        "The oracle target \\(a^\\star\\) minimizes a bounded one-dimensional objective combining variance consistency, progress-variable source consistency and a weak regularization toward the original TCR value. This target provides the regression labels for both correction routes.",
        "",
        "## Target Statistics",
        "",
        f"- median \\(a_{{\\mathrm{{TCR}}}}\\): `{stats['a_tcr_median']:.6g}`",
        f"- median \\(a^\\star\\): `{stats['a_star_median']:.6g}`",
        f"- median multiplicative target \\(G^\\star\\): `{stats['target_mult_median']:.6g}`",
        f"- median additive target \\(\\Delta a^\\star\\): `{stats['target_add_median']:.6g}`",
        "",
        "## Scale Summary",
        "",
    ]
    for scale, scale_stats in stats["scales"].items():
        lines.extend([
            f"### {scale}",
            "",
            f"- valid oracle points: `{scale_stats['valid_points']}`",
            f"- median \\(a^\\star\\): `{scale_stats['a_star_median']}`",
            f"- median \\(a_{{\\mathrm{{TCR}}}}\\): `{scale_stats['a_tcr_median']}`",
            f"- mean absolute correction: `{scale_stats['mean_abs_delta_a']}`",
            "",
        ])
    lines.extend([
        "## PhySO Environment",
        "",
        f"- attempted: `{physo_info.get('attempted')}`",
        f"- available: `{physo_info.get('available')}`",
        f"- numpy version: `{physo_info.get('numpy_version')}`",
        f"- PhySO path: `{physo_info.get('physo_path')}`",
    ])
    if not physo_info.get("available"):
        lines.append(f"- reason: `{physo_info.get('reason')}`")
    if physo_statuses:
        lines.extend(["", "### PhySO Runs", ""])
        for status in physo_statuses:
            lines.append(
                f"- `{status.get('model_type')}`: success `{status.get('success')}`, "
                f"epochs `{status.get('epochs', '')}`, samples `{status.get('n_samples', '')}`"
            )
            if status.get("success"):
                lines.append(f"  - latex: `{status.get('expression_latex')}`")
            else:
                lines.append(f"  - reason: `{status.get('reason')}`")
    lines.extend([
        "",
        "## Candidate Expressions",
        "",
        "The table `pareto_expressions.csv` stores available candidate expressions. If PhySO is unavailable, fallback linear expressions are reported only as implementation diagnostics and must not be described as symbolic-regression results.",
        "",
    ])
    for candidate in candidates:
        lines.extend([
            f"- `{candidate.model_type}` / `{candidate.name}`: validation RMSE `{candidate.validation_rmse:.6g}`",
            f"  - expression: `{candidate.expression}`",
            f"  - note: {candidate.note}",
        ])
    if direct_fit:
        params = direct_fit.get("params")
        lines.extend([
            "- `direct_root` / `structure_preserving_optimized`: "
            f"training RMSE `{direct_fit.get('train_rmse')}`",
            f"  - expression: `{direct_fit.get('expression')}`",
            f"  - eta: `{direct_fit.get('eta')}`",
            f"  - params: `{params}`",
            "  - note: Original TCR small-root relation retained; only the progress-source ratio expression and eta are optimized.",
        ])
    if effect_rows:
        summaries = _summarize_effect_rows(effect_rows)
        lines.extend([
            "",
            "## Candidate Effects",
            "",
            "`R_*_vs_iem < 1` means the candidate is closer to DNS than IEM for that quantity. `R_*_vs_tcr < 1` means it is closer to DNS than the original TCR.",
            "",
            "### Mean Performance",
            "",
            "| model | mean R_Zvar/TCR | mean R_source/TCR | mean R_cvar/TCR | recommendation note |",
            "|---|---:|---:|---:|---|",
        ])
        for model, summary in summaries.items():
            note = _recommendation_note(model, summary)
            lines.append(
                f"| {model} | {_fmt(summary.get('R_zvar_vs_tcr'))} | "
                f"{_fmt(summary.get('R_source_vs_tcr'))} | "
                f"{_fmt(summary.get('R_yvar_vs_tcr'))} | {note} |"
            )
        lines.extend([
            "",
            "### Per-Scale Performance",
            "",
            "| model | scale | a_RMSE | R_Zvar/IEM | R_cvar/IEM | R_source/IEM | R_Zvar/TCR | R_source/TCR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in effect_rows:
            lines.append(
                f"| {row.get('model')} | {row.get('scale')} | "
                f"{_fmt(row.get('a_rmse'))} | "
                f"{_fmt(row.get('R_zvar_vs_iem'))} | "
                f"{_fmt(row.get('R_yvar_vs_iem'))} | "
                f"{_fmt(row.get('R_source_vs_iem'))} | "
                f"{_fmt(row.get('R_zvar_vs_tcr'))} | "
                f"{_fmt(row.get('R_source_vs_tcr'))} |"
            )
    if figure_paths:
        lines.extend(["", "## Figures", ""])
        for path in figure_paths:
            lines.append(f"- `{path}`")
    lines.extend([
        "",
        "## Constraint Check",
        "",
        "- All scalar variances and covariance are updated using the same \\(a_{\\mathrm{MS}}\\).",
        "- The resulting \\(a_{\\mathrm{MS}}\\) is clipped to \\(0\\le a_{\\mathrm{MS}}\\le 1\\).",
        "- The covariance is bounded by the Cauchy-Schwarz limit after the unified update.",
        "- DNS reference fields are excluded from the feature names.",
    ])
    (output_dir / "MS_TCR_PhySO_regression_report.md").write_text("\n".join(lines), encoding="utf-8")


def _fmt(value) -> str:
    try:
        value = float(value)
    except Exception:
        return ""
    if not np.isfinite(value):
        return ""
    return f"{value:.4g}"


def _summarize_effect_rows(rows: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for model in sorted({str(row.get("model")) for row in rows}):
        model_rows = [row for row in rows if str(row.get("model")) == model]
        summary[model] = {}
        for key in ("R_zvar_vs_tcr", "R_yvar_vs_tcr", "R_source_vs_tcr", "R_zvar_vs_iem", "R_source_vs_iem", "a_rmse"):
            values = []
            for row in model_rows:
                try:
                    value = float(row.get(key))
                except Exception:
                    continue
                if np.isfinite(value):
                    values.append(value)
            summary[model][key] = float(np.nanmean(values)) if values else float("nan")
    return summary


def _recommendation_note(model: str, summary: dict[str, float]) -> str:
    if model in {"IEM", "TCR", "Oracle"}:
        return "baseline"
    z_better = summary.get("R_zvar_vs_tcr", np.nan) < 1.0
    s_better = summary.get("R_source_vs_tcr", np.nan) < 1.0
    c_better = summary.get("R_yvar_vs_tcr", np.nan) < 1.0
    if z_better and s_better and c_better:
        return "best-supported candidate"
    if z_better and s_better:
        return "recommended; c-variance should be checked"
    if z_better or s_better:
        return "partial improvement only"
    return "not recommended over original TCR"


def run_workflow(args: argparse.Namespace) -> None:
    case_dir = Path(args.case_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scales = tuple(item.strip() for item in args.scales.split(",") if item.strip())
    dataset, scale_results = build_dataset(
        case_dir,
        scales=scales,
        theta=args.theta,
        n_grid=args.oracle_grid,
        w_regularization=args.w_regularization,
    )
    _write_dataset_npz(dataset, output_dir)
    _write_dataset_csv(dataset, output_dir)
    _write_scale_oracle_outputs(scale_results, output_dir)

    physo_path = Path(args.physo_path) if args.physo_path else None
    physo_info = check_physo_environment(physo_path)
    (output_dir / "physo_environment_status.json").write_text(
        json.dumps(physo_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    candidates = [
        _fit_linear_candidate(dataset, model_type="multiplicative", target_name="target_mult"),
        _fit_linear_candidate(dataset, model_type="additive", target_name="target_add"),
    ]
    _write_candidate_table(candidates, output_dir)
    physo_statuses: list[dict[str, object]] = []
    if args.run_physo:
        if physo_path is None:
            physo_statuses.append({
                "model_type": "multiplicative",
                "target_name": "target_mult",
                "attempted": False,
                "success": False,
                "reason": "No PhySO path provided.",
            })
            physo_statuses.append({
                "model_type": "additive",
                "target_name": "target_add",
                "attempted": False,
                "success": False,
                "reason": "No PhySO path provided.",
            })
        elif not physo_info.get("available", False):
            for model_type, target_name in [
                ("multiplicative", "target_mult"),
                ("additive", "target_add"),
            ]:
                status = {
                    "model_type": model_type,
                    "target_name": target_name,
                    "attempted": False,
                    "success": False,
                    "reason": physo_info.get("reason", "PhySO environment unavailable."),
                }
                (output_dir / f"physo_{model_type}_status.json").write_text(
                    json.dumps(status, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                physo_statuses.append(status)
        else:
            physo_statuses.append(
                run_physo_symbolic_regression(
                    dataset,
                    model_type="multiplicative",
                    target_name="target_mult",
                    output_dir=output_dir,
                    physo_path=physo_path,
                    epochs=args.physo_epochs,
                    max_samples=args.physo_max_samples,
                    seed=args.seed,
                )
            )
            physo_statuses.append(
                run_physo_symbolic_regression(
                    dataset,
                    model_type="additive",
                    target_name="target_add",
                    output_dir=output_dir,
                    physo_path=physo_path,
                    epochs=args.physo_epochs,
                    max_samples=args.physo_max_samples,
                    seed=args.seed,
                )
            )
        _append_physo_status_rows(output_dir, physo_statuses)

    direct_fit = fit_direct_kappa_formula(dataset, maxiter=args.direct_maxiter, seed=args.seed)
    direct_features = _feature_dict_from_X(dataset["X"])
    direct_a = direct_kappa_formula_a(direct_features, np.asarray(direct_fit["params"], dtype=float))
    direct_pred_path = output_dir / "direct_root_optimized_predictions.npz"
    np.savez_compressed(
        direct_pred_path,
        a_pred=direct_a,
        a_star=dataset["a_star"],
        a_tcr=dataset["a_tcr"],
        params=np.asarray(direct_fit["params"], dtype=float),
    )
    direct_fit_out = {
        key: (value.tolist() if isinstance(value, np.ndarray) else value)
        for key, value in direct_fit.items()
    }
    direct_fit_out["prediction_path"] = str(direct_pred_path)
    (output_dir / "direct_root_optimized_status.json").write_text(
        json.dumps(direct_fit_out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    effect_rows = _baseline_effect_rows(scale_results, theta=args.theta)
    effect_rows.extend(
        _evaluate_prediction_on_scales(
            scale_results,
            dataset,
            theta=args.theta,
            model_name="DirectRootOptimized",
            a_pred=direct_a,
        )
    )
    for status in physo_statuses:
        if status.get("success") and status.get("prediction_path"):
            with np.load(status["prediction_path"]) as pred_data:
                finite = pred_data["finite_mask"].astype(bool)
                full_a = np.full(dataset["a_star"].shape, np.nan, dtype=float)
                full_a[finite] = pred_data["a_pred"]
            effect_rows.extend(
                _evaluate_prediction_on_scales(
                    scale_results,
                    dataset,
                    theta=args.theta,
                    model_name=f"PhySO_{status.get('model_type')}",
                    a_pred=full_a,
                )
            )
    _write_effect_metrics(effect_rows, output_dir)
    figure_paths = [] if args.no_plots else _plot_outputs(dataset, scale_results, output_dir)
    stats = _summary_statistics(dataset, scale_results)
    stats["direct_root"] = direct_fit_out
    (output_dir / "ms_tcr_physo_summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_report(
        output_dir=output_dir,
        case_dir=case_dir,
        stats=stats,
        physo_info=physo_info,
        candidates=candidates,
        figure_paths=figure_paths,
        physo_statuses=physo_statuses,
        direct_fit=direct_fit_out,
        effect_rows=effect_rows,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-dir",
        default="mom_shear_layer_validation/outputs/dns_4096x720_t0100_esf_tpdf_prior_gradient_floor_theta2p0",
        help="Directory containing ESF-TPDF prior scale subdirectories.",
    )
    parser.add_argument(
        "--output-dir",
        default="mom_shear_layer_validation/outputs/ms_tcr_physo_t0100",
        help="Output directory for dataset, diagnostics and report.",
    )
    parser.add_argument(
        "--scales",
        default=",".join(DEFAULT_SCALES),
        help="Comma-separated scale subdirectory names.",
    )
    parser.add_argument("--theta", type=float, default=2.0)
    parser.add_argument("--oracle-grid", type=int, default=501)
    parser.add_argument("--w-regularization", type=float, default=0.05)
    parser.add_argument("--physo-path", default=r"D:\99.PhySO\PhySO-main")
    parser.add_argument("--run-physo", action="store_true", help="Run PhySO SR if the isolated environment is available.")
    parser.add_argument("--physo-epochs", type=int, default=20)
    parser.add_argument("--physo-max-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--direct-maxiter", type=int, default=120)
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_workflow(args)


if __name__ == "__main__":
    main()
