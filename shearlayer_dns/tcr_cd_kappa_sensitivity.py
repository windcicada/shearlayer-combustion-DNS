"""Local C_D and kappa-target sensitivity diagnostics for ESF-TPDF priors."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .tcr_cd_diagnostics import (
    classify_variance_points,
    compute_variance_error_band,
    compute_variance_kappa_target,
)


LAMBDA_GRID = (0.25, 0.40, 0.55, 0.70, 0.85, 1.00, 1.15, 1.30, 1.60, 2.00)
ROUTE_OPTIONS = (
    "global_or_regional_CD_retuning",
    "kappa_root_optimization",
    "multi_source_TCR_required",
    "initial_PDF_issue",
    "no_single_dominant_issue",
)
K_REACT_DEFAULT = 0.1
Z_ST_DEFAULT = 0.5


def compute_omega_kappa_target(dns_source, initial_source, psr_source, theta, *, eps=1.0e-12):
    """Infer the reaction-rate calibrated kappa target from DNS and ESF sources."""

    dns, initial, psr = np.broadcast_arrays(
        np.asarray(dns_source, dtype=float),
        np.asarray(initial_source, dtype=float),
        np.asarray(psr_source, dtype=float),
    )
    theta = float(theta)
    lower = float(np.exp(-theta))
    denom = initial - psr
    f_omega = np.full_like(dns, np.nan, dtype=float)
    status = np.full(dns.shape, "ill_conditioned_source", dtype=object)

    finite = np.isfinite(dns) & np.isfinite(initial) & np.isfinite(psr)
    conditioned = finite & (np.abs(denom) > float(eps))
    f_omega[conditioned] = (dns[conditioned] - psr[conditioned]) / denom[conditioned]

    tol = 1.0e-10
    valid = conditioned & (f_omega >= lower - tol) & (f_omega <= 1.0 + tol)
    too_weak = conditioned & (f_omega > 1.0 + tol)
    too_strong = conditioned & (f_omega < lower - tol)

    kappa_omega = np.full_like(dns, np.nan, dtype=float)
    clipped_f = np.clip(f_omega[valid], lower, 1.0)
    kappa_omega[valid] = (-np.log(clipped_f) / theta) ** 3
    kappa_omega[valid] = np.clip(kappa_omega[valid], 0.0, 1.0)

    status[valid] = "valid"
    status[too_weak] = "requires_weaker_than_initial"
    status[too_strong] = "requires_stronger_than_iem"
    invalid = ~valid
    return {
        "f_omega": f_omega,
        "kappa_omega": kappa_omega,
        "status": status,
        "omega_kappa_invalid": invalid,
        "valid_omega_kappa": valid,
        "lower_factor": lower,
    }


def recompute_tcr_with_lambda(variance, *, theta, kappa, lambda_c):
    """Apply TCR variance decay with an equivalent C_D correction ratio."""

    variance, kappa, lambda_c = np.broadcast_arrays(
        np.asarray(variance, dtype=float),
        np.asarray(kappa, dtype=float),
        np.asarray(lambda_c, dtype=float),
    )
    kappa_safe = np.nan_to_num(kappa, nan=1.0)
    factor = np.exp(-float(theta) * lambda_c * np.cbrt(kappa_safe))
    return variance * factor


def apply_oracle_local_cd(fields, *, theta, lambda_c, mask):
    """Attach an oracle-local C_D diagnostic field without changing raw TCR outputs."""

    out = dict(fields)
    raw = np.asarray(fields["tcr_zvar"], dtype=float)
    candidate = recompute_tcr_with_lambda(
        fields["esf0_zvar"], theta=theta, kappa=fields["kappa"], lambda_c=lambda_c
    )
    mask = np.asarray(mask, dtype=bool)
    oracle = raw.copy()
    oracle[mask] = candidate[mask]
    out["oracle_local_cd_zvar"] = oracle
    out["oracle_local_cd_lambda"] = float(lambda_c)
    out["oracle_local_cd_note"] = (
        "diagnostic only; raw tcr_zvar and tcr_s remain unchanged"
    )
    return out


def reaction_source_from_moments(
    zbar,
    ybar,
    zvar,
    yvar,
    zycov,
    *,
    k_react=K_REACT_DEFAULT,
    z_st=Z_ST_DEFAULT,
):
    """Evaluate the MOM_TPDF quadratic source from first and second moments."""

    zbar = np.asarray(zbar, dtype=float)
    ybar = np.asarray(ybar, dtype=float)
    z2 = zbar * zbar + np.asarray(zvar, dtype=float)
    y2 = ybar * ybar + np.asarray(yvar, dtype=float)
    zy = zbar * ybar + np.asarray(zycov, dtype=float)
    source = float(k_react) * (
        (zbar - z2) / (float(z_st) * (1.0 - float(z_st)))
        - zy / float(z_st)
        - (ybar - zy) / (1.0 - float(z_st))
        + y2
    )
    return np.maximum(source, 0.0)


def _load_npz(scale_dir):
    path = Path(scale_dir) / "esf_tpdf_prior_fields.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing ESF-TPDF prior fields: {path}")
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def _load_summary(scale_dir):
    path = Path(scale_dir) / "summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _finite_mask(*arrays):
    mask = None
    for array in arrays:
        current = np.isfinite(np.asarray(array, dtype=float))
        mask = current if mask is None else mask & current
    return mask


def _safe_percentile(values, percentile):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    return float(np.nanpercentile(arr, percentile))


def _safe_median(values, mask=None):
    arr = np.asarray(values, dtype=float)
    valid = np.isfinite(arr)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    if not np.any(valid):
        return np.nan
    return float(np.nanmedian(arr[valid]))


def _safe_fraction(mask, base):
    base = np.asarray(base, dtype=bool)
    denom = int(np.count_nonzero(base))
    if denom == 0:
        return 0.0
    return float(np.count_nonzero(np.asarray(mask, dtype=bool) & base) / denom)


def _rmse(predicted, reference, mask):
    predicted = np.asarray(predicted, dtype=float)
    reference = np.asarray(reference, dtype=float)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(predicted) & np.isfinite(reference)
    if not np.any(mask):
        return np.nan
    return float(np.sqrt(np.nanmean((predicted[mask] - reference[mask]) ** 2)))


def _source_from_fields(fields, prefix):
    return reaction_source_from_moments(
        fields["dns_zbar"],
        fields["dns_ybar"],
        fields[f"{prefix}_zvar"],
        fields[f"{prefix}_yvar"],
        fields[f"{prefix}_zycov"],
    )


def _mixed_fields_for_lambda(fields, theta, lambda_c, zone_mask=None):
    shape = fields["dns_zvar"].shape
    lambda_field = np.ones(shape, dtype=float)
    if zone_mask is None:
        lambda_field[...] = float(lambda_c)
    else:
        lambda_field[np.asarray(zone_mask, dtype=bool)] = float(lambda_c)
    zvar = recompute_tcr_with_lambda(
        fields["esf0_zvar"], theta=theta, kappa=fields["kappa"], lambda_c=lambda_field
    )
    yvar = recompute_tcr_with_lambda(
        fields["esf0_yvar"], theta=theta, kappa=fields["kappa"], lambda_c=lambda_field
    )
    zycov = recompute_tcr_with_lambda(
        fields["esf0_zycov"], theta=theta, kappa=fields["kappa"], lambda_c=lambda_field
    )
    source = reaction_source_from_moments(
        fields["dns_zbar"], fields["dns_ybar"], zvar, yvar, zycov
    )
    return {"zvar": zvar, "yvar": yvar, "zycov": zycov, "source": source}


def _classification(fields):
    band = compute_variance_error_band(fields["dns_zvar"])
    return classify_variance_points(
        fields["dns_zvar"],
        fields["esf0_zvar"],
        fields["iem_zvar"],
        fields["tcr_zvar"],
        fields["kappa"],
        band=band,
    )


def _zone_masks(fields, classification):
    finite = _finite_mask(fields["dns_zvar"], fields["esf0_zvar"], fields["kappa"])
    reaction = np.asarray(fields.get("reaction_mask", finite), dtype=bool) & finite
    high_threshold = _safe_percentile(fields["esf0_zvar"][reaction], 75)
    return {
        "all": finite,
        "reaction_mask": reaction,
        "high_esf0_zvar": reaction & (fields["esf0_zvar"] >= high_threshold),
        "low_kappa": reaction & np.isfinite(fields["kappa"]) & (fields["kappa"] <= 0.25),
        "high_kappa": reaction & np.isfinite(fields["kappa"]) & (fields["kappa"] >= 0.75),
        "oracle_local_cd": classification["masks"]["tcr_overmixed_iem_like"] & finite,
    }


def scan_cd_sensitivity(fields, theta, classification, lambda_grid=LAMBDA_GRID):
    zones = _zone_masks(fields, classification)
    reaction = zones["reaction_mask"]
    baseline_z = _rmse(fields["tcr_zvar"], fields["dns_zvar"], reaction)
    baseline_s = _rmse(fields["tcr_s"], fields["dns_sref"], reaction)
    rows = []
    for mode, zone_names in [
        ("global", ("all",)),
        ("regional", ("reaction_mask", "high_esf0_zvar", "low_kappa", "high_kappa")),
        ("oracle_local_cd", ("oracle_local_cd",)),
    ]:
        for zone_name in zone_names:
            zone = zones[zone_name]
            for lambda_c in lambda_grid:
                mixed = _mixed_fields_for_lambda(
                    fields,
                    theta,
                    lambda_c,
                    None if mode == "global" else zone,
                )
                z_rmse = _rmse(mixed["zvar"], fields["dns_zvar"], reaction)
                s_rmse = _rmse(mixed["source"], fields["dns_sref"], reaction)
                z_ratio = z_rmse / baseline_z if np.isfinite(baseline_z) and baseline_z > 0 else np.nan
                s_ratio = s_rmse / baseline_s if np.isfinite(baseline_s) and baseline_s > 0 else np.nan
                objective = np.nanmean([z_ratio, s_ratio])
                rows.append(
                    {
                        "mode": mode,
                        "zone": zone_name,
                        "lambda_c": float(lambda_c),
                        "zone_fraction": _safe_fraction(zone, reaction),
                        "zvar_rmse_reaction": z_rmse,
                        "source_rmse_reaction": s_rmse,
                        "zvar_error_ratio": z_ratio,
                        "source_error_ratio": s_ratio,
                        "objective_ratio": float(objective) if np.isfinite(objective) else np.nan,
                    }
                )
    return rows


def compute_kappa_targets(fields, theta):
    band = compute_variance_error_band(fields["dns_zvar"])
    sigma = compute_variance_kappa_target(fields["esf0_zvar"], fields["dns_zvar"], theta, band=band)
    source_esf0 = reaction_source_from_moments(
        fields["dns_zbar"],
        fields["dns_ybar"],
        fields["esf0_zvar"],
        fields["esf0_yvar"],
        fields["esf0_zycov"],
    )
    omega = compute_omega_kappa_target(fields["dns_sref"], source_esf0, fields["s_psr"], theta)
    kappa = np.asarray(fields["kappa"], dtype=float)
    a_current = np.cbrt(np.where(np.isfinite(kappa), np.clip(kappa, 0.0, 1.0), np.nan))
    a_sigma = np.cbrt(np.where(np.isfinite(sigma["kappa_sigma"]), np.clip(sigma["kappa_sigma"], 0.0, 1.0), np.nan))
    a_omega = np.cbrt(np.where(np.isfinite(omega["kappa_omega"]), np.clip(omega["kappa_omega"], 0.0, 1.0), np.nan))
    valid_pair = np.isfinite(a_sigma) & np.isfinite(a_omega)
    opposite = valid_pair & ((a_sigma - a_current) * (a_omega - a_current) < 0.0)
    target_gap = np.abs(a_sigma - a_omega)
    conflict = valid_pair & ((target_gap > 0.25) | opposite)
    return {
        "source_esf0": source_esf0,
        "kappa_sigma": sigma["kappa_sigma"],
        "variance_kappa_invalid": sigma["variance_kappa_invalid"],
        "kappa_omega": omega["kappa_omega"],
        "f_omega": omega["f_omega"],
        "omega_status": omega["status"],
        "omega_kappa_invalid": omega["omega_kappa_invalid"],
        "a_current": a_current,
        "a_sigma": a_sigma,
        "a_omega": a_omega,
        "target_gap": target_gap,
        "opposite_target_direction": opposite,
        "target_conflict": conflict,
    }


def _flatten_kappa_rows(scale, fields, targets, classification):
    shape = fields["dns_zvar"].shape
    y_index, x_index = np.indices(shape)
    x = fields.get("x_les", x_index)
    y = fields.get("y_les", y_index)
    rows = []
    for idx in np.ndindex(shape):
        rows.append(
            {
                "scale": scale,
                "j": int(idx[0]),
                "i": int(idx[1]),
                "x": float(x[idx]),
                "y": float(y[idx]),
                "class": str(classification["labels"][idx]),
                "dns_zvar": float(fields["dns_zvar"][idx]),
                "esf0_zvar": float(fields["esf0_zvar"][idx]),
                "kappa": float(fields["kappa"][idx]),
                "kappa_sigma": float(targets["kappa_sigma"][idx]),
                "kappa_omega": float(targets["kappa_omega"][idx]),
                "a_current": float(targets["a_current"][idx]),
                "a_sigma": float(targets["a_sigma"][idx]),
                "a_omega": float(targets["a_omega"][idx]),
                "target_gap": float(targets["target_gap"][idx]),
                "omega_status": str(targets["omega_status"][idx]),
                "variance_kappa_invalid": bool(targets["variance_kappa_invalid"][idx]),
                "omega_kappa_invalid": bool(targets["omega_kappa_invalid"][idx]),
                "opposite_target_direction": bool(targets["opposite_target_direction"][idx]),
                "target_conflict": bool(targets["target_conflict"][idx]),
                "reaction_mask": bool(fields.get("reaction_mask", np.zeros(shape, dtype=bool))[idx]),
                "dns_sref": float(fields["dns_sref"][idx]),
                "source_esf0": float(targets["source_esf0"][idx]),
                "s_psr": float(fields["s_psr"][idx]),
                "f_omega": float(targets["f_omega"][idx]),
            }
        )
    return rows


def _summarize_targets(fields, targets, classification, cd_rows):
    finite = _finite_mask(fields["dns_zvar"])
    reaction = np.asarray(fields.get("reaction_mask", finite), dtype=bool) & finite
    valid_pair = np.isfinite(targets["a_sigma"]) & np.isfinite(targets["a_omega"]) & reaction
    median_gap = _safe_median(targets["target_gap"], valid_pair)
    opposite_fraction = _safe_fraction(targets["opposite_target_direction"], valid_pair)
    conflict_fraction = _safe_fraction(targets["target_conflict"], valid_pair)
    initial_issue_fraction = _safe_fraction(classification["masks"]["initial_pdf_issue"], finite)
    omega_invalid_fraction = _safe_fraction(targets["omega_kappa_invalid"], reaction)
    variance_invalid_fraction = _safe_fraction(targets["variance_kappa_invalid"], reaction)
    overmixed_fraction = _safe_fraction(classification["masks"]["tcr_overmixed_iem_like"], finite)

    valid_cd = [row for row in cd_rows if np.isfinite(row["objective_ratio"])]
    best = min(valid_cd, key=lambda row: row["objective_ratio"]) if valid_cd else None
    best_ratio = best["objective_ratio"] if best else np.nan
    conflict_by_rule = (
        np.isfinite(median_gap)
        and median_gap > 0.25
        and opposite_fraction > 0.30
    )
    if initial_issue_fraction > 0.20:
        route = "initial_PDF_issue"
    elif conflict_by_rule:
        route = "multi_source_TCR_required"
    elif best is not None and best_ratio < 0.90:
        route = "global_or_regional_CD_retuning"
    elif omega_invalid_fraction > 0.35 or variance_invalid_fraction > 0.35:
        route = "kappa_root_optimization"
    elif overmixed_fraction > 0.05:
        route = "kappa_root_optimization"
    else:
        route = "no_single_dominant_issue"

    return {
        "median_abs_a_sigma_minus_a_omega": median_gap,
        "opposite_target_direction_fraction": opposite_fraction,
        "target_conflict_fraction": conflict_fraction,
        "initial_pdf_issue_fraction": initial_issue_fraction,
        "omega_kappa_invalid_fraction": omega_invalid_fraction,
        "variance_kappa_invalid_fraction": variance_invalid_fraction,
        "tcr_overmixed_iem_like_fraction": overmixed_fraction,
        "best_cd_scan": best,
        "route": route,
        "conflict_by_rule": bool(conflict_by_rule),
    }


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _format_float(value):
    if value is None or not np.isfinite(value):
        return "nan"
    return f"{float(value):.4g}"


def _plot_scale(output_dir, scale, fields, targets, cd_rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    x = fields.get("x_les")
    y = fields.get("y_les")
    extent = None
    if x is not None and y is not None:
        extent = [float(np.nanmin(x)), float(np.nanmax(x)), float(np.nanmin(y)), float(np.nanmax(y))]

    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    for key, label, color in [
        ("global", "global", "#1f77b4"),
        ("regional", "regional", "#ff7f0e"),
        ("oracle_local_cd", "oracle_local_cd", "#2ca02c"),
    ]:
        rows = [row for row in cd_rows if row["mode"] == key]
        if key == "regional":
            rows = [row for row in rows if row["zone"] == "reaction_mask"]
        if key == "oracle_local_cd":
            rows = [row for row in rows if row["zone"] == "oracle_local_cd"]
        rows = sorted(rows, key=lambda item: item["lambda_c"])
        if rows:
            ax.plot(
                [row["lambda_c"] for row in rows],
                [row["objective_ratio"] for row in rows],
                marker="o",
                label=label,
                color=color,
            )
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel(r"$\lambda_C$")
    ax.set_ylabel("objective ratio")
    ax.set_title(f"{scale}: C_D sensitivity")
    ax.legend()
    fig.savefig(output_dir / "cd_lambda_scan.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    for zone in ["reaction_mask", "high_esf0_zvar", "low_kappa", "high_kappa"]:
        rows = [row for row in cd_rows if row["mode"] == "regional" and row["zone"] == zone]
        rows = sorted(rows, key=lambda item: item["lambda_c"])
        if rows:
            ax.plot([row["lambda_c"] for row in rows], [row["objective_ratio"] for row in rows], marker="o", label=zone)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel(r"$\lambda_C$")
    ax.set_ylabel("objective ratio")
    ax.set_title(f"{scale}: regional C_D sensitivity")
    ax.legend(fontsize=8)
    fig.savefig(output_dir / "cd_regional_scan.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), constrained_layout=True)
    for ax, data, title in [
        (axes[0], fields["kappa"], r"current $\kappa$"),
        (axes[1], targets["kappa_sigma"], r"$\kappa_\sigma$"),
        (axes[2], targets["kappa_omega"], r"$\kappa_\omega$"),
    ]:
        img = ax.imshow(data, origin="lower", aspect="auto", extent=extent, cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(img, ax=ax)
    fig.savefig(output_dir / "kappa_target_maps.png", dpi=220)
    plt.close(fig)

    valid = np.isfinite(targets["a_sigma"]) & np.isfinite(targets["a_omega"])
    fig, ax = plt.subplots(figsize=(5.0, 4.5), constrained_layout=True)
    if np.any(valid):
        sc = ax.scatter(
            targets["a_sigma"][valid],
            targets["a_omega"][valid],
            c=targets["a_current"][valid],
            s=14,
            alpha=0.7,
            cmap="viridis",
        )
        fig.colorbar(sc, ax=ax, label=r"current $\kappa^{1/3}$")
    ax.plot([0.0, 1.0], [0.0, 1.0], "k--", linewidth=1.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"$\kappa_\sigma^{1/3}$")
    ax.set_ylabel(r"$\kappa_\omega^{1/3}$")
    ax.set_title(f"{scale}: target-kappa consistency")
    fig.savefig(output_dir / "kappa_sigma_omega_scatter.png", dpi=220)
    plt.close(fig)

    conflict_code = np.zeros_like(fields["dns_zvar"], dtype=float)
    conflict_code[targets["opposite_target_direction"]] = 1.0
    conflict_code[targets["target_conflict"]] = 2.0
    fig, ax = plt.subplots(figsize=(10, 3.2), constrained_layout=True)
    img = ax.imshow(conflict_code, origin="lower", aspect="auto", extent=extent, cmap="magma", vmin=0.0, vmax=2.0)
    ax.set_title(f"{scale}: kappa-target conflict classes")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    cbar = fig.colorbar(img, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["none", "opposite", "conflict"])
    fig.savefig(output_dir / "kappa_target_conflict_map.png", dpi=220)
    plt.close(fig)

    best = min(
        [row for row in cd_rows if np.isfinite(row["objective_ratio"])],
        key=lambda row: row["objective_ratio"],
    )
    zone_masks = _zone_masks(fields, _classification(fields))
    zone = None if best["mode"] == "global" else zone_masks[best["zone"]]
    mixed = _mixed_fields_for_lambda(fields, float(fields.get("theta", best.get("theta", 2.0))) if np.ndim(fields.get("theta", 2.0)) == 0 else 2.0, best["lambda_c"], zone)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), constrained_layout=True)
    img0 = axes[0].imshow(fields["tcr_zvar"] - fields["dns_zvar"], origin="lower", aspect="auto", extent=extent, cmap="coolwarm")
    axes[0].set_title("baseline TCR variance error")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(img0, ax=axes[0])
    img1 = axes[1].imshow(mixed["zvar"] - fields["dns_zvar"], origin="lower", aspect="auto", extent=extent, cmap="coolwarm")
    axes[1].set_title(f"best lambda error: {best['mode']} {best['zone']} {best['lambda_c']}")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    fig.colorbar(img1, ax=axes[1])
    fig.savefig(output_dir / "lambda_error_maps.png", dpi=220)
    plt.close(fig)


def analyze_scale(scale_dir, output_dir, lambda_grid=LAMBDA_GRID):
    scale_dir = Path(scale_dir)
    scale = scale_dir.name
    fields = _load_npz(scale_dir)
    summary = _load_summary(scale_dir)
    theta = float(summary.get("theta", 2.0))
    fields["theta"] = np.array(theta)

    classification = _classification(fields)
    cd_rows = scan_cd_sensitivity(fields, theta, classification, lambda_grid=lambda_grid)
    targets = compute_kappa_targets(fields, theta)
    point_rows = _flatten_kappa_rows(scale, fields, targets, classification)
    stats = _summarize_targets(fields, targets, classification, cd_rows)
    stats.update(
        {
            "scale": scale,
            "theta": theta,
            "lambda_grid": [float(item) for item in lambda_grid],
            "shape": [int(fields["dns_zvar"].shape[0]), int(fields["dns_zvar"].shape[1])],
        }
    )

    scale_output = Path(output_dir) / scale
    scale_output.mkdir(parents=True, exist_ok=True)
    _write_csv(scale_output / "cd_scan_summary.csv", cd_rows)
    _write_csv(scale_output / "kappa_target_points.csv", point_rows)
    (scale_output / "kappa_target_summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _plot_scale(scale_output, scale, fields, targets, cd_rows)
    return cd_rows, point_rows, stats


def write_report(path, summaries):
    lines = [
        "# 灞€閮?鍒嗗尯C_D鏁忔劅鎬т笌kappa鐩爣涓€鑷存€ц瘖鏂姤鍛?,
        "",
        "鏈姤鍛婂彧鐢ㄤ簬纭畾鍚庣画浼樺寲璺嚎銆傝瘖鏂鍙栧凡鏈塃SF-TPDF鍏堥獙缁撴灉锛屼笉淇敼DNS鍙傝€冦€両EM缁撴灉鎴栧師濮婽CR缁撴灉銆傝繖閲岀殑C_D浠ョ瓑鏁堟贩鍚堝己搴︽瘮渚?\\(\\lambda_C=\\theta_{\\mathrm{eff}}/\\theta\\) 琛ㄧず銆?,
        "",
        "| LES灏哄害 | 璺嚎缁撹 | 鐩爣鍐茬獊姣斾緥 | 鍙嶅悜鐩爣姣斾緥 | 涓綅鐩爣宸?| omega鏃犳晥姣斾緥 | 鏂瑰樊kappa鏃犳晥姣斾緥 | 鏈€浼楥_D鎵弿 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in summaries:
        best = item.get("best_cd_scan") or {}
        best_text = (
            f"{best.get('mode')}:{best.get('zone')}, "
            f"lambda={_format_float(best.get('lambda_c'))}, "
            f"J={_format_float(best.get('objective_ratio'))}"
        )
        lines.append(
            f"| {item['scale']} | {item['route']} | "
            f"{_format_float(item.get('target_conflict_fraction'))} | "
            f"{_format_float(item.get('opposite_target_direction_fraction'))} | "
            f"{_format_float(item.get('median_abs_a_sigma_minus_a_omega'))} | "
            f"{_format_float(item.get('omega_kappa_invalid_fraction'))} | "
            f"{_format_float(item.get('variance_kappa_invalid_fraction'))} | "
            f"{best_text} |"
        )

    lines.extend(
        [
            "",
            "## 璇婃柇瑙ｉ噴",
            "",
            "1. 鑻ユ渶浼?\\(\\lambda_C\\) 鎵弿鏄捐憲闄嶄綆璇樊锛屼笖 \\(\\kappa_\\sigma\\) 涓?\\(\\kappa_\\omega\\) 涓嶅啿绐侊紝鍚庣画浼樺厛鍋氬眬閮ㄦ垨鍒嗗尯C_D淇銆?,
            "2. 鑻?\\(\\kappa_\\sigma^{1/3}\\) 涓?\\(\\kappa_\\omega^{1/3}\\) 鐨勪腑浣嶅樊杈冨ぇ锛屽苟涓斾簩鑰呯浉瀵瑰綋鍓?\\(\\kappa^{1/3}\\) 鐨勪慨姝ｆ柟鍚戠粡甯哥浉鍙嶏紝璇存槑鍗曚竴 \\(\\kappa\\) 闅句互鍚屾椂婊¤冻鏂瑰樊鍜屽弽搴旂巼鐩爣锛屽簲杞悜澶氭簮椤逛竴鑷存€CR銆?,
            "3. `omega_kappa_invalid` 琛ㄧず鍙嶅簲鐜囩洰鏍囦笉鍦ㄥ綋鍓峊CR琛板噺妯″瀷鍙揪鍒扮殑鑼冨洿鍐呫€傝闂涓嶈兘閫氳繃绠€鍗曡皟灏忔垨璋冨ぇC_D瀹屽叏瑙ｅ喅銆?,
            "4. `oracle_local_cd` 鍙〃绀哄凡鐭ヨ繃娣峰悎鍖哄煙鏃剁殑涓婇檺璇婃柇锛屼笉鏄彲鐩存帴鐢ㄤ簬棰勬祴鐨勬ā鍨嬨€?,
            "",
            "## 杈撳嚭鏂囦欢",
            "",
            "姣忎釜灏哄害鐩綍鍖呭惈 `cd_scan_summary.csv`銆乣kappa_target_points.csv`銆乣kappa_target_summary.json`銆丆_D鎵弿鍥俱€佸垎鍖烘壂鎻忓浘銆乲appa鐩爣浜戝浘銆乲appa鐩爣鏁ｇ偣鍥俱€佺洰鏍囧啿绐佷簯鍥惧拰鏈€浼榣ambda璇樊瀵规瘮鍥俱€?,
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_sensitivity(
    case_dir,
    output_dir,
    *,
    scales=("block_30x30", "fraction_0p90", "fraction_0p95"),
    lambda_grid=LAMBDA_GRID,
):
    case_dir = Path(case_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_cd_rows = []
    all_point_rows = []
    summaries = []
    for scale in scales:
        cd_rows, point_rows, stats = analyze_scale(
            case_dir / scale,
            output_dir,
            lambda_grid=lambda_grid,
        )
        all_cd_rows.extend({"scale": scale, **row} for row in cd_rows)
        all_point_rows.extend(point_rows)
        summaries.append(stats)
    _write_csv(output_dir / "cd_scan_summary_all_scales.csv", all_cd_rows)
    _write_csv(output_dir / "kappa_target_points_all_scales.csv", all_point_rows)
    (output_dir / "kappa_target_summary_all_scales.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(output_dir / "C_D_kappa_sensitivity_report.md", summaries)
    return {"summaries": summaries, "output_dir": str(output_dir)}


def _parse_scales(text):
    return tuple(item.strip() for item in str(text).split(",") if item.strip())


def _parse_lambda_grid(text):
    return tuple(float(item.strip()) for item in str(text).split(",") if item.strip())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run local C_D and kappa-target sensitivity diagnostics.")
    parser.add_argument(
        "--case-dir",
        default="mom_shear_layer_validation/outputs/dns_4096x720_t0100_esf_tpdf_prior_gradient_floor_theta2p0",
    )
    parser.add_argument(
        "--output-dir",
        default="mom_shear_layer_validation/outputs/tcr_cd_kappa_sensitivity_t0100",
    )
    parser.add_argument("--scales", default="block_30x30,fraction_0p90,fraction_0p95")
    parser.add_argument(
        "--lambda-grid",
        default="0.25,0.40,0.55,0.70,0.85,1.00,1.15,1.30,1.60,2.00",
    )
    args = parser.parse_args(argv)
    return run_sensitivity(
        args.case_dir,
        args.output_dir,
        scales=_parse_scales(args.scales),
        lambda_grid=_parse_lambda_grid(args.lambda_grid),
    )


if __name__ == "__main__":
    main()
