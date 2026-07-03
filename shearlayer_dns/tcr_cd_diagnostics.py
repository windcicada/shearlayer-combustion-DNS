"""C_D and TCR optimization diagnostics for ESF-TPDF prior results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


CLASS_LABELS = (
    "within_band",
    "tcr_advantage",
    "tcr_overmixed_iem_like",
    "tcr_undermixed",
    "kappa_degenerate",
    "initial_pdf_issue",
)
CLASS_TO_CODE = {name: index for index, name in enumerate(CLASS_LABELS)}


def compute_variance_error_band(
    dns_variance,
    *,
    relative=0.10,
    p95_fraction=0.02,
    floor=1.0e-12,
):
    """Return the allowed variance error band for each LES sample."""

    dns = np.asarray(dns_variance, dtype=float)
    finite = np.isfinite(dns)
    p95 = float(np.nanpercentile(np.abs(dns[finite]), 95)) if np.any(finite) else 0.0
    return np.maximum.reduce(
        [
            float(relative) * np.abs(dns),
            np.full_like(dns, float(p95_fraction) * p95, dtype=float),
            np.full_like(dns, float(floor), dtype=float),
        ]
    )


def _broadcast(*arrays):
    return np.broadcast_arrays(*[np.asarray(item, dtype=float) for item in arrays])


def classify_variance_points(
    dns_variance,
    initial_variance,
    iem_variance,
    tcr_variance,
    kappa,
    *,
    band=None,
    large_error_threshold=0.30,
    iem_like_fraction=0.75,
    advantage_fraction=0.75,
    kappa_degenerate_threshold=0.95,
):
    """Classify TCR variance errors without treating small deviations as overmixing."""

    dns, esf0, iem, tcr, kappa = _broadcast(
        dns_variance, initial_variance, iem_variance, tcr_variance, kappa
    )
    if band is None:
        band = compute_variance_error_band(dns)
    else:
        band = np.broadcast_to(np.asarray(band, dtype=float), dns.shape)

    err_iem = np.abs(iem - dns)
    err_tcr = np.abs(tcr - dns)
    denom = np.abs(dns) + band
    norm_tcr = np.divide(err_tcr, denom, out=np.zeros_like(err_tcr), where=denom > 0.0)

    finite = np.isfinite(dns) & np.isfinite(esf0) & np.isfinite(iem) & np.isfinite(tcr)
    within = finite & (err_tcr <= band)
    overmixed = (
        finite
        & (tcr < dns - band)
        & (norm_tcr > float(large_error_threshold))
        & (err_tcr >= float(iem_like_fraction) * err_iem)
    )
    advantage = finite & ~within & ~overmixed & (
        err_tcr < float(advantage_fraction) * err_iem
    )
    initial_issue = finite & ~within & ~overmixed & ~advantage & (esf0 < dns - band)
    kappa_degenerate = (
        finite
        & ~within
        & ~overmixed
        & ~advantage
        & ~initial_issue
        & np.isfinite(kappa)
        & (kappa >= float(kappa_degenerate_threshold))
        & (err_tcr >= float(iem_like_fraction) * err_iem)
    )
    undermixed = finite & ~within & ~overmixed & ~advantage & ~initial_issue & (
        tcr > dns + band
    )

    labels = np.full(dns.shape, "within_band", dtype=object)
    labels[advantage] = "tcr_advantage"
    labels[undermixed] = "tcr_undermixed"
    labels[kappa_degenerate] = "kappa_degenerate"
    labels[initial_issue] = "initial_pdf_issue"
    labels[overmixed] = "tcr_overmixed_iem_like"
    labels[within] = "within_band"
    codes = np.vectorize(CLASS_TO_CODE.get)(labels).astype(np.int16)

    masks = {
        "within_band": within,
        "tcr_advantage": labels == "tcr_advantage",
        "tcr_overmixed_iem_like": overmixed,
        "tcr_undermixed": labels == "tcr_undermixed",
        "kappa_degenerate": labels == "kappa_degenerate",
        "initial_pdf_issue": labels == "initial_pdf_issue",
    }
    return {
        "labels": labels,
        "codes": codes,
        "masks": masks,
        "error_band": band,
        "err_iem": err_iem,
        "err_tcr": err_tcr,
        "normalized_tcr_error": norm_tcr,
    }


def invert_optimal_theta(initial_variance, dns_variance, kappa, theta_current, *, band=None):
    """Invert the IEM/TCR variance decay target into optimal theta estimates."""

    esf0, dns, kappa = _broadcast(initial_variance, dns_variance, kappa)
    if band is None:
        band = compute_variance_error_band(dns)
    else:
        band = np.broadcast_to(np.asarray(band, dtype=float), dns.shape)

    valid = np.isfinite(esf0) & np.isfinite(dns) & np.isfinite(kappa)
    valid &= (dns > 0.0) & (esf0 > dns + band) & (kappa > 0.0)
    theta_iem = np.full_like(dns, np.nan, dtype=float)
    theta_tcr = np.full_like(dns, np.nan, dtype=float)
    theta_iem[valid] = np.log(esf0[valid] / dns[valid])
    theta_tcr[valid] = theta_iem[valid] / np.cbrt(kappa[valid])
    r_c = theta_tcr / float(theta_current)
    return {
        "theta_opt_iem": theta_iem,
        "theta_opt_tcr": theta_tcr,
        "r_c": r_c,
        "valid_theta_inversion": valid,
    }


def compute_variance_kappa_target(initial_variance, dns_variance, theta, *, band=None):
    """Return the variance-calibrated kappa implied by the DNS variance target."""

    esf0, dns = _broadcast(initial_variance, dns_variance)
    if band is None:
        band = compute_variance_error_band(dns)
    else:
        band = np.broadcast_to(np.asarray(band, dtype=float), dns.shape)

    valid_input = np.isfinite(esf0) & np.isfinite(dns) & (dns > 0.0) & (esf0 > dns + band)
    kappa_sigma = np.full_like(dns, np.nan, dtype=float)
    kappa_sigma[valid_input] = (np.log(esf0[valid_input] / dns[valid_input]) / float(theta)) ** 3
    invalid = np.isfinite(kappa_sigma) & ((kappa_sigma < 0.0) | (kappa_sigma > 1.0))
    return {
        "kappa_sigma": kappa_sigma,
        "variance_kappa_invalid": invalid,
        "valid_kappa_sigma_input": valid_input,
    }


def attach_dns_calibrated_diagnostic(base_fields, oracle_zvar):
    """Attach an oracle/DNS-calibrated field without replacing raw TCR output."""

    out = dict(base_fields)
    out["dns_calibrated_tcr_zvar"] = np.asarray(oracle_zvar, dtype=float).copy()
    out["oracle_note"] = (
        "DNS-calibrated diagnostic only; raw tcr_zvar remains unchanged."
    )
    return out


def _finite_percentile(values, percentile):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    return float(np.nanpercentile(arr, percentile))


def _finite_median(values, mask=None):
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


def _load_summary(scale_dir):
    summary_path = scale_dir / "summary.json"
    if not summary_path.exists():
        return {}
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _load_npz(scale_dir):
    path = scale_dir / "esf_tpdf_prior_fields.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing prior fields: {path}")
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def _flatten_records(scale, fields, classification, theta_diag, kappa_diag):
    shape = fields["dns_zvar"].shape
    y_index, x_index = np.indices(shape)
    x = fields.get("x_les", x_index)
    y = fields.get("y_les", y_index)
    kappa_omega = fields.get("kappa", np.full(shape, np.nan))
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
                "class_code": int(classification["codes"][idx]),
                "dns_zvar": float(fields["dns_zvar"][idx]),
                "esf0_zvar": float(fields["esf0_zvar"][idx]),
                "iem_zvar": float(fields["iem_zvar"][idx]),
                "tcr_zvar": float(fields["tcr_zvar"][idx]),
                "error_band": float(classification["error_band"][idx]),
                "iem_abs_error": float(classification["err_iem"][idx]),
                "tcr_abs_error": float(classification["err_tcr"][idx]),
                "tcr_normalized_error": float(classification["normalized_tcr_error"][idx]),
                "kappa": float(fields["kappa"][idx]),
                "kappa_sigma": float(kappa_diag["kappa_sigma"][idx]),
                "kappa_omega": float(kappa_omega[idx]),
                "variance_kappa_invalid": bool(kappa_diag["variance_kappa_invalid"][idx]),
                "theta_opt_iem": float(theta_diag["theta_opt_iem"][idx]),
                "theta_opt_tcr": float(theta_diag["theta_opt_tcr"][idx]),
                "r_c": float(theta_diag["r_c"][idx]),
                "reaction_mask": bool(fields.get("reaction_mask", np.zeros(shape, dtype=bool))[idx]),
                "active_mask": bool(fields.get("active_mask", np.zeros(shape, dtype=bool))[idx]),
                "mu_t_over_mu": float(fields.get("mu_t_over_mu", np.full(shape, np.nan))[idx]),
                "dns_sref": float(fields.get("dns_sref", np.full(shape, np.nan))[idx]),
                "iem_s": float(fields.get("iem_s", np.full(shape, np.nan))[idx]),
                "tcr_s": float(fields.get("tcr_s", np.full(shape, np.nan))[idx]),
            }
        )
    return rows


def _summarize(scale, fields, classification, theta_diag, kappa_diag):
    shape = fields["dns_zvar"].shape
    finite = np.isfinite(fields["dns_zvar"])
    reaction = np.asarray(fields.get("reaction_mask", finite), dtype=bool) & finite
    high_threshold = _finite_percentile(fields["dns_zvar"][reaction], 75)
    high_variance = reaction & (fields["dns_zvar"] >= high_threshold)
    label_counts = {
        label: int(np.count_nonzero(classification["labels"] == label))
        for label in CLASS_LABELS
    }
    label_fractions = {
        label: _safe_fraction(classification["labels"] == label, finite)
        for label in CLASS_LABELS
    }
    overmixed = classification["masks"]["tcr_overmixed_iem_like"]
    r_c = theta_diag["r_c"]
    valid_r = np.isfinite(r_c)
    r_q25 = _finite_median(r_c, valid_r & (r_c <= _finite_percentile(r_c[valid_r], 50))) if np.any(valid_r) else np.nan
    r_q75 = _finite_median(r_c, valid_r & (r_c >= _finite_percentile(r_c[valid_r], 50))) if np.any(valid_r) else np.nan
    kdiff = np.abs(kappa_diag["kappa_sigma"] - fields["kappa"])
    valid_kdiff = np.isfinite(kdiff)

    kappa_bins = []
    for lower, upper in [(0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.01)]:
        mask = np.isfinite(fields["kappa"]) & (fields["kappa"] >= lower) & (fields["kappa"] < upper)
        kappa_bins.append(
            {
                "range": f"[{lower:.2f},{min(upper, 1.0):.2f})",
                "n": int(np.count_nonzero(mask)),
                "median_r_c": _finite_median(r_c, mask),
                "overmixed_fraction": _safe_fraction(
                    classification["masks"]["tcr_overmixed_iem_like"], mask
                ),
            }
        )

    stats = {
        "scale": scale,
        "shape": [int(shape[0]), int(shape[1])],
        "n_points": int(np.count_nonzero(finite)),
        "label_counts": label_counts,
        "label_fractions": label_fractions,
        "median_r_c_all": _finite_median(r_c, finite),
        "median_r_c_reaction": _finite_median(r_c, reaction),
        "median_r_c_high_variance": _finite_median(r_c, high_variance),
        "median_r_c_overmixed": _finite_median(r_c, overmixed),
        "r_c_q25_approx": r_q25,
        "r_c_q75_approx": r_q75,
        "median_abs_kappa_sigma_minus_kappa": _finite_median(kdiff, valid_kdiff),
        "variance_kappa_invalid_fraction": _safe_fraction(
            kappa_diag["variance_kappa_invalid"], finite
        ),
        "kappa_bins": kappa_bins,
    }
    stats["recommendation"] = recommend_route(stats)
    stats["recommendation_detail"] = recommend_route_detail(stats)
    return stats


def recommend_route(stats):
    fractions = stats["label_fractions"]
    over = fractions.get("tcr_overmixed_iem_like", 0.0)
    initial = fractions.get("initial_pdf_issue", 0.0)
    degenerate = fractions.get("kappa_degenerate", 0.0)
    invalid = stats.get("variance_kappa_invalid_fraction", 0.0)
    median_r = stats.get("median_r_c_reaction", np.nan)
    median_kdiff = stats.get("median_abs_kappa_sigma_minus_kappa", np.nan)

    if initial > 0.20:
        return "initial PDF reconstruction issue"
    if np.isfinite(median_r) and median_r < 0.85 and invalid < 0.25:
        return "C_D correction"
    if invalid > 0.25 or (np.isfinite(median_kdiff) and median_kdiff > 0.35):
        return "multi-source TCR"
    if degenerate > 0.10 or over > 0.05:
        return "kappa/root optimization"
    return "C_D correction"


def recommend_route_detail(stats):
    route = stats.get("recommendation", "")
    fractions = stats.get("label_fractions", {})
    over = fractions.get("tcr_overmixed_iem_like", 0.0)
    median_r = stats.get("median_r_c_reaction", np.nan)
    over_r = stats.get("median_r_c_overmixed", np.nan)

    if route == "C_D correction":
        if np.isfinite(over_r) and over > 0.0 and over_r < 0.85:
            return "杩囧害娣峰悎瀛愰泦鍐呯殑绛夋晥娣峰悎寮哄害鍋忓ぇ锛屽悗缁紭鍏堟鏌ュ眬閮ㄦ垨鍒嗗尯褰㈠紡鐨凜_D闄嶄綆銆?
        if np.isfinite(median_r) and median_r > 1.15:
            return "鍙嶅簲鍖烘暣浣撲腑浣嶇洰鏍囬渶瑕佹洿寮烘贩鍚堬紝浣嗗眬閮ㄥ尯鍩熶粛鍙兘杩囨贩鍚堬紝鍚庣画搴旈噰鐢ㄥ垎鍖篊_D鏁忔劅鎬у垎鏋愩€?
        if np.isfinite(median_r) and median_r < 0.85:
            return "鍙嶅簲鍖烘暣浣撲腑浣嶇洰鏍囨寚鍚戣緝寮辨贩鍚堬紝鍚庣画鍙紭鍏堟鏌ュ叏灞€鎴栧垎鍖篊_D闄嶄綆銆?
        return "C_D鏂瑰悜涓嶅鏄庣‘锛屽悗缁簲鍏堝仛鏁忔劅鎬ф壂鎻忚€屼笉鏄洿鎺ヤ慨鏀规ā鍨嬪父鏁般€?
    if route == "kappa/root optimization":
        return "浼樺厛妫€鏌appa閫€鍖栥€佹牴閫夋嫨浠ュ強TCR灞€閮ㄥ悜IEM閫€鍖栫殑缃戞牸鐐广€?
    if route == "multi-source TCR":
        return "鍏堟瘮杈冩柟宸牎鍑唊appa涓庡弽搴旂巼鏍″噯kappa锛屽啀鍐冲畾鏄惁闇€瑕佸婧愰」涓€鑷存€CR銆?
    if route == "initial PDF reconstruction issue":
        return "鍏堝洖鍒癊SF/Wiener鍒濆PDF閲嶆瀯闂锛屽啀璁ㄨ娣峰悎甯告暟璋冭妭銆?
    return "褰撳墠娌℃湁鍗曚竴涓诲闂锛岄渶瑕佺户缁ˉ鍏呭昂搴﹀拰鍙傛暟鏁忔劅鎬ц瘖鏂€?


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


def _plot_scale(output_dir, scale, fields, classification, theta_diag, kappa_diag):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    output_dir.mkdir(parents=True, exist_ok=True)
    x = fields.get("x_les")
    y = fields.get("y_les")
    extent = None
    if x is not None and y is not None:
        extent = [float(np.nanmin(x)), float(np.nanmax(x)), float(np.nanmin(y)), float(np.nanmax(y))]

    colors = ["#d9d9d9", "#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, len(CLASS_LABELS) + 0.5), cmap.N)

    fig, ax = plt.subplots(figsize=(10, 3.2), constrained_layout=True)
    img = ax.imshow(classification["codes"], origin="lower", aspect="auto", extent=extent, cmap=cmap, norm=norm)
    ax.set_title(f"{scale}: variance-error classes")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    cbar = fig.colorbar(img, ax=ax, ticks=np.arange(len(CLASS_LABELS)))
    cbar.ax.set_yticklabels(CLASS_LABELS)
    fig.savefig(output_dir / "variance_class_map.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.2), constrained_layout=True)
    mask = classification["masks"]["tcr_overmixed_iem_like"].astype(float)
    img = ax.imshow(mask, origin="lower", aspect="auto", extent=extent, cmap="Reds", vmin=0.0, vmax=1.0)
    ax.set_title(f"{scale}: TCR overmixed and IEM-like points")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(img, ax=ax)
    fig.savefig(output_dir / "tcr_overmixed_iem_like_map.png", dpi=220)
    plt.close(fig)

    finite = np.isfinite(fields["dns_zvar"]) & np.isfinite(fields["tcr_zvar"])
    fig, ax = plt.subplots(figsize=(5.2, 4.5), constrained_layout=True)
    for label, color in zip(CLASS_LABELS, colors):
        use = finite & (classification["labels"] == label)
        if np.any(use):
            ax.scatter(fields["dns_zvar"][use], fields["tcr_zvar"][use], s=12, alpha=0.55, color=color, label=label)
    upper = float(np.nanpercentile(np.r_[fields["dns_zvar"][finite], fields["tcr_zvar"][finite]], 99))
    ax.plot([0.0, upper], [0.0, upper], "k--", linewidth=1.0)
    ax.set_xlabel("DNS sampled variance")
    ax.set_ylabel("TCR variance")
    ax.set_title(f"{scale}: TCR variance classes")
    ax.legend(fontsize=7)
    fig.savefig(output_dir / "tcr_variance_class_scatter.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.5), constrained_layout=True)
    valid = np.isfinite(fields["kappa"]) & np.isfinite(kappa_diag["kappa_sigma"])
    sc = ax.scatter(fields["kappa"][valid], kappa_diag["kappa_sigma"][valid], c=theta_diag["r_c"][valid], s=14, alpha=0.7, cmap="viridis")
    ax.plot([0.0, 1.0], [0.0, 1.0], "k--", linewidth=1.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, max(1.0, _finite_percentile(kappa_diag["kappa_sigma"][valid], 95)))
    ax.set_xlabel("current kappa")
    ax.set_ylabel("variance-calibrated kappa")
    ax.set_title(f"{scale}: kappa diagnostics")
    fig.colorbar(sc, ax=ax, label="r_C")
    fig.savefig(output_dir / "kappa_sigma_scatter.png", dpi=220)
    plt.close(fig)

    valid_r = np.isfinite(theta_diag["r_c"])
    fig, ax = plt.subplots(figsize=(5.6, 3.6), constrained_layout=True)
    if np.any(valid_r):
        ax.hist(theta_diag["r_c"][valid_r], bins=40, color="#4c78a8", alpha=0.85)
        ax.axvline(np.nanmedian(theta_diag["r_c"][valid_r]), color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("r_C = theta_opt_TCR / theta_current")
    ax.set_ylabel("count")
    ax.set_title(f"{scale}: inferred C_D correction ratio")
    fig.savefig(output_dir / "r_c_histogram.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.2), constrained_layout=True)
    img = ax.imshow(theta_diag["r_c"], origin="lower", aspect="auto", extent=extent, cmap="coolwarm", vmin=0.0, vmax=2.0)
    ax.set_title(f"{scale}: r_C map")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(img, ax=ax)
    fig.savefig(output_dir / "r_c_map.png", dpi=220)
    plt.close(fig)


def analyze_scale(scale_dir, output_dir, *, relative_band, p95_fraction, floor, large_error, iem_like):
    scale_dir = Path(scale_dir)
    scale = scale_dir.name
    fields = _load_npz(scale_dir)
    summary = _load_summary(scale_dir)
    theta = float(summary.get("theta", 2.0))
    band = compute_variance_error_band(
        fields["dns_zvar"],
        relative=relative_band,
        p95_fraction=p95_fraction,
        floor=floor,
    )
    classification = classify_variance_points(
        fields["dns_zvar"],
        fields["esf0_zvar"],
        fields["iem_zvar"],
        fields["tcr_zvar"],
        fields["kappa"],
        band=band,
        large_error_threshold=large_error,
        iem_like_fraction=iem_like,
    )
    theta_diag = invert_optimal_theta(
        fields["esf0_zvar"], fields["dns_zvar"], fields["kappa"], theta, band=band
    )
    kappa_diag = compute_variance_kappa_target(
        fields["esf0_zvar"], fields["dns_zvar"], theta, band=band
    )
    rows = _flatten_records(scale, fields, classification, theta_diag, kappa_diag)
    stats = _summarize(scale, fields, classification, theta_diag, kappa_diag)
    stats.update(
        {
            "theta": theta,
            "relative_band": float(relative_band),
            "p95_fraction": float(p95_fraction),
            "large_error_threshold": float(large_error),
            "iem_like_fraction": float(iem_like),
        }
    )
    scale_output = Path(output_dir) / scale
    scale_output.mkdir(parents=True, exist_ok=True)
    _write_csv(scale_output / "diagnostic_points.csv", rows)
    (scale_output / "diagnostic_summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _plot_scale(scale_output, scale, fields, classification, theta_diag, kappa_diag)
    return rows, stats


def _format_float(value):
    if value is None or not np.isfinite(value):
        return "nan"
    return f"{float(value):.4g}"


def write_report(path, stats_list):
    lines = [
        "# C_D璇婃柇涓嶵CR浼樺寲璇婃柇鎶ュ憡",
        "",
        "鏈姤鍛婂彧鐢ㄤ簬鍒ゆ柇鍚庣画妯″瀷浼樺寲璺嚎锛屼笉鏀瑰彉鍘熷IEM/TCR鍏堥獙缁撴灉銆傝繃搴︽贩鍚堢偣閲囩敤璇樊甯︺€佽宸箙鍊煎拰涓嶪EM璇樊鎺ヨ繎绋嬪害鍏卞悓鍒ゅ畾锛屼綆浜嶥NS鍙傝€冨€兼湰韬笉鐩存帴瑙嗕负杩囧害娣峰悎銆?,
        "",
        "| LES灏哄害 | theta | 杩囧害娣峰悎姣斾緥 | 鍒濆PDF闂姣斾緥 | kappa閫€鍖栨瘮渚?| 涓綅r_C | kappa宸紓涓綅鏁?| 寤鸿璺嚎 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for stats in stats_list:
        fractions = stats["label_fractions"]
        lines.append(
            f"| {stats['scale']} | {_format_float(stats['theta'])} | "
            f"{_format_float(fractions.get('tcr_overmixed_iem_like', 0.0))} | "
            f"{_format_float(fractions.get('initial_pdf_issue', 0.0))} | "
            f"{_format_float(fractions.get('kappa_degenerate', 0.0))} | "
            f"{_format_float(stats.get('median_r_c_reaction', np.nan))} | "
            f"{_format_float(stats.get('median_abs_kappa_sigma_minus_kappa', np.nan))} | "
            f"{stats['recommendation']} |"
        )

    lines.extend(
        [
            "",
            "## 鍒ゆ嵁璇存槑",
            "",
            "1. 璇樊甯﹀唴鐨勬暎鐐规爣璁颁负`within_band`锛屼笉鍙備笌杩囧害娣峰悎鍒ゆ柇銆?,
            "2. `tcr_overmixed_iem_like`瑕佹眰TCR鏂瑰樊浣庝簬DNS璇樊甯︺€佸綊涓€鍖栬宸緝澶э紝骞朵笖TCR璇樊涓嶪EM璇樊鍚岄噺绾с€?,
            "3. `r_C`琛ㄧず涓鸿揪鍒癉NS鏂瑰樊鐩爣鎵€闇€鐨勭瓑鏁堟贩鍚堝己搴︿笌褰撳墠娣峰悎寮哄害涔嬫瘮銆傝嫢鍙嶅簲鍖轰腑浣峘r_C`灏忎簬1涓斿垎甯冭緝闆嗕腑锛屼紭鍏堣€冭檻C_D淇銆?,
            "4. `kappa_sigma`鏄敱鏂瑰樊鐩爣鍙嶆帹鐨凞NS鏍″噯kappa銆傚畠鍙敤浜庤瘖鏂璗CR琛ㄨ揪鑳藉姏锛屼笉浣滀负棰勬祴妯″瀷銆?,
            "5. DNS-calibrated鎴杘racle瀛楁鍙兘浣滀负涓婇檺璇婃柇锛屼笉鑳借鐩栧師濮媊tcr_zvar`銆?,
            "",
            "## 杈撳嚭鏂囦欢",
            "",
            "姣忎釜灏哄害鐩綍鍖呭惈`diagnostic_points.csv`銆乣diagnostic_summary.json`銆佸垎绫讳簯鍥俱€佽繃搴︽贩鍚堜簯鍥俱€乲appa鏁ｇ偣鍥俱€乣r_C`鐩存柟鍥惧拰`r_C`浜戝浘銆?,
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report_clean(path, stats_list):
    lines = [
        "# C_D璇婃柇涓嶵CR浼樺寲璇婃柇鎶ュ憡",
        "",
        "鏈姤鍛婄敤浜庡垽鏂悗缁ā鍨嬩紭鍖栬矾绾匡紝涓嶆敼鍙樺凡鏈塈EM/TCR鍏堥獙缁撴灉銆傝繃搴︽贩鍚堢偣閲囩敤璇樊甯︺€佽宸箙鍊煎拰涓嶪EM璇樊鎺ヨ繎绋嬪害鍏卞悓鍒ゅ畾銆傚崟涓暎鐐逛綆浜嶥NS鍙傝€冩柟宸苟涓嶇洿鎺ヨ鏄庤繃搴︽贩鍚堛€?,
        "",
        "| LES灏哄害 | theta | 杩囧害娣峰悎姣斾緥 | 鍒濆PDF闂姣斾緥 | kappa閫€鍖栨瘮渚?| 鍙嶅簲鍖轰腑浣峳_C | 杩囨贩鍚堝瓙闆嗕腑浣峳_C | kappa宸紓涓綅鏁?| 寤鸿璺嚎 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for stats in stats_list:
        fractions = stats["label_fractions"]
        lines.append(
            f"| {stats['scale']} | {_format_float(stats['theta'])} | "
            f"{_format_float(fractions.get('tcr_overmixed_iem_like', 0.0))} | "
            f"{_format_float(fractions.get('initial_pdf_issue', 0.0))} | "
            f"{_format_float(fractions.get('kappa_degenerate', 0.0))} | "
            f"{_format_float(stats.get('median_r_c_reaction', np.nan))} | "
            f"{_format_float(stats.get('median_r_c_overmixed', np.nan))} | "
            f"{_format_float(stats.get('median_abs_kappa_sigma_minus_kappa', np.nan))} | "
            f"{stats['recommendation']} |"
        )

    lines.extend(["", "## 璺嚎瑙ｉ噴", ""])
    for stats in stats_list:
        lines.append(f"- `{stats['scale']}`锛歿stats.get('recommendation_detail', 'no detail')}")

    lines.extend(
        [
            "",
            "## 鍒ゆ嵁璇存槑",
            "",
            "1. 璇樊甯﹀唴鐨勬暎鐐规爣璁颁负`within_band`锛屼笉鍙備笌杩囧害娣峰悎鍒ゅ畾銆?,
            "2. `tcr_overmixed_iem_like`瑕佹眰TCR鏂瑰樊浣庝簬DNS璇樊甯︺€佸綊涓€鍖栬宸緝澶э紝骞朵笖TCR璇樊涓嶪EM璇樊澶勪簬鍚屼竴閲忕骇銆?,
            "3. `initial_pdf_issue`鍙〃绀篍SF/Wiener鍒濆PDF鏂瑰樊鍦ㄨ宸甫涓嬩綆浜嶥NS閲囨牱鏂瑰樊锛屽畠鏈韩涓嶆槸杩囧害娣峰悎缁撹銆?,
            "4. `r_C`琛ㄧず杈惧埌DNS鏂瑰樊鐩爣鎵€闇€鐨勭瓑鏁堟贩鍚堝己搴︿笌褰撳墠娣峰悎寮哄害涔嬫瘮銆傚弽搴斿尯涓綅`r_C`鐢ㄤ簬鍒ゆ柇鏁翠綋娣峰悎寮哄害瓒嬪娍锛岃繃娣峰悎瀛愰泦鍐呯殑`r_C`鐢ㄤ簬鍒ゆ柇灞€閮ㄨ繃娣峰悎鏄惁闇€瑕侀檷浣庢贩鍚堝己搴︺€?,
            "5. `kappa_sigma`鏄敱鏂瑰樊鐩爣鍙嶆帹寰楀埌鐨凞NS鏍″噯kappa锛屼粎鐢ㄤ簬璇婃柇TCR琛ㄨ揪鑳藉姏锛屼笉鑳戒綔涓洪娴嬫ā鍨嬬粨鏋溿€?,
            "6. DNS-calibrated鎴杘racle瀛楁鍙綔涓轰笂闄愯瘖鏂紝涓嶈兘瑕嗙洊鍘熷`tcr_zvar`瀛楁銆?,
            "",
            "## 杈撳嚭鏂囦欢",
            "",
            "姣忎釜LES灏哄害鐩綍鍖呭惈`diagnostic_points.csv`銆乣diagnostic_summary.json`銆佸垎绫讳簯鍥俱€佽繃搴︽贩鍚堜簯鍥俱€乲appa鏁ｇ偣鍥俱€乣r_C`鐩存柟鍥惧拰`r_C`浜戝浘銆傚悎骞剁洰褰曞寘鍚玚diagnostic_points_all_scales.csv`鍜宍diagnostic_summary_all_scales.json`銆?,
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_diagnostics(
    case_dir,
    output_dir,
    *,
    scales=("block_30x30", "fraction_0p90", "fraction_0p95"),
    relative_band=0.10,
    p95_fraction=0.02,
    floor=1.0e-12,
    large_error=0.30,
    iem_like=0.75,
):
    case_dir = Path(case_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    stats_list = []
    for scale in scales:
        rows, stats = analyze_scale(
            case_dir / scale,
            output_dir,
            relative_band=relative_band,
            p95_fraction=p95_fraction,
            floor=floor,
            large_error=large_error,
            iem_like=iem_like,
        )
        all_rows.extend(rows)
        stats_list.append(stats)

    _write_csv(output_dir / "diagnostic_points_all_scales.csv", all_rows)
    (output_dir / "diagnostic_summary_all_scales.json").write_text(
        json.dumps(stats_list, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report_clean(output_dir / "C_D_TCR_diagnostic_report.md", stats_list)
    return {"rows": all_rows, "summaries": stats_list, "output_dir": str(output_dir)}


def _parse_scales(text):
    return tuple(item.strip() for item in str(text).split(",") if item.strip())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Diagnose C_D and TCR optimization routes.")
    parser.add_argument(
        "--case-dir",
        default="mom_shear_layer_validation/outputs/dns_4096x720_t0100_esf_tpdf_prior_gradient_floor_theta2p0",
    )
    parser.add_argument(
        "--output-dir",
        default="mom_shear_layer_validation/outputs/tcr_cd_diagnostics_t0100",
    )
    parser.add_argument("--scales", default="block_30x30,fraction_0p90,fraction_0p95")
    parser.add_argument("--relative-band", type=float, default=0.10)
    parser.add_argument("--p95-fraction", type=float, default=0.02)
    parser.add_argument("--floor", type=float, default=1.0e-12)
    parser.add_argument("--large-error", type=float, default=0.30)
    parser.add_argument("--iem-like", type=float, default=0.75)
    args = parser.parse_args(argv)

    return run_diagnostics(
        args.case_dir,
        args.output_dir,
        scales=_parse_scales(args.scales),
        relative_band=args.relative_band,
        p95_fraction=args.p95_fraction,
        floor=args.floor,
        large_error=args.large_error,
        iem_like=args.iem_like,
    )


if __name__ == "__main__":
    main()
