"""Report and profile postprocessing for MOM_TPDF-style shear-layer outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


PROFILE_X_LOCATIONS = (20.0, 30.0, 50.0, 100.0)
PROFILE_COLUMNS = ("y", "Z", "Y", "Zvar", "mu_t_over_mu", "rho", "p", "u", "v", "T")
CLASSIFICATIONS = {
    "les reproduction": "LES reproduction",
    "dns reference": "DNS reference",
    "quasi-dns exploration": "quasi-DNS exploration",
    "quasi dns exploration": "quasi-DNS exploration",
    "unknown": "unknown",
}


def _as_text(value) -> str:
    array = np.asarray(value)
    if array.shape == ():
        return str(array.item())
    return str(value)


def _load_npz(npz_path):
    with np.load(npz_path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _required_array(data, key):
    if key not in data:
        raise KeyError(f"NPZ output is missing required field {key!r}")
    return np.asarray(data[key])


def _field(data, key, shape, default=np.nan):
    if key in data:
        return np.asarray(data[key], dtype=float)
    return np.full(shape, float(default), dtype=float)


def _mu_t_over_mu(data, shape):
    mu = _field(data, "mu", shape, default=np.nan)
    mu_t = _field(data, "mu_t", shape, default=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(mu > 0.0, mu_t / mu, np.nan)


def _coordinate_axes(x, y, field_shape):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim == 1 and y.ndim == 1:
        return x, y
    if x.ndim == 2 and y.ndim == 2 and x.shape == field_shape and y.shape == field_shape:
        return x[0, :], y[:, 0]
    raise ValueError(
        "Expected x/y to be 1D axes or 2D coordinate grids matching field shape"
    )


def _finite_min(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.min(finite)) if finite.size else float("nan")


def _finite_max(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.max(finite)) if finite.size else float("nan")


def _finite_mean(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.mean(finite)) if finite.size else float("nan")


def _integrate_field(values, x, y):
    values = np.asarray(values, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim == 1 and y.ndim == 1 and values.shape == (y.size, x.size):
        return float(np.trapz(np.trapz(values, x=x, axis=1), x=y))
    return float(np.nansum(values))


def classify_case(data, case_label=None):
    """Classify an output as LES reproduction, DNS reference, quasi-DNS, or unknown."""

    if case_label:
        normalized = " ".join(str(case_label).strip().lower().split())
        if normalized in CLASSIFICATIONS:
            return CLASSIFICATIONS[normalized]

    sgs_model = _as_text(data.get("cfg_sgs_model", "")).strip().lower()
    if sgs_model == "smagorinsky":
        return "LES reproduction"
    if sgs_model == "none":
        return "quasi-DNS exploration"
    return "unknown"


def write_profiles(data, output_dir, x_targets=PROFILE_X_LOCATIONS):
    """Write nearest-column vertical profiles for selected x locations."""

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    z = _required_array(data, "Z").astype(float)
    x, y = _coordinate_axes(_required_array(data, "x"), _required_array(data, "y"), z.shape)
    shape = z.shape
    arrays = {
        "Z": z,
        "Y": _required_array(data, "Y").astype(float),
        "Zvar": _required_array(data, "Zvar").astype(float),
        "mu_t_over_mu": _mu_t_over_mu(data, shape),
        "rho": _required_array(data, "rho").astype(float),
        "p": _required_array(data, "p").astype(float),
        "u": _required_array(data, "u").astype(float),
        "v": _required_array(data, "v").astype(float),
        "T": _required_array(data, "T").astype(float),
    }

    paths = []
    for target in x_targets:
        column = int(np.argmin(np.abs(x - float(target))))
        path = out_dir / f"profile_x{int(target):d}.csv"
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=PROFILE_COLUMNS)
            writer.writeheader()
            for row_index, y_value in enumerate(y):
                row = {"y": float(y_value)}
                for key, values in arrays.items():
                    row[key] = float(values[row_index, column])
                writer.writerow(row)
        paths.append(str(path))
    return paths


def compute_metrics(data, *, tolerance=1.0e-10):
    """Compute concise scalar diagnostics for a MOM reproduction NPZ."""

    z = _required_array(data, "Z").astype(float)
    x, y = _coordinate_axes(_required_array(data, "x"), _required_array(data, "y"), z.shape)
    z2 = _required_array(data, "Z2").astype(float)
    zvar = _required_array(data, "Zvar").astype(float)
    mu_ratio = _mu_t_over_mu(data, z.shape)

    history_t = np.asarray(data.get("history_t", []), dtype=float)
    if history_t.size:
        final_time = float(history_t[-1])
    elif "cfg_t_end" in data:
        final_time = float(np.asarray(data["cfg_t_end"]).item())
    else:
        final_time = float("nan")

    lower_ok = bool(np.all(z2 + tolerance >= z * z))
    upper_ok = bool(np.all(z2 <= z + tolerance))

    return {
        "nx": int(np.asarray(data.get("cfg_nx", x.size)).item()),
        "ny": int(np.asarray(data.get("cfg_ny", y.size)).item()),
        "final_time": final_time,
        "min_rho": _finite_min(_required_array(data, "rho")),
        "max_rho": _finite_max(_required_array(data, "rho")),
        "min_p": _finite_min(_required_array(data, "p")),
        "max_p": _finite_max(_required_array(data, "p")),
        "min_Z": _finite_min(z),
        "max_Z": _finite_max(z),
        "min_Y": _finite_min(_required_array(data, "Y")),
        "max_Y": _finite_max(_required_array(data, "Y")),
        "min_Zvar": _finite_min(zvar),
        "max_Zvar": _finite_max(zvar),
        "max_mu_t_over_mu": _finite_max(mu_ratio),
        "mean_mu_t_over_mu": _finite_mean(mu_ratio),
        "integrated_Zvar": _integrate_field(zvar, x, y),
        "z2_bounds_satisfied": lower_ok and upper_ok,
    }


def _format_value(value):
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if np.isnan(value):
            return "nan"
        return f"{value:.6g}"
    return str(value)


def _read_grid_rows(grid_convergence_csv, limit=6):
    if grid_convergence_csv is None:
        return []
    path = Path(grid_convergence_csv)
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))[:limit]


def _grid_table(rows):
    if not rows:
        return []
    preferred = (
        "case_name",
        "nx",
        "ny",
        "sgs_model",
        "final_t",
        "min_rho",
        "min_p",
        "Zvar_max",
    )
    columns = [column for column in preferred if column in rows[0]]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return lines


def write_markdown_report(
    report_path,
    *,
    npz_path,
    classification,
    metrics,
    profile_paths,
    grid_rows=None,
):
    lines = [
        "# MOM_TPDF-Style Shear-Layer Postprocess Report",
        "",
        f"- Source NPZ: `{Path(npz_path)}`",
        f"- Case classification: {classification}",
        f"- Profiles: {len(profile_paths)} vertical cuts at x = 20, 30, 50, 100",
        "",
        "## Summary Metrics",
        "",
        "| metric | value |",
        "| --- | --- |",
    ]
    for key, value in metrics.items():
        lines.append(f"| {key} | {_format_value(value)} |")

    lines.extend(["", "## Profile Files", ""])
    for path in profile_paths:
        lines.append(f"- `{Path(path).name}`")

    if grid_rows:
        lines.extend(
            [
                "",
                "## Grid convergence summary",
                "",
                "low-resolution no-SGS runs are not DNS unless convergence is established.",
                "",
            ]
        )
        lines.extend(_grid_table(grid_rows))

    report = Path(report_path)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(report)


def generate_report(
    npz_path,
    output_dir,
    *,
    case_label=None,
    grid_convergence_csv=None,
    tolerance=1.0e-10,
):
    """Generate profile CSVs and a concise Markdown report."""

    npz = Path(npz_path)
    out_dir = Path(output_dir)
    data = _load_npz(npz)
    classification = classify_case(data, case_label=case_label)
    profile_dir = out_dir / "profiles"
    profile_paths = write_profiles(data, profile_dir)
    metrics = compute_metrics(data, tolerance=tolerance)
    grid_rows = _read_grid_rows(grid_convergence_csv)
    report_path = write_markdown_report(
        out_dir / "mom_reproduction_report.md",
        npz_path=npz,
        classification=classification,
        metrics=metrics,
        profile_paths=profile_paths,
        grid_rows=grid_rows,
    )
    return {
        "report_path": report_path,
        "profile_paths": profile_paths,
        "metrics": metrics,
        "case_classification": classification,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True, help="MOM reproduction NPZ output")
    parser.add_argument("--output-dir", required=True, help="Directory for report outputs")
    parser.add_argument("--case-label", default=None)
    parser.add_argument("--grid-convergence-csv", default=None)
    parser.add_argument("--tolerance", type=float, default=1.0e-10)
    args = parser.parse_args(argv)

    result = generate_report(
        npz_path=args.npz,
        output_dir=args.output_dir,
        case_label=args.case_label,
        grid_convergence_csv=args.grid_convergence_csv,
        tolerance=args.tolerance,
    )
    print(result["report_path"])
    return result


if __name__ == "__main__":
    main()
