"""Stage-1 local LES reproduction perturbation tuning scan for MOM cases."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

from .diagnostics import interface_y_at_level
from .plot_mom_reproduction import plot_mom_reproduction
from .run_mom_reproduction import run_mom_reproduction


DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parent / "outputs" / "mom_perturbation_scan_stage1"
)
METRICS_CSV_NAME = "mom_perturbation_scan_stage1_metrics.csv"
METRIC_FIELDS = [
    "case_id",
    "scan_label",
    "perturbation_mode",
    "amplitude",
    "wavelength",
    "width",
    "phase",
    "random_seed",
    "notes",
    "nx",
    "ny",
    "lx",
    "y_min",
    "y_max",
    "t_end",
    "max_steps",
    "reynolds",
    "prandtl",
    "cs",
    "flux_scheme",
    "weno_variant",
    "time_integrator",
    "steps",
    "final_t",
    "min_rho",
    "min_p",
    "Zvar_max",
    "integrated_Zvar",
    "max_mu_t_over_mu",
    "interface_y_std_x40_100",
    "interface_y_std_x100_150",
    "rollup_start_x",
    "npz_path",
    "figure_paths",
]


def default_cases():
    """Return the requested deterministic Stage-1 perturbation scan matrix."""

    return [
        {
            "case_id": "A1",
            "perturbation_mode": "sinusoidal",
            "amplitude": 0.10,
            "wavelength": 30.0,
            "width": 2.0,
            "phase": 0.0,
            "random_seed": None,
            "notes": "deterministic sinusoidal forcing",
        },
        {
            "case_id": "A2",
            "perturbation_mode": "sinusoidal",
            "amplitude": 0.20,
            "wavelength": 30.0,
            "width": 2.0,
            "phase": 0.0,
            "random_seed": None,
            "notes": "deterministic sinusoidal forcing",
        },
        {
            "case_id": "A3",
            "perturbation_mode": "sinusoidal",
            "amplitude": 0.20,
            "wavelength": 40.0,
            "width": 2.0,
            "phase": 0.0,
            "random_seed": None,
            "notes": "deterministic sinusoidal forcing",
        },
        {
            "case_id": "A4",
            "perturbation_mode": "sinusoidal",
            "amplitude": 0.20,
            "wavelength": 50.0,
            "width": 3.0,
            "phase": 0.0,
            "random_seed": None,
            "notes": "deterministic sinusoidal forcing",
        },
        {
            "case_id": "A5",
            "perturbation_mode": "random",
            "amplitude": 0.20,
            "wavelength": 40.0,
            "width": 2.0,
            "phase": 0.0,
            "random_seed": 1,
            "notes": "random-only forcing; mixed sinusoidal+random forcing is future work",
        },
    ]


def _safe_subdir_name(name):
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("._")
    return safe or "case"


def _x_line(x, z_shape):
    x_array = np.asarray(x, dtype=float)
    if x_array.ndim == 1:
        return x_array
    if x_array.shape != z_shape:
        raise ValueError("2D x must have the same shape as Z")
    return x_array[0, :]


def _window_std(x_line, interface_y, xmin, xmax):
    mask = (
        np.isfinite(x_line)
        & np.isfinite(interface_y)
        & (x_line >= float(xmin))
        & (x_line <= float(xmax))
    )
    if not np.any(mask):
        return float("nan")
    return float(np.nanstd(interface_y[mask]))


def rollup_start_x(x, interface_y, threshold=0.5):
    """Estimate first streamwise x where interface displacement crosses threshold."""

    x_line = np.asarray(x, dtype=float)
    y_line = np.asarray(interface_y, dtype=float)
    valid = np.isfinite(x_line) & np.isfinite(y_line)
    if not np.any(valid):
        return float("nan")
    baseline = float(y_line[np.flatnonzero(valid)[0]])
    displaced = valid & (np.abs(y_line - baseline) >= float(threshold))
    if not np.any(displaced):
        return float("nan")
    return float(x_line[np.flatnonzero(displaced)[0]])


def _integrated_field(values, x, y):
    field = np.asarray(values, dtype=float)
    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)
    if x_array.ndim == 2:
        x_axis = x_array[0, :]
    else:
        x_axis = x_array
    if y_array.ndim == 2:
        y_axis = y_array[:, 0]
    else:
        y_axis = y_array
    return float(np.trapz(np.trapz(field, y_axis, axis=0), x_axis, axis=0))


def _load_metrics(npz_path, run_summary):
    with np.load(Path(npz_path)) as data:
        z = data["Z"]
        x = data["x"]
        y = data["y"]
        zvar = data["Zvar"]
        rho = data["rho"]
        p = data["p"]
        mu = data["mu"]
        mu_t = data["mu_t"]
        x_line = _x_line(x, z.shape)
        interface_y = interface_y_at_level(z, y, level=0.5)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu_ratio = np.where(mu > 0.0, mu_t / mu, np.nan)

        min_rho_candidates = [float(np.nanmin(rho))]
        min_p_candidates = [float(np.nanmin(p))]
        if "history_min_rho" in data.files:
            min_rho_candidates.append(float(np.nanmin(data["history_min_rho"])))
        if "history_min_p" in data.files:
            min_p_candidates.append(float(np.nanmin(data["history_min_p"])))

        return {
            "steps": int(run_summary.get("steps", 0)),
            "final_t": float(run_summary.get("final_t", 0.0)),
            "min_rho": float(np.nanmin(min_rho_candidates)),
            "min_p": float(np.nanmin(min_p_candidates)),
            "Zvar_max": float(np.nanmax(zvar)),
            "integrated_Zvar": _integrated_field(zvar, x, y),
            "max_mu_t_over_mu": float(np.nanmax(mu_ratio)),
            "interface_y_std_x40_100": _window_std(x_line, interface_y, 40.0, 100.0),
            "interface_y_std_x100_150": _window_std(x_line, interface_y, 100.0, 150.0),
            "rollup_start_x": rollup_start_x(x_line, interface_y),
        }


def _selected_cases(cases, limit_cases):
    scan_cases = list(default_cases() if cases is None else cases)
    if not limit_cases:
        return scan_cases
    allowed = {str(case_id).strip() for case_id in limit_cases if str(case_id).strip()}
    return [case for case in scan_cases if str(case["case_id"]) in allowed]


def run_perturbation_scan(
    output_dir=None,
    cases=None,
    limit_cases=None,
    nx=150,
    ny=40,
    lx=150.0,
    y_min=-20.0,
    y_max=20.0,
    t_end=150.0,
    max_steps=8000,
    reynolds=600.0,
    prandtl=0.75,
    cs=0.14,
    flux_scheme="weno",
    weno_variant="z",
    time_integrator="rk3",
):
    """Run Stage-1 local LES reproduction perturbation cases and write metrics."""

    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    used_subdirs = set()
    for case in _selected_cases(cases, limit_cases):
        case_id = str(case["case_id"])
        subdir_name = _safe_subdir_name(case_id)
        if subdir_name in used_subdirs:
            subdir_name = f"{subdir_name}_{len(used_subdirs) + 1:03d}"
        used_subdirs.add(subdir_name)
        case_dir = out_dir / subdir_name
        case_name = f"mom_perturbation_stage1_{case_id}"

        run_summary = run_mom_reproduction(
            output_dir=case_dir,
            case_name=case_name,
            nx=nx,
            ny=ny,
            lx=lx,
            y_min=y_min,
            y_max=y_max,
            t_end=t_end,
            max_steps=max_steps,
            reynolds=reynolds,
            prandtl=prandtl,
            cs=cs,
            flux_scheme=flux_scheme,
            weno_variant=weno_variant,
            time_integrator=time_integrator,
            perturbation_mode=case["perturbation_mode"],
            perturbation_amplitude=case["amplitude"],
            perturbation_wavelength=case["wavelength"],
            perturbation_width=case["width"],
            perturbation_phase=case.get("phase", 0.0),
            random_seed=case.get("random_seed"),
        )
        npz_path = Path(run_summary["npz_path"])
        figures = plot_mom_reproduction(npz_path=npz_path, output_dir=case_dir / "figures")
        metrics = _load_metrics(npz_path, run_summary)

        row = {
            "case_id": case_id,
            "scan_label": "LES reproduction / tuning",
            "perturbation_mode": case["perturbation_mode"],
            "amplitude": case["amplitude"],
            "wavelength": case["wavelength"],
            "width": case["width"],
            "phase": case.get("phase", 0.0),
            "random_seed": "" if case.get("random_seed") is None else case["random_seed"],
            "notes": case.get("notes", ""),
            "nx": nx,
            "ny": ny,
            "lx": lx,
            "y_min": y_min,
            "y_max": y_max,
            "t_end": t_end,
            "max_steps": max_steps,
            "reynolds": reynolds,
            "prandtl": prandtl,
            "cs": cs,
            "flux_scheme": flux_scheme,
            "weno_variant": weno_variant,
            "time_integrator": time_integrator,
            "npz_path": str(npz_path),
            "figure_paths": ";".join(str(path) for path in figures),
        }
        row.update(metrics)
        rows.append(row)

    csv_path = out_dir / METRICS_CSV_NAME
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--nx", type=int, default=150)
    parser.add_argument("--ny", type=int, default=40)
    parser.add_argument("--lx", type=float, default=150.0)
    parser.add_argument("--y-min", type=float, default=-20.0)
    parser.add_argument("--y-max", type=float, default=20.0)
    parser.add_argument("--t-end", type=float, default=150.0)
    parser.add_argument("--max-steps", type=int, default=8000)
    parser.add_argument("--limit-cases", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    limit_cases = None
    if args.limit_cases:
        limit_cases = [item.strip() for item in args.limit_cases.split(",")]
    rows = run_perturbation_scan(
        output_dir=args.output_dir,
        limit_cases=limit_cases,
        nx=args.nx,
        ny=args.ny,
        lx=args.lx,
        y_min=args.y_min,
        y_max=args.y_max,
        t_end=args.t_end,
        max_steps=args.max_steps,
    )
    csv_path = (Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_DIR) / METRICS_CSV_NAME
    print(f"Stage-1 LES reproduction perturbation scan: cases={len(rows)} csv={csv_path}")
    return rows


if __name__ == "__main__":
    main()
