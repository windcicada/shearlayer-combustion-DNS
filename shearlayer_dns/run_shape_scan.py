"""Lightweight morphology parameter scan for local shape-debug runs."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from .diagnostics import diagnose_npz
from .run_local_shape import run_shape


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "shape_scan"
SUMMARY_FIELDS = [
    "case_name",
    "nx",
    "ny",
    "t_end",
    "amplitude",
    "wavelength",
    "reynolds",
    "prandtl",
    "diffusivity",
    "cs",
    "u2",
    "flux_scheme",
    "time_integrator",
    "z_x_metric",
    "interface_waviness_std",
    "valid_interface_fraction",
    "npz_path",
]
RUN_SHAPE_KEYS = {
    "output_dir",
    "nx",
    "ny",
    "lx",
    "y_min",
    "y_max",
    "t_end",
    "max_steps",
    "cfl",
    "reynolds",
    "prandtl",
    "cs",
    "u2",
    "diffusivity",
    "perturbation_amplitude",
    "perturbation_wavelength",
    "perturbation_width",
    "flux_scheme",
    "time_integrator",
}


def _default_cases():
    return [
        {
            "case_name": "smoke_amp_002",
            "nx": 30,
            "ny": 12,
            "lx": 12.0,
            "y_min": -2.5,
            "y_max": 2.5,
            "t_end": 0.05,
            "max_steps": 30,
            "perturbation_amplitude": 0.02,
            "perturbation_wavelength": 12.0,
        },
        {
            "case_name": "smoke_amp_006",
            "nx": 30,
            "ny": 12,
            "lx": 12.0,
            "y_min": -2.5,
            "y_max": 2.5,
            "t_end": 0.05,
            "max_steps": 30,
            "perturbation_amplitude": 0.06,
            "perturbation_wavelength": 8.0,
        },
    ]


def _case_name(case, index):
    name = case.get("case_name") or case.get("name") or f"case_{index:03d}"
    return str(name)


def _safe_subdir_name(name):
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("._")
    return safe or "case"


def _run_kwargs(case, case_output_dir):
    kwargs = {key: value for key, value in case.items() if key in RUN_SHAPE_KEYS}
    kwargs["output_dir"] = case_output_dir
    return kwargs


def _case_diffusivity(case):
    if case.get("diffusivity") is not None:
        return case["diffusivity"]
    reynolds = float(case.get("reynolds", 600.0))
    prandtl = float(case.get("prandtl", 0.75))
    return 1.0 / (reynolds * prandtl)


def _summary_row(case_name, case, run_summary, metrics):
    return {
        "case_name": case_name,
        "nx": case.get("nx", 150),
        "ny": case.get("ny", 40),
        "t_end": case.get("t_end", 1.0),
        "amplitude": case.get("perturbation_amplitude", 0.05),
        "wavelength": case.get("perturbation_wavelength", 30.0),
        "reynolds": case.get("reynolds", 600.0),
        "prandtl": case.get("prandtl", 0.75),
        "diffusivity": _case_diffusivity(case),
        "cs": case.get("cs", 0.14),
        "u2": case.get("u2", 1.0 / 3.0),
        "flux_scheme": case.get("flux_scheme", "weno"),
        "time_integrator": case.get("time_integrator", "rk3"),
        "z_x_metric": metrics["z_x_metric"],
        "interface_waviness_std": metrics["interface_waviness_std"],
        "valid_interface_fraction": metrics["valid_interface_fraction"],
        "npz_path": run_summary["npz_path"],
    }


def run_shape_scan(output_dir=None, cases=None):
    """Run tiny local shape cases and write a morphology summary CSV."""

    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    scan_cases = list(_default_cases() if cases is None else cases)

    rows = []
    used_subdirs = set()
    for index, case in enumerate(scan_cases, start=1):
        case_dict = dict(case)
        case_name = _case_name(case_dict, index)
        subdir_name = _safe_subdir_name(case_name)
        if subdir_name in used_subdirs:
            subdir_name = f"{subdir_name}_{index:03d}"
        used_subdirs.add(subdir_name)

        case_output_dir = out_dir / subdir_name
        run_summary = run_shape(**_run_kwargs(case_dict, case_output_dir))
        metrics = diagnose_npz(run_summary["npz_path"])
        rows.append(_summary_row(case_name, case_dict, run_summary, metrics))

    csv_path = out_dir / "shape_scan_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def main():
    results = run_shape_scan()
    summary_path = DEFAULT_OUTPUT_DIR / "shape_scan_summary.csv"
    print(f"shape scan: cases={len(results)} csv={summary_path}")
    return results


if __name__ == "__main__":
    main()
