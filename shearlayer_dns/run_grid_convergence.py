"""Prepare small no-SGS MOM grid convergence runs and a summary CSV."""

from __future__ import annotations

import csv
import argparse
from pathlib import Path

import numpy as np

from .run_mom_reproduction import run_mom_reproduction


DEFAULT_GRIDS = ((60, 24), (120, 48))
SUMMARY_FIELDS = (
    "case_name",
    "nx",
    "ny",
    "npz_path",
    "steps",
    "final_t",
    "sgs_model",
    "Zvar_max",
    "min_rho",
    "min_p",
)


def _case_name(nx, ny):
    return f"mom_grid_{int(nx)}x{int(ny)}"


def _load_case_metrics(npz_path):
    with np.load(npz_path) as data:
        return {
            "sgs_model": str(data["cfg_sgs_model"]),
            "Zvar_max": float(np.max(data["Zvar"])),
            "min_rho": float(np.min(data["rho"])),
            "min_p": float(np.min(data["p"])),
        }


def _parse_grid_list(value):
    grids = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            nx_text, ny_text = item.lower().split("x", 1)
            grids.append((int(nx_text), int(ny_text)))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"grid must be formatted as NxY, got {item!r}"
            ) from exc
    if not grids:
        raise argparse.ArgumentTypeError("at least one grid is required")
    return grids


def run_grid_convergence(
    output_dir,
    grids=None,
    t_end=0.2,
    max_steps=200,
    no_sgs=True,
):
    """Run a small MOM grid list and write ``grid_convergence_summary.csv``.

    This utility only prepares comparable no-SGS outputs and metadata. It does
    not compute interpolation-based error norms.
    """

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_list = list(DEFAULT_GRIDS if grids is None else grids)

    rows = []
    for nx, ny in grid_list:
        case_name = _case_name(nx, ny)
        run_kwargs = {}
        if no_sgs:
            run_kwargs.update(
                {
                    "sgs_model": "none",
                    "viscous_terms": True,
                    "heat_diffusion": True,
                    "reaction_source": True,
                }
            )
        summary = run_mom_reproduction(
            output_dir=out_dir / case_name,
            nx=int(nx),
            ny=int(ny),
            t_end=float(t_end),
            max_steps=int(max_steps),
            case_name=case_name,
            **run_kwargs,
        )
        metrics = _load_case_metrics(summary["npz_path"])
        rows.append(
            {
                "case_name": case_name,
                "nx": int(nx),
                "ny": int(ny),
                "npz_path": summary["npz_path"],
                "steps": int(summary["steps"]),
                "final_t": float(summary["final_t"]),
                **metrics,
            }
        )

    summary_csv = out_dir / "grid_convergence_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "summary_csv": str(summary_csv),
        "output_dir": str(out_dir),
        "case_count": len(rows),
        "cases": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run small MOM grid convergence cases and write a summary CSV."
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--grids", type=_parse_grid_list, default=DEFAULT_GRIDS)
    parser.add_argument("--t-end", type=float, default=0.2)
    parser.add_argument("--max-steps", type=int, default=200)
    sgs_group = parser.add_mutually_exclusive_group()
    sgs_group.add_argument("--no-sgs", dest="no_sgs", action="store_true")
    sgs_group.add_argument("--les-sgs", dest="no_sgs", action="store_false")
    parser.set_defaults(no_sgs=True)

    args = parser.parse_args(argv)
    summary = run_grid_convergence(
        output_dir=args.output_dir,
        grids=args.grids,
        t_end=args.t_end,
        max_steps=args.max_steps,
        no_sgs=args.no_sgs,
    )
    print(f"summary_csv={summary['summary_csv']}")
    print(f"case_count={summary['case_count']}")
    return summary


if __name__ == "__main__":
    main()
