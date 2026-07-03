"""Reconstruct distributed rank outputs into a single NPZ."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .parallel.output import reconstruct_from_rank_npz


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-npz", required=True)
    parser.add_argument("--nx", type=int, required=True)
    parser.add_argument("--ny", type=int, required=True)
    parser.add_argument("--nvar", type=int, default=7)
    parser.add_argument("--pattern", default="*_rank*.npz")
    args = parser.parse_args(argv)

    U = reconstruct_from_rank_npz(
        args.input_dir,
        nx=args.nx,
        ny=args.ny,
        nvar=args.nvar,
        pattern=args.pattern,
    )
    output_path = Path(args.output_npz)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, U=U)
    print(f"output_npz={output_path}")
    return {"output_npz": str(output_path)}


if __name__ == "__main__":
    main()
