"""Smoke test for the local debug output chain.

Run directly with:

    python mom_shear_layer_validation/tests/test_run_local_debug.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_run_debug_writes_npz_and_finite_summary():
    from mom_shear_layer_validation.run_local_debug import run_debug

    with tempfile.TemporaryDirectory(prefix="mom_local_debug_") as tmpdir:
        summary = run_debug(output_dir=tmpdir, nx=16, ny=8, t_end=0.02, max_steps=20)
        npz_path = Path(summary["npz_path"])

        assert npz_path.exists()
        assert npz_path.parent == Path(tmpdir)
        assert summary["steps"] > 0
        assert 0.0 < summary["final_t"] <= 0.02

        for key in (
            "steps",
            "final_t",
            "min_rho",
            "min_p",
            "min_Z",
            "max_Z",
            "min_Y",
            "max_Y",
        ):
            assert key in summary
            assert np.isfinite(summary[key])

        data = np.load(npz_path)
        try:
            assert data["U"].shape == (6, 8, 16)
            for key in ("rho", "u", "v", "p", "Z", "Y", "x", "y"):
                assert data[key].shape == (8, 16)
                assert np.all(np.isfinite(data[key]))
            assert data["history_t"].ndim == 1
            assert data["history_dt"].shape == data["history_t"].shape
            assert data["cfg_nx"] == 16
            assert data["cfg_ny"] == 8
            for key in (
                "cfg_dx",
                "cfg_dy",
                "cfg_reynolds",
                "cfg_prandtl",
                "cfg_diffusivity",
                "cfg_cs",
            ):
                assert key in data
                assert np.isfinite(data[key])
        finally:
            data.close()


def _run_tests():
    test_run_debug_writes_npz_and_finite_summary()


if __name__ == "__main__":
    _run_tests()
