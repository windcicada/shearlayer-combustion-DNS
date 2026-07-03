"""Smoke test for local debug plotting outputs.

Run directly with:

    python mom_shear_layer_validation/tests/test_plotting_outputs.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_plot_local_debug_writes_png_outputs():
    from mom_shear_layer_validation.plotting import plot_local_debug
    from mom_shear_layer_validation.run_local_debug import run_debug

    with tempfile.TemporaryDirectory(prefix="mom_plotting_") as tmpdir:
        tmp_path = Path(tmpdir)
        summary = run_debug(output_dir=tmp_path, nx=16, ny=8, t_end=0.02, max_steps=20)
        figures = plot_local_debug(
            npz_path=summary["npz_path"],
            output_dir=tmp_path / "figures",
        )["figures"]

        expected = {
            tmp_path / "figures" / "local_debug_fields.png",
            tmp_path / "figures" / "local_debug_history.png",
        }
        assert set(Path(path) for path in figures) == expected

        for figure_path in expected:
            assert figure_path.exists()
            assert figure_path.stat().st_size > 1000


def test_plot_local_debug_uses_local_diagnostic_field_order():
    import matplotlib.pyplot as plt
    import numpy as np

    from mom_shear_layer_validation.config import CaseConfig
    from mom_shear_layer_validation.smagorinsky import smagorinsky_mu_t
    from mom_shear_layer_validation.viscous import physical_mu
    import mom_shear_layer_validation.plotting as plotting

    with tempfile.TemporaryDirectory(prefix="mom_plotting_fields_") as tmpdir:
        tmp_path = Path(tmpdir)
        x = np.linspace(0.0, 1.0, 5)
        y = np.linspace(-0.5, 0.5, 4)
        xx, yy = np.meshgrid(x, y)
        z = np.clip(xx, 0.0, 1.0)
        yvar = np.clip(0.5 + yy, 0.0, 1.0)
        rho = np.ones_like(z)
        u = yy * yy + xx
        v = 0.25 * yy
        npz_path = tmp_path / "debug_fields.npz"
        np.savez(
            npz_path,
            x=x,
            y=y,
            Z=z,
            Y=yvar,
            u=u,
            v=v,
            rho=rho,
            p=np.ones_like(z),
            history_t=np.array([0.0, 0.1]),
            history_dt=np.array([0.01, 0.02]),
            cfg_dx=0.25,
            cfg_dy=1.0 / 3.0,
            cfg_reynolds=500.0,
            cfg_cs=0.2,
        )

        captured = []
        original_plot_field = plotting._plot_field

        def capture_plot_field(ax, x_values, y_values, values, title, **kwargs):
            captured.append((np.asarray(values), title, kwargs))
            return ax.imshow(values)

        plotting._plot_field = capture_plot_field
        try:
            plotting.plot_local_debug(npz_path=npz_path, output_dir=tmp_path / "figures")
        finally:
            plotting._plot_field = original_plot_field
            plt.close("all")

        cfg = CaseConfig(reynolds=500.0, cs=0.2)
        expected_mu_ratio = smagorinsky_mu_t(rho, u, v, dx=0.25, dy=1.0 / 3.0, cs=0.2) / physical_mu(cfg)

        assert [title for _, title, _ in captured[:4]] == [
            "local debug diagnostic Z",
            "local debug diagnostic Y",
            "local debug diagnostic Z(1-Z)",
            "local debug diagnostic mu_t/mu",
        ]
        np.testing.assert_allclose(captured[0][0], z)
        np.testing.assert_allclose(captured[1][0], yvar)
        np.testing.assert_allclose(captured[2][0], z * (1.0 - z))
        np.testing.assert_allclose(captured[3][0], expected_mu_ratio)
        assert captured[0][2]["vmin"] == 0.0
        assert captured[0][2]["vmax"] == 1.0
        assert captured[2][2]["vmax"] == 0.25
        assert captured[3][2]["vmin"] == 0.0


def _run_tests():
    test_plot_local_debug_writes_png_outputs()
    test_plot_local_debug_uses_local_diagnostic_field_order()


if __name__ == "__main__":
    _run_tests()
