from pathlib import Path
import sys
import tempfile

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mom_shear_layer_validation.config import CaseConfig
from mom_shear_layer_validation.grid import make_grid
from mom_shear_layer_validation.initial import mom_reproduction_primitive
from mom_shear_layer_validation.scale_constrained_prior import (
    compute_acceptance_metrics,
    compute_physical_scale_diagnostics,
    compare_iem_tcr_blocks,
    make_prior_figures,
    radial_spectrum,
    recommend_dns_and_les_scales,
)


def _small_cfg():
    return CaseConfig(
        case_family="mom_reproduction",
        track_z2=True,
        reaction_source=True,
        viscous_terms=True,
        heat_diffusion=True,
        nx=48,
        ny=32,
        lx=24.0,
        y_min=-8.0,
        y_max=8.0,
        reynolds=600.0,
        prandtl=0.75,
        scalar_schmidt=1.0,
    )


def _small_fields(cfg):
    rho, u, v, p, temperature, z, yvar, z2 = mom_reproduction_primitive(
        cfg, perturbation_amplitude=0.0
    )
    x_grid, y_grid = make_grid(cfg)
    return {
        "x": x_grid[0],
        "y": y_grid[:, 0],
        "rho": rho,
        "u": u,
        "v": v,
        "p": p,
        "T": temperature,
        "Z": z,
        "Y": yvar,
        "Z2": z2,
        "Zvar": z2 - z * z,
    }


def test_scale_diagnostics_return_positive_inner_scales():
    cfg = _small_cfg()
    fields = _small_fields(cfg)
    diagnostics = compute_physical_scale_diagnostics(fields, cfg)

    assert diagnostics["epsilon"].shape == fields["Z"].shape
    assert diagnostics["chi_Z"].shape == fields["Z"].shape
    assert np.nanmax(diagnostics["epsilon"]) > 0.0
    assert np.nanmin(diagnostics["eta_K"][diagnostics["active_mask"]]) > 0.0
    assert np.nanmin(diagnostics["eta_B"][diagnostics["active_mask"]]) > 0.0
    assert diagnostics["reaction_thickness_min"] > 0.0


def test_spectrum_and_scale_recommendations_are_physics_based():
    cfg = _small_cfg()
    fields = _small_fields(cfg)
    spectrum = radial_spectrum(fields["u"] - fields["u"].mean(), cfg.dx, cfg.dy)
    diagnostics = compute_physical_scale_diagnostics(fields, cfg)
    recommendation = recommend_dns_and_les_scales(fields, cfg, diagnostics)

    assert spectrum["k"].ndim == 1
    assert spectrum["energy"].shape == spectrum["k"].shape
    assert recommendation["dns"]["dx_target"] > 0.0
    assert "eta_K_p05" in recommendation["dns"]
    assert len(recommendation["les_candidates"]) == 3
    assert {row["energy_fraction"] for row in recommendation["les_candidates"]} == {
        0.8,
        0.9,
        0.95,
    }


def test_iem_tcr_block_comparison_returns_error_maps():
    cfg = _small_cfg()
    fields = _small_fields(cfg)
    result = compare_iem_tcr_blocks(fields, cfg, block_x=8, block_y=8, theta=0.8, eta=0.25)

    assert result["x_les"].shape == result["s_ref"].shape
    assert result["s_iem"].shape == result["s_ref"].shape
    assert result["s_tcr"].shape == result["s_ref"].shape
    assert result["advantage_s"].shape == result["s_ref"].shape
    assert result["active_mask"].dtype == bool


def test_acceptance_metrics_report_tcr_improvement_rules():
    comparison = {
        "reaction_mask": np.array([[True, True, False]]),
        "s_ref": np.array([[1.0, 2.0, 10.0]]),
        "s_iem": np.array([[2.0, 3.0, 10.0]]),
        "s_tcr": np.array([[1.5, 1.5, 10.0]]),
        "zvar": np.array([[1.0, 2.0, 10.0]]),
        "zvar_iem": np.array([[2.0, 3.0, 10.0]]),
        "zvar_tcr": np.array([[1.4, 1.6, 10.0]]),
    }

    metrics = compute_acceptance_metrics(comparison, reference_label="DNS_reference")

    assert np.isclose(metrics["R_s"], np.sqrt(0.5) / np.sqrt(2.0))
    assert metrics["R_s"] < 1.0
    assert metrics["R_zvar"] < 1.0
    assert metrics["passes_acceptance"] is True
    assert metrics["conclusion_allowed"] is True


def test_prior_figures_are_written_for_paper_group():
    cfg = _small_cfg()
    fields = _small_fields(cfg)
    diagnostics = compute_physical_scale_diagnostics(fields, cfg)
    recommendation = recommend_dns_and_les_scales(fields, cfg, diagnostics)
    comparison = compare_iem_tcr_blocks(fields, cfg, block_x=8, block_y=8, theta=0.8, eta=0.25)

    with tempfile.TemporaryDirectory() as tmp:
        paths = make_prior_figures(
            fields,
            cfg,
            diagnostics,
            recommendation,
            comparison,
            Path(tmp),
        )

        expected = {
            "baseline_four_panel",
            "spectral_scale_argument",
            "scale_adequacy_histograms",
            "method_error_maps",
            "profile_comparison",
            "zvar_scatter",
            "reaction_rate_scatter",
        }
        assert expected <= set(paths)
        for key in expected:
            assert paths[key].exists()


if __name__ == "__main__":
    test_scale_diagnostics_return_positive_inner_scales()
    test_spectrum_and_scale_recommendations_are_physics_based()
    test_iem_tcr_block_comparison_returns_error_maps()
    test_acceptance_metrics_report_tcr_improvement_rules()
    test_prior_figures_are_written_for_paper_group()
    print("test_scale_constrained_prior.py passed")
