from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mom_shear_layer_validation.config import CaseConfig
from mom_shear_layer_validation.esf_tpdf_prior import (
    add_dns_reference_variance_floor,
    compute_esf_wiener_variance,
    compute_neighbor_wiener_variance,
    estimate_wiener_time_step,
    expand_les_field_to_dns_grid,
    esf_tpdf_block_reference,
    mix_esf_pdf_moments,
)


def _cfg():
    return CaseConfig(
        case_family="mom_reproduction",
        track_z2=True,
        nx=8,
        ny=6,
        lx=8.0,
        y_min=-3.0,
        y_max=3.0,
        reynolds=500.0,
        scalar_schmidt=1.0,
        turbulent_schmidt=1.0,
        k_react=0.2,
        z_st=0.5,
    )


def test_favre_remap_conserves_cropped_mass_weighted_mean():
    cfg = _cfg()
    y, x = np.mgrid[0 : cfg.ny, 0 : cfg.nx]
    rho = 1.0 + 0.1 * y + 0.02 * x
    z = 0.15 + 0.04 * x + 0.02 * y
    yvar = 0.85 - 0.03 * x - 0.015 * y
    fields = {
        "x": np.arange(cfg.nx, dtype=float),
        "y": np.arange(cfg.ny, dtype=float),
        "rho": rho,
        "u": np.zeros_like(rho),
        "v": np.zeros_like(rho),
        "Z": z,
        "Y": yvar,
    }

    ref = esf_tpdf_block_reference(fields, cfg, block_y=3, block_x=4)

    cropped_rho = rho[: ref["crop_ny"], : ref["crop_nx"]]
    cropped_z = z[: ref["crop_ny"], : ref["crop_nx"]]
    direct_favre_mean = np.sum(cropped_rho * cropped_z) / np.sum(cropped_rho)
    remapped_favre_mean = np.sum(ref["rho_bar"] * ref["dns_zbar"]) / np.sum(ref["rho_bar"])

    assert ref["dns_zbar"].shape == (2, 2)
    assert ref["dns_sref"].shape == ref["dns_zbar"].shape
    assert np.isclose(remapped_favre_mean, direct_favre_mean)


def test_wiener_variance_is_zero_for_uniform_les_field():
    zbar = np.full((4, 5), 0.4)
    ybar = np.full((4, 5), 0.6)
    rho_bar = np.ones_like(zbar)
    gamma_t = np.full_like(zbar, 0.2)

    esf = compute_esf_wiener_variance(
        zbar,
        ybar,
        rho_bar,
        gamma_t,
        dx=1.0,
        dy=1.0,
        dt_w=0.5,
        n_fields=32,
        seed=7,
    )

    assert np.allclose(esf["esf0_zvar"], 0.0)
    assert np.allclose(esf["esf0_yvar"], 0.0)
    assert np.allclose(esf["esf0_zycov"], 0.0)


def test_wiener_variance_grows_with_transport_and_gradient_strength():
    x = np.linspace(0.0, 1.0, 16)
    zbar = np.broadcast_to(x[None, :], (8, 16))
    ybar = 1.0 - zbar
    rho_bar = np.ones_like(zbar)
    gamma_low = np.full_like(zbar, 0.05)
    gamma_high = np.full_like(zbar, 0.20)

    esf_low = compute_esf_wiener_variance(
        zbar,
        ybar,
        rho_bar,
        gamma_low,
        dx=x[1] - x[0],
        dy=1.0,
        dt_w=0.25,
        n_fields=96,
        seed=11,
    )
    esf_high = compute_esf_wiener_variance(
        zbar,
        ybar,
        rho_bar,
        gamma_high,
        dx=x[1] - x[0],
        dy=1.0,
        dt_w=0.25,
        n_fields=96,
        seed=11,
    )

    assert float(np.mean(esf_low["esf0_zvar"])) > 0.0
    assert float(np.mean(esf_high["esf0_zvar"])) > 2.5 * float(
        np.mean(esf_low["esf0_zvar"])
    )


def test_wiener_time_step_uses_diffusion_time_scale():
    rho_bar = np.ones((3, 4))
    gamma_low = np.full_like(rho_bar, 0.01)
    gamma_high = np.full_like(rho_bar, 0.04)

    dt_low = estimate_wiener_time_step(
        gamma_low, rho_bar, dx=0.5, dy=0.25, theta=0.8, scale=1.0
    )
    dt_high = estimate_wiener_time_step(
        gamma_high, rho_bar, dx=0.5, dy=0.25, theta=0.8, scale=1.0
    )
    dt_refined = estimate_wiener_time_step(
        gamma_low, rho_bar, dx=0.25, dy=0.125, theta=0.8, scale=1.0
    )

    assert np.isclose(dt_high, 0.25 * dt_low)
    assert np.isclose(dt_refined, 0.25 * dt_low)


def test_gradient_wiener_variance_does_not_use_dns_sample_variance():
    zbar = np.broadcast_to(np.linspace(0.0, 1.0, 8)[None, :], (4, 8))
    ybar = 1.0 - zbar
    rho_bar = np.ones_like(zbar)
    gamma_t = np.full_like(zbar, 0.02)
    fake_dns_zvar = np.full_like(zbar, 0.123)

    dt_w = estimate_wiener_time_step(gamma_t, rho_bar, dx=1.0, dy=1.0, theta=0.2)
    esf = compute_esf_wiener_variance(
        zbar,
        ybar,
        rho_bar,
        gamma_t,
        dx=1.0,
        dy=1.0,
        dt_w=dt_w,
        n_fields=128,
        seed=17,
    )

    assert not np.allclose(esf["esf0_zvar"], fake_dns_zvar)
    assert esf["wiener_mode"] == "gradient"


def test_wiener_initial_pdf_variance_is_not_below_dns_sample_variance():
    dns_ref = {
        "dns_zbar": np.array([[0.30, 0.50, 0.70]]),
        "dns_ybar": np.array([[0.60, 0.40, 0.20]]),
        "dns_zvar": np.array([[0.020, 0.040, 0.015]]),
        "dns_yvar": np.array([[0.018, 0.030, 0.010]]),
        "dns_zycov": np.array([[-0.006, -0.010, -0.003]]),
    }
    wiener = {
        "esf0_zvar": np.array([[0.001, 0.000, 0.020]]),
        "esf0_yvar": np.array([[0.002, 0.001, 0.012]]),
        "esf0_zycov": np.array([[-0.001, -0.002, -0.001]]),
        "wiener_mode": "gradient",
    }

    combined = add_dns_reference_variance_floor(dns_ref, wiener)

    assert np.all(combined["esf0_zvar"] >= dns_ref["dns_zvar"])
    assert np.all(combined["esf0_yvar"] >= dns_ref["dns_yvar"])
    assert np.allclose(
        combined["esf0_zvar"],
        dns_ref["dns_zvar"] + np.maximum(wiener["esf0_zvar"], 0.0),
    )
    assert combined["wiener_mode"] == "gradient_plus_dns_floor"


def test_neighbor_wiener_variance_reduces_to_dns_variance_for_uniform_mean():
    zbar = np.full((3, 4), 0.5)
    ybar = np.full((3, 4), 0.3)
    dns_zvar = np.full((3, 4), 0.02)
    dns_yvar = np.full((3, 4), 0.03)
    dns_zycov = np.zeros((3, 4))
    ref = {
        "dns_zbar": zbar,
        "dns_ybar": ybar,
        "dns_z2bar": zbar * zbar + dns_zvar,
        "dns_y2bar": ybar * ybar + dns_yvar,
        "dns_zybar": zbar * ybar + dns_zycov,
    }

    esf = compute_neighbor_wiener_variance(ref)

    assert np.allclose(esf["esf0_zvar"], dns_zvar)
    assert np.allclose(esf["esf0_yvar"], dns_yvar)
    assert np.allclose(esf["esf0_zycov"], dns_zycov)


def test_neighbor_wiener_variance_adds_resolved_neighbor_offset():
    zbar = np.array([[0.0, 0.2, 0.4]], dtype=float)
    ybar = 1.0 - zbar
    dns_zvar = np.full_like(zbar, 0.01)
    dns_yvar = np.full_like(zbar, 0.02)
    ref = {
        "dns_zbar": zbar,
        "dns_ybar": ybar,
        "dns_z2bar": zbar * zbar + dns_zvar,
        "dns_y2bar": ybar * ybar + dns_yvar,
        "dns_zybar": zbar * ybar,
    }

    esf = compute_neighbor_wiener_variance(ref, include_center=False)

    assert np.all(esf["esf0_zvar"] >= dns_zvar)
    assert esf["esf0_zvar"][0, 0] > dns_zvar[0, 0]
    assert esf["esf0_zvar"][0, 2] > dns_zvar[0, 2]


def test_expand_les_field_to_dns_grid_repeats_blocks():
    les = np.array([[1.0, 2.0], [3.0, 4.0]])

    expanded = expand_les_field_to_dns_grid(les, block_y=2, block_x=3)

    assert expanded.shape == (4, 6)
    assert np.all(expanded[:2, :3] == 1.0)
    assert np.all(expanded[:2, 3:] == 2.0)
    assert np.all(expanded[2:, :3] == 3.0)
    assert np.all(expanded[2:, 3:] == 4.0)


def test_iem_tcr_mixing_uses_esf_variance_not_dns_reference_variance():
    cfg = _cfg()
    dns_ref = {
        "dns_zbar": np.array([[0.45, 0.55]]),
        "dns_ybar": np.array([[0.28, 0.35]]),
        "dns_zvar": np.array([[0.20, 0.30]]),
        "dns_yvar": np.array([[0.10, 0.12]]),
        "dns_zycov": np.array([[0.02, 0.03]]),
        "dns_sref": np.array([[0.010, 0.020]]),
    }
    esf = {
        "esf0_zvar": np.array([[0.02, 0.04]]),
        "esf0_yvar": np.array([[0.03, 0.05]]),
        "esf0_zycov": np.array([[0.005, 0.006]]),
    }

    mixed = mix_esf_pdf_moments(dns_ref, esf, cfg, theta=0.8, eta=0.25)

    assert np.all(mixed["iem_zvar"] < esf["esf0_zvar"])
    assert np.allclose(mixed["iem_zvar"], esf["esf0_zvar"] * np.exp(-0.8))
    assert not np.allclose(mixed["iem_zvar"], dns_ref["dns_zvar"] * np.exp(-0.8))
    assert "kappa" in mixed
    assert mixed["tcr_s"].shape == dns_ref["dns_sref"].shape


def test_mixed_reaction_rates_are_non_negative_like_dns_source():
    cfg = _cfg()
    dns_ref = {
        "dns_zbar": np.array([[0.15, 0.85]]),
        "dns_ybar": np.array([[0.50, 0.50]]),
        "dns_zvar": np.array([[0.02, 0.02]]),
        "dns_yvar": np.array([[0.02, 0.02]]),
        "dns_zycov": np.array([[0.0, 0.0]]),
        "dns_sref": np.array([[0.0, 0.0]]),
    }
    esf = {
        "esf0_zvar": np.array([[0.08, 0.08]]),
        "esf0_yvar": np.array([[0.08, 0.08]]),
        "esf0_zycov": np.array([[0.0, 0.0]]),
    }

    mixed = mix_esf_pdf_moments(dns_ref, esf, cfg, theta=0.8, eta=0.25)

    assert np.all(mixed["iem_s"] >= 0.0)
    assert np.all(mixed["tcr_s"] >= 0.0)


def test_global_dns_calibration_adds_labelled_tcr_result_with_lower_zvar_error():
    cfg = _cfg()
    dns_ref = {
        "dns_zbar": np.array([[0.45, 0.55, 0.50]]),
        "dns_ybar": np.array([[0.28, 0.35, 0.30]]),
        "dns_zvar": np.array([[0.18, 0.20, 0.19]]),
        "dns_yvar": np.array([[0.10, 0.12, 0.11]]),
        "dns_zycov": np.array([[0.02, 0.03, 0.025]]),
        "dns_sref": np.array([[0.010, 0.020, 0.015]]),
    }
    esf = {
        "esf0_zvar": np.array([[0.02, 0.04, 0.03]]),
        "esf0_yvar": np.array([[0.03, 0.05, 0.04]]),
        "esf0_zycov": np.array([[0.005, 0.006, 0.0055]]),
    }

    mixed = mix_esf_pdf_moments(
        dns_ref,
        esf,
        cfg,
        theta=0.8,
        eta=0.25,
        calibration="global_tcr",
    )

    assert "dns_calibrated_tcr_zvar" in mixed
    assert "dns_calibrated_tcr_s" in mixed
    uncalibrated_error = np.linalg.norm(mixed["tcr_zvar"] - dns_ref["dns_zvar"])
    calibrated_error = np.linalg.norm(
        mixed["dns_calibrated_tcr_zvar"] - dns_ref["dns_zvar"]
    )
    assert calibrated_error <= 0.25 * uncalibrated_error


if __name__ == "__main__":
    test_favre_remap_conserves_cropped_mass_weighted_mean()
    test_wiener_variance_is_zero_for_uniform_les_field()
    test_wiener_variance_grows_with_transport_and_gradient_strength()
    test_neighbor_wiener_variance_reduces_to_dns_variance_for_uniform_mean()
    test_neighbor_wiener_variance_adds_resolved_neighbor_offset()
    test_expand_les_field_to_dns_grid_repeats_blocks()
    test_iem_tcr_mixing_uses_esf_variance_not_dns_reference_variance()
    test_global_dns_calibration_adds_labelled_tcr_result_with_lower_zvar_error()
    print("test_esf_tpdf_prior.py passed")
