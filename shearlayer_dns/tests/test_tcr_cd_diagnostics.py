from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mom_shear_layer_validation.tcr_cd_diagnostics import (
    attach_dns_calibrated_diagnostic,
    classify_variance_points,
    compute_variance_error_band,
    compute_variance_kappa_target,
    invert_optimal_theta,
)


def test_points_inside_error_band_are_not_overmixed():
    dns = np.array([1.0])
    esf0 = np.array([0.96])
    iem = np.array([0.90])
    tcr = np.array([0.94])
    kappa = np.array([0.5])
    band = compute_variance_error_band(dns, relative=0.10, p95_fraction=0.02)

    result = classify_variance_points(dns, esf0, iem, tcr, kappa, band=band)

    assert result["labels"][0] == "within_band"
    assert not result["masks"]["tcr_overmixed_iem_like"][0]


def test_large_low_tcr_error_close_to_iem_is_overmixed():
    dns = np.array([1.0])
    esf0 = np.array([1.2])
    iem = np.array([0.35])
    tcr = np.array([0.40])
    kappa = np.array([0.4])
    band = compute_variance_error_band(dns, relative=0.10, p95_fraction=0.02)

    result = classify_variance_points(dns, esf0, iem, tcr, kappa, band=band)

    assert result["labels"][0] == "tcr_overmixed_iem_like"
    assert result["masks"]["tcr_overmixed_iem_like"][0]


def test_theta_inversion_ignores_initial_pdf_not_above_dns_band():
    dns = np.array([1.0, 1.0])
    esf0 = np.array([1.05, 1.50])
    kappa = np.array([0.25, 0.25])
    band = compute_variance_error_band(dns, relative=0.10, p95_fraction=0.02)

    result = invert_optimal_theta(esf0, dns, kappa, theta_current=2.0, band=band)

    assert np.isnan(result["theta_opt_iem"][0])
    assert np.isnan(result["theta_opt_tcr"][0])
    assert np.isfinite(result["theta_opt_iem"][1])
    assert np.isfinite(result["theta_opt_tcr"][1])
    assert result["r_c"][1] > 0.0


def test_variance_kappa_target_flags_values_outside_unit_interval():
    dns = np.array([1.0, 1.0])
    esf0 = np.array([1.20, 4.00])
    band = np.array([0.05, 0.05])

    result = compute_variance_kappa_target(esf0, dns, theta=0.5, band=band)

    assert np.isfinite(result["kappa_sigma"][0])
    assert not result["variance_kappa_invalid"][0]
    assert result["kappa_sigma"][1] > 1.0
    assert result["variance_kappa_invalid"][1]


def test_dns_calibrated_diagnostic_does_not_overwrite_original_tcr():
    base = {
        "tcr_zvar": np.array([0.2, 0.3]),
        "dns_zvar": np.array([0.25, 0.35]),
    }
    oracle = np.array([0.24, 0.34])

    result = attach_dns_calibrated_diagnostic(base, oracle)

    assert np.allclose(result["tcr_zvar"], base["tcr_zvar"])
    assert np.allclose(result["dns_calibrated_tcr_zvar"], oracle)
    assert "oracle_note" in result


if __name__ == "__main__":
    tests = [
        test_points_inside_error_band_are_not_overmixed,
        test_large_low_tcr_error_close_to_iem_is_overmixed,
        test_theta_inversion_ignores_initial_pdf_not_above_dns_band,
        test_variance_kappa_target_flags_values_outside_unit_interval,
        test_dns_calibrated_diagnostic_does_not_overwrite_original_tcr,
    ]
    for test in tests:
        test()
    print("test_tcr_cd_diagnostics.py passed")
