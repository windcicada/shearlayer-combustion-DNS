from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mom_shear_layer_validation.tcr_cd_kappa_sensitivity import (
    apply_oracle_local_cd,
    compute_omega_kappa_target,
    recompute_tcr_with_lambda,
)


def test_omega_kappa_is_zero_when_dns_equals_initial_source():
    theta = 2.0
    psr = np.array([1.0])
    esf0 = np.array([3.0])
    dns = np.array([3.0])

    result = compute_omega_kappa_target(dns, esf0, psr, theta)

    assert np.allclose(result["kappa_omega"], [0.0])
    assert result["status"][0] == "valid"
    assert not result["omega_kappa_invalid"][0]


def test_omega_kappa_recovers_input_kappa_from_reaction_source():
    theta = 2.0
    kappa = np.array([0.125, 0.512])
    factor = np.exp(-theta * np.cbrt(kappa))
    psr = np.array([1.0, 2.0])
    esf0 = np.array([5.0, 8.0])
    dns = psr + factor * (esf0 - psr)

    result = compute_omega_kappa_target(dns, esf0, psr, theta)

    assert np.allclose(result["kappa_omega"], kappa)
    assert np.all(result["status"] == "valid")


def test_omega_kappa_marks_targets_stronger_than_iem_invalid():
    theta = 2.0
    psr = np.array([1.0])
    esf0 = np.array([5.0])
    factor_below_iem = np.exp(-theta) * 0.5
    dns = psr + factor_below_iem * (esf0 - psr)

    result = compute_omega_kappa_target(dns, esf0, psr, theta)

    assert np.isnan(result["kappa_omega"][0])
    assert result["omega_kappa_invalid"][0]
    assert result["status"][0] == "requires_stronger_than_iem"


def test_tcr_variance_decreases_monotonically_with_lambda_c():
    esf0 = np.array([1.0, 2.0, 3.0])
    kappa = np.array([0.125, 0.216, 0.512])
    low = recompute_tcr_with_lambda(esf0, theta=2.0, kappa=kappa, lambda_c=0.5)
    high = recompute_tcr_with_lambda(esf0, theta=2.0, kappa=kappa, lambda_c=1.5)

    assert np.all(high < low)


def test_oracle_local_cd_keeps_raw_tcr_fields_unchanged():
    fields = {
        "tcr_zvar": np.array([0.2, 0.3, 0.4]),
        "tcr_s": np.array([1.0, 2.0, 3.0]),
        "esf0_zvar": np.array([0.8, 0.9, 1.0]),
        "kappa": np.array([0.125, 0.216, 0.512]),
    }
    mask = np.array([True, False, True])

    result = apply_oracle_local_cd(fields, theta=2.0, lambda_c=0.5, mask=mask)

    assert np.allclose(result["tcr_zvar"], fields["tcr_zvar"])
    assert np.allclose(result["tcr_s"], fields["tcr_s"])
    assert "oracle_local_cd_zvar" in result
    assert result["oracle_local_cd_note"].startswith("diagnostic only")


if __name__ == "__main__":
    tests = [
        test_omega_kappa_is_zero_when_dns_equals_initial_source,
        test_omega_kappa_recovers_input_kappa_from_reaction_source,
        test_omega_kappa_marks_targets_stronger_than_iem_invalid,
        test_tcr_variance_decreases_monotonically_with_lambda_c,
        test_oracle_local_cd_keeps_raw_tcr_fields_unchanged,
    ]
    for test in tests:
        test()
    print("test_tcr_cd_kappa_sensitivity.py passed")
