from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mom_shear_layer_validation.ms_tcr_physo import (
    FEATURE_NAMES,
    apply_additive_ms_tcr,
    apply_multiplicative_ms_tcr,
    build_feature_table,
    compute_oracle_a_star,
    update_moments_with_unified_a,
)


def _toy_fields():
    return {
        "dns_zbar": np.array([[0.4, 0.6], [0.5, 0.7]]),
        "dns_ybar": np.array([[0.3, 0.5], [0.4, 0.2]]),
        "dns_zvar": np.array([[0.02, 0.03], [0.04, 0.01]]),
        "dns_yvar": np.array([[0.03, 0.02], [0.05, 0.015]]),
        "dns_zycov": np.array([[0.005, -0.004], [0.002, 0.001]]),
        "dns_sref": np.array([[0.03, 0.04], [0.06, 0.02]]),
        "esf0_zvar": np.array([[0.06, 0.08], [0.09, 0.04]]),
        "esf0_yvar": np.array([[0.07, 0.05], [0.10, 0.03]]),
        "esf0_zycov": np.array([[0.01, -0.008], [0.006, 0.004]]),
        "s_psr": np.array([[0.02, 0.03], [0.05, 0.018]]),
        "kappa": np.array([[0.125, 0.216], [0.512, 0.343]]),
        "gamma_t": np.ones((2, 2)) * 0.1,
        "rho_bar": np.ones((2, 2)),
        "x_les": np.array([[0.0, 1.0], [0.0, 1.0]]),
        "y_les": np.array([[0.0, 0.0], [1.0, 1.0]]),
        "reaction_mask": np.ones((2, 2), dtype=bool),
    }


def test_feature_table_uses_only_model_inputs_not_dns_targets():
    fields = _toy_fields()
    a_star = np.full((2, 2), 0.4)
    table = build_feature_table(fields, theta=2.0, a_star=a_star, scale_label="toy")

    forbidden = {"dns_zvar", "dns_yvar", "dns_sref", "kappa_sigma", "kappa_omega"}
    assert forbidden.isdisjoint(FEATURE_NAMES)
    assert table["X"].shape[0] == len(FEATURE_NAMES)
    assert np.all(np.isfinite(table["X"]))
    assert np.all(np.isfinite(table["target_mult"]))
    assert np.all(np.isfinite(table["target_add"]))


def test_oracle_a_star_stays_bounded_and_finite():
    fields = _toy_fields()
    result = compute_oracle_a_star(fields, theta=2.0, n_grid=101, w_regularization=0.05)

    assert result["a_star"].shape == fields["dns_zvar"].shape
    assert np.all(result["a_star"] >= 0.0)
    assert np.all(result["a_star"] <= 1.0)
    assert np.all(np.isfinite(result["objective_min"]))


def test_unified_a_updates_all_moments_with_same_factor_and_preserves_covariance_bound():
    fields = _toy_fields()
    a_ms = np.array([[0.2, 0.4], [0.6, 0.8]])
    updated = update_moments_with_unified_a(fields, theta=2.0, a_ms=a_ms)

    factor = np.exp(-2.0 * a_ms)
    assert np.allclose(updated["zvar"], fields["esf0_zvar"] * factor)
    assert np.allclose(updated["yvar"], fields["esf0_yvar"] * factor)
    assert np.allclose(updated["zycov"], fields["esf0_zycov"] * factor)
    assert np.all(updated["zvar"] >= 0.0)
    assert np.all(updated["yvar"] >= 0.0)
    assert np.all(np.abs(updated["zycov"]) <= np.sqrt(updated["zvar"] * updated["yvar"]) + 1e-12)


def test_multiplicative_and_additive_models_clip_to_unit_interval():
    a_tcr = np.array([0.0, 0.2, 0.8, 1.0])
    mult = apply_multiplicative_ms_tcr(a_tcr, np.array([-1.0, 0.5, 2.0, 10.0]))
    add = apply_additive_ms_tcr(a_tcr, np.array([-2.0, -0.1, 0.4, 2.0]))

    assert np.all(mult >= 0.0)
    assert np.all(mult <= 1.0)
    assert np.all(add >= 0.0)
    assert np.all(add <= 1.0)


if __name__ == "__main__":
    tests = [
        test_feature_table_uses_only_model_inputs_not_dns_targets,
        test_oracle_a_star_stays_bounded_and_finite,
        test_unified_a_updates_all_moments_with_same_factor_and_preserves_covariance_bound,
        test_multiplicative_and_additive_models_clip_to_unit_interval,
    ]
    for test in tests:
        test()
    print("test_ms_tcr_physo.py passed")
