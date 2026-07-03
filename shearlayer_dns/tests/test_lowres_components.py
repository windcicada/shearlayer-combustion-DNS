"""Low-resolution component tests for phase 2A-1 utilities.

Run directly with:

    python mom_shear_layer_validation/tests/test_lowres_components.py
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _require(module_name: str, *names: str):
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise AssertionError(f"Missing module {module_name}: {exc}") from exc

    loaded = []
    for name in names:
        if not hasattr(module, name):
            raise AssertionError(f"Missing API {module_name}.{name}")
        loaded.append(getattr(module, name))
    return loaded[0] if len(loaded) == 1 else tuple(loaded)


def _assert_raises(expected_exc, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except expected_exc:
        return
    except Exception as exc:
        raise AssertionError(
            f"Expected {expected_exc.__name__}, got {type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(f"Expected {expected_exc.__name__}")


def test_initial_conservative_has_valid_shape_and_bounds():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    initial_conservative = _require(
        "mom_shear_layer_validation.initial", "initial_conservative"
    )
    conservative_to_primitive = _require(
        "mom_shear_layer_validation.eos", "conservative_to_primitive"
    )

    cfg = CaseConfig(nx=9, ny=7, lx=3.0, y_min=-2.0, y_max=2.0)
    U = initial_conservative(cfg, perturbation_amplitude=0.0)
    assert U.shape == (6, cfg.ny, cfg.nx)

    rho, _u, _v, p, z, yvar = conservative_to_primitive(U, cfg)
    assert np.all(rho > 0.0)
    assert np.all(p > 0.0)
    assert np.all((0.0 <= z) & (z <= 1.0))
    assert np.all((0.0 <= yvar) & (yvar <= 1.0))


def test_zero_perturbation_is_x_constant_with_zero_v():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    initial_primitive = _require("mom_shear_layer_validation.initial", "initial_primitive")

    cfg = CaseConfig(nx=10, ny=6, lx=4.0, y_min=-1.5, y_max=1.5)
    _rho, u, v, _p, _z, _yvar = initial_primitive(cfg, perturbation_amplitude=0.0)

    np.testing.assert_allclose(u, np.repeat(u[:, :1], cfg.nx, axis=1), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(v, 0.0, rtol=0.0, atol=0.0)


def test_positive_perturbation_is_reproducible_for_same_seed():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    initial_primitive = _require("mom_shear_layer_validation.initial", "initial_primitive")

    cfg = CaseConfig(nx=12, ny=8, lx=5.0, y_min=-2.0, y_max=2.0, random_seed=123)
    first = initial_primitive(cfg, perturbation_amplitude=0.2)
    second = initial_primitive(cfg, perturbation_amplitude=0.2)

    for a, b in zip(first, second):
        np.testing.assert_allclose(a, b, rtol=0.0, atol=0.0)
        assert np.all(np.isfinite(a))
    rho, _u, _v, p, z, yvar = first
    assert np.all(rho > 0.0)
    assert np.all(p > 0.0)
    assert np.all((0.0 <= z) & (z <= 1.0))
    assert np.all((0.0 <= yvar) & (yvar <= 1.0))
    assert np.any(np.abs(first[2]) > 0.0)


def test_primitive_to_conservative_rejects_invalid_density_and_pressure():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    primitive_to_conservative = _require(
        "mom_shear_layer_validation.eos", "primitive_to_conservative"
    )

    cfg = CaseConfig(nx=2, ny=2)
    shape = (cfg.ny, cfg.nx)
    rho = np.ones(shape)
    u = np.zeros(shape)
    v = np.zeros(shape)
    p = np.ones(shape)
    z = np.full(shape, 0.5)
    yvar = np.full(shape, 0.25)

    for bad_rho in (0.0, -1.0, np.nan, np.inf):
        test_rho = rho.copy()
        test_rho[0, 0] = bad_rho
        _assert_raises(
            ValueError, primitive_to_conservative, test_rho, u, v, p, z, yvar, cfg
        )

    for bad_p in (0.0, -1.0, np.nan, np.inf):
        test_p = p.copy()
        test_p[0, 0] = bad_p
        _assert_raises(
            ValueError, primitive_to_conservative, rho, u, v, test_p, z, yvar, cfg
        )


def test_conservative_to_primitive_rejects_invalid_state():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    primitive_to_conservative, conservative_to_primitive = _require(
        "mom_shear_layer_validation.eos",
        "primitive_to_conservative",
        "conservative_to_primitive",
    )

    cfg = CaseConfig(nx=2, ny=2)
    shape = (cfg.ny, cfg.nx)
    U = primitive_to_conservative(
        np.ones(shape),
        np.zeros(shape),
        np.zeros(shape),
        np.ones(shape),
        np.full(shape, 0.5),
        np.full(shape, 0.25),
        cfg,
    )

    bad_u = U.copy()
    bad_u[1, 0, 0] = np.nan
    _assert_raises(ValueError, conservative_to_primitive, bad_u, cfg)

    for bad_rho in (0.0, -1.0):
        bad_u = U.copy()
        bad_u[0, 0, 0] = bad_rho
        _assert_raises(ValueError, conservative_to_primitive, bad_u, cfg)

    bad_pressure = U.copy()
    bad_pressure[3, 0, 0] = 0.0
    _assert_raises(ValueError, conservative_to_primitive, bad_pressure, cfg)


def test_apply_boundary_keeps_state_valid_and_copies_outlet():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    initial_conservative = _require(
        "mom_shear_layer_validation.initial", "initial_conservative"
    )
    apply_boundary = _require("mom_shear_layer_validation.boundary", "apply_boundary")
    conservative_to_primitive = _require(
        "mom_shear_layer_validation.eos", "conservative_to_primitive"
    )

    cfg = CaseConfig(nx=8, ny=6, lx=2.0, y_min=-1.0, y_max=1.0)
    U = initial_conservative(cfg, perturbation_amplitude=0.1)
    bounded = apply_boundary(U, cfg)

    assert bounded.shape == U.shape
    assert not np.any(np.isnan(bounded))
    rho, _u, _v, p, _z, _yvar = conservative_to_primitive(bounded, cfg)
    assert np.all(rho > 0.0)
    assert np.all(p > 0.0)
    np.testing.assert_allclose(bounded[:, :, -1], bounded[:, :, -2])


def test_smagorinsky_zero_and_linear_shear():
    smagorinsky_mu_t = _require(
        "mom_shear_layer_validation.smagorinsky", "smagorinsky_mu_t"
    )

    rho = np.ones((6, 7))
    u = np.ones_like(rho) * 0.5
    v = np.zeros_like(rho)
    mu_t = smagorinsky_mu_t(rho, u, v, dx=0.25, dy=0.5, cs=0.14)
    np.testing.assert_allclose(mu_t, 0.0, rtol=0.0, atol=0.0)

    y = np.arange(rho.shape[0], dtype=float)[:, None] * 0.5
    shear_u = np.broadcast_to(y, rho.shape)
    mu_t = smagorinsky_mu_t(rho, shear_u, v, dx=0.25, dy=0.5, cs=0.14)
    assert np.all(mu_t >= 0.0)
    assert np.any(mu_t > 0.0)


def test_smagorinsky_manufactured_solution_uses_yx_axis_order():
    smagorinsky_mu_t = _require(
        "mom_shear_layer_validation.smagorinsky", "smagorinsky_mu_t"
    )

    ny, nx = 6, 7
    dx, dy = 0.25, 0.5
    cs = 0.14
    rho_value = 1.3
    a, b, c, d = 2.0, -0.75, 0.5, 1.25

    y = np.arange(ny, dtype=float)[:, None] * dy
    x = np.arange(nx, dtype=float)[None, :] * dx
    rho = np.full((ny, nx), rho_value)
    u = a * x + b * y
    v = c * x + d * y

    s11 = a
    s22 = d
    s12 = 0.5 * (b + c)
    strain_magnitude = np.sqrt(2.0 * (s11 * s11 + s22 * s22 + 2.0 * s12 * s12))
    expected = rho * (cs * np.sqrt(dx * dy)) ** 2 * strain_magnitude

    mu_t = smagorinsky_mu_t(rho, u, v, dx=dx, dy=dy, cs=cs)
    np.testing.assert_allclose(mu_t, expected, rtol=1e-12, atol=1e-12)


def _run_all():
    for name, obj in sorted(globals().items()):
        if name.startswith("test_") and callable(obj):
            obj()


if __name__ == "__main__":
    _run_all()
