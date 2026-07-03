"""Phase 2A-2 local numerical component tests.

Run directly with:

    python mom_shear_layer_validation/tests/test_flux_components.py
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


def _uniform_state(shape=(4, 5)):
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    primitive_to_conservative = _require(
        "mom_shear_layer_validation.eos", "primitive_to_conservative"
    )

    cfg = CaseConfig(nx=shape[1], ny=shape[0])
    U = primitive_to_conservative(
        np.full(shape, 1.2),
        np.full(shape, 0.35),
        np.full(shape, -0.15),
        np.full(shape, 0.9),
        np.full(shape, 0.4),
        np.full(shape, 0.2),
        cfg,
    )
    return cfg, U


def test_euler_fluxes_keep_shape_and_are_finite_for_constant_state():
    euler_flux_x, euler_flux_y = _require(
        "mom_shear_layer_validation.flux", "euler_flux_x", "euler_flux_y"
    )
    cfg, U = _uniform_state()

    Fx = euler_flux_x(U, cfg)
    Fy = euler_flux_y(U, cfg)

    assert Fx.shape == U.shape
    assert Fy.shape == U.shape
    assert np.all(np.isfinite(Fx))
    assert np.all(np.isfinite(Fy))


def test_rusanov_flux_equals_physical_flux_for_identical_states():
    euler_flux_x, euler_flux_y, rusanov_flux_x, rusanov_flux_y = _require(
        "mom_shear_layer_validation.flux",
        "euler_flux_x",
        "euler_flux_y",
        "rusanov_flux_x",
        "rusanov_flux_y",
    )
    cfg, U = _uniform_state((3, 4))

    np.testing.assert_allclose(rusanov_flux_x(U, U, cfg), euler_flux_x(U, cfg))
    np.testing.assert_allclose(rusanov_flux_y(U, U, cfg), euler_flux_y(U, cfg))


def test_max_wave_speed_is_positive_finite_and_rejects_invalid_states():
    max_wave_speed = _require("mom_shear_layer_validation.flux", "max_wave_speed")
    cfg, U = _uniform_state((3, 4))

    speed = max_wave_speed(U, cfg)
    assert np.isfinite(speed)
    assert speed > 0.0

    bad_rho = U.copy()
    bad_rho[0, 0, 0] = 0.0
    _assert_raises(ValueError, max_wave_speed, bad_rho, cfg)

    bad_pressure = U.copy()
    bad_pressure[3, 0, 0] = 0.0
    _assert_raises(ValueError, max_wave_speed, bad_pressure, cfg)


def test_weno_reconstruction_preserves_constants_on_both_sides():
    reconstruct_left_periodic, reconstruct_right_periodic = _require(
        "mom_shear_layer_validation.weno",
        "reconstruct_left_periodic",
        "reconstruct_right_periodic",
    )
    q = np.full((6, 16), 2.75)

    np.testing.assert_allclose(reconstruct_left_periodic(q, axis=1), q)
    np.testing.assert_allclose(reconstruct_right_periodic(q, axis=1), q)
    np.testing.assert_allclose(reconstruct_left_periodic(q, axis=0), q)
    np.testing.assert_allclose(reconstruct_right_periodic(q, axis=0), q)


def test_weno_reconstruction_is_reasonable_for_smooth_periodic_field():
    reconstruct_left_periodic, reconstruct_right_periodic = _require(
        "mom_shear_layer_validation.weno",
        "reconstruct_left_periodic",
        "reconstruct_right_periodic",
    )
    nx = 96
    x_cell = (np.arange(nx) + 0.5) * (2.0 * np.pi / nx)
    q = np.sin(x_cell)[None, :]
    x_face = (np.arange(nx) + 1.0) * (2.0 * np.pi / nx)
    expected = np.sin(x_face)[None, :]

    left = reconstruct_left_periodic(q, axis=1)
    right = reconstruct_right_periodic(q, axis=1)

    assert np.max(np.abs(left - expected)) < 2.0e-3
    assert np.max(np.abs(right - expected)) < 2.0e-3


def test_scalar_diffusion_helpers_and_periodic_neumann_laplacian():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    physical_mu, scalar_diffusivity, laplacian_periodic_x_neumann_y = _require(
        "mom_shear_layer_validation.viscous",
        "physical_mu",
        "scalar_diffusivity",
        "laplacian_periodic_x_neumann_y",
    )

    cfg = CaseConfig(reynolds=500.0, prandtl=0.5, diffusivity=0.0)
    assert physical_mu(cfg) == 1.0 / cfg.reynolds
    assert scalar_diffusivity(cfg) == (1.0 / cfg.reynolds) / cfg.prandtl
    assert scalar_diffusivity(cfg, mu=0.25) == 0.25 / cfg.prandtl

    constant = np.full((5, 32), 3.0)
    np.testing.assert_allclose(
        laplacian_periodic_x_neumann_y(constant, dx=0.1, dy=0.2), 0.0
    )

    nx = 128
    dx = 2.0 * np.pi / nx
    x = np.arange(nx) * dx
    mode = 3
    q = np.sin(mode * x)[None, :]
    lap = laplacian_periodic_x_neumann_y(q, dx=dx, dy=1.0)
    expected = -(mode**2) * q

    assert np.dot(lap.ravel(), q.ravel()) < 0.0
    np.testing.assert_allclose(lap, expected, rtol=7.0e-3, atol=7.0e-3)


def _run_all():
    for name, obj in sorted(globals().items()):
        if name.startswith("test_") and callable(obj):
            obj()


if __name__ == "__main__":
    _run_all()
