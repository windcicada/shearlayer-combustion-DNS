"""Phase 1 theoretical-reference tests for the MOM shear-layer validation package.

The tests are plain functions so they can be run directly without pytest:

    python mom_shear_layer_validation/tests/test_theory_references.py
"""

from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _require(module_name: str, *names: str):
    """Import names and turn missing phase-1 APIs into assertion failures."""

    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # pragma: no cover - exercised during TDD red step
        raise AssertionError(f"Missing module {module_name}: {exc}") from exc

    loaded = []
    for name in names:
        if not hasattr(module, name):
            raise AssertionError(f"Missing API {module_name}.{name}")
        loaded.append(getattr(module, name))
    return loaded[0] if len(loaded) == 1 else tuple(loaded)


def test_constant_state_roundtrip_and_residual():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    primitive_to_conservative, conservative_to_primitive = _require(
        "mom_shear_layer_validation.eos",
        "primitive_to_conservative",
        "conservative_to_primitive",
    )
    constant_state_residual = _require(
        "mom_shear_layer_validation.operators", "constant_state_residual"
    )

    cfg = CaseConfig(nx=5, ny=4, lx=2.0, y_min=-1.0, y_max=1.0)
    shape = (cfg.ny, cfg.nx)
    rho = np.full(shape, 1.2)
    u = np.full(shape, 0.35)
    v = np.full(shape, -0.08)
    p = np.full(shape, 0.9)
    z = np.full(shape, 0.42)
    yvar = np.full(shape, 0.17)

    U = primitive_to_conservative(rho, u, v, p, z, yvar, cfg)
    rho2, u2, v2, p2, z2, y2 = conservative_to_primitive(U, cfg)

    for expected, actual in (
        (rho, rho2),
        (u, u2),
        (v, v2),
        (p, p2),
        (z, z2),
        (yvar, y2),
    ):
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=5e-15)

    residual = constant_state_residual(U)
    assert float(np.max(np.abs(residual))) == 0.0


def test_make_grid_uses_cell_centers():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    make_grid = _require("mom_shear_layer_validation.grid", "make_grid")

    cfg = CaseConfig(nx=6, ny=5, lx=3.0, y_min=-2.0, y_max=2.0)
    x, y = make_grid(cfg)

    assert x.shape == (cfg.ny, cfg.nx)
    assert y.shape == (cfg.ny, cfg.nx)
    assert float(x[0, 0]) == 0.5 * cfg.dx
    assert float(x[0, -1]) == cfg.lx - 0.5 * cfg.dx
    assert float(y[0, 0]) == cfg.y_min + 0.5 * cfg.dy
    assert float(y[-1, 0]) == cfg.y_max - 0.5 * cfg.dy
    assert not np.any(x == 0.0)
    assert not np.any(x == cfg.lx)
    assert not np.any(y == cfg.y_min)
    assert not np.any(y == cfg.y_max)


def test_conservative_to_primitive_rejects_non_positive_pressure():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    conservative_to_primitive = _require(
        "mom_shear_layer_validation.eos", "conservative_to_primitive"
    )

    cfg = CaseConfig()
    U = np.zeros((6, 2, 2), dtype=float)
    U[0] = 1.0
    U[1] = 1.0
    U[2] = 0.0
    U[3] = 0.1
    U[4] = 0.2
    U[5] = 0.3

    try:
        conservative_to_primitive(U, cfg)
    except ValueError as exc:
        message = str(exc).lower()
        assert "pressure" in message or "positive" in message
    else:
        raise AssertionError("Expected ValueError for non-positive pressure")


def test_conservative_to_primitive_rejects_non_finite_pressure():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    conservative_to_primitive = _require(
        "mom_shear_layer_validation.eos", "conservative_to_primitive"
    )

    cfg = CaseConfig()
    U = np.zeros((6, 2, 2), dtype=float)
    U[0] = 1.0
    U[1] = 1.0e200
    U[3] = 1.0
    U[4] = 0.2
    U[5] = 0.1

    try:
        with np.errstate(over="ignore", invalid="ignore"):
            conservative_to_primitive(U, cfg)
    except ValueError as exc:
        message = str(exc).lower()
        assert "finite" in message and "pressure" in message
    else:
        raise AssertionError("Expected ValueError for non-finite pressure")


def test_conservative_to_primitive_rejects_non_finite_input():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    conservative_to_primitive = _require(
        "mom_shear_layer_validation.eos", "conservative_to_primitive"
    )

    cfg = CaseConfig()
    U = np.zeros((6, 2, 2), dtype=float)
    U[0] = 1.0
    U[3] = 1.0
    U[4] = 0.2
    U[5] = 0.1
    U[2, 0, 0] = np.inf

    try:
        conservative_to_primitive(U, cfg)
    except ValueError as exc:
        assert "finite" in str(exc).lower()
    else:
        raise AssertionError("Expected ValueError for non-finite conservative input")


def test_linear_advection_periodic_shift():
    advect_periodic_1d = _require(
        "mom_shear_layer_validation.operators", "advect_periodic_1d"
    )

    n = 64
    lx = 2.0 * np.pi
    dx = lx / n
    x = np.arange(n) * dx
    phi0 = np.sin(3.0 * x) + 0.25 * np.cos(5.0 * x)
    velocity = 1.75
    cell_shift = 7
    dt = cell_shift * dx / velocity

    phi = advect_periodic_1d(phi0, velocity, dx, dt)
    expected = np.roll(phi0, cell_shift)

    np.testing.assert_allclose(phi, expected, rtol=0.0, atol=1e-14)


def test_fourier_diffusion_decay():
    diffuse_fourier_mode = _require(
        "mom_shear_layer_validation.theory", "diffuse_fourier_mode"
    )

    amplitude = 1.35
    diffusivity = 0.025
    wave_number = 4.0
    time = 2.75

    expected = amplitude * np.exp(-diffusivity * wave_number**2 * time)
    actual = diffuse_fourier_mode(amplitude, diffusivity, wave_number, time)

    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)


def test_quadratic_reaction_moment_matches_direct_sampling():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    reaction_source = _require(
        "mom_shear_layer_validation.reaction", "reaction_source"
    )
    block_mean, block_stats = _require(
        "mom_shear_layer_validation.filtering", "block_mean", "block_stats"
    )
    reaction_moment_reference = _require(
        "mom_shear_layer_validation.theory", "reaction_moment_reference"
    )

    cfg = CaseConfig(k_react=0.1, z_st=0.35)
    z = np.array(
        [
            [0.12, 0.22, 0.35, 0.48, 0.58, 0.69],
            [0.18, 0.27, 0.39, 0.45, 0.63, 0.74],
            [0.31, 0.36, 0.44, 0.52, 0.67, 0.81],
            [0.29, 0.33, 0.41, 0.57, 0.71, 0.86],
        ],
        dtype=float,
    )
    yvar = np.array(
        [
            [0.04, 0.08, 0.10, 0.16, 0.18, 0.23],
            [0.05, 0.07, 0.13, 0.14, 0.20, 0.25],
            [0.09, 0.11, 0.12, 0.19, 0.22, 0.27],
            [0.08, 0.10, 0.15, 0.17, 0.24, 0.30],
        ],
        dtype=float,
    )

    by, bx = 2, 3
    direct = block_mean(reaction_source(z, yvar, cfg.k_react, cfg.z_st), by, bx)
    stats = block_stats(z, yvar, (by, bx))
    analytic = reaction_moment_reference(stats, cfg.k_react, cfg.z_st)

    np.testing.assert_allclose(analytic, direct, rtol=0.0, atol=1e-12)
    stats_without_cov = dict(stats)
    stats_without_cov["zy_cov"] = np.zeros_like(stats["zy_cov"])
    no_cov = reaction_moment_reference(stats_without_cov, cfg.k_react, cfg.z_st)
    assert np.max(np.abs(no_cov - direct)) > 1e-4


def _run_direct():
    passed = 0
    failed = 0
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and inspect.isfunction(func):
            try:
                func()
            except Exception as exc:  # pragma: no cover - direct runner reporting
                failed += 1
                print(f"FAILED {name}: {exc}")
            else:
                passed += 1
                print(f"PASSED {name}")
    print(f"RESULT passed={passed} failed={failed}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    _run_direct()
