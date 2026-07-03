"""Smoke tests for the phase 2A-3a first-order solver baseline.

Run directly with:

    python mom_shear_layer_validation/tests/test_solver_smoke.py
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


def _small_case():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    initial_conservative = _require(
        "mom_shear_layer_validation.initial", "initial_conservative"
    )

    cfg = CaseConfig(nx=20, ny=10, lx=4.0, y_min=-1.5, y_max=1.5, cfl=0.25)
    U = initial_conservative(cfg, perturbation_amplitude=0.0)
    return cfg, U


def test_compute_dt_returns_finite_positive_step():
    compute_dt = _require("mom_shear_layer_validation.solver", "compute_dt")
    cfg, U = _small_case()

    dt = compute_dt(U, cfg)

    assert np.isfinite(dt)
    assert dt > 0.0


def test_rhs_preserves_shape_and_is_finite():
    rhs = _require("mom_shear_layer_validation.solver", "rhs")
    cfg, U = _small_case()

    dU = rhs(U, cfg)

    assert dU.shape == U.shape
    assert np.all(np.isfinite(dU))


def test_rhs_y_flux_does_not_wrap_top_to_bottom():
    solver = importlib.import_module("mom_shear_layer_validation.solver")
    cfg, U = _small_case()
    U[:, 0, :] *= 0.75
    U[:, -1, :] *= 1.25

    original_flux_y = solver.rusanov_flux_y

    def fail_on_wrapped_boundary(UL, UR, cfg):
        if UL.shape == U.shape and np.allclose(UL[:, 0, :], UR[:, -1, :]):
            raise AssertionError("rhs must not construct a periodic y-boundary flux")
        return original_flux_y(UL, UR, cfg)

    solver.rusanov_flux_y = fail_on_wrapped_boundary
    try:
        dU = solver.rhs(U, cfg)
    finally:
        solver.rusanov_flux_y = original_flux_y

    U_changed = U.copy()
    U_changed[:, -1, :] *= 7.0
    dU_changed = solver.rhs(U_changed, cfg)

    assert dU.shape == U.shape
    assert np.all(np.isfinite(dU[:, 0:3, :]))
    assert np.allclose(dU[:, 1, :], dU_changed[:, 1, :])


def test_step_euler_keeps_density_and_pressure_positive():
    step_euler = _require("mom_shear_layer_validation.solver", "step_euler")
    conservative_to_primitive = _require(
        "mom_shear_layer_validation.eos", "conservative_to_primitive"
    )
    cfg, U = _small_case()

    Unew = step_euler(U, cfg)
    rho, _u, _v, p, _z, _yvar = conservative_to_primitive(Unew, cfg)

    assert Unew.shape == U.shape
    assert np.all(np.isfinite(Unew))
    assert np.all(np.isfinite(rho))
    assert np.all(rho > 0.0)
    assert np.all(np.isfinite(p))
    assert np.all(p > 0.0)


def test_run_case_completes_and_records_monotone_history():
    CaseConfig = _require("mom_shear_layer_validation.config", "CaseConfig")
    run_case = _require("mom_shear_layer_validation.solver", "run_case")

    cfg = CaseConfig(nx=20, ny=10, lx=4.0, y_min=-1.5, y_max=1.5, cfl=0.25)
    U, history = run_case(cfg, t_end=0.05, max_steps=20)

    assert U.shape == (6, cfg.ny, cfg.nx)
    assert np.all(np.isfinite(U))
    assert history
    times = [item["t"] for item in history]
    assert all(t2 > t1 for t1, t2 in zip(times, times[1:]))
    for item in history:
        for key in (
            "t",
            "dt",
            "min_rho",
            "min_p",
            "max_speed",
            "min_z",
            "max_z",
            "min_y",
            "max_y",
        ):
            assert key in item
            assert np.isfinite(item[key])


def _run_tests():
    tests = [
        test_compute_dt_returns_finite_positive_step,
        test_rhs_preserves_shape_and_is_finite,
        test_rhs_y_flux_does_not_wrap_top_to_bottom,
        test_step_euler_keeps_density_and_pressure_positive,
        test_run_case_completes_and_records_monotone_history,
    ]
    for test in tests:
        test()


if __name__ == "__main__":
    _run_tests()
