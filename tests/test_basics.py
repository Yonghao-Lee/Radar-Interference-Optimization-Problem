"""Quick checks: python -m pytest tests  (takes a few seconds)."""
import time

import numpy as np
import pytest

from radar_waveform import generate, objective, project, solvers


@pytest.fixture(scope="module")
def small():
    return generate("small", seed=0)


def test_projection_has_unit_modulus():
    x = project(np.array([3 + 4j, -2.0, 0.0]))
    assert np.allclose(np.abs(x), 1.0)
    assert np.isclose(x[0], 0.6 + 0.8j) and x[2] == 1.0


def test_objective_is_bounded_by_the_spectrum(small):
    ev = np.linalg.eigvalsh(small.A)
    for seed in range(5):
        x = np.exp(2j * np.pi * np.random.default_rng(seed).random(small.N))
        assert ev[0] - 1e-9 <= objective(x, small) <= ev[-1] + 1e-9


def test_phase_gradient_matches_finite_differences(small):
    from radar_waveform.solvers.spectral_restarts import f_and_grad
    theta = np.random.default_rng(1).uniform(0, 2 * np.pi, small.N)
    _, g = f_and_grad(small.A, small.N, theta)
    h, e = 1e-6, np.zeros(small.N)
    for n in range(0, small.N, 7):
        e[:] = 0
        e[n] = h
        fd = (f_and_grad(small.A, small.N, theta + e)[0] - f_and_grad(small.A, small.N, theta - e)[0]) / (2 * h)
        assert np.isclose(g[n], fd, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("name", [s for s in solvers.SOLVERS if s != "neural"])
def test_solver_returns_in_time_and_beats_the_chirp(small, name):
    t0 = time.perf_counter()
    x = solvers.get(name)(small, 1.0)
    assert time.perf_counter() - t0 <= 1.0
    assert objective(x, small) <= objective(small.x0, small) + 1e-12
