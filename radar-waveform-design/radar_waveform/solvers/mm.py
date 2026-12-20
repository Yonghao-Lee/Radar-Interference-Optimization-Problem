r"""Baseline: the power-method-like MM (majorization-minimization) iteration  x <- phase((lam I - A) x).

Problem:  min f(x) = x^H A x / N   s.t. |x_n| = 1.

Let B = lam I - A with lam >= lambda_max(A), so B is PSD. For |x_n| = 1 we have x^H x = N, hence
x^H B x = lam N - x^H A x: minimizing f is the same as maximizing x^H B x.
MM: since B is PSD, (x - x_k)^H B (x - x_k) >= 0, which gives the linear lower bound
x^H B x >= x_k^H B x_k + 2 Re(y^H (x - x_k)),  y = B x_k,
i.e. an upper bound (majorizer) on f that touches f at x_k. Its minimizer over |x_n| = 1 is x = phase(y).
So f never increases, and there is no step size.

lam: we do not know lambda_max exactly, so we estimate it with a few power iterations on A and use
1.05 * ||A q|| (an upper estimate). Any lam >= lambda_max keeps the guarantee; a larger lam makes B closer
to a multiple of I and the steps smaller.
"""
import time

import numpy as np


def phase(y):
    """Entry-wise projection onto |x_n| = 1 (an entry equal to 0 becomes 1)."""
    r = np.abs(y)
    return np.where(r > 0, y / np.where(r > 0, r, 1.0), 1.0 + 0j)


def solve(problem, time_limit):
    start = time.perf_counter()
    deadline = start + 0.9 * time_limit
    A, N = problem.A, problem.N

    # estimate lambda_max(A) with 30 power iterations on A (|lambda| of largest modulus = lambda_max here,
    # because A is PSD or has only small negative eigenvalues)
    rng = np.random.default_rng(0)
    q = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    q /= np.linalg.norm(q)
    for _ in range(30):
        w = A @ q
        lam = np.linalg.norm(w)
        q = w / lam
    lam *= 1.05                                      # safety factor: lam >= lambda_max(A)

    x = problem.x0.copy()
    Ax = A @ x
    while time.perf_counter() < deadline:
        y = lam * x - Ax                             # y = B x = (lam I - A) x, without forming B
        x = phase(y)                                 # minimizer of the linear majorizer
        Ax = A @ x
    return x
