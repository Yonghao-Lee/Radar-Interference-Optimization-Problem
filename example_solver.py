"""Waveform solver: two starts, a descent on the phases, then kick-and-retry."""
import time

import numpy as np

from problem import project

KICK = 0.5      # size of the random phase kick, in radians
MARGIN = 0.01   # safety margin added to the estimate of lambda_max


def unit(y):
    """Keep only the phase of each entry: every entry gets modulus 1."""
    y = np.where(np.abs(y) == 0, 1.0, y)
    return y / np.abs(y)


def value(A, x):
    """The objective f(x) = x^H A x / N."""
    return np.real(np.vdot(x, A @ x)) / len(x)


def lambda_max(A):
    """Estimate the largest eigenvalue of A by power iteration, plus a margin."""
    rng = np.random.default_rng(0)
    N = A.shape[0]
    c = np.max(np.sum(np.abs(A), axis=1))  # makes A + cI non-negative, so power iteration finds its top eigenvalue
    v = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    v /= np.linalg.norm(v)
    for _ in range(20):
        v = A @ v + c * v
        v /= np.linalg.norm(v)
    est = np.real(np.vdot(v, A @ v))       # Rayleigh quotient: an eigenvalue of A itself
    return est + MARGIN * abs(est)


def bottom_vector(A, lam):
    """Eigenvector of the smallest eigenvalue of A, by power iteration on lam*I - A."""
    rng = np.random.default_rng(1)
    N = A.shape[0]
    v = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    v /= np.linalg.norm(v)
    for _ in range(20):
        v = lam * v - A @ v
        v /= np.linalg.norm(v)
    return v


def descent(A, x, lam, deadline, accelerated):
    """Repeat x <- unit((lam*I - A) x). Each step is kept only if it lowers the objective.
    With accelerated=True, each step first pushes the point further along its last move (momentum)."""
    x = unit(x)
    fx = value(A, x)
    prev = x
    t = 1.0
    while time.perf_counter() < deadline:
        t_next = (1 + np.sqrt(1 + 4 * t * t)) / 2
        beta = (t - 1) / t_next if accelerated else 0.0
        push = x + beta * (x - prev)
        new = unit(lam * push - A @ push)
        f_new = value(A, new)
        if f_new < fx:
            gain = fx - f_new
            prev, x, fx = x, new, f_new
            t = t_next
            if gain < 1e-12 * max(1.0, abs(fx)):
                break              # no real progress: stop
        elif beta > 0:
            prev, t = x, 1.0       # momentum did not help: drop it and try again
        else:
            break                  # plain step cannot lower the objective: stop
    return x, fx


def solver(param, max_time):
    deadline = time.perf_counter() + 0.9 * max_time
    A = param.A
    lam = lambda_max(A)

    # two starts: the chirp (with momentum), and the bottom eigenvector of A
    x1, f1 = descent(A, param.x0, lam, deadline, accelerated=True)
    x2, f2 = descent(A, bottom_vector(A, lam), lam, deadline, accelerated=False)
    best, f_best = (x1, f1) if f1 <= f2 else (x2, f2)

    # kick the best point, descend, keep the result if it is better
    rng = np.random.default_rng(2)
    while time.perf_counter() < deadline:
        kicked = best * np.exp(1j * KICK * rng.standard_normal(param.N))
        x, fx = descent(A, kicked, lam, deadline, accelerated=False)
        if fx < f_best:
            best, f_best = x, fx

    return project(best, param)
