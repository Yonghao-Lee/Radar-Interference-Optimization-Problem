"""Baseline: gradient descent on the phases with Armijo backtracking.

x_n = exp(i theta_n), F(theta) = x^H A x / N,
dF/dtheta_n = (2/N) Im( conj(x_n) (A x)_n ).
Start from problem.x0, warm-start the step (t0 = 2 * last accepted t), return by 0.9 * time_limit.
"""
import time

import numpy as np


def solve(problem, time_limit):
    start = time.perf_counter()
    deadline = start + 0.9 * time_limit
    A, N = problem.A, problem.N

    theta = np.angle(problem.x0)
    x = np.exp(1j * theta)
    Ax = A @ x
    F = np.real(np.vdot(x, Ax)) / N
    t = 1.0
    alpha = 1e-4
    while time.perf_counter() < deadline:
        g = 2.0 / N * np.imag(np.conj(x) * Ax)
        gg = g @ g
        if gg < 1e-24:
            break
        t *= 2.0                                     # warm start: try a bigger step than last time
        while True:
            th_new = theta - t * g
            x_new = np.exp(1j * th_new)
            Ax_new = A @ x_new
            F_new = np.real(np.vdot(x_new, Ax_new)) / N
            if F_new <= F - alpha * t * gg or t < 1e-12:
                break
            t *= 0.5
            if time.perf_counter() > deadline:
                return x
        theta, x, Ax, F = th_new, x_new, Ax_new, F_new
    return x
