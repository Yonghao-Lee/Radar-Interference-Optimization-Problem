"""Lanczos start: sphere relaxation -> spectral starting point -> local descent on the phases.

The problem:   min f(x) = x^H A x / N   s.t. |x_n| = 1.

Step 1 (relax). Replace |x_n| = 1 by the single constraint ||x||^2 = N. The minimizer of the relaxed
        problem is u = sqrt(N) v_min, the eigenvector of the smallest eigenvalue of A, with value
        lam_min(A) (Rayleigh quotient). A full eigendecomposition costs O(N^3) (14 s for N = 2048 and
        158 s for N = 4096 on one core), so we approximate v_min with k steps of the Lanczos method:
        k matrix-vector products build a small k x k tridiagonal matrix T whose smallest eigenvector
        gives the approximation (the "Ritz vector").
Step 2 (round). x_n = u_n / |u_n| is an allowed pulse. Rounding alone is poor (f ~ 0.2), but it is a
        much better *starting point* than the chirp x0, because it already points into the
        low-energy directions of A.
Step 3 (descend). From the rounded point we minimize F(theta) = f(exp(i theta)) with
        dF/dtheta_n = (2/N) Im( conj(x_n) (A x)_n ),
        using either plain gradient descent with Armijo backtracking (as in gradient_descent.py) or L-BFGS
        (a quasi-Newton method: it uses the last m steps to build an approximation of the inverse
        Hessian, so it takes much better steps for the same cost of one A @ x per iteration).

At the end we return the best pulse seen (and never worse than x0).
"""
import time

import numpy as np

# ---- settings (the variants in the comparison table change these) ----
USE_SPECTRAL_START = True     # False: start from the chirp x0 instead of the rounded eigenvector
LOCAL_METHOD = "gd"           # "gd" (as in the benchmark) or "lbfgs" (a hand-written L-BFGS)
LANCZOS_STEPS = 100           # k: number of Lanczos steps (= matrix-vector products) for v_min
LANCZOS_TIME_FRACTION = 0.15  # never spend more than this fraction of time_limit on Lanczos
LBFGS_MEMORY = 10             # m: number of past steps L-BFGS remembers
SAFETY = 0.9                  # return by SAFETY * time_limit


# ---------------------------------------------------------------------------------------------
# objective and gradient in the phase variables
# ---------------------------------------------------------------------------------------------
def f_and_grad(A, N, theta):
    """Returns F(theta), its gradient, and x = exp(i theta). Costs one product A @ x."""
    x = np.exp(1j * theta)
    Ax = A @ x
    f = np.real(np.vdot(x, Ax)) / N                 # vdot conjugates the first argument: x^H A x
    g = 2.0 / N * np.imag(np.conj(x) * Ax)
    return f, g, x


# ---------------------------------------------------------------------------------------------
# Step 1: approximate v_min with Lanczos
# ---------------------------------------------------------------------------------------------
def lanczos_vmin(A, N, k, deadline, seed=0):
    """k steps of Lanczos with full re-orthogonalization. Returns the Ritz vector of the smallest
    Ritz value (an approximation of v_min) and that value (an approximation of lam_min).

    Lanczos builds an orthonormal basis Q = [q_1 ... q_k] of the Krylov space span{q, Aq, ..., A^{k-1} q},
    in which A becomes the tridiagonal matrix T = Q^H A Q. The extreme eigenvalues of T converge
    quickly to the extreme eigenvalues of A."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    q /= np.linalg.norm(q)
    Q = np.zeros((N, k), dtype=complex)
    alpha, beta = [], []
    for j in range(k):
        Q[:, j] = q
        w = A @ q
        alpha.append(np.real(np.vdot(q, w)))
        # subtract the components along all previous basis vectors (twice, for numerical safety)
        Qj = Q[:, :j + 1]
        w -= Qj @ (Qj.conj().T @ w)
        w -= Qj @ (Qj.conj().T @ w)
        b = np.linalg.norm(w)
        if b < 1e-12 or time.perf_counter() > deadline:
            break
        beta.append(b)
        q = w / b
    m = len(alpha)
    T = np.diag(alpha) + np.diag(beta[:m - 1], 1) + np.diag(beta[:m - 1], -1)
    ritz_values, S = np.linalg.eigh(T)              # small m x m problem: cheap
    return Q[:, :m] @ S[:, 0], ritz_values[0]


# ---------------------------------------------------------------------------------------------
# Step 3: local methods on the phases
# ---------------------------------------------------------------------------------------------
def gradient_descent(A, N, theta, deadline):
    """Baseline-1 style: gradient descent with Armijo backtracking, t0 = 2 * last accepted step."""
    f, g, x = f_and_grad(A, N, theta)
    t = 1.0
    while time.perf_counter() < deadline:
        gg = g @ g
        if gg < 1e-24:
            break
        t *= 2.0
        while True:
            f_new, g_new, x_new = f_and_grad(A, N, theta - t * g)
            if f_new <= f - 1e-4 * t * gg or t < 1e-14:
                break
            t *= 0.5
        theta, f, g, x = theta - t * g, f_new, g_new, x_new
    return theta, f


def lbfgs(A, N, theta, deadline, m=10):
    """L-BFGS on the phases.

    It keeps the last m pairs s_k = theta_{k+1} - theta_k and y_k = grad_{k+1} - grad_k. The classical
    "two-loop recursion" multiplies the gradient by an approximation H of the inverse Hessian built
    from these pairs, and d = -H g is the search direction (Nocedal & Wright, Algorithm 7.4).
    The step along d is chosen by Armijo backtracking starting from t = 1."""
    f, g, x = f_and_grad(A, N, theta)
    S, Y = [], []
    while time.perf_counter() < deadline:
        # --- two-loop recursion: q = H g ---
        q = g.copy()
        a_list = []
        for s, y in zip(reversed(S), reversed(Y)):
            a = (s @ q) / (y @ s)
            a_list.append(a)
            q -= a * y
        if S:
            q *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])   # initial scaling H0 = gamma I
        else:
            q *= 0.1 / max(np.abs(g).max(), 1e-12)   # first step: move each phase by at most 0.1 rad
        for (s, y), a in zip(zip(S, Y), reversed(a_list)):
            b = (y @ q) / (y @ s)
            q += (a - b) * s
        d = -q
        slope = g @ d
        if slope >= 0:                               # not a descent direction: reset to -gradient
            S, Y = [], []
            d = -g * 0.1 / max(np.abs(g).max(), 1e-12)
            slope = g @ d
        if abs(slope) < 1e-30:
            break
        # --- Armijo backtracking along d ---
        t = 1.0
        while True:
            f_new, g_new, x_new = f_and_grad(A, N, theta + t * d)
            if f_new <= f + 1e-4 * t * slope or t < 1e-10:
                break
            t *= 0.5
        s, y = t * d, g_new - g
        if s @ y > 1e-16:                            # keep only pairs with positive curvature
            S.append(s)
            Y.append(y)
            if len(S) > m:
                S.pop(0)
                Y.pop(0)
        theta, f, g, x = theta + t * d, f_new, g_new, x_new
    return theta, f


# ---------------------------------------------------------------------------------------------
# the solver
# ---------------------------------------------------------------------------------------------
def solve(problem, time_limit):
    start = time.perf_counter()
    deadline = start + SAFETY * time_limit
    A, N = problem.A, problem.N

    theta_x0 = np.angle(problem.x0)
    f_x0 = np.real(np.vdot(problem.x0, A @ problem.x0)) / N

    # Steps 1 + 2: spectral starting point
    if USE_SPECTRAL_START:
        u, _ = lanczos_vmin(A, N, LANCZOS_STEPS, start + LANCZOS_TIME_FRACTION * time_limit)
        theta = np.angle(u)                          # rounding: keep only the phases of u
    else:
        theta = theta_x0

    # Step 3: local descent until the deadline
    if LOCAL_METHOD == "lbfgs":
        theta, f = lbfgs(A, N, theta, deadline, LBFGS_MEMORY)
    else:
        theta, f = gradient_descent(A, N, theta, deadline)

    if f_x0 < f:                                     # safety net: never return worse than x0
        theta = theta_x0
    return np.exp(1j * theta)
