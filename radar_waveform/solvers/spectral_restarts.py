r"""Spectral restarts: inverse-power-iteration starting points + L-BFGS on the phases + restarts.

This is the best method in the repository. Writing x_n = e^{i theta_n} turns the problem into an
unconstrained one over theta in R^N,

    F(theta) = (1/N) x(theta)^H A x(theta),        dF/dtheta_n = (2/N) Im( conj(x_n) (A x)_n ),

but F is not convex and has many local minima, so a local method ends wherever its starting point leads it.
The solver therefore spends its effort on good starting points, and on many of them.

1. Where to start: the low-energy eigenvectors of A
---------------------------------------------------
Relax |x_n| = 1 to the single constraint ||x||^2 = N. Then f(x) is the Rayleigh quotient x^H A x / x^H x,
minimized by the eigenvector of lambda_min(A); every vector in the span of the eigenvectors with small
eigenvalues has a small Rayleigh quotient. Rounding such a vector, x_n = v_n / |v_n|, gives a feasible pulse
that already points into the low-energy directions of A.

2. How to get such vectors fast: inverse power iteration
---------------------------------------------------------
The plain power method on sigma I - A converges at rate (sigma - lambda_2) / (sigma - lambda_min), which is
1 - O(1e-5) on crowded-band instances (the bottom eigenvalues are ~1e-3 apart, sigma ~ 15): hundreds of
iterations barely move. Instead take a shift mu < lambda_min(A). Then (A - mu I)^{-1} has the same
eigenvectors, with eigenvalues 1 / (lambda_i - mu), the largest belonging to lambda_min, and after p steps of

    v <- (A - mu I)^{-1} v,   v <- v / ||v||

the component along v_i is multiplied by ((lambda_min - mu) / (lambda_i - mu))^p, which is tiny for every
high-energy direction after ~10 steps. The bottom eigenvalues are nearly equal, so the iteration does not
single out v_min: each random starting vector gives a *different* low-energy combination, which is exactly
what restarts need.

(A - mu I)^{-1} is never formed: one Cholesky factorization A - mu I = L L^H (O(N^3 / 3), once) turns every
step into two triangular solves (O(N^2), like one product A v). The shift is found without knowing
lambda_min: a Hermitian matrix has a Cholesky factorization iff it is positive definite, so we try
mu = -0.02 * |trace(A)| / N and make it four times more negative until the factorization succeeds.

3. Local search: L-BFGS
-----------------------
L-BFGS builds an approximation of the inverse Hessian from the last m steps (secant condition H y_k = s_k),
so one iteration costs about one product A x, like gradient descent, but takes Newton-like steps. We use
SciPy's implementation (L-BFGS-B without bounds) with a wall-clock deadline (the objective raises an
exception past it) and a stall test (a run ends when F improved by less than STALL_REL over STALL_ITERS
iterations).

4. Restarts and the end of the budget
-------------------------------------
After a run ends, the next rounded vector is used; new blocks of random vectors reuse the Cholesky factor.
The best local minimum is kept. When the time left is shorter than a typical run, the best point is polished
with L-BFGS until the deadline. Everything returns by SAFETY * time_limit.

Measured effect of the start: on a crowded-band instance with wanted signals, L-BFGS from a rounded
plain-power-method vector ends at 0.0136; from the rounded exact v_min it ends at 0.0086.
"""
import time

import numpy as np
from scipy.linalg import cho_solve, cholesky
from scipy.optimize import minimize

# ---- settings ----
SAFETY = 0.9                  # return by SAFETY * time_limit
SHIFT_C = 0.02                # first try mu = -SHIFT_C * |trace(A)| / N; multiplied by 4 while Cholesky fails
BLOCK = 4                     # k: starting vectors made per block (k independent power-method runs)
POWER_ITERS = 40              # p: inverse power iterations per block (at most)
MIN_POWER_ITERS = 10          # ... and at least (unless the deadline comes first)
SETUP_FRACTION = 0.4          # the first block stops iterating at this fraction of time_limit (Cholesky included)
LBFGS_MEMORY = 10             # m: number of (s, y) pairs L-BFGS keeps
STALL_ITERS = 100             # a run is finished when F improved by less than STALL_REL (relative)
STALL_REL = 1e-5              # ... over the last STALL_ITERS iterations
POLISH_IF_LEFT = 0.8          # polish the best point when the time left < POLISH_IF_LEFT * (mean run time)


# ---------------------------------------------------------------------------------------------
# objective and gradient in the phase variables
# ---------------------------------------------------------------------------------------------
def f_and_grad(A, N, theta):
    r"""F(theta) = (1/N) x^H A x and grad F = (2/N) Im(conj(x) * (A x)), with x = e^{i theta}.
    Costs one matrix-vector product A @ x, i.e. O(N^2)."""
    x = np.exp(1j * theta)
    Ax = A @ x
    f = np.real(np.vdot(x, Ax)) / N                  # np.vdot conjugates its first argument: x^H (A x)
    g = (2.0 / N) * np.imag(np.conj(x) * Ax)
    return f, g


# ---------------------------------------------------------------------------------------------
# Steps 1-2: shift + Cholesky, then inverse power iteration
# ---------------------------------------------------------------------------------------------
def shifted_cholesky(A, N):
    r"""Returns L (lower triangular, A - mu I = L L^H) and mu, for a shift mu < lambda_min(A).

    Try mu = -c * s, s = |trace(A)| / N. Cholesky exists iff A - mu I is positive definite ,
    i.e. iff mu < lambda_min(A); if it fails, make the shift 4 times more negative and try again."""
    s = abs(np.real(np.trace(A))) / N
    if s == 0.0:
        s = 1.0
    c = SHIFT_C
    while True:
        mu = -c * s
        # Copy A in Fortran (column-major) order: LAPACK works in that order, and giving it a row-major
        # array would make scipy copy the whole N x N factor at EVERY solve (7x slower for N = 4096).
        M = np.array(A, order="F")
        M[np.diag_indices(N)] -= mu                  # M = A - mu I
        try:
            L = cholesky(M, lower=True, overwrite_a=True, check_finite=False)
            return L, mu
        except np.linalg.LinAlgError:                # not positive definite: mu >= lambda_min(A)
            c *= 4.0


def inverse_power_block(L, N, k, iters, rng, stop_time, min_iters=1):
    r"""k independent runs of the power method on (A - mu I)^{-1}, from k random complex vectors.

    One step: V <- (A - mu I)^{-1} V = (L L^H)^{-1} V (two triangular solves), then normalize each column.
    Returns (list of the k columns, number of steps done). After min_iters steps it stops early at
    stop_time (any number of steps >= 1 gives usable, if less filtered, vectors)."""
    V = rng.standard_normal((N, k)) + 1j * rng.standard_normal((N, k))
    V = np.asfortranarray(V / np.linalg.norm(V, axis=0))
    done = 0
    for it in range(iters):
        if done >= min_iters and time.perf_counter() > stop_time:
            break
        V = cho_solve((L, True), V, check_finite=False)     # solves (L L^H) W = V for W
        V /= np.linalg.norm(V, axis=0)                      # normalize every column (power method)
        done += 1
    return [V[:, j] for j in range(k)], done


# ---------------------------------------------------------------------------------------------
# Step 3: L-BFGS with a wall-clock deadline and a stall test
# ---------------------------------------------------------------------------------------------
class _OutOfTime(Exception):
    """Raised inside the objective to stop scipy when the deadline passes."""


class _Stalled(Exception):
    """Raised in the callback to stop scipy when the run has (practically) reached a local minimum."""


def lbfgs_until(A, N, theta, deadline, stall=True, m=LBFGS_MEMORY):
    r"""Runs scipy's L-BFGS on F(theta) from theta. Returns the best (theta, F) seen.

    Stops at the deadline, or (if stall=True) when F improved by less than STALL_REL (relative) over the last
    STALL_ITERS iterations. If scipy stops by itself (line search fails, gradient ~ 0), we restart it from
    the best point with an empty memory; if that gives no progress we stop."""
    best = {"theta": theta.copy(), "f": np.inf}
    history = []                                     # best F after each L-BFGS iteration

    def fun(th):
        if time.perf_counter() > deadline:
            raise _OutOfTime
        f, g = f_and_grad(A, N, th)
        if f < best["f"]:
            best["f"], best["theta"] = f, th.copy()
        return f, g                                  # jac=True: scipy gets (value, gradient) together

    def callback(xk):                                # scipy calls this once per iteration
        history.append(best["f"])
        if stall and len(history) > STALL_ITERS:
            old, new = history[-STALL_ITERS - 1], history[-1]
            if old - new < STALL_REL * abs(new):
                raise _Stalled

    while time.perf_counter() < deadline:
        f_before = best["f"]
        try:
            minimize(fun, best["theta"], jac=True, method="L-BFGS-B", callback=callback,
                     options={"maxcor": m,                       # m pairs (s_k, y_k)
                              "maxiter": 10**9, "maxfun": 10**9,  # never stop on counts: we decide
                              "ftol": 0.0, "gtol": 0.0})
        except (_OutOfTime, _Stalled):
            break
        if best["f"] >= f_before - 1e-15 * abs(f_before):         # scipy's restart did not help
            break
    return best["theta"], best["f"]


# ---------------------------------------------------------------------------------------------
# the solver
# ---------------------------------------------------------------------------------------------
def solve(problem, time_limit, log=None):
    start = time.perf_counter()
    deadline = start + SAFETY * time_limit
    A, N = problem.A, problem.N
    rng = np.random.default_rng(0)

    # best point so far: the given chirp x0 (so we never return something worse than it)
    best_theta = np.angle(problem.x0)
    best_f = f_and_grad(A, N, best_theta)[0]

    # Step 2a: shift + Cholesky, once
    L, mu = shifted_cholesky(A, N)

    starts = []                  # starting vectors not used yet
    power_iters = None           # steps the first block managed; later blocks do the same number
    run_times = []               # how long each finished L-BFGS run took
    polished = False
    while time.perf_counter() < deadline:
        time_left = deadline - time.perf_counter()
        if run_times and not polished and time_left < POLISH_IF_LEFT * np.mean(run_times):
            # Step 4b: not enough time for one more full run: continue L-BFGS from the best point
            polished = True
            theta, f = lbfgs_until(A, N, best_theta, deadline, stall=False)
            kind = "polish"
        else:
            # Steps 2b, 3, 4a: next starting point (a new block if needed), round it, run L-BFGS
            if not starts:
                if power_iters is None:      # first block: as many steps as fit in SETUP_FRACTION * time_limit
                    starts, power_iters = inverse_power_block(L, N, BLOCK, POWER_ITERS, rng,
                                                              start + SETUP_FRACTION * time_limit,
                                                              MIN_POWER_ITERS)
                else:                        # later blocks: same number of steps (stop only at the deadline)
                    starts, _ = inverse_power_block(L, N, BLOCK, power_iters, rng, deadline)
            v = starts.pop(0)
            t_run = time.perf_counter()
            theta, f = lbfgs_until(A, N, np.angle(v), deadline)   # rounding: theta_n = angle(v_n)
            run_times.append(time.perf_counter() - t_run)
            kind = "run"
        if log is not None:
            log.append((kind, f))
        if f < best_f:                               # keep the best local minimum found
            best_theta, best_f = theta, f
    return np.exp(1j * best_theta)
