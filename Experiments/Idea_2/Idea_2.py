r"""Idea 2: spectral start (power method) + L-BFGS on the phases.

This is Idea 1 with one change: the local phase (step 3) uses L-BFGS instead of gradient descent.

The problem
-----------
    minimize  f(x) = (1/N) x^H A x     s.t.  |x_n| = 1,  n = 1..N,

with A Hermitian. Writing x_n = e^{i theta_n} turns it into an unconstrained problem in theta in R^N:

    F(theta) = (1/N) x(theta)^H A x(theta),
    grad F(theta)_n = (2/N) Im( conj(x_n) (A x)_n ).

Steps
-----
1. Relax |x_n| = 1 to ||x||^2 = N. The relaxed minimizer is u = sqrt(N) v_min (eigenvector of lambda_min(A)).
   We find v_min with the power method on B = sigma I - A, where sigma >= lambda_max(A). B is PSD and its
   LARGEST eigenvalue sigma - lambda_min(A) has eigenvector v_min, which is exactly what the power method finds.
2. Round: theta_n = angle(u_n), i.e. x_n = u_n / |u_n|.
3. L-BFGS on F(theta) until about 0.9 * max_time, keeping the best theta seen.

Why L-BFGS ("a cheap approximation to Newton's step")
------------------------------------------------------
Newton's method (course notes 5.1.1) steps d = -[hess F(theta)]^{-1} grad F(theta). Here the Hessian is N x N
(N = 4096 for type D): forming it costs O(N^2) memory and solving with it O(N^3) time, far too much for 5 s.

Quasi-Newton idea: keep a matrix H_k that approximates the INVERSE Hessian and step d_k = -H_k g_k. What we can
observe cheaply is how the gradient changes along a step:

    s_k = theta_{k+1} - theta_k,      y_k = g_{k+1} - g_k.

By Taylor, g_{k+1} - g_k ~ hess F * (theta_{k+1} - theta_k), i.e. y_k ~ hess F s_k. So we ask the approximation
to reproduce this exactly (the SECANT CONDITION):

    H_{k+1} y_k = s_k.

(The Barzilai-Borwein step of 4.1 is the same idea with H = t I a multiple of the identity: t = s^T y / y^T y
is the least-squares solution of t y = s.) BFGS picks, among all symmetric H satisfying the secant condition,
the one closest to H_k; the update is a rank-two correction, and H stays positive definite as long as the
curvature condition s_k^T y_k > 0 holds, so d_k = -H_k g_k is always a descent direction.

L-BFGS ("limited memory") never stores H. It keeps only the last m pairs (s_i, y_i) (m = 10 here) and computes
the product H_k g_k directly from them with the "two-loop recursion" (Nocedal & Wright, Algorithm 7.4):
each loop runs over the m pairs and does one dot product and one vector update of length N per pair, so the
direction costs O(mN) flops and O(mN) memory, against O(N^2) for one product A x. So one L-BFGS step costs
about as much as one gradient step (the A x dominates), but it uses curvature information and takes much
better steps. We use scipy's implementation (method='L-BFGS-B' with no bounds is plain L-BFGS, with a line
search satisfying the Wolfe conditions).

Time budget
-----------
scipy's minimize does not know about wall-clock time, so our objective function checks the clock on every
call: past the deadline it raises an exception that stops scipy, and we return the best theta seen so far.
"""
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    # The official runner gives the solver ONE CPU thread. These must be set before numpy is imported,
    # so that the quick table below is timed like the grader.
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]          # the folder that holds Experiments/
PKG = ROOT / "radar_package"                         # the student package (problem.py, public/, test_solver.py)
sys.path.insert(0, str(PKG))

# ---- settings ----
RUN = "both"                  # "short" (5 s), "long" (20 s), or "both"
SAFETY = 0.9                  # return by SAFETY * max_time (includes the power-method phase)
POWER_TIME_FRACTION = 0.15    # at most this fraction of max_time for steps 1-2
POWER_MAX_ITERS = 300         # ... and at most this many power iterations
LBFGS_MEMORY = 10             # m: number of (s, y) pairs L-BFGS keeps
QUICK_TABLE = True            # False: skip the quick table, run only the official grader (halves the time)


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
# Steps 1-2: power method on sigma I - A, then rounding
# ---------------------------------------------------------------------------------------------
def spectral_start(A, N, deadline, max_iters, seed=0):
    r"""Approximates v_min(A) with the power method and returns its phases theta_n = angle(v_n).

    (a) sigma: a few power iterations on A estimate rho(A) = max_i |lambda_i(A)| through ||A q|| with ||q|| = 1.
        rho(A) >= lambda_max(A), so sigma = 1.05 rho is a safe shift (B = sigma I - A is then PSD).
    (b) The power method on B: v <- B v / ||B v||. It converges to the eigenvector of the largest eigenvalue of
        B, which is sigma - lambda_min(A), i.e. to v_min(A). The error shrinks like
        ((sigma - lambda_2) / (sigma - lambda_min))^k, so it is slow when lambda_min and lambda_2 are close;
        that is fine, because we only need a good starting POINT, not an exact eigenvector."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    q /= np.linalg.norm(q)

    # (a) estimate rho(A)
    rho = 0.0
    for _ in range(20):
        w = A @ q
        rho = np.linalg.norm(w)                        # ||A q|| -> |lambda| of largest modulus
        q = w / rho
    sigma = 1.05 * rho

    # (b) power method on B = sigma I - A (we never form B: B v = sigma v - A v)
    v = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    v /= np.linalg.norm(v)
    for _ in range(max_iters):
        if time.perf_counter() > deadline:
            break
        w = sigma * v - A @ v
        v = w / np.linalg.norm(w)
    return np.angle(v)                                 # rounding: x_n = v_n / |v_n| <=> theta_n = angle(v_n)


# ---------------------------------------------------------------------------------------------
# Step 3: L-BFGS with a wall-clock deadline
# ---------------------------------------------------------------------------------------------
class _OutOfTime(Exception):
    """Raised inside the objective to stop scipy when the deadline passes."""


def lbfgs_until(A, N, theta, deadline, m=LBFGS_MEMORY):
    r"""Runs scipy's L-BFGS on F(theta) from theta until the deadline. Returns the best (theta, F) seen.

    Every call of `fun` (scipy calls it once per line-search trial) records the best point and checks the
    clock. If scipy stops by itself before the deadline (its line search fails, or the gradient is ~ 0),
    we restart it from the best point with an empty memory; if a restart gives no progress we stop."""
    best = {"theta": theta.copy(), "f": np.inf}

    def fun(th):
        if time.perf_counter() > deadline:
            raise _OutOfTime
        f, g = f_and_grad(A, N, th)
        if f < best["f"]:
            best["f"], best["theta"] = f, th.copy()
        return f, g                                    # jac=True: scipy gets (value, gradient) together

    while time.perf_counter() < deadline:
        f_before = best["f"]
        try:
            minimize(fun, best["theta"], jac=True, method="L-BFGS-B",
                     options={"maxcor": m,              # m pairs (s_k, y_k)
                              "maxiter": 10**9, "maxfun": 10**9,   # never stop on counts: the clock stops us
                              "ftol": 0.0, "gtol": 0.0})           # never stop on tolerances either
        except _OutOfTime:
            break
        if best["f"] >= f_before - 1e-15 * abs(f_before):          # restart did not help: we are at a local min
            break
    return best["theta"], best["f"]


# ---------------------------------------------------------------------------------------------
# the solver (this is what the official runner imports)
# ---------------------------------------------------------------------------------------------
def solver(param, max_time):
    start = time.perf_counter()
    deadline = start + SAFETY * max_time
    A, N = param.A, param.N

    # Steps 1-2: spectral starting point (at most POWER_TIME_FRACTION of the time)
    theta = spectral_start(A, N, start + POWER_TIME_FRACTION * max_time, POWER_MAX_ITERS)

    # Step 3: L-BFGS until the deadline
    theta, f = lbfgs_until(A, N, theta, deadline)

    # safety net: never return something worse than the given starting point x0
    if np.real(np.vdot(param.x0, A @ param.x0)) / N < f:
        return param.x0
    return np.exp(1j * theta)


# ---------------------------------------------------------------------------------------------
# quick check in PyCharm: results table(s), then the official grader
# ---------------------------------------------------------------------------------------------
if __name__ == "__main__":
    import json
    import subprocess

    from problem import load, objective, project

    runs_cfg = json.load(open(PKG / "package.json"))["runs"]          # {"short": 5.0, "long": 20.0}
    run_names = ["short", "long"] if RUN == "both" else [RUN]         # "both" -> one table per run

    if QUICK_TABLE:
        for run_name in run_names:
            max_time = runs_cfg[run_name]
            print(f"\nIdea 2, {run_name} run (max_time = {max_time:g} s)")
            print(f"{'instance':10s} {'N':>5s} {'f(x0)':>10s} {'f(round)':>10s} {'f(final)':>11s} {'time':>6s}")
            for path in sorted((PKG / "public").glob("*.npz")):
                param = load(str(path))
                th0 = spectral_start(param.A, param.N, time.perf_counter() + POWER_TIME_FRACTION * max_time,
                                     POWER_MAX_ITERS)           # for the f(round) column only
                t0 = time.perf_counter()
                x = solver(param, max_time)
                el = time.perf_counter() - t0
                print(f"{path.name:10s} {param.N:5d} {objective(param.x0, param):10.5f} "
                      f"{objective(np.exp(1j * th0), param):10.5f} "
                      f"{objective(project(x, param), param):11.6f} {el:6.2f}")

    # The official check: each instance in a fresh process, one thread, exactly as in grading.
    # test_solver.py accepts --run short / long / both.
    print("\nOfficial test_solver.py:")
    subprocess.run([sys.executable, str(PKG / "test_solver.py"), str(Path(__file__).resolve()), "--run", RUN],
                   cwd=str(PKG))