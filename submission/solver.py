r"""Radar waveform design: inverse power iteration starts + L-BFGS + restarts.

Our submitted solver (Idea 4 in Experiments/). Graded with:  python test_solver.py solver.py

Problem
-------
    minimize  f(x) = (1/N) x^H A x    subject to  |x_n| = 1,  n = 1, ..., N,

with A Hermitian. Writing x_n = exp(i theta_n) removes the constraint, and we minimize over theta in R^N

    F(theta) = (1/N) x^H A x,        dF/dtheta_n = (2/N) Im( conj(x_n) (A x)_n ).

F is not convex (the set {|x_n| = 1} is not convex), so a descent method stops at a local minimum, and which
one it reaches depends on where it starts. The solver therefore does two things: it builds good starting
points, and it tries many of them.

Algorithm
---------
1. Starting points (inverse power iteration, course notes 6.1.3).
   Relaxing |x_n| = 1 to ||x||^2 = N turns f into the Rayleigh quotient (6.1.1), which is small for every
   vector built from the eigenvectors of the smallest eigenvalues of A. To get such vectors we choose a
   shift mu < lambda_min(A) and run the power method on (A - mu I)^{-1}. This matrix has the same
   eigenvectors as A, with eigenvalues 1 / (lambda_i - mu), so the power method amplifies the low-energy
   directions. After p steps the component along v_i is multiplied by ((lambda_min - mu) / (lambda_i - mu))^p,
   which is tiny for every high-energy direction after about 10 steps.

   The bottom eigenvalues of A are very close together, so each random starting vector ends up as a
   different mix of the bottom eigenvectors. This is what we want: many different starting points, all
   with low energy. We round each one to modulus one: theta_n = angle(v_n).

   (Ideas 1 and 2 used the power method on sigma I - A instead. Its rate is about 1 - 1e-4 / 14 per step
   on our instances, so it barely moves away from a random vector.)

2. Applying (A - mu I)^{-1} without inverting a matrix.
   We factor A - mu I = L L^H once (Cholesky, course notes Ch. 1). Each power step is then two triangular
   solves, which cost O(N^2), like one product A v. The factorization costs O(N^3 / 3), done once.

   Choosing mu: a Hermitian matrix has a Cholesky factorization exactly when it is positive definite.
   We try mu = -c * |trace(A)| / N with c = 0.02; if the factorization fails, mu was not below lambda_min,
   so we multiply c by 4 and try again. A successful factorization proves that mu < lambda_min.

3. Local search: L-BFGS (a quasi-Newton method, end of course notes 4.1.4).
   L-BFGS approximates Newton's step from the last m gradient differences, at about the cost of one
   gradient step (one product A x). We use scipy's implementation, with no bounds. A run counts as
   finished when F improved by less than STALL_REL (relative) over the last STALL_ITERS iterations.

4. Restarts.
   When a run finishes, we take the next starting point and run L-BFGS again, keeping the best result.
   When the starting points run out, we make a new batch (reusing the Cholesky factor). When the time left
   is too short for another full run, we instead continue L-BFGS from the best point ("polishing").

Time budget: the solver returns by SAFETY * max_time. scipy does not watch the clock, so our objective
function raises an exception once the deadline passes, and we return the best point found.
"""
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    # The grader gives the solver one CPU thread. Do the same for the quick table below.
    # (These must be set before numpy is imported.)
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"

import numpy as np
from scipy.linalg import cho_solve, cholesky
from scipy.optimize import minimize

PKG = Path(__file__).resolve().parent               # this file sits inside the course package (graded there)
sys.path.insert(0, str(PKG))

# ---- settings ----
RUN = "both"            # which runs the __main__ block does: "short" (5 s), "long" (20 s) or "both"
QUICK_TABLE = True      # print our own table before running the official grader
SAFETY = 0.9            # return by SAFETY * max_time
SHIFT_C = 0.02          # first shift tried: mu = -SHIFT_C * |trace(A)| / N
BLOCK = 4               # starting points made per batch
POWER_ITERS = 40        # inverse power steps per batch, at most ...
MIN_POWER_ITERS = 10    # ... and at least (unless the deadline comes first)
SETUP_FRACTION = 0.4    # the first batch must be ready by this fraction of max_time (Cholesky included)
LBFGS_MEMORY = 10       # number of past steps L-BFGS remembers
STALL_ITERS = 100       # a run is finished when F improved by less than STALL_REL (relative) ...
STALL_REL = 1e-5        # ... over the last STALL_ITERS iterations
POLISH_IF_LEFT = 0.8    # polish when the time left < POLISH_IF_LEFT * (average run time)


# ---------------------------------------------------------------------------------------------
# Objective and gradient
# ---------------------------------------------------------------------------------------------
def f_and_grad(A, N, theta):
    """F(theta) and its gradient, for x = exp(i theta). Costs one product A @ x."""
    x = np.exp(1j * theta)
    Ax = A @ x
    f = np.real(np.vdot(x, Ax)) / N                  # vdot conjugates its first argument: x^H A x
    g = (2.0 / N) * np.imag(np.conj(x) * Ax)
    return f, g


# ---------------------------------------------------------------------------------------------
# Starting points: shifted Cholesky + inverse power iteration
# ---------------------------------------------------------------------------------------------
def shifted_cholesky(A, N):
    """Find a shift mu < lambda_min(A) and the Cholesky factor L of A - mu I = L L^H.

    Starts with mu = -SHIFT_C * |trace(A)| / N and makes it 4 times more negative until the
    factorization succeeds (it succeeds exactly when A - mu I is positive definite)."""
    s = abs(np.real(np.trace(A))) / N               # average size of the eigenvalues of A
    if s == 0.0:
        s = 1.0
    c = SHIFT_C
    while True:
        mu = -c * s
        # Column-major (Fortran) order is what LAPACK uses. Without it, scipy would copy the
        # whole factor at every solve, which is about 7x slower for N = 4096.
        M = np.array(A, order="F")
        M[np.diag_indices(N)] -= mu                  # M = A - mu I
        try:
            L = cholesky(M, lower=True, overwrite_a=True, check_finite=False)
            return L, mu
        except np.linalg.LinAlgError:                # not positive definite: mu is too large
            c *= 4.0


def inverse_power_block(L, N, k, iters, rng, stop_time, min_iters=1):
    """Run the power method on (A - mu I)^{-1} from k random vectors at once (the columns of V).

    Each step solves (L L^H) W = V and normalizes every column. Stops after `iters` steps, or at
    `stop_time` once at least `min_iters` steps are done. Returns the k vectors and the steps done."""
    V = rng.standard_normal((N, k)) + 1j * rng.standard_normal((N, k))
    V = np.asfortranarray(V / np.linalg.norm(V, axis=0))
    done = 0
    for _ in range(iters):
        if done >= min_iters and time.perf_counter() > stop_time:
            break
        V = cho_solve((L, True), V, check_finite=False)    # V <- (A - mu I)^{-1} V
        V /= np.linalg.norm(V, axis=0)
        done += 1
    return [V[:, j] for j in range(k)], done


# ---------------------------------------------------------------------------------------------
# Local search: L-BFGS with a deadline and a stall test
# ---------------------------------------------------------------------------------------------
class _OutOfTime(Exception):
    """Raised inside the objective to stop scipy at the deadline."""


class _Stalled(Exception):
    """Raised in the callback to stop scipy when the run has stopped improving."""


def lbfgs_until(A, N, theta, deadline, stall=True, m=LBFGS_MEMORY):
    """Run L-BFGS on F from theta. Returns the best (theta, F) seen.

    Stops at the deadline or, if stall=True, when F stops improving (see STALL_ITERS, STALL_REL).
    If scipy stops on its own (for example, its line search fails), we start it again from the best
    point with an empty memory; if that brings no improvement, we stop."""
    best = {"theta": theta.copy(), "f": np.inf}
    history = []                                     # best F after each iteration

    def fun(th):                                     # scipy calls this at every trial point
        if time.perf_counter() > deadline:
            raise _OutOfTime
        f, g = f_and_grad(A, N, th)
        if f < best["f"]:
            best["f"], best["theta"] = f, th.copy()
        return f, g

    def callback(_):                                 # scipy calls this once per iteration
        history.append(best["f"])
        if stall and len(history) > STALL_ITERS:
            old, new = history[-STALL_ITERS - 1], history[-1]
            if old - new < STALL_REL * abs(new):
                raise _Stalled

    while time.perf_counter() < deadline:
        f_before = best["f"]
        try:
            minimize(fun, best["theta"], jac=True, method="L-BFGS-B", callback=callback,
                     options={"maxcor": m,
                              "maxiter": 10**9, "maxfun": 10**9,   # never stop on counts ...
                              "ftol": 0.0, "gtol": 0.0})           # ... or tolerances: we decide
        except (_OutOfTime, _Stalled):
            break
        if best["f"] >= f_before - 1e-15 * abs(f_before):         # starting again did not help
            break
    return best["theta"], best["f"]


# ---------------------------------------------------------------------------------------------
# The solver (called by the grader)
# ---------------------------------------------------------------------------------------------
def solver(param, max_time, log=None):
    """Return a pulse x with |x_n| = 1 and low f(x), by SAFETY * max_time seconds.

    If `log` is a list, the kind ("run" or "polish") and the value of every run are appended to it."""
    start = time.perf_counter()
    deadline = start + SAFETY * max_time
    A, N = param.A, param.N
    rng = np.random.default_rng(0)

    # Start with the given chirp x0 as the best point, so we never return anything worse.
    best_theta = np.angle(param.x0)
    best_f = f_and_grad(A, N, best_theta)[0]

    L, _ = shifted_cholesky(A, N)                    # once; reused by every batch

    starts = []                                      # starting vectors not used yet
    power_iters = None                               # steps the first batch did; later batches match it
    run_times = []                                   # duration of each finished run
    polished = False
    while time.perf_counter() < deadline:
        time_left = deadline - time.perf_counter()
        if run_times and not polished and time_left < POLISH_IF_LEFT * np.mean(run_times):
            # Too little time for another full run: improve the best point instead.
            polished = True
            theta, f = lbfgs_until(A, N, best_theta, deadline, stall=False)
            kind = "polish"
        else:
            # A new run from the next starting point (make a new batch if needed).
            if not starts:
                if power_iters is None:              # first batch: as many steps as fit in the setup time
                    starts, power_iters = inverse_power_block(L, N, BLOCK, POWER_ITERS, rng,
                                                              start + SETUP_FRACTION * max_time,
                                                              MIN_POWER_ITERS)
                else:                                # later batches: the same number of steps
                    starts, _ = inverse_power_block(L, N, BLOCK, power_iters, rng, deadline)
            v = starts.pop(0)
            t_run = time.perf_counter()
            theta, f = lbfgs_until(A, N, np.angle(v), deadline)   # round, then run L-BFGS
            run_times.append(time.perf_counter() - t_run)
            kind = "run"
        if log is not None:
            log.append((kind, f))
        if f < best_f:
            best_theta, best_f = theta, f
    return np.exp(1j * best_theta)


# ---------------------------------------------------------------------------------------------
# Quick check (press Run in PyCharm): our own table, then the official grader
# ---------------------------------------------------------------------------------------------
if __name__ == "__main__":
    import json
    import subprocess

    from problem import load, objective, project

    runs_cfg = json.load(open(PKG / "package.json"))["runs"]        # {"short": 5.0, "long": 20.0}
    runs = ["short", "long"] if RUN == "both" else [RUN]

    if QUICK_TABLE:
        for r in runs:
            max_time = runs_cfg[r]
            print(f"\nIdea 4, {r} run (max_time = {max_time:g} s)")
            print(f"{'instance':10s} {'N':>5s} {'f(x0)':>10s} {'f(final)':>11s} {'runs':>5s} "
                  f"{'best run':>9s} {'time':>6s}")
            for path in sorted((PKG / "public").glob("*.npz")):
                param = load(str(path))
                log = []
                t0 = time.perf_counter()
                x = solver(param, max_time, log)
                el = time.perf_counter() - t0
                f_runs = [f for kind, f in log if kind == "run"]
                print(f"{path.name:10s} {param.N:5d} {objective(param.x0, param):10.5f} "
                      f"{objective(project(x, param), param):11.6f} {len(f_runs):5d} "
                      f"{1 + int(np.argmin(f_runs)) if f_runs else 0:9d} {el:6.2f}")

    # The official check: each instance in a fresh process with one thread, exactly as in grading.
    print("\nOfficial test_solver.py:")
    subprocess.run([sys.executable, str(PKG / "test_solver.py"), str(Path(__file__).resolve()), "--run", RUN],
                   cwd=str(PKG))
