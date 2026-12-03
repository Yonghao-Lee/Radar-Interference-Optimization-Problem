r"""Idea 4: inverse power iteration starts + L-BFGS + restarts.

This is Idea 2 (spectral start + L-BFGS on the phases) with two changes:
  (1) the starting points come from the power method applied to (A - mu I)^{-1} instead of sigma I - A
      ("inverse power iteration"), which gives MUCH better low-energy starting points;
  (2) when L-BFGS has converged to a local minimum, we restart from a new starting point of the same kind
      and keep the best, so the solver uses the whole time budget instead of stopping after a few seconds.

The problem
-----------
    minimize  f(x) = (1/N) x^H A x     s.t.  |x_n| = 1,  n = 1..N,

with A Hermitian. Writing x_n = e^{i theta_n} turns it into an unconstrained problem in theta in R^N:

    F(theta) = (1/N) x(theta)^H A x(theta),        grad F(theta)_n = (2/N) Im( conj(x_n) (A x)_n ).

F is NOT convex (the set {|x_n| = 1} is not convex, course notes Ch. 2), so a local method such as L-BFGS
stops at a local minimum, and WHICH local minimum it reaches depends on where it starts. Hence two levers:
good starting points, and several of them.

Step 1: why the eigenvectors of the smallest eigenvalues are good starting points (Rayleigh quotient, 6.1.1)
---------------------------------------------------------------------------------------------------------------
Relax |x_n| = 1 to the single constraint ||x||^2 = N. Then f(x) = (1/N) x^H A x = R(x), the Rayleigh quotient
R(x) = x^H A x / x^H x, whose minimum is lambda_min(A), attained at the eigenvector v_min. More generally every
vector v in the span of the eigenvectors with small eigenvalues has a small R(v). Rounding such a vector,
x_n = v_n / |v_n|, gives an allowed pulse that already "points" into the low-energy directions of A.

Step 2: computing such vectors: the power method on (A - mu I)^{-1} (6.1.3)
-----------------------------------------------------------------------------
Idea 2 ran the power method on sigma I - A (sigma >= lambda_max). Its convergence rate (6.1.3) is

    (sigma - lambda_2) / (sigma - lambda_min)  ~  1 - 1e-4 / 14   on our instances,

because the bottom eigenvalues are ~1e-3 apart while sigma ~ 14. So 300 iterations hardly move towards
v_min: the start is only a weakly filtered random vector.

Inverse power iteration fixes this. Take a shift mu < lambda_min(A). Then A - mu I is positive definite, its
eigenvectors are those of A, with eigenvalues lambda_i - mu > 0, so (A - mu I)^{-1} has the SAME eigenvectors
with eigenvalues 1 / (lambda_i - mu), and the LARGEST of these belongs to lambda_min. The power method

    v <- (A - mu I)^{-1} v,   v <- v / ||v||

therefore converges to v_min (6.1.3), and after p steps the component of v along v_i is multiplied by

    ( (lambda_min - mu) / (lambda_i - mu) )^p.

With mu just below lambda_min this factor is tiny for every high-energy direction (e.g. lambda_min ~ 0,
mu = -0.02, lambda_i = 0.5: (0.02/0.52)^10 ~ 1e-14), so after ~10 steps v lies in the low-energy subspace.
We do 10 to 40 steps (as many as fit in 40% of max_time, Cholesky included). That is enough to remove the
high-energy directions and to favour the most negative eigenvalues (type C), but the bottom eigenvalues of B
and D are nearly equal (gaps ~1e-4), so it does NOT single out v_min: each random starting vector gives a
DIFFERENT combination of the bottom eigenvectors. That is exactly what we want for restarts: many different
starting points, all with a small Rayleigh quotient.

Why this matters (measured, C_2): L-BFGS from the rounded power-method start of Idea 2 ends at 0.0136; from
the rounded EXACT v_min it ends at 0.0086. A better eigenvector gives a better local minimum.

How we apply (A - mu I)^{-1} without inverting a matrix: one Cholesky factorization A - mu I = L L^H
(course notes Ch. 1), then each step is two triangular solves (L y = v, then L^H w = y), which cost O(N^2),
like one product A v. The factorization costs O(N^3 / 3), once (0.35 s for N = 2048, 1.6 s for N = 4096 on
one core of Claude's cloud machine).

How we choose mu without knowing lambda_min: Ch. 1, "X > 0 iff X has a Cholesky decomposition". We try
mu = -c * s with s = |trace(A)| / N (the average eigenvalue size of A) and c = 0.02. If the factorization fails,
A - mu I is not positive definite, i.e. mu >= lambda_min, and we try again with c four times larger. The
factorization itself certifies that mu < lambda_min.

We run k power iterations at once (the columns of an N x k matrix V), from k independent random vectors.
They are k independent power-method runs; doing them together just makes the triangular solves faster.

Step 3: local phase, L-BFGS (a cheap approximation to Newton's step, 5.1.1 and the BB step of 4.1)
-------------------------------------------------------------------------------------------------
Newton's method (5.1.1) steps d = -[hess F]^{-1} grad F, but the Hessian is N x N. L-BFGS keeps the last m
pairs s_k = theta_{k+1} - theta_k, y_k = g_{k+1} - g_k and builds from them an approximation H_k of the
inverse Hessian that satisfies the secant condition H y_k = s_k (the Barzilai-Borwein step of 4.1 is the same
idea with H = t I). One step costs about one product A x, like a gradient step, but uses curvature
information. We use scipy's implementation (method='L-BFGS-B' without bounds = plain L-BFGS, with a Wolfe
line search).

When is a run "finished"? When F improved by less than STALL_REL (relative) over the last STALL_ITERS
iterations: we are at (practically) a local minimum, and the remaining time is better spent elsewhere.

Step 4: restarts and the end of the budget
------------------------------------------
After a run finishes, round the next column of V and run L-BFGS again; when the columns are used up, make a
new block from new random vectors (the Cholesky factor is reused). Keep the best theta over all runs.
When the time left is shorter than a typical run, a new run could not finish, so instead we continue L-BFGS
from the best point found ("polishing") until the deadline.

Time budget
-----------
Everything returns by SAFETY * max_time. scipy does not know about wall-clock time, so the objective checks
the clock on every call and raises an exception past the deadline; we then return the best theta seen.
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
from scipy.linalg import cho_solve, cholesky
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]          # the folder that holds Experiments/
PKG = ROOT / "radar_package"                         # the student package (problem.py, public/, test_solver.py)
sys.path.insert(0, str(PKG))

# ---- settings ----
RUN = "both"                  # "short" (5 s), "long" (20 s) or "both": which runs the __main__ block does
QUICK_TABLE = True            # True: print our own quick table before the official grader
SAFETY = 0.9                  # return by SAFETY * max_time
SHIFT_C = 0.02                # first try mu = -SHIFT_C * |trace(A)| / N; multiplied by 4 while Cholesky fails
BLOCK = 4                     # k: starting vectors made per block (k independent power-method runs)
POWER_ITERS = 40              # p: inverse power iterations per block (at most)
MIN_POWER_ITERS = 10          # ... and at least (unless the deadline comes first)
SETUP_FRACTION = 0.4          # the first block stops iterating at this fraction of max_time (Cholesky included)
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

    Try mu = -c * s, s = |trace(A)| / N. Cholesky exists iff A - mu I is positive definite (course notes Ch. 1),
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
# the solver (this is what the official runner imports)
# ---------------------------------------------------------------------------------------------
def solver(param, max_time, log=None):
    start = time.perf_counter()
    deadline = start + SAFETY * max_time
    A, N = param.A, param.N
    rng = np.random.default_rng(0)

    # best point so far: the given chirp x0 (so we never return something worse than it)
    best_theta = np.angle(param.x0)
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
                if power_iters is None:      # first block: as many steps as fit in SETUP_FRACTION * max_time
                    starts, power_iters = inverse_power_block(L, N, BLOCK, POWER_ITERS, rng,
                                                              start + SETUP_FRACTION * max_time,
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


# ---------------------------------------------------------------------------------------------
# quick check in PyCharm: results tables, then the official grader
# ---------------------------------------------------------------------------------------------
if __name__ == "__main__":
    import json
    import subprocess

    from problem import load, objective, project

    runs_cfg = json.load(open(PKG / "package.json"))["runs"]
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
                n_runs = sum(1 for kind, _ in log if kind == "run")
                f_runs = [f for kind, f in log if kind == "run"]
                print(f"{path.name:10s} {param.N:5d} {objective(param.x0, param):10.5f} "
                      f"{objective(project(x, param), param):11.6f} {n_runs:5d} "
                      f"{1 + int(np.argmin(f_runs)) if f_runs else 0:9d} {el:6.2f}")

    # The official check: each instance in a fresh process, one thread, exactly as in grading.
    print("\nOfficial test_solver.py:")
    subprocess.run([sys.executable, str(PKG / "test_solver.py"), str(Path(__file__).resolve()), "--run", RUN],
                   cwd=str(PKG))
