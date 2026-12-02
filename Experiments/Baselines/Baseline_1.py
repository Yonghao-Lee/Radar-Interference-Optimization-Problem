"""Baseline 1: gradient descent on the phases, with backtracking (Armijo)."""
import sys
import time
from pathlib import Path

import numpy as np

# --- make radar_package importable from Experiments/Baselines/ ---
ROOT = Path(__file__).resolve().parents[2]      # .../Project_Optim
PKG = ROOT / "radar_package"
sys.path.insert(0, str(PKG))                     # lets us write "from problem import ..."
from problem import load, objective              # noqa: E402


def F(theta, A, N):
    """Objective as a function of the phases: F(theta) = (1/N) x^H A x."""
    x = np.exp(1j * theta)                       # x_n = e^{i theta_n}, so |x_n| = 1 automatically
    return np.real(np.vdot(x, A @ x)) / N        # vdot conjugates x; real drops 1e-16 noise


def grad_F(theta, A, N):
    """dF/dtheta_n = (2/N) Im( conj(x_n) (Ax)_n )."""
    x = np.exp(1j * theta)
    return 2.0 / N * np.imag(np.conj(x) * (A @ x))   # a REAL vector in R^N


def gd_step(theta, A, N, t0=1.0, alpha=1e-4, beta=0.5):
    """One gradient step; backtrack until F(theta - t g) <= F(theta) - alpha t ||g||^2."""
    f = F(theta, A, N)
    g = grad_F(theta, A, N)
    gg = g @ g                                   # ||g||^2
    t = t0
    while t > 1e-12:
        theta_new = theta - t * g                # trial step downhill
        f_new = F(theta_new, A, N)
        if f_new <= f - alpha * t * gg:          # sufficient decrease: accept
            return theta_new, f_new, t
        t *= beta                                # too big: halve and retry
    return theta, f, 0.0                         # no progress possible


def solver(param, max_time):
    """Interface required by test_solver.py: return a complex vector x of length N."""
    start = time.time()
    deadline = start + 0.9 * max_time            # safety margin: late answers score nothing
    A, N = param.A, param.N
    theta = np.angle(param.x0)                   # start from the given chirp
    t = 1.0
    while time.time() < deadline:
        theta, f, t_used = gd_step(theta, A, N, t0=2 * t)  # try a slightly bigger step than last time
        if t_used == 0.0:                        # backtracking failed: we're at a stationary point
            break
        t = t_used
    return np.exp(1j * theta)                    # back to x with |x_n| = 1


if __name__ == "__main__":
    import subprocess

    RUN = "both"          # "short" (5 s each, ~1 min), "long" (20 s each), or "both" (~5 min)

    # 1) my own quick table over all 12 public instances
    print(f"{'instance':10s} {'N':>5s} {'f(x0)':>9s} {'f(final)':>10s} {'lam_min':>9s} {'time':>6s}")
    for path in sorted((PKG / "public").glob("*.npz")):
        param = load(str(path))
        lam_min = np.linalg.eigvalsh(param.A)[0]      # lower bound: no x can go below this
        f0 = objective(param.x0, param)
        t_start = time.time()
        x = solver(param, max_time=5)
        elapsed = time.time() - t_start
        print(f"{path.name:10s} {param.N:5d} {f0:9.4f} {objective(x, param):10.4f} "
              f"{lam_min:9.4f} {elapsed:6.2f}")

    # 2) the official grader, exactly as in grading
    print("\n--- official test_solver.py ---")
    subprocess.run([sys.executable, "test_solver.py", str(Path(__file__).resolve()), "--run", RUN],
                   cwd=PKG)                       # runs inside radar_package, like grading