"""Idea 1: sphere relaxation -> round -> GD on phases (spectral initialization)."""
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]       # .../Project_Optim
PKG = ROOT / "radar_package"
sys.path.insert(0, str(PKG))
from problem import load, objective               # noqa: E402


# ---------- objective, gradient, one GD step (same as baseline 1) ----------
def F(theta, A, N):
    x = np.exp(1j * theta)
    return np.real(np.vdot(x, A @ x)) / N


def grad_F(theta, A, N):
    x = np.exp(1j * theta)
    return 2.0 / N * np.imag(np.conj(x) * (A @ x))


def gd_step(theta, A, N, t0=1.0, alpha=1e-4, beta=0.5):
    f = F(theta, A, N)
    g = grad_F(theta, A, N)
    gg = g @ g
    t = t0
    while t > 1e-12:
        theta_new = theta - t * g
        f_new = F(theta_new, A, N)
        if f_new <= f - alpha * t * gg:
            return theta_new, f_new, t
        t *= beta
    return theta, f, 0.0


# ---------- Idea 1: the relaxation ----------
def lam_max(A, iters=50):
    """Largest eigenvalue of A by the power method (A's top eigenvalue dominates here)."""
    v = np.random.default_rng(0).standard_normal(A.shape[0]) + 0j
    for _ in range(iters):
        v = A @ v
        v /= np.linalg.norm(v)
    return np.real(np.vdot(v, A @ v))            # Rayleigh quotient = eigenvalue estimate


def v_min(A, lam, deadline):
    """Eigenvector of the SMALLEST eigenvalue of A.
    Trick: B = lam*I - A has the same eigenvectors, with the order flipped,
    so the power method on B (which finds B's TOP eigenvector) gives v_min of A."""
    v = np.random.default_rng(1).standard_normal(A.shape[0]) + 0j
    while time.time() < deadline:
        for _ in range(20):                       # check the clock every 20 steps
            v = lam * v - A @ v                   # v <- B v, without forming B
            v /= np.linalg.norm(v)
    return v


def solver(param, max_time):
    start = time.time()
    end = start + 0.9 * max_time                 # safety margin
    A, N = param.A, param.N

    # 1) relaxation: |x_n| = 1  ->  ||x||^2 = N, whose solution is u = sqrt(N) * v_min
    lam = lam_max(A)
    v = v_min(A, lam, deadline=start + 0.3 * max_time)   # at most 30% of the time

    # 2) rounding: keep each entry's phase, set its size to 1  (x_n = u_n / |u_n|)
    theta = np.angle(v)                           # sqrt(N) doesn't change the phase

    # safety: if the rounded point is worse than the given chirp, start from the chirp
    if F(theta, A, N) > F(np.angle(param.x0), A, N):
        theta = np.angle(param.x0)

    # 3) polish with GD on the phases until time runs out
    t = 1.0
    while time.time() < end:
        theta, f, t_used = gd_step(theta, A, N, t0=2 * t)
        if t_used == 0.0:
            break
        t = t_used
    return np.exp(1j * theta)


if __name__ == "__main__":
    import subprocess

    RUN = "both"          # "short", "long", or "both"

    print(f"{'instance':10s} {'N':>5s} {'f(x0)':>9s} {'f(round)':>10s} {'f(final)':>10s} {'time':>6s}")
    for path in sorted((PKG / "public").glob("*.npz")):
        param = load(str(path))
        A, N = param.A, param.N
        f0 = objective(param.x0, param)
        # what rounding alone gives (no GD), to see how good the start is
        lam = lam_max(A)
        v = v_min(A, lam, deadline=time.time() + 1.5)
        f_round = objective(np.exp(1j * np.angle(v)), param)
        t0 = time.time()
        x = solver(param, max_time=5)
        print(f"{path.name:10s} {N:5d} {f0:9.4f} {f_round:10.4f} "
              f"{objective(x, param):10.4f} {time.time() - t0:6.2f}")

    print("\n--- official test_solver.py ---")
    subprocess.run([sys.executable, "test_solver.py", str(Path(__file__).resolve()), "--run", RUN],
                   cwd=PKG)