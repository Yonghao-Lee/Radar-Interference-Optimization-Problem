r"""Idea 3: a small neural network that outputs the phases, trained separately on each instance.

The problem:   min f(x) = x^H A x / N   s.t. |x_n| = 1.

Parametrization. We write x_n = exp(i theta_n) and let a network produce the phases,

    theta_n = theta0_n + g_w(phi(n / N)),      n = 0, ..., N-1,

where theta0 is the starting phase vector (the rounded eigenvector of Idea 1),
phi is a fixed "Fourier feature" encoding of the position n / N, and g_w is a small MLP with weights w.
The last layer starts at zero, so at step 0 the network outputs exactly theta0.

"Training" = minimizing L(w) = F(theta(w)) = f(exp(i theta(w))) over the weights w with Adam,
on this one instance, until the time budget runs out. There is no data set: the loss is the objective.

Gradient. By the chain rule, dL/dw = (d theta / d w)^T grad F(theta), and
    dF/dtheta_n = (2/N) Im( conj(x_n) (A x)_n )          (the same formula as in baseline 1).
We compute grad F by hand (one product A @ x) and let PyTorch backpropagate it through the network
with theta.backward(grad F). This avoids a second product with A that autograd would need.

MODEL = "direct" skips the network (theta itself is the parameter): that is plain Adam on the phases,
the comparison that shows whether the network itself helps.
"""
import os
import sys
import math
import time
from pathlib import Path

if __name__ == "__main__":
    # The official runner gives the solver ONE CPU thread; time the quick table the same way.
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"

import numpy as np
import torch
import torch.nn as nn

if __name__ == "__main__":
    torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[2]          # the folder that holds Experiments/
PKG = ROOT / "radar_package"
sys.path.insert(0, str(PKG))

# ---------------------------------------------------------------- settings -----------------------
RUN = "both"            # "short" (5 s), "long" (20 s), or "both"
QUICK_TABLE = True      # False: skip the quick table(s), run only the official grader (halves the time)
CONFIG = dict(
    model="direct",        # "mlp" (neural network) or "direct" (Adam on theta, no network)
    init="spectral",    # "x0" (the chirp) or "spectral" (Lanczos v_min, rounded: the start of Idea 1)
    hidden=32,          # width of the hidden layers
    layers=2,           # number of hidden layers
    n_freq=256,         # number of Fourier features (the encoding has 2 * n_freq entries)
    sigma=0.25,         # frequencies of the features ~ N(0, (sigma * N)^2) cycles per pulse
    lr=2e-2,            # Adam learning rate for the network
    lr_direct=1e-1,     # Adam learning rate on theta (radians) for "direct"
    lanczos_steps=100,  # Lanczos steps for init = "spectral"
    safety=0.9,         # return by safety * max_time
    device="cpu",       # the grader is CPU-only
    dtype="float32",    # "float32" (fast) or "float64"
    seed=0,
)


# ---------------------------------------------------------------- the network --------------------
class FourierMLP(nn.Module):
    """theta_residual(n) = MLP( [cos(2 pi B t), sin(2 pi B t)] ),  t = n / N.

    A plain MLP on the raw input t can only represent very smooth functions ("spectral bias");
    the random Fourier features let it represent phase patterns that oscillate along the pulse
    (Tancik et al., 2020). sigma sets how fast they may oscillate."""

    def __init__(self, N, n_freq, hidden, layers, sigma, gen, dtype):
        super().__init__()
        B = torch.randn(n_freq, generator=gen, dtype=dtype) * sigma * N      # cycles per pulse
        t = torch.arange(N, dtype=dtype) / N
        ang = 2 * math.pi * t[:, None] * B[None, :]                          # N x n_freq
        self.register_buffer("feat", torch.cat([torch.cos(ang), torch.sin(ang)], dim=1))
        mods, d = [], 2 * n_freq
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        last = nn.Linear(d, 1)
        nn.init.zeros_(last.weight)          # start exactly at theta0
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*mods, last)

    def forward(self):
        return self.net(self.feat).squeeze(1)                                # N phases


class Direct(nn.Module):
    """No network: the N phases themselves are the parameters (plain Adam, for comparison)."""

    def __init__(self, N, dtype):
        super().__init__()
        self.delta = nn.Parameter(torch.zeros(N, dtype=dtype))

    def forward(self):
        return self.delta


# ---------------------------------------------------------------- helpers ------------------------
def f_and_grad(A, N, theta):
    """F(theta) and dF/dtheta for x = exp(i theta). One product A @ x."""
    x = torch.polar(torch.ones_like(theta), theta)
    Ax = A @ x
    f = torch.real(torch.vdot(x, Ax)) / N
    g = 2.0 / N * torch.imag(torch.conj(x) * Ax)
    return f, g


def lanczos_vmin(A, N, k, deadline, gen):
    """k Lanczos steps (full re-orthogonalization) -> approximate eigenvector of lambda_min(A).
    Same goal as Idea 1's power method (find v_min), but converges in fewer products A @ q."""
    rdt = A.real.dtype
    q = torch.complex(torch.randn(N, generator=gen, dtype=rdt), torch.randn(N, generator=gen, dtype=rdt))
    q = q / torch.linalg.vector_norm(q)
    Q = torch.zeros(N, k, dtype=A.dtype)
    alpha, beta = [], []
    for j in range(k):
        Q[:, j] = q
        w = A @ q
        alpha.append(torch.real(torch.vdot(q, w)).item())
        Qj = Q[:, :j + 1]
        w = w - Qj @ (Qj.conj().T @ w)          # orthogonalize twice for numerical safety
        w = w - Qj @ (Qj.conj().T @ w)
        b = torch.linalg.vector_norm(w).item()
        if b < 1e-10 or time.perf_counter() > deadline:
            break
        beta.append(b)
        q = w / b
    m = len(alpha)
    T = np.diag(alpha) + np.diag(beta[:m - 1], 1) + np.diag(beta[:m - 1], -1)   # small tridiagonal matrix
    _, S = np.linalg.eigh(T)
    return Q[:, :m] @ torch.as_tensor(S[:, 0], dtype=A.dtype)                  # Ritz vector for lambda_min


# ---------------------------------------------------------------- the solver ---------------------
def solver(param, max_time, **overrides):
    start = time.perf_counter()
    cfg = {**CONFIG, **overrides}
    deadline = start + cfg["safety"] * max_time
    rdt = torch.float32 if cfg["dtype"] == "float32" else torch.float64
    cdt = torch.complex64 if rdt == torch.float32 else torch.complex128
    gen = torch.Generator().manual_seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    N = param.N
    A = torch.as_tensor(param.A, dtype=cdt)
    theta0 = torch.as_tensor(np.angle(param.x0), dtype=rdt)
    f0 = f_and_grad(A, N, theta0)[0].item()

    if cfg["init"] == "spectral":                                            # Idea 1's starting point
        v = lanczos_vmin(A, N, cfg["lanczos_steps"], start + 0.15 * max_time, gen)
        th = torch.angle(v).to(rdt)
        if f_and_grad(A, N, th)[0].item() < f0:
            theta0 = th

    if cfg["model"] == "mlp":
        model = FourierMLP(N, cfg["n_freq"], cfg["hidden"], cfg["layers"], cfg["sigma"], gen, rdt)
        lr = cfg["lr"]
    else:
        model = Direct(N, rdt)
        lr = cfg["lr_direct"]
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    t_start = time.perf_counter()
    best_f, best_theta = math.inf, theta0.clone()
    while True:
        now = time.perf_counter()
        if now >= deadline:
            break
        # cosine learning-rate schedule over the wall-clock budget: large steps first, fine steps last
        frac = (now - t_start) / max(deadline - t_start, 1e-9)
        for gr in opt.param_groups:
            gr["lr"] = lr * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))
        opt.zero_grad(set_to_none=True)
        theta = theta0 + model()                                             # forward pass: N phases
        with torch.no_grad():
            f, g = f_and_grad(A, N, theta.detach())                         # objective and dF/dtheta
        fv = f.item()
        if fv < best_f:                                                      # keep the best point seen
            best_f, best_theta = fv, theta.detach().clone()
        theta.backward(g)                                                    # backprop dF/dtheta into w
        opt.step()

    return torch.polar(torch.ones_like(best_theta), best_theta).to(torch.complex128).numpy()


# ---------------------------------------------------------------- quick check in PyCharm ---------
if __name__ == "__main__":
    import json
    import subprocess

    from problem import load, objective, project

    runs_cfg = json.load(open(PKG / "package.json"))["runs"]          # {"short": 5.0, "long": 20.0}
    run_names = ["short", "long"] if RUN == "both" else [RUN]         # "both" -> one table per run

    if QUICK_TABLE:
        for run_name in run_names:
            max_time = runs_cfg[run_name]
            print(f"\nIdea 3 (NN, model={CONFIG['model']}), {run_name} run (max_time = {max_time:g} s)")
            print(f"{'instance':10s} {'N':>5s} {'f(x0)':>10s} {'f(final)':>11s} {'time':>6s}")
            for path in sorted((PKG / "public").glob("*.npz")):
                param = load(str(path))
                t0 = time.perf_counter()
                x = solver(param, max_time)
                el = time.perf_counter() - t0                         # elapsed time
                print(f"{path.name:10s} {param.N:5d} {objective(param.x0, param):10.5f} "
                      f"{objective(project(x, param), param):11.6f} {el:6.2f}")

    # The official check: each instance in a fresh process, one thread, exactly as in grading.
    print("\nOfficial test_solver.py:")
    subprocess.run([sys.executable, str(PKG / "test_solver.py"), str(Path(__file__).resolve()), "--run", RUN],
                   cwd=str(PKG))