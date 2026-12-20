"""Neural-network solver: a small network that outputs the phases, trained separately on each instance.

The problem:   min f(x) = x^H A x / N   s.t. |x_n| = 1.

Parametrization. We write x_n = exp(i theta_n) and let a network produce the phases,

    theta_n = theta0_n + g_w(phi(n / N)),      n = 0, ..., N-1,

where theta0 is a starting phase vector (the chirp x0, or the rounded Lanczos eigenvector of lanczos_gd.py),
phi is a fixed "Fourier feature" encoding of the position n / N, and g_w is a small MLP with weights w.
The last layer starts at zero, so at step 0 the network outputs exactly theta0.

"Training" = minimizing L(w) = F(theta(w)) = f(exp(i theta(w))) over the weights w with Adam,
on this one instance, until the time budget runs out. There is no data set: the loss is the objective.

Gradient. By the chain rule, dL/dw = (d theta / d w)^T  grad F(theta), and
    dF/dtheta_n = (2/N) Im( conj(x_n) (A x)_n )          (the same formula as in gradient_descent.py).
We compute grad F by hand (one product A @ x) and let PyTorch backpropagate it through the network
with theta.backward(grad F). This avoids a second product with A that autograd would need.

MODEL = "direct" skips the network (theta itself is the parameter) and is the ablation: Adam on the
phases. MODEL = "mlp" is the neural network.
POLISH > 0 spends the last POLISH fraction of the time on L-BFGS on theta, starting from the best
network output (a hybrid; the pure network is POLISH = 0).
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------- settings -----------------------
CONFIG = dict(
    model="mlp",        # "mlp" (neural network) or "direct" (Adam on theta, no network)
    init="spectral",    # "x0" (the chirp) or "spectral" (Lanczos v_min, rounded, as in lanczos_gd.py)
    hidden=32,          # width of the hidden layers
    layers=2,           # number of hidden layers
    n_freq=256,         # number of Fourier features (the encoding has 2 * n_freq entries)
    sigma=0.25,         # frequencies of the features ~ N(0, (sigma * N)^2) cycles per pulse
    lr=2e-2,            # Adam learning rate for the network (for "direct": lr_direct)
    lr_direct=1e-1,     # Adam learning rate on theta (radians) for "direct"
    polish=0.0,         # fraction of the time for L-BFGS at the end (0 = pure network)
    lanczos_steps=100,  # Lanczos steps for init = "spectral"
    safety=0.9,         # return by safety * time_limit
    device=None,        # None: "cuda" if available, else "cpu"
    dtype="float32",    # "float32" (fast, fine on GPU) or "float64"
    seed=0,
)


# ---------------------------------------------------------------- the network --------------------
class FourierMLP(nn.Module):
    """theta_residual(n) = MLP( [cos(2 pi B t), sin(2 pi B t)] ),  t = n / N.

    Plain MLPs on the raw input t can only represent very smooth functions ("spectral bias");
    the random Fourier features let the network represent phase patterns that oscillate along the
    pulse (Tancik et al., 2020). sigma sets how fast they may oscillate."""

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
    """No network: the N phases themselves are the parameters (the ablation)."""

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
    """k Lanczos steps (full re-orthogonalization) -> approximate eigenvector of lambda_min(A)."""
    rdt = A.real.dtype
    q = torch.complex(torch.randn(N, generator=gen, dtype=rdt), torch.randn(N, generator=gen, dtype=rdt)).to(A.device)
    q = q / torch.linalg.vector_norm(q)
    Q = torch.zeros(N, k, dtype=A.dtype, device=A.device)
    alpha, beta = [], []
    for j in range(k):
        Q[:, j] = q
        w = A @ q
        alpha.append(torch.real(torch.vdot(q, w)).item())
        Qj = Q[:, :j + 1]
        w = w - Qj @ (Qj.conj().T @ w)
        w = w - Qj @ (Qj.conj().T @ w)
        b = torch.linalg.vector_norm(w).item()
        if b < 1e-10 or time.perf_counter() > deadline:
            break
        beta.append(b)
        q = w / b
    m = len(alpha)
    T = np.diag(alpha) + np.diag(beta[:m - 1], 1) + np.diag(beta[:m - 1], -1)
    _, S = np.linalg.eigh(T)
    return Q[:, :m] @ torch.as_tensor(S[:, 0], dtype=A.dtype, device=A.device)


def lbfgs_polish(A, N, theta, deadline, m=10):
    """L-BFGS on theta with Armijo backtracking (the same method as in lanczos_gd.py)."""
    f, g = f_and_grad(A, N, theta)
    S, Y = [], []
    while time.perf_counter() < deadline:
        q = g.clone()
        al = []
        for s, y in zip(reversed(S), reversed(Y)):
            a = torch.dot(s, q) / torch.dot(y, s)
            al.append(a)
            q -= a * y
        q *= (torch.dot(S[-1], Y[-1]) / torch.dot(Y[-1], Y[-1])) if S else 0.1 / g.abs().max().clamp_min(1e-12)
        for (s, y), a in zip(zip(S, Y), reversed(al)):
            q += (a - torch.dot(y, q) / torch.dot(y, s)) * s
        d = -q
        slope = torch.dot(g, d).item()
        if slope >= 0:
            S, Y = [], []
            d = -g * 0.1 / g.abs().max().clamp_min(1e-12)
            slope = torch.dot(g, d).item()
        if abs(slope) < 1e-30:
            break
        t = 1.0
        while True:
            f_new, g_new = f_and_grad(A, N, theta + t * d)
            if f_new.item() <= f.item() + 1e-4 * t * slope or t < 1e-10:
                break
            t *= 0.5
        s, y = t * d, g_new - g
        if torch.dot(s, y).item() > 1e-16:
            S.append(s); Y.append(y)
            if len(S) > m:
                S.pop(0); Y.pop(0)
        theta, f, g = theta + s, f_new, g_new
    return theta, f.item()


# ---------------------------------------------------------------- the solver ---------------------
def solve(problem, time_limit, **overrides):
    start = time.perf_counter()
    cfg = {**CONFIG, **overrides}
    deadline = start + cfg["safety"] * time_limit
    dev = torch.device(cfg["device"] or ("cuda" if torch.cuda.is_available() else "cpu"))
    rdt = torch.float32 if cfg["dtype"] == "float32" else torch.float64
    cdt = torch.complex64 if rdt == torch.float32 else torch.complex128
    gen = torch.Generator().manual_seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    N = problem.N
    A = torch.as_tensor(problem.A, dtype=cdt, device=dev)                      # the transfer counts in the time
    theta0 = torch.as_tensor(np.angle(problem.x0), dtype=rdt, device=dev)
    f0 = f_and_grad(A, N, theta0)[0].item()

    if cfg["init"] == "spectral":                                            # the Lanczos starting point
        v = lanczos_vmin(A, N, cfg["lanczos_steps"], start + 0.15 * time_limit, gen)
        th = torch.angle(v).to(rdt)
        if f_and_grad(A, N, th)[0].item() < f0:
            theta0 = th

    if cfg["model"] == "mlp":
        model = FourierMLP(N, cfg["n_freq"], cfg["hidden"], cfg["layers"], cfg["sigma"], gen, rdt)
        lr = cfg["lr"]
    else:
        model = Direct(N, rdt)
        lr = cfg["lr_direct"]
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    t_net_end = deadline - cfg["polish"] * (deadline - start)               # when the network phase stops
    t_net_start = time.perf_counter()
    best_f, best_theta = math.inf, theta0.clone()
    steps, hist = 0, []                                                      # hist: (seconds, f) for plots
    while True:
        now = time.perf_counter()
        if now >= t_net_end:
            break
        # cosine learning-rate schedule over the wall-clock budget: large steps first, fine steps last
        frac = (now - t_net_start) / max(t_net_end - t_net_start, 1e-9)
        for gr in opt.param_groups:
            gr["lr"] = lr * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))
        opt.zero_grad(set_to_none=True)
        theta = theta0 + model()                                             # forward pass: N phases
        with torch.no_grad():
            f, g = f_and_grad(A, N, theta.detach())                         # objective and dF/dtheta
        fv = f.item()                                                        # (.item() also syncs the GPU)
        if fv < best_f:
            best_f, best_theta = fv, theta.detach().clone()
        hist.append((now - start, fv))
        theta.backward(g)                                                    # backprop dF/dtheta into w
        opt.step()
        steps += 1

    theta = best_theta
    if cfg["polish"] > 0:
        theta, _ = lbfgs_polish(A, N, theta, deadline)

    solve.info = dict(steps=steps, device=str(dev), f_net=best_f, hist=hist)   # for the notebook
    return torch.polar(torch.ones_like(theta), theta).cpu().to(torch.complex128).numpy()
