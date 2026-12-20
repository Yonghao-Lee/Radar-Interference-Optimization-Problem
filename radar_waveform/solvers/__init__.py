"""All methods, by name. Each one is solve(problem, time_limit) -> x.

    spectral_restarts   inverse-power-iteration starts + L-BFGS + restarts     (the best method)
    power_lbfgs         power-method spectral start + L-BFGS
    lanczos_gd          Lanczos spectral start + gradient descent
    gradient_descent    baseline: gradient descent on the phases from the chirp
    mm                  baseline: majorization-minimization  x <- phase((lam I - A) x)
    neural              a per-instance neural network trained with Adam (needs PyTorch; experimental)
"""
import importlib

SOLVERS = ["spectral_restarts", "power_lbfgs", "lanczos_gd", "gradient_descent", "mm", "neural"]


def get(name):
    """The solve function of the method called name (imported only when asked for)."""
    if name not in SOLVERS:
        raise KeyError(f"unknown solver {name!r}; choose from {SOLVERS}")
    return importlib.import_module(f"{__name__}.{name}").solve
