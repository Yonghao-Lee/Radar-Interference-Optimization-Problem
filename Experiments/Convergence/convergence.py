r"""Objective against time, for the baselines and our ideas (the plot the handout asks for).

How it works: we replace the matrix A by a subclass of numpy.ndarray that behaves exactly like A, except
that every product A @ x with a feasible x (all |x_n| = 1) also records the time and f(x) = x^H A x / N.
Every solver evaluates f through A @ x, so this traces any solver without changing its code.
We plot the best f found so far against time.

Each (solver, instance) runs in a fresh process with one CPU thread, like the grader, for the long run
(20 s; the solvers return at 0.9 * 20 = 18 s). The short-run deadline (4.5 s) is marked on the plot.

    python convergence.py            # runs everything (about 6 minutes), then plots
    python convergence.py --plot     # only plots, from the saved traces
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                       # project folder
PKG = ROOT / "radar_package"
OUT = HERE / "traces.json"

SOLVERS = {                                  # label -> solver file (order = legend and color order)
    "Baseline 1 (GD)": ROOT / "Experiments/Baselines/Baseline_1.py",
    "Idea 1 (spectral + GD)": ROOT / "Experiments/Idea_1/Idea_1.py",
    "Idea 2 (spectral + L-BFGS)": ROOT / "Experiments/Idea_2/Idea_2.py",
    "Idea 4 (ours)": ROOT / "Experiments/Idea_4/Idea_4.py",
}
INSTANCES = ["A_1.npz", "B_1.npz", "C_2.npz", "D_1.npz"]   # one per type
MAX_TIME = 20.0


def trace_one(solver_path, instance, max_time):
    """Run one solver on one instance and return [(t, best f so far), ...]. Runs in its own process."""
    import importlib.util
    import numpy as np
    sys.path.insert(0, str(PKG))
    from problem import load

    param = load(str(PKG / "public" / instance))
    N = param.N
    record, best = [], [np.inf]
    t0 = [None]

    class Tracked(np.ndarray):
        def __matmul__(self, other):
            y = np.asarray(self) @ other
            if t0[0] is not None and np.ndim(other) == 1 and np.max(np.abs(np.abs(other) - 1.0)) < 1e-6:
                f = float(np.real(np.vdot(other, y))) / N
                if f < best[0]:
                    best[0] = f
                    record.append((time.perf_counter() - t0[0], f))
            return y

    param.A = np.asarray(param.A).view(Tracked)
    spec = importlib.util.spec_from_file_location("solver_mod", solver_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t0[0] = time.perf_counter()
    mod.solver(param, max_time)
    record.append((time.perf_counter() - t0[0], best[0]))     # flat line to the end
    return record


def run_all():
    env = {**os.environ, **{v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")}}
    traces = {}
    for inst in INSTANCES:
        for label, path in SOLVERS.items():
            print(f"{inst}  {label} ...", flush=True)
            res = subprocess.run([sys.executable, __file__, "--one", str(path), inst, str(MAX_TIME)],
                                 env=env, capture_output=True, text=True, check=True)
            traces.setdefault(inst, {})[label] = json.loads(res.stdout.strip().splitlines()[-1])
    OUT.write_text(json.dumps(traces))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # validated categorical order (blue, orange, aqua, yellow)
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    traces = json.loads(OUT.read_text())
    titles = {"A": "Type A (N = 64)", "B": "Type B (N = 2048)", "C": "Type C (N = 2048, wanted signals)",
              "D": "Type D (N = 4096)"}

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    for ax, inst in zip(axes.flat, INSTANCES):
        ends = []
        for (label, rec), c in zip(traces[inst].items(), colors):
            t = [p[0] for p in rec]
            f = [p[1] for p in rec]
            ax.step(t, f, where="post", color=c, lw=2, label=label)
            ends.append((f[-1], label, c))
        ax.axvline(0.9 * 5.0, color=ink2, lw=1, ls="--")
        ax.text(0.9 * 5.0, 1.0, " short-run deadline", transform=ax.get_xaxis_transform(),
                color=ink2, fontsize=9, va="top")
        if inst[0] != "A":
            ax.set_yscale("log")
            ax.set_ylim(top=0.3)                 # the first points (~1) would squash the interesting part
        else:
            lo = min(e[0] for e in ends)
            ax.set_ylim(lo - 0.15, lo + 0.6)
        ax.set_xlim(0, 0.9 * MAX_TIME + 0.2)
        # direct labels at the line ends (identity is not color alone); spread them so they don't collide
        ends.sort()
        ylo, yhi = ax.get_ylim()
        log = ax.get_yscale() == "log"
        import math
        pos = [math.log10(e[0]) if log else e[0] for e in ends]
        gap = (math.log10(yhi) - math.log10(ylo) if log else yhi - ylo) * 0.06
        for i in range(1, len(pos)):
            pos[i] = max(pos[i], pos[i - 1] + gap)
        for (v, label, c), p in zip(ends, pos):
            y = 10 ** p if log else p
            ax.annotate(f"{label.split(' (')[0]}  {v:.4g}", xy=(1.02, y), xycoords=ax.get_yaxis_transform(),
                        ha="left", va="center", fontsize=9, color=ink, annotation_clip=False)
        ax.set_title(f"{titles[inst[0]]}: {inst[:-4]}", loc="left", fontsize=12, color=ink)
        ax.set_xlabel("time (s)", color=ink2)
        ax.set_ylabel("best objective so far" + (" (log scale)" if inst[0] != "A" else ""), color=ink2)
        ax.grid(True, color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(grid)
        ax.tick_params(colors=ink2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False, fontsize=10)
    out = HERE / "convergence.png"
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        print(json.dumps(trace_one(sys.argv[2], sys.argv[3], float(sys.argv[4]))))
    elif len(sys.argv) > 1 and sys.argv[1] == "--plot":
        plot()
    else:
        run_all()
        plot()
