# Unimodular radar waveform design under interference

**Authors:** Yonghao Lee and Ziv Tamir

Fast solvers for a non-convex quadratic program with unit-modulus constraints: design the phases of a radar
pulse so that it puts as little energy as possible on the other emitters in a crowded band, in a few seconds
on one CPU core, for pulses of up to 4096 samples.

The main method, **spectral restarts**, combines inverse power iteration (to get many cheap, low-energy
starting points) with L-BFGS on the phases. On crowded-band instances it reaches objective values
**1.6–2.9× lower** than the classical gradient and majorization-minimization methods in the same time.

## The problem

A pulse is a vector $x \in \mathbb{C}^N$. The radar's amplifier runs at full power, so every sample has
modulus one and only the phases are free:

$$
\min_{x \in \mathbb{C}^N} \; f(x) = \frac{1}{N}\, x^H A x
\qquad \text{s.t.} \qquad |x_n| = 1, \quad n = 1, \dots, N,
\qquad
A = \sum_i c_i c_i^H - \sum_j s_j s_j^H .
$$

Each interference source $c_i$ is a burst localized in time and frequency (a long tone, a short burst or a
chirp), and $|c_i^H x|^2$ is the energy the pulse puts on it; the optional wanted signals $s_j$ reward
correlation. $A$ is Hermitian and, with wanted signals, indefinite. The objective is a quadratic form, but the
feasible set (a torus) is not convex, so the problem is NP-hard in general (it contains MAX-CUT-type
problems). A lower bound comes from relaxing $|x_n| = 1$ to $\|x\|^2 = N$: then $f(x) \ge \lambda_{\min}(A)$.

This formulation follows the radar code-design literature, e.g. De Maio et al., *IEEE Trans. Signal
Processing* 2008; Soltanalian and Stoica, *IEEE Trans. Signal Processing* 2014; Aubry et al., *IEEE Trans.
Aerospace and Electronic Systems* 2014.

## Methods

Writing $x_n = e^{i\theta_n}$ removes the constraint:

$$
F(\theta) = \frac{1}{N}\, x(\theta)^H A\, x(\theta), \qquad
\frac{\partial F}{\partial \theta_n} = \frac{2}{N}\, \operatorname{Im}\!\big(\overline{x_n}\,(A x)_n\big),
$$

at the cost of one product $Ax$ per gradient. All methods below are `solve(problem, time_limit)`.

| Method | Idea |
|---|---|
| `gradient_descent` (baseline) | gradient descent on $\theta$ with Armijo backtracking, from the linear chirp |
| `mm` (baseline) | majorization-minimization $x \leftarrow \operatorname{phase}\big((\lambda I - A)x\big)$, $\lambda \ge \lambda_{\max}(A)$; monotone, no step size |
| `lanczos_gd` | sphere relaxation: Lanczos estimate of the bottom eigenvector of $A$, rounded to unit modulus, then gradient descent |
| `power_lbfgs` | bottom eigenvector by the power method on $\sigma I - A$, rounded, then L-BFGS |
| **`spectral_restarts`** | many starts from inverse power iteration, L-BFGS from each, keep the best |
| `neural` (experimental) | a small Fourier-feature network that outputs $\theta$, trained per instance with Adam (PyTorch) |

### Spectral restarts

1. **Low-energy starting points.** Vectors in the span of the bottom eigenvectors of $A$ have a small
   Rayleigh quotient, and rounding them ($\theta_n = \arg v_n$) gives good feasible pulses. The plain power
   method converges far too slowly here (the bottom eigenvalues are about $10^{-3}$ apart while
   $\lambda_{\max} \approx 15$), so we use **inverse power iteration**
   $v \leftarrow (A - \mu I)^{-1} v$ with a shift $\mu < \lambda_{\min}(A)$. After $p$ steps the component
   along eigenvector $v_i$ is scaled by $\big((\lambda_{\min} - \mu)/(\lambda_i - \mu)\big)^p$, so 10–40 steps
   remove the high-energy directions.
2. **Cheap solves.** One Cholesky factorization $A - \mu I = L L^H$ (done once) turns each step into two
   triangular solves. The shift is found by trial: the factorization exists iff $A - \mu I \succ 0$, i.e. iff
   $\mu < \lambda_{\min}(A)$.
3. **Diversity for free.** The bottom eigenvalues are nearly equal, so different random vectors converge to
   *different* low-energy combinations: exactly what restarts need.
4. **Local search and budget.** SciPy's L-BFGS runs from each start until it stalls; the best local minimum is
   kept, and when the time left is shorter than one run the best point is polished until $0.9\,T$.

The module docstring of
[`radar_waveform/solvers/spectral_restarts.py`](radar_waveform/solvers/spectral_restarts.py) explains every
step in more detail.

## Results

Three random instances per scenario, one CPU thread per run, objective $f$ (lower is better), mean per
scenario. $\lambda_{\min}(A)$ is the lower bound from the sphere relaxation.

| Scenario | Time | $\lambda_{\min}(A)$ | gradient descent | MM | Lanczos + GD | power + L-BFGS | **spectral restarts** |
|---|---|---|---|---|---|---|---|
| crowded | 5 s | 0.0022 | 0.0285 | 0.0369 | 0.0188 | 0.0148 | **0.0125** |
| crowded | 20 s | | 0.0192 | 0.0231 | 0.0153 | 0.0130 | **0.0117** |
| crowded_wanted | 5 s | −0.0050 | 0.0270 | 0.0330 | 0.0157 | 0.0139 | **0.0095** |
| crowded_wanted | 20 s | | 0.0183 | 0.0224 | 0.0112 | 0.0123 | **0.0088** |
| long | 5 s | 0.0021 | 0.0400 | 0.0665 | 0.0274 | 0.0162 | **0.0161** |
| long | 20 s | | 0.0227 | 0.0301 | 0.0159 | 0.0122 | **0.0108** |

* Spectral restarts is the best method on 17 of the 18 instance runs of the three large scenarios; its one loss is
  `long_0` at 5 s, where factoring the $4096 \times 4096$ matrix leaves time for only a few restarts and
  the cheaper single start of `power_lbfgs` is slightly ahead (0.0170 vs 0.0175).
* On the `small` scenario ($N = 64$) every method reaches the same value: the landscape is easy.
* The starting point matters more than the local optimizer: rounding an eigenvector of the bottom of the
  spectrum and then running L-BFGS beats running L-BFGS from the chirp, and better eigenvectors give better
  local minima.
* The neural solver (`neural`) did not beat the plain spectral start + gradient descent on one CPU core in
  earlier experiments, and is not part of the benchmark.

Full per-instance tables: [`results/RESULTS.md`](results/RESULTS.md) (raw data in `results/results.csv`).

## Benchmark instances

`radar_waveform.problem.generate(scenario, seed)` builds reproducible random instances:

| Scenario | $N$ | Interference sources | Wanted signals |
|---|---|---|---|
| `small` | 64 | 16 | 1 |
| `crowded` | 2048 | 4096 | 0 |
| `crowded_wanted` | 2048 | 4096 | 16 |
| `long` | 4096 | 8192 | 0 |

Sources are a mix of tones and chirps with random centre frequency, position, duration (from 4 samples to
$2N$) and power (over about 30 dB), scaled so that a pulse with random phases has $f \approx 1$.

## Usage

```bash
pip install numpy scipy            # torch only for the neural solver, pytest for the tests
python -m pytest tests             # quick checks (a few seconds)
python benchmark.py --workers 4    # full benchmark, 5 s and 20 s per run (about 15 minutes)
python benchmark.py --solvers spectral_restarts mm --scenarios crowded --seeds 1 --time-limits 5
```

```python
from radar_waveform import generate, objective
from radar_waveform.solvers import get

problem = generate("crowded", seed=0)
x = get("spectral_restarts")(problem, time_limit=5.0)
print(objective(x, problem))       # (1/N) x^H A x of the unit-modulus pulse
```

## Repository layout

```
radar_waveform/
  problem.py                 instances (generate / save / load), objective, projection
  solvers/                   one module per method, each with solve(problem, time_limit)
benchmark.py                 time-limited single-core benchmark -> results/
results/                     RESULTS.md, results.csv
tests/                       pytest checks (projection, gradient, every solver on a small instance)
```
