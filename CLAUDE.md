# Radar waveform design under interference

Mid-semester project for Optimization 67731 (Hebrew University), Topic 2.
Yonghao Lee and Ziv Tamir.

## The problem

A radar sends a pulse of $N$ complex samples $x \in \mathbb{C}^N$. The amplifier runs at full power, so every sample has modulus one and only the phases can be chosen. Other transmitters share the band, and we want the pulse to put as little energy as possible on them, and in some instances as much as possible on a few wanted signals. This gives

$$\min_{x \in \mathbb{C}^N} \ f(x) = \frac{1}{N}\, x^H A x \qquad \text{s.t.} \qquad |x_n| = 1,\quad n = 1,\dots,N,$$

with $A = \sum_i c_i c_i^H - \sum_j s_j s_j^H$, where the $c_i$ are the interference sources and the $s_j$ the wanted signals. $A$ is Hermitian. It is positive semidefinite when there are no wanted signals, and can have up to $J$ negative eigenvalues when there are. The constraint set is not convex, so the problem is non-convex in every case. A pulse with random phases gives $f \approx 1$, and since $\|x\|^2 = N$ is fixed, every feasible pulse satisfies $\lambda_{\min}(A) \le f(x) \le \lambda_{\max}(A)$.

There are four instance types: A (short pulse, $N = 64$, one wanted signal), B (crowded band, $N = 2048$), C (crowded band with 16 wanted signals, $N = 2048$) and D (long pulse, $N = 4096$). Our solver is one function `solver(param, max_time)`. It is graded in a short run (5 s) and a long run (20 s) on one CPU core, and only the final objective value counts.

## Layout

```
Project_Optim/
├── radar_package/            the course package (do not modify common/)
│   ├── problem.py            load(), objective(), project()
│   ├── test_solver.py        runs a solver exactly as in grading
│   ├── public/               12 public instances, A_1.npz ... D_3.npz
│   └── common/
├── Experiments/
│   ├── Baselines/
│   │   └── Baseline_1.py     gradient descent on the phases
│   └── Experiment_1/         our first idea (work in progress)
├── brainstorming.tex         notes: problem analysis and baselines
└── README.md
```

The solver files add `radar_package` to the path themselves (through `Path(__file__).resolve().parents[2]`), so they can be run from anywhere.

## How to run

The simplest way is to open a solver file in PyCharm and press Run. Its `__main__` block runs every public instance and prints a table.

To get the official numbers, run `test_solver.py` from inside `radar_package`:

```
cd radar_package
python test_solver.py ../Experiments/Baselines/Baseline_1.py                   # all instances, short and long run
python test_solver.py ../Experiments/Baselines/Baseline_1.py --only B_1.npz D_2.npz
python test_solver.py ../Experiments/Baselines/Baseline_1.py --run short       # short, long or both
```

A full run of all 12 instances, short and long, takes about 5 minutes.

## Baselines

**Baseline 1: gradient descent on the phases.** We write $x_n = e^{i\theta_n}$. Then every $\theta \in \mathbb{R}^N$ gives an allowed pulse, and we minimize $F(\theta) = \frac{1}{N} x(\theta)^H A\, x(\theta)$ without constraints. The gradient is

$$\frac{\partial F}{\partial \theta_n} = \frac{2}{N}\,\mathrm{Im}\big(\overline{x_n}\,(Ax)_n\big),$$

which costs one matrix–vector product. The step size is chosen by Armijo backtracking: we start from twice the last accepted step and halve it until $F(\theta - t\nabla F) \le F(\theta) - \alpha t \|\nabla F\|^2$, with $\alpha = 10^{-4}$. The solver starts from the given chirp $x_0$ and returns at $0.9\,$`max_time`.

**Baseline 2: the power-method-like iteration.** This is $x \leftarrow \mathrm{phase}\big((\lambda_{\max} I - A)x\big)$, where $\mathrm{phase}(y)_n = y_n/|y_n|$. With $B = \lambda_{\max} I - A \succeq 0$ and $\|x\|^2 = N$, minimizing $x^H A x$ is the same as maximizing $x^H B x$. The iteration is then the power method, except that each entry is normalized separately instead of the whole vector. It is a majorization–minimization step, so it never increases $f$. The proof is in `brainstorming.tex`.

## Ideas we are working on

**Idea 1: sphere relaxation and spectral start.** If we replace $|x_n| = 1$ by the single constraint $\|x\|^2 = N$, the minimizer is $u = \sqrt{N}\, v_{\min}$, the bottom eigenvector of $A$, with value $\lambda_{\min}(A)$. That gives a lower bound. Rounding each entry, $\hat x_n = u_n/|u_n|$, gives an allowed pulse, which we then use as a starting point for gradient descent. Variants are to use several bottom eigenvectors, or random combinations of them, as multiple starts (useful for type C, which has up to 16 negative eigenvalues), and to alternate rounding and descent. One practical issue is that a full eigendecomposition is too slow for $N$ in the thousands (about 14 s for $N = 2048$ and 158 s for $N = 4096$ on one core), so $v_{\min}$ has to be approximated with a few iterations.

**SDP relaxation (the handout's hint).** Since $x^H A x = \mathrm{tr}(A\, x x^H)$, setting $X = x x^H$ turns the problem into $\min \mathrm{tr}(AX)/N$ over $X \succeq 0$ with $X_{nn} = 1$ and $\mathrm{rank}(X) = 1$. Dropping the rank condition gives a convex problem whose value is a lower bound at least as good as $\lambda_{\min}$. If its solution has rank one, it gives the exact answer. If not, we round: draw $z$ with covariance $X$ and take $x = \mathrm{phase}(z)$ (Goemans–Williamson). For large $N$ we use the low-rank (Burer–Monteiro) form $X = VV^H$ with $V \in \mathbb{C}^{N \times r}$, $r \approx 4$–$16$, and rows of norm one. Then we optimize $V$, round, and polish with gradient descent.

**Faster local steps.** Momentum, Adam or L-BFGS on the phases instead of plain gradient descent. On types B, C and D baseline 1 is still improving when time runs out, so a faster method should help directly.

**Neural-network parametrization.** The lecturer allowed neural networks. One option is a small network $\theta = g_w(z)$ trained separately on each instance, minimizing $f$ within the time limit.

**Multiple starts.** Run the local method from several starting points (the chirp, spectral starts, SDP roundings) and keep the best.

## Results

Objective values from the official `test_solver.py` on the public instances (lower is better), run on our machine. "Short" is the 5 s run and "long" is the 20 s run.

**Idea 1 as implemented.** We approximate $v_{\min}$ by power iteration on $\lambda_{\max} I - A$ for at most 30% of `max_time`, round each entry to modulus one, and fall back to $x_0$ if the rounded point is worse. Then we run the same Armijo gradient descent as baseline 1. The column $f(\text{round})$ is the objective of the rounded point before any descent.

| Instance | $\lambda_{\min}(A)$ | $f(\text{round})$ | Baseline 1 short | Idea 1 short | Baseline 1 long | Idea 1 long |
|---|---|---|---|---|---|---|
| A_1 | $-3.7278$ | $-3.6169$ | $-3.6501$ | $-3.6501$ | $-3.6501$ | $-3.6501$ |
| A_2 | $-3.9758$ | $-3.9704$ | $-3.9713$ | $-3.9713$ | $-3.9713$ | $-3.9713$ |
| A_3 | $-3.9259$ | $-3.8202$ | $-3.8644$ | $-3.8644$ | $-3.8644$ | $-3.8644$ |
| B_1 | 0.0022 | 0.2308 | 0.02098 | 0.01838 | 0.01725 | 0.01479 |
| B_2 | 0.0022 | 0.2612 | 0.02001 | 0.01814 | 0.01614 | 0.01431 |
| B_3 | 0.0023 | 0.2323 | 0.01986 | 0.01840 | 0.01676 | 0.01490 |
| C_1 | $-0.0043$ | 0.2287 | 0.02029 | 0.01807 | 0.01735 | 0.01214 |
| C_2 | $-0.0072$ | 0.2281 | 0.01798 | 0.01681 | 0.01517 | 0.00968 |
| C_3 | $-0.0055$ | 0.2289 | 0.01933 | 0.01618 | 0.01562 | 0.01040 |
| D_1 | 0.0019 | 0.2229 | 0.02622 | 0.02221 | 0.01839 | 0.01514 |
| D_2 | 0.0017 | 0.2316 | 0.02687 | 0.02352 | 0.01911 | 0.01624 |
| D_3 | 0.0018 | 0.2254 | 0.02577 | 0.02262 | 0.01875 | 0.01674 |

What we take from this:

- On type A, baseline 1 already finds the global optimum. Solving the SDP relaxation exactly for $N = 64$ gives the same value to six digits, and its solution has rank one. So nothing can improve type A, and idea 1 gives the same values.
- On all nine large instances idea 1 beats baseline 1, in both runs. The gain is about 7–18% on B and D, and 30–36% on C in the long run. Our explanation is that on type C the bottom eigenvectors point where the wanted signals beat the interference ($\lambda_{\min} < 0$), and starting there lets the descent use them.
- Rounding on its own is poor ($f \approx 0.22$–$0.26$). The gain comes from giving gradient descent a better starting region, not from the rounded pulse itself.
- The long run is still better than the short run everywhere on B, C and D, so the local method has not finished. That is the motivation for idea 2: the same spectral start, but L-BFGS instead of gradient descent, plus restarts from other low-energy starting points.

Baseline 2 and idea 2: to be added.

## References

- A. De Maio, S. De Nicola, Y. Huang, S. Zhang, A. Farina, *Code design to optimize radar detection performance under accuracy and similarity constraints*, IEEE Trans. Signal Processing, 2008.
- M. Soltanalian, P. Stoica, *Designing unimodular codes via quadratic optimization*, IEEE Trans. Signal Processing, 2014.
- A. Aubry, A. De Maio, M. Piezzo, A. Farina, *Radar waveform design in a spectrally crowded environment via nonconvex quadratic optimization*, IEEE Trans. Aerospace and Electronic Systems, 2014.
