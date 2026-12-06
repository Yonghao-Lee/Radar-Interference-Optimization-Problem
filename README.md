# Radar waveform design under interference

Mid-semester project, Optimization 67731 (Hebrew University), Topic 2: radar.
Yonghao Lee and Ziv Tamir.

## 1. The problem

A radar transmits a pulse of $N$ complex samples $x \in \mathbb{C}^N$. The amplifier runs at full power, so every
sample has modulus one and only the phases are free. We want the pulse to put as little energy as possible on the
other transmitters in the band, and as much as possible on a few wanted signals:

$$\min_{x}\ f(x) = \frac{1}{N} x^H A x \quad \text{s.t.}\quad |x_n| = 1,\quad A = \sum_i c_i c_i^H - \sum_j s_j s_j^H .$$

**Why it is hard.** The feasible set $\{|x_n| = 1\}$ is not convex ($1$ and $-1$ are feasible, their midpoint $0$ is
not). So the problem is not convex, even when $f$ is, and a descent method stops at whichever local minimum is
nearest to where it started. Problems of this kind are NP-hard in general. The only bound we can compute cheaply is
the Rayleigh quotient: $\lambda_{\min}(A) \le f(x) \le \lambda_{\max}(A)$ for every feasible pulse.

**Instances.** A: $N = 64$ with one wanted signal. B: $N = 2048$, a crowded band. C: $N = 2048$ with 16 wanted
signals. D: $N = 4096$. Grading runs the solver for 5 s (short) and 20 s (long) on one CPU core. Only the final
objective counts, and the solver must return within `max_time`.

## 2. Methods

All methods write $x_n = e^{i\theta_n}$, which removes the constraint:
$F(\theta) = \frac1N x^H A x$, with gradient $\partial F/\partial\theta_n = \frac2N\,\mathrm{Im}(\overline{x_n}(Ax)_n)$.
One evaluation of $F$ and its gradient costs one product $Ax$, that is $O(N^2)$.

| Method | File | Starting point | Local search |
|---|---|---|---|
| Baseline 1 | `Experiments/Baselines/Baseline_1.py` | the given chirp $x_0$ | gradient descent with backtracking (§4.1.1) |
| Idea 1 | `Experiments/Idea_1/Idea_1.py` | rounded $v_{\min}$: power method on $\lambda_{\max}I - A$ | gradient descent |
| Idea 2 | `Experiments/Idea_2/Idea_2.py` | same as idea 1 | L-BFGS (quasi-Newton) |
| Idea 3 | `Experiments/Idea_3/Idea_3.py` | Lanczos $v_{\min}$, rounded | Adam on a per-instance neural network $\theta = g_w(n/N)$, or on $\theta$ directly |
| **Idea 4 (submitted)** | `Experiments/Idea_4/Idea_4.py` | **inverse power iteration on $(A-\mu I)^{-1}$, many starts** | **L-BFGS + restarts** |

**Idea 4, our solver**, in four steps:

1. **Low-energy starting points.** If we relax $|x_n| = 1$ to $\|x\|^2 = N$, $f$ becomes the Rayleigh quotient
   (§6.1.1). It is small on the eigenvectors of the smallest eigenvalues of $A$. We run the power method (§6.1.3) on
   $(A-\mu I)^{-1}$ with $\mu < \lambda_{\min}$. Its eigenvalues are $1/(\lambda_i-\mu)$, so after $p$ steps every
   high-energy direction is damped by $\big((\lambda_{\min}-\mu)/(\lambda_i-\mu)\big)^p$, which is tiny after about
   10 steps. The bottom eigenvalues are nearly equal, so each random vector turns into a *different* low-energy
   vector, which gives many good starting points. Each one is rounded to modulus one: $\theta_n = \arg v_n$.
2. **One Cholesky factorization** $A - \mu I = LL^H$, so each power step is two triangular solves. The shift is
   chosen by trial: a successful factorization proves that $A - \mu I \succ 0$, i.e. $\mu < \lambda_{\min}$ (Ch. 1).
3. **L-BFGS** from each start, until it stalls (relative improvement below $10^{-5}$ over 100 iterations).
4. **Restarts:** go on to the next starting point and keep the best result. When the time left is too short for
   another full run, continue L-BFGS from the best point instead.

Why it beats idea 1: the power method on $\lambda_{\max}I - A$ converges at a rate of about $1 - 10^{-4}/14$ per
step on our instances, so idea 1's "eigenvector" is really a lightly filtered random vector. Inverse power iteration
reaches the low-energy subspace in about 10 steps. On C_2, L-BFGS from idea 2's start ends at 0.0136, and from the
exact $v_{\min}$ at 0.0086.

## 3. Results

Official `test_solver.py`, lower is better. Idea 4 was graded alone. Ideas 2 and 3 were graded with three solvers
running at the same time (one thread each).

**Type A: every method reaches the global optimum.** The values are −3.6501, −3.9713 and −3.8644. Solving the
semidefinite relaxation (§13.1.2) exactly gives the same values, and its solution has rank one, which proves they
are optimal.

**Short run (5 s)**

| Instance | Baseline 1 | Idea 1 | Idea 2 | Idea 3 (Adam) | Idea 3 (network) | **Idea 4** |
|---|---|---|---|---|---|---|
| B_1 | 0.02098 | 0.01838 | 0.01387 | 0.01536 | 0.01470 | **0.01256** |
| B_2 | 0.02001 | 0.01814 | 0.01445 | 0.01771 | 0.01534 | **0.01271** |
| B_3 | 0.01986 | 0.01840 | 0.01373 | 0.01841 | 0.01544 | **0.01274** |
| C_1 | 0.02029 | 0.01807 | 0.01447 | 0.01942 | 0.01235 | **0.01063** |
| C_2 | 0.01798 | 0.01681 | 0.01295 | 0.01081 | 0.01029 | **0.00846** |
| C_3 | 0.01933 | 0.01618 | 0.01271 | 0.01222 | 0.01163 | **0.00874** |
| D_1 | 0.02622 | 0.02221 | 0.01288 | 0.02268 | 0.01725 | **0.01189** |
| D_2 | 0.02687 | 0.02352 | 0.01361 | 0.03011 | 0.01873 | **0.01209** |
| D_3 | 0.02577 | 0.02262 | 0.01330 | 0.02250 | 0.01793 | **0.01216** |

**Long run (20 s)**

| Instance | Baseline 1 | Idea 1 | Idea 2 | Idea 3 (Adam) | Idea 3 (network) | **Idea 4** |
|---|---|---|---|---|---|---|
| B_1 | 0.01725 | 0.01479 | 0.01387 | 0.01342 | 0.01372 | **0.01256** |
| B_2 | 0.01614 | 0.01431 | 0.01421 | 0.01332 | 0.01343 | **0.01244** |
| B_3 | 0.01676 | 0.01490 | 0.01373 | 0.01354 | 0.01368 | **0.01274** |
| C_1 | 0.01735 | 0.01214 | 0.01432 | 0.01119 | 0.01159 | **0.01041** |
| C_2 | 0.01517 | 0.00968 | 0.01193 | 0.00907 | 0.00989 | **0.00830** |
| C_3 | 0.01562 | 0.01040 | 0.01234 | 0.00994 | 0.01030 | **0.00871** |
| D_1 | 0.01839 | 0.01514 | 0.01185 | 0.01356 | 0.01292 | **0.01110** |
| D_2 | 0.01911 | 0.01624 | 0.01246 | 0.01302 | 0.01321 | **0.01157** |
| D_3 | 0.01875 | 0.01674 | 0.01219 | 0.01309 | 0.01325 | **0.01160** |

Idea 4 is the best on every instance in both runs. In the long run it is 23–27% lower than baseline 1 on B,
40–45% lower on C and 38–40% lower on D.

**Objective against time** (`Experiments/Convergence/convergence.py`; one instance per type, 20 s budget, one thread):

![Objective against time](Experiments/Convergence/convergence.png)

What the plot shows:

- **Idea 4 is close to its final value within 1–2.5 s on B and C, and within about 4.5 s on D.** So the short run
  loses little compared with the long run. The vertical drop at the start of its curve comes after the Cholesky
  factorization and the power steps (0.4 s for $N = 2048$, about 2 s for $N = 4096$).
- **Baseline 1 is still going down at 18 s.** Gradient descent is slow here: the problem is badly conditioned.
- **Idea 1 spends its first 6 s on the power method.** That is 30% of the budget, and it is barely closer to
  $v_{\min}$ afterwards. Once it starts descending it overtakes baseline 1, but it is too late for the short run.
- **Idea 2 stops early** (at 3.5 s on B_1 and 6 s on C_2). L-BFGS has reached a local minimum and idea 2 has
  nothing else to try. Restarts (idea 4) make use of the rest of the time; on C_2 they find better points at 13 s
  and 15 s.

**Time and memory of the submitted solver.** It returns at 4.50 s and 18.00 s ($0.9 \cdot$ `max_time`) on every
instance. Peak memory is about 0.2 GB on A, 0.5–0.7 GB on B and C, and 1.4–1.8 GB on D. Most of this is $A$ itself
($N^2$ complex numbers, 268 MB for $N = 4096$) and the copy that Cholesky factors.

## 4. What did not work, and what we don't know

- **Rounding alone** is poor: the rounded spectral point has $f \approx 0.22$–$0.26$. Its value lies in giving the
  local search a good place to start.
- **Idea 2's single run** wastes up to half of the budget (see above).
- **The neural network (idea 3)** helps Adam in the short run (D_2: 0.0187 against 0.0301 without it), but it is
  about equal in the long run, and it stays behind L-BFGS with restarts on every instance.
- **The power method on $\lambda_{\max}I - A$** (ideas 1 and 2) hardly converges, as explained in §2.
- **Optimality on B, C and D is unknown.** Our values (≈ 0.008–0.013) are far above the bound
  $\lambda_{\min} \approx -0.007$ to $0.002$. We tried to tighten the bound through the dual of the semidefinite
  relaxation, $\max_d\ \mathrm{mean}(d) + \lambda_{\min}(A - \mathrm{diag}\,d)$, but simple subgradient ascent made
  no progress beyond $\lambda_{\min}$. Different restarts reach different local minima, and an 8-thread run found
  0.00830 on C_2 where the graded short run found 0.00846, so better points certainly exist.
- **Not done:** baseline 2 (the majorization–minimization iteration $x \leftarrow \mathrm{phase}((\lambda_{\max}I - A)x)$),
  and the rank-$r$ semidefinite starting points ($X = VV^H$).

## 5. Layout and how to run

```
Project_Optim/
├── submission/
│   ├── solver.py             the submitted solver (= Idea 4, set up to run inside the package)
│   └── requirements.txt
├── Experiments/
│   ├── Baselines/Baseline_1.py
│   ├── Idea_1/ … Idea_4/     one file per idea; press Run for a table + the official grader
│   └── Convergence/          convergence.py (objective against time) and convergence.png
├── radar_package/            the course package (not included in the repository)
├── brainstorming.tex         notes: problem analysis, baselines, idea 1
└── CLAUDE.md                 working notes
```

```
cd radar_package
python test_solver.py ../submission/solver.py                 # all instances, short and long (about 5 min)
python test_solver.py ../Experiments/Idea_4/Idea_4.py --run short
python ../Experiments/Convergence/convergence.py               # traces + plot (about 6 min)
python ../Experiments/Convergence/convergence.py --plot        # plot only, from traces.json
```

Requirements: Python 3.13, NumPy, SciPy (the submitted solver needs nothing else); PyTorch for idea 3; matplotlib
for the plot.

## References

- A. De Maio, S. De Nicola, Y. Huang, S. Zhang, A. Farina, *Code design to optimize radar detection performance under accuracy and similarity constraints*, IEEE Trans. Signal Processing, 2008.
- M. Soltanalian, P. Stoica, *Designing unimodular codes via quadratic optimization*, IEEE Trans. Signal Processing, 2014.
- A. Aubry, A. De Maio, M. Piezzo, A. Farina, *Radar waveform design in a spectrally crowded environment via nonconvex quadratic optimization*, IEEE Trans. Aerospace and Electronic Systems, 2014.
- J. Nocedal, S. Wright, *Numerical Optimization*, 2nd ed., Springer, 2006 (L-BFGS, Algorithm 7.4).
