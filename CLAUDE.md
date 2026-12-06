# Radar waveform design under interference

Mid-semester project for Optimization 67731 (Hebrew University), Topic 2.
Yonghao Lee and Ziv Tamir.

Section numbers (§) refer to the 67731 course notes. The course works with real vectors; here the vectors are complex, so the transpose $^T$ becomes the conjugate transpose $^H$ and "symmetric" becomes "Hermitian" ($A^H = A$). Everything we use carries over, including the spectral theorem (Theorem 1.3): a Hermitian matrix has real eigenvalues and an orthonormal basis of eigenvectors.

## The problem

A radar sends a pulse of $N$ complex samples $x \in \mathbb{C}^N$. The amplifier runs at full power, so every sample has modulus one and only the phases can be chosen. Other transmitters share the band, and we want the pulse to put as little energy as possible on them, and in some instances as much as possible on a few wanted signals. This gives

$$\min_{x \in \mathbb{C}^N} \ f(x) = \frac{1}{N}\, x^H A x \qquad \text{s.t.} \qquad |x_n| = 1,\quad n = 1,\dots,N,$$

with $A = \sum_i c_i c_i^H - \sum_j s_j s_j^H$, where the $c_i$ are the interference sources and the $s_j$ the wanted signals. $A$ is Hermitian. When there are no wanted signals it is PSD ($A \succeq 0$), so $f$ is a convex function of $x$ (second-order condition, Theorem 2.11). With wanted signals it can have up to $J$ negative eigenvalues, and then $f$ is not convex. In every case the problem itself is not convex, because the feasible set $\{|x_n| = 1\}$ is not a convex set (§7.1.1): $1$ and $-1$ are feasible but their midpoint $0$ is not. So "local = global" (Theorem 2.12) does not apply, and a descent method can stop at a local minimum. A pulse with random phases gives $f \approx 1$, and since $\|x\|^2 = N$ is fixed, the Rayleigh quotient (§6.1.1) gives $\lambda_{\min}(A) \le f(x) \le \lambda_{\max}(A)$ for every feasible pulse.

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
│   ├── Idea_1/Idea_1.py      spectral starting point + gradient descent
│   ├── Idea_2/Idea_2.py      spectral starting point + L-BFGS
│   ├── Idea_3/Idea_3.py      per-instance neural network (or plain Adam, model="direct")
│   ├── Idea_4/Idea_4.py      inverse power iteration starts + L-BFGS + restarts (best so far)
│   └── Convergence/          convergence.py: objective against time for the slides (convergence.png)
├── submission/               solver.py (= Idea 4, runs inside the package) and requirements.txt
├── brainstorming.tex         notes: problem analysis, baselines, idea 1
└── README.md                 the project report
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

**Baseline 1: gradient descent on the phases.** We write $x_n = e^{i\theta_n}$. Then every $\theta \in \mathbb{R}^N$ gives an allowed pulse, and we minimize $F(\theta) = \frac{1}{N} x(\theta)^H A\, x(\theta)$ without constraints. ($F$ is periodic in each $\theta_n$, so it is not convex in $\theta$.) By the chain rule (§2.1.1), using $\partial x_n / \partial \theta_n = i x_n$, the gradient is

$$\frac{\partial F}{\partial \theta_n} = \frac{2}{N}\,\mathrm{Im}\big(\overline{x_n}\,(Ax)_n\big),$$

which costs one matrix–vector product. Each step is the gradient descent step of §4.1.1, and the step size is chosen by the backtracking rule from the same section: halve $t$ until the sufficient-decrease condition $F(\theta - t\nabla F) \le F(\theta) - \alpha t \|\nabla F\|^2$ holds, with $\alpha = 10^{-4}$. The only change from the course version is that each iteration starts from twice the last accepted step instead of $t = 1$. The solver starts from the given chirp $x_0$ and returns at $0.9\,$`max_time`.

**Baseline 2: the power-method-like iteration.** This is $x \leftarrow \mathrm{phase}\big((\lambda_{\max} I - A)x\big)$, where $\mathrm{phase}(y)_n = y_n/|y_n|$. With $B = \lambda_{\max} I - A \succeq 0$ and $\|x\|^2 = N$, minimizing $x^H A x$ is the same as maximizing $x^H B x$. The iteration is then power iteration (§6.1.3), "multiply by $B$ and normalize", except that each entry is normalized separately instead of the whole vector. It is an instance of majorization–minimization (§5.1.4): at the current point, $f$ is bounded from above by a linear surrogate that touches it there, and $\mathrm{phase}(Bx)$ minimizes that surrogate over the constraint set. So $f$ never increases, and no step size is needed. The full argument is in `brainstorming.tex`.

## Ideas we are working on

**Idea 1: sphere relaxation and spectral start.** If we replace $|x_n| = 1$ by the single, weaker constraint $\|x\|^2 = N$, we get the Rayleigh quotient problem of §6.1.1 (minimized instead of maximized). By the spectral theorem its solution is $u = \sqrt{N}\, v_{\min}$, the eigenvector of the smallest eigenvalue of $A$, with value $\lambda_{\min}(A)$. This is a relaxation in the sense of Chapter 13 (a larger feasible set, so a lower bound). Rounding each entry, $\hat x_n = u_n/|u_n|$, gives an allowed pulse, which we use as a starting point for gradient descent. Computing $v_{\min}$ exactly is too slow for $N$ in the thousands (about 14 s for $N = 2048$ and 158 s for $N = 4096$ on one core), so we approximate it with power iteration (§6.1.3) on $\lambda_{\max} I - A$, whose largest eigenvector is $v_{\min}$. Variants to try: several eigenvectors of the smallest eigenvalues, or random combinations of them, as multiple starting points (useful for type C, which has up to 16 negative eigenvalues).

**Semidefinite relaxation (the handout's hint).** This is the semidefinite relaxation of §13.1.2, which comes later in the semester, built on semidefinite programming (§10.1.3). In §13.1.2 it is used for $\min x^T W x$ with $x_i = \pm 1$; our problem is the complex version. Since $x^H A x = \mathrm{Tr}\{A\, x x^H\}$, setting $X = x x^H$ turns the problem into $\min \mathrm{Tr}\{AX\}/N$ over $X \succeq 0$ with $X_{nn} = 1$ and $\mathrm{rank}(X) = 1$. Dropping the rank condition gives a convex problem whose value is a lower bound at least as good as $\lambda_{\min}$. If its solution has rank one, it gives the exact answer. If not, we round as in §13.1.2: draw $z$ with covariance $X$ and take $x = \mathrm{phase}(z)$, the complex version of $x = \mathrm{sign}(z)$; repeat and keep the best. The difficulty is size: $X$ has $N^2$ entries. For large $N$ we would restrict to $X = VV^H$ with a thin $V \in \mathbb{C}^{N \times r}$, $r \approx 4$–$16$, whose rows have norm one (so $X_{nn} = 1$ and $X \succeq 0$ hold automatically), optimize $V$, round, and finish with gradient descent.

**Faster descent.** Momentum and acceleration (§4.1.4) instead of plain gradient descent, or the quasi-Newton methods mentioned at the end of §4.1.4, which build an approximation of the Hessian from past gradients. On types B, C and D baseline 1 is still improving when time runs out, so a faster method should help directly.

**Neural-network parametrization.** The lecturer allowed neural networks. One option is a small network $\theta = g_w(z)$ trained separately on each instance, minimizing $f$ within the time limit.

**Multiple starts.** Since the problem is not convex, the local minimum we reach depends on the starting point. Run the descent from several starting points (the chirp, spectral starts, roundings of the relaxation) and keep the best.

## Results

Objective values from the official `test_solver.py` on the public instances (lower is better), run on our machine. The table can be compared with the chain $f(x_0) \ge f(\text{ours}) \ge f^\star \ge \lambda_{\min}(A)$, where $f^\star$ is the unknown optimal value. "Short" is the 5 s run and "long" is the 20 s run.

**Idea 1 as implemented.** We approximate $v_{\min}$ by power iteration (§6.1.3) on $\lambda_{\max} I - A$ for at most 30% of `max_time`, round each entry to modulus one, and fall back to $x_0$ if the rounded point is worse. Then we run the same gradient descent with backtracking as baseline 1. The column $f(\text{round})$ is the objective of the rounded point before any descent.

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

- On type A, baseline 1 already finds the global optimum. Solving the semidefinite relaxation (§13.1.2) exactly for $N = 64$ gives the same value to six digits, and its solution has rank one, which means the relaxation is exact. So nothing can improve type A, and idea 1 gives the same values.
- On all nine large instances idea 1 beats baseline 1, in both runs. The gain is about 7–18% on B and D, and 30–36% on C in the long run. Our explanation is that on type C the eigenvectors of the smallest eigenvalues point where the wanted signals beat the interference ($\lambda_{\min} < 0$), and starting there lets the descent use them.
- Rounding on its own is poor ($f \approx 0.22$–$0.26$). The gain comes from giving gradient descent a better place to start, from which it reaches a better local minimum, not from the rounded pulse itself.
- The long run is still better than the short run everywhere on B, C and D, so gradient descent has not finished. The speed of the descent method is now what limits us, which points to the "faster descent" idea above.

**Ideas 2–4.** Idea 2 is idea 1 with L-BFGS (quasi-Newton, end of §4.1.4) in place of gradient descent. Idea 3 runs Adam on a per-instance parametrization of the phases; the numbers below are with `model="direct"` (Adam on $\theta$ itself, no network). Idea 4 makes the starting points by inverse power iteration (§6.1.3) on $(A - \mu I)^{-1}$, using one Cholesky factorization with a shift $\mu < \lambda_{\min}$ that the factorization itself certifies (Ch. 1). It then runs L-BFGS from each start until it stalls, restarts from the next start, keeps the best, and polishes it at the end. Ideas 2 and 3 were graded with three solvers running at the same time (one thread each). Idea 4 was graded alone, which is the fair setting; in the shared run its values were up to 5% worse, because fewer restarts fit in the time.

| Instance | Idea 2 short | Idea 3 short | Idea 4 short | Idea 2 long | Idea 3 long | Idea 4 long |
|---|---|---|---|---|---|---|
| A_1–A_3 | same as above | same | same | same | same | same |
| B_1 | 0.01387 | 0.01536 | **0.01256** | 0.01387 | 0.01342 | **0.01256** |
| B_2 | 0.01445 | 0.01771 | **0.01271** | 0.01421 | 0.01332 | **0.01244** |
| B_3 | 0.01373 | 0.01841 | **0.01274** | 0.01373 | 0.01354 | **0.01274** |
| C_1 | 0.01447 | 0.01942 | **0.01063** | 0.01432 | 0.01119 | **0.01041** |
| C_2 | 0.01295 | 0.01081 | **0.00846** | 0.01193 | 0.00907 | **0.00830** |
| C_3 | 0.01271 | 0.01222 | **0.00874** | 0.01234 | 0.00994 | **0.00871** |
| D_1 | 0.01288 | 0.02268 | **0.01189** | 0.01185 | 0.01356 | **0.01110** |
| D_2 | 0.01361 | 0.03011 | **0.01209** | 0.01246 | 0.01302 | **0.01157** |
| D_3 | 0.01330 | 0.02250 | **0.01216** | 0.01219 | 0.01309 | **0.01160** |

- Idea 4 is the best on every large instance, in both runs. Against baseline 1 in the long run it is 23–27% lower on B, 40–45% on C and 38–40% on D.
- Idea 3 with the network (`model="mlp"`) gives, short / long: B 0.0147–0.0154 / 0.0134–0.0137, C 0.0103–0.0123 / 0.0099–0.0116, D 0.0172–0.0187 / 0.0129–0.0132. The network clearly helps in the short run (D_2: 0.0187 against 0.0301 for plain Adam) and is about equal or slightly worse in the long run. Both versions stay behind idea 4.
- Idea 2 stops early (after 4.6–10 s in the long run on B and C) because it quits after one restart of L-BFGS that doesn't improve. Idea 4's restarts fix this.
- The power method on $\lambda_{\max} I - A$ used in ideas 1 and 2 hardly converges: its rate is about $1 - 10^{-4}/14$ per step. So their "spectral" start is closer to a filtered random vector than to $v_{\min}$. Inverse power iteration (idea 4) is what actually reaches the low-energy subspace.

Baseline 2: to be added.

## References

- A. De Maio, S. De Nicola, Y. Huang, S. Zhang, A. Farina, *Code design to optimize radar detection performance under accuracy and similarity constraints*, IEEE Trans. Signal Processing, 2008.
- M. Soltanalian, P. Stoica, *Designing unimodular codes via quadratic optimization*, IEEE Trans. Signal Processing, 2014.
- A. Aubry, A. De Maio, M. Piezzo, A. Farina, *Radar waveform design in a spectrally crowded environment via nonconvex quadratic optimization*, IEEE Trans. Aerospace and Electronic Systems, 2014.
