# CLAUDE.md

Mid-semester project of Optimization 67731 (HUJI, 2026–27). Our group has **Topic 2: radar waveform
design under interference**. Deadline: **Sunday 6 December 2026, 23:00**.

The full reference (definitions, theorems with proofs, baselines, solver options, measurements, plan)
is `docs/radar_guide.pdf` (source `docs/radar_guide.tex`). Read it before proposing methods. Keep it
in sync when a finding changes.

## The problem

```
minimize   f(x) = x^H A x / N        A = C C^H - S S^H  (Hermitian, given as param.A)
subject to |x_n| = 1 for every n     (only the phases are free)
```

Deliverable: `solver(param, max_time) -> x` in `solver.py`. It is run on 24 hidden instances
(5 of each type A–D, plus 4 that combine types), twice each: `max_time = 5` and `max_time = 20`
seconds, one CPU thread. Only the objective of the returned (projected) point counts; values within
relative 1e-4 are ties. Late, crashed or non-finite output scores zero on that instance.

| Type | N | K sources | J wanted | A |
|---|---|---|---|---|
| A | 64 | 16 | 1 | indefinite, rank ≤ 17 |
| B | 2048 | 4096 | 0 | positive definite |
| C | 2048 | 4096 | 16 | indefinite (6–10 negative eigenvalues) |
| D | 4096 | 8192 | 0 | positive definite |

## Read before working on the project

The course is at week 6 (one chapter of the notes per week). **The solver is to be built and
explained with weeks 1–6 only.** Do not propose methods that need later chapters unless asked.

Required, in order (course notes, about 20 pages):

1. §1.1.2 Matrices, p. 2–4 (Thm 1.3, Def 1.4) — eigenvalues, PSD matrices.
2. §2.1.2 Optimization, p. 15–17 (Def 2.5–2.6, Thm 2.7) — local/global minima, optimality conditions.
3. §3.1.1 EVD and SVD, p. 23–25 — eigendecomposition, the bound f ≥ λmin(A).
4. §4.1.1 Gradient descent and backtracking, p. 31–32 — baseline 1.
5. §4.1.2–4.1.3 Convergence; GD on a quadratic, p. 32–34 — why the baselines are slow.
6. §4.1.4 Acceleration (momentum, Nesterov, BB, quasi-Newton), p. 34–35 — the faster methods.
7. §5.1.4 Majorization–minimization, p. 46–48 — baseline 2 and why it is monotone.
8. §6.1.3 Power iteration, p. 56–57 — λmax for baseline 2; spectral starting point.
9. §5.1.1 Newton–Raphson, p. 41–43 — only if a second-order method is tried.

Then: handout p. 1–3 and 5; `radar_package/README.md`; in the guide, sections 2–5, Theorem 6.1 and
parts 1–2 of Theorem 6.2 (week-1 algebra only), Options 1, 2, 5, 6, and sections 8–9.

Optional, beyond week 6 (only for the handout's "to think about" question in the interview, and for
Option 4): §11.1.1 p. 101–103, §13.1.1 "The general recipe" p. 125, §13.1.2 Example 13.4 p. 125–126;
then §10.1.3 p. 96–97 and §12.1.2–12.1.3 p. 114–116.

## Layout

- `Project_handout.pdf` — the assignment (rules, grading, Topic 2 on page 5).
- `67731_Optimization_26_27.pdf` — course notes; `bv_cvxbook.pdf` — Boyd & Vandenberghe. These are
  the knowledge base the interview is graded against: tie every method to a section of them
  (the map is in section 10 of the guide).
- `radar_package/` — the course's package. **Do not modify `common/`, `problem.py` or
  `test_solver.py`**, and never ship the package or instances in the submission.
- `docs/` — the guide. `experiments/` — probe scripts behind the numbers in the guide.
- `solver.py` (to be written, at the project root) and experiment code go into the submission zip
  `project_<group>_radar.zip` with `requirements.txt` and `slides.pdf`.

## Commands

```bash
source .venv/bin/activate                      # Python 3.13, NumPy + SciPy installed
cd radar_package
python test_solver.py ../solver.py                              # all 12 public instances, both runs
python test_solver.py ../solver.py --only B_1.npz --run short   # one instance, 5 s
python test_solver.py ../solver.py --compare values.json        # points against recorded values
cd ../docs && pdflatex radar_guide.tex && pdflatex radar_guide.tex   # rebuild the guide (BasicTeX)
```

`param` fields: `A` (N×N), `C` (N×K), `S` (N×J), `N`, `K`, `J`, `x0` (linear chirp), and the source
parameters `freq, tau, width, chirp, amp, s_freq, s_chirp, s_amp`.

## Math to reuse (derived and numerically checked in the guide)

- Phase gradient: `dF/dθ_n = (2/N) Im(conj(x_n) (A x)_n)`.
- Hessian–vector product: `(2/N) (Re(conj(x) * (A @ (x*v))) - d*v)`, `d = Re(conj(x) * (A @ x))`.
- Coordinate update (exact, monotone): `r = (A x)_n - A_nn x_n`, `x_n ← -r/|r|`; keep `g = A x`
  updated in O(N) with a contiguous row of `conj(A)`, and recompute it periodically.
- Baseline 2 is MM: `x ← phase((λI - A) x)` is monotone only if `λ ≥ λmax(A)`.
- Lower bound for any real d: `f ≥ mean(d) + λmin(A - Diag(d))`.
- Global-optimality certificate at a stationary x: `λmin(A - Diag(d)) ≥ 0`.

## What is known so far (prototype runs, Apple M3, single runs — re-measure before quoting)

- Type A is solved to proven global optimality by any local method (certificate holds).
- On B–D both baselines are far from converged at 5 s. Coordinate descent beats them; L-BFGS on the
  phases beats coordinate descent; the starting point (e.g. phases of the bottom eigenvector) changes
  the result by 20–35%.
- Costs: one `A @ x` is ~1 ms at N=2048 and ~4 ms at N=4096; a full `eigvalsh` is ~1.3 s and ~13 s.
  A full eigendecomposition does not fit a 5 s run at N=4096.

## Rules for work in this repo

- **Time safety first.** Return by ~0.9·`max_time`; check the clock inside loops and before any
  expensive step; always return the best point seen; wrap stages so an exception cannot lose an
  instance. Budget by measured time, not iteration counts (the grading machine differs).
- **Decide from instance features** (`N`, `J`, spectrum, measured matvec time, `max_time`), never
  from file names: hidden instances include combinations of types.
- A generic optimization package (e.g. `scipy.optimize`) may be a baseline or one stage, **not the
  whole solver**. Anything beyond NumPy/SciPy must go in `requirements.txt` with a version.
- Test with `test_solver.py` (it sets one BLAS thread and a fresh process); when timing by hand, set
  `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=VECLIB_MAXIMUM_THREADS=1`.
- 80% of the grade is the interview: every member must explain every method. Prefer methods with a
  short derivation from the notes over opaque tricks, and record negative results with numbers
  ("what did not work" is a required slide).
- Report measurements honestly: state machine, time limit, starting point and whether setup time
  (e.g. an eigenvector) was counted. Never present prototype numbers as final.
- AI use is allowed but must be declared on an extra slide (tools, models, free or paid, for what).
