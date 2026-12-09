# 03 · OptiML hackathon — optimising a photobioreactor as a black box

Hackathon of week 3 (our files are dated 3 August 2026), done in a pair:
Tomas Payro and Juan Pablo Carrera, team name *ASTOM*.

**The job.** Write an optimisation algorithm that finds good operating
conditions for a simulated microalgae photobioreactor while treating the
simulator as a **black box**: the algorithm may only choose inputs, run the
simulation, and read back one number. It gets 80 simulations in total. The
submitted file was then run by the organisers on this problem and on other
chemical-engineering problems we had not seen.

**The result.** In the notebook run our optimiser reached a mean objective
of −6.64 over three seeds (lower is better), against −4.91 for particle
swarm, −4.87 for COBYLA and −2.38 for random search, the three reference
algorithms given in the notebook. A later check with an equation-based
solver (GAMS) put the optimum at −6.6953; our best seed had reached −6.6952.

![Convergence of the four algorithms](outputs/comparison_convergence.png)

*Best value found so far against the number of simulations used. Each line
is the mean of three seeds; the band covers the 10th to 90th percentile.*

## The problem

A continuous photobioreactor grows microalgae that make a product. Four
quantities change over a 200-hour run: biomass X, substrate S, product P and
the accumulated product J (the integral of P over time, in g·h/L).

Two things can be chosen, each as three constant pieces of 66.7 hours:

| Control | Range |
|---|---|
| substrate concentration in the feed, S_in | 0 to 15 g/L |
| light intensity, I₀ | 0 to 800 |

That gives **6 decision variables**. The objective is to maximise J at the
end; by the hackathon's convention the function returns −J so that every
algorithm minimises.

What makes it interesting:

* **Too much is as bad as too little.** Growth is slowed by too little
  substrate and by too much (substrate inhibition, Haldane kinetics), and
  the same holds for light (photoinhibition).
* **Self-shading.** Light is absorbed on its way through the culture
  (Beer-Lambert law), so a denser culture sees less light on average.
* **Each evaluation is expensive.** One evaluation is the numerical solution
  of a stiff system of differential equations.

The model, the objective function and the reference algorithms were provided
by the organisers in [`student_notebook.ipynb`](student_notebook.ipynb).

## Our algorithm

[`my_algorithm.py`](my_algorithm.py) is a **trust-region Bayesian
optimiser**. In plain words:

1. **Work in a unit cube.** Every variable is rescaled to run from 0 to 1,
   so that light (0–800) and feed concentration (0–15) are treated alike.
2. **Start with a spread of points.** The centre of the box plus 7 points of
   a Sobol sequence (a pattern that covers the space evenly): 8 of the 80
   simulations.
3. **Fit a surrogate.** A Gaussian process is fitted to everything evaluated
   so far. A Gaussian process is a model that predicts both a value and how
   unsure it is about that value.
4. **Choose the next point.** Maximise *expected improvement* (how much a
   point is expected to beat the best so far) inside a **trust region**, a
   box around the best point in which the surrogate is trusted.
5. **Adapt the trust region.** After 3 improvements in a row it doubles;
   after 3 failures in a row it halves. If it shrinks to almost nothing the
   search restarts from a new spread of points.
6. **Never waste a simulation.** If any numerical step fails, the algorithm
   falls back to a simpler search, so all 80 evaluations are always used.

Details that made it work with so few points: failed simulations (which
return 10⁶) are capped before fitting so they do not distort the surrogate;
a prior keeps the Gaussian process from explaining ten points with an
absurdly wiggly function; and everything lives inside one function, because
the submission format exported that function alone.

The theory is in the
[course notes on data-driven optimisation](../course_notes/05_data_driven_optimisation.md).

## Results

Final value after 80 simulations, objective = −J (lower is better):

| Algorithm | Seed 0 | Seed 1 | Seed 2 | Mean | Mean recorded in the notebook |
|---|---|---|---|---|---|
| **Ours** (trust-region Bayesian) | −6.6109 | −6.6392 | −6.6952 | **−6.6484** | −6.6384 |
| Particle swarm | −5.3955 | −6.0113 | −3.3195 | −4.9088 | −4.9088 |
| COBYLA | −4.2215 | −5.3630 | −5.0381 | −4.8742 | −4.8714 |
| Random search | −2.1219 | −2.3450 | −2.6862 | −2.3844 | −2.3844 |

The seed columns and the "Mean" column come from re-running the comparison
for this repository (`run_comparison.py`, Linux, SciPy 1.18). The last column
is what the notebook printed on the laptop that ran it in August. Random
search and particle swarm repeat exactly. Our optimiser and COBYLA differ in
the third decimal, because they take decisions from fitted models, where a
last-digit difference between machines can change the path taken.

Things the table shows beyond the ranking: our optimiser is also the most
*consistent* (its three seeds span 0.08; particle swarm's span 2.7).

The organisers' leaderboard results for the unseen problems are not in my
course folder, so nothing is claimed about them here.

## Extension (December 2026): the same problem in GAMS

This part was **not** done at the summer school. It was added afterwards to
answer a question the hackathon left open: *how close to the true optimum did
80 simulations get?*

Because the reactor's equations are known, they can be given to a solver
that uses derivatives. [`gams/photobioreactor_optimal_control.gms`](gams/photobioreactor_optimal_control.gms)
writes the reactor as an equation-based optimisation model:

* time is cut into 150 steps, and each differential equation becomes one
  algebraic equation per step (implicit midpoint rule);
* the solver (IPOPT) then chooses the 6 controls and all the state values at
  once, subject to those equations;
* 760 variables and 751 equations, small enough for the free GAMS demo
  licence.

| | S_in (g/L), pieces 1 / 2 / 3 | I₀, pieces 1 / 2 / 3 | J (g·h/L) |
|---|---|---|---|
| GAMS optimum (from 3 different starts) | 0.000 / 0.591 / 1.199 | 118.8 / 119.0 / 119.3 | 6.69565 (150-step model) |
| the same controls in the original simulator | | | 6.69533 |
| our best black-box run (seed 2) | 0.000 / 0.590 / 1.195 | 118.9 / 119.4 / 119.9 | 6.69520 |

What this says:

* **The best black-box run had found the optimum.** Same controls to two or
  three digits, and an objective 0.0001 away.
* The optimum can be read from the kinetics.
  *Light:* the light term of the growth rate, I/(K_L + I)·exp(−I/K_IL) with
  K_L = 50 and K_IL = 400, is largest at I ≈ 118.6 (the positive root of
  I² + 50·I − 20000 = 0). The solver holds the light just above that value,
  far below the allowed 800, and raises it slightly as the culture gets
  denser and shades itself.
  *Substrate:* the substrate term S/(K_S + S + S²/K_IS) is largest at
  S = √(K_S·K_IS) = 0.1 g/L, and the reactor starts at 0.5 g/L, already
  above it. So nothing is fed in the first piece, and the feed is then
  increased step by step as the growing biomass consumes more.
* All three starting points lead to the same solution. That is evidence, not
  proof, that it is the global optimum: the problem is non-convex and the
  solver is local.

**How the GAMS answer was checked.** [`gams/check_gams_solution.py`](gams/check_gams_solution.py)
takes the six controls GAMS found and runs them through the original
simulator. The two objectives agree to 0.005 % and the state trajectories to
0.00003 g/L, so the 150-step approximation is adequate. The check earned its
place: its first run failed, and the cause was a naming clash in the first
version of the model. GAMS does not distinguish upper and lower case, so the
step length `h` silently overwrote the light-path length `H`. The model still solved and gave
a plausible answer; only the comparison with the simulator exposed it.

GAMS was run with the demo licence that ships with the `gamspy` Python
package (GAMS 55, IPOPT and CONOPT4 give the same result).

## Run it

```bash
cd 03_optiml_hackathon
pip install numpy scipy matplotlib plotly

python run_comparison.py            # about 1 minute; writes outputs/ and checks against the notebook

# extension (needs GAMS)
cd gams
gams photobioreactor_optimal_control.gms          # default: IPOPT, 150 steps
python check_gams_solution.py
```

## Files

| Path | Contents | By |
|---|---|---|
| `my_algorithm.py` | the optimiser, exactly as submitted | Tomas and me |
| `student_notebook.ipynb` | the hackathon notebook with our algorithm in the marked cell and the outputs of our run. Its charts are drawn with plotly and do not display on GitHub; `outputs/comparison_convergence.png` shows the same comparison | organisers (model, objective, reference algorithms, text); our cell |
| `run_comparison.py` | repeats the notebook's comparison from the command line and checks the numbers | added for this repository |
| `outputs/` | the convergence figure and two tables | generated by `run_comparison.py` |
| `gams/` | the GAMS model, its results and the cross-check | extension, December 2026 |
