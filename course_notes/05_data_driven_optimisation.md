# Data-driven optimisation

Notes on lecture 10 (Antonio del Rio Chanona). This is the theory behind the
[OptiML hackathon](../03_optiml_hackathon/).

## The setting

In the optimisation lecture of week 1 the objective was a formula, so its
derivatives were available. Here the objective is a **black box**: we can
choose inputs, run an experiment or a simulation, and read back one number.
We do not know its shape and have no derivatives. This is also called
**derivative-free optimisation**.

Every evaluation costs something (an experiment, hours of simulation), so the
aim is to get close to the optimum in **as few evaluations as possible**. Two
further questions shape the choice of method: does the function have several
valleys (is it *multimodal*)? Is it noisy (*stochastic*)?

Typical uses: tuning a controller, design of experiments, simulations that
are too expensive to differentiate, discovery of molecules and materials.

## Three families of methods

### 1. Direct methods: compare sample values, build no model

* **Random search**: sample at random, keep the best. The baseline every
  other method must beat.
* **Random local search**: sample inside a radius around the best point so
  far, move there, repeat.
* **Nelder-Mead**: keeps a small set of points (one more than the number of
  variables), and repeatedly replaces the worst one by reflecting it through
  the others, expanding or contracting the shape as it goes. Good for
  functions with one valley.
* **Population methods** keep many candidates at once and produce new ones
  from the good ones: differential evolution, the cross-entropy method and
  CMA-ES in the lecture. Particle swarm optimisation, one of the hackathon's
  reference algorithms, is of the same kind. They are robust against several
  valleys but expensive in evaluations.
* **DIRECT** divides the search box into smaller and smaller boxes and
  samples the promising ones; a global method.

### 2. Model-based methods: fit a cheap surrogate, optimise that

A **surrogate** is an inexpensive approximation of the black box, fitted to
the points evaluated so far. The next point is chosen by optimising the
surrogate, which costs almost nothing.

* **Local** surrogates are trusted only near the current best point, inside
  a **trust region** whose size is increased after a success and reduced
  after a failure. COBYLA uses a linear surrogate (and handles constraints);
  BOBYQA a quadratic one.
* **Global** surrogates model the whole search space. The main example is
  Bayesian optimisation.

### 3. Finite-difference methods: estimate the gradient by sampling

Evaluate the function at slightly shifted points to approximate each slope,
then use gradient descent or Adam as if the gradient were known. Costs one
extra evaluation per variable per step, and suffers when the function is
noisy.

## Bayesian optimisation

**Gaussian process (GP).** A GP is a model that, for any input, returns not
one prediction but a bell curve: a *mean* (the best guess) and a *standard
deviation* (how unsure it is). Near points that were already evaluated the
uncertainty is small; far from them it is large. (In our optimiser a *kernel* function encodes how quickly the objective is
expected to change with each variable, through a *lengthscale* per variable.)

**The loop.**

1. Evaluate a few initial points spread over the search space.
2. Fit the GP to all points so far.
3. Choose the next point by maximising an **acquisition function**, a
   formula that scores candidate points using both the predicted mean and
   the uncertainty.
4. Evaluate the black box there, add the result, go back to step 2.

**Acquisition functions** encode the trade between *exploitation* (go where
the predicted value is best) and *exploration* (go where little is known).
The lecture uses the *lower confidence bound*: predicted mean minus a
multiple of the standard deviation; the point where that is lowest is
evaluated next. *Expected improvement*, used in our hackathon optimiser,
scores a point by how much it is expected to beat the best value so far.

Bayesian optimisation is the method of choice when evaluations are very
expensive and the number of variables is small, as in the hackathon (6
variables, 80 evaluations).

## How the hackathon entry maps onto the lecture

Our optimiser ([`my_algorithm.py`](../03_optiml_hackathon/my_algorithm.py))
combines two ideas from the lecture: a **global** surrogate (a Gaussian
process, with expected improvement) searched inside a **trust region** that
grows and shrinks, as local model-based methods do. The three reference
algorithms it was compared with are one from each corner of the lecture's
map: random search (direct), particle swarm (direct, population) and COBYLA
(model-based, local).

## The other way: open the box

When the equations of the system are known, as they were for the
photobioreactor, they can be handed to a solver that uses derivatives. The
[GAMS extension](../03_optiml_hackathon/gams/) does this and reaches the
optimum directly, which gives a reference to judge the black-box result
against. Black-box methods are for when that is not possible.
