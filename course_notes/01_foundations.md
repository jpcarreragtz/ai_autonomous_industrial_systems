# Foundations: why autonomy, and the mathematics behind machine learning

Notes on lectures 1 to 5 (all by Mehmet Mercangöz). For each topic: the idea
in plain words, then where it appeared in the projects.

## 1. Why autonomous industrial systems

**The story.** Process plants have been automated in steps. First came
mechanical feedback (the governor on a steam engine), then pneumatic and
electrical controllers, then control rooms and computers. What is still done
by people today is mostly *thinking* work: watching many signals, noticing
that something is off, deciding what to do, planning ahead.

**Feedback** is the idea underneath all of it: measure the result, compare it
with what you want, and correct in the direction that reduces the difference
(negative feedback). A thermostat does this, and so does a level controller.

**How a plant is run.** Layers stacked on each other: the safety system and
the control system act in seconds; the panel operator supervises in minutes;
scheduling and planning work in days and months. An *autonomous* plant needs
software that can do the operator's three jobs: perceive (understand the
state of the plant), decide, and act.

**Where AI comes in.** The lecture walks through the history: early neural
networks (the perceptron, which cannot even learn the XOR function with one
layer), the "AI winter", then deep networks once data and computing power
were available, convolutional networks for images, and attention-based
models (transformers, the "T" in GPT) for sequences such as text.

**How it connects to the projects.** The two projects are small versions of the
operator's job. Project 01 is *looking ahead* (will the reactor break a limit
in 30 minutes?). Project 02 is *noticing* (is the rig behaving abnormally,
and which sensor says so?).

## 2. Linear algebra

**Vectors and matrices.** A vector is an ordered list of numbers; one sample
of nine sensors is a vector with nine entries. A matrix is a table of
numbers; a dataset is a matrix with one row per sample and one column per
sensor.

**Linear combination, span, independence, basis.** A linear combination adds
scaled vectors. The *span* is everything reachable that way. Vectors are
*independent* when none of them can be built from the others; a *basis* is a
smallest set of independent vectors that reaches the whole space, and its
size is the *dimension*.

**Systems of equations.** Each linear equation is a line (two unknowns) or a
plane (three). Solving the system is finding where they meet. There may be
one solution, none (inconsistent), or infinitely many. This is the same
question as degrees of freedom in a material balance.

**Matrix operations.** Multiplying a matrix by a vector gives a linear
combination of the matrix's columns. The *rank* is the number of independent
columns. The *determinant* tells whether a square matrix can be inverted
(zero means it cannot). The *inverse* undoes the multiplication, and is how a
square system is solved on paper.

**Dot product, norm, projection.** The dot product measures how much two
vectors point the same way; zero means perpendicular (*orthogonal*). The norm
is a vector's length. Projecting a vector onto a direction gives the part of
it that lies along that direction; what is left over is perpendicular to it.

**Eigenvectors and eigenvalues.** For a square matrix, an eigenvector is a
direction that the matrix only stretches, without turning it; the eigenvalue
is the stretch factor. A symmetric matrix has perpendicular eigenvectors.

**Where I used it.**

* PCA in project 02 is exactly this: the eigenvectors of the covariance
  matrix of the sensor data are the directions along which the sensors move
  together, and each eigenvalue is the amount of variation along its
  direction. T² and Q come from projecting a sample onto those directions
  and measuring what is left over.
* One layer of a neural network is "matrix times vector, plus a constant,
  then a simple non-linear function". A deep network repeats that pattern.

## 3. Probability

**Probability and statistics go in opposite directions.** Probability starts
from a known model and asks what data to expect. Statistics starts from data
and asks what model produced it.

**Basics.** An *event* is a set of outcomes. The probability of "A or B"
adds, minus the overlap. *Conditional probability* P(A given B) restricts
attention to the cases where B happened; the order matters, P(A given B) is
not P(B given A). Events are *independent* when knowing one tells nothing
about the other.

**Small errors add up.** If one prediction is wrong 1 time in 100, then over
many predictions at least one mistake becomes likely. This is why a monitor
that checks thousands of samples needs a very demanding alarm limit.

**Bayes' theorem** turns P(evidence given cause) into P(cause given
evidence), by weighting with how common the cause is to begin with (the
*prior*). The updated belief is the *posterior*.

**Random variables and distributions.** A random variable is a number that
depends on chance. Its distribution says how likely each value is: a
probability mass function for countable values, a density for continuous
ones, and the cumulative distribution function gives the probability of
being below a value. The *expectation* is the long-run average; the
*variance* measures spread, and its square root is the *standard deviation*.

**The Gaussian (normal) distribution** is the bell curve, fully described by
its mean and standard deviation.

**Two variables together.** *Covariance* says whether two variables tend to
move together; *correlation* is covariance rescaled to lie between -1 and 1.
The *covariance matrix* collects the variances (diagonal) and all pairwise
covariances (off-diagonal) of several variables.

**Where I used it.** The covariance matrix of the standardised sensors is the
starting point of PCA. The textbook alarm limits for T² and Q assume the data
are one Gaussian cloud; on the rig they are not (several operating regimes),
and those limits failed (project 02, threshold study). The surrogate in the
hackathon optimiser is a *Gaussian process*: a Gaussian distribution over
whole functions.

## 4. Statistics

**Population and sample.** We only ever see a sample; the quantities of the
whole population (true mean, true variance) are unknown *parameters*, and
what we compute from the sample is an *estimate* of them.

**Describing data.** Mean, median and mode locate the centre (the median is
not pulled by outliers); variance and standard deviation give the spread; a
histogram shows the shape.

**Standardising.** Subtract the mean and divide by the standard deviation, so
every variable has mean 0 and spread 1. It plays the role that
dimensionless groups play in transport phenomena: variables with different
units become comparable.

**Correlation is not causation.** Two variables can move together because a
third one drives both.

**How good is an estimate?** Different samples give different estimates
(*sampling variability*). The law of large numbers says the sample mean
approaches the true mean as the sample grows; the central limit theorem says
the sample mean is approximately Gaussian. The *standard error* is the
standard deviation of an estimate, and a *confidence interval* is the
estimate plus or minus a margin built from it.

**Fitting a distribution: maximum likelihood.** The *likelihood* is the
probability of the observed data under a model with given parameters.
Maximum likelihood estimation chooses the parameters that make the observed
data most probable. Information criteria such as AIC compare models by
balancing fit against the number of parameters.

**Hypothesis testing.** Assume a "nothing special" hypothesis, compute how
surprising the data would be under it (the *p-value*), and reject it if the
data are too surprising. Two kinds of error exist: a false alarm (rejecting
when nothing was wrong) and a miss.

**Where I used it.**

* Both projects standardise with training statistics only.
* The alarm limits of project 02 are percentiles (the value that 99.5 % of
  normal validation samples stay below), which makes no assumption about the
  shape of the distribution.
* An alarm limit is a hypothesis test in disguise: "this sample is normal"
  is rejected when the statistic is too large, and the false-alarm rate is
  the alarm burden.

## 5. Optimisation

**Formulating a problem.** Three ingredients: *decision variables* (what can
be chosen), an *objective function* (the number to make as small or as large
as possible), and *constraints* (equalities and inequalities that must
hold). The points that satisfy all constraints form the *feasible set*.
Variables can be continuous, integer or binary. A problem can be infeasible
(no point satisfies everything) or unbounded.

**Models are approximations.** Trying things on the real plant is slow,
expensive or unsafe, so decisions are tested on a model. Uncertainty comes in
two kinds: *epistemic* (we do not know enough; more data helps) and
*aleatoric* (genuine randomness; more data does not remove it).

**Derivatives guide the search.** The *gradient* is the vector of slopes and
points uphill. A *stationary point* has zero gradient. The *Hessian* (second
derivatives) describes curvature and tells a minimum from a maximum or a
saddle. A *convex* problem is bowl-shaped: any local minimum is the global
one. Non-convex problems can trap a solver in a local minimum.

**Gradient descent.** Repeatedly step against the gradient. The *step size*
(called learning rate in machine learning) matters: too small is slow, too
large overshoots. Variants: *stochastic* gradient descent estimates the
gradient from a small random batch of data; *Adam* adapts the step for each
variable and adds momentum; *Newton's method* also uses curvature.

**Automatic differentiation** computes exact gradients of a program by
applying the chain rule backwards through the sequence of operations. It is
what makes training neural networks practical (backpropagation).

**Constraints.** Options are to project back into the feasible set after
each step, to add a *penalty* for violating a constraint, or a *barrier*
that grows without limit near the boundary so the search stays inside
(interior-point solvers such as IPOPT work this way).

**Where I used it.**

* Training the forecasting networks of project 01 is an optimisation
  problem: the decision variables are the network weights, the objective is
  the mean squared error, the method is Adam.
* The [GAMS extension](../03_optiml_hackathon/gams/) writes the
  photobioreactor as decision variables, an objective and equality
  constraints, and solves it with an interior-point solver. It is
  non-convex, which is why three different starting points are tried.
