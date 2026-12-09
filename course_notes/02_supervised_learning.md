# Supervised learning

Notes on lectures 6 and 7 (Mehmet Mercangöz). Supervised learning is the
part of the course behind [project 01](../01_cstr_forecasting/).

## Part 1 — Introduction to supervised learning

**What "supervised" means.** Every example comes as a pair: inputs
(*features*) and the right answer (*target* or *label*). The model learns a
rule that maps features to targets, and is then used on inputs whose answer
is not known. The other two families of the course differ in what they are
given: *unsupervised* learning gets inputs only, and *reinforcement*
learning gets a reward after acting.

* **Regression**: the target is a number (a concentration, a temperature).
* **Classification**: the target is a category (normal or faulty).

**Linear regression.** The prediction is a weighted sum of the features plus
a constant. The *residual* is the difference between the measured and the
predicted value. *Least squares* chooses the weights that make the sum of
squared residuals as small as possible, and for a linear model that minimum
has a closed-form solution. It becomes numerically unreliable when features
are nearly copies of each other.

> Chemical-engineering picture: fitting the constants of a correlation
> (for example a Nusselt-number correlation) to experimental points is
> linear regression. The *weights* of a model are those fitted constants.

**Parameters and hyperparameters.** *Parameters* are learned from the data
(the weights). *Hyperparameters* are chosen by the person before training
(the degree of a polynomial, the number of neurons, the learning rate).

**Polynomial regression and model complexity.** Adding powers of a feature
lets a linear method fit curves. A low degree cannot follow the data
(*underfitting*). A very high degree follows every wiggle of the training
points, noise included, and predicts badly between them (*overfitting*).
*Regularisation* adds a penalty on large weights to hold complexity back.

**Training, validation and test sets.**

| Set | Used for |
|---|---|
| training | fitting the parameters |
| validation | choosing between models and hyperparameters |
| test | one final, honest measurement at the end |

*Generalisation* is how well a model does on data it has not seen. It is the
only thing that matters, and the reason the three sets must never be mixed
(mixing them is *data leakage*).

**Regression metrics.** MAE (mean absolute error), RMSE (root-mean-square
error, which punishes large errors more), and R² (the share of the target's
variation that the model explains; 1 is perfect). A high R² can hide errors
that matter in operation, so it should not be the only number looked at.

**Logistic regression (classification).** A weighted sum is passed through an
S-shaped function so the output lies between 0 and 1 and can be read as a
probability. The weights are found by maximum likelihood: make the observed
labels as probable as possible, which is the same as minimising the
*negative log-likelihood* (cross-entropy). There is no closed form, so it is
solved by gradient descent.

**Judging a classifier.** The *confusion matrix* counts true positives,
false positives, true negatives and false negatives. From it:

* *precision*: of the alarms raised, the share that were real;
* *recall*: of the real events, the share that were caught.

The probability *threshold* that turns a score into a decision trades one
against the other; the ROC curve shows that trade for every threshold.

**Data preparation.** Clean the data, scale the features (using training
statistics only), and split before doing anything else.

**Where I used it.** Project 01 is regression (forecast B and T). The
warning analysis turns the forecasts into yes/no decisions and reports
recall, missed events and false alarms. The split is by whole *runs*, never
by individual rows, because neighbouring minutes of one run are nearly
identical and would leak.

## Part 2 — Advanced supervised learning

The lecture's organising idea: **choose the model family that matches the
structure of the data.**

| Data | Natural model family |
|---|---|
| tables | decision trees, boosted trees, MLPs |
| images and grids | convolutional networks (CNN) |
| graphs and networks | graph neural networks (GNN) |
| sequences and time series | recurrent networks (RNN, LSTM, GRU), transformers |

### Trees

A **decision tree** asks a sequence of yes/no questions about the features
("is temperature above 45?") and so cuts the input space into boxes, with
one prediction per box. A single tree is easy to read but unstable.

* A **random forest** averages many trees, each grown on a random part of
  the data, which reduces the instability.
* **Gradient boosting** adds trees one after another, each one correcting
  the errors left by the previous ones. XGBoost is a widely used, regularised
  version.

Trees work well on tabular data and need little scaling, but they cannot
extrapolate beyond the range they were trained on.

### Neural networks

A **neuron** computes a weighted sum of its inputs and passes it through a
simple non-linear *activation function*. An **MLP** (multi-layer perceptron)
stacks layers of neurons, each feeding the next.

**Training** has two passes. The *forward pass* computes the prediction and
its error (the *loss*). The *backward pass* (backpropagation) uses the chain
rule to work out how much each weight contributed to the error, and each
weight is then nudged to reduce it. One pass over the training data is an
*epoch*.

Tools to keep training healthy:

* watch the training and validation loss together: if training loss keeps
  falling while validation loss rises, the model is overfitting;
* *early stopping*: stop when validation loss stops improving;
* *dropout*: randomly switch off neurons during training so the network
  cannot rely on any single one;
* network size (depth = number of layers, width = neurons per layer) sets
  the capacity: too small underfits, too large overfits.

### Networks for sequences

A plain MLP treats its inputs as an unordered list. For a time series the
order is the information.

* An **RNN** (recurrent neural network) reads the sequence one step at a
  time and keeps a *hidden state*, a memory vector updated at every step.
  It is the holdup of a tank: the content now depends on the recent inflow.
  Plain RNNs forget over long sequences, because the training signal fades
  as it is passed back through many steps (the vanishing-gradient problem).
* An **LSTM** (long short-term memory) adds a second, long-term memory and
  *gates*, small sub-networks that decide what to forget, what to store and
  what to output. A **GRU** (gated recurrent unit) is a lighter cell built
  on the same gating idea.
* **Attention** lets the model look back at *all* past steps at once and
  compute a weighted average of them, with weights that depend on the
  current situation. A **transformer** is built from attention layers. It
  needs *position information* added to the inputs, because attention by
  itself does not know the order.

The lecture ends by using a transformer as a dynamic process model. The link
to classical process identification: an ARX model predicts the next output
as a fixed weighted sum of past outputs and inputs; the transformer does the
same job, but the weights given to past samples change with the current
window.

**Where I used it.** Project 01 compares exactly these families on the same
data: the course's MLP example, my RNN, and the team's attention model and
GRU encoder-decoder. The RNN and GRU read the 60-minute history in order;
the attention model weighs all 60 minutes at once. Early stopping and a
fixed seed are used in every one.
