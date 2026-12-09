# Unsupervised learning

Notes on lecture 9 (Mehmet Mercangöz). This lecture is the theory behind
[project 02](../02_co2_rig_anomaly_detection/).

## What changes without labels

In supervised learning every example has a right answer. In **unsupervised
learning** there are only the measurements, and the goal is to find
structure in them: groups of similar samples, a simpler description of the
data, or samples that do not fit.

Three things can be learned without labels:

| Task | Question it answers | Method in the lecture |
|---|---|---|
| clustering | which samples belong together? | k-means, DBSCAN |
| dimensionality reduction | can many variables be described by a few? | PCA |
| anomaly detection | which samples do not look like the rest? | PCA monitoring, autoencoders |

**Preprocessing matters more here than anywhere else.** All of these methods
measure distances or variances, so a variable with large numbers would
dominate one with small numbers. Standardise first.

## Clustering

**k-means** splits the data into *k* groups. It alternates two steps until
nothing changes: assign every sample to the nearest group centre, then move
each centre to the average of its samples. The number of groups *k* has to
be chosen (for example by looking at where adding another group stops
reducing the total distance much). k-means assumes round groups of similar
size and is disturbed by outliers.

**DBSCAN** defines a group as a dense region: a sample belongs to one if it
has enough neighbours within a given radius. It can find groups of any
shape, does not need *k*, and labels isolated samples as noise.

> In process data, clusters often correspond to operating regimes (two feed
> rates, two pump settings). The training data of project 02 has several
> such regimes, which is exactly why limits that assume one single cloud of
> normal data failed there.

## Principal component analysis (PCA)

**Why reduce dimensions.** Process sensors are strongly related (flow and
pressure drop, temperature and reaction rate), so nine sensors carry far
fewer than nine independent pieces of information.

**The recipe.**

1. Centre the data (and scale it): subtract each variable's mean.
2. Compute the covariance matrix: how each pair of variables moves together.
3. Find its eigenvectors and eigenvalues. Each eigenvector is a direction in
   sensor space, a fixed "recipe" combining the sensors. Its eigenvalue is
   the variance of the data along that direction.
4. Sort by eigenvalue and keep the first few. They are the *principal
   components* (PCs).

*Projecting* a sample onto the kept directions gives its *scores*, a short
description of the sample. *Explained variance* is the share of the total
variance carried by the kept components, and guides how many to keep. From
the scores an approximate version of the sample can be rebuilt
(*reconstruction*); the difference from the real sample is the *residual*.

## From PCA to process monitoring

PCA fitted on normal data splits every new measurement into two parts: the
part the model can explain and the part it cannot. Each part gets its own
statistic.

| Statistic | Measures | Large value means |
|---|---|---|
| **T²** (Hotelling) | distance from the centre *inside* the model, each direction scaled by its eigenvalue | operation is far from typical, but the usual relationships hold |
| **Q** (also SPE) | size of the residual, *outside* the model | the usual relationships between sensors are broken |

Reading them together:

| T² | Q | Interpretation |
|---|---|---|
| low | low | normal operation |
| high | low | a large but consistent operating change |
| low | high | a new correlation pattern: sensor fault or local abnormality |
| high | high | extreme and inconsistent |

**Workflow.** Fit on normal data → choose limits → compute T² and Q for new
samples → alarm when a limit is exceeded → diagnose.

**Limits.** The practical choice is a high percentile of the statistic on
normal data. Formula-based limits exist, but they assume the data follow a
particular distribution.

**Contribution plots** take an alarm apart: for the alarmed samples, how
much each sensor contributes to the statistic. This turns "something is
wrong" into "look at these two sensors".

**Strengths and limits of PCA.** It is simple, fast, and its components are
ordered by importance. It only captures *linear* relationships, depends on
how the variables were scaled, and the direction of largest variance is not
always the one that matters for the task.

## Autoencoders

An **autoencoder** is a neural network trained to reproduce its own input.
The *encoder* compresses the input into a few numbers (the *bottleneck* or
latent layer) and the *decoder* rebuilds the input from them. It is the
non-linear relative of PCA: PCA compresses with straight directions, an
autoencoder can learn curved ones.

**The cheating problem.** If the bottleneck is too wide, the network can
simply copy its input and learn nothing. Remedies: a narrow bottleneck,
regularisation, or a *denoising* autoencoder, which is given a corrupted
input and asked for the clean one. A low reconstruction error does not by
itself prove that the latent numbers mean anything.

**For anomaly detection** the logic is the same as with PCA: train on normal
data only; a sample the network reconstructs badly is unlike what it was
trained on. The reconstruction error plays the role of Q.

## What the project added to the lecture

* The lecture mentions percentile limits from normal *training* data. In
  project 02 that failed, because the validation and test recordings contain
  normal settings the training recording barely has. The limits had to come
  from normal *validation* data.
* The lecture's table pairs each PCA statistic with an autoencoder
  counterpart, with a latent-space distance in the role of T². The project
  tested this: with reconstruction error alone the autoencoder missed an
  event that only T² saw, and adding a latent-space distance did not recover
  it on any of three seeds.
