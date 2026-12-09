# Glossary

Terms and abbreviations used in this repository, in plain words. Grouped by
topic; inside each group roughly in the order they are met.

## Data and method

| Term | Meaning |
|---|---|
| feature | an input given to a model (a sensor reading, a past value) |
| target | the quantity a model must predict |
| label | the known answer attached to an example (for instance "this sample is inside a fault") |
| training set | the data a model learns from |
| validation set | data kept aside to choose between models and settings |
| test set | data used once, at the end, for an honest final score |
| data leakage | information from validation or test data reaching the model while it is built; makes scores look better than they are |
| standardising | subtracting the mean and dividing by the standard deviation, so every variable has mean 0 and spread 1 |
| baseline | the simplest method a model must beat to be worth using |
| seed | a number that fixes the "random" choices of a program, so a run can be repeated exactly |
| hyperparameter | a setting chosen by the person before training (layer size, learning rate) |
| parameter / weight | a number the training adjusts |
| overfitting | learning the noise of the training data, so new data are predicted badly |
| generalisation | how well a model does on data it has not seen |

## Error measures

| Term | Meaning |
|---|---|
| MSE | mean squared error: average of the squared differences between prediction and truth |
| RMSE | root-mean-square error: square root of MSE, in the units of the target |
| MAE | mean absolute error |
| NRMSE | normalised RMSE: RMSE divided by the standard deviation of the target in the training data; 0 is perfect, 1 is no better than predicting the average |
| R² | share of the target's variation explained by the model; 1 is perfect |
| skill (vs persistence) | 1 minus (model NRMSE divided by persistence NRMSE); 0 = no better than persistence, 1 = perfect |
| recall | of the real events, the share the model caught |
| precision | of the alarms raised, the share that were real |
| false alarm | an alarm with no real event behind it |
| missed event | a real event with no alarm |

## Project 01 — forecasting

| Term | Meaning |
|---|---|
| CSTR | continuous stirred-tank reactor |
| run | one independent experiment of 720 minutes |
| forecast origin | the minute at which a forecast is made ("now") |
| horizon | how far ahead a forecast looks (1, 5, 15 or 30 minutes) |
| window | one training example: the past 60 minutes, the next 30 minutes of planned controls, and the true future values |
| persistence | the forecast "nothing will change": the future equals the current value |
| MLP | multi-layer perceptron: the basic neural network, layers of neurons one after another |
| RNN | recurrent neural network: reads a sequence step by step and keeps a memory (hidden state) |
| hidden state | the memory vector an RNN updates at every time step |
| GRU | gated recurrent unit: an RNN cell with gates that learn what to keep and what to forget |
| LSTM | long short-term memory: another gated RNN cell, with a separate long-term memory |
| encoder-decoder (seq2seq) | one network summarises the input sequence, a second one unrolls the output sequence from that summary |
| attention | a mechanism that looks at all past steps and averages them with learned, situation-dependent weights |
| transformer | a network built from attention layers |
| epoch | one pass over all training examples |
| early stopping | ending training when the validation error stops improving |
| Adam / AdamW | gradient-descent variants that adapt the step size per weight |
| ensemble / blend | averaging the predictions of several models |

## Project 02 — anomaly detection

| Term | Meaning |
|---|---|
| unsupervised | learning without labelled examples |
| anomaly | a sample that does not look like normal operation |
| PCA | principal component analysis: finds the few combined directions along which correlated variables move |
| principal component (PC) | one of those directions |
| eigenvalue | the variance of the data along one principal component |
| loading | how much each original variable takes part in a principal component |
| score | the coordinate of a sample along a principal component |
| residual | what the kept principal components cannot explain in a sample |
| T² (Hotelling) | distance of a sample from the centre of normal operation, measured inside the PCA model |
| Q or SPE | squared prediction error: squared size of the residual |
| alarm limit / threshold | the value above which a statistic raises an alarm |
| percentile | the value below which a given share of the data lies (the 99.5th percentile is exceeded by 0.5 % of samples) |
| persistence rule | an alarm must last at least 10 consecutive rows to count as an event (not to be confused with the persistence forecast of project 01) |
| alarm event | a group of consecutive alarmed samples |
| event recall | share of known fault windows overlapped by at least one alarm event |
| alarm burden | share of samples in alarm outside the known faults |
| contribution | the share of an alarm attributed to each sensor |
| autoencoder | a neural network trained to reproduce its input through a narrow middle layer |
| bottleneck / latent space | that narrow middle layer |
| reconstruction error | difference between an autoencoder's output and its input; used as the anomaly score |
| Mahalanobis distance | distance from the centre of a cloud of points, scaled by the spread of the cloud in each direction |

## Project 03 — optimisation

| Term | Meaning |
|---|---|
| objective function | the number to minimise or maximise |
| decision variables | the quantities the optimiser may choose |
| bounds / box constraints | a lowest and a highest allowed value for each variable |
| black box | a function that can only be evaluated, with no formula or derivatives available |
| budget | the allowed number of evaluations |
| surrogate | a cheap model fitted to the evaluations made so far, used in place of the expensive function |
| GP | Gaussian process: a surrogate that returns a prediction and its uncertainty |
| acquisition function | the rule that chooses the next point to evaluate from the surrogate |
| EI | expected improvement: an acquisition function |
| trust region | the neighbourhood of the best point in which the surrogate is trusted |
| Sobol sequence | a way to spread starting points evenly through the search space |
| PSO | particle swarm optimisation: a population of candidate points that move towards good ones |
| COBYLA | a local derivative-free method that uses linear approximations |
| ODE | ordinary differential equation |
| BDF | backward differentiation formula: a family of solvers for stiff ODEs |
| NLP | nonlinear programme: an optimisation problem with nonlinear equations |
| GAMS | a language for writing optimisation problems as equations |
| IPOPT, CONOPT | two solvers for nonlinear programmes |
| discretisation | replacing a differential equation by algebraic equations on a grid of time steps |
| local optimum | a point better than all its neighbours, though not necessarily the best overall |

## Databases

| Term | Meaning |
|---|---|
| SQL | the language used to ask questions of a relational database |
| SQLite | a database stored in a single file, with no server |
| table | rows and columns of one kind of record |
| view | a saved query that can be used like a table |
| join | combining rows of two tables that share a key |
| aggregate | a function that folds many rows into one value (COUNT, SUM, AVG, MIN, MAX) |
| window function | a calculation over neighbouring rows that keeps every row (LAG, ROW_NUMBER, running SUM) |
| CTE | common table expression: a named intermediate result, written `WITH name AS (...)` |
| gaps and islands | the task of finding unbroken runs of rows in a sequence |
