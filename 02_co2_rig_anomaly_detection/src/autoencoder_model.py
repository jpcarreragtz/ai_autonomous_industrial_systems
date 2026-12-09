"""Autoencoder monitor: sklearn MLP 9-6-2-6-9 (tanh) fitted X -> X on
standardised training data (frozen configuration).

Like PCAMonitor, the scaler is encapsulated and fitted inside fit() only.
The anomaly score is the per-sample mean squared reconstruction error — a
Q-analogue (there is no T2-analogue in this score, which is why the monitor
stays silent on within-model excursions that PCA flags via T2).
"""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from .data_loader import Scaler


class AutoencoderMonitor:
    def __init__(self, seed):
        self.seed = seed

    def fit(self, X):
        self.scaler_ = Scaler()
        Z = self.scaler_.fit_transform(X)
        self.model_ = MLPRegressor(hidden_layer_sizes=(6, 2, 6),
                                   activation="tanh", solver="adam",
                                   max_iter=400, early_stopping=True,
                                   validation_fraction=0.1,
                                   n_iter_no_change=15,
                                   random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.model_.fit(Z, Z)
        self.n_iter_ = self.model_.n_iter_
        return self

    def scores(self, X):
        """Per-sample MSE score plus per-sensor squared errors (the latter
        feed the contribution analysis)."""
        Z = self.scaler_.transform(X)
        sq = (Z - self.model_.predict(Z)) ** 2
        return {"mse": sq.mean(axis=1), "sq_errors": sq}

    def latent_space(self, X):
        """Manual tanh forward pass to the 2-neuron bottleneck
        (layers 9 -> 6 -> 2 via coefs_[:2]/intercepts_[:2])."""
        a = self.scaler_.transform(X)
        for W, b in zip(self.model_.coefs_[:2], self.model_.intercepts_[:2]):
            a = np.tanh(a @ W + b)
        return a

    def fit_latent_stats(self, X):
        """Latent-distance T2-analogue: mean and 2x2 covariance of the
        TRAINING bottleneck cloud. latent_distance() then measures how far
        a sample sits from normal operation *within* the model — the
        complement of the reconstruction error, which is a Q-analogue and
        blind to within-model excursions."""
        Z = self.latent_space(X)
        self.latent_mean_ = Z.mean(axis=0)
        self.latent_cov_inv_ = np.linalg.inv(np.cov(Z, rowvar=False,
                                                    ddof=1))
        return self

    def latent_distance(self, X):
        """Squared Mahalanobis distance in the bottleneck plane."""
        D = self.latent_space(X) - self.latent_mean_
        return np.einsum("ij,jk,ik->i", D, self.latent_cov_inv_, D)
