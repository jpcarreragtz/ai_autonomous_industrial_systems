"""PCA monitoring model: Hotelling T2 in the retained subspace and Q (SPE)
in the residual space.

The scaler is encapsulated inside the monitor and fitted inside fit() only,
so standardisation can never leak validation/test statistics by
construction. PCA is computed by eigendecomposition of the covariance
matrix S = X'X/(n-1) of the standardised training data (the frozen
regression baseline).
"""

import numpy as np
from scipy.stats import f as f_dist
from scipy.stats import norm

from .data_loader import Scaler


class PCAMonitor:
    """PCA monitor with T2/Q statistics.

    Parameters
    ----------
    n_components : int
        Number of retained components q. Clamped to [2, p-1] at fit time:
        the upper clamp guarantees a non-empty residual space (a teammate's
        k=7-of-9 configuration showed how a thin residual space makes Q
        hair-triggered; k=p would remove Q entirely), the lower clamp keeps
        a usable score space.
    """

    def __init__(self, n_components=5):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, float)
        p = X.shape[1]
        self.n_components_ = int(np.clip(self.n_components, 2, p - 1))
        self.scaler_ = Scaler()
        Z = self.scaler_.fit_transform(X)
        S = Z.T @ Z / (len(Z) - 1)
        evals, evecs = np.linalg.eigh(S)
        order = np.argsort(evals)[::-1]
        evals, evecs = evals[order], evecs[:, order]
        # Deterministic sign convention: largest-|loading| entry positive.
        for j in range(p):
            if evecs[np.argmax(np.abs(evecs[:, j])), j] < 0:
                evecs[:, j] *= -1
        self.eigenvalues_ = evals
        self.components_ = evecs
        self.residual_eigenvalues_ = evals[self.n_components_:]
        self.n_train_ = len(Z)
        return self

    @property
    def explained_variance_ratio_(self):
        return self.eigenvalues_ / self.eigenvalues_.sum()

    def transform(self, X):
        return self.scaler_.transform(X)

    def scores(self, X):
        """All monitoring quantities in one forward pass.

        Single source of truth: plotting and reporting consume these
        arrays and never recompute them. Returns a dict with
        T2, Q, latent (n x q scores), residual (n x p) and z (n x p
        standardised data).
        """
        q = self.n_components_
        V = self.components_[:, :q]
        z = self.transform(X)
        latent = z @ V
        t2 = ((latent ** 2) / self.eigenvalues_[:q]).sum(axis=1)
        residual = z - latent @ V.T
        qstat = (residual ** 2).sum(axis=1)
        return {"T2": t2, "Q": qstat, "latent": latent,
                "residual": residual, "z": z}

    # ------------------------------------------------------------------
    # Analytical control limits. NOT used by the primary monitor: both
    # formulas assume a single multivariate-normal operating regime, and
    # the multi-regime training data violates that — at alpha = 1 % about
    # 2.8 % (T2) and 4.5 % (Q) of the TRAINING data exceed their own
    # limits (see the threshold-comparison study), and on the final test
    # they produce ~50 % alarm burden. They are kept for the
    # threshold-comparison study only.
    # ------------------------------------------------------------------
    def t2_limit(self, alpha):
        """Hotelling T2 limit via the F-distribution:
        k(n-1)(n+1) / (n(n-k)) * F_{1-alpha}(k, n-k)."""
        n, k = self.n_train_, self.n_components_
        return (k * (n - 1) * (n + 1) / (n * (n - k))
                * f_dist.ppf(1 - alpha, k, n - k))

    def q_limit(self, alpha):
        """Jackson-Mudholkar SPE limit from the residual eigenvalues
        (components k+1..p)."""
        lam = self.residual_eigenvalues_
        th1, th2, th3 = lam.sum(), (lam ** 2).sum(), (lam ** 3).sum()
        h0 = 1 - 2 * th1 * th3 / (3 * th2 ** 2)
        c = norm.ppf(1 - alpha)
        return th1 * (c * np.sqrt(2 * th2 * h0 ** 2) / th1 + 1
                      + th2 * h0 * (h0 - 1) / th1 ** 2) ** (1 / h0)
