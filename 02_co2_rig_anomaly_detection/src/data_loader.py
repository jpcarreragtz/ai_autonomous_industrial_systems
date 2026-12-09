"""Data loading, validation and scaling helpers.

Loading and column validation live here; the Scaler is consumed by the
monitor classes (fitted on training data only — see their fit() methods).
"""

from pathlib import Path

import numpy as np
import pandas as pd

METADATA = ["original_sample", "dataset_split", "source_dataset",
            "weak_anomaly_label", "fault_label"]

# NOTE: 'Corrected  air volume' really contains a double space in the CSV
# headers — do not "fix" it.
CANONICAL_SENSORS = ["Corrected  air volume", "Corrected CO2", "PT0105",
                     "TIC0211", "TT0113", "LIC0129", "AIC0413", "AT0409",
                     "P-1 Power"]

NORMAL_LABEL = "not_in_known_fault_window"


def find_csv(name, root):
    """Locate a data file under root (they live in train/ and test/): the
    known locations are checked first, then a recursive search."""
    for cand in (root / name, root / "train" / name, root / "test" / name):
        if cand.exists():
            return cand
    matches = sorted(p for p in root.rglob(name)
                     if ".venv" not in p.parts and ".git" not in p.parts)
    if not matches:
        raise FileNotFoundError(f"{name} not found anywhere under {root}")
    return matches[0]


def load_dataset(path):
    """Read one CSV, validate the expected columns, and normalise row
    order (stable sort by original_sample, index reset)."""
    df = pd.read_csv(path)
    missing = [c for c in METADATA + CANONICAL_SENSORS
               if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing expected columns {missing}")
    return df.sort_values("original_sample", kind="stable")\
             .reset_index(drop=True)


def derive_sensors(df):
    """Sensors = every column that is not metadata; must match the
    canonical 9-name list. Returned in CANONICAL order, not CSV order:
    PCA statistics are invariant to a column permutation, but the frozen
    autoencoder baseline is not (permuting the MLP's input columns changes
    the training trajectory and thus the verified per-seed thresholds)."""
    sensors = [c for c in df.columns if c not in METADATA]
    if sorted(sensors) != sorted(CANONICAL_SENSORS):
        raise AssertionError(
            "derived sensor list does not match the canonical list: "
            f"derived={sensors!r} canonical={CANONICAL_SENSORS!r}")
    return [s for s in CANONICAL_SENSORS if s in sensors]


def fault_runs(labels):
    """Contiguous runs of fault_label != NORMAL_LABEL as (name, start, end),
    0-based inclusive row indices."""
    runs, arr, i = [], np.asarray(labels), 0
    while i < len(arr):
        if arr[i] != NORMAL_LABEL:
            j = i
            while j + 1 < len(arr) and arr[j + 1] == arr[i]:
                j += 1
            runs.append((arr[i], i, j))
            i = j + 1
        else:
            i += 1
    return runs


class Scaler:
    """Standardise with frozen training statistics.

    Implemented with numpy (ddof=1) rather than sklearn's StandardScaler:
    the frozen regression baseline standardises with the sample std
    (ddof=1), whereas StandardScaler divides by the population std
    (ddof=0), which would perturb the verified eigenvalues and Q values in
    the 5th decimal. The encapsulation contract is the same: fit on
    training data only, transform everywhere else.
    """

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0, ddof=1)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)
