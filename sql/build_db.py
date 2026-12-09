"""Build the SQLite database of this repository from scratch.

    python sql/build_db.py

What goes in (see sql/schema.sql for the columns and units):

* ``cstr_measurements``   the two Reactor R-201 CSV files (36,000 rows);
* ``cstr_model_metrics``  validation error of every forecasting model, read
                          from the result files in 01_cstr_forecasting/outputs;
* ``rig_measurements``    the three CO2-rig CSV files (37,115 rows);
* ``rig_pca_scores``      T2 and Q of every rig sample, computed here with the
                          project's own PCA monitor (fitted on training data);
* ``rig_settings``        the alarm limits and event rules, read from the
                          project's results_summary.json.

The database file (sql/imperial_summer_school.db) is deleted and rebuilt on
every run, so it always reflects the files on disk. It is not versioned.

Needs the course CSV files: run ``python setup_course_files.py`` first.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = ROOT / "sql"
DATABASE = SQL_DIR / "imperial_summer_school.db"
CSTR = ROOT / "01_cstr_forecasting"
RIG = ROOT / "02_co2_rig_anomaly_detection"

TARGET_SHORT = {"concentration_B_mol_L": "B", "reactor_temperature_C": "T"}

# CSV column name -> database column name for the nine rig sensors.
RIG_COLUMNS = {
    "Corrected  air volume": "air_flow",   # two spaces: that is how the CSV spells it
    "Corrected CO2": "co2_flow",
    "PT0105": "PT0105",
    "TIC0211": "TIC0211",
    "TT0113": "TT0113",
    "LIC0129": "LIC0129",
    "AIC0413": "AIC0413",
    "AT0409": "AT0409",
    "P-1 Power": "pump_power",
}
RIG_FILES = {
    "train": RIG / "train" / "train_dataset.csv",
    "validation": RIG / "test" / "test_dataset.csv",
    "final_test": RIG / "test" / "larger_test_dataset.csv",
}


def require(path: Path) -> Path:
    if not path.exists():
        raise SystemExit(
            f"Missing file: {path.relative_to(ROOT)}\n"
            "Run `python setup_course_files.py` from the repository root first."
        )
    return path


def load_cstr(connection: sqlite3.Connection) -> int:
    frames = [
        pd.read_csv(require(CSTR / "data" / f"cstr_{split}.csv"))
        for split in ("train", "validation")
    ]
    frame = pd.concat(frames, ignore_index=True)
    frame["time_min"] = frame["time_min"].round().astype(int)
    frame.to_sql("cstr_measurements", connection, if_exists="append", index=False)
    return len(frame)


def load_cstr_metrics(connection: sqlite3.Connection) -> int:
    """One NRMSE per model, horizon and target, each from a file in outputs/."""
    rows = []

    def add(model, author, horizon, target, nrmse, source):
        rows.append((model, author, int(horizon), TARGET_SHORT[target], float(nrmse), source))

    # Persistence baseline and my RNN: written by rnn_model.py.
    source = "outputs/day3_rnn_vs_persistence_nrmse_e60.csv"
    for row in csv.DictReader((CSTR / source).open()):
        add("persistence", "course baseline", row["horizon_min"], row["target"],
            row["persistence_nrmse"], source)
        add("rnn", "JP", row["horizon_min"], row["target"], row["rnn_nrmse"], source)

    # The course's worked MLP example (Day 2), as it ran on my laptop.
    source = "outputs/day2_validation_metrics.csv"
    for row in csv.DictReader((CSTR / source).open()):
        add("mlp_day2", "course baseline", row["horizon_min"], row["target"], row["nrmse"], source)

    # The three team models, as recorded in the team notebook's saved outputs.
    source = "outputs/team_notebook_recorded_metrics.csv"
    for row in csv.DictReader((CSTR / source).open()):
        add(row["model"], "team", row["horizon_min"], row["target"], row["nrmse"], source)

    connection.executemany(
        "INSERT INTO cstr_model_metrics VALUES (?, ?, ?, ?, ?, ?)", rows
    )
    return len(rows)


def load_rig(connection: sqlite3.Connection) -> dict[str, pd.DataFrame]:
    """Load the three rig CSVs in the project's row order; return the raw frames."""
    sys.path.insert(0, str(RIG))
    from src import data_loader

    frames = {}
    for dataset, path in RIG_FILES.items():
        frame = data_loader.load_dataset(require(path))  # sorted by original_sample
        frames[dataset] = frame
        table = pd.DataFrame({
            "dataset": dataset,
            "row_idx": np.arange(len(frame)),
            "original_sample": frame["original_sample"].astype(int),
            "weak_anomaly_label": frame["weak_anomaly_label"].astype(int),
            "fault_label": frame["fault_label"],
        })
        for csv_name, column in RIG_COLUMNS.items():
            table[column] = frame[csv_name].astype(float)
        table.to_sql("rig_measurements", connection, if_exists="append", index=False)
    return frames


def load_rig_scores(connection: sqlite3.Connection, frames: dict[str, pd.DataFrame]) -> int:
    """T2 and Q from the project's PCA monitor: fitted on TRAINING data only."""
    from src import data_loader
    from src.pca_model import PCAMonitor

    summary = json.loads((RIG / "outputs" / "results_summary.json").read_text())
    sensors = data_loader.CANONICAL_SENSORS
    monitor = PCAMonitor(n_components=summary["pca"]["n_components"])
    monitor.fit(frames["train"][sensors].to_numpy())

    count = 0
    for dataset, frame in frames.items():
        scores = monitor.scores(frame[sensors].to_numpy())
        pd.DataFrame({
            "dataset": dataset,
            "row_idx": np.arange(len(frame)),
            "t2": scores["T2"],
            "q": scores["Q"],
        }).to_sql("rig_pca_scores", connection, if_exists="append", index=False)
        count += len(frame)

    # Alarm limits: recomputed exactly as the project does (99.5th percentile of
    # the validation rows outside the known pH fault). The rounded values stored
    # in results_summary.json are used only as a cross-check.
    validation = frames["validation"]
    normal = (validation["fault_label"] != "pH disturbance").to_numpy()
    validation_scores = monitor.scores(validation[sensors].to_numpy())
    percentile = summary["pca"]["thresholds"]["percentile"]
    t2_limit = float(np.percentile(validation_scores["T2"][normal], percentile))
    q_limit = float(np.percentile(validation_scores["Q"][normal], percentile))
    recorded = summary["pca"]["thresholds"]
    if abs(t2_limit - recorded["T2"]) > 0.01 or abs(q_limit - recorded["Q"]) > 0.01:
        raise SystemExit(
            f"Alarm limits {t2_limit:.3f}/{q_limit:.3f} do not match the recorded "
            f"{recorded['T2']}/{recorded['Q']}: the data or the code changed."
        )
    rules = summary["pca"]["event_rules"]
    connection.executemany("INSERT INTO rig_settings VALUES (?, ?)", [
        ("t2_limit", t2_limit),
        ("q_limit", q_limit),
        ("persistence_rows", float(rules["persistence_rows"])),
        ("gap_tolerance_rows", float(rules["gap_tolerance_rows"])),
    ])
    return count


def main() -> int:
    for path in list(RIG_FILES.values()) + [CSTR / "data" / "cstr_train.csv"]:
        require(path)
    DATABASE.unlink(missing_ok=True)
    connection = sqlite3.connect(DATABASE)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript((SQL_DIR / "schema.sql").read_text(encoding="utf-8"))

    counts = {
        "cstr_measurements": load_cstr(connection),
        "cstr_model_metrics": load_cstr_metrics(connection),
    }
    frames = load_rig(connection)
    counts["rig_measurements"] = sum(len(frame) for frame in frames.values())
    counts["rig_pca_scores"] = load_rig_scores(connection, frames)
    counts["rig_settings"] = 4
    connection.commit()

    print(f"Built {DATABASE.relative_to(ROOT)}  (SQLite {sqlite3.sqlite_version})")
    for table, expected in counts.items():
        actual = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        status = "ok" if actual == expected else "MISMATCH"
        print(f"  {table:20s} {actual:6d} rows  [{status}]")
        if actual != expected:
            return 1
    connection.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
