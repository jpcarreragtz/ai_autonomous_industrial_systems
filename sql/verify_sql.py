"""Check that the SQL layer says the same thing as the Python code.

    python sql/verify_sql.py            run all checks
    python sql/verify_sql.py --update   rewrite sql/expected/*.txt from the
                                        current query output (do this only
                                        after reading the new output)

Two kinds of checks:

1. Every numbered query is run and its printed table is compared, character
   for character, with the saved copy in sql/expected/. This catches a query
   that silently changed.

2. The numbers the queries produce are recomputed a second, independent way
   (pandas on the CSV files, the project's own Python functions, or the
   project's results_summary.json) and compared. This catches a query that
   is wrong from the start.

Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = ROOT / "sql"
CSTR = ROOT / "01_cstr_forecasting"
RIG = ROOT / "02_co2_rig_anomaly_detection"

sys.path.insert(0, str(SQL_DIR))
sys.path.insert(0, str(RIG))
from run_query import DATABASE, QUERIES, open_database, run_sql  # noqa: E402

RESULTS: list[tuple[bool, str, str]] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    RESULTS.append((bool(ok), label, detail))


def close(a: float, b: float, tolerance: float) -> bool:
    return abs(float(a) - float(b)) <= tolerance


def expected_outputs(connection: sqlite3.Connection, update: bool) -> None:
    expected_dir = SQL_DIR / "expected"
    expected_dir.mkdir(exist_ok=True)
    for path in sorted(QUERIES.glob("*.sql")):
        output = run_sql(connection, path.read_text(encoding="utf-8")) + "\n"
        saved = expected_dir / (path.stem + ".txt")
        if update:
            saved.write_text(output, encoding="utf-8")
        if not saved.exists():
            check(False, f"query {path.stem}: saved output exists", "run with --update once")
            continue
        check(output == saved.read_text(encoding="utf-8"),
              f"query {path.stem[:2]}: output equals sql/expected/{saved.name}")


def rig_checks(connection: sqlite3.Connection) -> None:
    from src import data_loader, events

    summary = json.loads((RIG / "outputs" / "results_summary.json").read_text())
    pca = summary["pca"]

    # Row counts against the project's summary.
    counts = dict(connection.execute(
        "SELECT dataset, COUNT(*) FROM rig_measurements GROUP BY dataset"))
    recorded = summary["datasets"]
    check(counts == {"train": recorded["train_rows"],
                     "validation": recorded["validation_rows"],
                     "final_test": recorded["final_test_rows"]},
          "rig: rows per dataset equal results_summary.json", str(counts))

    # Fault windows: SQL view against the windows the project documents.
    sql_windows = connection.execute(
        "SELECT fault_label, start_row, end_row FROM rig_fault_windows "
        "WHERE dataset = 'final_test' ORDER BY start_row").fetchall()
    documented = [(w["name"], w["start_row"], w["end_row"]) for w in pca["windows"]]
    check(sql_windows == documented, "rig: SQL fault windows equal the documented windows",
          str([(s, e) for _, s, e in sql_windows]))

    # Alarm events: SQL view against (a) the JSON and (b) the Python function,
    # fed with the same row-level alarms.
    sql_events = connection.execute(
        "SELECT start_row, end_row FROM rig_alarm_events "
        "WHERE dataset = 'final_test' ORDER BY start_row").fetchall()
    json_events = [(e["start_row"], e["end_row"]) for e in pca["events"]]
    check(sql_events == json_events, "rig: SQL alarm events equal results_summary.json",
          str(sql_events))
    alarm = np.array([row[0] for row in connection.execute(
        "SELECT alarm FROM rig_alarms WHERE dataset = 'final_test' ORDER BY row_idx")], bool)
    rules = pca["event_rules"]
    python_events = events.group_events(
        alarm, persistence=rules["persistence_rows"], gap_tolerance=rules["gap_tolerance_rows"])
    check(sql_events == python_events,
          "rig: SQL alarm events equal src/events.py group_events()", f"{len(python_events)} events")

    # The same event logic on the validation set (not covered by the JSON).
    for dataset in ("validation", "train"):
        alarm_d = np.array([row[0] for row in connection.execute(
            "SELECT alarm FROM rig_alarms WHERE dataset = ? ORDER BY row_idx", (dataset,))], bool)
        sql_d = connection.execute(
            "SELECT start_row, end_row FROM rig_alarm_events WHERE dataset = ? ORDER BY start_row",
            (dataset,)).fetchall()
        check(sql_d == events.group_events(alarm_d, rules["persistence_rows"], rules["gap_tolerance_rows"]),
              f"rig: SQL and Python event grouping agree on the {dataset} set", f"{len(sql_d)} events")

    # Alarm burden.
    burden = connection.execute(
        "SELECT 100.0 * AVG(a.alarm) FROM rig_measurements m JOIN rig_alarms a "
        "USING (dataset, row_idx) WHERE m.dataset = 'final_test' AND m.weak_anomaly_label = 0"
    ).fetchone()[0]
    check(close(burden, pca["alarm_burden_pct"], 5e-4),
          "rig: SQL alarm burden equals results_summary.json",
          f"{burden:.4f} % vs {pca['alarm_burden_pct']} %")

    # Coverage of each window.
    coverage = connection.execute(
        "SELECT (SELECT 100.0 * AVG(a.alarm) FROM rig_alarms a WHERE a.dataset = w.dataset "
        "AND a.row_idx BETWEEN w.start_row AND w.end_row) FROM rig_fault_windows w "
        "WHERE w.dataset = 'final_test' ORDER BY w.start_row").fetchall()
    check(all(close(c[0], w["coverage_pct"], 0.01) for c, w in zip(coverage, pca["windows"])),
          "rig: SQL window coverage equals results_summary.json",
          ", ".join(f"{c[0]:.1f} %" for c in coverage))

    # Operating modes, recomputed with pandas from the CSV files.
    files = {"train": RIG / "train" / "train_dataset.csv",
             "validation": RIG / "test" / "test_dataset.csv",
             "final_test": RIG / "test" / "larger_test_dataset.csv"}
    ok, detail = True, []
    for dataset, path in files.items():
        frame = pd.read_csv(path)
        co2 = int((frame["Corrected CO2"].round() == 6).sum())
        pump = int((frame["P-1 Power"].round() == 20).sum())
        row = connection.execute(
            "SELECT SUM(ROUND(co2_flow) = 6), SUM(ROUND(pump_power) = 20) "
            "FROM rig_measurements WHERE dataset = ?", (dataset,)).fetchone()
        ok &= (row == (co2, pump))
        detail.append(f"{dataset}: CO2~6 {co2}, pump~20 {pump}")
    check(ok, "rig: operating-mode counts equal a pandas recount of the CSV files", "; ".join(detail))

    # The validation file really is the start of the final test recording.
    shared = connection.execute(
        "SELECT COUNT(*) FROM rig_measurements v JOIN rig_measurements t "
        "ON t.dataset = 'final_test' AND t.original_sample = v.original_sample "
        "AND t.air_flow = v.air_flow AND t.co2_flow = v.co2_flow AND t.AT0409 = v.AT0409 "
        "WHERE v.dataset = 'validation'").fetchone()[0]
    check(shared == counts["validation"],
          "rig: every validation row is also a final-test row (documented overlap)",
          f"{shared} of {counts['validation']} rows")

    # Sensor list used by the database is the project's canonical list.
    check(len(data_loader.CANONICAL_SENSORS) == 9, "rig: nine sensors in the canonical list")


def cstr_checks(connection: sqlite3.Connection) -> None:
    metadata = json.loads((CSTR / "data" / "metadata.json").read_text())
    frames = {split: pd.read_csv(CSTR / "data" / f"cstr_{split}.csv")
              for split in ("train", "validation")}

    # Dataset card against the course metadata file.
    card = {split: (runs, rows) for split, runs, rows in connection.execute(
        "SELECT split, COUNT(DISTINCT run_id), COUNT(*) FROM cstr_measurements GROUP BY split")}
    documented = {split: (info["runs"], info["rows"])
                  for split, info in metadata["labelled_splits"].items()}
    check(card == documented, "cstr: runs and rows per split equal data/metadata.json", str(card))

    # Operating limits, recomputed with pandas.
    spec = metadata["educational_operating_specifications"]
    ok, detail = True, []
    for split, frame in frames.items():
        hot = 100.0 * (frame["reactor_temperature_C"] >= spec["high_temperature_C"]).mean()
        low = 100.0 * (frame["concentration_B_mol_L"] < spec["off_spec_B_mol_L_below"]).mean()
        row = connection.execute(
            "SELECT 100.0 * AVG(reactor_temperature_C >= 46.0), 100.0 * AVG(concentration_B_mol_L < 0.08) "
            "FROM cstr_measurements WHERE split = ?", (split,)).fetchone()
        ok &= close(row[0], hot, 1e-9) and close(row[1], low, 1e-9)
        detail.append(f"{split}: T high {hot:.2f} %, B low {low:.2f} %")
    check(ok, "cstr: operating-limit shares equal a pandas recount", "; ".join(detail))

    # Control moves, recomputed with pandas (difference inside each run).
    ok, detail = True, []
    for split, frame in frames.items():
        frame = frame.sort_values(["run_id", "time_min"])
        grouped = frame.groupby("run_id")
        frac = grouped["frac_A"].apply(lambda s: int((s.diff().fillna(0) != 0).sum())).mean()
        cool = grouped["coolant_setpoint_C"].apply(lambda s: int((s.diff().fillna(0) != 0).sum())).mean()
        row = connection.execute(
            "WITH stepped AS (SELECT run_id, "
            "frac_A <> LAG(frac_A) OVER w AS a, coolant_setpoint_C <> LAG(coolant_setpoint_C) OVER w AS c "
            "FROM cstr_measurements WHERE split = ? WINDOW w AS (PARTITION BY run_id ORDER BY time_min)), "
            "per_run AS (SELECT SUM(a) a, SUM(c) c FROM stepped GROUP BY run_id) "
            "SELECT AVG(a), AVG(c) FROM per_run", (split,)).fetchone()
        ok &= close(row[0], frac, 1e-9) and close(row[1], cool, 1e-9)
        detail.append(f"{split}: feed {frac:.2f}, coolant {cool:.2f} moves per run")
    check(ok, "cstr: control moves per run equal a pandas recount", "; ".join(detail))

    # Leaderboard: SQL headline score against pandas on the source files, and
    # against the scores printed by the code that produced them.
    board = dict(connection.execute(
        "SELECT model, AVG(nrmse) FROM cstr_model_metrics WHERE horizon_min IN (5, 15, 30) GROUP BY model"))
    rnn_file = pd.read_csv(CSTR / "outputs" / "day3_rnn_vs_persistence_nrmse_e60.csv")
    scored = rnn_file[rnn_file["horizon_min"].isin([5, 15, 30])]
    check(close(board["rnn"], scored["rnn_nrmse"].mean(), 1e-12)
          and close(board["persistence"], scored["persistence_nrmse"].mean(), 1e-12),
          "cstr: SQL headline score of RNN and persistence equals pandas on the CSV",
          f"rnn {board['rnn']:.4f}, persistence {board['persistence']:.4f}")
    check(round(board["rnn"], 4) == 0.1079 and round(board["persistence"], 4) == 0.5673,
          "cstr: RNN 0.1079 and persistence 0.5673, as printed by rnn_model.py")
    recorded = pd.read_csv(CSTR / "outputs" / "team_notebook_recorded_summary.csv").set_index("model")
    ok = all(close(board[model], recorded.loc[model, "overall_nrmse"], 6e-5)
             for model in ("attention", "gru", "blend"))
    check(ok, "cstr: team models equal the overall NRMSE printed in the team notebook",
          ", ".join(f"{m} {board[m]:.4f}" for m in ("attention", "gru", "blend")))
    order = [m for m, _ in sorted(board.items(), key=lambda item: item[1])]
    check(order == ["gru", "blend", "attention", "rnn", "mlp_day2", "persistence"],
          "cstr: leaderboard order", " < ".join(order))


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the SQL layer against Python.")
    parser.add_argument("--update", action="store_true",
                        help="rewrite sql/expected/*.txt from the current output")
    args = parser.parse_args()

    connection = open_database(DATABASE)
    expected_outputs(connection, args.update)
    rig_checks(connection)
    cstr_checks(connection)

    failed = 0
    for ok, label, detail in RESULTS:
        failed += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f": {detail}" if detail else ""))
    print(f"  -> {len(RESULTS) - failed} of {len(RESULTS)} checks passed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
