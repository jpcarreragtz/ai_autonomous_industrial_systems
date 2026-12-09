# SQL layer — the two projects as a database

The data and results of projects 01 and 02, loaded into one SQLite database,
with twelve numbered queries. Each query answers one question about a project
and practises one SQL idea.

**Why it is here.** Plant data normally lives in databases, not in CSV
files, so the questions asked in Python in the two projects are asked again
in SQL. Every answer is then compared with the Python answer
(`verify_sql.py`), so the SQL is not just written, it is checked.

SQLite is a database stored in one ordinary file. It needs no server and
comes with Python.

## Run it

```bash
# from the repository root
python setup_course_files.py        # once: fetches the course CSV files
python sql/build_db.py              # builds sql/imperial_summer_school.db (a few seconds)

python sql/run_query.py             # lists the queries
python sql/run_query.py 05          # runs query 05
python sql/run_query.py 05 --show-sql
python sql/run_query.py -c "SELECT * FROM rig_settings"

python sql/verify_sql.py            # 30 checks against Python; exit code 0 = all pass
```

The database file is rebuilt from the CSV and result files and is not
versioned. The saved output of every query is in [`expected/`](expected/),
so the answers can be read on GitHub without running anything.

## Tables

Units and details are in [`schema.sql`](schema.sql).

| Table | One row is | Rows |
|---|---|---|
| `cstr_measurements` | one minute of one reactor run | 36,000 |
| `cstr_model_metrics` | the validation NRMSE of one model at one horizon for one target | 48 |
| `rig_measurements` | one sample of the nine rig sensors | 37,115 |
| `rig_pca_scores` | T² and Q of one rig sample, from the project's PCA monitor | 37,115 |
| `rig_settings` | one setting of the monitor (alarm limits, event rules) | 4 |

Three **views** (saved queries that behave like tables) hold the logic that
several queries share:

| View | What it gives |
|---|---|
| `rig_alarms` | for every sample, whether T², Q or either is above its limit |
| `rig_fault_windows` | the known faults as row ranges |
| `rig_alarm_events` | the alarm events: runs of at least 10 alarmed rows, joined when at most 2 quiet rows apart |

`rig_alarm_events` is the SQL version of
[`src/events.py`](../02_co2_rig_anomaly_detection/src/events.py). Finding
unbroken runs in a sequence is a classic SQL problem called "gaps and
islands"; the comments in `schema.sql` explain the trick.

## The queries

| # | Question | SQL idea | Answer |
|---|---|---|---|
| [01](queries/01_rig_dataset_card.sql) | How many rig samples per dataset and fault label? | `GROUP BY`, `COUNT` | [output](expected/01_rig_dataset_card.txt) |
| [02](queries/02_rig_fault_windows.sql) | Between which rows does each known fault run? | gaps and islands, `ROW_NUMBER` | 706–855, 5094–5468, 10897–11446, 13323–13922 |
| [03](queries/03_rig_operating_modes_seen_in_training.sql) | Which operating modes did the training data barely see? | conditional aggregation | CO₂ flow near 6: 1.95 % of training; pump power near 20: 0 rows |
| [04](queries/04_rig_alarm_burden.sql) | What share of normal samples is in alarm? | `JOIN … USING`, `AVG` of a condition | 0.95 % (also 0.95 % without the rows shared with validation) |
| [05](queries/05_rig_alarm_events.sql) | Which alarm events are raised, and which fault does each match? | `LEFT JOIN`, range overlap, `COALESCE` | 5 events: 4 match faults, 1 extra |
| [06](queries/06_rig_window_coverage.sql) | Was each fault detected, and how much of it was flagged? | correlated subquery, `EXISTS` | 4 of 4; 69.3 / 97.9 / 100 / 98.2 % |
| [07](queries/07_rig_extra_event_fingerprint.sql) | What was different during the extra event? | CTE, standard deviation from sums | heater 147, level 100 %, T² 43.4, Q 1.1 |
| [08](queries/08_cstr_dataset_card.sql) | How many runs and rows per split? | `COUNT(DISTINCT …)` | 40 runs / 28,800 rows; 10 runs / 7,200 rows |
| [09](queries/09_cstr_operating_limits.sql) | How often does the reactor break its limits? | conditional counting | validation: too hot 4.86 % of minutes, off-spec 7.35 % |
| [10](queries/10_cstr_control_moves.sql) | How often are the controls moved? | `LAG` with `PARTITION BY` | about 23 moves per run, one every 30 minutes |
| [11](queries/11_cstr_model_leaderboard.sql) | What is each model's headline score and skill? | CTE, scalar subquery | [output](expected/11_cstr_model_leaderboard.txt) |
| [12](queries/12_cstr_error_by_target_and_horizon.sql) | Where is each model weak? | pivot with `MAX(CASE …)` | [output](expected/12_cstr_error_by_target_and_horizon.txt) |

Query 11, as an example of the output:

```text
model        author           overall_nrmse  b30_nrmse  skill_vs_persistence
-----------  ---------------  -------------  ---------  --------------------
gru          team                    0.0911     0.1499                 0.839
blend        team                    0.0922      0.151                 0.837
attention    team                    0.0959      0.154                 0.831
rnn          JP                      0.1079     0.2062                  0.81
mlp_day2     course baseline          0.154     0.2009                 0.729
persistence  course baseline         0.5673     0.8188                     0
```

## What `verify_sql.py` checks

* **12 checks**: each query's output equals its saved copy in `expected/`.
* **18 checks**: the numbers behind the queries are recomputed another way
  and compared. Examples:
  * the alarm events from the SQL view equal the events from the Python
    function `group_events()` on the training, validation and test sets, and
    equal the events stored in the project's `results_summary.json`;
  * the alarm burden and the coverage of each fault equal the project's
    stored values;
  * runs, rows, limit violations and control moves of the reactor data equal
    a pandas recount of the CSV files;
  * the leaderboard scores equal the numbers printed by the code that
    produced them (0.1079 for the RNN, 0.0911 for the GRU).

## Pitfalls met while writing the queries

* A window function is computed *after* `HAVING`. The first version of
  query 03 filtered the groups first and then asked for each group's share
  of its dataset, and every share came out as 100 %. The fix was to count
  with a condition inside `SUM` instead of filtering.
* `ORDER BY` on a `UNION ALL` accepts only output columns, not expressions;
  wrap the union in a subquery to sort by an expression.
* The order of the two event rules matters, in SQL exactly as in Python:
  filter by persistence first, then merge across gaps.
