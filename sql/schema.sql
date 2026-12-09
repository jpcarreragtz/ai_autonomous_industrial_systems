-- schema.sql — the SQLite database of this repository: sql/imperial_summer_school.db
--
-- The database is built by sql/build_db.py from the course CSV files (fetched by
-- setup_course_files.py) and from the result files of the two projects. It is not
-- versioned: it can always be rebuilt. This file IS versioned.
--
-- Every table is STRICT (SQLite 3.37 or newer): a REAL column accepts only
-- numbers, so text typed into a numeric column is rejected instead of stored.
--
-- Naming: tables that start with cstr_ belong to project 01 (Reactor R-201),
-- tables that start with rig_ belong to project 02 (CO2 absorption rig).

-- ============================================================================
-- PROJECT 01 — Reactor R-201 (continuous stirred-tank reactor, CSTR)
-- ============================================================================

-- One row per minute of one experiment ("run"). 50 runs of 720 minutes each.
CREATE TABLE IF NOT EXISTS cstr_measurements (
    split                  TEXT    NOT NULL CHECK (split IN ('train', 'validation')),
    run_id                 TEXT    NOT NULL,   -- experiment identifier, e.g. train_000
    time_min               INTEGER NOT NULL,   -- minutes since the start of the run
    frac_A                 REAL    NOT NULL,   -- planned fraction of reactant A in the feed (control)
    coolant_setpoint_C     REAL    NOT NULL,   -- planned coolant temperature, degC (control)
    concentration_A_mol_L  REAL    NOT NULL,   -- measured reactant A, mol/L
    concentration_B_mol_L  REAL    NOT NULL,   -- measured product B, mol/L   (forecast target)
    reactor_temperature_C  REAL    NOT NULL,   -- measured reactor temperature, degC (forecast target)
    jacket_temperature_C   REAL    NOT NULL,   -- measured jacket temperature, degC
    PRIMARY KEY (run_id, time_min)
) STRICT;

-- Validation error of each forecasting model, one row per model, forecast
-- horizon and target. NRMSE = root-mean-square error divided by the standard
-- deviation of the target in the training data (0 = perfect; 1 = no better
-- than always predicting the average).
CREATE TABLE IF NOT EXISTS cstr_model_metrics (
    model        TEXT    NOT NULL,   -- persistence, mlp_day2, rnn, attention, gru, blend
    author       TEXT    NOT NULL,   -- who built it: course baseline, JP, or team
    horizon_min  INTEGER NOT NULL CHECK (horizon_min IN (1, 5, 15, 30)),
    target       TEXT    NOT NULL CHECK (target IN ('B', 'T')),   -- B = product concentration, T = temperature
    nrmse        REAL    NOT NULL CHECK (nrmse >= 0),
    source_file  TEXT    NOT NULL,   -- file in this repository the number was read from
    PRIMARY KEY (model, horizon_min, target)
) STRICT;

-- ============================================================================
-- PROJECT 02 — CO2 absorption rig
-- ============================================================================

-- One row per sample of the nine sensors. row_idx is the 0-based position of
-- the sample inside its dataset after sorting by original_sample; it is the
-- "row" used everywhere in the project (fault windows, alarm events).
CREATE TABLE IF NOT EXISTS rig_measurements (
    dataset             TEXT    NOT NULL CHECK (dataset IN ('train', 'validation', 'final_test')),
    row_idx             INTEGER NOT NULL,
    original_sample     INTEGER NOT NULL,   -- sample number in the raw recording
    weak_anomaly_label  INTEGER NOT NULL CHECK (weak_anomaly_label IN (0, 1)),
                                            -- 1 = inside a known fault window (scoring only, never a model input)
    fault_label         TEXT    NOT NULL,   -- name of the known fault, or a "normal" label
    air_flow            REAL    NOT NULL,   -- CSV column 'Corrected  air volume' (gas feed)
    co2_flow            REAL    NOT NULL,   -- CSV column 'Corrected CO2'         (gas feed)
    PT0105              REAL    NOT NULL,   -- pressure
    TIC0211             REAL    NOT NULL,   -- temperature
    TT0113              REAL    NOT NULL,   -- temperature (heater side)
    LIC0129             REAL    NOT NULL,   -- liquid level, %
    AIC0413             REAL    NOT NULL,   -- inlet pH
    AT0409              REAL    NOT NULL,   -- outlet pH
    pump_power          REAL    NOT NULL,   -- CSV column 'P-1 Power' (pump P-1)
    PRIMARY KEY (dataset, row_idx)
) STRICT;

-- The two monitoring statistics of the PCA model for every sample, computed by
-- the project code (02_co2_rig_anomaly_detection/src/pca_model.py).
--   t2: Hotelling T-squared = how far the sample is from the centre of normal
--       operation, measured inside the PCA model.
--   q:  squared prediction error = how badly the sample breaks the relationships
--       between sensors that the PCA model learned.
CREATE TABLE IF NOT EXISTS rig_pca_scores (
    dataset  TEXT    NOT NULL,
    row_idx  INTEGER NOT NULL,
    t2       REAL    NOT NULL CHECK (t2 >= 0),
    q        REAL    NOT NULL CHECK (q >= 0),
    PRIMARY KEY (dataset, row_idx),
    FOREIGN KEY (dataset, row_idx) REFERENCES rig_measurements (dataset, row_idx)
) STRICT;

-- Settings of the monitor (one row per name): alarm limits and event rules.
CREATE TABLE IF NOT EXISTS rig_settings (
    name   TEXT PRIMARY KEY,   -- t2_limit, q_limit, persistence_rows, gap_tolerance_rows
    value  REAL NOT NULL
) STRICT;

-- ---------------------------------------------------------------------------
-- Views. A view is a saved query with a name. It stores no data: every time
-- it is used, its SELECT runs again on the tables, so it is always up to date.
-- ---------------------------------------------------------------------------

-- Row-level alarm: 1 when either statistic is above its limit.
DROP VIEW IF EXISTS rig_alarms;
CREATE VIEW rig_alarms AS
SELECT s.dataset,
       s.row_idx,
       s.t2,
       s.q,
       (s.t2 > (SELECT value FROM rig_settings WHERE name = 't2_limit')) AS t2_alarm,
       (s.q  > (SELECT value FROM rig_settings WHERE name = 'q_limit'))  AS q_alarm,
       (s.t2 > (SELECT value FROM rig_settings WHERE name = 't2_limit')
        OR s.q > (SELECT value FROM rig_settings WHERE name = 'q_limit')) AS alarm
FROM rig_pca_scores AS s;

-- Known fault windows as row ranges: consecutive rows with the same fault
-- label form one window ("gaps and islands": row_idx minus a running count
-- is constant inside an unbroken block of rows).
DROP VIEW IF EXISTS rig_fault_windows;
CREATE VIEW rig_fault_windows AS
SELECT dataset,
       fault_label,
       MIN(row_idx)                    AS start_row,
       MAX(row_idx)                    AS end_row,
       COUNT(*)                        AS n_rows
FROM (
    SELECT dataset, fault_label, row_idx,
           row_idx - ROW_NUMBER() OVER (PARTITION BY dataset, fault_label ORDER BY row_idx) AS block
    FROM rig_measurements
    WHERE weak_anomaly_label = 1
)
GROUP BY dataset, fault_label, block;

-- Alarm events, built with the two rules of the project, in this order:
--   1. persistence: keep only unbroken alarm runs of at least persistence_rows rows;
--   2. gap tolerance: merge kept runs separated by at most gap_tolerance_rows quiet rows.
DROP VIEW IF EXISTS rig_alarm_events;
CREATE VIEW rig_alarm_events AS
WITH runs AS (                       -- unbroken runs of alarmed rows
    SELECT dataset,
           MIN(row_idx) AS start_row,
           MAX(row_idx) AS end_row,
           COUNT(*)     AS n_rows
    FROM (
        SELECT dataset, row_idx,
               row_idx - ROW_NUMBER() OVER (PARTITION BY dataset ORDER BY row_idx) AS block
        FROM rig_alarms
        WHERE alarm
    )
    GROUP BY dataset, block
),
kept AS (                            -- rule 1: persistence
    SELECT * FROM runs
    WHERE n_rows >= (SELECT value FROM rig_settings WHERE name = 'persistence_rows')
),
marked AS (                          -- rule 2: does this run start a new event?
    SELECT *,
           CASE
               WHEN start_row - LAG(end_row) OVER (PARTITION BY dataset ORDER BY start_row) - 1
                    <= (SELECT value FROM rig_settings WHERE name = 'gap_tolerance_rows')
               THEN 0 ELSE 1
           END AS starts_new_event
    FROM kept
),
numbered AS (                        -- running total = event number
    SELECT *,
           SUM(starts_new_event) OVER (PARTITION BY dataset ORDER BY start_row) AS event_no
    FROM marked
)
SELECT dataset,
       event_no,
       MIN(start_row)                     AS start_row,
       MAX(end_row)                       AS end_row,
       MAX(end_row) - MIN(start_row) + 1  AS span_rows,
       COUNT(*)                           AS merged_runs
FROM numbered
GROUP BY dataset, event_no;
