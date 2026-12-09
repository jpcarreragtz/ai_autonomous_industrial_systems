-- 10 · How often do the operators move the controls?
-- Question: per split, how many times per run do the feed fraction and the coolant
--           setpoint change, and how many minutes pass between changes on average?
-- Concept: LAG(x) OVER (PARTITION BY run_id ORDER BY time_min) is the value of x in
--          the previous minute OF THE SAME RUN. PARTITION BY is what stops the last
--          minute of one run being compared with the first minute of the next — the
--          same rule the forecasting windows follow.

WITH stepped AS (
    SELECT split,
           run_id,
           time_min,
           frac_A             <> LAG(frac_A)             OVER run_window AS frac_A_moved,
           coolant_setpoint_C <> LAG(coolant_setpoint_C) OVER run_window AS coolant_moved
    FROM cstr_measurements
    WINDOW run_window AS (PARTITION BY run_id ORDER BY time_min)
),
per_run AS (
    SELECT split,
           run_id,
           SUM(frac_A_moved)  AS frac_A_moves,
           SUM(coolant_moved) AS coolant_moves,
           COUNT(*)           AS minutes
    FROM stepped
    GROUP BY split, run_id
)
SELECT split,
       ROUND(AVG(frac_A_moves), 2)                 AS frac_A_moves_per_run,
       ROUND(AVG(coolant_moves), 2)                AS coolant_moves_per_run,
       MIN(frac_A_moves + coolant_moves)           AS fewest_moves_in_a_run,
       MAX(frac_A_moves + coolant_moves)           AS most_moves_in_a_run,
       ROUND(AVG(1.0 * minutes / (frac_A_moves + coolant_moves + 1)), 1) AS avg_minutes_between_moves
FROM per_run
GROUP BY split
ORDER BY split;
