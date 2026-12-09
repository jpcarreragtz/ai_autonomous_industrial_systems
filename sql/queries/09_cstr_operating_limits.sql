-- 09 · How often does the reactor break its two operating limits?
-- Question: in what share of minutes is the reactor too hot (T >= 46 degC) or the
--           product off-spec (B < 0.08 mol/L), and in how many runs does it happen?
-- Concept: conditional counting. A comparison is 1 or 0, so AVG(condition) is the
--          share of rows where it holds. COUNT(DISTINCT CASE ...) counts the runs
--          with at least one such minute (CASE returns NULL otherwise, and COUNT
--          ignores NULL).
-- These two limits are the "educational operating specifications" of the project.

SELECT split,
       ROUND(100.0 * AVG(reactor_temperature_C >= 46.0), 2)                          AS pct_minutes_T_high,
       COUNT(DISTINCT CASE WHEN reactor_temperature_C >= 46.0 THEN run_id END)       AS runs_with_T_high,
       ROUND(100.0 * AVG(concentration_B_mol_L < 0.08), 2)                           AS pct_minutes_B_low,
       COUNT(DISTINCT CASE WHEN concentration_B_mol_L < 0.08 THEN run_id END)        AS runs_with_B_low,
       COUNT(DISTINCT run_id)                                                        AS runs
FROM cstr_measurements
GROUP BY split
ORDER BY split;
