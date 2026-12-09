-- 08 · Dataset card of Reactor R-201
-- Question: how many runs and rows does each split have, and how long is a run?
-- Concept: COUNT(DISTINCT x) counts different values, not rows. Dividing two counts
--          gives rows per run; 1.0 * forces a decimal division.

SELECT split,
       COUNT(DISTINCT run_id)                       AS runs,
       COUNT(*)                                     AS n_rows,
       1.0 * COUNT(*) / COUNT(DISTINCT run_id)      AS minutes_per_run,
       ROUND(MIN(concentration_B_mol_L), 4)         AS min_B_mol_L,
       ROUND(MAX(concentration_B_mol_L), 4)         AS max_B_mol_L,
       ROUND(MIN(reactor_temperature_C), 2)         AS min_T_C,
       ROUND(MAX(reactor_temperature_C), 2)         AS max_T_C
FROM cstr_measurements
GROUP BY split
ORDER BY split;
