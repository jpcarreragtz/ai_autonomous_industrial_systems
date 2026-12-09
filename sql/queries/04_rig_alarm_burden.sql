-- 04 · Alarm burden on the final test set
-- Question: outside the known fault windows, what share of samples is in alarm?
-- Concept: JOIN ... USING joins two tables on columns with the same name. In SQLite
--          a comparison is worth 1 (true) or 0 (false), so SUM(alarm) counts the
--          alarmed rows and AVG(alarm) is their share.
-- "Alarm burden" = how much of normal operation the monitor disturbs. The second
-- row repeats the count on the rows that are not also in the validation file
-- (the validation file is the first 2,526 rows of the final test recording).

SELECT 'all rows outside known fault windows' AS scope,
       COUNT(*)                               AS n_rows,
       SUM(a.alarm)                           AS alarmed_rows,
       ROUND(100.0 * AVG(a.alarm), 2)         AS alarm_burden_pct
FROM rig_measurements AS m
JOIN rig_alarms AS a USING (dataset, row_idx)
WHERE m.dataset = 'final_test'
  AND m.weak_anomaly_label = 0

UNION ALL

SELECT 'same, excluding rows shared with validation',
       COUNT(*),
       SUM(a.alarm),
       ROUND(100.0 * AVG(a.alarm), 2)
FROM rig_measurements AS m
JOIN rig_alarms AS a USING (dataset, row_idx)
WHERE m.dataset = 'final_test'
  AND m.weak_anomaly_label = 0
  AND m.original_sample NOT IN (SELECT original_sample
                                FROM rig_measurements
                                WHERE dataset = 'validation');
