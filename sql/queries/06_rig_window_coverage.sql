-- 06 · Was each known fault detected, and how much of it was flagged?
-- Question: for every known fault window of the final test set, is there an alarm
--           event that overlaps it, and what share of its samples is in alarm?
-- Concept: a correlated subquery. The SELECT inside EXISTS( ) runs once per fault
--          window and can use that window's columns (w.start_row, w.end_row).

SELECT w.fault_label,
       w.start_row,
       w.end_row,
       EXISTS (SELECT 1
               FROM rig_alarm_events AS e
               WHERE e.dataset = w.dataset
                 AND e.start_row <= w.end_row
                 AND e.end_row   >= w.start_row)          AS detected,
       ROUND(100.0 * (SELECT AVG(a.alarm)
                      FROM rig_alarms AS a
                      WHERE a.dataset = w.dataset
                        AND a.row_idx BETWEEN w.start_row AND w.end_row), 1) AS pct_of_window_flagged
FROM rig_fault_windows AS w
WHERE w.dataset = 'final_test'
ORDER BY w.start_row;
