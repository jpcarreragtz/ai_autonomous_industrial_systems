-- 05 · Alarm events on the final test set, matched to the known faults
-- Question: which alarm events does the monitor raise, and which known fault (if
--           any) does each one overlap?
-- Concept: LEFT JOIN keeps every row of the left table even when nothing matches on
--          the right; the unmatched columns come back as NULL, and COALESCE replaces
--          NULL with a default. Two ranges overlap when each one starts before the
--          other ends.
-- The events themselves come from the view rig_alarm_events (sql/schema.sql):
-- unbroken alarm runs of at least 10 rows, then runs at most 2 quiet rows apart merged.

SELECT e.event_no,
       e.start_row,
       e.end_row,
       e.span_rows,
       e.merged_runs,
       COALESCE(w.fault_label, 'extra event') AS matches
FROM rig_alarm_events AS e
LEFT JOIN rig_fault_windows AS w
       ON w.dataset = e.dataset
      AND e.start_row <= w.end_row
      AND e.end_row   >= w.start_row
WHERE e.dataset = 'final_test'
ORDER BY e.start_row;
