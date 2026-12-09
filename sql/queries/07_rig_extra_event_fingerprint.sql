-- 07 · What was different during the extra (unlabelled) alarm event?
-- Question: during the alarm event that matches no known fault, how far was each
--           sensor from its training average, measured in training standard deviations?
-- Concept: a CTE (WITH name AS ...) names an intermediate result so the main query
--          reads top to bottom. SQLite has no standard-deviation function, so the
--          sample standard deviation is built from sums:
--              variance = (SUM(x*x) - SUM(x)*SUM(x)/n) / (n - 1)
-- Only the two sensors that stood out in the project are shown, plus the peak of
-- each monitoring statistic.

WITH extra AS (                      -- the event that overlaps no fault window
    SELECT e.start_row, e.end_row
    FROM rig_alarm_events AS e
    WHERE e.dataset = 'final_test'
      AND NOT EXISTS (SELECT 1 FROM rig_fault_windows AS w
                      WHERE w.dataset = e.dataset
                        AND e.start_row <= w.end_row
                        AND e.end_row   >= w.start_row)
),
training AS (                        -- training mean and standard deviation
    SELECT AVG(TT0113)  AS tt_mean,
           SQRT((SUM(TT0113 * TT0113) - SUM(TT0113) * SUM(TT0113) / COUNT(*)) / (COUNT(*) - 1))   AS tt_sd,
           AVG(LIC0129) AS lic_mean,
           SQRT((SUM(LIC0129 * LIC0129) - SUM(LIC0129) * SUM(LIC0129) / COUNT(*)) / (COUNT(*) - 1)) AS lic_sd
    FROM rig_measurements
    WHERE dataset = 'train'
)
SELECT x.start_row,
       x.end_row,
       ROUND(MAX(m.TT0113), 1)                                   AS max_TT0113,
       ROUND(MAX(m.LIC0129), 1)                                  AS max_LIC0129_pct,
       ROUND(AVG(ABS(m.TT0113  - t.tt_mean)  / t.tt_sd), 1)      AS mean_abs_z_TT0113,
       ROUND(AVG(ABS(m.LIC0129 - t.lic_mean) / t.lic_sd), 1)     AS mean_abs_z_LIC0129,
       ROUND(MAX(s.t2), 1)                                       AS max_T2,
       ROUND(MAX(s.q), 1)                                        AS max_Q
FROM extra AS x
JOIN rig_measurements AS m
  ON m.dataset = 'final_test' AND m.row_idx BETWEEN x.start_row AND x.end_row
JOIN rig_pca_scores AS s USING (dataset, row_idx)
CROSS JOIN training AS t
GROUP BY x.start_row, x.end_row;
