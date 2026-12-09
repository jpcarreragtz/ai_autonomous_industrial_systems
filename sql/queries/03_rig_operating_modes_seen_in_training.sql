-- 03 · Operating modes the training data barely saw
-- Question: in what share of each dataset is the CO2 flow near 6, and in what share
--           is the pump power near 20?
-- Concept: conditional aggregation. SUM(condition) counts the rows where the
--          condition holds, because a comparison is worth 1 or 0. Unlike a WHERE
--          filter, it still returns a row (with a zero) for a dataset where the
--          condition never holds — and that zero is the finding here.
-- Why it matters: alarm limits taken from the training data failed in this project
--          because validation and test contain valid settings that training barely
--          has (CO2 flow near 6) or never has (pump power near 20).

SELECT dataset,
       COUNT(*)                                             AS n_rows,
       SUM(ROUND(co2_flow) = 6)                             AS rows_co2_near_6,
       ROUND(100.0 * AVG(ROUND(co2_flow) = 6), 2)           AS pct_co2_near_6,
       SUM(ROUND(pump_power) = 20)                          AS rows_pump_near_20,
       ROUND(100.0 * AVG(ROUND(pump_power) = 20), 2)        AS pct_pump_near_20
FROM rig_measurements
GROUP BY dataset
ORDER BY CASE dataset WHEN 'train' THEN 1 WHEN 'validation' THEN 2 ELSE 3 END;
