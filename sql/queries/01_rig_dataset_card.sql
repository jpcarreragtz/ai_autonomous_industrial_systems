-- 01 · Dataset card of the CO2 rig
-- Question: how many samples does each dataset have, and how many carry each fault label?
-- Concept: GROUP BY folds many rows into one row per group; COUNT(*) counts the rows
--          of each group. Two columns in GROUP BY = one row per combination.

SELECT dataset,
       fault_label,
       COUNT(*)                 AS n_rows,
       MIN(original_sample)     AS first_sample,
       MAX(original_sample)     AS last_sample
FROM rig_measurements
GROUP BY dataset, fault_label
ORDER BY CASE dataset WHEN 'train' THEN 1 WHEN 'validation' THEN 2 ELSE 3 END,
         n_rows DESC;
