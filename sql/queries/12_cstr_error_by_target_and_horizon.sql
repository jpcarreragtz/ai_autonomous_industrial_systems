-- 12 · Where is each model weak: product B or temperature, short or long horizon?
-- Question: for every model, what is the NRMSE of each target at each horizon,
--           side by side?
-- Concept: a pivot (cross-tab). MAX(CASE WHEN ... THEN nrmse END) picks, inside each
--          group, the one value that meets the condition and turns rows into columns.

SELECT model,
       target,
       ROUND(MAX(CASE WHEN horizon_min = 1  THEN nrmse END), 4) AS nrmse_1_min,
       ROUND(MAX(CASE WHEN horizon_min = 5  THEN nrmse END), 4) AS nrmse_5_min,
       ROUND(MAX(CASE WHEN horizon_min = 15 THEN nrmse END), 4) AS nrmse_15_min,
       ROUND(MAX(CASE WHEN horizon_min = 30 THEN nrmse END), 4) AS nrmse_30_min
FROM cstr_model_metrics
GROUP BY model, target
ORDER BY target, nrmse_30_min;
