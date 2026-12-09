-- 11 · Model leaderboard for Reactor R-201
-- Question: what is the headline validation score of every model, and how much
--           better is it than "nothing changes" (persistence)?
-- Concept: an aggregate inside a CTE, then a scalar subquery to compare every row
--          with one reference row.
-- Headline score = mean NRMSE over both targets at 5, 15 and 30 minutes (the 1-minute
-- horizon is reported but not scored). Skill = 1 - model score / persistence score:
-- 0 = no better than persistence, 1 = perfect.

WITH headline AS (
    SELECT model,
           author,
           AVG(nrmse)                                                    AS overall_nrmse,
           MAX(CASE WHEN horizon_min = 30 AND target = 'B' THEN nrmse END) AS b30_nrmse
    FROM cstr_model_metrics
    WHERE horizon_min IN (5, 15, 30)
    GROUP BY model, author
)
SELECT model,
       author,
       ROUND(overall_nrmse, 4)                                           AS overall_nrmse,
       ROUND(b30_nrmse, 4)                                               AS b30_nrmse,
       ROUND(1 - overall_nrmse / (SELECT overall_nrmse
                                  FROM headline
                                  WHERE model = 'persistence'), 3)       AS skill_vs_persistence
FROM headline
ORDER BY overall_nrmse;
