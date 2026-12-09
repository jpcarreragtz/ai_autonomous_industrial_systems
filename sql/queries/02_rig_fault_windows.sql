-- 02 · Known fault windows as row ranges
-- Question: between which rows does each labelled fault run?
-- Concept: "gaps and islands". Inside an unbroken block of rows, row_idx grows by 1
--          and so does ROW_NUMBER(); their difference stays constant. Grouping by
--          that difference gives one group per block. The view rig_fault_windows
--          (sql/schema.sql) does exactly this; here it is only read.

SELECT dataset, fault_label, start_row, end_row, n_rows
FROM rig_fault_windows
ORDER BY CASE dataset WHEN 'validation' THEN 1 ELSE 2 END, start_row;
