# Original development history

This repository was assembled in December 2026 from the working folders of
the summer school. Two of those folders were local git repositories that had
never been pushed anywhere. Their commit logs are copied here as a record of
when the work was actually done. Times are UK local time.

## Project 01 — Reactor R-201 forecasting (my RNN candidate)

Working folder: a copy of the course's starter repository
(`supervised-learning-project-summer-schoo-`, commit `40d744f`, 27 July 2026).
My changes on top of it: `rnn_model.py` (new, 674 lines), the candidate cell
of the Day-3 notebook, and one row of the model-comparison table.

| Commit | Date and time | Message |
|---|---|---|
| `b95d96b` | 2026-07-28 12:27 | Baseline: course workspace before Day-3 RNN candidate |
| `dc34554` | 2026-07-28 14:13 | working RNN candidate, reproduced locally |
| `60527eb` | 2026-07-28 14:33 | RNN converged at 60 epochs, headline 0.1079 |
| `3eb40b2` | 2026-07-28 14:53 | add RNN row to model comparison table |
| `63b31e8` | 2026-07-28 14:57 | add RNN row to model comparison table (CSV) |

The first commit contains the whole course workspace, datasets included,
which is why that history is not imported into this repository.

## Project 02 — CO₂ rig anomaly monitor

Working folder: `time_series/` (my code and outputs only; the datasets were
excluded by its `.gitignore`). Every commit was co-authored with Claude Code.

| Commit | Date and time | Message |
|---|---|---|
| `7427e6f` | 2026-08-04 15:46 | Add project scaffolding: gitignore and pinned requirements |
| `3c2f57d` | 2026-08-04 15:46 | Add run_monitor.py: PCA T2/Q + autoencoder anomaly monitor |
| `8df1a69` | 2026-08-04 15:46 | Add generated outputs: figures and summary (0 deviations from expected) |
| `7f6493e` | 2026-08-06 14:18 | Refactor into src/ package with monitor classes (behavior unchanged) |
| `e05bda1` | 2026-08-06 14:20 | Harden data handling: recursive CSV search, derived+asserted schema |
| `8c35742` | 2026-08-06 14:24 | Gap-tolerant event grouping: persistence filter, then merge over <=2-row gaps |
| `88e8597` | 2026-08-06 14:26 | Add threshold-strategy comparison study (analytical vs train vs validation) |
| `2a7c9a8` | 2026-08-06 14:28 | AE reporting: representative seed = median threshold (seed 1) |
| `05fbd8f` | 2026-08-06 14:30 | Add results_summary.json (4-sig-fig machine export) and README |
| `218c845` | 2026-08-06 14:32 | Add latent-distance T2-analogue study: negative result, documented |

The files of that last commit are in `02_co2_rig_anomaly_detection/`
unchanged (`run_monitor.py`, `src/`, `requirements.txt`, `outputs/`).

## Project 03 — OptiML hackathon

No git history. The submitted `my_algorithm.py` and the notebook are dated
3 August 2026.

## Added in December 2026

Everything else was written when this repository was assembled: the README
files, the course notes, `setup_course_files.py`, the two walkthrough
notebooks, `gru_seq2seq.py` and `extract_recorded_metrics.py` (project 01),
`run_comparison.py` and the GAMS extension (project 03), the SQL layer, and
`verify_repo.py`.
