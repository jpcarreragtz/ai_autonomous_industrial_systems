> **About this file.** This is the specification produced at the end of the
> prototyping session of 4 August 2026 and used as the prompt for the AI coding
> assistant that wrote the code in this folder. It is kept unchanged below as a record of the method
> and of the results the code had to reproduce. One thing changed afterwards: the
> event rule gained a gap tolerance (alarm runs at most 2 quiet rows apart are
> joined), so the final monitor reports **1** extra event, not the 2 listed under
> "Expected results" (the second one, rows 10863–10875, merged into the second
> low-air fault).

# Prompt for Claude Code

Copy everything below the line into Claude Code, run from the folder containing the three CSV files.

---

I'm building an unsupervised anomaly detection monitor for a lab CO2 absorption rig (summer school group project). I have already prototyped the full pipeline and verified the results; your job is to implement it as a clean, reproducible script in this repo. Please follow this specification exactly and verify against the expected results at the end.

## Data files (in this folder)

- `train_dataset.csv` — 19,082 rows, normal operation only. Fit everything here.
- `test_dataset.csv` — 2,526 rows, validation set: normal context + one known "pH disturbance" fault (150 rows). Used ONLY to choose alarm thresholds.
- `larger_test_dataset.csv` — 15,507 rows, final test set. Touch only for final evaluation.

Each file has 5 metadata columns (`original_sample`, `dataset_split`, `source_dataset`, `weak_anomaly_label`, `fault_label`) and 9 sensor columns. Use exactly this sensor list (NOTE: 'Corrected  air volume' contains a DOUBLE space — copy it verbatim):

```python
sensors = ['Corrected  air volume','Corrected CO2','PT0105','TIC0211','TT0113',
           'LIC0129','AIC0413','AT0409','P-1 Power']
```

`fault_label` values in the final test set: `not_in_known_fault_window`, `pH disturbance`, `low air + high CO2`, `high air`. Known fault windows by 0-based row index in `larger_test_dataset.csv`: pH disturbance (706–855), low air + high CO2 (5094–5468 and 10897–11446), high air (13323–13922).

## Hard rules (data leakage)

1. Standardisation mean/std, PCA, and autoencoder are fitted on `train_dataset.csv` ONLY.
2. Alarm thresholds are chosen on `test_dataset.csv` (validation) ONLY.
3. `larger_test_dataset.csv` is used once, at the end, for evaluation. Never fit or tune on it.
4. The label columns are never inputs to any model — they are only for scoring results.

## Pipeline specification

**Step 1 — Standardise.** Compute mean and std (ddof=1) per sensor from training data. Scale all three datasets with these frozen training statistics.

**Step 2 — PCA (required method).** On standardised training data: covariance matrix S = X'X/(n-1), eigendecomposition, sort eigenvalues descending. Use q = 5 components (~87.4% cumulative variance). For any sample: scores t = x_scaled @ Vq; Hotelling T2 = sum_j t_j^2 / lambda_j for j=1..q; residual e = x_scaled - Vq @ t; Q = ||e||^2.

**Step 3 — Thresholds from validation.** Compute T2 and Q on the validation set. Thresholds = 99.5th percentile of the validation samples where `fault_label != 'pH disturbance'`, separately for T2 and Q. (Rationale, documented in comments: training-percentile thresholds fail here because the validation/test runs include operating conditions underrepresented in training — CO2 flow at 6 is only ~2% of training rows, and pump setpoint 20 never appears in training — so the Q baseline shifts up. This is a training-coverage limitation, not a fault.)

**Step 4 — Alarming and events.** A sample is in alarm if T2 > T2lim OR Q > Qlim. Group alarms into events = runs of >= 10 consecutive alarmed rows (persistence rule). Evaluate on the final test set: event recall over the four known windows (an event counts as detected if any alarm event overlaps its row range), number of extra (non-overlapping) alarm events, and alarm burden = % of samples in alarm among rows with `weak_anomaly_label == 0`.

**Step 5 — Contribution plots.** For each detected event, average e_j^2 over the event rows, normalise to % shares, and bar-plot per sensor. These explain which variables caused each alarm.

**Step 6 — Autoencoder comparison (optional method).** sklearn `MLPRegressor(hidden_layer_sizes=(6,2,6), activation='tanh', solver='adam', max_iter=400, early_stopping=True, validation_fraction=0.1, n_iter_no_change=15)`, fitted as X→X on standardised training data. Anomaly score = mean squared reconstruction error per sample. Threshold = 99.5th percentile of validation-normal scores. Same persistence/event logic. Run seeds 0, 1, 2 and report all three. Also plot the 2-neuron bottleneck activations (manual forward pass through coefs_/intercepts_ with tanh) for train + test fault samples.

## Outputs

Create a single `run_monitor.py` (or a small package) plus an `outputs/` folder with:
1. Time-series plots of the 9 sensors for train and test (test with fault windows shaded).
2. Scree plot and PC1–PC2 score scatter (train cloud + test fault points).
3. T2 and Q monitoring charts on validation and on final test (log y-scale, thresholds and fault windows marked).
4. Contribution bar plots per detected event (PCA and autoencoder).
5. Autoencoder monitoring chart and latent-space scatter.
6. A printed summary table: event recall, extra events, alarm burden — PCA vs autoencoder.

## Expected results (verify — flag any deviation)

- PCA eigenvalue spectrum: lambda1 ≈ 3.02, lambda2 ≈ 1.82; PC1 ≈ 33.5%, cumulative 5 PCs ≈ 87.4%.
- PCA thresholds ≈ T2lim 39, Qlim 38 (99.5th pct validation-normal).
- PCA on final test: 4/4 known events detected (pH: ~69% of window samples flagged; the other three: 98–100%); exactly 2 extra events — rows ~9887–9930 (an unlabelled TT0113 heater excursion to ~147 with level rising to 100%, flagged by T2 only, Q stays ~1) and rows ~10863–10875 (early onset of the second low-air fault, before its labelled window); alarm burden ~1.0% outside known windows.
- PCA contributions: pH event → pH outlet ~56% + pH inlet ~27%; both low-air events → air flow ~57%, pressure ~14%; high air → air flow ~57%.
- Autoencoder (all 3 seeds): 4/4 events, 0 extra events, burden 0.4–0.6%; thresholds vary by seed (~7.6–10.5); contributions sharper (pH outlet ~96%, air flow ~87–98%); it stays SILENT on the unlabelled thermal/level excursion (score << threshold) because reconstruction error is a Q-analogue with no T2-analogue.

Exact PCA numbers should match closely (deterministic); autoencoder numbers may vary somewhat with library versions — the qualitative conclusions (4/4 detection, silence on the thermal excursion) must hold. If PCA numbers deviate materially, check the sensor column list (double space!), ddof=1, and that scaling uses training statistics only.

Commit the script and outputs incrementally with clear messages. Do not modify the CSV files.
