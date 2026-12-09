# 02 · CO₂ absorption rig — anomaly detection without fault labels

Team project of week 3 (unsupervised learning), 4–6 August 2026.

**The job.** A laboratory rig removes CO₂ from air with caustic soda (NaOH).
Nine sensors are recorded. Given data from *normal* operation only, build a
monitor that raises an alarm when the rig behaves abnormally and says which
sensors are responsible. No example of a fault is available for training,
which is what makes the problem *unsupervised*.

**The result.** A monitor based on PCA (principal component analysis)
detects all 4 known fault windows of the test recording, with alarms on
0.95 % of the samples outside those windows. Its single "extra" alarm turned
out to be a real, unlabelled event. A neural-network alternative (an
autoencoder) also found the 4 faults but missed that event.

![T² and Q on the final test set](outputs/pca_monitoring_final_test.png)

*The two monitoring statistics over the final test recording (logarithmic
axis). Shaded bands are the known faults; the red dashed lines are the alarm
limits. The narrow violet band near sample 9,900 is the extra event.*

## Read it in this order

| If you want | Open |
|---|---|
| the method explained step by step, with every number computed on the page | [notebooks/pca_monitor_walkthrough.ipynb](notebooks/pca_monitor_walkthrough.ipynb) |
| the full printed results | [outputs/summary.txt](outputs/summary.txt) |
| the team presentation | [slides/ASTOM_CO2_rig_monitor_deck.pdf](slides/ASTOM_CO2_rig_monitor_deck.pdf) |
| the theory | [course notes on unsupervised learning](../course_notes/04_unsupervised_learning.md) |
| the same results asked as database questions | [SQL queries 01–07](../sql/) |

## The rig and the data

Air and CO₂ pass through a venturi scrubber and a packed absorption column
while caustic solution is recirculated by pump P-1. The reaction is
CO₂ + 2 NaOH → Na₂CO₃ + H₂O; when the caustic is used up the column stops
absorbing.

| Group | Sensors (column names in the CSV files) |
|---|---|
| gas feed | `Corrected  air volume` (air flow), `Corrected CO2` (CO₂ flow) |
| process response | `PT0105` (pressure), `TIC0211` and `TT0113` (temperatures), `LIC0129` (liquid level) |
| chemistry | `AIC0413` (inlet pH), `AT0409` (outlet pH) |
| equipment | `P-1 Power` (pump power) |

(`Corrected  air volume` really has two spaces in the files.)

| File | Rows | Role |
|---|---|---|
| `train/train_dataset.csv` | 19,082 | normal operation only: **everything is fitted here** |
| `test/test_dataset.csv` | 2,526 | validation: normal operation + one known pH fault: **alarm limits are chosen here** |
| `test/larger_test_dataset.csv` | 15,507 | final test: four known fault windows: **used once, to score** |

The CSV files are not in this repository. They are downloaded from the
course's public repository by `python setup_course_files.py` (run from the
repository root), which also checks that they are the exact files used here.

## Method in six steps

1. **Standardise** each sensor with the training mean and standard deviation.
2. **PCA** on the training data: 5 components keep 87.4 % of the variation.
3. For every sample compute two statistics:
   **T²** ("how far along the normal pattern?") and
   **Q** ("how far off the normal pattern?").
4. **Alarm limits** = 99.5th percentile of each statistic on the validation
   rows outside the known pH fault (T² 38.95, Q 38.35).
5. A sample is in alarm if either statistic exceeds its limit. Alarms become
   **events**: at least 10 consecutive alarmed rows, and events at most 2
   quiet rows apart are joined.
6. **Explain** each event by the share of the residual carried by each sensor.

The notebook explains every one of these in plain words.

## Results

### Detection on the final test set

| Known fault | Rows | Detected | Share of its samples flagged |
|---|---|---|---|
| pH disturbance | 706–855 | yes | 69.3 % |
| low air + high CO₂ | 5094–5468 | yes | 97.9 % |
| low air + high CO₂ | 10897–11446 | yes | 100.0 % |
| high air | 13323–13922 | yes | 98.2 % |

Event recall 4/4 · extra events 1 · alarm burden 0.95 %.

### What each alarm pointed to

![Contributions per alarm event](outputs/pca_contributions_final_test.png)

| Event | Largest contributions | In absorber language |
|---|---|---|
| pH disturbance | outlet pH 55.8 %, inlet pH 26.7 % | the caustic is spent; absorption stops |
| low air + high CO₂ (both) | air flow 56–57 %, pressure 14 % | a gas-feed upset and its hydraulic consequence |
| high air | air flow 57.0 % | the opposite gas-feed upset |

### The extra alarm was real

Rows 9887–9930 match no known fault. The heater temperature `TT0113` rose to
147 (training maximum 137.7) and the level `LIC0129` reached 100 %, both more
than 4 standard deviations from normal. Only T² rose (43.4 against a limit of
39.0); Q stayed near 1. The relationships between sensors were intact, the rig
was simply outside its normal range. So the fault labels are incomplete, and
this "false alarm" was a find.

### Choosing the limits mattered more than choosing the model

![Three ways to set the limits](outputs/threshold_comparison.png)

| How the limits were set | Alarm burden | False events | Faults found |
|---|---|---|---|
| A · textbook formulas (assume one Gaussian cloud) | 50.4 % | 26 | 4/4 |
| B · 99th percentile of the *training* data | 39.8 % | 22 | 4/4 |
| C · 99.5th percentile of normal *validation* data (used) | 0.95 % | 1 | 4/4 |

All three find the faults, because the faults are large. Only C is usable.
A fails because normal operation here has several regimes and is not one
Gaussian cloud: the training data break their own "1 %" limits 2.8 % (T²) and
4.5 % (Q) of the time. B fails because validation and test contain valid
settings that training barely has (CO₂ flow near 6: 1.95 % of training rows)
or never has (pump power near 20: 0 rows). SQL query 03 counts these.

### PCA against the autoencoder

| | PCA (T² or Q) | Autoencoder 9-6-2-6-9, seeds 0 / 1 / 2 |
|---|---|---|
| known faults found | 4/4 | 4/4 on every seed |
| extra events | 1 (the real excursion) | 0 |
| alarm burden | 0.95 % | 0.59 % / 0.45 % / 0.42 % |
| heater/level excursion | caught | missed on every seed |

The autoencoder's score is a reconstruction error, the counterpart of Q. It
has no counterpart of T², so a sample that is far out but internally
consistent is reconstructed well. Giving it a T²-like score (distance inside
its 2-neuron layer) did not help on any seed: the excursion reached a
distance of 0.2–0.5 against limits of 18–28. This negative result is kept in
the report on purpose.

## Limitations

* **The validation file is the first 2,526 rows of the final test
  recording** (16.3 % of it). This came to light when the project was
  rebuilt for this repository; the course guide describes this test file as the "full,
  all known events" version. Two consequences: the pH fault is the same
  event in both files, so 3 of the 4 test faults are truly unseen; and the
  rows used to set the limits are also counted in the alarm burden. On the
  11,456 normal rows that are *not* in the validation file the burden is the
  same, 0.95 %, and all 3 unseen faults are detected (SQL query 04, notebook
  section 5).
* The monitor reports "this is not what I was shown", which is not the same
  as "fault". After any deliberate change of operating envelope the limits
  must be validated again.
* It is a laboratory rig and a course dataset. Nothing here is a safety
  system.

## Run it

```bash
# from the repository root, once
python setup_course_files.py

cd 02_co2_rig_anomaly_detection
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_monitor.py
```

The script prints the summary, rewrites the figures in `outputs/`, and ends
with a table of 48 checks against the frozen results. It exits with code 1
if any number moved.

**Reproduced for this repository** (December 2026, Python 3.13, Linux): all
48 checks pass and `outputs/summary.txt` came out byte-for-byte identical to
the file produced on my laptop in August.

## Files

| Path | Contents |
|---|---|
| `run_monitor.py` | entry point: runs everything, prints the summary, verifies |
| `src/data_loader.py` | loading and checking the CSV files, sensor list, scaling |
| `src/pca_model.py` | `PCAMonitor`: T², Q and the formula-based limits |
| `src/autoencoder_model.py` | `AutoencoderMonitor`: 9-6-2-6-9 network and its scores |
| `src/events.py` | grouping alarms into events, scoring, contributions |
| `src/visualize.py` | all figures |
| `outputs/` | figures, `summary.txt`, `results_summary.json` |
| `notebooks/pca_monitor_walkthrough.ipynb` | the step-by-step notebook (written for this repository, December 2026) |
| `prototype/` | the pipeline specification written before the code, and four figures from the prototyping stage |
| `slides/` | the team's presentation |

## Who did what

The project was presented by a team of seven under the name *ASTOM
engineering solutions*: Sofía de Hoyos, Carlitos de Ajuria, Juan Pablo
Carrera, Javier Oliveros, Tomas Payro, Nico Duque and Ivan Bizhan.

The code in this folder is the implementation I was responsible for. The
pipeline was first prototyped, and its specification and expected results
were recorded in [prototype/pipeline_spec.md](prototype/pipeline_spec.md).
The code was then written with an AI coding assistant (Claude Code) from that
specification and checked against the expected results at every step. The original
ten-commit history is listed in
[docs/original_git_history.md](../docs/original_git_history.md).

The datasets and the project brief are by the course team (Autonomous
Industrial Systems Lab, Imperial College London).
