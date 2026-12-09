# 01 · Reactor R-201 — forecasting product quality and temperature

Team project of weeks 1–2 (supervised learning), last week of July 2026.

**The job.** R-201 is a continuous stirred-tank reactor (CSTR): feed A goes
in, product B comes out, a cooling jacket removes heat. From the last hour of
measurements and the control moves planned for the next 30 minutes, forecast
the **product concentration B** and the **reactor temperature T** at **1, 5,
15 and 30 minutes** ahead, early enough to warn operators before a limit is
broken (B below 0.08 mol/L, or T at or above 46 °C).

**The result.**

* My contribution was a recurrent neural network (RNN). It cut the error of
  the "nothing changes" baseline by 81 % and of the course's worked example
  by 30 %.
* Teammates' models did better, and the team delivered a GRU
  encoder-decoder, which cut the baseline error by 84 %.

| Model | Built by | Headline validation NRMSE | B at 30 min |
|---|---|---|---|
| GRU encoder-decoder, mean of 3 seeds (**delivered**) | team | **0.0911** | 0.1499 |
| 50/50 blend of attention and GRU | team | 0.0922 | 0.1510 |
| Attention model, mean of 3 seeds | team | 0.0959 | 0.1540 |
| **RNN, 32 hidden units** | **me** | **0.1079** | 0.2062 |
| MLP worked example (Day 2 of the course) | course | 0.1540 | 0.2009 |
| Persistence ("nothing changes") | course baseline | 0.5673 | 0.8188 |

NRMSE is the forecast error divided by the natural spread of the target:
0 is perfect, 1 is no better than always predicting the average. The
headline number is the mean over B and T at 5, 15 and 30 minutes, on 10 runs
no model saw during training.

![RNN against persistence, product B](outputs/day3_rnn_nrmse_vs_horizon_B_e60.png)

*My RNN (blue) against persistence (orange) for product B. Persistence gets
worse quickly as the horizon grows; the RNN holds up to 15 minutes and loses
accuracy at 30.*

## Read it in this order

| If you want | Open |
|---|---|
| the problem and my model explained step by step, trained on the page | [notebooks/rnn_walkthrough.ipynb](notebooks/rnn_walkthrough.ipynb) |
| my model's code | [rnn_model.py](rnn_model.py) |
| the delivered team model as a script | [gru_seq2seq.py](gru_seq2seq.py) |
| the team presentation | [slides/ASTOM_R201_forecasting_deck.pdf](slides/ASTOM_R201_forecasting_deck.pdf) |
| the theory | [course notes on supervised learning](../course_notes/02_supervised_learning.md) |
| the same results asked as database questions | [SQL queries 08–12](../sql/) |

## The data

50 independent experiments ("runs") of 720 minutes each, one row per minute:
40 runs for training and 10 different runs for validation.

| Signal | Kind |
|---|---|
| `frac_A` (fraction of A in the feed) | control, known 30 minutes ahead |
| `coolant_setpoint_C` | control, known 30 minutes ahead |
| `concentration_A_mol_L` | measurement |
| `concentration_B_mol_L` | measurement, **forecast target** |
| `reactor_temperature_C` | measurement, **forecast target** |
| `jacket_temperature_C` | measurement |

Each run is cut into training examples. For one "now": the past 60 minutes of
all six signals, the next 30 minutes of the two controls, and the true B and
T at the four horizons. That gives 631 examples per run (25,240 for training,
6,310 for validation).

Rules that keep the comparison honest: no example crosses from one run into
another; future *measurements* are never an input; scaling uses training
data only; the validation runs are whole runs, never rows picked at random.

The data and the course's helper code (`cstr_project/`, `mlp_tutorial.py`)
are not in this repository. `python setup_course_files.py`, run from the
repository root, downloads them from the course's public repository at the
exact version used here.

## My model: a recurrent neural network

The course's example (an MLP) receives the past hour as one flat list of
numbers and must work out by itself that they are ordered in time. An RNN
reads the hour minute by minute and keeps a small memory, the *hidden state*
(32 numbers), which it updates at every minute. A stirred tank behaves the
same way: what is in it now depends on what flowed in recently.

```text
past 60 min × 6 signals ──► RNN (hidden state: 32) ──► summary (32) ─┐
                                                                     ├─► linear layer ──► 8 forecasts
planned controls, 30 min × 2 ──► flattened (60) ─────────────────────┘      (B and T at 1, 5, 15, 30 min)
```

2,024 trainable parameters. Trained with Adam, mean squared error, early
stopping (patience 5), seed 2026, at most 60 epochs. The course example
stopped at 25 epochs; at that point this model was still improving (headline
0.1155 at 25 epochs, 0.1079 at 60), so the limit was raised and the reason
documented in the code.

### RNN results on the validation runs

| Minutes ahead | B: RNN | B: persistence | T: RNN | T: persistence |
|---|---|---|---|---|
| 1 | 0.1530 | 0.2120 | 0.0363 | 0.0674 |
| 5 | 0.1543 | 0.2715 | 0.0351 | 0.2485 |
| 15 | 0.1605 | 0.5136 | 0.0397 | 0.6030 |
| 30 | 0.2062 | 0.8188 | 0.0518 | 0.9487 |

Temperature is forecast well at every horizon. Product B at 30 minutes is the
weak point.

## The team's models

In [notebooks/team_attention_gru_blend.ipynb](notebooks/team_attention_gru_blend.ipynb)
(run by Tomas Payro):

* an **attention** model: instead of reading the hour in order, it looks at
  all 60 minutes at once and learns which ones matter for each horizon;
* a **GRU encoder-decoder**: one GRU reads the past hour, a second one steps
  through the 30-minute control plan and the forecasts are read off at
  minutes 1, 5, 15 and 30. A GRU is an RNN cell with gates that learn what to
  keep and what to forget;
* a **50/50 blend** of the two.

Each is the average of three trainings with different seeds (for the GRU
that choice was fixed in the notebook before any score was seen). The GRU
had the lowest error and is what the team delivered. It differs from my RNN
in two ways that plausibly explain its advantage at 30 minutes: it has
gates, and it *steps through* the control plan instead of receiving it as a
flat list.

### From forecasts to warnings

A warning is raised when a forecast crosses a limit. *Recall* is the share of
real events that were warned about.

| Event, minutes ahead | RNN (mine) | Attention | GRU (delivered) |
|---|---|---|---|
| too hot (T ≥ 46 °C), 15 min | 0.81 | 0.98 | 0.97 |
| too hot, 30 min | 0.54 | 0.98 | 0.97 |
| off-spec (B < 0.08), 15 min | 0.72 | 0.58 | 0.58 |
| off-spec, 30 min | 0.80 | 0.61 | 0.62 |

Two honest readings. The team models are far better on temperature. On
off-spec product my RNN has the higher recall, but it pays for it with about
twice as many false alarms (188 against 88 at 15 minutes), so it is not
simply "better at B". None of the models catches more than about 60–80 % of
off-spec events: temperature warnings can be trusted, B forecasts are
advisory.

## Limitations

* Everything above is measured on the 10 validation runs. The course also
  had a final test on withheld data; neither that data nor its results are in
  my course folder, so nothing is claimed about it.
* **Numbers in the slide deck that this README does not repeat.** Slide 6
  quotes "0.091 vs 0.096" and a skill of "85.4 % vs 84.6 %" labelled "same
  test set", and slide 3 an estimate of savings per year. The first pair
  equals the validation scores of the GRU and the attention model. The skill
  figures could not be traced to any file: with the persistence score of
  0.5673 the skills are 83.9 % and 83.1 %. The savings estimate has no source
  in the project. The warning-recall table on slide 7 matches the attention
  model's row above, not the GRU's.
* B below 0.08 mol/L is rare (7 % of validation minutes), which is part of
  why it is hard to warn about.
* The data are a course dataset. The operating limits are teaching values,
  and no model here is a safety system.

## Run it

```bash
# from the repository root, once
python setup_course_files.py
pip install -r requirements.txt

cd 01_cstr_forecasting
python rnn_model.py          # my RNN: about 1 minute, prints the tables above
python gru_seq2seq.py        # the team's GRU, 3 seeds: about 20 minutes on the laptop that first ran it
```

**Reproduced for this repository** (December 2026, Python 3.13, PyTorch 2.15,
Linux, no graphics card):

* `rnn_model.py` gave 0.1079 again; every per-horizon value matched the file
  saved on my laptop in July to 8 decimal places.
* `gru_seq2seq.py` gave 0.09114 for the 3-seed mean, against 0.09113 recorded
  in the team notebook (per seed: 0.09146 / 0.09156 / 0.09149 against
  0.09146 / 0.09154 / 0.09149). It ends with a check against the notebook's
  numbers.

## Files

| Path | Contents | By |
|---|---|---|
| `rnn_model.py` | the RNN: data preparation, model, training, scoring, figures | me |
| `notebooks/rnn_walkthrough.ipynb` | step-by-step explanation, trained on the page | written for this repository, December 2026 |
| `notebooks/rnn_model_discovery.ipynb` | the course's Day-3 notebook as I ran it on 28 July, with my candidate cell | course notebook; my cell |
| `notebooks/team_attention_gru_blend.ipynb` | attention, GRU and blend, as run on a teammate's laptop. Unchanged, so one cell still ends in an error that the next cell works around, and one output shows a local file path | team (run by Tomas Payro) |
| `notebooks/extract_recorded_metrics.py` | copies the result tables stored in the team notebook into CSV files | written for this repository |
| `gru_seq2seq.py` | the team's GRU as a script; model and training loop copied unchanged from the team notebook | team code; wrapper written for this repository |
| `model_comparison.csv` | the course's comparison template with my RNN row. Its note "beats the MLP by ~25 %" refers to the 25-epoch run; at 60 epochs it is 30 % | course template; my row |
| `outputs/day3_rnn_*` | results of my RNN (25 and 60 epochs) | my runs, July 2026 |
| `outputs/day2_*` | results of the course's MLP example on my laptop | course code, my run |
| `outputs/team_notebook_recorded_*` | the team models' results as stored in the notebook | extracted, not re-run |
| `outputs/team_gru_*` | the GRU re-run of December 2026 | re-run for this repository |
| `slides/` | the team's presentation | team |

## Team

*ASTOM engineering solutions*: Saleh Almohsen, He Zhang, Juan Pablo Carrera,
Sichen Liu and Tomas Payro. The project brief, the dataset, the helper code
and the notebook templates are by the course team (Autonomous Industrial
Systems Lab, Imperial College London) and are public at
[supervised-learning-project-summer-schoo-](https://github.com/AISL-at-Imperial-College-London/supervised-learning-project-summer-schoo-).
