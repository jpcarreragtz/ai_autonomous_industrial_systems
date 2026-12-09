# AI and Autonomous Industrial Systems — Imperial College London, summer 2026

My work from the *AI and Autonomous Industrial Systems* summer school of
Imperial College London (Department of Chemical Engineering, Autonomous
Industrial Systems Lab), July–August 2026. I attended as a chemical
engineering student of Universidad Iberoamericana, Mexico City.

The course applies machine learning to process-industry problems. This
repository holds the three pieces of work I took part in, notes on the
lectures, and the checks that show the numbers can be reproduced.

## What is here

| Folder | What it is | Headline |
|---|---|---|
| [01_cstr_forecasting/](01_cstr_forecasting/) | **Forecasting a reactor.** Predict product concentration and temperature of a stirred-tank reactor up to 30 minutes ahead. Team project; my model was a recurrent neural network. | My RNN: 81 % less error than the "nothing changes" baseline. Delivered team model (GRU): 84 % less. |
| [02_co2_rig_anomaly_detection/](02_co2_rig_anomaly_detection/) | **Detecting faults without fault labels.** A PCA-based monitor for a CO₂ absorption rig, compared with a neural autoencoder. Team project; this is the implementation I was responsible for. | 4 of 4 known faults detected, alarms on 0.95 % of normal samples, and the one "extra" alarm was a real unlabelled event. |
| [03_optiml_hackathon/](03_optiml_hackathon/) | **Optimising a black box.** A Bayesian optimiser for a photobioreactor simulator with a budget of 80 simulations. Pair work. Plus a later GAMS model of the same reactor. | Best of four algorithms; its best run reached the optimum later confirmed with GAMS. |
| [course_notes/](course_notes/) | Notes on the ten lectures, in plain words, with a glossary. | |
| [sql/](sql/) | The data and results of projects 01 and 02 as a SQLite database, with 12 queries checked against Python. | 30 of 30 checks pass. |
| [docs/](docs/) | Certificate of completion and the original development history. | |

## Languages and tools

| | Used for |
|---|---|
| **Python** (NumPy, pandas, scikit-learn, PyTorch, SciPy, matplotlib) | all three projects |
| **Jupyter** | step-by-step notebooks with their outputs saved, readable on GitHub: [RNN walkthrough](01_cstr_forecasting/notebooks/rnn_walkthrough.ipynb), [PCA monitor walkthrough](02_co2_rig_anomaly_detection/notebooks/pca_monitor_walkthrough.ipynb) |
| **SQL** (SQLite) | [sql/](sql/): dataset checks, alarm events with window functions, model leaderboard |
| **GAMS** (IPOPT) | [03_optiml_hackathon/gams/](03_optiml_hackathon/gams/): the photobioreactor as an equation-based optimisation model |

GAMS is used only where it fits. Forecasting and anomaly detection are not
optimisation problems written as equations, so projects 01 and 02 have no
GAMS model; the photobioreactor is, so project 03 has one.

## What is mine, what is the team's, what is the course's

The projects were team projects built on material provided by the course.
Each project README has a table saying who wrote each file. In short:

* **Mine:** the RNN of project 01 (`rnn_model.py`); the implementation of
  project 02; the hackathon optimiser (with Tomas Payro).
* **Teammates':** the attention and GRU models of project 01 and the two
  slide decks (team work). Teams are named in each project README.
* **The course's:** datasets, starter code, notebook templates, project
  briefs and lecture slides. **None of these are copied here**, except the
  course notebooks that contain our own work in them. They are public in
  the course's repositories
  ([AISL-at-Imperial-College-London](https://github.com/AISL-at-Imperial-College-London)),
  and `setup_course_files.py` downloads the few files my code needs.
* **Added in December 2026**, when this repository was assembled with the
  help of an AI assistant (Claude): the README files, the course notes, the
  two walkthrough notebooks, the SQL layer, the GAMS extension, and the
  verification scripts. Project 02's code was itself written with an AI
  coding assistant in August, as its README explains.

## Run everything

```bash
git clone https://github.com/jpcarreragtz/ai_autonomous_industrial_systems.git
cd ai_autonomous_industrial_systems

python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python setup_course_files.py           # downloads 12 course files and checks each one

python verify_repo.py                  # fast structural checks (seconds)
python verify_repo.py --run            # also re-runs the projects (about 3 minutes)
```

`setup_course_files.py` fetches the datasets and helper code from the
course's public repositories at a fixed version and compares every file with
a known SHA-256 fingerprint, so what you run is byte-for-byte what was run
here.

## How the numbers were checked

Nothing in this repository is quoted from memory. Every number in a README
comes from a result file in the repository, and the result files were
regenerated in December 2026 on a different computer and operating system
from the ones used at the summer school:

| Check | Result |
|---|---|
| Project 02: `run_monitor.py` against its 48 frozen results | 48 of 48; `summary.txt` byte-for-byte identical |
| Project 01: `rnn_model.py` against the July results | 0.1079 again; per-horizon values equal to 8 decimal places |
| Project 01: team GRU re-trained from the notebook's code | 0.09114, notebook 0.09113 |
| Project 03: comparison re-run against the notebook's printed means | random search and PSO exact; ours −6.6484 against −6.6384; COBYLA −4.8742 against −4.8714 |
| Project 03: GAMS optimum run through the original simulator | objectives agree to 0.005 % |
| SQL: queries against pandas, the Python event code and the stored results | 30 of 30 |
| Both walkthrough notebooks | run top to bottom; their final cells assert the key numbers |

The checks also turned up things that were not known before: the validation
file of project 02 is the first part of its test file (documented there),
three figures in the project 01 slide deck cannot be traced to a result file
(documented there), and the first GAMS model had a naming bug that only the
cross-check exposed (documented in project 03).

## Course

Three weeks, 72 contact hours, taught in English. Lecturers of the decks
summarised in [course_notes/](course_notes/): Mehmet Mercangöz, Christos
Evripidou and Antonio del Rio Chanona. The
[certificate](docs/Imperial_certificate_AI_Autonomous_Industrial_Systems.pdf)
gives the course dates as 20–31 July 2026; the third week's work in this
repository is dated 3–6 August.

## Licence

My own code is under the [MIT licence](LICENSE). That licence does not cover
material written by others: the course notebooks that appear here with our
work in them (`01_cstr_forecasting/notebooks/rnn_model_discovery.ipynb`,
`01_cstr_forecasting/notebooks/team_attention_gru_blend.ipynb`,
`03_optiml_hackathon/student_notebook.ipynb`), the teammates' code, and the
team slide decks.
