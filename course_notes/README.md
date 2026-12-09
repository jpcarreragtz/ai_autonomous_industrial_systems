# Course notes — AI and Autonomous Industrial Systems

A summary of the lectures of the summer school in plain words, written after
the course from the slide decks and from what was used in the projects. These
are notes, not copies of the slides.

**The slides themselves are not in this repository** (they belong to the
lecturers). The course team publishes them here:
[AISL-at-Imperial-College-London/summer_school_repo](https://github.com/AISL-at-Imperial-College-London/summer_school_repo),
with the reinforcement-learning material in
[AISL_summerschool_active_learning_RL](https://github.com/AISL-at-Imperial-College-London/AISL_summerschool_active_learning_RL).

## The course in one paragraph

A three-week summer school of Imperial College London (Department of Chemical
Engineering, Autonomous Industrial Systems Lab), given in July and August 2026
to process-engineering students from Universidad Iberoamericana. It starts
from the mathematics that machine learning needs (linear algebra,
probability, statistics, optimisation), moves to learning from data
(supervised and unsupervised learning), and ends with methods that take
decisions (reinforcement learning, Bayesian and data-driven optimisation).
Each block ends in a team project on industrial process data.

## Lectures

| # | Lecture | Lecturer | Slides | Notes | Used in |
|---|---|---|---|---|---|
| 1 | Introduction to AI and autonomous industrial systems | Mehmet Mercangöz | 64 | [01_foundations.md](01_foundations.md#1-why-autonomous-industrial-systems) | context for everything |
| 2 | Introduction to linear algebra | Mehmet Mercangöz | 78 | [01_foundations.md](01_foundations.md#2-linear-algebra) | PCA (project 02), neural-network layers (project 01) |
| 3 | Introduction to probability | Mehmet Mercangöz | 45 | [01_foundations.md](01_foundations.md#3-probability) | covariance matrix, Gaussian processes |
| 4 | Introduction to statistics | Mehmet Mercangöz | 52 | [01_foundations.md](01_foundations.md#4-statistics) | standardising, alarm limits, percentiles |
| 5 | Introduction to optimisation | Mehmet Mercangöz | 50 | [01_foundations.md](01_foundations.md#5-optimisation) | training by gradient descent, the GAMS model |
| 6 | Introduction to supervised learning | Mehmet Mercangöz | 51 | [02_supervised_learning.md](02_supervised_learning.md) | project 01 |
| 7 | Advanced supervised learning | Mehmet Mercangöz | 83 | [02_supervised_learning.md](02_supervised_learning.md#part-2--advanced-supervised-learning) | project 01 (RNN, GRU, attention) |
| 8 | Reinforcement learning | Christos Evripidou | 60 | [03_reinforcement_learning.md](03_reinforcement_learning.md) | class exercise only |
| 9 | Unsupervised learning | Mehmet Mercangöz | 41 | [04_unsupervised_learning.md](04_unsupervised_learning.md) | project 02 |
| 10 | Data-driven optimisation | Antonio del Rio Chanona | 182 | [05_data_driven_optimisation.md](05_data_driven_optimisation.md) | OptiML hackathon (project 03) |

Slide counts are the page counts of the PDF files in the course repository
in December 2026. The versions handed out in class may differ by a few pages.

A [glossary](glossary.md) collects the terms and abbreviations used across
the repository, each explained in one or two plain sentences.

## How the pieces connect

```text
 linear algebra ──┐
 probability ─────┤                    ┌─ supervised learning ──► 01 Reactor R-201 forecasting
 statistics ──────┼─► learning from ───┤
 optimisation ────┘      data          └─ unsupervised learning ► 02 CO2 rig anomaly monitor

 optimisation ──────► deciding ────────┬─ reinforcement learning (lecture and exercise)
                                       └─ data-driven optimisation ► 03 OptiML hackathon
```
