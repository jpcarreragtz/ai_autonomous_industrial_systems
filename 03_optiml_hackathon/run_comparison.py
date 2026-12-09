"""Re-run the hackathon comparison without opening the notebook.

The notebook draws its charts with plotly, and GitHub does not display
plotly charts inside a notebook. This script repeats the notebook's
comparison cell (same model, same reference algorithms, same seeds, same
budget) and saves the result as a table and a normal image, so the outcome
can be read on GitHub and checked against the numbers the notebook printed.

Nothing is re-implemented here. The photobioreactor model, the objective,
the three reference algorithms and the evaluation wrapper are read straight
from the code cells of ``student_notebook.ipynb`` (written by the hackathon
organisers), and our optimiser is imported from ``my_algorithm.py``.

Run::

    python run_comparison.py

Exit code 0 means every number matched the notebook within the stated
tolerance (see TOLERANCE below for why two of them are not exact).
"""

from __future__ import annotations

import inspect
import json
import sys
import types
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "student_notebook.ipynb"
OUTPUT_DIR = HERE / "outputs"

SEEDS = [0, 1, 2]  # the three seeds the notebook's comparison cell uses

# "final mean best" lines printed by the notebook's comparison cell.
NOTEBOOK_FINAL_MEAN = {
    "my_algorithm": -6.6384,
    "random_search": -2.3844,
    "pso_red_f_v2": -4.9088,
    "opt_cobyla": -4.8714,
}
# Allowed difference from the notebook, in objective units. Random search and
# PSO only draw random numbers, so they repeat exactly. Our optimiser and COBYLA
# take decisions from fitted models, where a last-digit difference between
# machines (other processor, other SciPy version) can change the path taken:
# on Linux with SciPy 1.18 our optimiser ended at -6.6484 instead of the
# -6.6384 recorded on the Mac that ran the notebook (0.15 % apart).
TOLERANCE = {
    "my_algorithm": 0.05,
    "random_search": 0.001,
    "pso_red_f_v2": 0.001,
    "opt_cobyla": 0.05,
}

LABELS = {
    "my_algorithm": "Our optimiser (trust-region Bayesian)",
    "random_search": "Random search",
    "pso_red_f_v2": "Particle swarm (PSO)",
    "opt_cobyla": "COBYLA",
}
# Same fixed colour order as the notebook's palette.
COLOURS = {
    "my_algorithm": "#2a78d6",
    "random_search": "#eb6834",
    "pso_red_f_v2": "#1baf7a",
    "opt_cobyla": "#eda100",
}

# A code cell is used if it defines one of these names.
NEEDED_DEFINITIONS = (
    "class MicroalgaeParams",      # the reactor model and its parameters
    "def objective_microalgae",    # objective, dimension, bounds, budget
    "def random_search",           # the three reference algorithms
    "class TestFunction",          # wrapper that records every evaluation
)


def load_notebook_namespace() -> dict:
    """Execute the notebook cells that define the problem and return the names."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    # Dataclasses look their module up in sys.modules, so the cells are run
    # inside a real (in-memory) module instead of a bare dictionary.
    module = types.ModuleType("notebook_cells")
    sys.modules["notebook_cells"] = module
    namespace = module.__dict__
    found = set()
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        hits = [name for name in NEEDED_DEFINITIONS if name in source]
        if not hits or "def my_algorithm" in source:
            continue
        exec(compile(source, str(NOTEBOOK), "exec"), namespace)
        found.update(hits)
    missing = set(NEEDED_DEFINITIONS) - found
    if missing:
        raise RuntimeError(f"Notebook cells not found for: {sorted(missing)}")
    return namespace


def main() -> int:
    sys.path.insert(0, str(HERE))
    from my_algorithm import my_algorithm

    ns = load_notebook_namespace()
    x_dim, bounds, budget = ns["X_DIM"], ns["BOUNDS"], ns["ITER_TOT"]
    algorithms = [my_algorithm, ns["random_search"], ns["pso_red_f_v2"], ns["opt_cobyla"]]

    results: dict[str, np.ndarray] = {}
    for algorithm in algorithms:
        takes_seed = "seed" in inspect.signature(algorithm).parameters
        runs = []
        for seed in SEEDS:
            np.random.seed(seed)
            recorder = ns["TestFunction"]()
            if takes_seed:
                algorithm(recorder.eval, x_dim, bounds, budget, seed)
            else:
                algorithm(recorder.eval, x_dim, bounds, budget)
            recorder.best_f_list()
            best = recorder.best_f[:budget]
            runs.append(best + [best[-1]] * (budget - len(best)))
        results[algorithm.__name__] = np.array(runs)
        print(f"{algorithm.__name__:14s} done: final best per seed "
              f"{np.round(results[algorithm.__name__][:, -1], 4).tolist()}")

    OUTPUT_DIR.mkdir(exist_ok=True)

    # ---- table: final value per seed and the mean
    lines = ["algorithm,seed_0,seed_1,seed_2,final_mean_best,notebook_final_mean_best"]
    for name, runs in results.items():
        finals = runs[:, -1]
        lines.append(
            f"{name},{finals[0]:.4f},{finals[1]:.4f},{finals[2]:.4f},"
            f"{finals.mean():.4f},{NOTEBOOK_FINAL_MEAN[name]:.4f}"
        )
    (OUTPUT_DIR / "comparison_final_values.csv").write_text("\n".join(lines) + "\n")

    # ---- table: mean convergence curve (best value so far after each evaluation)
    header = "evaluation," + ",".join(results)
    rows = [header]
    for k in range(budget):
        rows.append(f"{k + 1}," + ",".join(f"{runs[:, k].mean():.5f}" for runs in results.values()))
    (OUTPUT_DIR / "comparison_convergence_mean.csv").write_text("\n".join(rows) + "\n")

    # ---- figure: one line per algorithm, named at its right end
    figure, axis = plt.subplots(figsize=(9, 5))
    evaluations = np.arange(1, budget + 1)
    for name, runs in results.items():
        mean = runs.mean(axis=0)
        low, high = np.quantile(runs, 0.1, axis=0), np.quantile(runs, 0.9, axis=0)
        axis.fill_between(evaluations, low, high, color=COLOURS[name], alpha=0.15, linewidth=0)
        axis.plot(evaluations, mean, color=COLOURS[name], linewidth=2, label=LABELS[name])
    # End-of-line value labels. Two lines can finish almost together, so the
    # labels are spread apart vertically until none overlap.
    ends = sorted((runs[:, -1].mean(), name) for name, runs in results.items())
    label_y = [value for value, _ in ends]
    minimum_gap = 0.28
    for k in range(1, len(label_y)):
        if label_y[k] - label_y[k - 1] < minimum_gap:
            label_y[k] = label_y[k - 1] + minimum_gap
    for (value, name), y in zip(ends, label_y):
        axis.annotate(
            f"{value:.2f}  {LABELS[name].split(' (')[0]}", xy=(budget, value),
            xytext=(budget + 1.5, y), textcoords="data", va="center",
            fontsize=9, color="#0b0b0b",
        )
    axis.set_xlabel("Number of reactor simulations used (evaluations)")
    axis.set_ylabel("Best objective found so far (lower is better)")
    axis.set_title(
        "Photobioreactor: our optimiser against the three reference algorithms\n"
        "mean of 3 seeds, shaded band = 10th to 90th percentile",
        loc="left", fontsize=11,
    )
    axis.grid(color="#e1e0d9", linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.set_xlim(1, budget + 22)
    axis.set_xticks(range(10, budget + 1, 10))
    axis.legend(frameon=False, loc="upper center", ncol=2)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "comparison_convergence.png", dpi=150)

    # ---- check against the notebook
    print("\n=== Check against the numbers printed in the notebook ===")
    deviations = 0
    for name, runs in results.items():
        got, expected = float(runs[:, -1].mean()), NOTEBOOK_FINAL_MEAN[name]
        ok = abs(got - expected) <= TOLERANCE[name]
        deviations += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {got:.4f} "
              f"(notebook {expected:.4f}, difference {got - expected:+.4f}, "
              f"allowed +/-{TOLERANCE[name]})")
    ranking = sorted(results, key=lambda name: results[name][:, -1].mean())
    ok = ranking[0] == "my_algorithm"
    deviations += 0 if ok else 1
    print(f"  [{'PASS' if ok else 'FAIL'}] our optimiser has the lowest final mean: {ranking}")
    print(f"  -> {deviations} deviation(s)")
    return 0 if deviations == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
