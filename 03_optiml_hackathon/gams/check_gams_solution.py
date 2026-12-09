"""Check the GAMS answer against the real reactor simulation.

GAMS solved a *discretised* version of the reactor (time cut into steps).
This script takes the six control values GAMS found and feeds them to the
original simulator from the hackathon notebook, which integrates the
differential equations with an adaptive stiff solver (BDF). If the two
values of the objective agree, the discretisation was fine and the GAMS
optimum is a real optimum of the hackathon problem.

It also compares GAMS with what our black-box optimiser reached in 80
simulations (read from ../outputs/comparison_final_values.csv).

Run (after GAMS has written the solution file)::

    python check_gams_solution.py

Exit code 0 means all checks passed.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOLUTION = HERE / "photobioreactor_optimal_control_solution.csv"
BLACK_BOX = HERE.parent / "outputs" / "comparison_final_values.csv"

sys.path.insert(0, str(HERE.parent))
from run_comparison import load_notebook_namespace  # noqa: E402


def read_solution():
    controls, nodes = [], []
    with SOLUTION.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["record"] == "control":
                controls.append(row)
            else:
                nodes.append(row)
    s_in = np.array([float(r["Sin"]) for r in controls])
    i0 = np.array([float(r["I0"]) for r in controls])
    j_gams = float(controls[0]["J"])
    # Exact node times from the node number (the CSV column is rounded).
    final_time = 200.0
    t = np.array([int(r["k"]) for r in nodes]) * final_time / (len(nodes) - 1)
    states = {name: np.array([float(r[name]) for r in nodes]) for name in ("X", "S", "P")}
    return s_in, i0, j_gams, t, states


def main() -> int:
    if not SOLUTION.exists():
        raise SystemExit(f"{SOLUTION.name} not found: run the .gms file with GAMS first.")
    s_in, i0, j_gams, t_gams, gams_states = read_solution()
    ns = load_notebook_namespace()

    # 1) Objective from the notebook's own objective function (returns -J).
    x = np.concatenate([s_in, i0])
    j_ode = -float(ns["objective_microalgae"](x))

    # 2) Full trajectory from the notebook's ODE, sampled at the GAMS nodes.
    #    Integrated piece by piece so the solver restarts exactly at each
    #    control switch instead of stepping across the jump.
    from scipy.integrate import solve_ivp

    control = ns["AlgaeControlProfile"](
        t0=ns["t0"], tf=ns["tf"], S_in_values=s_in, I0_values=i0
    )
    pieces = len(s_in)
    edges = np.linspace(ns["t0"], ns["tf"], pieces + 1)
    y = np.array(ns["y0"], dtype=float)
    ode_at_nodes = {0.0: y.copy()}
    for piece in range(pieces):
        a, b = edges[piece], edges[piece + 1]
        inside = t_gams[(t_gams > a + 1e-9) & (t_gams < b - 1e-9)]
        middle = 0.5 * (a + b)  # any time inside the piece selects its control
        solution = solve_ivp(
            fun=lambda tt, yy: ns["microalgae_ode"](middle, yy, ns["params"], control),
            t_span=(a, b), y0=y, t_eval=np.append(inside, b),
            method="BDF", rtol=1e-10, atol=1e-13,
        )
        for time, column in zip(solution.t, solution.y.T):
            ode_at_nodes[round(float(time), 6)] = column
        y = solution.y[:, -1]  # state exactly at the end of the piece
    j_ode_tight = float(y[3])
    ode = np.array([ode_at_nodes[round(float(time), 6)] for time in t_gams])
    worst = {
        name: float(np.max(np.abs(ode[:, index] - gams_states[name])))
        for index, name in enumerate(("X", "S", "P"))
    }

    # 3) What the black-box optimiser reached.
    best_black_box = None
    if BLACK_BOX.exists():
        with BLACK_BOX.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["algorithm"] == "my_algorithm":
                    seeds = [-float(row[f"seed_{k}"]) for k in range(3)]
                    best_black_box = (max(seeds), -float(row["final_mean_best"]))

    print("Controls found by GAMS")
    for piece in range(pieces):
        print(f"  piece {piece + 1}: {edges[piece]:6.2f} to {edges[piece + 1]:6.2f} h   "
              f"S_in = {s_in[piece]:.4f} g/L   I0 = {i0[piece]:.2f}")
    print()
    print(f"J reported by GAMS (150 midpoint steps)        : {j_gams:.5f}")
    print(f"J from the notebook objective (BDF, rtol 1e-6) : {j_ode:.5f}")
    print(f"J from a tighter ODE run (BDF, rtol 1e-10)     : {j_ode_tight:.5f}")
    print("Largest state difference GAMS vs ODE at the nodes: "
          + ", ".join(f"{name} {value:.2e} g/L" for name, value in worst.items()))
    if best_black_box:
        print(f"Black-box optimiser, 80 simulations            : best seed {best_black_box[0]:.4f}, "
              f"mean of 3 seeds {best_black_box[1]:.4f}")

    print("\n=== Checks ===")
    checks = [
        ("GAMS objective equals the ODE objective within 0.1 %",
         abs(j_gams - j_ode_tight) / j_ode_tight < 1e-3,
         f"relative difference {abs(j_gams - j_ode_tight) / j_ode_tight:.2e}"),
        ("GAMS states follow the ODE states (largest gap below 0.001 g/L)",
         max(worst.values()) < 1e-3, f"largest gap {max(worst.values()):.2e} g/L"),
        ("controls respect the hackathon bounds",
         bool(np.all((s_in >= 0) & (s_in <= 15) & (i0 >= 0) & (i0 <= 800))), "0-15 g/L, 0-800"),
    ]
    if best_black_box:
        checks.append((
            "no black-box seed beat the GAMS optimum (same ODE objective, 0.001 slack)",
            best_black_box[0] <= j_ode + 1e-3,
            f"best seed {best_black_box[0]:.4f} vs GAMS controls {j_ode:.4f}",
        ))
    failed = 0
    for label, ok, detail in checks:
        failed += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    print(f"  -> {failed} failed check(s)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
