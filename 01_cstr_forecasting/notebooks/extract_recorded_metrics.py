"""Read the results that are saved inside the team notebook and write them to CSV.

A Jupyter notebook stores the output of every cell that was run. The team
notebook (``team_attention_gru_blend.ipynb``) was run once, on a teammate's
laptop, and holds the validation tables of the three team models:

* the attention model (average of 3 seeds),
* the GRU sequence-to-sequence model (average of 3 seeds),
* the 50/50 blend of the two.

This script does not train anything. It copies those saved tables, number
for number, into ``../outputs/team_notebook_recorded_metrics.csv`` and
``../outputs/team_notebook_recorded_warnings.csv`` so that other code (the
README table, the SQL database) reads them from one place instead of from
numbers typed by hand.

Run::

    python extract_recorded_metrics.py
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "team_attention_gru_blend.ipynb"
OUTPUT_DIR = HERE.parent / "outputs"

# Name printed by the notebook's evaluator  ->  short model name used here.
MODELS = {
    "Residual horizon attention (three_seed_mean)": "attention",
    "gru_seq2seq (3-seed mean)": "gru",
    "blend_attention+gru (50/50 fixed)": "blend",
}


def parse_wrapped_table(text: str) -> list[dict]:
    """Parse a pandas table printed as text.

    Wide tables are printed in several blocks separated by a blank line; a
    block that continues ends its header line with a backslash. Each block
    repeats the row number in its first column.
    """
    rows: dict[int, dict] = {}
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [line.rstrip(" \\") for line in block.splitlines() if line.strip()]
        header = lines[0].split()
        for line in lines[1:]:
            cells = line.split()
            index, values = int(cells[0]), cells[1:]
            if len(values) != len(header):
                raise ValueError(f"Cannot align row with header {header}: {line!r}")
            rows.setdefault(index, {}).update(dict(zip(header, values)))
    return [rows[index] for index in sorted(rows)]


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    metrics, warnings, summaries = [], [], []

    for cell_number, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        outputs = cell.get("outputs", [])
        for position, output in enumerate(outputs):
            if output["output_type"] != "stream":
                continue
            text = "".join(output["text"])
            for printed_name, model in MODELS.items():
                # The evaluator prints: name, training seconds, three scores.
                pattern = (
                    re.escape(printed_name)
                    + r"\nTraining seconds: ([\d.]+)\nOverall NRMSE: ([\d.]+)"
                    + r"\n30-minute B NRMSE: ([\d.]+)\nEvent NRMSE: ([\d.]+)"
                )
                match = re.search(pattern, text)
                if not match:
                    continue
                # The two tables are the next two displayed outputs of the cell.
                tables = [
                    "".join(later["data"]["text/plain"])
                    for later in outputs[position + 1:]
                    if "data" in later and "text/plain" in later["data"]
                ][:2]
                if len(tables) != 2:
                    raise RuntimeError(f"Tables for {model} not found in cell {cell_number}")
                for row in parse_wrapped_table(tables[0]):
                    metrics.append({"model": model, **row, "notebook_cell": cell_number})
                for row in parse_wrapped_table(tables[1]):
                    warnings.append({"model": model, **row, "notebook_cell": cell_number})
                summaries.append({
                    "model": model,
                    "training_seconds": match.group(1),
                    "overall_nrmse": match.group(2),
                    "b30_nrmse": match.group(3),
                    "event_nrmse": match.group(4),
                    "notebook_cell": cell_number,
                })

    found = {row["model"] for row in summaries}
    if found != set(MODELS.values()):
        raise RuntimeError(f"Expected {sorted(MODELS.values())}, found {sorted(found)}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    for name, rows in (
        ("team_notebook_recorded_metrics.csv", metrics),
        ("team_notebook_recorded_warnings.csv", warnings),
        ("team_notebook_recorded_summary.csv", summaries),
    ):
        with (OUTPUT_DIR / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote outputs/{name}: {len(rows)} rows")
    for row in summaries:
        print(f"  {row['model']:9s} overall NRMSE {row['overall_nrmse']}  "
              f"30-min B {row['b30_nrmse']}  event {row['event_nrmse']}")


if __name__ == "__main__":
    main()
