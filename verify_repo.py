"""Verification checks for the whole repository.

    python verify_repo.py          structural checks, a few seconds, no data needed
    python verify_repo.py --run    also re-runs the projects in a temporary copy
                                   (about 3 minutes; needs setup_course_files.py first)

Structural checks (always):

  1. nothing that must stay out is in the repository (datasets, lecture
     slides, personal documents, virtual environments, large files);
  2. every relative link and image in every Markdown file points to a file
     that exists;
  3. every notebook is valid, and the two walkthrough notebooks hold their
     outputs and contain no error;
  4. every Python file compiles;
  5. the headline numbers written in the README files equal the numbers in
     the result files they come from;
  6. no local file paths or e-mail addresses slipped into the files written
     for this repository.

Run checks (--run): each project is executed in a throw-away copy of the
repository, so the versioned result files are never overwritten, and its own
self-check must pass.

Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import csv
import json
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent
P1 = ROOT / "01_cstr_forecasting"
P2 = ROOT / "02_co2_rig_anomaly_detection"
P3 = ROOT / "03_optiml_hackathon"

RESULTS: list[tuple[bool, str, str]] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    RESULTS.append((bool(ok), label, detail))


def repository_files() -> list[Path]:
    """Files that are (or would be) versioned: git's list when available."""
    try:
        listed = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.splitlines()
        return [ROOT / name for name in listed if (ROOT / name).is_file()]
    except (subprocess.CalledProcessError, FileNotFoundError):
        skip = {".git", ".venv", "__pycache__", ".ipynb_checkpoints"}
        return [p for p in ROOT.rglob("*")
                if p.is_file() and not skip.intersection(p.relative_to(ROOT).parts)]


# --------------------------------------------------------------------------- 1
ALLOWED_PDFS = {
    "01_cstr_forecasting/slides/ASTOM_R201_forecasting_deck.pdf",
    "02_co2_rig_anomaly_detection/slides/ASTOM_CO2_rig_monitor_deck.pdf",
    "docs/Imperial_certificate_AI_Autonomous_Industrial_Systems.pdf",
}
COURSE_DATA_NAMES = {
    "cstr_train.csv", "cstr_validation.csv", "train_dataset.csv",
    "test_dataset.csv", "larger_test_dataset.csv",
}
FORBIDDEN_SUFFIXES = {".db", ".pt", ".npy", ".npz", ".pptx", ".zip", ".pyc", ".lst", ".gdx"}
FORBIDDEN_WORDS = ("pago", "checkout", "confirmation letter", "receipt")
MAX_BYTES = 5 * 1024 * 1024


def check_contents(files: list[Path]) -> None:
    relative = [str(p.relative_to(ROOT)).replace("\\", "/") for p in files]
    data = [r for r in relative if Path(r).name in COURSE_DATA_NAMES]
    check(not data, "no course dataset is in the repository", ", ".join(data))
    kit = [r for r in relative if "/cstr_project/" in r or r.endswith("/mlp_tutorial.py")]
    check(not kit, "no course starter code is in the repository", ", ".join(kit))
    pdfs = sorted(r for r in relative if r.lower().endswith(".pdf"))
    check(set(pdfs) == ALLOWED_PDFS, "the only PDFs are the two team decks and the certificate",
          ", ".join(pdfs))
    bad = [r for r in relative if Path(r).suffix.lower() in FORBIDDEN_SUFFIXES
           or ".venv/" in r or "__pycache__/" in r or Path(r).name == ".DS_Store"]
    check(not bad, "no generated, binary-model or environment files", ", ".join(bad[:5]))
    personal = [r for r in relative if any(word in r.lower() for word in FORBIDDEN_WORDS)]
    check(not personal, "no payment or enrolment documents", ", ".join(personal))
    large = [f"{r} ({(ROOT / r).stat().st_size / 1e6:.1f} MB)" for r in relative
             if (ROOT / r).stat().st_size > MAX_BYTES]
    check(not large, "no file larger than 5 MB", ", ".join(large))
    check((ROOT / "LICENSE").exists() and (ROOT / ".gitignore").exists(),
          "LICENSE and .gitignore are present")


# --------------------------------------------------------------------------- 2
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def anchor_of(heading: str) -> str:
    """GitHub's rule for heading anchors: lower case, spaces to hyphens,
    punctuation dropped."""
    text = re.sub(r"[`*_]", "", heading.strip().lower())
    text = re.sub(r"[^\w\- ]", "", text, flags=re.UNICODE)
    return text.replace(" ", "-")


def check_links(files: list[Path]) -> None:
    broken, count = [], 0
    for path in files:
        if path.suffix != ".md":
            continue
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)  # ignore code blocks
        for target in LINK.findall(text):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            count += 1
            file_part, _, anchor = target.partition("#")
            destination = (path.parent / unquote(file_part)).resolve() if file_part else path
            if not destination.exists():
                broken.append(f"{path.relative_to(ROOT)} -> {target}")
                continue
            if anchor and destination.suffix == ".md":
                headings = re.findall(r"^#+\s+(.*)$", destination.read_text(encoding="utf-8"), re.M)
                if anchor not in {anchor_of(h) for h in headings}:
                    broken.append(f"{path.relative_to(ROOT)} -> {target} (no such heading)")
    check(not broken, f"all {count} relative links and images in Markdown files resolve",
          "; ".join(broken[:6]))


# --------------------------------------------------------------------------- 3
WALKTHROUGHS = [
    P1 / "notebooks" / "rnn_walkthrough.ipynb",
    P2 / "notebooks" / "pca_monitor_walkthrough.ipynb",
]


def check_notebooks(files: list[Path]) -> None:
    notebooks = [p for p in files if p.suffix == ".ipynb"]
    invalid = []
    for path in notebooks:
        try:
            notebook = json.loads(path.read_text(encoding="utf-8"))
            assert notebook["nbformat"] == 4 and isinstance(notebook["cells"], list)
        except Exception as error:  # noqa: BLE001
            invalid.append(f"{path.name}: {error}")
    check(not invalid, f"all {len(notebooks)} notebooks are valid notebook files", "; ".join(invalid))

    for path in WALKTHROUGHS:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        outputs = [o for c in code_cells for o in c.get("outputs", [])]
        errors = [o for o in outputs if o["output_type"] == "error"]
        images = [o for o in outputs if "image/png" in o.get("data", {})]
        final = "".join(
            "".join(o.get("text", "")) for o in code_cells[-1].get("outputs", [])
            if o["output_type"] == "stream"
        )
        executed = all(c.get("execution_count") for c in code_cells)
        check(executed and not errors and images and "checks passed" in final,
              f"{path.name}: every cell ran, no error, figures saved, final checks passed",
              f"{len(code_cells)} code cells, {len(images)} figures")


# --------------------------------------------------------------------------- 4
def check_python(files: list[Path]) -> None:
    failed = []
    scripts = [p for p in files if p.suffix == ".py"]
    with tempfile.TemporaryDirectory() as scratch:
        for index, path in enumerate(scripts):
            try:
                py_compile.compile(str(path), cfile=str(Path(scratch) / f"{index}.pyc"), doraise=True)
            except py_compile.PyCompileError as error:
                failed.append(f"{path.relative_to(ROOT)}: {error.msg.splitlines()[-1]}")
    check(not failed, f"all {len(scripts)} Python files compile", "; ".join(failed))


# --------------------------------------------------------------------------- 5
def rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def headline(table: list[dict], column: str = "nrmse", model: str | None = None) -> float:
    values = [float(r[column]) for r in table
              if r["horizon_min"] in ("5", "15", "30") and (model is None or r["model"] == model)]
    return sum(values) / len(values)


def check_numbers() -> None:
    """Each claim: (README, exact text that must appear, value recomputed from a result file)."""
    readme1 = (P1 / "README.md").read_text(encoding="utf-8")
    readme2 = (P2 / "README.md").read_text(encoding="utf-8")
    readme3 = (P3 / "README.md").read_text(encoding="utf-8")
    root = (ROOT / "README.md").read_text(encoding="utf-8")
    claims: list[tuple[str, str, str]] = []

    # ---- project 01
    rnn = rows(P1 / "outputs" / "day3_rnn_vs_persistence_nrmse_e60.csv")
    rnn25 = rows(P1 / "outputs" / "day3_rnn_vs_persistence_nrmse_e25.csv")
    team = rows(P1 / "outputs" / "team_notebook_recorded_metrics.csv")
    mlp = rows(P1 / "outputs" / "day2_validation_metrics.csv")
    rerun = rows(P1 / "outputs" / "team_gru_seed_scores.csv")
    rnn_score, persistence = headline(rnn, "rnn_nrmse"), headline(rnn, "persistence_nrmse")
    scores = {name: headline(team, model=name) for name in ("gru", "blend", "attention")}
    claims += [
        (readme1, f"{rnn_score:.4f}", "RNN headline NRMSE"),
        (readme1, f"{persistence:.4f}", "persistence headline NRMSE"),
        (readme1, f"{headline(mlp):.4f}", "MLP headline NRMSE"),
        (readme1, f"{headline(rnn25, 'rnn_nrmse'):.4f} at 25 epochs", "RNN at 25 epochs"),
        (readme1, f"**{scores['gru']:.4f}**", "GRU headline NRMSE"),
        (readme1, f"| {scores['blend']:.4f} |", "blend headline NRMSE"),
        (readme1, f"| {scores['attention']:.4f} |", "attention headline NRMSE"),
        (readme1, f"by {100 * (1 - rnn_score / persistence):.0f} %", "RNN reduction vs persistence"),
        (readme1, f"by {100 * (1 - rnn_score / headline(mlp)):.0f} %", "RNN reduction vs MLP"),
        (readme1, f"by {100 * (1 - scores['gru'] / persistence):.0f} %", "GRU reduction vs persistence"),
        (readme1, f"{100 * (1 - scores['gru'] / persistence):.1f} % and "
                  f"{100 * (1 - scores['attention'] / persistence):.1f} %", "skills quoted in Limitations"),
        (readme1, f"{float(rerun[-1]['overall_nrmse']):.5f} for the 3-seed mean", "GRU re-run mean"),
        (root, f"{float(rerun[-1]['overall_nrmse']):.5f}, notebook", "GRU re-run mean (root README)"),
    ]
    for row in rnn:
        claims.append((readme1, f"{float(row['rnn_nrmse']):.4f}",
                       f"RNN NRMSE {row['target'][:15]} at {row['horizon_min']} min"))

    # ---- project 02
    summary = json.loads((P2 / "outputs" / "results_summary.json").read_text())
    pca = summary["pca"]
    claims += [
        (readme2, f"{pca['alarm_burden_pct']:.2f} %", "alarm burden"),
        (readme2, f"{pca['cumulative_variance_pct_at_q']:.1f} %", "variance kept by 5 components"),
        (readme2, f"T² {pca['thresholds']['T2']:.2f}, Q {pca['thresholds']['Q']:.2f}", "alarm limits"),
        (readme2, f"Event recall {sum(w['detected'] for w in pca['windows'])}/{len(pca['windows'])}", "event recall"),
    ]
    for window in pca["windows"]:
        claims.append((readme2, f"{window['start_row']}–{window['end_row']} | yes | {window['coverage_pct']:.1f} %",
                       f"window {window['name']} rows and coverage"))
    for strategy in summary["threshold_study"]["strategies"]:
        claims.append((readme2, f"{strategy['burden_pct']:.{2 if strategy['burden_pct'] < 1 else 1}f} % | "
                                f"{strategy['n_extra_events']} |", f"threshold strategy {strategy['name'][:1]}"))
    seeds = summary["autoencoder"]["seeds"]
    claims.append((readme2, " / ".join(f"{seeds[k]['burden_pct']:.2f} %" for k in ("0", "1", "2")),
                   "autoencoder burden per seed"))

    # ---- project 03
    comparison = {r["algorithm"]: r for r in rows(P3 / "outputs" / "comparison_final_values.csv")}
    for name in comparison:
        value = float(comparison[name]["final_mean_best"])
        claims.append((readme3, f"{value:.4f}".replace("-", "−"), f"{name} mean of the re-run"))
    solution = rows(P3 / "gams" / "photobioreactor_optimal_control_solution.csv")
    claims.append((readme3, f"{float(solution[0]['J']):.5f}", "GAMS objective"))
    controls = [r for r in solution if r["record"] == "control"]
    claims.append((readme3, " / ".join(f"{float(r['Sin']):.3f}" for r in controls), "GAMS feed profile"))
    claims.append((readme3, " / ".join(f"{float(r['I0']):.1f}" for r in controls), "GAMS light profile"))

    missing = [f"{what}: '{text}'" for readme, text, what in claims if text not in readme]
    check(not missing, f"all {len(claims)} README numbers equal the result files",
          "; ".join(missing[:6]))


# --------------------------------------------------------------------------- 6
ORIGINAL_NOTEBOOKS = {
    "team_attention_gru_blend.ipynb",   # kept exactly as the teammate ran it
    "rnn_model_discovery.ipynb",
    "student_notebook.ipynb",
}


def check_hygiene(files: list[Path]) -> None:
    paths, emails = [], []
    for path in files:
        if path.suffix not in {".py", ".md", ".sql", ".ipynb", ".txt", ".gms", ".csv", ".json"}:
            continue
        if path.name in ORIGINAL_NOTEBOOKS or path.name == "verify_repo.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"/Users/[A-Za-z]|/home/[a-z]+/|C:\\\\Users", text):
            paths.append(str(path.relative_to(ROOT)))
        found = set(re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", text)) - {"a@b.c"}
        if found:
            emails.append(f"{path.relative_to(ROOT)}: {sorted(found)[0]}")
    check(not paths, "no local file paths in the files written for this repository", ", ".join(paths))
    check(not emails, "no e-mail addresses in the repository's text files", "; ".join(emails))


# ------------------------------------------------------------------------ --run
def run(command: list[str], cwd: Path, timeout: int) -> tuple[bool, str]:
    try:
        done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "timed out"
    lines = done.stdout.strip().splitlines() or done.stderr.strip().splitlines()
    last = lines[-1].strip() if lines else ""
    return done.returncode == 0, re.sub(r"/\S*/repo/", "", last)  # hide the temporary folder


def run_checks() -> None:
    present, last = run([sys.executable, "setup_course_files.py", "--check"], ROOT, 120)
    check(present, "course files are present with the right fingerprints", last)
    if not present:
        print("   (run `python setup_course_files.py` first; skipping the re-runs)")
        return

    with tempfile.TemporaryDirectory() as scratch:
        copy = Path(scratch) / "repo"
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__", "*.db"))
        python = sys.executable
        env_note = "in a temporary copy"

        ok, last = run([python, "run_monitor.py"], copy / P2.name, 900)
        check(ok, f"project 02: run_monitor.py passes its own 48 checks ({env_note})", last)
        same = (copy / P2.name / "outputs" / "summary.txt").read_text() == (P2 / "outputs" / "summary.txt").read_text()
        check(same, "project 02: regenerated summary.txt is identical to the versioned one")

        ok, last = run([python, "rnn_model.py"], copy / P1.name, 1800)
        check(ok, f"project 01: rnn_model.py runs ({env_note})", last)
        if ok:
            new = rows(copy / P1.name / "outputs" / "day3_rnn_vs_persistence_nrmse_e60.csv")
            old = rows(P1 / "outputs" / "day3_rnn_vs_persistence_nrmse_e60.csv")
            gap = max(abs(float(a["rnn_nrmse"]) - float(b["rnn_nrmse"])) for a, b in zip(new, old))
            check(gap < 1e-4, "project 01: re-trained RNN equals the versioned results",
                  f"largest difference {gap:.1e}")

        ok, last = run([python, "run_comparison.py"], copy / P3.name, 1800)
        check(ok, f"project 03: run_comparison.py passes its checks ({env_note})", last)
        ok, last = run([python, "check_gams_solution.py"], copy / P3.name / "gams", 600)
        check(ok, "project 03: GAMS solution agrees with the ODE simulator", last)

        ok, last = run([python, "sql/build_db.py"], copy, 600)
        check(ok, "SQL: database builds", last)
        ok, last = run([python, "sql/verify_sql.py"], copy, 600)
        check(ok, "SQL: verify_sql.py", last)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verification checks for the repository.")
    parser.add_argument("--run", action="store_true",
                        help="also re-run the projects in a temporary copy (minutes)")
    args = parser.parse_args()

    files = repository_files()
    check_contents(files)
    check_links(files)
    check_notebooks(files)
    check_python(files)
    check_numbers()
    check_hygiene(files)
    if args.run:
        run_checks()

    failed = 0
    for ok, label, detail in RESULTS:
        failed += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f": {detail}" if detail and (not ok or len(detail) < 90) else ""))
    print(f"  -> {len(RESULTS) - failed} of {len(RESULTS)} checks passed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
