"""Fetch the course files this repository needs but does not contain.

This repository holds my own work from the Imperial summer school. The
datasets and the starter code written by the course team are NOT copied
here; they stay in the course's public GitHub repositories. This script
downloads exactly the files my code needs, from a fixed version (commit)
of those repositories, and checks every file against a known SHA-256
fingerprint, so the numbers in this repository can be reproduced.

A SHA-256 fingerprint is a short code computed from a file's contents: if
even one character of the file changes, the code changes. Matching codes
mean the file is byte-for-byte the one I used.

Usage (from the repository root)::

    python setup_course_files.py            download what is missing
    python setup_course_files.py --check    only report what is present
    python setup_course_files.py --from-folder "/path/to/a/local/copy"
                                            copy from a folder you already
                                            have instead of downloading
                                            (files are found by name and
                                            accepted only if the
                                            fingerprint matches)

Only the Python standard library is used, so it runs before anything else
is installed.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORG = "https://raw.githubusercontent.com/AISL-at-Imperial-College-London"

# Course repository for the CSTR forecasting project, at the commit my local
# copy matched file for file (27 July 2026, "Add project introduction slides").
CSTR_REPO = "supervised-learning-project-summer-schoo-"
CSTR_COMMIT = "40d744f48612754ed5f64f93deccb287732156f6"
CSTR_DIR = "01_cstr_forecasting"

# Course repository for the anomaly-detection project (30 July 2026).
RIG_REPO = "unsupervised_learning_project"
RIG_COMMIT = "ff8dc6f3fc095ecb10b74ca3111d1e8592b742d2"
RIG_DIR = "02_co2_rig_anomaly_detection"

# (repository, commit, path in the course repository, destination folder here, sha256)
FILES = [
    # --- CSTR: data
    (CSTR_REPO, CSTR_COMMIT, "data/cstr_train.csv", CSTR_DIR,
     "3a1d13866c53fe9247803ced019a0402122922e91ae0c4fa1d6a6413a0ed0615"),
    (CSTR_REPO, CSTR_COMMIT, "data/cstr_validation.csv", CSTR_DIR,
     "457905e58595d460fd615f9b4579e53e8df5b5e5017142a8f5c365a8e300f6bf"),
    (CSTR_REPO, CSTR_COMMIT, "data/metadata.json", CSTR_DIR,
     "e431330a2859c0f5326ceae5b96aee67760182d7480cbb0dd63caf024d39d09c"),
    # --- CSTR: starter code written by the course team (windows, metrics, MLP tutorial)
    (CSTR_REPO, CSTR_COMMIT, "cstr_project/__init__.py", CSTR_DIR,
     "3d2982ba03f2eaa851fad52978b77b40db4fc404d35c371b0e81caf2ac5bca52"),
    (CSTR_REPO, CSTR_COMMIT, "cstr_project/data.py", CSTR_DIR,
     "9a1d2c3a331997ae40304025d59e82d99545cef42cf6d5af2552b5eefdf52a71"),
    (CSTR_REPO, CSTR_COMMIT, "cstr_project/metrics.py", CSTR_DIR,
     "9ab46aca287b5d575eeb2c21691ac0d032535891a069fdba9be842fa2bf3e20f"),
    (CSTR_REPO, CSTR_COMMIT, "cstr_project/spec.py", CSTR_DIR,
     "3037817150f54697a224ae4563801875828702069013e851a36715d8a6109068"),
    (CSTR_REPO, CSTR_COMMIT, "cstr_project/warmup_model.py", CSTR_DIR,
     "80013f05372486a9783502c96cc57ed4a403165104e216f7b49aa4333b3b436a"),
    (CSTR_REPO, CSTR_COMMIT, "mlp_tutorial.py", CSTR_DIR,
     "1aac93bd5e55b32b4c9196e69cffd61d980a9f48422dcb0cc47769f030a1885e"),
    # --- CO2 rig: data
    (RIG_REPO, RIG_COMMIT, "time_series/train/train_dataset.csv", RIG_DIR,
     "711c93c04a8611db208d1753a2540dce916581d6b798e6aa2c8683f812be583b"),
    (RIG_REPO, RIG_COMMIT, "time_series/test/test_dataset.csv", RIG_DIR,
     "95843a91b24a3df7d44f2cb41849f6251ea70dd9230038866c88e7cca9b6be8e"),
    (RIG_REPO, RIG_COMMIT, "time_series/test/larger_test_dataset.csv", RIG_DIR,
     "f21d489de0a197284ac47494edddf24262b15bc9abdd4bb464d838e321dc4f4b"),
]


def destination(course_path: str, folder: str) -> Path:
    """Where a course file lives in this repository."""
    relative = course_path.removeprefix("time_series/")
    return ROOT / folder / relative


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_local(name: str, expected: str, folder: Path) -> Path | None:
    """A file called `name` anywhere under `folder` with the right fingerprint."""
    for candidate in folder.rglob(name):
        if any(part in {".venv", ".git", "__pycache__"} for part in candidate.parts):
            continue
        if candidate.is_file() and sha256(candidate) == expected:
            return candidate
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="report the state of each file and change nothing")
    parser.add_argument("--from-folder", type=Path, default=None,
                        help="copy matching files from this local folder instead of downloading")
    args = parser.parse_args()

    problems = 0
    for repo, commit, course_path, folder, expected in FILES:
        target = destination(course_path, folder)
        label = str(target.relative_to(ROOT))
        if target.exists():
            if sha256(target) == expected:
                print(f"  [ok]       {label}")
                continue
            print(f"  [DIFFERENT] {label}: present but not the version this repository was built with")
            problems += 1
            continue
        if args.check:
            print(f"  [missing]  {label}")
            problems += 1
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        if args.from_folder is not None:
            source = find_local(Path(course_path).name, expected, args.from_folder)
            if source is None:
                print(f"  [NOT FOUND] {label}: no file with the right fingerprint under {args.from_folder}")
                problems += 1
                continue
            shutil.copyfile(source, target)
            print(f"  [copied]   {label}")
        else:
            url = f"{ORG}/{repo}/{commit}/{course_path}"
            temporary = target.with_suffix(target.suffix + ".part")
            try:
                with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as out:
                    shutil.copyfileobj(response, out)
            except Exception as error:  # network problem, file moved, ...
                temporary.unlink(missing_ok=True)
                print(f"  [FAILED]   {label}: {error}")
                problems += 1
                continue
            if sha256(temporary) != expected:
                temporary.unlink()
                print(f"  [REJECTED] {label}: downloaded file does not match the expected fingerprint")
                problems += 1
                continue
            temporary.replace(target)
            print(f"  [fetched]  {label}")

    total = len(FILES)
    print(f"\n{total - problems} of {total} course files in place.")
    if problems and not args.check:
        print("Some files are missing. The projects that need them will say so when run.")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
