"""Run a .sql file against the repository database and print each result as a table.

    python sql/run_query.py                 list the queries in sql/queries/
    python sql/run_query.py 05              run sql/queries/05_*.sql
    python sql/run_query.py my_query.sql    run any .sql file of yours
    python sql/run_query.py -c "SELECT * FROM rig_settings"
    python sql/run_query.py --all           run every numbered query

Options:
    --show-sql    also print the text of the query
    --db PATH     use another database file

A file may hold several statements separated by ';'. They run in order and
one table is printed per SELECT.

Build the database first with ``python sql/build_db.py``.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

SQL_DIR = Path(__file__).resolve().parent
QUERIES = SQL_DIR / "queries"
DATABASE = SQL_DIR / "imperial_summer_school.db"


def cell_text(value) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, float):
        value = value + 0.0  # turns -0.0 into 0.0
        text = f"{value:.6f}".rstrip("0").rstrip(".")
        return text if text not in ("", "-") else "0"
    return str(value)


def table_text(columns: list[str], rows: list[tuple]) -> str:
    """Plain-text table: numbers right-aligned, text left-aligned."""
    cells = [[cell_text(value) for value in row] for row in rows]
    numeric = [
        bool(rows) and all(isinstance(row[i], (int, float)) or row[i] is None for row in rows)
        for i in range(len(columns))
    ]
    widths = [
        max([len(columns[i])] + [len(line[i]) for line in cells])
        for i in range(len(columns))
    ]

    def render(texts):
        return "  ".join(
            text.rjust(width) if right else text.ljust(width)
            for text, width, right in zip(texts, widths, numeric)
        ).rstrip()

    lines = [render(columns), "  ".join("-" * width for width in widths)]
    lines += [render(line) for line in cells]
    lines.append(f"({len(rows)} row{'' if len(rows) == 1 else 's'})")
    return "\n".join(lines)


def description(path: Path) -> str:
    """First comment line of a .sql file."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("--"):
            return line.lstrip("- ").strip()
    return ""


def statements(sql: str) -> list[str]:
    """Split a script into complete statements (sqlite3 decides where each ends)."""
    result, current = [], ""
    for line in sql.splitlines(keepends=True):
        current += line
        if sqlite3.complete_statement(current):
            if current.strip():
                result.append(current.strip())
            current = ""
    if current.strip():
        result.append(current.strip())
    return result


def is_only_comments(statement: str) -> bool:
    return all(
        not line.strip() or line.strip().startswith("--")
        for line in statement.splitlines()
    )


def run_sql(connection: sqlite3.Connection, sql: str, show_sql: bool = False) -> str:
    """Run a script and return the printed tables as one string."""
    blocks = []
    for statement in statements(sql):
        if is_only_comments(statement):
            continue
        cursor = connection.execute(statement)
        if cursor.description is None:  # CREATE VIEW, DROP VIEW, ...
            continue
        if show_sql:
            blocks.append(statement)
        blocks.append(table_text([column[0] for column in cursor.description], cursor.fetchall()))
    return "\n\n".join(blocks)


def find_query(name: str) -> Path:
    path = Path(name)
    if path.is_file():
        return path
    if name.isdigit():
        found = sorted(QUERIES.glob(f"{int(name):02d}_*.sql"))
        if len(found) == 1:
            return found[0]
        raise SystemExit(f"Expected one query {int(name):02d}_*.sql in sql/queries/, found {len(found)}")
    raise SystemExit(f"No such file: {name}")


def open_database(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise SystemExit(f"{path} does not exist. Build it with: python sql/build_db.py")
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)  # read-only
    return connection


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a .sql file against the repository database.")
    parser.add_argument("file", nargs="?", help=".sql file, or the number of a query in sql/queries/")
    parser.add_argument("-c", dest="text", metavar="SQL", help="a query typed on the command line")
    parser.add_argument("--all", action="store_true", help="run every numbered query")
    parser.add_argument("--show-sql", action="store_true", help="also print the text of the query")
    parser.add_argument("--db", type=Path, default=DATABASE, help="another database file")
    args = parser.parse_args()

    if args.text is None and args.file is None and not args.all:
        print("Queries in sql/queries/:")
        for path in sorted(QUERIES.glob("*.sql")):
            print(f"  {path.name:<46}{description(path)}")
        print("\nRun one with its number:  python sql/run_query.py 05")
        return 0

    connection = open_database(args.db)
    try:
        if args.all:
            for path in sorted(QUERIES.glob("*.sql")):
                print(f"\n=== {path.name}: {description(path)}\n")
                print(run_sql(connection, path.read_text(encoding="utf-8"), args.show_sql))
        elif args.text is not None:
            print(run_sql(connection, args.text, args.show_sql))
        else:
            path = find_query(args.file)
            print(f"{path.name}: {description(path)}\n")
            print(run_sql(connection, path.read_text(encoding="utf-8"), args.show_sql))
    except sqlite3.Error as error:
        print(f"\nSQL ERROR: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
