"""Check CE unit coverage gates from coverage.py JSON output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _percent(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 100.0
    return (float(numerator) / float(denominator)) * 100.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coverage_json", type=Path)
    parser.add_argument("--min-line", type=float, required=True)
    parser.add_argument("--min-branch", type=float, required=True)
    args = parser.parse_args()

    payload = json.loads(args.coverage_json.read_text(encoding="utf-8"))
    totals = payload["totals"]

    line_percent = float(totals["percent_covered"])
    branch_percent = _percent(
        totals.get("covered_branches", 0),
        totals.get("num_branches", 0),
    )

    failures: list[str] = []
    if line_percent < args.min_line:
        failures.append(
            f"line coverage {line_percent:.2f}% is below {args.min_line:.2f}%"
        )
    if branch_percent < args.min_branch:
        failures.append(
            f"branch coverage {branch_percent:.2f}% is below {args.min_branch:.2f}%"
        )

    print(
        "Coverage gates: "
        f"line={line_percent:.2f}%/{args.min_line:.2f}%, "
        f"branch={branch_percent:.2f}%/{args.min_branch:.2f}%"
    )
    if failures:
        for failure in failures:
            print(f"Coverage gate failed: {failure}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
