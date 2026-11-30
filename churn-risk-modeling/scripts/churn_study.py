#!/usr/bin/env python3
"""Manage a registered SaaS study with its frozen inputs and evaluation store."""

import argparse
import json
from pathlib import Path

from churn.study import cache_only, final_only, prepare
from churn.study_data import generate_source, repository, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("generate-source", "prepare", "final-only", "cache-only")
    )
    parser.add_argument("--output", type=Path, help="Optional copy of a verified held-out result")
    args = parser.parse_args()
    if args.output and args.action not in ("cache-only", "final-only"):
        parser.error("--output applies only to result rendering")
    if args.action == "generate-source":
        try:
            generate_source(repository())
        except FileNotFoundError as exc:
            parser.error(str(exc))
        return
    if args.action == "prepare":
        report = prepare()
        print(
            json.dumps(
                {k: report[k] for k in ("version", "graph_sha256", "selected_C", "fit_counts")}
            )
        )
        return
    report = final_only() if args.action == "final-only" else cache_only()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write(args.output, report)
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
