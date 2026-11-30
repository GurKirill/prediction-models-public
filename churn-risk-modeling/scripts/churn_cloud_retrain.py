#!/usr/bin/env python3
"""Refit the registered model offline. Use --smoke to fit on made-up rows."""

import argparse
import json
from pathlib import Path

from churn.cloud_smoke import run_smoke
from churn.study import retrain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--version", default="retrain_v1")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, help="Fixture data seed, with --smoke only")
    args = parser.parse_args()
    if args.seed is not None and not args.smoke:
        parser.error("sample source and training seeds are fixed")
    if args.smoke:
        report = run_smoke(
            args.output_dir, args.version, 31 if args.seed is None else args.seed
        ).report
    else:
        report = retrain(args.output_dir, args.version)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                in {
                    "version",
                    "artifact_sha256",
                    "graph_sha256",
                    "parent_id",
                    "reproduced_graph",
                    "cloud_status",
                    "fit_counts",
                }
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
