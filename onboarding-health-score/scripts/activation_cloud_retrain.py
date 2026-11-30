#!/usr/bin/env python3
"""Retrain the onboarding model offline. Use --smoke for the small serving check."""

import argparse
import json
from pathlib import Path

from activation.study import MODELS, retrain
from activation.cloud_smoke import retrain_smoke, create_smoke_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--previous", type=Path, help="Parent of a disposable smoke retrain")
    parser.add_argument("--version", default="v2", help="Version name for the retrained model")
    args = parser.parse_args()
    if args.smoke:
        if args.output is None:
            parser.error("Smoke requires --output")
        run = (
            retrain_smoke(args.previous, args.output)
            if args.previous
            else create_smoke_run(args.output)
        )
        report = {"artifact": str(run.artifact), "sha256": run.sha256, "generation": run.generation}
    else:
        if args.previous:
            parser.error("Use --previous only with --smoke. The registered run uses its original parent.")
        report = retrain(args.output or MODELS / args.version, args.version)
    print(json.dumps(report | {"cloud_parity": "NOT_RUN"}))


if __name__ == "__main__":
    main()
