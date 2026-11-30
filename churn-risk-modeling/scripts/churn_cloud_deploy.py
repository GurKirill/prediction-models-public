#!/usr/bin/env python3
"""Write BigQuery SQL for a verified churn model or a smoke run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from churn.cloud_bigquery import CloudConfig, CloudUnavailable, deploy_smoke
from churn.cloud_smoke import load_smoke


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument(
        "--exported-model", action="store_true", help="Prepare SQL for a model listed in the study summary"
    )
    parser.add_argument("--sql-dir", type=Path, help="Write rendered sample SQL locally")
    parser.add_argument("--config", type=Path, help="Read the five cloud fields from JSON")
    fields = ("project", "dataset", "location", "bucket", "prefix")
    for field in fields:
        parser.add_argument(f"--{field}")
    parser.add_argument(
        "--execute", action="store_true", help="Explicitly contact GCS and BigQuery using ADC"
    )
    args = parser.parse_args()
    values = {field: getattr(args, field) for field in fields}
    try:
        if args.config:
            if any(value is not None for value in values.values()):
                parser.error("use --config or all five cloud fields")
            config = CloudConfig.from_json(args.config)
        else:
            config = CloudConfig(**values)
        if args.exported_model:
            from churn.study import prepare_sql

            if args.execute or not args.sql_dir:
                parser.error("--exported-model requires --sql-dir and runs offline")
            root = Path(__file__).resolve().parents[1]
            summary = json.loads((root / "reports/study/summary.json").read_text())
            version = args.artifact_dir.name
            expected = summary["onnx_sha256"].get(f"models/{version}")
            if expected is None:
                raise ValueError(f"Unknown exported model version: {version}")
            graph = (args.artifact_dir / "model.onnx").read_bytes()
            if sha256(graph).hexdigest() != expected:
                raise ValueError("Model SHA-256 differs from the study summary")
            args.sql_dir.mkdir(parents=True, exist_ok=True)
            report = prepare_sql(args.sql_dir, version, graph, config) | {"cloud_status": "NOT_RUN"}
        else:
            report = deploy_smoke(load_smoke(args.artifact_dir), config, execute=args.execute)
    except (ValueError, OSError, CloudUnavailable) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
