#!/usr/bin/env python3
"""Write BigQuery SQL for the onboarding model. Deploy the smoke model only with --execute."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from uuid import uuid4

from activation.cloud_delivery import CloudConfig, ExportedModel, deploy_smoke, prepare_deployment
from activation.cloud_model import ServingSchema
from activation.cloud_smoke import open_smoke_run
from activation.modeling import activation_contract


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_dir", type=Path, help="Directory with the trained model or smoke output")
    parser.add_argument(
        "--model-version",
        metavar="VERSION",
        help="Prepare SQL for a model listed in the study summary",
    )
    parser.add_argument("--sql-dir", type=Path, help="Write SQL files for --model-version")
    parser.add_argument("--config", type=Path, help="Cloud configuration JSON")
    for name in ("project", "dataset", "location", "bucket", "prefix"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--upload-scripts", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--version", default=f"v{uuid4().hex[:12]}")
    parser.add_argument(
        "--execute", action="store_true", help="Enable actual GCS and BigQuery calls"
    )
    args = parser.parse_args()
    if args.model_version is not None and args.execute:
        parser.error("--model-version prepares SQL offline")
    if args.sql_dir and args.model_version is None:
        parser.error("--sql-dir requires --model-version")
    overrides = {
        name: getattr(args, name)
        for name in ("project", "dataset", "location", "bucket", "prefix", "upload_scripts")
        if getattr(args, name) is not None
    }
    try:
        config = (
            replace(CloudConfig.from_json(args.config), **overrides)
            if args.config
            else CloudConfig(**overrides)
        )
        if args.model_version is not None:
            root = Path(__file__).resolve().parents[1]
            summary = json.loads((root / "reports/study/summary.json").read_text())
            expected = summary["onnx_sha256"].get(f"models/{args.model_version}")
            if expected is None or args.artifact_dir.name != args.model_version:
                raise ValueError("Use a model version listed in the study summary and its matching directory")
            model = ExportedModel(
                args.artifact_dir / "model.onnx", expected, ServingSchema(activation_contract())
            )
            plan = prepare_deployment(model, config, args.model_version)
            if args.sql_dir:
                args.sql_dir.mkdir(parents=True, exist_ok=True)
                (args.sql_dir / "create_model.sql").write_text(plan.create_sql)
                (args.sql_dir / "predict.sql").write_text(plan.predict_sql)
            print(json.dumps(plan.audit(), indent=2))
            return
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    run = open_smoke_run(args.artifact_dir)
    if args.execute:
        summary = deploy_smoke(run, config, args.version)
        print(json.dumps({"status": summary["status"], "model_id": summary["model_id"]}))
    else:
        plan = prepare_deployment(run, config, args.version)
        path = run.directory / f"cloud-plan-{plan.version}.json"
        with path.open("x", encoding="utf-8") as output:
            json.dump(plan.audit(), output, indent=2)
            output.write("\n")
        print(path)


if __name__ == "__main__":
    main()
