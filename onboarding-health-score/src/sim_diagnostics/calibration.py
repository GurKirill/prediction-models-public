"""Execute one bounded, development-only generator candidate and retain its evidence."""

import argparse
import json
import os
import time
from hashlib import sha256
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from saas_sim.config import config_dict, load_config, resolve
from saas_sim.simulator import generate

from .bands import development_bands, development_rows
from .oracle import load_checkpoints, paired_oracle_auc, replay, sample_strata, summarize_paths


def run_candidate(
    config, destination, *, rollouts, positive_cap, negative_cap, replicates, provenance=None
):
    """Create one immutable local attempt. Input config and source defaults are read-only."""
    params = (rollouts, positive_cap, negative_cap, replicates)
    if any(type(n) is not int or n < 1 for n in params):
        raise ValueError("Rollout, sampling and bootstrap limits must be positive integers")
    cfg = resolve(config)
    dest = Path(destination).resolve()
    if dest.exists():
        raise FileExistsError(f"Candidate destination already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".candidate-") as temporary:
        stage = Path(temporary) / "attempt"
        private = stage / "truth"
        warehouse = stage / "warehouse"
        diagnostic = stage / "diagnostics"
        diagnostic.mkdir(parents=True)
        generation = generate(cfg, warehouse, private)
        report = {
            "scope": "development",
            "provenance": provenance
            if provenance is not None
            else {"source": "supplied_config", "candidate_id": None},
            "configuration": config_dict(cfg),
            "generation": dict(
                fingerprint=generation.fingerprint,
                rows=generation.rows,
                hashes=generation.hashes,
                defects=generation.defects,
                seconds=generation.seconds,
                peak_rss_bytes=generation.peak_rss_bytes,
            ),
            "sampling": {
                "positive_cap": positive_cap,
                "negative_cap": negative_cap,
                "replicates": replicates,
                "rollouts": rollouts,
                "seed": cfg.seed,
            },
            "development": development_bands(warehouse, private, cfg),
            "oracle": {},
        }
        for project in ("activation", "churn"):
            rows, block = development_rows(warehouse, cfg, project)
            chosen = sample_strata(
                rows, positives=positive_cap, negatives=negative_cap, seed=cfg.seed
            )
            start = time.monotonic()
            checkpoints = load_checkpoints(private, chosen, cfg)
            paths = replay(checkpoints, project, rollouts, cfg)
            duration = time.monotonic() - start
            summary = summarize_paths(chosen, paths)
            score = paired_oracle_auc(
                summary, project=project, replicates=replicates, seed=cfg.seed
            )
            saved = summary[
                [
                    "org_id",
                    "cutoff_ts",
                    "label_as_of",
                    "label",
                    "original_stratum",
                    "weight",
                    "positive_paths",
                    "rollouts",
                    "probability",
                    "mc_low",
                    "mc_high",
                    "mc_se",
                ]
            ].copy()
            saved.attrs = {}
            saved.to_parquet(diagnostic / f"{project}-sample.parquet", index=False)
            strata = {
                name: {
                    "available": int(rows.label.eq(label).sum()),
                    "selected": int(chosen.original_stratum.eq(label).sum()),
                }
                for name, label in (("positive", 1), ("negative", 0))
            }
            report["oracle"][project] = dict(
                cohort={
                    "eligible": len(rows),
                    "unknown_labels": int(rows.label.isna().sum()),
                    "labeled": int(rows.label.count()),
                    "unique_orgs": int(rows.org_id.nunique()),
                    "snapshots": int(rows.cutoff_ts.nunique()) if project == "churn" else None,
                },
                strata=strata,
                k=rollouts,
                rows=len(chosen),
                paths=len(paths),
                label_as_of=block.label_as_of.isoformat(),
                seconds=duration,
                score=score,
            )
        statuses = [v["status"] for v in report["development"]["bands"].values()]
        statuses.extend(r["score"]["oracle_band"]["status"] for r in report["oracle"].values())
        report["status"] = (
            "completed_with_undefined_controls" if "undefined" in statuses else "completed"
        )
        (stage / "profile.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        os.rename(stage, dest)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode-config", type=Path, required=True)
    parser.add_argument("--world", choices=("A", "B"), required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, help="Versioned candidate catalog JSON")
    parser.add_argument("--candidate", help="Candidate identifier from the catalog")
    parser.add_argument(
        "--overrides", type=Path, help="Optional JSON mapping of additional simulator coefficients"
    )
    parser.add_argument("--rollouts", type=int)
    parser.add_argument("--positive-cap", type=int)
    parser.add_argument("--negative-cap", type=int)
    parser.add_argument("--replicates", type=int)
    args = parser.parse_args(argv)
    cfg = load_config(args.mode_config, world=args.world)
    if bool(args.catalog) != bool(args.candidate):
        parser.error("Provide both --catalog and --candidate to replay a recorded candidate")
    provenance = {
        "source": "cli",
        "mode_file": args.mode_config.name,
        "candidate_id": args.candidate,
        "catalog_sha256": None,
        "candidate_overrides": {},
        "explicit_overrides": {},
    }
    if args.catalog:
        catalog_bytes = args.catalog.read_bytes()
        catalog = json.loads(catalog_bytes)
        candidate = catalog["candidates"][args.candidate]
        if candidate["world"] != args.world:
            parser.error("Selected candidate world differs from --world")
        if candidate["mode"] != cfg.mode:
            parser.error("Selected candidate mode differs from --mode-config")
        provenance.update(
            catalog_sha256=sha256(catalog_bytes).hexdigest(),
            candidate_overrides=candidate["overrides"],
        )
        cfg = replace(cfg, simulation={**catalog["base"][args.world], **candidate["overrides"]})
    if args.overrides:
        explicit = json.loads(args.overrides.read_text())
        provenance["explicit_overrides"] = explicit
        cfg = replace(cfg, simulation={**cfg.simulation, **explicit})
    limits = cfg.diagnostics

    def limit(value, key):
        return limits[key] if value is None else value

    run_candidate(
        cfg,
        args.destination,
        provenance=provenance,
        rollouts=limit(args.rollouts, "rollouts"),
        positive_cap=limit(args.positive_cap, "positive_cap"),
        negative_cap=limit(args.negative_cap, "negative_cap"),
        replicates=limit(args.replicates, "bootstrap"),
    )
    print(args.destination.resolve() / "profile.json")


if __name__ == "__main__":
    main()
