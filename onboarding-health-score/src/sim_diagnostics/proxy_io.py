"""Public-warehouse bridge for the fixed-oracle proxy control."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from io import BytesIO
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from saas_sim.config import config_dict, resolve
from saas_sim.simulator import fingerprint, table_hash
from temporal_ml.config import Config, as_utc
from temporal_ml.feature_primitives import audit_records
from temporal_ml.io import read_warehouse
from temporal_ml.labels import activation_labels, churn_labels
from temporal_ml.pit import PITLoader, PUBLIC_TABLES
from temporal_ml.splits import make_role_splits
from .oracle import sample_strata
from .proxies import KEYS, digest, matched_sample, prepare_manifest, screen_proxies

ORACLE_TOLERANCE = 1e-10


@dataclass(frozen=True)
class TargetSpec:
    project: str
    cutoff_age_days: int | None
    horizon_days: int | None
    grace_days: int | None
    lag_days: int
    retry_days: int
    outcome_start_day: int | None
    outcome_weeks: int | None
    min_active_weeks: int | None
    exclude_mobile_incidents: bool
    eligibility: str
    positive_outcome: str


@dataclass(frozen=True)
class OracleReference:
    world: str
    seed: int
    generator_fingerprint: str
    generation_table_hashes: dict
    target: TargetSpec
    scope: str
    label_as_of: str
    sample_sha256: str
    report_sha256: str
    generation_report_sha256: str
    configuration_sha256: str
    historical_configuration_sha256: str
    generation_configuration_sha256: str
    control_identity_sha256: str
    historical_source_sha256: dict
    sampling: dict
    strata: dict
    eligible: int
    labeled: int
    point: float
    oracle_band_status: str
    sample_cells: list
    rollouts: int


def _target(cfg, project):
    if project == "churn":
        return TargetSpec(
            project,
            None,
            cfg.churn_horizon_days,
            cfg.churn_grace_days,
            cfg.label_lag_days,
            cfg.retry_days,
            None,
            None,
            None,
            False,
            "external, active, at least 60 days since latest activation at monthly cutoff",
            "lapse in [cutoff, cutoff+horizon), no reactivation through lapse+grace",
        )
    if project == "activation":
        return TargetSpec(
            project,
            cfg.activation_days,
            None,
            None,
            cfg.label_lag_days,
            cfg.retry_days,
            cfg.activation_outcome_start_day,
            cfg.activation_outcome_weeks,
            cfg.activation_min_weeks,
            True,
            "external and active at signup plus own cutoff age",
            "attendance_recorded in the minimum number of distinct outcome weeks",
        )
    raise ValueError("Unsupported target")


def _role(cfg, project):
    dates = pd.Series([], dtype="datetime64[ns, UTC]")
    return make_role_splits(pd.DataFrame({"cutoff_ts": dates, "signup_ts": dates}), cfg, project)[
        "development"
    ]


def _control_inputs(cfg, project):
    # The generator's own fingerprint includes its inputs and trusted local
    # simulator sources. Model search and diagnostic defaults do not enter it.
    block = _role(cfg, project)
    return dict(
        generator=fingerprint(cfg),
        mode=cfg.mode,
        target=asdict(_target(cfg, project)),
        development_start=block.row_start.isoformat(),
        development_end=block.row_end.isoformat(),
        label_as_of=block.label_as_of.isoformat(),
    )


def _verify_generator_sources(recorded):
    root = Path(inspect.getfile(fingerprint)).parent
    expected = {
        f"src/saas_sim/{p.name}": sha256(p.read_bytes()).hexdigest() for p in root.glob("*.py")
    }
    # Historical map keys are identifiers only. Open files selected by the
    # current package, never a supplied path. Other historical revisions remain evidence.
    if (
        not isinstance(recorded, dict)
        or {key: value for key, value in recorded.items() if key.startswith("src/saas_sim/")}
        != expected
    ):
        raise ValueError("Recorded generator source hashes disagree with the verified simulator")


def _effective_sampling(caps, bootstrap_key, k, seed, mode, score):
    settings = dict(
        rollouts=caps["rollouts"],
        bootstrap=caps[bootstrap_key],
        positive_cap=caps["positive_cap"],
        negative_cap=caps["negative_cap"],
        seed=caps.get("seed", seed),
    )
    required_draws = {"quick": 100, "medium": 300, "full": 1000}[mode]
    if (
        any(
            type(settings[name]) is not int or settings[name] < 1
            for name in ("rollouts", "bootstrap", "positive_cap", "negative_cap")
        )
        or settings["rollouts"] != k
        or settings["seed"] != seed
        or settings["bootstrap"] != required_draws
    ):
        raise ValueError("Inconsistent effective oracle sampling settings")
    if mode == "full" and (k, settings["positive_cap"], settings["negative_cap"]) != (
        4000,
        1000,
        3000,
    ):
        raise ValueError("Full proxy control requires the fixed high-precision oracle sample")
    coverage = score["snapshots"].get("bootstrap_usable")
    if coverage is not None and (
        len(coverage) != settings["bootstrap"]
        or any(
            type(count) is not int or not 0 <= count <= score["snapshots"]["point_usable"]
            for count in coverage
        )
        or (
            "valid_replicates" in score["probability"]
            and score["probability"]["valid_replicates"] != sum(count > 0 for count in coverage)
        )
    ):
        raise ValueError("Recorded oracle bootstrap coverage contradicts execution settings")
    return settings


def _sample_point(sample, project):
    parts = sample.groupby("cutoff_ts", sort=True) if project == "churn" else [("pooled", sample)]
    cells = []
    auc = []
    for key, rows in parts:
        positive = int(rows.label.sum())
        usable = 0 < positive < len(rows)
        cells.append(
            dict(cell=str(key), positive=positive, negative=len(rows) - positive, usable=usable)
        )
        if usable:
            auc.append(
                roc_auc_score(rows.label.astype(int), rows.probability, sample_weight=rows.weight)
            )
    return (float(np.mean(auc)) if auc else None), cells


def normalize_oracle_reference(
    oracle_report,
    oracle_sample_path,
    config,
    project,
    *,
    generation_profile=None,
    expected_sample_sha256=None,
):
    """Validate caller-supplied evidence; return its normalized reference and exact sample."""
    cfg = resolve(config)
    settings = config_dict(cfg)
    target = _target(cfg, project)
    report = oracle_report
    base = generation_profile if generation_profile is not None else report
    control_inputs = _control_inputs(cfg, project)
    historical = Config(**report["configuration"])
    if (
        report["scope"] != "development"
        or base["scope"] != "development"
        or _control_inputs(historical, project) != control_inputs
    ):
        raise ValueError("Oracle generation, target, scope or role calendar mismatch")
    if "oracle" in report:
        if generation_profile is not None or project not in report["oracle"]:
            raise ValueError("Expected a primary profile for the requested target")
        data = report["oracle"][project]
        eligible, labeled = data["cohort"]["eligible"], data["cohort"]["labeled"]
        selected, k = data["rows"], data["k"]
        caps = report["sampling"]
        if caps["seed"] != cfg.seed:
            raise ValueError("Inconsistent primary sampling seed")
        bootstrap_key = "replicates"
    else:
        if (
            generation_profile is None
            or project != "activation"
            or cfg.activation_days != 7
            or report.get("project") != project
            or report.get("variant") != "own-cutoff-d7"
            or _control_inputs(replace(Config(**base["configuration"]), activation_days=7), project)
            != control_inputs
        ):
            raise ValueError("Need a matching day-seven report and original generation profile")
        data = report
        eligible, labeled, selected, k = (
            data[f] for f in ("eligible", "labeled", "selected", "rollouts")
        )
        caps = report
        bootstrap_key = "bootstrap"
        _verify_generator_sources(report.get("source_sha256"))
    sampling = _effective_sampling(caps, bootstrap_key, k, cfg.seed, cfg.mode, data["score"])
    if base["generation"]["fingerprint"] != control_inputs["generator"]:
        raise ValueError("Generator fingerprint mismatch")
    hashes = base["generation"]["hashes"]
    if not PUBLIC_TABLES <= hashes.keys() or any(
        not isinstance(v, str) or len(v) != 64 for v in hashes.values()
    ):
        raise ValueError("Missing generation table hashes")
    version = _role(cfg, project).label_as_of
    if as_utc(data["label_as_of"], midnight=True) != version:
        raise ValueError("Oracle extraction differs from configured development version")
    payload = Path(oracle_sample_path).read_bytes()
    sample_hash = sha256(payload).hexdigest()
    if expected_sample_sha256 is not None and sample_hash != expected_sample_sha256:
        raise ValueError("Fixed sample SHA-256 mismatch")
    s = pd.read_parquet(BytesIO(payload))
    if (
        not len(s)
        or s[
            [
                *KEYS,
                "label_as_of",
                "label",
                "original_stratum",
                "weight",
                "rollouts",
                "positive_paths",
                "probability",
            ]
        ]
        .isna()
        .any()
        .any()
        or len(s) != selected
        or not s.label_as_of.eq(version).all()
        or s.duplicated(KEYS).any()
        or not s.label.isin([0, 1]).all()
        or not s.original_stratum.isin([0, 1]).all()
        or not s.original_stratum.eq(s.label).all()
        or not np.isfinite(s.weight).all()
        or not s.weight.ge(1).all()
        or not s.rollouts.eq(k).all()
        or k < 1
        or not s.positive_paths.between(0, k).all()
        or not s.positive_paths.mod(1).eq(0).all()
        or not s.probability.eq(s.positive_paths / k).all()
    ):
        raise ValueError("Invalid sample evidence, strata, versions or rollout probabilities")
    identity = {
        "world": cfg.world,
        "seed": cfg.seed,
        "project": project,
        "target": project,
        "cutoff_age_days": target.cutoff_age_days,
        "horizon_days": target.horizon_days,
    }
    for field, expected in identity.items():
        if field in s and (s[field].isna().any() or not s[field].eq(expected).all()):
            raise ValueError(f"Sample {field} mismatch")
    if (
        project == "activation"
        and "signup_ts" in s
        and not (s.signup_ts + pd.Timedelta(days=cfg.activation_days)).eq(s.cutoff_ts).all()
    ):
        raise ValueError("Sample prediction age mismatch")
    strata = {}
    for label, name in ((0, "negative"), (1, "positive")):
        weights = s.loc[s.label.eq(label), "weight"]
        n = len(weights)
        available = round(float(weights.iloc[0]) * n) if n else 0
        if n != min(available, caps[f"{name}_cap"]) or (n and not weights.eq(available / n).all()):
            raise ValueError("Sample counts and original IPW disagree")
        strata[name] = dict(available=available, selected=n)
    if (
        sum(x["available"] for x in strata.values()) != labeled
        or not selected <= labeled <= eligible
        or ("strata" in data and data["strata"] != strata)
    ):
        raise ValueError("Oracle profile and sample strata disagree")
    score = data["score"]
    point, cells = _sample_point(s, project)
    recorded = score["probability"]["estimate"]
    if (
        point is None
        or recorded is None
        or not 0 <= recorded <= 1
        or abs(point - recorded) > ORACLE_TOLERANCE
        or score["oracle_band"]["estimate"] != recorded
        or score["snapshots"]["total"] != len(cells)
        or score["snapshots"]["point_usable"] != sum(c["usable"] for c in cells)
        or score["organizations"] != s.org_id.nunique()
        or score["positives"] != int(s.label.sum())
    ):
        raise ValueError("Recorded oracle point or eligible sample cells mismatch")
    ref = OracleReference(
        world=cfg.world,
        seed=cfg.seed,
        generator_fingerprint=control_inputs["generator"],
        generation_table_hashes=dict(hashes),
        target=target,
        scope="development",
        label_as_of=version.isoformat(),
        sample_sha256=sample_hash,
        report_sha256=digest(report),
        generation_report_sha256=digest(base),
        configuration_sha256=digest(settings),
        historical_configuration_sha256=digest(report["configuration"]),
        generation_configuration_sha256=digest(base["configuration"]),
        control_identity_sha256=digest(
            dict(
                inputs=control_inputs,
                sampling=sampling,
                sample_sha256=sample_hash,
                point=recorded,
                table_hashes=hashes,
            )
        ),
        historical_source_sha256=dict(report.get("source_sha256", {})),
        sampling=sampling,
        strata=strata,
        eligible=eligible,
        labeled=labeled,
        point=float(recorded),
        oracle_band_status=score["oracle_band"]["status"],
        sample_cells=cells,
        rollouts=k,
    )
    return ref, s


def _population(loader, block, cfg, project, builder):
    if project == "activation":
        delay = pd.Timedelta(days=cfg.activation_days)
        parts = [
            builder(
                loader,
                block.row_end + delay,
                project=project,
                d=cfg.activation_days,
                since=block.row_start + delay,
                retry_days=cfg.retry_days,
            )
        ]
    else:
        parts = [
            builder(loader, at, project=project, retry_days=cfg.retry_days)
            for at in pd.date_range(block.row_start, block.row_end, freq="MS", inclusive="left")
        ]
    reasons: Counter = Counter()
    reads = []
    for part in parts:
        reasons.update(part.attrs["reason_counts"])
        reads.extend(part.attrs["read_audits"])
    pop = pd.concat(parts, ignore_index=True)
    # Never forward arbitrary fields from the population callback to production features.
    cols = [*KEYS, "signup_ts"]
    pop = pop[cols].copy()
    pop.attrs = {}
    if pop.duplicated(KEYS).any():
        raise ValueError("Duplicate eligible snapshot")
    role_date = pop.cutoff_ts if project == "churn" else pop.signup_ts
    if not role_date.between(block.row_start, block.row_end, inclusive="left").all():
        raise ValueError("Eligible population spills outside development")
    return pop, dict(reasons), reads


def _fixed_selection(rows, sample, org_order, ref):
    # Original sampler saw warehouse organization order, and ascending snapshot
    # within organization. Reconstruct membership without rerunning any oracle paths.
    mapping = pd.Series(np.arange(len(org_order)), index=org_order)
    original = rows.assign(_order=rows.org_id.map(mapping)).sort_values(["_order", "cutoff_ts"])
    if original._order.isna().any():
        raise ValueError("Unknown organization in development population")
    expected = sample_strata(
        original,
        positives=ref.strata["positive"]["selected"],
        negatives=ref.strata["negative"]["selected"],
        seed=ref.seed,
    )
    if not pd.MultiIndex.from_frame(expected[KEYS]).equals(pd.MultiIndex.from_frame(sample[KEYS])):
        raise ValueError("Sample differs from exact original seeded stratum selection")


def _sources(*callbacks):
    src = Path(__file__).resolve().parents[1]
    result = {
        str(p.relative_to(src)): sha256(p.read_bytes()).hexdigest() for p in src.glob("*/*.py")
    }
    for i, func in enumerate(callbacks):
        path = inspect.getsourcefile(func)
        if path:
            result[f"callback_{i}:{func.__module__}.{func.__qualname__}"] = sha256(
                Path(path).read_bytes()
            ).hexdigest()
    return result


def _json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def _parquet(frame, path):
    plain = frame.copy(deep=False)
    plain.attrs = {}
    plain.to_parquet(path, index=False)


def run_proxy_control(
    warehouse_root,
    oracle_sample_path,
    oracle_report,
    config,
    project,
    feature_builder,
    population_builder,
    registry_factory,
    registry_digest,
    out,
    *,
    generation_profile=None,
    expected_sample_sha256=None,
):
    """Atomically publish one audited target. Paths embedded in reports are never opened."""
    cfg = resolve(config)
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    ref, sample = normalize_oracle_reference(
        oracle_report,
        oracle_sample_path,
        cfg,
        project,
        generation_profile=generation_profile,
        expected_sample_sha256=expected_sample_sha256,
    )
    tables = read_warehouse(warehouse_root, sorted(PUBLIC_TABLES))
    data_hashes = {k: table_hash(frame) for k, frame in tables.items()}
    if any(ref.generation_table_hashes[k] != h for k, h in data_hashes.items()):
        raise ValueError("Public warehouse differs from original generation")
    loader = PITLoader(tables)
    block = _role(cfg, project)
    pop, reasons, pop_reads = _population(loader, block, cfg, project, population_builder)
    raw = feature_builder(pop, None, loader, retry_days=cfg.retry_days)
    keys = tuple((org, at.isoformat()) for org, at in pop[KEYS].itertuples(index=False, name=None))
    schema_hash = registry_digest()
    if (
        raw.attrs.get("row_keys") != keys
        or raw.attrs.get("registry_digest") != schema_hash
        or not raw.index.equals(pop.index)
    ):
        raise ValueError("Production features no longer match eligible positions or registry")
    if project == "churn":
        labeled = churn_labels(
            loader,
            pop,
            cfg.churn_horizon_days,
            cfg.churn_grace_days,
            block.label_as_of,
            lag_buffer=cfg.label_lag_days,
        )
    else:
        labeled = activation_labels(
            loader,
            pop,
            cfg.activation_days,
            block.label_as_of,
            lag_buffer=cfg.label_lag_days,
            outcome_start_day=cfg.activation_outcome_start_day,
            outcome_weeks=cfg.activation_outcome_weeks,
            min_active_weeks=cfg.activation_min_weeks,
        )
    mature = labeled.label_available_at.le(block.label_as_of)
    valid = labeled.label.notna()
    incident = int(labeled.incident_excluded.fillna(False).sum()) if project == "activation" else 0
    if (
        int(mature.sum()) != ref.eligible
        or int(valid.sum()) != ref.labeled
        or int((mature & ~valid).sum()) != incident
        or (valid & ~mature).any()
        or not np.array_equal(
            np.flatnonzero(mature), make_role_splits(pop, cfg, project)["development"].indices
        )
    ):
        raise ValueError("Reference maturity/eligibility/incident accounting mismatch")
    rows = labeled.loc[
        valid, [*KEYS, "signup_ts", "label_as_of", "label_available_at", "label"]
    ].reset_index(drop=True)
    features = raw.loc[valid].reset_index(drop=True)
    registry = tuple(registry_factory())
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}.") as staging:
        stage = Path(staging) / "run"
        stage.mkdir()
        _json(stage / "manifest.json", prepare_manifest(features, registry, project))
        positions = matched_sample(rows, sample)
        _fixed_selection(rows, sample, tables["organizations"].org_id, ref)
        n = {"full": 1000, "medium": 300, "quick": 100}[cfg.mode]
        result = screen_proxies(features, rows, sample, registry, ref.point, project, cfg.seed, n)
        audits = dict(
            population=audit_records(pop_reads),
            features=audit_records(raw.attrs["read_audits"]),
            labels=audit_records(labeled.attrs["label_audits"]),
        )
        _json(stage / "audits.json", audits)
        _parquet(features, stage / "raw_features.parquet")
        _parquet(rows, stage / "rows.parquet")
        _parquet(
            labeled[[*KEYS, "label_available_at", "label_as_of", "label"]],
            stage / "eligible_rows.parquet",
        )
        for name in ("candidates", "replicates", "thresholds"):
            _parquet(getattr(result, name), stage / f"{name}.parquet")
        _parquet(
            sample[[*KEYS, "label_as_of", "label", "original_stratum", "weight"]].assign(
                full_position=positions
            ),
            stage / "sample_join.parquet",
        )
        source = _sources(feature_builder, population_builder, registry_factory, registry_digest)
        result.summary.update(
            oracle_reference=asdict(ref),
            oracle_reproduction_absolute_tolerance=ORACLE_TOLERANCE,
            source_sha256=source,
            registry_sha256=schema_hash,
            public_table_hashes=data_hashes,
            population=dict(
                role_row_start=block.row_start.isoformat(),
                role_row_end=block.row_end.isoformat(),
                candidate_reasons=reasons,
                eligible=len(pop),
                immature=int((~mature).sum()),
                mature=int(mature.sum()),
                incident_excluded=incident,
                evaluable=len(rows),
            ),
            label_definition=list(labeled.attrs["label_definition"]),
            audit_sha256=digest(audits),
            diagnostic_transform_purpose="single-feature proxy screen only",
            retained_controls={"medium_seed3109_worldB_churn_oracle": "fail"},
        )
        result.summary["artifact_sha256"] = {p.name: _file_hash(p) for p in sorted(stage.iterdir())}
        _json(stage / "COMPLETE.json", result.summary)
        stage.rename(out)
    return result.summary


def _file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
