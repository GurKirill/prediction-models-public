"""Observable and private outputs from one deterministic simulation."""

import hashlib
import json
import os
import resource
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from temporal_ml.io import write_warehouse

from .config import config_dict, resolve
from .engine import Calendar, advance, initialize
from .validation import DATE, validate_warehouse
from .warehouse import Records, materialize


@dataclass(frozen=True)
class GenerationResult:
    warehouse_root: Path
    truth_root: Path
    hashes: dict
    rows: dict
    defects: dict
    seconds: float
    peak_rss_bytes: int
    fingerprint: str


def fingerprint(cfg):
    settings = config_dict(cfg)
    source_settings = {
        k: settings[k]
        for k in (
            "world",
            "seed",
            "organizations",
            "history_start",
            "history_months",
            "retry_days",
            "simulation",
        )
    }
    inputs = hashlib.sha256(json.dumps(source_settings, sort_keys=True).encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        inputs.update(path.name.encode())
        inputs.update(path.read_bytes())
    return inputs.hexdigest()


def table_hash(frame):
    h = hashlib.sha256("|".join(frame.columns).encode())
    # Rows arrive in canonical org, occurrence, source-key order.
    for start in range(0, len(frame), 100_000):
        h.update(
            pd.util.hash_pandas_object(frame.iloc[start : start + 100_000], index=False)
            .to_numpy(dtype="<u8")
            .tobytes()
        )
    return h.hexdigest()


def generate(config, warehouse_root, truth_root, *, org_chunk_size=None):
    """Build both roots from the same v1 path. Never store latent state in the warehouse."""
    import sys

    started = time.monotonic()
    root, private = Path(warehouse_root).resolve(), Path(truth_root).resolve()
    if root == private or private.is_relative_to(root) or root.is_relative_to(private):
        raise ValueError("Private diagnostics and observable roots must be disjoint")
    root.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    cfg = resolve(config)
    cal = Calendar(cfg)
    ids = np.arange(cfg.organizations, dtype=int)
    chunk = len(ids) if org_chunk_size is None else org_chunk_size
    if type(chunk) is not int or chunk <= 0:
        raise ValueError("Organization chunk size must be a positive integer")
    records = Records()
    checkpoints = []
    blocks = []
    for offset in range(0, len(ids), chunk):
        block_ids = ids[offset : offset + chunk]
        s = initialize(cfg, cal, block_ids)
        for day in range(cal.days):
            age = day - s["signup"]
            monthly = cal.dom[day] == 1
            selected = (age >= 0) & (monthly | (age == 7) | (age == cfg.activation_days))
            if selected.any():
                checkpoints.append(
                    pd.DataFrame({**{k: v[selected] for k, v in s.items()}, "cutoff_day": day})
                )
            out = advance(s, day, 0, cfg, cal)
            records.day(block_ids, day, out)
            records.witnesses(s, day)
        blocks.append(s)
    s = {k: np.concatenate([part[k] for part in blocks]) for k in blocks[0]}
    public, truth = materialize(records, s, cfg)
    truth["checkpoints"] = (
        pd.concat(checkpoints, ignore_index=True) if checkpoints else pd.DataFrame()
    )
    defects = validate_warehouse(public, cfg)
    if cfg.organizations >= 4 and cal.days >= cfg.simulation["incident_start_day"] + 1:
        if missing := (list(k for k, v in defects.items() if v == 0)):
            raise ValueError(f"Configured defects absent from generated inventory: {missing}")
    rows = {k: len(v) for k, v in public.items()}
    hashes = {k: table_hash(v) for k, v in public.items()}
    source = fingerprint(cfg)
    with TemporaryDirectory(dir=private) as scratch:
        stage = Path(scratch)
        truth["incidents"] = public["tracking_incidents"]
        for name, col in DATE.items():
            f = public[name]
            truth["pending_" + name] = f.loc[f.ingested_ts.gt(f[col])].copy()
        for name, frame in truth.items():
            frame.to_parquet(stage / f"{name}.parquet", index=False)
        (stage / "config.json").write_text(json.dumps(config_dict(cfg), sort_keys=True))
        (stage / "fingerprint").write_text(source)
        write_warehouse(public, root)
        for file in stage.iterdir():
            os.replace(file, private / file.name)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    return GenerationResult(
        root, private, hashes, rows, defects, time.monotonic() - started, peak, source
    )
