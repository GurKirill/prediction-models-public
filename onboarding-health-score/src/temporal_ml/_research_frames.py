"""Lossless ordered projections of the observed nonempty quick-fixture score tables."""

from __future__ import annotations

from datetime import timezone
from math import isfinite
from typing import Any

import numpy as np
import pandas as pd

from ._artifact_json import decode, encode, keys, require, same
from ._stage_context import digest
from .dataset import key_digest


def legacy_data(value):
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: legacy_data(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [legacy_data(v) for v in value]
    return value


_OBJECT = "object-str"
_STRING = "string-python"
_CLOCK = "datetime64-ns-UTC"
_RANK = {"rule", "recency", "checklist"}
_DTYPES: dict[str, Any] = {
    _OBJECT: np.dtype("object"),
    "object-none": np.dtype("object"),
    _STRING: pd.StringDtype(storage="python"),
    _CLOCK: pd.DatetimeTZDtype(unit="ns", tz=timezone.utc),
    "Int8": pd.Int8Dtype(),
    "Int64": pd.Int64Dtype(),
    "boolean": pd.BooleanDtype(),
    "int64": np.dtype("int64"),
    "float64": np.dtype("float64"),
}


def _columns(project, family):
    if project == "churn":
        require(
            family in ("prevalence", "recency", "rule", "logistic", "forest", "lightgbm"),
            "Unexpected churn family",
        )
        audit = [("lapse_event_id", _STRING, True), ("lapse_reason", _STRING, True)]
    else:
        require(
            project == "activation"
            and family in ("prevalence", "checklist", "scorecard", "logistic", "tree", "lightgbm"),
            "Unexpected activation family",
        )
        audit = [("incident_excluded", "boolean", False), ("active_outcome_weeks", "Int64", False)]
    columns = [
        ("org_id", _OBJECT, False),
        ("cutoff_ts", _CLOCK, False),
        ("y", "Int8", False),
        *audit,
        ("label_available_at", _CLOCK, False),
        ("label_as_of", _CLOCK, False),
        ("reason", _STRING, False),
        ("raw_score", "int64" if family == "rule" else "float64", False),
        ("p", "object-none" if family in _RANK else "float64", family in _RANK),
        ("family", _OBJECT, False),
        ("branch", _OBJECT, False),
        ("fold", "int64", False),
        *(
            (key, _OBJECT, False)
            for key in (
                "fit_identity",
                "freeze",
                "cohort_hash",
                "recipe_identity",
                "evaluation_version",
                "evaluation_request",
                "training_request",
                "training_version",
            )
        ),
        ("training_label_as_of", _CLOCK, False),
        ("target", _OBJECT, False),
    ]
    if project == "activation":
        columns.append(("signup_ts", _CLOCK, False))
    return columns


def _wire_scalar(value, tag, nullable):
    if value is pd.NA and tag == _STRING and nullable:
        return None
    if tag == "object-none":
        require(value is None, "Rank probability lost original None")
        return None
    if tag in (_OBJECT, _STRING):
        require(type(value) is str, "Invalid score-frame text")
        return value
    if tag == _CLOCK:
        require(isinstance(value, pd.Timestamp) and value is not pd.NaT, "Missing UTC clock")
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if tag == "boolean":
        require(type(value) is bool, "Invalid audit boolean")
    elif tag == "float64":
        require(type(value) is float and isfinite(value), "Invalid finite binary64 score")
    else:
        require(type(value) is int, "Invalid score-frame integer")
    return value


def _check_rows(frame, project, family):
    require(
        frame.y.isin([0, 1]).all()
        and frame.reason.eq("evaluable").all()
        and frame.family.eq(family).all()
        and (frame.label_available_at <= frame.label_as_of).all(),
        "Invalid evaluable rows",
    )
    if project == "churn":
        require(frame.cutoff_ts.dt.is_month_start.all(), "Invalid churn cutoff")
    else:
        require(
            (frame.signup_ts == frame.cutoff_ts - pd.Timedelta(days=14)).all()
            and not frame.incident_excluded.any(),
            "Invalid activation row audit",
        )
    if family not in _RANK:
        require(frame.p.between(0.0, 1.0).all(), "Invalid probability")
        if family != "scorecard":
            require(frame.raw_score.equals(frame.p), "Probability ranking differs from original p")
    elif family in ("rule", "checklist"):
        require(frame.raw_score.isin(range(5)).all(), f"Invalid {family} points")


def freeze_rows(frame, project, plane, family) -> bytes:
    require(plane in ("natural", "treatment"), "Unknown score plane")
    require(
        type(frame) is pd.DataFrame
        and len(frame)
        and type(frame.index) is pd.RangeIndex
        and (frame.index.start, frame.index.stop, frame.index.step, frame.index.name)
        == (0, len(frame), 1, None),
        "Unsupported score-frame index or empty table",
    )
    columns = _columns(project, family)
    require(
        type(frame.columns) is pd.Index
        and frame.columns.dtype == np.dtype("object")
        and list(frame.columns) == [c[0] for c in columns]
        and frame.columns.name is None,
        "Invalid score-frame column order",
    )
    values = []
    for name, tag, nullable in columns:
        column = frame[name]
        require(column.dtype == _DTYPES[tag], f"Unsupported storage for {name}")
        values.append([_wire_scalar(value, tag, nullable) for value in column.array])
    _check_rows(frame, project, family)
    table_kind = f"{project}/{plane}"
    rows = list(zip(*values, strict=True))
    return encode(
        dict(
            table_kind=table_kind,
            columns=columns,
            rows=rows,
            key_digest=key_digest(frame),
            content_digest=digest("research-frame", [table_kind, columns, rows]),
        )
    )


def _restore(value, tag, nullable):
    if value is None:
        require(nullable, "Unexpected null in score frame")
        return None if tag == "object-none" else pd.NA
    if tag == _CLOCK:
        require(type(value) is str and value.endswith("+00:00"), "Invalid UTC clock")
        stamp = pd.Timestamp(value)
        require(stamp.isoformat() == value, "Noncanonical UTC clock")
        return stamp
    _wire_scalar(value, tag, nullable)
    return value


def thaw_rows(payload: bytes, project, plane, family, expected_keys) -> pd.DataFrame:
    raw = decode(payload)
    keys(raw, ("table_kind", "columns", "rows", "key_digest", "content_digest"))
    columns = _columns(project, family)
    same(raw["columns"], columns, "score-frame columns")
    same(raw["table_kind"], f"{project}/{plane}", "score plane")
    same(raw["key_digest"], expected_keys, "evaluable keys")
    rows = raw["rows"]
    require(
        type(rows) is list
        and rows
        and all(type(r) is list and len(r) == len(columns) for r in rows),
        "Invalid score-frame rows",
    )
    data = {
        name: pd.Series([_restore(row[i], tag, nullable) for row in rows], dtype=_DTYPES[tag])
        for i, (name, tag, nullable) in enumerate(columns)
    }
    frame = pd.DataFrame(data)
    require(freeze_rows(frame, project, plane, family) == payload, "Score-frame round-trip differs")
    return frame
