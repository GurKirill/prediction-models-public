"""Natural-optimizer feature contracts, peer references and library transformers."""

from dataclasses import dataclass, field
import re
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TransformKind = Literal["linear", "tree", "native"]


@dataclass(frozen=True)
class Constraint:
    kind: Literal[
        "le",
        "bounded",
        "missing_flag",
        "positive_flag",
        "above_one",
        "zero_flag",
        "short_window",
        "window_value",
        "window_optional",
        "window_denominator",
        "catalog_ratio",
        "required",
        "positive",
        "age_short",
        "relative_change",
        "incident",
        "present_flag",
        "ratio",
        "scaled",
        "equal_if_flag",
        "unit_circle",
        "sum_le",
        "sum_eq",
        "sum_constant",
        "value_if_flag",
        "log_upper",
        "at_limit_flag",
        "absent",
        "not_positive_flag",
        "same_positive",
    ]
    columns: tuple[str, ...]
    limit: float = 0.0


def _metadata_column(name):
    if not isinstance(name, str) or not name.strip():
        return True
    key = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name.strip()).casefold()
    parts = set(key.split("_"))
    reserved = {
        "id",
        "uuid",
        "guid",
        "ts",
        "timestamp",
        "datetime",
        "date",
        "label",
        "target",
        "outcome",
    }
    return bool(
        parts & reserved
        or key.endswith(("_at", "_as_of"))
        or (key.endswith("_time") and key != "null_org_time")
        or key
        in {
            "y",
            "time",
            "as_of",
            "cutoff",
            "valid_from",
            "valid_to",
            "row_order",
            "row_index",
            "row_number",
            "row_position",
            "row_num",
            "index",
            "position",
            "activated",
            "churned",
            "lapse_reason",
            "incident_excluded",
            "mature",
            "is_mature",
            "fold",
            "split",
            "cohort",
            "row_key",
            "row_keys",
        }
    )


@dataclass(frozen=True)
class FeatureContract:
    project: str
    registry_digest: str
    columns: tuple[str, ...]
    categorical: tuple[str, ...] = ()
    counts: tuple[str, ...] = ()
    binary: tuple[str, ...] = ()
    signed: tuple[str, ...] = ()
    nonnegative: tuple[str, ...] = ()
    venue_group: str | None = None
    venue_measures: tuple[str, ...] = ()
    baseline: dict[str, str] = field(default_factory=dict)
    constraints: tuple[Constraint, ...] = ()
    variant: str = "production"

    def __post_init__(self):
        all_cols = set(self.columns)
        if (
            not self.project
            or not self.registry_digest
            or len(all_cols) != len(self.columns)
            or any(_metadata_column(n) for n in all_cols)
        ):
            raise ValueError("Invalid feature identity, duplicate or metadata column")
        semantic = [set(s) for s in (self.categorical, self.counts, self.binary, self.signed)]
        if (
            any(a & b for i, a in enumerate(semantic) for b in semantic[i + 1 :])
            or set(self.nonnegative) & (set(self.signed) | set(self.categorical))
            or not set.union(*semantic, set(self.nonnegative)) == all_cols
        ):
            raise ValueError("Inconsistent semantic partitions")
        if (
            self.venue_group is not None
            and self.venue_group not in self.categorical
            or self.venue_measures
            and self.venue_group is None
            or not set(self.venue_measures) <= set(self.numeric)
            or not set(self.baseline.values()) <= all_cols
            or any(not set(rule.columns) <= all_cols for rule in self.constraints)
        ):
            raise ValueError("Unsupported feature role reference")

    @property
    def numeric(self):
        return tuple(n for n in self.columns if n not in self.categorical)

    def validate(self, x: pd.DataFrame):
        if tuple(x.columns) != self.columns:
            raise ValueError("Expected exact ordered feature schema")
        if x.attrs.get("registry_digest", self.registry_digest) != self.registry_digest:
            raise ValueError("Feature registry mismatch")
        if x.attrs.get("project", self.project) != self.project:
            raise ValueError("Feature project mismatch")
        for name in self.numeric:
            s = x[name]
            if (
                not pd.api.types.is_numeric_dtype(s.dtype)
                or pd.api.types.is_complex_dtype(s.dtype)
                or np.isinf(s.to_numpy(dtype=float, na_value=np.nan)).any()
            ):
                raise ValueError(f"Expected finite real numeric values or missing: {name}")
            if name in self.binary and not s.dropna().isin([0, 1]).all():
                raise ValueError(f"Invalid binary feature {name}")
            if name in (*self.nonnegative, *self.counts) and s.lt(0).any():
                raise ValueError(f"Negative feature {name}")
        for name in self.categorical:
            if not all(isinstance(v, str) for v in x[name].dropna()):
                raise ValueError(f"Invalid string category {name}")


@dataclass
class VenueReference:
    group: str | None
    measures: dict

    @classmethod
    def fit(cls, x, contract):
        references = {}
        positions: dict[str, list[int]] = {}
        if contract.venue_group is not None:
            for i, value in enumerate(x[contract.venue_group]):
                if pd.notna(value):
                    positions.setdefault(value, []).append(i)
        for n in contract.venue_measures:
            v = x[n].dropna().astype(float)
            mean = float(v.mean()) if len(v) else 0.0
            sd = float(v.std(ddof=0)) if len(v) else 0.0
            pooled = {"n": len(v), "mean": mean, "scale": sd or 1.0}
            groups = {}
            for key, rows in positions.items():
                observed = x[n].iloc[rows].dropna().astype(float)
                count = len(observed)
                groups[str(key)] = {
                    "n": count,
                    "mean": float(observed.mean()) if count >= 20 else mean,
                    "scale": (float(observed.std(ddof=0)) or pooled["scale"])
                    if count >= 20
                    else pooled["scale"],
                }
            references[n] = {"pooled": pooled, "groups": groups, "derived": f"venue_z__{n}"}
        return cls(contract.venue_group, references)

    def transform(self, x):
        out = x.copy()
        for name, ref in self.measures.items():
            matched = [ref["groups"].get(v, ref["pooled"]) for v in x[self.group]]
            mean = np.array([r["mean"] for r in matched])
            scale = np.array([r["scale"] for r in matched])
            out[ref["derived"]] = (x[name] - mean) / scale
        return out


def vocabulary(x, names):
    return {n: sorted(set(x[n].dropna())) for n in names}


def tokens(x, vocab):
    """Prefix every business string so even an actual 'M' or 'U' stays distinct."""
    data = {}
    for n, known in vocab.items():
        observed = set(known)
        data[n] = ["M" if pd.isna(v) else "V" + v if v in observed else "U" for v in x[n]]
    return pd.DataFrame(data, index=x.index)


def numeric_values(x, names, logs):
    values = x.loc[:, list(names)].astype(float).copy()
    for n in logs:
        values[n] = np.log1p(values[n])
    return values.to_numpy(dtype=float, na_value=np.nan)


@dataclass
class FittedTransform:
    contract: FeatureContract
    kind: TransformKind
    reference: VenueReference
    vocab: dict
    numeric: tuple
    names: tuple
    categorical_positions: tuple
    imputer: SimpleImputer | None
    scaler: StandardScaler | None
    encoder: OrdinalEncoder | OneHotEncoder | None

    @classmethod
    def fit(cls, x: pd.DataFrame, contract: FeatureContract, kind: TransformKind):
        contract.validate(x)
        if kind not in ("linear", "tree", "native"):
            raise ValueError("Unknown transform")
        reference = VenueReference.fit(x, contract)
        augmented = reference.transform(x)
        numeric = (*contract.numeric, *(r["derived"] for r in reference.measures.values()))
        values = numeric_values(augmented, numeric, contract.counts if kind == "linear" else ())
        imputer = scaler = encoder = None
        names = list(numeric)
        if kind != "native" and numeric:
            imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(values)
            if kind == "linear":
                scaler = StandardScaler().fit(imputer.transform(values))
            names.extend("missing__" + n for n in numeric)
        vocab = vocabulary(x, contract.categorical)
        positions: tuple[int, ...] = ()
        if vocab:
            levels = [["M", "U", *["V" + s for s in known]] for known in vocab.values()]
            if kind == "native":
                encoder = OrdinalEncoder(categories=levels, dtype=np.int32)
                positions = tuple(range(len(names), len(names) + len(vocab)))
                names.extend(vocab)
            else:
                encoder = OneHotEncoder(categories=levels, sparse_output=False, dtype=float)
                names.extend(
                    f"category__{n}__{i}"
                    for n, ls in zip(vocab, levels, strict=True)
                    for i in range(len(ls))
                )
            encoder.fit(tokens(x, vocab))
        if len(set(names)) != len(names):
            raise ValueError("Transformed column name collision")
        return cls(
            contract,
            kind,
            reference,
            vocab,
            numeric,
            tuple(names),
            positions,
            imputer,
            scaler,
            encoder,
        )

    def transform(self, x):
        self.contract.validate(x)
        augmented = self.reference.transform(x)
        values = numeric_values(
            augmented, self.numeric, self.contract.counts if self.kind == "linear" else ()
        )
        blocks = [values]
        if self.imputer is not None:
            v = self.imputer.transform(values)
            if self.scaler is not None:
                v = self.scaler.transform(v)
            blocks = [v, np.isnan(values).astype(float)]
        if self.encoder is not None:
            blocks.append(self.encoder.transform(tokens(x, self.vocab)))
        return np.column_stack(blocks)
