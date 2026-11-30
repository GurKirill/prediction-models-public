"""Locally bound calibration replay; JSON carries numerical state and provenance."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from io import BytesIO
from types import MappingProxyType

import numpy as np
import pandas as pd

from ._calibration_state import _load
from .calibration_math import CalibrationMap, InputKind, OperatingPolicy, OperatingScores
from .dataset import _row_keys
from .models import RANK, FittedRecipe
from .research_freeze import canonical, digest


def input_kind(base: FittedRecipe) -> InputKind:
    return "rank" if base.spec.family in RANK else "probability"


def channels(base, x):
    """Compute each available channel once, retaining exact card points independently."""
    kind = input_kind(base)
    if x.empty:
        raw = np.empty(0, dtype=np.float64)
        return raw, raw if kind == "probability" else None
    natural = base.predict_proba(x) if kind == "probability" else None
    rank = base.predict_raw(x) if kind == "rank" or base.spec.family == "scorecard" else natural
    for values in [rank, natural] if kind == "probability" else [rank]:
        if values is None or np.shape(values) != (len(x),) or not np.isfinite(values).all():
            raise ValueError("Base returned an invalid calibration channel")
    if natural is not None and not np.all((0 <= natural) & (natural <= 1)):
        raise ValueError("Base returned invalid natural probabilities")
    return np.asarray(rank, dtype=np.float64), natural


@dataclass(frozen=True, slots=True)
class CalibratedBatch:
    row_keys: tuple
    raw_rank: np.ndarray
    target_probability: np.ndarray
    policy: OperatingScores


@dataclass(frozen=True, slots=True, eq=False)
class CalibratedRecipe:
    _base: FittedRecipe = field(repr=False)
    _map: CalibrationMap
    _policy: OperatingPolicy
    _json: str = field(repr=False)
    _verify: Callable = field(repr=False)

    def _check(self):
        fit, issued = self._verify()
        if fit.recipe is not self._base:
            raise ValueError("Different locally bound base recipe")
        state = _load(self._json)
        if (
            digest(state) != issued
            or canonical(state["map"]) != self._map.to_json()
            or canonical(state["policy"]) != self._policy.to_json()
        ):
            raise ValueError("Changed issued map or policy")

    def to_json(self) -> str:
        self._check()
        return self._json

    def predict_batch(self, x: pd.DataFrame, keys: pd.DataFrame) -> CalibratedBatch:
        self._check()
        contract = self._base.contract
        contract.validate(x)
        ordered = _row_keys(keys)
        if (
            len(x) != len(ordered)
            or not x.index.equals(keys.index)
            or x.attrs.get("row_keys") != ordered
            or x.attrs.get("registry_digest") != contract.registry_digest
        ):
            raise ValueError("Expected matching ordered native keys and registry")
        rank, natural = channels(self._base, x)
        p = self._map.apply(rank if natural is None else natural)
        return CalibratedBatch(ordered, rank, p, self._policy.apply(p))


def reconstruct(text, expected, fit, verify):
    state = _load(text)
    if type(state) is not dict or digest(state) != expected:
        raise ValueError("Calibration state differs from issued base and session evidence")
    mapping = CalibrationMap.from_json(canonical(state["map"]))
    policy = OperatingPolicy.from_json(canonical(state["policy"]))
    if (
        mapping.input_kind != input_kind(fit.recipe)
        or policy.project != fit.recipe.spec.project
        or policy.status != "fitted"
        or mapping.fit_counts != policy.fit_counts
    ):
        raise ValueError("Incompatible calibration map or operating policy")
    return CalibratedRecipe(fit.recipe, mapping, policy, canonical(state), verify)


class CalibratedInventory:
    def __init__(self, binding, states, predictions):
        self._binding = binding
        self._predictions = MappingProxyType(dict(predictions))
        self._issued = MappingProxyType({fit_id: digest(state) for fit_id, state in states.items()})
        self._handles: dict[str, CalibratedRecipe] = {}
        for slot, fit in binding._slots:
            if fit.identity not in self._handles:
                self._handles[fit.identity] = reconstruct(
                    canonical(states[fit.identity]),
                    self._issued[fit.identity],
                    fit,
                    lambda s=slot: self._authority(s),
                )

    def _verified_fit(self, slot):
        if self._binding._result is not self:
            raise ValueError("Unissued calibrated inventory")
        return self._binding._verify_slot(slot)

    def _authority(self, slot):
        fit = self._verified_fit(slot)
        return fit, self._issued[fit.identity]

    def for_role(self, slot: str) -> CalibratedRecipe:
        fit = self._verified_fit(slot)
        return self._handles[fit.identity]

    def load_recipe(self, slot: str, raw_json: str) -> CalibratedRecipe:
        self._binding._verify()
        fit = self._verified_fit(slot)
        return reconstruct(raw_json, self._issued[fit.identity], fit, lambda: self._authority(slot))

    def predictions(self, slot: str, role: str) -> pd.DataFrame:
        """A defensive copy in original evaluable-key order, available without a PIT read."""
        fit = self._verified_fit(slot)
        return pd.read_parquet(BytesIO(self._predictions[fit.identity, role]))
