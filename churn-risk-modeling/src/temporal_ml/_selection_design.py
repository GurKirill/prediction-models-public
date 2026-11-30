"""Ordered, world-independent ordinary selection design."""

from dataclasses import dataclass
from functools import lru_cache

from .config import Config
from .models import Family, load_manifest
from ._stage_context import digest

_FIXED: dict[str, tuple[Family, ...]] = {
    "churn": ("prevalence", "recency", "rule"),
    "activation": ("prevalence", "checklist"),
}
_TUNED: dict[str, tuple[Family, ...]] = {
    "churn": ("logistic", "forest", "lightgbm"),
    "activation": ("scorecard", "logistic", "tree", "lightgbm"),
}

LADDER: dict[str, tuple[Family, ...]] = {
    "activation": ("checklist", "scorecard", "logistic", "lightgbm"),
    "churn": ("recency", "rule", "logistic", "forest", "lightgbm"),
}
ML: dict[str, tuple[Family, ...]] = {
    "activation": ("lightgbm", "logistic", "tree"),
    "churn": ("forest", "lightgbm", "logistic"),
}


# Ordered role, branch, settings-origin rule. The winning family may alias its fit.
COMPARATOR_RULES = {
    "activation": (
        ("scorecard", "tuned", "winner_final_else_latest_outer"),
        ("best_ml", "tuned", "winner_final_else_latest_outer"),
    ),
    "churn": (
        ("recency", "default", "manifest_default"),
        ("default_best_ml", "default", "manifest_default"),
        ("tuned_best_ml", "tuned", "winner_final_else_latest_outer"),
    ),
}
_ORDINARY = {"quick": (2, 8, 1, 100), "medium": (3, 20, 2, 300), "full": (4, 40, 2, 1000)}


@dataclass(frozen=True, slots=True)
class SelectionDesign:
    identity: str
    comparison_draws: int


@lru_cache(maxsize=1)
def _manifest_budgets() -> tuple[int, ...]:
    budgets = load_manifest()["budgets"]
    return tuple(budgets[m] for m in _ORDINARY)


def selection_design(config: Config, project: str) -> SelectionDesign:
    mode = config.mode
    expected = _ORDINARY[mode]
    received = (
        config.outer_folds,
        config.modeling.get("trials"),
        config.inner_folds,
        config.diagnostics.get("bootstrap"),
    )
    if (
        any(type(value) is not int for value in received)
        or received != expected
        or _manifest_budgets() != tuple(values[1] for values in _ORDINARY.values())
    ):
        raise ValueError("Ordinary selection dimensions differ from the fixed mode design")
    folds, budget, legs, draws = expected
    identity = digest(
        "selection-design",
        [
            project,
            mode,
            _FIXED[project],
            _TUNED[project],
            LADDER[project],
            ML[project],
            COMPARATOR_RULES[project],
            folds,
            budget,
            legs,
            19,
            draws,
        ],
    )
    return SelectionDesign(identity, draws)
