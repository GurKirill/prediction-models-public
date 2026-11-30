"""Select signups eligible for onboarding scoring."""

import pandas as pd

from temporal_ml.pit import PITLoader
from temporal_ml.population import build_population as _build_population

ACTIVATION_DAYS = (7, 14)


def build_population(
    loader: PITLoader,
    as_of: object,
    project: str = "activation",
    d: int = 14,
    since: object | None = None,
    training: bool = False,
    *,
    retry_days: int = 7,
) -> pd.DataFrame:
    """Return eligible rows in the half-open interval of their own cutoffs.

    Training and scoring share eligibility. Label maturity and outcome-incident
    exclusions belong to the separate label stage.
    """
    if project != "activation":
        raise ValueError("The onboarding population requires project='activation'")
    if type(d) is not int or d not in ACTIVATION_DAYS:
        raise ValueError("Activation d must be 7 or 14 days")
    return _build_population(loader, as_of, project, d, since, training, retry_days=retry_days)
