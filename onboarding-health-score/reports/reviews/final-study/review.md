# SaaS onboarding evaluation checks

The final simulated test scored the logistic model and checklist on the same 118 organizations, with 48 positive outcomes. Both scores used Platt calibration. The separate calibration check had 13 observations.

The study used two forward validation folds before assessing calibration. On a development row, an attendance event at the cutoff and a late arrival left all 83 features unchanged. The feature builder denied access to the current organization profile. The final test used a frozen model and a fixed label maturity date.

The ONNX export matched local Python predictions within the recorded tolerance. The separate offline refit reproduced the ONNX bytes. The checked-in SQL prepares model import and prediction. BigQuery execution and prediction parity are untested.

[Protocol](../../../research/STUDY_PROTOCOL.md) · [Aggregate metrics and model hashes](../../study/summary.json)
