# SaaS churn evaluation checks

The final simulated test covers 1,758 monthly snapshots from 569 organizations, with 142 positive snapshots. Logistic regression and the recency baseline were scored on the same rows. The monthly average precision and pooled ROC-AUC answer different ranking questions. At a probability above 0.5, the model selected two rows and caught one positive snapshot.

The study used two forward validation folds and later calibration windows. A development feature replay left all 103 features unchanged when a future event and a late arrival were altered. The final test used a frozen model and a fixed label maturity date.

The ONNX export matched local Python predictions within the recorded tolerance. The separate offline refit reproduced the ONNX bytes. The checked-in SQL prepares model import and prediction. BigQuery execution and prediction parity are untested.

[Protocol](../../../research/STUDY_PROTOCOL.md) · [Aggregate metrics and model hashes](../../study/summary.json)
