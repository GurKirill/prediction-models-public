# Predicting repeat attendance after signup

Score eligible accounts that are still active 14 days after signup. Use only data available by then. The target is attendance in at least three of the four weeks starting on day 28.

On 118 held-out organizations from the simulator, logistic regression reached a ROC-AUC of 0.790. The checklist baseline reached 0.595. Both models used Platt calibration. The separate calibration check had just 13 observations.

[Notebook](research/activation_cloud_research.ipynb) · [ONNX model](models/v1/model.onnx) · [Metrics](reports/study/summary.json) · [SaaS evaluation checks](reports/reviews/final-study/review.md)

## KKBox early engagement

Can the first two weeks of listening predict who keeps listening? We scored subscribers whose observed transaction history showed a subscription through day 14. A positive outcome meant at least one listen in three or more of the four weeks on days 28–55. The model saw listening activity on days 0–13. [KKBox archives](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data)

The model trained on 9,218 registrations from April–July 2016. The test used 6,410 different subscribers registered from October–December. An active day was a day with recorded positive listening time. For the top decile, both methods selected the same number of subscribers per month.

| Test metric | Active listening days | Boosting |
| --- | ---: | ---: |
| ROC-AUC | 0.7862 | 0.8029 |
| Average precision | 0.8621 | 0.8742 |
| Repeat listeners in the top 10% | 585 of 642 | 588 of 642 |

The model improved ROC-AUC in all three months. The top-decile gain was three listeners. The archive covers every required date through February 24, 2017. We could link 87.1% of sampled billing IDs in the study interval to a registration date. The test includes 6,410 of 63,691 sampled late registrations because of the day-14 subscription rule. [Coverage and metrics](reports/kkbox/results.json) · [KKBox protocol](research/kkbox/PROTOCOL.md)

To rerun the KKBox experiment, download `members_v3.csv.7z`, `transactions.csv.7z` and `user_logs.csv.7z` into the ignored `data/kkbox/` directory. Use libarchive `tar` to stream the archives, or extract the three CSV files there. Run these commands from this project’s directory. Use a new output directory for each fit.

```sh
uv sync --frozen
.venv/bin/python research/kkbox/onboarding.py --data data/kkbox --output runs/kkbox
```

The command writes `runs/kkbox/results.json`. The notebook reads the checked-in aggregate at `reports/kkbox/results.json`. Compare the local aggregate with that file. The notebook narrative describes the recorded run.

## Score the SaaS model locally

Inside this project directory, run `uv sync --frozen --group cloud`. On macOS, check the [OpenMP setup](docs/INSTALL.md) first. Run the example below in that Python environment. It makes up one row to show the required feature and key columns.

```python
from pathlib import Path
import pandas as pd
from activation.cloud_model import LocalONNX, ServingSchema
from activation.modeling import activation_contract

contract = activation_contract()
engine = LocalONNX(Path("models/v1/model.onnx"), ServingSchema(contract))

features = pd.DataFrame({
    name: [None if name in contract.categorical else 0.0]
    for name in contract.columns
})
keys = pd.DataFrame({
    "org_id": ["example-org"],
    "cutoff_ts": pd.to_datetime(["2024-01-01"], utc=True),
})
print(engine.predict(features, keys)[0])
```

Read `probabilities[1]` for the chance of repeat attendance. Higher values mean a greater chance of success.

## BigQuery

For the SaaS model, upload the linked ONNX file to the GCS URI you set as `MODEL_PATH` in the [import query](models/v1/create_model.sql). Replace the example project and dataset. Use the same fully qualified model name in both queries. Set the [prediction query](models/v1/predict.sql) to read your input table in its `FROM` clause. That table needs `org_id`, `cutoff_ts` and the raw features named in the query. The query builds the missing-value flags. The BigQuery steps haven't been run.

To preview the SQL locally, run:

```sh
.venv/bin/python scripts/activation_cloud_load.py models/v1 --model-version v1 \
  --config configs/study-cloud.example.json --sql-dir runs/onboarding-sql
```

For a small local fit and scoring check, run `.venv/bin/python scripts/activation_cloud_retrain.py --smoke --output runs/onboarding-smoke`.

The notebook and ONNX example use the included reports and model. A registered SaaS refit requires its frozen simulator inputs and evaluation store. [SaaS study protocol](research/STUDY_PROTOCOL.md)
