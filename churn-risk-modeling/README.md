# Predicting subscription churn

## Problem

Each month, identify active accounts that are likely to let their subscription lapse. In the SaaS study, a lapse counts if it starts within 45 days and the account stays inactive for the following 14 days.

## Approach

Build each monthly snapshot from the activity and subscription history visible on that date. Train on earlier months and evaluate on later ones. The SaaS comparison uses days since the last activity as its baseline. The KKBox experiment uses days since the last listen.

## Implementation

The Python pipeline builds features, trains models, evaluates both methods on the same snapshots and scores batches of rows through ONNX Runtime. The study protocol specified logistic regression for the SaaS export up front. Its regularization setting was selected by log loss on two earlier validation folds, before the final test. [SaaS study protocol](research/STUDY_PROTOCOL.md)

## Results

| Simulated SaaS test metric | Logistic regression | Recency |
| --- | ---: | ---: |
| Mean monthly average precision | **0.188** | 0.147 |
| Pooled ROC-AUC | 0.650 | **0.664** |

Average precision measures how well the ranking concentrates churn cases near the top. Averaging it by month gives each monthly review equal weight. Pooled ROC-AUC measures ranking across all held-out rows, including pairs from different months. For that comparison, recency performed better. The KKBox benchmark below uses gradient boosting and a separate holdout. [Notebook](research/churn.ipynb) · [SaaS metrics](reports/study/summary.json) · [ONNX export](models/sample_v1/model.onnx)

## Limitations

The SaaS test covers four simulated months. At a probability above 0.5, logistic regression flagged two rows and caught one of 142 positive snapshots. The ONNX export was checked locally. BigQuery import and prediction SQL are prepared. Cloud execution and prediction parity are unverified. [SaaS evaluation checks](reports/reviews/final-study/review.md)

## Quick local demo

From this project directory, run the following to fit a small model on generated rows, compare Python and ONNX predictions, and write the BigQuery queries locally. See the [installation notes](docs/INSTALL.md) for Python and OpenMP requirements.

```sh
uv sync --frozen --group cloud
demo_dir="$(mktemp -d)"
.venv/bin/python scripts/churn_cloud_retrain.py --smoke \
  --output-dir "$demo_dir" --version demo &&
.venv/bin/python scripts/churn_cloud_deploy.py \
  --artifact-dir "$demo_dir/demo" --config configs/churn-cloud.example.json
```

The model and local parity report are in `demo/` inside the temporary directory. The generated SQL and deployment report are in `demo/cloud-plan/`.

## KKBox renewal risk

A separate experiment uses real listening and billing history from KKBOX. Histogram gradient boosting trained on 300,411 snapshots from July–September 2016 and scored 220,374 snapshots from November–December. The latest training label matured on October 30. We also scored the 32,763 late snapshots from 26,094 subscribers absent from all training months, using the same fitted model. [KKBOX dataset](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data)

| Late group | Method | ROC-AUC | Top-10% hits / all positive snapshots | Top-10% precision | Top-10% recall |
| --- | --- | ---: | ---: | ---: | ---: |
| All late snapshots | Recency | 0.5568 | 2,855 of 21,688 | 13.0% | 13.2% |
| All late snapshots | Boosting | 0.8972 | 15,700 of 21,688 | 71.2% | 72.4% |
| Subscribers absent from training | Recency | 0.6216 | 2,021 of 15,079 | 61.7% | 13.4% |
| Subscribers absent from training | Boosting | 0.9444 | 3,253 of 15,079 | 99.2% | 21.6% |

The baseline uses days since the last listen. Boosting also uses additional listening features and the last recorded billing state, including the expiry date, cancellation and auto-renewal. Its ROC-AUC was 0.9513 in November and 0.8329 in December.

The top 10% review covers 22,039 snapshots in the full time split and 3,278 in the subset. Subscribers absent from training had a 46.0% churn rate by snapshot.

The audit checks every required date in the source calendars. Removing events on or after each scoring date reproduced all five cohorts and their features. Removing transactions from November onward reproduced every training label. The archive supplies event dates. It cannot establish when a record first became available. [Notebook with monthly results](research/churn.ipynb) · [Audit and metrics](reports/kkbox/results.json) · [KKBox protocol](research/kkbox/PROTOCOL.md)

To reproduce the KKBOX experiment, download `transactions.csv.7z` and `user_logs.csv.7z` from Kaggle into the ignored `data/kkbox/` directory. For direct archive reads, use a libarchive build of `tar` such as the one bundled with macOS. You can also point the commands at extracted CSV files. Use a new output directory for each fit. The audit reloads the Joblib model. Point it only at a release produced by your own run.

```sh
uv sync --frozen
.venv/bin/python research/kkbox/evaluate.py \
  --transactions data/kkbox/transactions.csv.7z --listens data/kkbox/user_logs.csv.7z \
  --output runs/kkbox
.venv/bin/python research/kkbox/audit.py \
  --transactions data/kkbox/transactions.csv.7z --listens data/kkbox/user_logs.csv.7z \
  --release runs/kkbox --output runs/kkbox/audit.json
```

`runs/kkbox/results.json` summarizes the fit and the full time split. The audit rechecks coverage and adds the cutoff replays and results for subscribers absent from training in `runs/kkbox/audit.json`. The notebook reads the checked-in aggregate at `reports/kkbox/results.json`. Compare the local audit with that file. The notebook narrative describes the recorded run.

## Score the SaaS model locally

Inside this project directory, run `uv sync --frozen --group cloud`. On macOS, check the [OpenMP setup](docs/INSTALL.md) first. Run the example below in that Python environment. It makes up one row to show the required feature and key columns.

```python
from pathlib import Path
import pandas as pd
from churn.cloud_export import onnx_predictions
from churn.modeling import churn_contract

contract = churn_contract()
graph = Path("models/sample_v1/model.onnx").read_bytes()

features = pd.DataFrame({
    name: [None if name in contract.categorical else 0.0]
    for name in contract.columns
})
keys = pd.DataFrame({
    "org_id": ["example-org"],
    "cutoff_ts": pd.to_datetime(["2024-01-01"], utc=True),
})
print(onnx_predictions(graph, features, keys)[0])
```

Read `probabilities[1]` for churn risk. `raw_score` is the class-1 probability before the calibration step.

## BigQuery

The SaaS model’s [import query](models/sample_v1/create_model.sql) loads the graph from GCS. Upload the linked ONNX file to the URI you set as `MODEL_PATH`. Point the [prediction query](models/sample_v1/predict.sql) at your table of churn features. For input types and local export checks, see [BigQuery setup](docs/CHURN_CLOUD.md). The queries have not been run in BigQuery.

To preview the SQL locally, run:

```sh
.venv/bin/python scripts/churn_cloud_deploy.py --exported-model \
  --artifact-dir models/sample_v1 --config configs/churn-cloud.example.json \
  --sql-dir runs/churn-sql
```

The notebook and ONNX example use the included reports and model. A registered SaaS refit requires its frozen simulator inputs and evaluation store. [SaaS study protocol](research/STUDY_PROTOCOL.md)
