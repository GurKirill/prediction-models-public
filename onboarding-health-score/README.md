# Predicting repeat attendance after signup

## Problem

At day 14 after signup, estimate which active accounts will keep attending. The SaaS study counts an account as successful if it attends in at least three of the four weeks starting on day 28.

## Approach

Use activity and onboarding steps recorded in the first two weeks. Train on earlier registrations and evaluate on later ones. The SaaS baseline counts completed onboarding steps. The KKBox experiment compares against the number of early listening days.

## Implementation

The Python pipeline builds day-14 features, fits the model, tests it on a later signup cohort and exports it to ONNX for local batch scoring. The notebook shows how the KKBox study checked registration coverage and kept the training and test subscribers separate. [Notebook](research/activation_cloud_research.ipynb) · [SaaS study protocol](research/STUDY_PROTOCOL.md)

## Results

On 118 simulated organizations in the final test, logistic regression reached **0.790 ROC-AUC** against **0.595** for the checklist. On late KKBox registrations, boosting reached 0.8029 versus 0.7862 for early listening days and found three additional repeat listeners in the top 10%. [SaaS metrics](reports/study/summary.json) · [KKBox metrics](reports/kkbox/results.json) · [ONNX export](models/v1/model.onnx)

## Limitations

The SaaS model and baseline both used Platt calibration. The separate calibration check had 13 observations, so the probability calibration remains experimental and needs a larger sample. The ONNX export was checked locally. BigQuery import and prediction SQL are prepared. Cloud execution and prediction parity are unverified. [SaaS evaluation checks](reports/reviews/final-study/review.md)

## Quick local demo

From this project directory, run the following to fit a small model on generated rows, compare Python and ONNX predictions, and preview the BigQuery queries. See the [installation notes](docs/INSTALL.md) for Python and OpenMP requirements.

```sh
uv sync --frozen --group cloud
demo_dir="$(mktemp -d)"
.venv/bin/python scripts/activation_cloud_retrain.py --smoke --output "$demo_dir/model" &&
.venv/bin/python scripts/activation_cloud_load.py "$demo_dir/model" \
  --config configs/study-cloud.example.json --version demo
```

The model, local parity report and `cloud-plan-demo.json` are in `model/` inside the temporary directory.

## KKBox early engagement

Can the first two weeks of listening predict who keeps listening? We scored subscribers whose observed transaction history showed a subscription through day 14. A positive outcome meant at least one listen in three or more of the four weeks on days 28–55. The model saw listening activity on days 0–13. [KKBox archives](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data)

The model trained on 9,218 registrations from April–July 2016. The test used 6,410 different subscribers registered from October–December. An active day was a day with recorded positive listening time. For the top decile, both methods selected the same number of subscribers per month.

| Test metric | Active listening days | Boosting |
| --- | ---: | ---: |
| ROC-AUC | 0.7862 | 0.8029 |
| Average precision | 0.8621 | 0.8742 |
| Repeat listeners in the top 10% | 585 of 642 | 588 of 642 |
| Top-10% precision | 91.1% | 91.6% |
| Top-10% recall | 13.3% | 13.4% |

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

The notebook and ONNX example use the included reports and model. A registered SaaS refit requires its frozen simulator inputs and evaluation store. [SaaS study protocol](research/STUDY_PROTOCOL.md)
