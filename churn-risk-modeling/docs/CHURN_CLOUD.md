# Run the churn model in BigQuery

The trained graph lives at [`models/sample_v1/model.onnx`](../models/sample_v1/model.onnx). The [import query](../models/sample_v1/create_model.sql) and [prediction query](../models/sample_v1/predict.sql) use example resource names. Upload the ONNX file to the GCS URI you set as `MODEL_PATH`. Replace the example project and dataset. Use the same fully qualified model name in both queries. Set the prediction query to read your feature table. The shipped queries haven't been run in BigQuery.

## Model inputs and outputs

Each row needs the churn feature columns in model order, plus `org_id` and `cutoff_ts` to identify the result. The SQL passes numeric NULL as NaN. It uses byte equality to map strings to the categories seen in training. A missing category gets index 0, an unseen value gets 1, and known categories start at 2. Empty strings and Unicode strings can be valid categories.

The graph applies the fitted count and venue transforms, median imputation, missing indicators, scaling, one-hot encoding, logistic regression and prior correction. It applies the selected calibration map when one is available. The output columns are `label` (INT64), `probabilities` (FLOAT64 array in class order `[0, 1]`) and `raw_score` (FLOAT64, the positive probability before calibration). Class 1 requires a probability greater than 0.5. A tie goes to class 0.

The local check compares rows in key order. It expects identical class labels and an absolute error of at most `1e-9` for both probabilities and raw scores. The export uses ONNX opset 15 and IR 8. It tests for NaN with `x != x` because the CPU `IsNaN` kernel in ONNX Runtime 1.12 lacks FLOAT64 support. See the [BigQuery ONNX import reference](https://cloud.google.com/bigquery/docs/reference/standard-sql/bigqueryml-syntax-create-onnx) and the [ORT 1.12 kernel list](https://raw.githubusercontent.com/microsoft/onnxruntime/rel-1.12.0/docs/OperatorKernels.md).

## Try the export with made-up data

Run from the churn project directory after `uv sync --frozen --group cloud`.

```sh
.venv/bin/python scripts/churn_cloud_retrain.py --smoke \
  --output-dir runs/cloud/churn --version smoke_ort112_v1 --seed 31

.venv/bin/python scripts/churn_cloud_deploy.py \
  --artifact-dir runs/cloud/churn/smoke_ort112_v1 --config configs/churn-cloud.example.json
```

The first command fits a small model on fabricated rows and checks it against local ONNX Runtime. Use a new version for each run. The second command writes SQL and a plan under `cloud-plan/` inside the version directory. It also accepts `--project`, `--dataset`, `--location`, `--bucket` and `--prefix` directly.

The smoke path contacts Google Cloud only when given `--execute`. It needs [Application Default Credentials](https://cloud.google.com/docs/authentication/provide-credentials-adc), an existing dataset and an existing bucket in the configured location. It writes a versioned ONNX object without replacing an existing object and uses an expiring BigQuery table for the scoring rows. The plan and verification results stay local.
