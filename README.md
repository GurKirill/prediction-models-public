# Churn and onboarding prediction

These two Python projects answer practical questions for subscription products. Which active accounts are likely to leave? Which new accounts are likely to return after their first two weeks?

Each project builds features from the history available on the scoring date, trains on earlier records and evaluates on later ones. The SaaS studies use simulated activity from 1,024 fictional organizations over 48 months. The real-data studies use registration, billing and listening records from the KKBox competition on Kaggle.

## How it fits together

```mermaid
flowchart TD
    A[Simulated SaaS activity] --> B[Features available on the scoring date]
    B --> C[Training and later test]
    C --> D[ONNX export and local scoring]
    D -.-> E[Prepared GCS import and BigQuery prediction SQL]
    F[KKBox archives] --> G[Earlier and later subscriber cohorts]
    G --> H[Baseline and boosting on the same test rows]
    C --> I[Reports and notebooks]
    H --> I
```

## Results

| Project | Simulated SaaS holdout | KKBox holdout |
| --- | --- | --- |
| [Churn](churn-risk-modeling/) | Logistic regression led on mean monthly average precision (0.188 vs. 0.147). Recency led on pooled ROC-AUC (0.664 vs. 0.650). | Boosting scored 0.8972 ROC-AUC vs. 0.5568 for listening recency. It found 15,700 vs. 2,855 positive snapshots in the same top-10% budget. |
| [Onboarding](onboarding-health-score/) | Logistic regression scored 0.790 ROC-AUC vs. 0.595 for the checklist on 118 accounts. | Boosting scored 0.8029 ROC-AUC vs. 0.7862 for early listening days. It found 588 vs. 585 repeat listeners in the top 10%. |

The notebooks show the date splits, data checks and monthly results. They run from the included aggregate reports. [Churn notebook](churn-risk-modeling/research/churn.ipynb) · [Onboarding notebook](onboarding-health-score/research/activation_cloud_research.ipynb)

## Run locally

Use the quick local demos to train a small model on generated rows, check its predictions with ONNX Runtime and preview the BigQuery SQL. The demos use no external datasets. A full KKBox rerun requires the original archives from Kaggle. [Churn demo](churn-risk-modeling/README.md#quick-local-demo) · [Onboarding demo](onboarding-health-score/README.md#quick-local-demo)

Both offline SaaS retrains reproduced the corresponding ONNX files byte for byte. BigQuery import and prediction SQL are prepared. Cloud execution and Python-to-BigQuery prediction parity remain unverified.

| Path inside either project | Contents |
| --- | --- |
| `models/` | SaaS ONNX exports, import SQL and prediction SQL |
| `research/` | Executed notebook, study protocols and local KKBox scripts |
| `reports/study/`, `reports/kkbox/` | Aggregate results for the SaaS and KKBox experiments |
| `scripts/`, `configs/`, `docs/` | Local commands and example serving configuration |
| `src/` | Project features, serving code, temporal modeling utilities and simulator |

Each project has an independent Python environment defined in `pyproject.toml` and `uv.lock`. The repository includes aggregate evaluation reports and the exported models for local scoring. The SaaS study protocols describe the generated inputs, validation and frozen test windows.

Each project includes its MIT license. The KKBox archives come from the [Kaggle competition](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data) and have separate [data terms](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/rules).
