# Churn and onboarding prediction

The churn project scores the chance that an active account will lapse. The onboarding project uses the first two weeks after signup to score the chance of repeat attendance. Each project includes an ONNX model trained on synthetic SaaS activity and a separate experiment on real KKBox subscription activity.

| Project | Simulated SaaS holdout | KKBox holdout |
| --- | --- | --- |
| [Churn](churn-risk-modeling/) | Mean monthly average precision 0.188 for logistic regression, 0.147 for recency. Pooled ROC-AUC 0.650 and 0.664, respectively. | ROC-AUC 0.897 for boosting, 0.557 for listening recency. Among subscribers absent from training, 0.944 and 0.622. |
| [Onboarding](onboarding-health-score/) | ROC-AUC 0.790 for logistic regression, 0.595 for the checklist, on 118 accounts. | ROC-AUC 0.803 for boosting, 0.786 for early listening days, on 6,410 later signups with a subscription recorded through day 14. |

The simulator in `src/saas_sim/` generated 48 months of activity for 1,024 fictional organizations with data seed 7741. The KKBox benchmarks use subscription and listening records from the WSDM competition on Kaggle. Their targets are failure to renew and repeat listening. The notebooks explain the time splits, coverage and decision metrics for both datasets. They run from the included aggregate results. [Churn notebook](churn-risk-modeling/research/churn.ipynb) · [Onboarding notebook](onboarding-health-score/research/activation_cloud_research.ipynb)

## Run locally

Start from either project directory. Its README shows how to score a sample with ONNX and how to rerun the KKBox experiment with the original archives from Kaggle. Both offline SaaS retrains reproduced the corresponding ONNX files byte for byte. The repository includes BigQuery import and prediction SQL for the SaaS models. BigQuery execution and cloud parity are untested.

| Path inside either project | Contents |
| --- | --- |
| `models/` | SaaS ONNX exports, import SQL and prediction SQL |
| `research/` | Executed notebook, study protocols and local KKBox scripts |
| `reports/study/`, `reports/kkbox/` | Aggregate results for the SaaS and KKBox experiments |
| `scripts/`, `configs/`, `docs/` | Local commands and example serving configuration |
| `src/` | Project features, serving code, temporal modeling utilities and simulator |

Each project has an independent Python environment defined in `pyproject.toml` and `uv.lock`. The repository includes aggregate evaluation reports and the exported models for local scoring. The SaaS study protocols describe the generated inputs, validation and frozen test windows.

Each project includes its MIT license. The KKBox archives come from the [Kaggle competition](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data) and have separate [data terms](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/rules).
