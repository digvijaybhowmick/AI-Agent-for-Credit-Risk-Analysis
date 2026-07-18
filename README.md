# Autonomous Credit Risk Model Development Agent

A configuration-driven, multi-agent machine-learning lifecycle for the Home
Credit Default Risk dataset. Every agent returns a structured dictionary that
is consumed by the next stage and persisted in model metadata.

## Architecture

```text
Dataset Manager → Dataset Profiler → Strategy Agent
                                      │
                                      ▼
Feature Engineering → Preprocessing → Candidate Model Agent
                                      │
                                      ▼
                              Training Agent
                                      │
                    ┌─────────────────┴──────────────────┐
                    ▼                                    ▼
             Governance Agent                    Explainability Agent
                    │                                    │
                    └───────────────┬────────────────────┘
                                    ▼
                       Monitoring + Report Agents
                                    │
                                    ▼
                  Model, preprocessor, metadata, HTML, plots
```

## Agent responsibilities

- **Dataset Profiler:** dimensions, target, types, memory, missingness,
  duplicates, IQR outliers, skewness, and class balance.
- **Strategy Agent:** reads YAML knowledge rules, explains the problem and
  dataset characteristics, recommends XGBoost/LightGBM/CatBoost with reasons,
  rejects unsuitable models with reasons, and returns preprocessing decisions.
- **Feature Engineering:** removes identifiers, constants, and highly
  correlated features; applies signed log transforms to skewed features.
- **Candidate Model Agent:** dynamically imports only strategy-recommended,
  YAML-enabled model classes. No candidate list is hardcoded in the pipeline.
- **Training Agent:** stores fitted pipelines, hyperparameters, elapsed time,
  predictions, and train/test ROC-AUC.
- **Governance Agent:** generates classification, probability, business, and
  stability metrics; confusion-matrix counts; governance checks; and seven
  validation plots.
- **Explainability Agent:** produces feature importance, SHAP summary,
  dependence, waterfall, top features, and a local explanation.
- **Monitoring Agent:** writes a baseline and can compare a new dataset using
  score PSI and feature PSI, then recommend monitoring or retraining.
- **Report Agent:** generates a standalone model-development report containing
  the profile, reasoning, decisions, models, validation pack, plots, winner,
  and deployment recommendation.

## Setup

Use one Python environment consistently:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Do not combine the commands as `pthonsource`.

## Run

### Web upload interface

```bash
streamlit run streamlit_app.py
```

Upload any binary-classification CSV and select its target column. No dataset
handle, filename configuration, or source-code change is required. Targets
already encoded as `0/1` are preserved; other binary labels are encoded
automatically and the mapping is saved in `outputs/model_metadata.json`.

### Direct CSV

Only the dataset and target are required:

```bash
python main.py --data /path/to/dataset.csv --target target_column
```

Quick development run:

```bash
python main.py --max-rows 5000
```

Full Home Credit run:

```bash
python main.py
```

Use an existing dataset directory:

```bash
python main.py \
  --dataset-path /path/to/home-credit-default-risk \
  --max-rows 5000
```

The directory must contain `application_train.csv`.

Run the Credit Card Fraud dataset:

```bash
python main.py \
  --dataset-handle mlg-ulb/creditcardfraud \
  --filename creditcard.csv \
  --target Class
```

## Outputs

```text
outputs/
  best_model.pkl
  preprocessor.pkl
  model_metadata.json
  monitoring_baseline.json
reports/
  Model_Report.html
plots/
  roc_curve.png
  pr_curve.png
  ks_curve.png
  lift_curve.png
  gain_curve.png
  calibration_curve.png
  confusion_matrix.png
  feature_importance.png
  shap_summary.png
  shap_dependence.png
  shap_waterfall.png
```

Model and governance rules live in `config/model_rules.yaml` and
`config/evaluation.yaml`.

## Tests

```bash
python -m unittest discover -s tests -v
```

CI runs compilation and this test suite on every push and pull request.
