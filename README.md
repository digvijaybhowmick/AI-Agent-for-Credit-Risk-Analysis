# Autonomous Credit Risk Model Development Agent

A configuration-driven, multi-agent machine-learning workbench for arbitrary
binary credit-risk datasets. Every agent returns a structured dictionary that
is consumed by the next stage and persisted in model metadata.

## New here?

Follow the step-by-step [beginner demo](demo/README.md). It includes synthetic
data, a one-command example, plain-language metric explanations, and
troubleshooting—no Kaggle account or machine-learning background required.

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
  YAML-enabled model classes, filtered by user-selected modelling families and
  algorithms.
- **Training Agent:** performs exhaustive per-model `GridSearchCV`, records
  every iteration, selects the best hyperparameters, and stores fitted
  pipelines, elapsed time, predictions, and train/test ROC-AUC.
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

Upload any supported binary-classification table and select its target column. No dataset
handle, filename configuration, or source-code change is required. Targets
already encoded as `0/1` are preserved; other binary labels are encoded
automatically and the mapping is saved in `outputs/model_metadata.json`.

The interface supports:

- CSV, TSV, TXT, Excel, Parquet, JSON, JSONL, and Feather uploads
- target and predictor-variable selection
- optional OTV1 (earlier vintage), OTV2 (later vintage), either, or both
- optional NLP text columns with editable TF-IDF defaults
- standalone, deep-learning, and ensemble modelling families
- algorithm selection
- editable JSON hyperparameter grids for every selected algorithm
- configurable cross-validation folds and parallel search jobs
- ranked search results and best-parameter display
- downloads for the fitted model object, HTML report, and JSON metadata
- champion/challenger selection and downloads for every successful model

OTV datasets are scored with the champion using the development transformations.
The output includes score PSI, feature PSI, drift/retraining recommendations,
and the complete metric pack when the target is included.

Browser uploads are capped at 2 GB. Larger local files can be selected by
server path, but this implementation is in-memory. True terabyte-scale
training requires a distributed backend such as Spark/Dask or warehouse-native
ML; increasing a browser limit alone cannot make 1 TB processing safe. The UI
keeps an experimental distributed/1 TB configuration scaffold for a future
backend adapter.

Available algorithms include logistic regression, random forest, Extra Trees,
decision trees, gradient boosting, XGBoost, LightGBM, CatBoost, KNN, RBF SVM,
multilayer and deep neural networks, NLP-oriented SGD and linear SVM models,
bagging, AdaBoost, soft voting, and stacking.

Users can override size recommendations and select any registered model. Enable
**Refit and save every hyperparameter iteration** to persist and download a
fitted object for each grid combination, including non-winning models and
non-winning iterations.

Every iteration stores cross-validated mean and standard deviation for
accuracy, balanced accuracy, precision, recall/sensitivity, specificity, F1,
ROC-AUC, Gini, KS, average precision, log loss, Brier score, bad rate, approval
rate, approved-population default rate, and capture rate. PSI and CSI remain
holdout/vintage measures because they compare population distributions rather
than individual CV folds.

### Direct CSV

Only the dataset and target are required:

```bash
python main.py --data /path/to/dataset.csv --target target_column
```

Select variables and algorithms:

```bash
python main.py \
  --data /path/to/dataset.parquet \
  --target default_flag \
  --features income,age,loan_amount,utilization \
  --models xgboost,lightgbm,neural_network,soft_voting \
  --cv-folds 5
```

Provide custom grids in JSON:

```json
{
  "xgboost": {
    "max_depth": [3, 5, 7],
    "learning_rate": [0.03, 0.1]
  },
  "neural_network": {
    "hidden_layer_sizes": [[64], [128, 64]],
    "alpha": [0.0001, 0.001]
  }
}
```

```bash
python main.py \
  --data /path/to/dataset.csv \
  --target default_flag \
  --models xgboost,neural_network \
  --grid-config grids.json \
  --cv-folds 5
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
