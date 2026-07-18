# Autonomous Credit Risk Modeling Framework

[![Tests](https://github.com/digvijaybhowmick/AI-Agent-for-Credit-Risk-Analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/digvijaybhowmick/AI-Agent-for-Credit-Risk-Analysis/actions/workflows/tests.yml)
[![Python 3.9–3.12](https://img.shields.io/badge/python-3.9%E2%80%933.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status: Beta](https://img.shields.io/badge/status-beta-orange.svg)](CHANGELOG.md)

**An agentic framework for credit-risk model development, governance,
explainability, stability monitoring, and reporting.**

A configuration-driven, multi-agent machine-learning workbench for arbitrary
binary credit-risk datasets. Every agent returns a structured dictionary that
is consumed by the next stage and persisted in model metadata.

This is more than a predictive model: it is an extensible framework that
coordinates specialized agents across the complete model-development
lifecycle.

> Status: development/research workbench. The pipeline automates model
> development and validation, but its output must still pass independent model
> risk review before a lending decision or production deployment.

## New here?

Follow the step-by-step [beginner demo](demo/README.md). It includes synthetic
data, a one-command example, plain-language metric explanations, and
troubleshooting—no Kaggle account or machine-learning background required.

## Architecture

```mermaid
flowchart TD
    A[Dataset upload / path / Kaggle] --> B[Dataset Profiler Agent]
    B --> C[Strategy Agent]
    C --> D[Feature Engineering Agent]
    D --> E[Preprocessing Agent]
    E --> F[Candidate Model Agent]
    F --> G[Training + Grid Search Agent]
    G --> H[Governance Agent]
    G --> I[Explainability Agent]
    H --> J[Monitoring + Vintage Validation]
    I --> K[Report Agent]
    J --> K
    K --> L[(Models, metadata, HTML and plots)]
    M[model_rules.yaml] --> C
    N[evaluation.yaml] --> H
    O[app.yaml + environment] --> B
```

Each arrow is a structured dictionary contract. Agents do not independently
re-read or reinterpret the source dataset.

### Repository layout

```text
app/
  agents/              pipeline stages
  core/                configuration and rotating logging
  data/                Kaggle and multi-format table readers
  utils/               evaluation, scoring and NLP utilities
config/
  app.yaml             runtime paths and logging
  model_rules.yaml     model registry and default grids
  evaluation.yaml      selection and governance thresholds
demo/
  data/                tracked development and OTV examples
  sample_outputs/      report and metadata examples
tests/                 data and per-agent contract tests
.github/workflows/     continuous integration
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

## Installation

Python 3.9–3.12 is supported. Clone the project and create an isolated
environment:

```bash
git clone https://github.com/digvijaybhowmick/AI-Agent-for-Credit-Risk-Analysis.git
cd AI-Agent-for-Credit-Risk-Analysis
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The repository is also an installable Python package. After installation, the
CLI is available as either `python main.py` or `credit-risk-framework`.

macOS users selecting XGBoost may also need:

```bash
brew install libomp
```

Use the same Python environment for installation and execution. Do not combine
the activation command with `python` as `pthonsource`.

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
python main.py \
  --data demo/data/demo_credit_data.csv \
  --target default_flag \
  --models logistic_regression \
  --cv-folds 3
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

### Sample terminal output

Exact metrics vary by environment and selected grid:

```text
AUTONOMOUS CREDIT RISK FRAMEWORK — PIPELINE COMPLETE
Winner              : logistic_regression
ROC AUC             : 0.7304
Governance          : APPROVED
Deployment          : DEPLOY
Model               : outputs/best_model.pkl
Metadata            : outputs/model_metadata.json
Report              : reports/Model_Report.html
```

This snapshot came from the example command above on July 18, 2026; exact
metrics can vary slightly by dependency version. Tracked examples are available in
[`demo/data`](demo/data) and
[`demo/sample_outputs`](demo/sample_outputs). The datasets are synthetic and
contain no real customer information.

## Configuration and logging

- `config/app.yaml` controls paths, runtime defaults, and logging.
- `config/model_rules.yaml` is the algorithm registry and default search space.
- `config/evaluation.yaml` controls the champion metric and approval limits.
- `CREDIT_RISK_ENV=production` optionally overlays
  `config/app.production.yaml` when that file exists.
- `CREDIT_RISK_LOG_LEVEL=DEBUG` overrides the configured log level.

Logs go to both the console and the rotating file `logs/application.log`.
Rotation size and retained backups are configurable in `config/app.yaml`.

## Quality checks

```bash
python -m pip install -r requirements-dev.txt
ruff check .
python -m coverage run -m unittest discover -s tests -v
python -m coverage report
python -m compileall -q main.py streamlit_app.py app demo tests
```

Tests cover the active agent contracts: profiling, strategy, feature
engineering, preprocessing, candidate construction, training, governance,
explainability, monitoring, vintage validation, and reporting. Data loading,
configuration, upload formats, NLP preprocessing, demo reproducibility, and
grid-iteration persistence are also tested.

GitHub Actions runs configuration validation, linting, compilation, the
complete test suite, and branch-coverage enforcement on Python 3.9 through 3.12
for every push and pull request. The Python package and tool configuration live
in `pyproject.toml`; CI rejects coverage below 70%.

## Roadmap

- [x] Configuration-driven model registry and governance rules
- [x] Multi-format data upload, variable selection, NLP, ML/DL and ensembles
- [x] Per-iteration validation pack and downloadable model artifacts
- [x] OTV1/OTV2 stability validation, explainability and HTML reporting
- [x] Rotating logs, per-agent contract tests and continuous integration
- [ ] Replace in-memory processing with a Spark/Dask backend for very large data
- [ ] Add experiment tracking and a versioned model registry
- [ ] Add API serving, authentication and role-based access
- [ ] Add container images and deployment manifests
- [ ] Add data-contract/schema validation and fairness monitoring
- [ ] Add scheduled drift checks and automated retraining approval workflows

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. Security
issues must follow [SECURITY.md](SECURITY.md), and community participation is
covered by the [Code of Conduct](CODE_OF_CONDUCT.md). Release history is
recorded in [CHANGELOG.md](CHANGELOG.md).

Keep generated models, plots, logs, and full reports out of Git; only
deliberately curated examples belong in `demo/`.
