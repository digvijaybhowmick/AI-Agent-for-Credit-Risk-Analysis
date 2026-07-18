# Beginner Demo: Autonomous Credit Risk Modeling Framework

This demo is for anyone—including someone who has never trained a machine
learning model. You do not need Kaggle credentials or your own dataset.

## What you will do

1. Create a safe, synthetic credit dataset.
2. Upload it through the web interface.
3. Select the target and predictor variables.
4. Choose algorithms and hyperparameter grids.
5. Train and compare models.
6. inspect the validation results.
7. Download the fitted model and report.

The demo data is artificial and must not be used for real lending decisions.

## Step 1: Open Terminal

Move into the project directory:

```bash
cd AI-Agent-for-Credit-Risk-Analysis
```

Activate the project environment:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

If your prompt starts with `(.venv)`, the environment is active.

## Step 2: Generate the demo dataset

```bash
python demo/generate_demo_data.py
```

This creates development data and two time vintages:

```text
demo/data/demo_credit_data.csv
demo/data/demo_otv1.csv
demo/data/demo_otv2.csv
```

The file contains these columns:

| Column | Meaning |
|---|---|
| `customer_id` | Artificial customer identifier |
| `age` | Customer age |
| `annual_income` | Annual income |
| `loan_amount` | Requested loan amount |
| `credit_utilization` | Fraction of available credit being used |
| `late_payments` | Previous late-payment count |
| `employment_years` | Years in current employment |
| `home_ownership` | Rent, mortgage, or own |
| `loan_purpose` | Reason for the loan |
| `application_notes` | Synthetic free text for the NLP demonstration |
| `default_flag` | Target: `1` means default and `0` means no default |

## Step 3: Start the web application

```bash
streamlit run streamlit_app.py
```

Your browser should open automatically. If it does not, copy the local URL
shown in Terminal, normally `http://localhost:8501`.

## Step 4: Configure the model search

In the browser:

1. Upload `demo/data/demo_credit_data.csv`.
2. Choose `default_flag` as the target.
3. Select every variable except `customer_id`.
4. Select `application_notes` under **Free-text/NLP variables**.
5. Upload `demo_otv1.csv` as OTV1 and `demo_otv2.csv` as OTV2.
6. Choose the `standalone` and `nlp` modelling techniques.
7. For a fast first run, select:
   - `logistic_regression`
   - `extra_trees`
   - `sgd_text_classifier`
8. Leave cross-validation folds at `3`.
9. Use `1` parallel job for maximum compatibility.
10. Enable **Refit and save every hyperparameter iteration**.
11. Keep the displayed grids or replace them with the small grids from
   [quick_grids.json](quick_grids.json).
12. Review the displayed planned fit count.
13. Click **Run model search**.

OTV1 and OTV2 remain optional; the demo provides both to show performance,
PSI, feature drift, and retraining recommendations across time.

Larger grids test more combinations and take longer.

## Step 5: Understand the result

The application displays:

- **Winner:** the model with the strongest cross-validation score.
- **ROC AUC:** how well the model ranks defaults above non-defaults.
- **F1:** the balance between precision and recall.
- **Governance:** `APPROVED` or `REVIEW`, based on configured validation rules.
- **Grid-search ranking:** every model's best parameters, CV score, test score,
  iteration count, and training time.
- **Iteration explorer:** the complete metric pack for every grid combination.
- **OTV results:** performance and stability for earlier and later vintages.

See [METRICS.md](METRICS.md) for plain-language explanations of every metric.

## Step 6: Download the outputs

Use the three buttons at the bottom of the application:

- **Download model object** → `best_model.pkl`
- **Download HTML report** → `Model_Report.html`
- **Download metadata** → JSON containing decisions and every grid iteration

The same artifacts also remain in:

```text
outputs/
reports/
plots/
```

## One-command alternative

To generate data and run a small model search without the web interface:

```bash
python demo/run_demo.py
```

This tests classical ML and NLP models, persists every iteration, validates
OTV1/OTV2, and prints the winner and report path.

## Use your own dataset

After completing the demo:

1. Upload your own supported tabular file.
2. Select a binary target with exactly two classes.
3. Exclude identifiers, free-text notes, or post-outcome leakage variables.
4. Choose the variables and algorithms you want to test.
5. Start with small grids.
6. Increase the grids only after the first run succeeds.

Supported formats are CSV, TSV, TXT, Excel, Parquet, JSON, JSONL, and Feather.

## Important warning

A technically strong model is not automatically suitable for lending.
Real-world use requires data-quality review, fairness testing, legal and
regulatory review, human oversight, monitoring, and independent validation.

If something goes wrong, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md).
