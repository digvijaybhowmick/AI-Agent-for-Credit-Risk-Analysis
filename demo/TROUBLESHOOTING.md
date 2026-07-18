# Demo Troubleshooting

## `command not found: streamlit`

Activate the environment and install dependencies:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## `ModuleNotFoundError`

You are probably using a different Python interpreter:

```bash
which python
python --version
python -m pip install -r requirements.txt
```

## Target must contain exactly two classes

This pipeline currently handles binary classification. Select a column such as
`default_flag` containing two outcomes.

## Grid JSON error

Every grid must be a JSON object, and every parameter must contain an array:

```json
{
  "max_depth": [3, 5],
  "learning_rate": [0.03, 0.1]
}
```

JSON uses lowercase `true`, `false`, and `null`.

## The planned fit count is very large

The number of fits is:

```text
parameter combinations × CV folds
```

Remove some grid values, select fewer algorithms, or reduce CV folds.

## Training takes too long

Start with:

- 2–3 algorithms
- 2–3 CV folds
- 1–2 values per hyperparameter
- fewer selected variables

Then expand the search.

## A model search fails

The pipeline records a failed algorithm and continues when other candidates
remain. Read `outputs/model_metadata.json` under `training_errors`.

## The report says `REVIEW`

This is not a software failure. One or more governance checks did not meet the
thresholds in `config/evaluation.yaml`.

## The browser does not open

Open the URL printed by Streamlit, usually:

```text
http://localhost:8501
```
