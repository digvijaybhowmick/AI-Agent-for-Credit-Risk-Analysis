import io
import json
from math import prod
from pathlib import Path

import joblib
import streamlit as st

from app.core.config import load_app_config, load_yaml
from app.data.tabular_reader import (
    SUPPORTED_EXTENSIONS,
    read_tabular_data,
)
from main import run


app_config = load_app_config()
application = app_config["application"]

st.set_page_config(
    page_title=application["name"],
    page_icon="🧠",
    layout="wide",
)
st.title(f"🧠 {application['name']}")
st.caption(application["tagline"])
st.write(
    "An agentic credit-risk workbench: upload a tabular dataset, choose the "
    "target and predictors, "
    "select modelling families and algorithms, edit their hyperparameter "
    "grids, and run exhaustive cross-validated model development."
)

extensions = [value.removeprefix(".") for value in SUPPORTED_EXTENSIONS]
source_mode = st.radio(
    "Development dataset source",
    [
        "Browser upload",
        "Local/server file path",
        "Experimental distributed / 1 TB source",
    ],
    horizontal=True,
)
uploaded = None
source_path = None
if source_mode == "Browser upload":
    uploaded = st.file_uploader(
        "Upload development dataset",
        type=extensions,
        help="CSV, TSV, TXT, Excel, Parquet, JSON/JSONL, or Feather.",
    )
elif source_mode == "Local/server file path":
    source_path = st.text_input(
        "Absolute dataset path",
        help=(
            "Use a server-side path for files too large for a browser upload. "
            "In-memory training still requires the data to fit in RAM."
        ),
    )
else:
    st.warning(
        "Experimental scaffold only: configure a Spark/Dask/warehouse URI "
        "here for future distributed execution. The current sklearn backend "
        "will not load a 1 TB dataset into memory."
    )
    distributed_engine = st.selectbox(
        "Distributed engine", ["Spark", "Dask", "DuckDB", "Warehouse SQL"]
    )
    distributed_uri = st.text_input(
        "Dataset URI or table",
        placeholder="s3://bucket/credit-data/ or catalog.schema.table",
    )
    st.code(
        json.dumps(
            {
                "engine": distributed_engine,
                "source": distributed_uri,
                "status": "backend adapter required",
            },
            indent=2,
        ),
        language="json",
    )

if uploaded is not None or source_path:
    try:
        source = uploaded if uploaded is not None else Path(source_path)
        source_name = (
            uploaded.name if uploaded is not None else Path(source_path).name
        )
        data = read_tabular_data(source, filename=source_name)
    except Exception as exc:
        st.error(f"Could not read dataset: {exc}")
        st.stop()

    st.success(f"Loaded {len(data):,} rows and {data.shape[1]} columns.")
    st.caption(
        "Browser uploads are capped at 2 GB. Use a local/server path for "
        "larger files. Data must still fit in memory; terabyte-scale training "
        "requires a distributed backend."
    )
    target = st.selectbox(
        "Target variable",
        options=list(data.columns),
        index=len(data.columns) - 1,
    )
    predictor_options = [
        column for column in data.columns if column != target
    ]
    predictors = st.multiselect(
        "Variables to include",
        options=predictor_options,
        default=predictor_options,
    )
    object_predictors = [
        column
        for column in predictors
        if str(data[column].dtype) in {"object", "string"}
    ]
    text_columns = st.multiselect(
        "Free-text/NLP variables (optional)",
        object_predictors,
        help=(
            "Selected text columns use TF-IDF. Other categorical columns "
            "use one-hot encoding."
        ),
    )
    with st.expander("NLP/TF-IDF defaults"):
        tfidf_max_features = st.number_input(
            "Maximum terms per text column", 100, 100000, 5000
        )
        tfidf_min_df = st.number_input(
            "Minimum document frequency", 1, 100, 2
        )
        tfidf_ngram_max = st.slider(
            "Maximum n-gram length", 1, 3, 2
        )

    config = load_yaml("config/model_rules.yaml")
    catalog = config["models"]
    techniques = sorted(
        {rule.get("category", "standalone") for rule in catalog.values()}
    )
    chosen_techniques = st.multiselect(
        "Modelling techniques",
        techniques,
        default=["standalone"],
    )
    eligible_algorithms = [
        name
        for name, rule in catalog.items()
        if rule.get("category", "standalone") in chosen_techniques
    ]
    algorithms = st.multiselect(
        "Algorithms",
        eligible_algorithms,
        default=[
            name
            for name in (
                "logistic_regression",
                "extra_trees",
                "xgboost",
            )
            if name in eligible_algorithms
        ],
    )
    oversized_choices = [
        name
        for name in algorithms
        if len(data) > catalog[name].get("max_rows", float("inf"))
    ]
    if oversized_choices:
        st.warning(
            "You overrode recommended size limits for: "
            + ", ".join(oversized_choices)
            + ". They remain selectable, but may be extremely slow or "
            "exhaust memory."
        )
    st.subheader("Optional out-of-time vintages")
    st.caption(
        "Upload neither, either, or both. OTV1 should be the earlier period "
        "and OTV2 the later period, with the same model variables."
    )
    otv_first, otv_second = st.columns(2)
    otv1_upload = otv_first.file_uploader(
        "OTV1 (earlier period)", type=extensions, key="otv1"
    )
    otv2_upload = otv_second.file_uploader(
        "OTV2 (later period)", type=extensions, key="otv2"
    )

    first, second, third = st.columns(3)
    cv_folds = first.slider("Cross-validation folds", 2, 10, 3)
    search_jobs = second.selectbox(
        "Parallel grid-search jobs",
        options=[1, 2, 4, -1],
        index=0,
        help="-1 uses every available CPU core.",
    )
    selection_metric = third.selectbox(
        "Champion selection metric",
        [
            "roc_auc",
            "average_precision",
            "balanced_accuracy",
            "f1",
            "ks",
            "accuracy",
            "recall",
            "specificity",
        ],
    )
    persist_iterations = st.checkbox(
        "Refit and save every hyperparameter iteration",
        value=False,
        help=(
            "Allows downloading any iteration, not only each algorithm's "
            "best model. This adds one full fit per parameter combination "
            "and can use substantial time and disk space."
        ),
    )

    st.subheader("Hyperparameter grids")
    st.caption(
        "Enter JSON arrays. GridSearchCV tests the Cartesian product for "
        "each algorithm."
    )
    custom_grids = {}
    grid_errors = []
    total_fits = 0
    for name in algorithms:
        default_grid = catalog[name].get("grid", {})
        text = st.text_area(
            f"{name} grid",
            value=json.dumps(default_grid, indent=2),
            height=150,
            key=f"grid_{name}",
        )
        try:
            grid = json.loads(text)
            if not isinstance(grid, dict):
                raise ValueError("grid must be a JSON object")
            if any(not isinstance(value, list) for value in grid.values()):
                raise ValueError("every parameter value must be an array")
            custom_grids[name] = grid
            combinations = prod(
                (len(value) for value in grid.values()),
                start=1,
            )
            total_fits += combinations * cv_folds
        except (json.JSONDecodeError, ValueError) as exc:
            grid_errors.append(f"{name}: {exc}")

    st.info(
        f"Planned cross-validation fits: {total_fits:,} "
        f"across {len(algorithms)} algorithms."
    )
    st.dataframe(data.head(20), width="stretch")

    if st.button("Run model search", type="primary"):
        if data[target].nunique(dropna=False) != 2:
            st.error("The selected target must contain exactly two classes.")
        elif not predictors:
            st.error("Select at least one predictor variable.")
        elif not algorithms:
            st.error("Select at least one algorithm.")
        elif grid_errors:
            st.error("Fix grid configuration: " + "; ".join(grid_errors))
        else:
            try:
                otv1_data = (
                    read_tabular_data(
                        otv1_upload, filename=otv1_upload.name
                    )
                    if otv1_upload
                    else None
                )
                otv2_data = (
                    read_tabular_data(
                        otv2_upload, filename=otv2_upload.name
                    )
                    if otv2_upload
                    else None
                )
            except Exception as exc:
                st.error(f"Could not read OTV dataset: {exc}")
                st.stop()
            with st.spinner(
                "Running profiling, feature engineering, exhaustive grid "
                "search, governance, explainability, and reporting…"
            ):
                try:
                    result = run(
                        dataframe=data,
                        target_column=target,
                        filename=source_name,
                        selected_features=predictors,
                        selected_models=algorithms,
                        hyperparameter_grids=custom_grids,
                        search_config={
                            "cv_folds": cv_folds,
                            "n_jobs": search_jobs,
                            "scoring": selection_metric,
                            "persist_all_iterations": persist_iterations,
                        },
                        text_columns=text_columns,
                        text_settings={
                            "max_features": int(tfidf_max_features),
                            "ngram_range": [1, tfidf_ngram_max],
                            "min_df": int(tfidf_min_df),
                        },
                        otv1=otv1_data,
                        otv2=otv2_data,
                    )
                except Exception as exc:
                    st.error(
                        "The run could not be completed. Check the target, "
                        "selected variables, CV folds, model dependencies, "
                        "and hyperparameter names/values."
                    )
                    with st.expander("Technical details"):
                        st.code(f"{type(exc).__name__}: {exc}")
                else:
                    metrics = result["governance"]["metrics"]
                    columns = st.columns(4)
                    columns[0].metric("Winner", result["winner"])
                    columns[1].metric(
                        "ROC AUC", f"{metrics['roc_auc']:.4f}"
                    )
                    columns[2].metric("F1", f"{metrics['f1']:.4f}")
                    columns[3].metric(
                        "Governance",
                        result["governance"]["status"],
                    )
                    st.subheader("Grid-search ranking")
                    ranking = []
                    for name, record in result["training"][
                        "records"
                    ].items():
                        ranking.append(
                            {
                                "algorithm": name,
                                "best_cv_score": record["best_cv_score"],
                                "test_roc_auc": record["test_roc_auc"],
                                "iterations": record["iterations_tested"],
                                "training_seconds": record[
                                    "training_seconds"
                                ],
                                "best_parameters": json.dumps(
                                    record["hyperparameters"]
                                ),
                            }
                        )
                    st.dataframe(
                        sorted(
                            ranking,
                            key=lambda row: row["best_cv_score"],
                            reverse=True,
                        ),
                        width="stretch",
                    )
                    st.subheader("Validation metrics")
                    st.json(metrics)
                    st.subheader("Out-of-time vintage validation")
                    st.json(result["vintage_validation"])

                    st.subheader("Download champion or challenger")
                    downloadable_model = st.selectbox(
                        "Model object",
                        list(result["training"]["records"]),
                    )
                    selected_model = result["training"]["records"][
                        downloadable_model
                    ]["pipeline"]
                    model_buffer = io.BytesIO()
                    joblib.dump(selected_model, model_buffer)
                    report_path = Path(result["report"]["path"])
                    metadata_path = Path(result["metadata_path"])
                    first, second, third = st.columns(3)
                    first.download_button(
                        "Download model object",
                        model_buffer.getvalue(),
                        file_name=f"{downloadable_model}.pkl",
                        mime="application/octet-stream",
                    )
                    second.download_button(
                        "Download HTML report",
                        report_path.read_bytes(),
                        file_name=report_path.name,
                        mime="text/html",
                    )
                    third.download_button(
                        "Download metadata",
                        metadata_path.read_bytes(),
                        file_name=metadata_path.name,
                        mime="application/json",
                    )
                    st.subheader("Explore every modelling iteration")
                    iteration_algorithm = st.selectbox(
                        "Algorithm iterations",
                        list(result["training"]["records"]),
                        key="iteration_algorithm",
                    )
                    iteration_record = result["training"]["records"][
                        iteration_algorithm
                    ]
                    iteration_rows = []
                    for iteration in iteration_record[
                        "search_iterations"
                    ]:
                        row = {
                            "iteration": iteration["iteration"],
                            "rank": iteration["rank"],
                            "parameters": json.dumps(
                                iteration["parameters"]
                            ),
                        }
                        row.update(
                            {
                                f"cv_{key}": value
                                for key, value in iteration[
                                    "validation_metrics"
                                ].items()
                            }
                        )
                        row.update(
                            {
                                f"train_{key}": value
                                for key, value in iteration[
                                    "train_metrics"
                                ].items()
                            }
                        )
                        iteration_rows.append(row)
                    st.dataframe(
                        iteration_rows,
                        width="stretch",
                    )
                    saved_iterations = iteration_record[
                        "iteration_model_paths"
                    ]
                    if saved_iterations:
                        iteration_number = st.selectbox(
                            "Saved iteration",
                            list(saved_iterations),
                        )
                        iteration_path = Path(
                            saved_iterations[iteration_number]
                        )
                        st.download_button(
                            "Download selected iteration model",
                            iteration_path.read_bytes(),
                            file_name=iteration_path.name,
                            mime="application/octet-stream",
                        )
                    else:
                        st.info(
                            "Iteration scores and parameters are available. "
                            "Enable 'Refit and save every hyperparameter "
                            "iteration' before running to download each object."
                        )
