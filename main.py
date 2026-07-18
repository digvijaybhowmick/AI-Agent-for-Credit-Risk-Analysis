import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from app.agents.candidate_model_agent import CandidateModelAgent
from app.agents.dataset_profiler_agent import DatasetProfilerAgent
from app.agents.explainability_agent import ExplainabilityAgent
from app.agents.feature_engineering_agent import FeatureEngineeringAgent
from app.agents.governance_agent import GovernanceAgent
from app.agents.monitoring_agent import MonitoringAgent
from app.agents.preprocessing_agent import PreprocessingAgent
from app.agents.report_agent import ReportAgent
from app.agents.strategy_agent import StrategyAgent
from app.agents.training_agent import TrainingAgent
from app.agents.vintage_validation_agent import VintageValidationAgent
from app.core.config import ensure_output_directories, load_app_config, load_yaml
from app.core.logger import logger
from app.data.dataset_manager import DatasetManager
from app.data.loader import DataLoader


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def run(
    dataset_path=None,
    data_file=None,
    dataframe=None,
    max_rows=None,
    dataset_handle=None,
    filename=None,
    target_column=None,
    selected_features=None,
    selected_models=None,
    hyperparameter_grids=None,
    search_config=None,
    text_columns=None,
    text_settings=None,
    otv1=None,
    otv2=None,
):
    root = ensure_output_directories()
    app_config = load_app_config()
    application_name = app_config["application"]["name"]
    model_config = load_yaml("config/model_rules.yaml")
    evaluation_config = load_yaml("config/evaluation.yaml")
    target = target_column or model_config["target_column"]
    model_config["target_column"] = target
    filename = filename or "application_train.csv"
    print(f"\n🧠 {application_name}\n")

    if dataframe is not None:
        raw_frame = dataframe.head(max_rows).copy() if max_rows else dataframe.copy()
        if target not in raw_frame:
            raise ValueError(f"Target column '{target}' is missing")
        path = Path("<uploaded-dataframe>")
    else:
        path = (
            Path(data_file).expanduser()
            if data_file
            else (
                Path(dataset_path).expanduser()
                if dataset_path
                else DatasetManager().download_dataset(dataset_handle)
            )
        )
        raw_frame = DataLoader(
            path,
            filename=filename,
            target_column=target,
        ).load_data(nrows=max_rows)
    if selected_features:
        missing_features = [
            column
            for column in selected_features
            if column not in raw_frame.columns
        ]
        if missing_features:
            raise ValueError(
                f"Selected variables are missing: {missing_features}"
            )
        columns = list(dict.fromkeys(selected_features + [target]))
        raw_frame = raw_frame[columns].copy()
    if raw_frame.columns.duplicated().any():
        duplicates = raw_frame.columns[raw_frame.columns.duplicated()].tolist()
        raise ValueError(f"Dataset contains duplicate columns: {duplicates}")
    raw_frame = raw_frame.replace([np.inf, -np.inf], np.nan)
    if raw_frame[target].isna().any():
        raise ValueError("Target column contains missing or infinite values")
    if raw_frame[target].nunique() != 2:
        raise ValueError("Target must contain exactly two classes")
    requested_folds = int((search_config or {}).get("cv_folds", 3))
    minority_count = int(raw_frame[target].value_counts().min())
    if minority_count < requested_folds:
        raise ValueError(
            f"The minority target class has {minority_count} rows, but "
            f"{requested_folds}-fold CV requires at least "
            f"{requested_folds}. Reduce CV folds or add more observations."
        )

    profile = DatasetProfilerAgent(raw_frame, target).profile()
    strategy_agent = StrategyAgent(
        profile, model_config, evaluation_config
    )
    strategy = strategy_agent.generate()
    strategy["feature_engineering_decisions"]["text_columns"] = (
        text_columns or []
    )
    strategy["feature_engineering_decisions"]["text_settings"] = (
        text_settings
        or {"max_features": 5000, "ngram_range": [1, 2], "min_df": 2}
    )
    strategy_agent.display(strategy)

    feature_output = FeatureEngineeringAgent(
        raw_frame,
        strategy,
        target_column=target,
        id_columns=model_config.get("id_columns", []),
    ).transform()
    preprocessing = PreprocessingAgent(
        feature_output, target_column=target
    ).preprocess()

    candidate_output = CandidateModelAgent(
        model_config, strategy
    ).build(
        selected_models=selected_models,
        custom_grids=hyperparameter_grids,
    )
    trainer = TrainingAgent(
        preprocessing["preprocessor"],
        candidate_output,
        model_config,
        search_config=search_config,
        iteration_artifacts_dir=root / "outputs" / "iterations",
    )
    split = trainer.split(preprocessing["X"], preprocessing["y"])
    training = trainer.train(split)

    winner, winning_record = max(
        training["records"].items(),
        key=lambda item: item[1]["best_cv_score"],
    )
    governance = GovernanceAgent(
        evaluation_config, root / "plots"
    ).validate(winner, winning_record, split)
    explainability = ExplainabilityAgent(root / "plots").explain(
        winning_record["pipeline"],
        split["X_test"],
        split["y_test"],
    )

    model_path = root / "outputs" / "best_model.pkl"
    preprocessor_path = root / "outputs" / "preprocessor.pkl"
    joblib.dump(winning_record["pipeline"], model_path)
    joblib.dump(
        winning_record["pipeline"].named_steps["preprocessor"],
        preprocessor_path,
    )
    model_paths = {}
    for name, record in training["records"].items():
        challenger_path = root / "outputs" / "models" / f"{name}.pkl"
        joblib.dump(record["pipeline"], challenger_path)
        model_paths[name] = str(challenger_path)

    monitoring = MonitoringAgent(
        root / "outputs",
        drift_threshold=evaluation_config["approval"]["maximum_psi"],
    ).create_baseline(
        feature_output["data"],
        winning_record["test_predictions"],
        target,
        target_values=preprocessing["y"],
    )
    vintage_agent = VintageValidationAgent(
        root / "plots",
        threshold=evaluation_config.get("threshold", 0.5),
        drift_threshold=evaluation_config["approval"]["maximum_psi"],
    )
    target_mapping = preprocessing["target_mapping"]
    vintage_validation = {
        "otv1": vintage_agent.validate(
            "OTV1",
            otv1,
            winning_record["pipeline"],
            feature_output,
            list(preprocessing["X"].columns),
            target,
            target_mapping,
            monitoring["baseline"],
        ),
        "otv2": vintage_agent.validate(
            "OTV2",
            otv2,
            winning_record["pipeline"],
            feature_output,
            list(preprocessing["X"].columns),
            target,
            target_mapping,
            monitoring["baseline"],
        ),
    }
    deployment = (
        "DEPLOY"
        if governance["status"] == "APPROVED"
        else "VALIDATE_AND_REVIEW_BEFORE_DEPLOYMENT"
    )
    report_context = {
        "application_name": application_name,
        "profile": profile,
        "strategy": strategy,
        "feature_engineering": feature_output,
        "training": training,
        "governance": governance,
        "explainability": explainability,
        "vintage_validation": vintage_validation,
        "winner": winner,
        "deployment_recommendation": deployment,
    }
    report = ReportAgent(root / "reports").generate(report_context)

    training_metadata = {
        name: {
            key: value
            for key, value in record.items()
            if key not in (
                "pipeline",
                "train_predictions",
                "test_predictions",
            )
        }
        for name, record in training["records"].items()
    }
    metadata = {
        "dataset": {
            "handle": dataset_handle,
            "path": str(path),
            "filename": (
                Path(data_file).name if data_file else filename
            ),
            "target_column": target,
            "selected_features": selected_features,
        },
        "profile": profile,
        "strategy": strategy,
        "feature_engineering": {
            key: value
            for key, value in feature_output.items()
            if key != "data"
        },
        "candidate_models": list(candidate_output["models"]),
        "parameter_grids": candidate_output["parameter_grids"],
        "model_paths": model_paths,
        "target_mapping": preprocessing["target_mapping"],
        "unavailable_models": candidate_output["unavailable"],
        "training": training_metadata,
        "training_errors": training["errors"],
        "winner": winner,
        "governance": governance,
        "explainability": explainability,
        "monitoring_baseline": monitoring["path"],
        "vintage_validation": vintage_validation,
        "report": report,
        "deployment_recommendation": deployment,
    }
    metadata_path = root / "outputs" / "model_metadata.json"
    metadata_path.write_text(
        json.dumps(_json_safe(metadata), indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("AUTONOMOUS CREDIT RISK FRAMEWORK — PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Winner              : {winner}")
    print(
        f"ROC AUC             : "
        f"{governance['metrics']['roc_auc']:.4f}"
    )
    print(f"Governance          : {governance['status']}")
    print(f"Deployment          : {deployment}")
    print(f"Model               : {model_path}")
    print(f"Metadata            : {metadata_path}")
    print(f"Report              : {report['path']}")
    print("=" * 60)
    logger.info("Autonomous pipeline completed successfully")
    return {
        "model": winning_record["pipeline"],
        "model_path": str(model_path),
        "model_paths": model_paths,
        "winner": winner,
        "profile": profile,
        "strategy": strategy,
        "feature_engineering": feature_output,
        "training": training,
        "governance": governance,
        "explainability": explainability,
        "monitoring": monitoring,
        "vintage_validation": vintage_validation,
        "report": report,
        "metadata_path": str(metadata_path),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Autonomous credit-risk model development pipeline."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--data",
        help="Path to a CSV file. Only --data and --target are required.",
    )
    source.add_argument(
        "--dataset-path",
        help="Directory containing the dataset CSV.",
    )
    parser.add_argument(
        "--dataset-handle",
        help=(
            "Kaggle dataset handle used when --dataset-path is omitted. "
            "Defaults to the Home Credit dataset."
        ),
    )
    parser.add_argument(
        "--filename",
        default="application_train.csv",
        help="CSV filename inside the dataset directory.",
    )
    parser.add_argument(
        "--target",
        default="TARGET",
        help="Binary target column.",
    )
    parser.add_argument(
        "--features",
        help="Comma-separated predictor columns; defaults to all predictors.",
    )
    parser.add_argument(
        "--models",
        help="Comma-separated algorithms; defaults to strategy selections.",
    )
    parser.add_argument(
        "--grid-config",
        help="Path to JSON containing per-model parameter grids.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=3,
        help="Cross-validation folds used by exhaustive grid search.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        help="Load the first N rows for a faster development run.",
    )
    return parser.parse_args()


def main():
    """Run the command-line entry point."""
    args = parse_args()
    custom_grids = None
    if args.grid_config:
        custom_grids = json.loads(
            Path(args.grid_config).read_text(encoding="utf-8")
        )
    run(
        dataset_path=args.dataset_path,
        data_file=args.data,
        max_rows=args.max_rows,
        dataset_handle=args.dataset_handle,
        filename=args.filename,
        target_column=args.target,
        selected_features=(
            [value.strip() for value in args.features.split(",")]
            if args.features
            else None
        ),
        selected_models=(
            [value.strip() for value in args.models.split(",")]
            if args.models
            else None
        ),
        hyperparameter_grids=custom_grids,
        search_config={"cv_folds": args.cv_folds},
    )


if __name__ == "__main__":
    main()
