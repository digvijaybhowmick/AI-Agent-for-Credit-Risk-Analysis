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
from app.core.config import ensure_output_directories, load_yaml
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
):
    root = ensure_output_directories()
    model_config = load_yaml("config/model_rules.yaml")
    evaluation_config = load_yaml("config/evaluation.yaml")
    target = target_column or model_config["target_column"]
    model_config["target_column"] = target
    filename = filename or "application_train.csv"
    print("\n🧠 Autonomous Model Development Agent\n")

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

    profile = DatasetProfilerAgent(raw_frame, target).profile()
    strategy_agent = StrategyAgent(
        profile, model_config, evaluation_config
    )
    strategy = strategy_agent.generate()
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
    ).build()
    trainer = TrainingAgent(
        preprocessing["preprocessor"],
        candidate_output,
        model_config,
    )
    split = trainer.split(preprocessing["X"], preprocessing["y"])
    training = trainer.train(split)

    metric = evaluation_config["selection_metric"]
    winner, winning_record = max(
        training["records"].items(),
        key=lambda item: item[1][f"test_{metric}"],
    )
    governance = GovernanceAgent(
        evaluation_config, root / "plots"
    ).validate(winner, winning_record, split)
    explainability = ExplainabilityAgent(root / "plots").explain(
        winning_record["pipeline"], split["X_test"]
    )

    model_path = root / "outputs" / "best_model.pkl"
    preprocessor_path = root / "outputs" / "preprocessor.pkl"
    joblib.dump(winning_record["pipeline"], model_path)
    joblib.dump(
        winning_record["pipeline"].named_steps["preprocessor"],
        preprocessor_path,
    )

    monitoring = MonitoringAgent(
        root / "outputs",
        drift_threshold=evaluation_config["approval"]["maximum_psi"],
    ).create_baseline(
        feature_output["data"],
        winning_record["test_predictions"],
        target,
        target_values=preprocessing["y"],
    )
    deployment = (
        "DEPLOY"
        if governance["status"] == "APPROVED"
        else "VALIDATE_AND_REVIEW_BEFORE_DEPLOYMENT"
    )
    report_context = {
        "profile": profile,
        "strategy": strategy,
        "feature_engineering": feature_output,
        "training": training,
        "governance": governance,
        "explainability": explainability,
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
        },
        "profile": profile,
        "strategy": strategy,
        "feature_engineering": {
            key: value
            for key, value in feature_output.items()
            if key != "data"
        },
        "candidate_models": list(candidate_output["models"]),
        "target_mapping": preprocessing["target_mapping"],
        "unavailable_models": candidate_output["unavailable"],
        "training": training_metadata,
        "training_errors": training["errors"],
        "winner": winner,
        "governance": governance,
        "explainability": explainability,
        "monitoring_baseline": monitoring["path"],
        "report": report,
        "deployment_recommendation": deployment,
    }
    metadata_path = root / "outputs" / "model_metadata.json"
    metadata_path.write_text(
        json.dumps(_json_safe(metadata), indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("AUTONOMOUS PIPELINE COMPLETE")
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
        "winner": winner,
        "profile": profile,
        "strategy": strategy,
        "feature_engineering": feature_output,
        "training": training,
        "governance": governance,
        "explainability": explainability,
        "monitoring": monitoring,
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
        "--max-rows",
        type=int,
        help="Load the first N rows for a faster development run.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        dataset_path=args.dataset_path,
        data_file=args.data,
        max_rows=args.max_rows,
        dataset_handle=args.dataset_handle,
        filename=args.filename,
        target_column=args.target,
    )
