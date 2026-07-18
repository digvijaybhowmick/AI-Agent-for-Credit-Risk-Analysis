from time import perf_counter
from pathlib import Path

import joblib
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from app.core.logger import logger
from app.utils.scoring import get_cv_scorers


class TrainingAgent:
    def __init__(
        self,
        preprocessor,
        candidate_output,
        config,
        search_config=None,
        iteration_artifacts_dir=None,
    ):
        self.preprocessor = preprocessor
        self.candidates = candidate_output["models"]
        self.parameter_grids = candidate_output["parameter_grids"]
        self.config = config
        self.search_config = search_config or {}
        self.iteration_artifacts_dir = (
            Path(iteration_artifacts_dir)
            if iteration_artifacts_dir
            else None
        )

    def split(self, X, y):
        split = train_test_split(
            X,
            y,
            test_size=self.config.get("test_size", 0.2),
            random_state=self.config.get("random_state", 42),
            stratify=y,
        )
        return {
            "X_train": split[0],
            "X_test": split[1],
            "y_train": split[2],
            "y_test": split[3],
        }

    def train(self, split):
        records, errors = {}, []
        folds = int(self.search_config.get("cv_folds", 3))
        selection_metric = self.search_config.get(
            "scoring", "roc_auc"
        )
        scorers = get_cv_scorers()
        if selection_metric not in scorers:
            raise ValueError(
                f"Unsupported selection metric '{selection_metric}'"
            )
        n_jobs = int(self.search_config.get("n_jobs", 1))
        cross_validation = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=self.config.get("random_state", 42),
        )
        print("\n" + "=" * 60)
        print("TRAINING + GRID SEARCH AGENT")
        print("=" * 60)

        for name, classifier in self.candidates.items():
            X_fit, y_fit = split["X_train"], split["y_train"]
            sample_cap = self.config["models"][name].get(
                "training_sample_rows"
            )
            if sample_cap and len(X_fit) > sample_cap:
                X_fit, _, y_fit, _ = train_test_split(
                    X_fit,
                    y_fit,
                    train_size=sample_cap,
                    random_state=self.config.get("random_state", 42),
                    stratify=y_fit,
                )
            pipeline = Pipeline(
                [
                    ("preprocessor", self.preprocessor),
                    ("classifier", classifier),
                ]
            )
            raw_grid = self.parameter_grids.get(name, {})
            grid = {
                (
                    key
                    if key.startswith("classifier__")
                    else f"classifier__{key}"
                ): value
                for key, value in raw_grid.items()
            }
            started = perf_counter()
            try:
                search = GridSearchCV(
                    estimator=pipeline,
                    param_grid=grid or [{}],
                    scoring=scorers,
                    cv=cross_validation,
                    n_jobs=n_jobs,
                    refit=selection_metric,
                    return_train_score=True,
                    error_score="raise",
                )
                search.fit(X_fit, y_fit)
                best_pipeline = search.best_estimator_
                train_scores = best_pipeline.predict_proba(
                    split["X_train"]
                )[:, 1]
                test_scores = best_pipeline.predict_proba(
                    split["X_test"]
                )[:, 1]
            except Exception as exc:
                error = {
                    "model_name": name,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                errors.append(error)
                logger.exception("Grid search failed for %s", name)
                print(f"{name:<20} FAILED: {error['error']}")
                continue

            elapsed = perf_counter() - started
            cv_results = search.cv_results_
            iterations = []
            inverse_metrics = {"log_loss", "brier_score"}
            for index in range(len(cv_results["params"])):
                validation_metrics = {}
                train_metrics = {}
                for metric in scorers:
                    validation_value = float(
                        cv_results[f"mean_test_{metric}"][index]
                    )
                    validation_std = float(
                        cv_results[f"std_test_{metric}"][index]
                    )
                    train_value = float(
                        cv_results[f"mean_train_{metric}"][index]
                    )
                    if metric in inverse_metrics:
                        validation_value *= -1
                        train_value *= -1
                    validation_metrics[metric] = validation_value
                    validation_metrics[f"{metric}_std"] = validation_std
                    train_metrics[metric] = train_value
                validation_metrics["gini"] = (
                    2 * validation_metrics["roc_auc"] - 1
                )
                train_metrics["gini"] = (
                    2 * train_metrics["roc_auc"] - 1
                )
                iterations.append({
                    "iteration": index + 1,
                    "rank": int(
                        cv_results[
                            f"rank_test_{selection_metric}"
                        ][index]
                    ),
                    "mean_validation_score": float(
                        cv_results[
                            f"mean_test_{selection_metric}"
                        ][index]
                    ),
                    "std_validation_score": float(
                        cv_results[
                            f"std_test_{selection_metric}"
                        ][index]
                    ),
                    "mean_train_score": float(
                        cv_results[
                            f"mean_train_{selection_metric}"
                        ][index]
                    ),
                    "validation_metrics": validation_metrics,
                    "train_metrics": train_metrics,
                    "parameters": {
                        key.removeprefix("classifier__"): value
                        for key, value in cv_results["params"][
                            index
                        ].items()
                    },
                })
            iterations.sort(key=lambda item: item["rank"])
            iteration_model_paths = {}
            if self.search_config.get("persist_all_iterations"):
                model_directory = (
                    self.iteration_artifacts_dir / name
                )
                model_directory.mkdir(parents=True, exist_ok=True)
                for iteration in iterations:
                    iteration_pipeline = clone(pipeline)
                    prefixed = {
                        f"classifier__{key}": value
                        for key, value in iteration["parameters"].items()
                    }
                    try:
                        iteration_pipeline.set_params(**prefixed)
                        iteration_pipeline.fit(X_fit, y_fit)
                        iteration_path = model_directory / (
                            f"iteration_{iteration['iteration']:03d}"
                            f"_rank_{iteration['rank']:03d}.pkl"
                        )
                        joblib.dump(iteration_pipeline, iteration_path)
                        iteration["model_path"] = str(iteration_path)
                        iteration_model_paths[
                            str(iteration["iteration"])
                        ] = str(iteration_path)
                    except Exception as exc:
                        iteration["refit_error"] = (
                            f"{type(exc).__name__}: {exc}"
                        )
            record = {
                "model_name": name,
                "pipeline": best_pipeline,
                "training_seconds": float(elapsed),
                "training_rows": int(len(X_fit)),
                "search_scoring": selection_metric,
                "cv_folds": folds,
                "iterations_tested": len(iterations),
                "search_iterations": iterations,
                "iteration_model_paths": iteration_model_paths,
                "best_cv_score": float(search.best_score_),
                "hyperparameters": {
                    key.removeprefix("classifier__"): value
                    for key, value in search.best_params_.items()
                },
                "train_predictions": train_scores,
                "test_predictions": test_scores,
                "train_roc_auc": float(
                    roc_auc_score(split["y_train"], train_scores)
                ),
                "test_roc_auc": float(
                    roc_auc_score(split["y_test"], test_scores)
                ),
            }
            records[name] = record
            print(
                f"{name:<20} ROC AUC: "
                f"{record['test_roc_auc']:.4f} | "
                f"{len(iterations)} iterations | {elapsed:.2f}s"
            )

        if not records:
            raise RuntimeError(f"Every model search failed: {errors}")
        output = {
            "records": records,
            "errors": errors,
            "split": split,
            "search_config": {
                "cv_folds": folds,
                "scoring": selection_metric,
                "n_jobs": n_jobs,
            },
        }
        logger.info("Grid search complete for %s models", len(records))
        return output
