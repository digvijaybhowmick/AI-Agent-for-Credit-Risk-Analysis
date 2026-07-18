from time import perf_counter

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.core.logger import logger


class TrainingAgent:
    def __init__(self, preprocessor, candidate_output, config):
        self.preprocessor = preprocessor
        self.candidates = candidate_output["models"]
        self.config = config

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
        records = {}
        errors = []
        print("\n" + "=" * 60)
        print("TRAINING AGENT")
        print("=" * 60)
        for name, classifier in self.candidates.items():
            X_fit = split["X_train"]
            y_fit = split["y_train"]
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
            started = perf_counter()
            try:
                pipeline.fit(X_fit, y_fit)
                train_scores = pipeline.predict_proba(
                    split["X_train"]
                )[:, 1]
                test_scores = pipeline.predict_proba(
                    split["X_test"]
                )[:, 1]
            except Exception as exc:
                error = {
                    "model_name": name,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                errors.append(error)
                logger.exception("Training failed for %s", name)
                print(f"{name:<12} FAILED: {error['error']}")
                continue
            elapsed = perf_counter() - started
            record = {
                "model_name": name,
                "pipeline": pipeline,
                "training_seconds": float(elapsed),
                "training_rows": int(len(X_fit)),
                "hyperparameters": classifier.get_params(deep=False),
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
                f"{name:<12} ROC AUC: {record['test_roc_auc']:.4f} "
                f"| {elapsed:.2f}s"
            )
        if not records:
            raise RuntimeError(f"Every candidate failed: {errors}")
        output = {"records": records, "errors": errors, "split": split}
        logger.info("Training complete for %s models", len(records))
        return output
