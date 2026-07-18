from pathlib import Path

from app.agents.feature_engineering_agent import FeatureEngineeringAgent
from app.agents.monitoring_agent import MonitoringAgent
from app.utils.evaluation import evaluate_binary_classifier


class VintageValidationAgent:
    def __init__(self, plots_dir, threshold=0.5, drift_threshold=0.25):
        self.plots_dir = Path(plots_dir)
        self.threshold = threshold
        self.drift_threshold = drift_threshold

    def validate(
        self,
        label,
        frame,
        pipeline,
        feature_output,
        expected_features,
        target_column,
        target_mapping,
        monitoring_baseline,
    ):
        if frame is None:
            return {"label": label, "status": "NOT_PROVIDED"}
        try:
            transformed = FeatureEngineeringAgent.apply_to_new_data(
                frame, feature_output, target_column
            )
            missing = [
                column
                for column in expected_features
                if column not in transformed
            ]
            if missing:
                raise ValueError(
                    f"Vintage is missing model variables: {missing}"
                )
            X = transformed[expected_features]
            scores = pipeline.predict_proba(X)[:, 1]
            drift = MonitoringAgent(
                self.plots_dir.parent,
                drift_threshold=self.drift_threshold,
            ).monitor(monitoring_baseline, transformed, scores)
            output = {
                "label": label,
                "status": "COMPLETE",
                "rows": len(frame),
                "drift": drift,
            }
            if target_column in frame:
                y = frame[target_column].astype(str).map(target_mapping)
                if y.isna().any():
                    raise ValueError(
                        "Vintage target labels differ from development data"
                    )
                evaluation = evaluate_binary_classifier(
                    y,
                    scores,
                    self.threshold,
                    self.plots_dir / label.lower(),
                    train_scores=monitoring_baseline[
                        "score_distribution"
                    ],
                )
                output["metrics"] = evaluation["metrics"]
            return output
        except Exception as exc:
            return {
                "label": label,
                "status": "FAILED",
                "error": f"{type(exc).__name__}: {exc}",
            }
