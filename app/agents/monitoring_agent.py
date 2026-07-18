import json
from datetime import datetime, timezone
from pathlib import Path

from app.utils.evaluation import population_stability_index


class MonitoringAgent:
    def __init__(self, outputs_dir, drift_threshold=0.25):
        self.outputs_dir = Path(outputs_dir)
        self.drift_threshold = drift_threshold

    def create_baseline(
        self,
        frame,
        model_scores,
        target_column,
        target_values=None,
    ):
        numeric = frame.select_dtypes(include=["number"])
        baseline = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "row_count": len(frame),
            "target_rate": float(
                target_values.mean()
                if target_values is not None
                else frame[target_column].mean()
            ),
            "score_distribution": [
                float(value) for value in model_scores
            ],
            "numeric_distributions": {
                column: [
                    float(value)
                    for value in numeric[column].dropna().sample(
                        min(5000, numeric[column].notna().sum()),
                        random_state=42,
                    )
                ]
                for column in numeric.columns
                if column != target_column
            },
            "missing_rates": {
                key: float(value)
                for key, value in frame.isna().mean().items()
            },
        }
        path = self.outputs_dir / "monitoring_baseline.json"
        path.write_text(
            json.dumps(baseline, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return {"baseline": baseline, "path": str(path)}

    def monitor(self, baseline, new_frame, new_scores):
        score_psi = population_stability_index(
            baseline["score_distribution"], new_scores
        )
        feature_psi = {}
        for column, expected in baseline[
            "numeric_distributions"
        ].items():
            if column in new_frame:
                feature_psi[column] = population_stability_index(
                    expected, new_frame[column]
                )
        drifted = [
            column
            for column, value in feature_psi.items()
            if value >= self.drift_threshold
        ]
        drift = score_psi >= self.drift_threshold or bool(drifted)
        return {
            "score_psi": score_psi,
            "feature_psi": feature_psi,
            "drift_detected": drift,
            "drifted_features": drifted,
            "recommendation": (
                "RETRAIN_MODEL" if drift else "CONTINUE_MONITORING"
            ),
        }
