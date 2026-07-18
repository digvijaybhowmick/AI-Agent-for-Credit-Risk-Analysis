from app.core.logger import logger
from app.utils.evaluation import (
    characteristic_stability_index,
    evaluate_binary_classifier,
)


class GovernanceAgent:
    def __init__(self, evaluation_config, plots_dir):
        self.config = evaluation_config
        self.plots_dir = plots_dir

    def validate(self, model_name, record, split):
        evaluation = evaluate_binary_classifier(
            split["y_test"],
            record["test_predictions"],
            self.config.get("threshold", 0.5),
            self.plots_dir,
            train_scores=record["train_predictions"],
        )
        metrics = evaluation["metrics"]
        csi = characteristic_stability_index(
            split["X_train"], split["X_test"]
        )
        metrics["csi_maximum"] = csi["maximum"]
        metrics["csi_mean"] = csi["mean"]

        approval = self.config["approval"]
        gap = record["train_roc_auc"] - record["test_roc_auc"]
        checks = {
            "minimum_roc_auc": (
                metrics["roc_auc"] >= approval["minimum_roc_auc"]
            ),
            "maximum_train_test_gap": (
                gap <= approval["maximum_auc_gap"]
            ),
            "maximum_psi": metrics["psi"] <= approval["maximum_psi"],
            "maximum_csi": (
                metrics["csi_maximum"] <= approval["maximum_csi"]
            ),
        }
        output = {
            "model": model_name,
            "status": "APPROVED" if all(checks.values()) else "REVIEW",
            "checks": checks,
            "metrics": metrics,
            "confusion_matrix": {
                key: metrics[key] for key in ("tp", "tn", "fp", "fn")
            },
            "stability": {
                "psi": metrics["psi"],
                "csi": csi,
            },
            "train_test_auc_gap": float(gap),
            "plots": [
                "roc_curve.png",
                "pr_curve.png",
                "lift_curve.png",
                "gain_curve.png",
                "ks_curve.png",
                "calibration_curve.png",
                "confusion_matrix.png",
            ],
        }
        logger.info("Governance output: %s", output)
        return output
