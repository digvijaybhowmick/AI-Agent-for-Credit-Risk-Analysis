import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-credit-risk")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/credit-risk-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance

from app.core.logger import logger


class ExplainabilityAgent:
    def __init__(self, plots_dir, sample_size=300):
        self.plots_dir = Path(plots_dir)
        self.sample_size = sample_size

    def explain(self, pipeline, X, y=None):
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]
        names = np.asarray(preprocessor.get_feature_names_out())
        importance_names = names
        importance = self._importance(classifier)
        output = {
            "top_features": [],
            "plots": {},
            "status": "PARTIAL",
            "reason": None,
        }
        if importance is None and y is not None:
            try:
                sample = X.sample(min(2000, len(X)), random_state=42)
                sample_target = y.loc[sample.index]
                permutation = permutation_importance(
                    pipeline,
                    sample,
                    sample_target,
                    scoring="roc_auc",
                    n_repeats=3,
                    random_state=42,
                    n_jobs=1,
                )
                importance = permutation.importances_mean
                importance_names = np.asarray(sample.columns, dtype=str)
            except Exception as exc:
                logger.warning("Permutation importance skipped: %s", exc)
        if importance is not None:
            indices = np.argsort(importance)[-20:]
            output["top_features"] = [
                {
                    "feature": str(importance_names[index]),
                    "importance": float(importance[index]),
                }
                for index in indices[::-1]
            ]
            output["plots"]["feature_importance"] = str(
                self._feature_importance_plot(
                    importance_names, importance, indices
                )
            )

        try:
            import shap
        except ImportError:
            output["reason"] = "SHAP dependency is not installed"
            return output

        try:
            sample = X.sample(
                min(self.sample_size, len(X)), random_state=42
            )
            transformed = preprocessor.transform(sample)
            if hasattr(transformed, "toarray"):
                transformed = transformed.toarray()
            if hasattr(classifier, "feature_importances_"):
                explainer = shap.TreeExplainer(classifier)
                values = explainer(transformed)
                values.feature_names = list(names)
            elif hasattr(classifier, "coef_"):
                explainer = shap.Explainer(
                    classifier, transformed, feature_names=names
                )
                values = explainer(transformed)
            else:
                background = transformed[: min(50, len(transformed))]
                explained = transformed[: min(25, len(transformed))]
                explainer = shap.Explainer(
                    classifier.predict_proba,
                    background,
                    feature_names=names,
                    algorithm="permutation",
                )
                values = explainer(
                    explained,
                    max_evals=2 * transformed.shape[1] + 1,
                )
            if values.values.ndim == 3:
                values = values[:, :, 1]

            shap.plots.beeswarm(values, max_display=20, show=False)
            summary = self.plots_dir / "shap_summary.png"
            plt.tight_layout()
            plt.savefig(summary, dpi=140, bbox_inches="tight")
            plt.close()
            output["plots"]["shap_summary"] = str(summary)

            shap_strength = np.abs(values.values).mean(axis=0)
            top_feature = str(names[int(np.argmax(shap_strength))])
            shap.plots.scatter(
                values[:, top_feature],
                color=values,
                show=False,
            )
            dependence = self.plots_dir / "shap_dependence.png"
            plt.tight_layout()
            plt.savefig(dependence, dpi=140, bbox_inches="tight")
            plt.close()
            output["plots"]["shap_dependence"] = str(dependence)

            shap.plots.waterfall(values[0], max_display=15, show=False)
            waterfall = self.plots_dir / "shap_waterfall.png"
            plt.tight_layout()
            plt.savefig(waterfall, dpi=140, bbox_inches="tight")
            plt.close()
            output["plots"]["shap_waterfall"] = str(waterfall)
            output["local_explanation"] = {
                "row_index": str(sample.index[0]),
                "predicted_probability": float(
                    pipeline.predict_proba(sample.iloc[[0]])[0, 1]
                ),
            }
            output["status"] = "COMPLETE"
        except Exception as exc:
            output["reason"] = str(exc)
            logger.warning("SHAP explanation partial: %s", exc)
            plt.close("all")
        return output

    @staticmethod
    def _importance(classifier):
        if hasattr(classifier, "coef_"):
            return np.abs(classifier.coef_[0])
        if hasattr(classifier, "feature_importances_"):
            return classifier.feature_importances_
        return None

    def _feature_importance_plot(self, names, importance, indices):
        fig, axis = plt.subplots(figsize=(9, 7))
        axis.barh(names[indices], importance[indices])
        axis.set(
            title="Top Model Feature Importance",
            xlabel="Absolute importance",
        )
        fig.tight_layout()
        path = self.plots_dir / "feature_importance.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        return path
