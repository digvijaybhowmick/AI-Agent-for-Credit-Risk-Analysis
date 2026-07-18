from app.core.logger import logger


class StrategyAgent:
    def __init__(self, profile, model_config, evaluation_config):
        self.profile = profile
        self.model_config = model_config
        self.evaluation_config = evaluation_config

    def generate(self):
        rows = self.profile["rows"]
        missing_rate = max(
            self.profile["missing_rates"].values(), default=0
        )
        has_categories = bool(self.profile["categorical_columns"])
        imbalance = min(
            (
                item["rate"]
                for item in self.profile.get(
                    "class_balance", {}
                ).values()
            ),
            default=0.5,
        )
        reasons = [
            f"Problem type is {self.profile['problem_type']}.",
            f"Dataset has {rows:,} observations and "
            f"{self.profile['columns']} columns.",
        ]
        if missing_rate >= 0.3:
            reasons.append(
                "Missingness is high; robust imputation and tree models "
                "are preferred."
            )
        if has_categories:
            reasons.append(
                "Categorical variables are present; encoding is required."
            )
        if imbalance < 0.1:
            reasons.append(
                "The target is imbalanced; balanced metrics, probability "
                "metrics, KS, and business metrics are required."
            )

        recommended, rejected = [], []
        for name, rule in self.model_config["models"].items():
            eligible = rule.get("enabled", True)
            reason = None
            if rows < rule.get("min_rows", 0):
                eligible = False
                reason = "Dataset is smaller than the configured minimum."
            if rows > rule.get("max_rows", float("inf")):
                eligible = False
                reason = "Dataset exceeds the configured runtime limit."
            item = {
                "name": name,
                "category": rule.get("category", "standalone"),
                "reasons": (
                    rule.get("reasons", [])
                    if eligible
                    else [reason or "Disabled by knowledge-base rule."]
                ),
                "training_sample_rows": rule.get(
                    "training_sample_rows"
                ),
            }
            (recommended if eligible else rejected).append(item)

        for name, rule in self.model_config.get(
            "rejected_models", {}
        ).items():
            rejected.append(
                {
                    "name": name,
                    "category": "rejected",
                    "reasons": rule.get("reasons", []),
                }
            )

        decisions = {
            "numeric_imputation": "median",
            "categorical_imputation": "most_frequent",
            "categorical_encoding": "one_hot",
            "scaling": True,
            "log_transform": bool(
                self.profile["highly_skewed_columns"]
            ),
            "remove_constants": True,
            "correlation_threshold": self.model_config.get(
                "correlation_threshold", 0.95
            ),
            "target_encoding": "considered_but_rejected_to_avoid_leakage",
            "woe_encoding": "not_required_for_nonlinear_models",
        }
        output = {
            "problem_type": self.profile["problem_type"],
            "dataset_size": (
                "large" if rows >= 100_000 else "small_or_medium"
            ),
            "reasoning": reasons,
            "recommended_models": recommended,
            "rejected_models": rejected,
            "feature_engineering_decisions": decisions,
            "highly_skewed_columns": self.profile[
                "highly_skewed_columns"
            ],
            "selection_metric": self.evaluation_config[
                "selection_metric"
            ],
        }
        logger.info("Strategy generated: %s", output)
        return output

    @staticmethod
    def display(strategy):
        print("\n" + "=" * 60)
        print("STRATEGY AGENT — REASONING")
        print("=" * 60)
        for reason in strategy["reasoning"]:
            print(f"• {reason}")
        print("\nDecision — training:")
        for model in strategy["recommended_models"]:
            cap = (
                f" Training cap: {model['training_sample_rows']:,} rows."
                if model.get("training_sample_rows")
                else ""
            )
            print(
                f"✓ {model['name']} [{model['category']}]: "
                f"{' '.join(model['reasons'])}{cap}"
            )
        print("\nRejected:")
        for model in strategy["rejected_models"]:
            print(f"✗ {model['name']}: {' '.join(model['reasons'])}")
        print("=" * 60)
