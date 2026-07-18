import importlib

from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from app.core.logger import logger


class CandidateModelAgent:
    EXTERNAL = {
        "xgboost": ("xgboost", "XGBClassifier"),
        "lightgbm": ("lightgbm", "LGBMClassifier"),
        "catboost": ("catboost", "CatBoostClassifier"),
    }

    def __init__(self, config, strategy):
        self.config = config
        self.strategy = strategy
        self.random_state = config.get("random_state", 42)

    def _standalone(self, name):
        rule = self.config["models"][name]
        params = dict(rule.get("hyperparameters", {}))
        params.setdefault("random_state", self.random_state)
        if name == "logistic_regression":
            return LogisticRegression(**params)
        if name == "random_forest":
            return RandomForestClassifier(n_jobs=-1, **params)
        if name == "extra_trees":
            return ExtraTreesClassifier(n_jobs=-1, **params)
        if name in self.EXTERNAL:
            module_name, class_name = self.EXTERNAL[name]
            module = importlib.import_module(module_name)
            model_class = getattr(module, class_name)
            if name == "catboost":
                params.setdefault("thread_count", -1)
            else:
                params.setdefault("n_jobs", -1)
            return model_class(**params)
        raise KeyError(name)

    def _ensemble(self, name):
        params = dict(
            self.config["models"][name].get("hyperparameters", {})
        )
        if name == "bagging":
            return BaggingClassifier(
                estimator=DecisionTreeClassifier(
                    max_depth=8,
                    class_weight="balanced",
                    random_state=self.random_state,
                ),
                random_state=self.random_state,
                n_jobs=1,
                **params,
            )
        if name == "adaboost":
            return AdaBoostClassifier(
                random_state=self.random_state, **params
            )
        estimators = [
            ("lr", self._standalone("logistic_regression")),
            ("rf", self._standalone("random_forest")),
            ("xgb", self._standalone("xgboost")),
        ]
        if name == "soft_voting":
            return VotingClassifier(
                estimators=estimators,
                voting="soft",
                n_jobs=1,
            )
        if name == "stacking":
            return StackingClassifier(
                estimators=estimators,
                final_estimator=LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=self.random_state,
                ),
                stack_method="predict_proba",
                n_jobs=1,
                **params,
            )
        raise KeyError(name)

    def build(self):
        candidates, unavailable = {}, []
        for item in self.strategy["recommended_models"]:
            name = item["name"]
            try:
                if item["category"] == "ensemble":
                    candidates[name] = self._ensemble(name)
                else:
                    candidates[name] = self._standalone(name)
            except (ImportError, AttributeError, KeyError) as exc:
                unavailable.append(
                    {
                        "name": name,
                        "reason": f"Model dependency unavailable: {exc}",
                    }
                )
        if not candidates:
            raise RuntimeError(
                "No candidate models are available. Install requirements."
            )
        output = {"models": candidates, "unavailable": unavailable}
        logger.info("Candidate output: %s", list(candidates))
        return output
