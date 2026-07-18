import ctypes
import importlib
import platform
from pathlib import Path

from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
    GradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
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

    @staticmethod
    def _prepare_native_runtime():
        """Preload an available macOS OpenMP runtime for native boosters."""
        if platform.system() != "Darwin":
            return
        candidates = [
            Path("/opt/homebrew/opt/libomp/lib/libomp.dylib"),
            Path("/usr/local/opt/libomp/lib/libomp.dylib"),
            Path("/opt/anaconda3/lib/libomp.dylib"),
        ]
        for library in candidates:
            if library.is_file():
                ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
                return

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
        if name == "decision_tree":
            return DecisionTreeClassifier(**params)
        if name == "gradient_boosting":
            return GradientBoostingClassifier(**params)
        if name in {"neural_network", "deep_neural_network"}:
            return MLPClassifier(**params)
        if name == "sgd_text_classifier":
            return SGDClassifier(**params)
        if name in {"linear_svm", "rbf_svm"}:
            return SVC(**params)
        if name == "knn":
            params.pop("random_state", None)
            return KNeighborsClassifier(**params)
        if name in self.EXTERNAL:
            self._prepare_native_runtime()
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

    def build(self, selected_models=None, custom_grids=None):
        candidates, unavailable = {}, []
        items = (
            [
                {
                    "name": name,
                    "category": self.config["models"][name].get(
                        "category", "standalone"
                    ),
                }
                for name in selected_models
                if name in self.config["models"]
            ]
            if selected_models
            else self.strategy["recommended_models"]
        )
        for item in items:
            name = item["name"]
            try:
                if item["category"] == "ensemble":
                    candidates[name] = self._ensemble(name)
                else:
                    candidates[name] = self._standalone(name)
            except Exception as exc:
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
        grids = {
            name: (
                custom_grids[name]
                if custom_grids and name in custom_grids
                else self.config["models"][name].get("grid", {})
            )
            for name in candidates
        }
        output = {
            "models": candidates,
            "parameter_grids": grids,
            "unavailable": unavailable,
        }
        logger.info("Candidate output: %s", list(candidates))
        return output
