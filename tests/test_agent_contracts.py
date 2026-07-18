import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from app.agents.explainability_agent import ExplainabilityAgent
from app.agents.monitoring_agent import MonitoringAgent
from app.agents.report_agent import ReportAgent
from app.agents.vintage_validation_agent import VintageValidationAgent
from app.core.config import load_app_config, load_yaml
from app.core.logger import configure_logging


class ExplainabilityAgentTests(unittest.TestCase):
    def test_extracts_linear_and_tree_importance(self):
        linear = type("Linear", (), {"coef_": np.array([[-2.0, 1.0]])})()
        tree = type(
            "Tree",
            (),
            {"feature_importances_": np.array([0.25, 0.75])},
        )()

        np.testing.assert_array_equal(
            ExplainabilityAgent._importance(linear),
            np.array([2.0, 1.0]),
        )
        np.testing.assert_array_equal(
            ExplainabilityAgent._importance(tree),
            np.array([0.25, 0.75]),
        )


class MonitoringAgentTests(unittest.TestCase):
    def test_creates_baseline_and_flags_large_drift(self):
        frame = pd.DataFrame(
            {
                "TARGET": [0, 1] * 50,
                "income": np.arange(100, dtype=float),
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            agent = MonitoringAgent(directory, drift_threshold=0.1)
            result = agent.create_baseline(
                frame,
                np.linspace(0.05, 0.95, 100),
                "TARGET",
            )
            monitoring = agent.monitor(
                result["baseline"],
                pd.DataFrame({"income": np.arange(1000, 1100)}),
                np.linspace(0.80, 0.99, 100),
            )

            self.assertTrue(Path(result["path"]).is_file())
            self.assertTrue(monitoring["drift_detected"])
            self.assertEqual(monitoring["recommendation"], "RETRAIN_MODEL")


class VintageValidationAgentTests(unittest.TestCase):
    def test_returns_explicit_status_when_vintage_is_optional(self):
        result = VintageValidationAgent("/tmp").validate(
            "OTV1",
            None,
            pipeline=None,
            feature_output={},
            expected_features=[],
            target_column="TARGET",
            target_mapping={},
            monitoring_baseline={},
        )

        self.assertEqual(result, {"label": "OTV1", "status": "NOT_PROVIDED"})


class ReportAgentTests(unittest.TestCase):
    def test_generates_standalone_html_report(self):
        context = {
            "profile": {
                "rows": 100,
                "columns": 3,
                "target": "TARGET",
                "memory_usage_mb": 0.1,
                "missing_columns": [],
                "duplicate_rows": 0,
                "class_balance": {"0": {"rate": 0.8}, "1": {"rate": 0.2}},
            },
            "strategy": {"reasoning": ["Binary classification."]},
            "feature_engineering": {
                "decisions": {"scaling": True},
                "dropped_columns": [],
            },
            "training": {
                "records": {
                    "logistic_regression": {
                        "training_rows": 80,
                        "training_seconds": 0.1,
                        "best_cv_score": 0.75,
                        "iterations_tested": 1,
                        "train_roc_auc": 0.78,
                        "test_roc_auc": 0.76,
                        "hyperparameters": {"C": 1.0},
                        "search_iterations": [
                            {
                                "iteration": 1,
                                "rank": 1,
                                "parameters": {"C": 1.0},
                                "validation_metrics": {"roc_auc": 0.75},
                            }
                        ],
                    }
                }
            },
            "governance": {
                "status": "APPROVED",
                "metrics": {"roc_auc": 0.76},
                "plots": [],
            },
            "explainability": {
                "status": "PARTIAL",
                "top_features": [{"feature": "income", "importance": 0.5}],
                "plots": {},
            },
            "vintage_validation": {},
            "winner": "logistic_regression",
            "deployment_recommendation": "DEPLOY",
        }
        with tempfile.TemporaryDirectory() as directory:
            output = ReportAgent(directory).generate(context)
            report = Path(output["path"]).read_text(encoding="utf-8")

        self.assertIn("Autonomous Credit Risk Modeling Framework", report)
        self.assertIn("logistic_regression", report)
        self.assertIn("Executive Summary", output["sections"])


class ConfigurationTests(unittest.TestCase):
    def test_configuration_files_have_required_sections(self):
        app_config = load_app_config("test")
        model_config = load_yaml("config/model_rules.yaml")
        evaluation = load_yaml("config/evaluation.yaml")

        self.assertIn("logging", app_config)
        self.assertIn("models", model_config)
        self.assertIn("approval", evaluation)

    def test_logging_configuration_is_idempotent(self):
        logger = configure_logging()
        handler_count = len(logger.handlers)

        self.assertIs(configure_logging(), logger)
        self.assertEqual(len(logger.handlers), handler_count)


if __name__ == "__main__":
    unittest.main()
