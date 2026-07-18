import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from app.agents.candidate_model_agent import CandidateModelAgent
from app.agents.dataset_profiler_agent import DatasetProfilerAgent
from app.agents.feature_engineering_agent import FeatureEngineeringAgent
from app.agents.governance_agent import GovernanceAgent
from app.agents.preprocessing_agent import PreprocessingAgent
from app.agents.strategy_agent import StrategyAgent
from app.agents.training_agent import TrainingAgent
from app.data.dataset_manager import DatasetManager
from app.data.loader import DataLoader
from app.data.tabular_reader import read_tabular_data
from demo.generate_demo_data import create_demo_data


class DataLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_loads_and_limits_home_credit_csv(self):
        pd.DataFrame(
            {
                "TARGET": [0, 1, 0],
                "AMT_INCOME_TOTAL": [100.0, 200.0, 150.0],
            }
        ).to_csv(self.dataset_path / "application_train.csv", index=False)

        result = DataLoader(self.dataset_path).load_data(nrows=2)

        self.assertEqual(result.shape, (2, 2))
        self.assertIn("TARGET", result.columns)

    def test_missing_csv_has_actionable_error(self):
        with self.assertRaisesRegex(
            FileNotFoundError, "application_train.csv"
        ):
            DataLoader(self.dataset_path).load_data()

    def test_rejects_csv_without_target(self):
        pd.DataFrame({"feature": [1]}).to_csv(
            self.dataset_path / "application_train.csv", index=False
        )

        with self.assertRaisesRegex(ValueError, "TARGET"):
            DataLoader(self.dataset_path).load_data()

    def test_supports_custom_filename_and_target(self):
        pd.DataFrame(
            {"Class": [0, 1], "Amount": [10.0, 500.0]}
        ).to_csv(self.dataset_path / "creditcard.csv", index=False)

        result = DataLoader(
            self.dataset_path,
            filename="creditcard.csv",
            target_column="Class",
        ).load_data()

        self.assertEqual(result.shape, (2, 2))
        self.assertIn("Class", result)

    def test_accepts_csv_file_directly(self):
        file_path = self.dataset_path / "uploaded.csv"
        pd.DataFrame(
            {"outcome": [0, 1], "feature": [1.0, 2.0]}
        ).to_csv(file_path, index=False)

        result = DataLoader(
            file_path, target_column="outcome"
        ).load_data()

        self.assertEqual(result.shape, (2, 2))

    def test_reads_common_uploaded_tabular_formats(self):
        frame = pd.DataFrame(
            {"target": [0, 1], "feature": [1.5, 2.5]}
        )
        files = {
            "data.tsv": lambda path: frame.to_csv(
                path, sep="\t", index=False
            ),
            "data.xlsx": lambda path: frame.to_excel(path, index=False),
            "data.parquet": lambda path: frame.to_parquet(
                path, index=False
            ),
            "data.json": lambda path: frame.to_json(
                path, orient="records"
            ),
            "data.jsonl": lambda path: frame.to_json(
                path, orient="records", lines=True
            ),
            "data.feather": lambda path: frame.to_feather(path),
        }
        for filename, writer in files.items():
            with self.subTest(filename=filename):
                path = self.dataset_path / filename
                writer(path)
                result = read_tabular_data(path)
                self.assertEqual(result.shape, (2, 2))

    def test_rejects_unsupported_upload_format(self):
        path = self.dataset_path / "data.xml"
        path.write_text("<data />", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Unsupported"):
            read_tabular_data(path)


class DatasetManagerTests(unittest.TestCase):
    def test_uses_expected_kaggle_dataset_handle(self):
        with tempfile.TemporaryDirectory() as directory:
            download = Mock(return_value=directory)
            fake_kagglehub = SimpleNamespace(dataset_download=download)
            with patch.dict(
                "sys.modules", {"kagglehub": fake_kagglehub}
            ):
                result = DatasetManager().download_home_credit()

        download.assert_called_once_with(
            "adarshpathak2004/home-credit-default-risk"
        )
        self.assertEqual(result, Path(directory))


class DemoTests(unittest.TestCase):
    def test_demo_generator_is_reproducible_and_model_ready(self):
        first = create_demo_data(rows=200, random_state=7)
        second = create_demo_data(rows=200, random_state=7)

        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first.shape, (200, 11))
        self.assertEqual(set(first["default_flag"].unique()), {0, 1})
        self.assertGreater(first["annual_income"].isna().sum(), 0)


class PreprocessingTests(unittest.TestCase):
    def test_preprocessor_handles_missing_numeric_and_categorical_values(self):
        frame = pd.DataFrame(
            {
                "TARGET": [0, 1, 0, 1],
                "income": [100.0, None, 150.0, 200.0],
                "contract": ["Cash", "Revolving", None, "Cash"],
            }
        )

        feature_output = {
            "data": frame,
            "decisions": {
                "numeric_imputation": "median",
                "categorical_imputation": "most_frequent",
                "scaling": True,
            },
        }
        output = PreprocessingAgent(feature_output).preprocess()
        transformed = output["preprocessor"].fit_transform(
            output["X"], output["y"]
        )

        self.assertEqual(len(output["y"]), 4)
        self.assertEqual(transformed.shape[0], 4)

    def test_preprocessor_encodes_string_binary_target(self):
        frame = pd.DataFrame(
            {
                "outcome": ["good", "bad", "good", "bad"],
                "income": [1.0, 2.0, 3.0, 4.0],
            }
        )
        feature_output = {
            "data": frame,
            "decisions": {
                "numeric_imputation": "median",
                "categorical_imputation": "most_frequent",
                "scaling": True,
            },
        }

        output = PreprocessingAgent(
            feature_output, target_column="outcome"
        ).preprocess()

        self.assertEqual(set(output["y"]), {0, 1})
        self.assertEqual(output["target_mapping"], {"bad": 0, "good": 1})

    def test_preprocessor_supports_nlp_text_columns(self):
        frame = pd.DataFrame(
            {
                "TARGET": [0, 1, 0, 1],
                "notes": [
                    "stable income",
                    "late payment",
                    "stable employment",
                    "payment default",
                ],
                "income": [1.0, 2.0, 3.0, 4.0],
            }
        )
        feature_output = {
            "data": frame,
            "decisions": {
                "numeric_imputation": "median",
                "categorical_imputation": "most_frequent",
                "scaling": True,
                "text_columns": ["notes"],
                "text_settings": {
                    "max_features": 20,
                    "ngram_range": [1, 2],
                    "min_df": 1,
                },
            },
        }
        output = PreprocessingAgent(feature_output).preprocess()
        transformed = output["preprocessor"].fit_transform(
            output["X"], output["y"]
        )

        self.assertEqual(output["text_columns"], ["notes"])
        self.assertGreater(transformed.shape[1], 2)


class LifecycleAgentTests(unittest.TestCase):
    def setUp(self):
        self.strategy = {
            "feature_engineering_decisions": {
                "numeric_imputation": "median",
                "categorical_imputation": "most_frequent",
                "categorical_encoding": "one_hot",
                "scaling": True,
                "log_transform": False,
                "remove_constants": True,
                "correlation_threshold": 0.95,
                "target_encoding": "rejected",
                "woe_encoding": "not_required",
            },
            "highly_skewed_columns": [],
        }

    def test_profiler_returns_structured_risk_profile(self):
        frame = pd.DataFrame(
            {
                "TARGET": [0, 1, 0, 1],
                "income": [1.0, 2.0, None, 100.0],
                "segment": ["A", "B", "A", "B"],
            }
        )
        profile = DatasetProfilerAgent(frame).profile()

        self.assertEqual(profile["problem_type"], "binary_classification")
        self.assertIn("memory_usage_mb", profile)
        self.assertIn("outlier_counts", profile)
        self.assertIn("class_balance", profile)

    def test_feature_engineering_drops_identifier_and_constant_feature(self):
        frame = pd.DataFrame(
            {
                "TARGET": [0, 1],
                "SK_ID_CURR": [1, 2],
                "constant": [7, 7],
                "useful": [10, 20],
            }
        )
        output = FeatureEngineeringAgent(
            frame,
            self.strategy,
            id_columns=["SK_ID_CURR"],
        ).transform()

        self.assertEqual(
            set(output["dropped_columns"]),
            {"SK_ID_CURR", "constant"},
        )
        self.assertEqual(
            list(output["data"].columns), ["TARGET", "useful"]
        )

    def test_strategy_returns_reasons_and_model_decisions(self):
        profile = {
            "rows": 307_511,
            "columns": 122,
            "problem_type": "binary_classification",
            "missing_rates": {"feature": 0.7},
            "categorical_columns": ["segment"],
            "highly_skewed_columns": ["income"],
        }
        config = {
            "correlation_threshold": 0.95,
            "models": {
                "xgboost": {
                    "enabled": True,
                    "reasons": ["Strong tabular model."],
                },
                "svm": {
                    "enabled": False,
                    "reasons": ["Too expensive."],
                },
            },
        }
        output = StrategyAgent(
            profile, config, {"selection_metric": "roc_auc"}
        ).generate()

        self.assertEqual(
            output["recommended_models"][0]["name"], "xgboost"
        )
        self.assertEqual(output["rejected_models"][0]["name"], "svm")
        self.assertTrue(output["reasoning"])

    def test_candidate_models_respect_enabled_rules(self):
        class FakeModel:
            def __init__(self, **parameters):
                self.parameters = parameters

        module = SimpleNamespace(XGBClassifier=FakeModel)
        config = {
            "random_state": 42,
            "models": {
                "xgboost": {
                    "enabled": True,
                    "category": "standalone",
                    "hyperparameters": {},
                },
            },
        }
        strategy = {
            "recommended_models": [
                {"name": "xgboost", "category": "standalone"}
            ]
        }
        with patch(
            "app.agents.candidate_model_agent.importlib.import_module",
            return_value=module,
        ):
            output = CandidateModelAgent(config, strategy).build()

        self.assertEqual(list(output["models"]), ["xgboost"])

    def test_governance_approves_model_that_passes_rules(self):
        config = {
            "threshold": 0.5,
            "approval": {
                "minimum_roc_auc": 0.65,
                "maximum_auc_gap": 0.15,
                "maximum_psi": 1.0,
                "maximum_csi": 1.0,
            },
        }
        record = {
            "train_roc_auc": 0.8,
            "test_roc_auc": 1.0,
            "train_predictions": [0.1, 0.8, 0.2, 0.9],
            "test_predictions": [0.1, 0.8, 0.2, 0.9],
        }
        split = {
            "X_train": pd.DataFrame({"feature": [1, 2, 3, 4]}),
            "X_test": pd.DataFrame({"feature": [1, 2, 3, 4]}),
            "y_test": pd.Series([0, 1, 0, 1]),
        }
        with tempfile.TemporaryDirectory() as directory:
            decision = GovernanceAgent(config, directory).validate(
                "candidate", record, split
            )

        self.assertEqual(decision["status"], "APPROVED")
        self.assertEqual(decision["confusion_matrix"]["tp"], 2)

    def test_training_agent_records_every_grid_search_iteration(self):
        from sklearn.linear_model import LogisticRegression

        frame = pd.DataFrame(
            {
                "TARGET": [0, 1] * 30,
                "feature": list(range(60)),
            }
        )
        feature_output = {
            "data": frame,
            "decisions": {
                "numeric_imputation": "median",
                "categorical_imputation": "most_frequent",
                "scaling": True,
            },
        }
        preprocessing = PreprocessingAgent(feature_output).preprocess()
        candidate_output = {
            "models": {
                "logistic_regression": LogisticRegression(max_iter=500)
            },
            "parameter_grids": {
                "logistic_regression": {"C": [0.1, 1.0]}
            },
        }
        config = {
            "test_size": 0.2,
            "random_state": 42,
            "models": {"logistic_regression": {}},
        }
        with tempfile.TemporaryDirectory() as directory:
            trainer = TrainingAgent(
                preprocessing["preprocessor"],
                candidate_output,
                config,
                search_config={
                    "cv_folds": 2,
                    "persist_all_iterations": True,
                },
                iteration_artifacts_dir=directory,
            )
            split = trainer.split(
                preprocessing["X"], preprocessing["y"]
            )
            output = trainer.train(split)
            record = output["records"]["logistic_regression"]
            saved_paths = list(
                record["iteration_model_paths"].values()
            )
            self.assertTrue(
                all(Path(path).is_file() for path in saved_paths)
            )

        self.assertEqual(record["iterations_tested"], 2)
        self.assertEqual(len(record["search_iterations"]), 2)
        self.assertEqual(len(saved_paths), 2)
        self.assertIn("C", record["hyperparameters"])
        validation_metrics = record["search_iterations"][0][
            "validation_metrics"
        ]
        required_metrics = {
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "sensitivity",
            "specificity",
            "f1",
            "roc_auc",
            "gini",
            "ks",
            "average_precision",
            "log_loss",
            "brier_score",
            "bad_rate",
            "approval_rate",
            "default_rate_approved",
            "capture_rate",
        }
        self.assertTrue(required_metrics.issubset(validation_metrics))


if __name__ == "__main__":
    unittest.main()
