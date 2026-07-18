import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.generate_demo_data import create_demo_data
from main import run


if __name__ == "__main__":
    data = create_demo_data(1500, 42, 0.0)
    result = run(
        dataframe=data,
        filename="demo_credit_data.csv",
        target_column="default_flag",
        selected_features=[
            "age",
            "annual_income",
            "loan_amount",
            "credit_utilization",
            "late_payments",
            "employment_years",
            "home_ownership",
            "loan_purpose",
            "application_notes",
        ],
        selected_models=[
            "logistic_regression",
            "extra_trees",
            "sgd_text_classifier",
        ],
        hyperparameter_grids={
            "logistic_regression": {
                "C": [0.1, 1.0],
                "solver": ["lbfgs"],
            },
            "extra_trees": {
                "max_depth": [8, 12],
                "min_samples_leaf": [1, 5],
            },
            "sgd_text_classifier": {
                "alpha": [0.0001, 0.001],
                "penalty": ["l2"],
            },
        },
        search_config={
            "cv_folds": 3,
            "n_jobs": 1,
            "scoring": "roc_auc",
            "persist_all_iterations": True,
        },
        text_columns=["application_notes"],
        text_settings={
            "max_features": 500,
            "ngram_range": [1, 2],
            "min_df": 2,
        },
        otv1=create_demo_data(500, 43, -0.15),
        otv2=create_demo_data(500, 44, 0.35),
    )
    print("\nDemo completed successfully.")
    print(f"Winner: {result['winner']}")
    print(f"Model: {result['model_path']}")
    print(f"Report: {result['report']['path']}")
    print("Vintage validation:", result["vintage_validation"])
    print(
        "Saved iteration models:",
        {
            name: len(record["iteration_model_paths"])
            for name, record in result["training"]["records"].items()
        },
    )
