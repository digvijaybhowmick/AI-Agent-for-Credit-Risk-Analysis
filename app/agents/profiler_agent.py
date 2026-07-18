import numpy as np

from app.core.logger import logger


class DatasetProfilerAgent:
    def __init__(self, df, target_column="TARGET"):
        self.df = df
        self.target_column = target_column

    def profile(self):
        logger.info("Profiling dataset")
        rows, columns = self.df.shape
        predictors = self.df.drop(
            columns=[self.target_column], errors="ignore"
        )
        numerical = predictors.select_dtypes(
            include=["number"]
        ).columns.tolist()
        categorical = predictors.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()
        missing_counts = self.df.isna().sum()
        missing_counts = missing_counts[missing_counts > 0].sort_values(
            ascending=False
        )

        numeric_frame = predictors[numerical]
        q1 = numeric_frame.quantile(0.25)
        q3 = numeric_frame.quantile(0.75)
        iqr = q3 - q1
        outlier_counts = (
            (numeric_frame.lt(q1 - 1.5 * iqr))
            | (numeric_frame.gt(q3 + 1.5 * iqr))
        ).sum()
        skewness = numeric_frame.skew().replace(
            [np.inf, -np.inf], np.nan
        )
        class_counts = (
            self.df[self.target_column].value_counts(dropna=False)
            if self.target_column in self.df
            else None
        )

        output = {
            "rows": int(rows),
            "columns": int(columns),
            "target": self.target_column,
            "problem_type": (
                "binary_classification"
                if class_counts is not None and len(class_counts) == 2
                else "unknown"
            ),
            "numerical_columns": numerical,
            "categorical_columns": categorical,
            "memory_usage_mb": float(
                self.df.memory_usage(deep=True).sum() / 1024**2
            ),
            "missing_columns": missing_counts.index.tolist(),
            "missing_summary": {
                key: int(value)
                for key, value in missing_counts.items()
            },
            "missing_rates": {
                key: float(value)
                for key, value in self.df.isna().mean().items()
                if value > 0
            },
            "duplicate_rows": int(self.df.duplicated().sum()),
            "outlier_counts": {
                key: int(value)
                for key, value in outlier_counts.items()
                if value > 0
            },
            "skewness": {
                key: float(value)
                for key, value in skewness.dropna().items()
            },
            "highly_skewed_columns": [
                key
                for key, value in skewness.dropna().items()
                if abs(value) >= 1
            ],
            "class_balance": (
                {
                    str(key): {
                        "count": int(value),
                        "rate": float(value / rows),
                    }
                    for key, value in class_counts.items()
                }
                if class_counts is not None
                else {}
            ),
        }
        self.display(output)
        logger.info("Dataset profiling complete")
        return output

    @staticmethod
    def display(profile):
        print("\n" + "=" * 60)
        print("DATASET PROFILER AGENT")
        print("=" * 60)
        print(f"Rows                 : {profile['rows']:,}")
        print(f"Columns              : {profile['columns']}")
        print(f"Target               : {profile['target']}")
        print(
            f"Numerical Features   : "
            f"{len(profile['numerical_columns'])}"
        )
        print(
            f"Categorical Features : "
            f"{len(profile['categorical_columns'])}"
        )
        print(f"Memory Usage         : {profile['memory_usage_mb']:.2f} MB")
        print(
            f"Columns with Missing : {len(profile['missing_columns'])}"
        )
        print(f"Duplicate Rows       : {profile['duplicate_rows']}")
        print(
            f"Features with Outliers: {len(profile['outlier_counts'])}"
        )
        print(
            f"Highly Skewed        : "
            f"{len(profile['highly_skewed_columns'])}"
        )
        print(f"Class Balance        : {profile['class_balance']}")
        print("=" * 60)
