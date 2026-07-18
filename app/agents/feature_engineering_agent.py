import numpy as np

from app.core.logger import logger


class FeatureEngineeringAgent:
    def __init__(
        self,
        df,
        strategy,
        target_column="TARGET",
        id_columns=None,
    ):
        self.df = df
        self.strategy = strategy
        self.target_column = target_column
        self.id_columns = id_columns or []

    def transform(self):
        decisions = self.strategy["feature_engineering_decisions"]
        predictors = self.df.drop(
            columns=[self.target_column], errors="ignore"
        )
        identifiers = [
            column for column in self.id_columns if column in predictors
        ]
        constants = [
            column
            for column in predictors.columns
            if predictors[column].nunique(dropna=False) <= 1
        ]

        numeric = predictors.drop(
            columns=identifiers + constants, errors="ignore"
        ).select_dtypes(include=["number"])
        correlation = numeric.corr().abs()
        upper = correlation.where(
            np.triu(np.ones(correlation.shape), k=1).astype(bool)
        )
        threshold = decisions["correlation_threshold"]
        correlated = [
            column
            for column in upper.columns
            if (upper[column] > threshold).any()
        ]
        dropped = list(
            dict.fromkeys(identifiers + constants + correlated)
        )
        transformed = self.df.drop(columns=dropped, errors="ignore").copy()

        log_columns = [
            column
            for column in self.strategy.get("highly_skewed_columns", [])
            if column in transformed and column != self.target_column
        ]
        for column in log_columns:
            values = transformed[column]
            transformed[column] = np.sign(values) * np.log1p(
                np.abs(values)
            )

        output = {
            "data": transformed,
            "decisions": decisions,
            "dropped_columns": dropped,
            "constant_columns": constants,
            "correlated_columns": correlated,
            "log_transformed_columns": log_columns,
            "output_feature_count": transformed.shape[1] - 1,
        }
        self.display(output)
        logger.info(
            "Feature engineering output: dropped=%s log=%s",
            dropped,
            log_columns,
        )
        return output

    @staticmethod
    def display(output):
        print("\n" + "=" * 60)
        print("FEATURE ENGINEERING AGENT")
        print("=" * 60)
        decisions = output["decisions"]
        print(f"Numeric imputation  : {decisions['numeric_imputation']}")
        print(
            f"Category imputation : "
            f"{decisions['categorical_imputation']}"
        )
        print(f"Encoding            : {decisions['categorical_encoding']}")
        print(f"Scaling             : {decisions['scaling']}")
        print(f"Removed columns     : {len(output['dropped_columns'])}")
        print(
            f"Log transformations : "
            f"{len(output['log_transformed_columns'])}"
        )
        print("=" * 60)

    @staticmethod
    def apply_to_new_data(frame, feature_output, target_column):
        transformed = frame.drop(
            columns=feature_output["dropped_columns"], errors="ignore"
        ).copy()
        for column in feature_output["log_transformed_columns"]:
            if column in transformed:
                values = transformed[column]
                transformed[column] = np.sign(values) * np.log1p(
                    np.abs(values)
                )
        return transformed
