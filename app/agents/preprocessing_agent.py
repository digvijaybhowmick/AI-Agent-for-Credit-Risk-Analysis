from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.core.logger import logger
from app.utils.text import TextTfidfTransformer


class PreprocessingAgent:
    def __init__(self, feature_output, target_column="TARGET"):
        self.feature_output = feature_output
        self.target_column = target_column

    def preprocess(self):
        frame = self.feature_output["data"]
        decisions = self.feature_output["decisions"]
        if self.target_column not in frame:
            raise ValueError(
                f"Target column '{self.target_column}' is missing"
            )
        X = frame.drop(columns=[self.target_column])
        text_columns = [
            column
            for column in decisions.get("text_columns", [])
            if column in X
        ]
        raw_target = frame[self.target_column]
        classes = list(raw_target.dropna().unique())
        if len(classes) != 2:
            raise ValueError(
                "The target must contain exactly two non-null classes"
            )
        try:
            classes = sorted(classes)
        except TypeError:
            classes = sorted(classes, key=str)
        if set(classes) == {0, 1}:
            target_mapping = {0: 0, 1: 1}
        else:
            counts = raw_target.value_counts()
            positive = (
                counts.idxmin()
                if counts.iloc[0] != counts.iloc[-1]
                else classes[-1]
            )
            negative = next(
                value for value in classes if value != positive
            )
            target_mapping = {negative: 0, positive: 1}
        y = raw_target.map(target_mapping)
        if y.isna().any():
            raise ValueError("The target column contains missing values")
        numerical = X.select_dtypes(include=["number"]).columns.tolist()
        categorical = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()
        categorical = [
            column for column in categorical if column not in text_columns
        ]

        numeric_steps = [
            (
                "imputer",
                SimpleImputer(
                    strategy=decisions.get(
                        "numeric_imputation", "median"
                    )
                ),
            )
        ]
        if decisions.get("scaling"):
            numeric_steps.append(("scaler", StandardScaler()))
        categorical_steps = [
            (
                "imputer",
                SimpleImputer(
                    strategy=decisions.get(
                        "categorical_imputation", "most_frequent"
                    )
                ),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
        transformers = [
                ("num", Pipeline(numeric_steps), numerical),
                ("cat", Pipeline(categorical_steps), categorical),
        ]
        text_settings = decisions.get("text_settings", {})
        for column in text_columns:
            transformers.append(
                (
                    f"text_{column}",
                    TextTfidfTransformer(**text_settings),
                    [column],
                )
            )
        preprocessor = ColumnTransformer(transformers)
        output = {
            "X": X,
            "y": y,
            "preprocessor": preprocessor,
            "numerical_columns": numerical,
            "categorical_columns": categorical,
            "text_columns": text_columns,
            "decisions": decisions,
            "target_mapping": {
                str(key): value
                for key, value in target_mapping.items()
            },
        }
        logger.info(
            "Preprocessing output created: %s numeric, %s categorical",
            len(numerical),
            len(categorical),
        )
        return output
