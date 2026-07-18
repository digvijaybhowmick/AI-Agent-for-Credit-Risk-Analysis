from app.core.logger import logger


class FeatureEngineeringAgent:

    def __init__(self, df):
        self.df = df

    def analyze(self):

        logger.info("Starting Feature Engineering Analysis")

        actions = []

        # Missing Values
        missing = self.df.isnull().sum()
        missing = missing[missing > 0]

        if len(missing) > 0:
            actions.append("Median imputation for numerical columns")
            actions.append("Mode imputation for categorical columns")

        # High Cardinality
        categorical = self.df.select_dtypes(include=["object"]).columns

        for col in categorical:
            if self.df[col].nunique() > 20:
                actions.append(
                    f"Target Encoding recommended for '{col}'"
                )

        # Constant Columns
        for col in self.df.columns:
            if self.df[col].nunique() <= 1:
                actions.append(
                    f"Drop constant column '{col}'"
                )

        print("\n" + "=" * 60)
        print("FEATURE ENGINEERING AGENT")
        print("=" * 60)

        for i, action in enumerate(actions, start=1):
            print(f"{i}. {action}")

        logger.info("Feature Engineering Analysis Complete")

        return actions