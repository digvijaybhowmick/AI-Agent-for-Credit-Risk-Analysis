import pandas as pd
from app.core.logger import logger


class DatasetProfilerAgent:

    def __init__(self, df):
        self.df = df

    def profile(self):

        logger.info("Profiling Dataset...")

        rows, cols = self.df.shape

        numerical = self.df.select_dtypes(include=["number"]).columns.tolist()
        categorical = self.df.select_dtypes(include=["object"]).columns.tolist()

        missing = self.df.isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=False)

        duplicates = self.df.duplicated().sum()

        print("\n" + "=" * 60)
        print("AUTONOMOUS CREDIT RISK AGENT")
        print("=" * 60)

        print(f"Rows                 : {rows:,}")
        print(f"Columns              : {cols}")
        print(f"Numerical Columns    : {len(numerical)}")
        print(f"Categorical Columns  : {len(categorical)}")
        print(f"Duplicate Rows       : {duplicates}")
        print(f"Columns with Missing : {len(missing)}")

        print("\nTop Missing Columns\n")
        print(missing.head(10))

        print("\nDataset Profiling Complete\n")

        logger.info("Profiling Finished")

        # -------------------------------------
        # Return everything for the next agents
        # -------------------------------------
        return {
            "rows": rows,
            "columns": cols,
            "numerical_columns": numerical,
            "categorical_columns": categorical,
            "missing_columns": missing.index.tolist(),
            "missing_summary": missing.to_dict(),
            "duplicate_rows": duplicates,
        }