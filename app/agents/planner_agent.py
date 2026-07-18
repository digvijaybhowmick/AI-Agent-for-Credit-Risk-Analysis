from app.core.logger import logger


class PlanningAgent:

    def __init__(
        self,
        target_column,
        numerical_columns,
        categorical_columns,
        missing_columns,
    ):
        self.target_column = target_column
        self.numerical_columns = numerical_columns
        self.categorical_columns = categorical_columns
        self.missing_columns = missing_columns

    def generate_plan(self):

        logger.info("Generating preprocessing plan...")

        plan = []

        # Target detection
        if self.target_column != "Unknown":
            plan.append("Target column detected")

        # Missing values
        if len(self.missing_columns) > 0:
            plan.append(
                "Impute missing numerical values using Median"
            )
            plan.append(
                "Impute missing categorical values using Mode"
            )

        # Encoding
        if len(self.categorical_columns) > 0:
            plan.append(
                "Apply One-Hot Encoding on categorical variables"
            )

        # Feature Scaling
        plan.append(
            "No scaling required for tree-based models"
        )

        # Train/Test Split
        plan.append(
            "Perform Stratified Train-Test Split"
        )

        # Candidate Models
        plan.append(
            "Train Logistic Regression"
        )

        plan.append(
            "Train Random Forest"
        )

        plan.append(
            "Train XGBoost"
        )

        # Evaluation
        plan.append(
            "Evaluate using ROC-AUC, KS, Precision, Recall and F1"
        )

        # Explainability
        plan.append(
            "Generate SHAP explanations"
        )

        logger.info("Planning completed successfully.")

        return plan

    def display_plan(self, plan):

        print("\n" + "=" * 60)
        print("AUTONOMOUS EXECUTION PLAN")
        print("=" * 60)

        for i, step in enumerate(plan, start=1):
            print(f"{i}. {step}")

        print("=" * 60)