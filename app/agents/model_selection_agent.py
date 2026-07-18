from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from app.core.logger import logger


class ModelSelectionAgent:

    def __init__(
        self,
        preprocessor,
        X_train,
        X_test,
        y_train,
        y_test,
    ):
        self.preprocessor = preprocessor
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

    def train_models(self):

        logger.info("Starting Model Selection")

        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            ),
        }

        best_model = None
        best_score = 0

        print("\n" + "=" * 60)
        print("MODEL SELECTION AGENT")
        print("=" * 60)

        for model_name, classifier in models.items():

            pipeline = Pipeline([
                ("preprocessor", self.preprocessor),
                ("classifier", classifier)
            ])

            pipeline.fit(self.X_train, self.y_train)

            predictions = pipeline.predict_proba(self.X_test)[:, 1]

            score = roc_auc_score(
                self.y_test,
                predictions
            )

            print(f"{model_name:<25} ROC AUC : {score:.4f}")

            if score > best_score:
                best_score = score
                best_model = pipeline

        print("=" * 60)
        print(f"🏆 Best Model : {type(best_model.named_steps['classifier']).__name__}")
        print(f"ROC AUC      : {best_score:.4f}")
        print("=" * 60)

        logger.info("Model Selection Completed")

        return best_model