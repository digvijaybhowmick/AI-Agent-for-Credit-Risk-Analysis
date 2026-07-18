from sklearn.model_selection import train_test_split

from app.core.logger import logger


class ModelTrainingAgent:

    def split(self, X, y):

        logger.info("Creating train/test split")

        return train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )