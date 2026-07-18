import os
import pandas as pd

from app.core.logger import logger


class DataLoader:

    def __init__(self, dataset_path):
        self.dataset_path = dataset_path

    def load_data(self):

        csv_file = os.path.join(
            self.dataset_path,
            "application_train.csv"
        )

        logger.info(f"Loading dataset from: {csv_file}")

        try:

            df = pd.read_csv(csv_file)

            logger.info(
                f"Dataset loaded successfully | Rows: {df.shape[0]} | Columns: {df.shape[1]}"
            )

            return df

        except Exception as e:

            logger.error(f"Failed to load dataset: {e}")

            raise