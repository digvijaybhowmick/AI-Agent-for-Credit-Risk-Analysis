import kagglehub
from app.core.logger import logger


class DatasetManager:

    def download_home_credit(self):

        logger.info("Downloading Home Credit dataset from Kaggle")

        path = kagglehub.dataset_download(
            "adarshpathak2004/home-credit-default-risk"
        )

        logger.info(f"Dataset downloaded to {path}")

        return path