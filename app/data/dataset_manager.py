from pathlib import Path

from app.core.logger import logger


class DatasetManager:
    DATASET_HANDLE = "adarshpathak2004/home-credit-default-risk"

    def download_dataset(self, dataset_handle=None) -> Path:
        handle = dataset_handle or self.DATASET_HANDLE
        logger.info("Downloading Kaggle dataset: %s", handle)
        try:
            import kagglehub
        except ImportError as exc:
            raise RuntimeError(
                "kagglehub is required to download the dataset. "
                "Install the project dependencies with "
                "`python -m pip install -r requirements.txt`."
            ) from exc

        path = Path(kagglehub.dataset_download(handle))
        if not path.is_dir():
            raise FileNotFoundError(
                f"Kaggle download did not return a valid directory: {path}"
            )

        logger.info("Dataset downloaded to %s", path)
        return path

    def download_home_credit(self) -> Path:
        """Backward-compatible Home Credit download helper."""
        return self.download_dataset(self.DATASET_HANDLE)
