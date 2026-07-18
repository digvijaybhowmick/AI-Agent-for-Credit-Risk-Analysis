from pathlib import Path

from app.core.logger import logger
from app.data.tabular_reader import read_tabular_data


class DataLoader:

    def __init__(
        self,
        dataset_path,
        filename="application_train.csv",
        target_column="TARGET",
    ):
        self.dataset_path = Path(dataset_path).expanduser()
        self.filename = filename
        self.target_column = target_column

    def load_data(self, nrows=None):
        if nrows is not None and nrows <= 0:
            raise ValueError("nrows must be a positive integer")

        csv_file = (
            self.dataset_path
            if self.dataset_path.is_file()
            else self.dataset_path / self.filename
        )

        if not csv_file.is_file():
            raise FileNotFoundError(
                f"Expected dataset file was not found: {csv_file}"
            )

        logger.info("Loading dataset from: %s", csv_file)
        df = read_tabular_data(csv_file, nrows=nrows)

        if df.empty:
            raise ValueError(f"Dataset is empty: {csv_file}")
        if self.target_column not in df.columns:
            raise ValueError(
                f"Dataset must contain target column "
                f"'{self.target_column}': {csv_file}"
            )

        logger.info(
            "Dataset loaded successfully | Rows: %s | Columns: %s",
            df.shape[0],
            df.shape[1],
        )

        return df
