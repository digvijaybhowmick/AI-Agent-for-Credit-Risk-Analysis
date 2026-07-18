from pathlib import Path

import pandas as pd


SUPPORTED_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".txt",
    ".xlsx",
    ".xls",
    ".parquet",
    ".json",
    ".jsonl",
    ".feather",
}


def read_tabular_data(source, filename=None, nrows=None):
    """Read a supported tabular file path or file-like object."""
    name = filename or getattr(source, "name", None) or str(source)
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported dataset format '{extension or 'unknown'}'. "
            f"Supported formats: {supported}"
        )

    if hasattr(source, "seek"):
        source.seek(0)
    if extension == ".csv":
        frame = pd.read_csv(source, nrows=nrows)
    elif extension in {".tsv", ".txt"}:
        frame = pd.read_csv(source, sep=None, engine="python", nrows=nrows)
    elif extension in {".xlsx", ".xls"}:
        frame = pd.read_excel(source, nrows=nrows)
    elif extension == ".parquet":
        frame = pd.read_parquet(source)
    elif extension == ".jsonl":
        frame = pd.read_json(source, lines=True)
    elif extension == ".json":
        frame = pd.read_json(source)
    else:
        frame = pd.read_feather(source)

    if nrows is not None and extension not in {
        ".csv",
        ".tsv",
        ".txt",
        ".xlsx",
        ".xls",
    }:
        frame = frame.head(nrows)
    return frame
