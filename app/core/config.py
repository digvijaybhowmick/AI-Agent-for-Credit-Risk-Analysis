from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path):
    config_path = PROJECT_ROOT / path
    with config_path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def ensure_output_directories():
    for name in ("outputs", "outputs/models", "reports", "plots", "logs"):
        (PROJECT_ROOT / name).mkdir(parents=True, exist_ok=True)

    return PROJECT_ROOT
