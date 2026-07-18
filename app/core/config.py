import os
from copy import deepcopy
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path, required=True):
    """Load a YAML file relative to the project root."""
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        if required:
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        return {}
    with config_path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def _deep_merge(base, override):
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_app_config(environment=None):
    """Load base settings and an optional environment-specific overlay.

    The environment can be selected with ``CREDIT_RISK_ENV``. For example,
    ``production`` loads ``config/app.production.yaml`` when it exists.
    """
    environment = environment or os.getenv("CREDIT_RISK_ENV", "development")
    config = load_yaml("config/app.yaml")
    overlay = load_yaml(
        f"config/app.{environment}.yaml",
        required=False,
    )
    config = _deep_merge(config, overlay)
    config["environment"] = environment
    return config


def ensure_output_directories(config=None):
    config = config or load_app_config()
    paths = config.get("paths", {})
    for name in (
        paths.get("outputs", "outputs"),
        f"{paths.get('outputs', 'outputs')}/models",
        f"{paths.get('outputs', 'outputs')}/iterations",
        paths.get("reports", "reports"),
        paths.get("plots", "plots"),
        paths.get("logs", "logs"),
    ):
        (PROJECT_ROOT / name).mkdir(parents=True, exist_ok=True)

    return PROJECT_ROOT
