import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.core.config import PROJECT_ROOT, load_app_config


def configure_logging(config=None):
    """Configure idempotent console and rotating-file application logging."""
    config = config or load_app_config()
    settings = config.get("logging", {})
    level_name = os.getenv(
        "CREDIT_RISK_LOG_LEVEL",
        settings.get("level", "INFO"),
    ).upper()
    level = getattr(logging, level_name, logging.INFO)
    log_dir = PROJECT_ROOT / config.get("paths", {}).get("logs", "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / settings.get("file", "application.log")

    application_logger = logging.getLogger("credit_risk")
    application_logger.setLevel(level)
    application_logger.propagate = False
    if application_logger.handlers:
        return application_logger

    formatter = logging.Formatter(
        settings.get(
            "format",
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    )
    if settings.get("console", True):
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        application_logger.addHandler(console)

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=int(settings.get("max_bytes", 5_000_000)),
        backupCount=int(settings.get("backup_count", 3)),
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    application_logger.addHandler(file_handler)
    return application_logger


logger = configure_logging()
