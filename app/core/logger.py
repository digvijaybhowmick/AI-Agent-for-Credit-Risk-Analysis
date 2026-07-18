import logging
import os

# Create logs directory
os.makedirs("logs", exist_ok=True)

LOG_FILE = os.path.join("logs", "application.log")

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)