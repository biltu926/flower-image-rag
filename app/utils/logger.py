import os
import logging
from logging.handlers import RotatingFileHandler


def get_logger(name: str = None) -> logging.Logger:
    """
    Returns a configured logger. Creates a logs/ directory at project root and
    writes both to stdout and to logs/app.log (rotating).
    LOG_LEVEL can be set via environment variable (default INFO).
    """
    log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logger = logging.getLogger(name or __name__)

    if logger.handlers:
        return logger

    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    formatter = logging.Formatter(fmt)

    # Stream handler (console)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # File handler (rotating)
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    logs_dir = os.path.join(project_root, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    
    file_path = os.path.join(logs_dir, "app.log")
    file_handler = RotatingFileHandler(file_path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.setLevel(getattr(logging, log_level, logging.INFO))
    logger.propagate = False
    return logger