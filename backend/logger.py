import os
import logging
from logging.handlers import RotatingFileHandler

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
JOBS_LOG_DIR = os.path.join(LOG_DIR, "jobs")
os.makedirs(JOBS_LOG_DIR, exist_ok=True)

_formatter = logging.Formatter(
    "[%(asctime)s] %(levelname)-7s %(name)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

_app_handler = RotatingFileHandler(
    os.path.join(LOG_DIR, "app.log"),
    maxBytes=10 * 1024 * 1024,
    backupCount=5
)
_app_handler.setFormatter(_formatter)

_console_handler = logging.StreamHandler()
_console_handler.setFormatter(_formatter)

def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    if not logger.handlers:
        logger.addHandler(_app_handler)
        logger.addHandler(_console_handler)
    return logger

def get_job_logger(job_id: str) -> logging.Logger:
    logger = logging.getLogger(f"job.{job_id}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    if not logger.handlers:
        fh = logging.FileHandler(os.path.join(JOBS_LOG_DIR, f"{job_id}.log"))
        fh.setFormatter(_formatter)
        logger.addHandler(fh)
    return logger
