import logging
from pathlib import Path


# =========================
def init_logger(log_file: Path):
    """
    Initialize logger to log info to both console and a file.
    
    Args:
        log_file: Path to the log file.
    """
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)

        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(formatter)

        logger.addHandler(ch)
        logger.addHandler(fh)

    return logger
