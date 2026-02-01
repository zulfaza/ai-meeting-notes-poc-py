import logging
import sys
from pathlib import Path
from typing import Optional

def setup_logging(
    log_file: Optional[Path] = None,
    level: int = logging.DEBUG,
    show_progress: bool = True,
) -> logging.Logger:
    """Setup logging to both file and console.
    
    Args:
        log_file: Path to log file. Defaults to ai_notetaker.log in current directory.
        level: Logging level. Defaults to DEBUG.
        show_progress: Show INFO-level messages to stdout for progress updates.
    
    Returns:
        Logger instance configured with file and console handlers.
    """
    logger = logging.getLogger("ai_notetaker")
    logger.setLevel(level)
    
    if logger.handlers:
        return logger
    
    if log_file is None:
        log_file = Path.cwd() / "ai_notetaker.log"
    
    file_handler = logging.FileHandler(log_file, mode="a")
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"
    )
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    if show_progress:
        progress_handler = logging.StreamHandler(sys.stdout)
        progress_handler.setLevel(logging.INFO)
        progress_formatter = logging.Formatter("%(message)s")
        progress_handler.setFormatter(progress_formatter)
        logger.addHandler(progress_handler)
    
    error_handler = logging.StreamHandler(sys.stderr)
    error_handler.setLevel(logging.WARNING)
    error_formatter = logging.Formatter("%(levelname)s: %(message)s")
    error_handler.setFormatter(error_formatter)
    logger.addHandler(error_handler)
    
    return logger
