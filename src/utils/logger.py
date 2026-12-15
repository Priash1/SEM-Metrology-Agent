"""A local application log, isolated from HTTP and third-party debug logging."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def configure_logging(root: Path) -> None:
    """Keep short operational messages in a bounded file. Never log client data."""
    logger = logging.getLogger("sem_agent")
    if logger.handlers:
        return
    path = root / "outputs" / "logs" / "agent.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        path, maxBytes=1_000_000, backupCount=2, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    logger.propagate = False
