"""Content-free progress for unattended runs; never configure HTTP logging."""

from contextlib import contextmanager
from datetime import datetime
import logging
import sys
from zoneinfo import ZoneInfo


logger = logging.getLogger("ai_scientist.progress")


class _Formatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        return datetime.fromtimestamp(record.created, ZoneInfo("Europe/Zurich")).isoformat(timespec="seconds")


@contextmanager
def progress_log(path):
    handlers = [logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler(sys.stderr)]
    level, propagate = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in handlers:
        handler.setFormatter(_Formatter("%(asctime)s | %(message)s"))
        logger.addHandler(handler)
    try:
        yield
    except BaseException as error:
        logger.error("Pipeline stopped | error_category=%s", type(error).__name__)
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(level)
        logger.propagate = propagate
