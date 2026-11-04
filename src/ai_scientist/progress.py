"""Content-free progress for unattended runs; never configure HTTP logging."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
import logging
import sys
from zoneinfo import ZoneInfo

logger = logging.getLogger("ai_scientist.progress")
_scopes = ContextVar("progress_scopes", default=())
_case = ContextVar("progress_case", default=None)


class _Formatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        return datetime.fromtimestamp(record.created, ZoneInfo("Europe/Zurich")).isoformat(timespec="seconds")

    def format(self, record):
        message = super().format(record)
        return message + (f" case={_case.get()}" if _case.get() else "")


@contextmanager
def case_context(name):
    token = _case.set(name)
    try:
        yield
    finally:
        _case.reset(token)


@contextmanager
def progress_log(path):
    parent = _scopes.get()
    scope = object()
    token = _scopes.set((*parent, scope))
    handlers = [logging.FileHandler(path, encoding="utf-8")]
    if not parent:
        handlers.append(logging.StreamHandler(sys.stderr))
    level, propagate = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in handlers:
        handler.addFilter(lambda record: scope in _scopes.get())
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
        _scopes.reset(token)
        if not parent:
            logger.setLevel(level)
            logger.propagate = propagate
