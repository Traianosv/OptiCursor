"""
utils/logger.py — OptiCursor Logging Utility
=============================================
Provides a pre-configured :class:`logging.Logger` instance used across the
entire application.  Call :func:`get_logger` from any module to obtain a
logger that writes to *stdout* with timestamps and log-level labels.

No dependencies on other OptiCursor modules.
"""

import logging
import sys
from typing import Optional

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

_LOG_FORMAT = "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Root logger name for the entire application.
_ROOT_LOGGER_NAME = "opticursor"

# Track whether the root logger has already been configured so we never add
# duplicate handlers in long-running processes or test suites.
_configured: bool = False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def configure_logging(level: int = logging.DEBUG) -> None:
    """
    Configure the application root logger.

    Should be called **once** at application startup (e.g. in ``main.py``).
    Subsequent calls are no-ops to prevent duplicate handlers.

    Args:
        level: Minimum log level to emit.  Defaults to ``logging.DEBUG``.
    """
    global _configured
    if _configured:
        return

    root = logging.getLogger(_ROOT_LOGGER_NAME)
    root.setLevel(level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)
    handler.setFormatter(formatter)
    root.addHandler(handler)

    # Prevent messages propagating to the Python root logger (avoids doubles).
    root.propagate = False

    _configured = True


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Return a child logger under the ``opticursor`` namespace.

    Args:
        name: Sub-name appended to the root logger (e.g. ``"core.camera"``).
              If *None*, the root application logger is returned.

    Returns:
        A :class:`logging.Logger` instance.

    Example::

        from utils.logger import get_logger
        log = get_logger(__name__)
        log.info("Camera initialised on index %d", 0)
    """
    if not _configured:
        configure_logging()

    if name is None:
        return logging.getLogger(_ROOT_LOGGER_NAME)
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")
