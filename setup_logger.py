# setup_logger.py
#
# Two-destination logging:
#   • Terminal  → only SUCCESS / WARNING / ERROR / CRITICAL
#                 Clean, human-readable, no noise.
#   • Log file  → every level including DEBUG and TRACE.
#                 Timestamps, durations, chunk scores — everything.
#
# HTTP libraries (httpx, qdrant_client, etc.) are silenced on the
# terminal but still written to a dedicated rag_http.log file.

import sys
import logging
from loguru import logger

_HTTP_LIBS = {"httpx", "httpcore", "qdrant_client", "urllib3", "chromadb", "asyncio"}
_logger_initialized = False


def _is_http_lib(record: dict) -> bool:
    name = record["extra"].get("logger_name", "")
    return any(name.startswith(lib) for lib in _HTTP_LIBS)


# ──────────────────────────────────────────────────────────────────────────────
# Terminal format helpers
# ──────────────────────────────────────────────────────────────────────────────
# Terminal shows only lines that matter to a human watching the pipeline run.
# We keep it to: startup confirmations, per-query results, warnings, errors.
# Everything else (chunk scores, cache internals, HTTP calls) stays in the file.

_TERMINAL_LEVELS = {"SUCCESS", "WARNING", "ERROR", "CRITICAL"}

def _terminal_filter(record: dict) -> bool:
    """Show only important levels, never HTTP lib noise."""
    if _is_http_lib(record):
        return False
    return record["level"].name in _TERMINAL_LEVELS


_TERMINAL_FORMAT = (
    "<level>{level: <8}</level> | {message}"
)

# ──────────────────────────────────────────────────────────────────────────────
# File format — full detail
# ──────────────────────────────────────────────────────────────────────────────
_FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}"
)

_HTTP_FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {extra[logger_name]} | {message}"
)


def setup_logger():
    global _logger_initialized
    if _logger_initialized:
        return logger
    _logger_initialized = True

    logger.remove()

    # ── Terminal: SUCCESS / WARNING / ERROR / CRITICAL only ───────
    logger.add(
        sys.stdout,
        level="DEBUG",          # loguru level gate — our filter does the real work
        format=_TERMINAL_FORMAT,
        colorize=True,
        filter=_terminal_filter,
    )

    # ── Main log file: every level, no HTTP noise ─────────────────
    # This is where all timing, chunk scores, cache internals, context
    # previews, and LLM answers are written in full detail.
    logger.add(
        "rag_detailed.log",
        level="TRACE",
        rotation="20 MB",
        retention="14 days",
        encoding="utf-8",
        format=_FILE_FORMAT,
        filter=lambda record: not _is_http_lib(record),
        enqueue=True,           # async write — never blocks the main thread
    )

    # ── HTTP-only log file ────────────────────────────────────────
    logger.add(
        "rag_http.log",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        encoding="utf-8",
        format=_HTTP_FILE_FORMAT,
        filter=_is_http_lib,
        enqueue=True,
    )

    # ── Register custom levels ────────────────────────────────────
    # TIMING  — used exclusively for duration measurements (shown in file only)
    # DETAIL  — used for chunk content previews, cache internals (file only)
    for name, no, color in [
        ("TIMING", 15, "<magenta>"),
        ("DETAIL", 12, "<yellow>"),
    ]:
        try:
            logger.level(name, no=no, color=color)
        except ValueError:
            pass  # already registered

    # ── Bridge stdlib logging → loguru ───────────────────────────
    class InterceptHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            try:
                level = logger.level(record.levelname).name
            except ValueError:
                level = record.levelno

            frame, depth = sys._getframe(6), 6
            while frame and frame.f_code.co_filename == logging.__file__:
                frame = frame.f_back
                depth += 1

            logger.opt(depth=depth, exception=record.exc_info).bind(
                logger_name=record.name
            ).log(level, record.getMessage())

    logging.basicConfig(handlers=[InterceptHandler()], level=logging.DEBUG, force=True)
    for lib in _HTTP_LIBS:
        logging.getLogger(lib).setLevel(logging.DEBUG)

    return logger