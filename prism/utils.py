"""Logging, seeds, hashing, and small utilities shared across modules.

Everything in this module is side-effect free except for explicit
configuration calls (``set_seeds``, ``setup_logging``). No analysis code lives here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

__all__ = [
    "set_seeds",
    "setup_logging",
    "file_hash",
    "json_hash",
    "Timer",
    "resolve_path",
    "ensure_dir",
    "write_manifest",
    "read_manifest",
]


# -----------------------------------------------------------------------------
# Determinism
# -----------------------------------------------------------------------------
def set_seeds(seed: int) -> None:
    """Set seeds for Python, NumPy, and PYTHONHASHSEED.

    Joblib parallel paths derive per-task seeds from ``np.random.SeedSequence(seed)``
    in :mod:`prism.parallel`; this function only sets the global anchors.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
_PROJECT_ROOT_STR = str(Path(__file__).resolve().parents[1])


class _SanitizingFormatter(logging.Formatter):
    """Formatter that rewrites the absolute project-root prefix to ``.`` so log
    lines (and any report rendered from them) carry portable relative paths
    instead of machine-specific absolute ones."""

    def format(self, record: logging.LogRecord) -> str:
        return super().format(record).replace(_PROJECT_ROOT_STR, ".")


def setup_logging(
    name: str,
    level: str = "INFO",
    log_dir: Path | str | None = None,
    fmt: str | None = None,
    date_fmt: str | None = None,
) -> logging.Logger:
    """Return a configured logger with console and optional file handlers.

    Idempotent: repeated calls with the same name do not add duplicate handlers.
    """
    fmt = fmt or "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    date_fmt = date_fmt or "%Y-%m-%d %H:%M:%S"

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Wipe existing handlers attached to this logger so we don't double-log.
    if logger.handlers:
        for h in list(logger.handlers):
            logger.removeHandler(h)

    formatter = _SanitizingFormatter(fmt, datefmt=date_fmt)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    # Don't propagate to root to avoid duplicate emissions in notebooks.
    logger.propagate = False
    return logger


# -----------------------------------------------------------------------------
# Hashing & manifests (for cache invalidation)
# -----------------------------------------------------------------------------
def file_hash(path: Path | str, algo: str = "sha256", chunk: int = 1 << 20) -> str:
    """Stream-hash a file. Used by the manifest to detect raw data changes."""
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def json_hash(obj: Any, algo: str = "sha256") -> str:
    """Deterministic hash of any JSON-serializable object (sorted keys)."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.new(algo, payload.encode("utf-8")).hexdigest()


def write_manifest(path: Path | str, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=str)


def read_manifest(path: Path | str) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
def resolve_path(p: str | Path, anchor: Path | None = None) -> Path:
    """Resolve a possibly-relative path against an anchor directory.

    If ``p`` is absolute, return it unchanged. Otherwise resolve relative to
    ``anchor`` (defaulting to current working directory).
    """
    p = Path(p)
    if p.is_absolute():
        return p
    return (anchor or Path.cwd()) / p


def ensure_dir(p: Path | str) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


# -----------------------------------------------------------------------------
# Timing
# -----------------------------------------------------------------------------
@contextmanager
def Timer(label: str, logger: logging.Logger | None = None) -> Iterator[None]:
    """Context manager that logs wall-clock elapsed time for a block.

    Usage:
        with Timer("snapshot primary screen", log):
            ...
    """
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        msg = f"[{label}] elapsed {elapsed:.2f}s"
        if logger:
            logger.info(msg)
        else:
            print(msg)
