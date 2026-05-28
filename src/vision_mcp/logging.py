from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass

_CONFIGURED = False


def get_logger(name: str = "vision_mcp") -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
        _CONFIGURED = True
    return logging.getLogger(name)


@dataclass
class _Timer:
    duration_ms: float = 0.0


@contextmanager
def timed():
    t = _Timer()
    start = time.perf_counter()
    try:
        yield t
    finally:
        t.duration_ms = (time.perf_counter() - start) * 1000.0
