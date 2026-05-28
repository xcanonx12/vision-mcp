import time
from vision_mcp.logging import get_logger, timed


def test_timed_returns_duration():
    with timed() as t:
        time.sleep(0.01)
    assert t.duration_ms >= 10


def test_get_logger_named():
    log = get_logger("vision_mcp.test")
    assert log.name == "vision_mcp.test"
