from __future__ import annotations

from typing import Any

from vision_client.image_session import ImageStore


def session_state_factory() -> dict[str, Any]:
    return {
        "store": ImageStore(ttl_seconds=3600),
        "config_overrides": {},
        "agent": None,
        "tools": None,
    }
