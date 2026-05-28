from __future__ import annotations

from vision_client.image_session import ImageStore
from vision_client.ui.state import session_state_factory


def test_session_state_factory_returns_fresh_state():
    s1 = session_state_factory()
    s2 = session_state_factory()
    assert isinstance(s1["store"], ImageStore)
    assert s1["agent"] is None
    assert s1["tools"] is None
    assert s1["config_overrides"] == {}
    assert s1["store"] is not s2["store"]


def test_session_state_store_is_writable():
    s = session_state_factory()
    sid = s["store"].add("AAAA")
    assert s["store"].get(sid).image_base64 == "AAAA"
