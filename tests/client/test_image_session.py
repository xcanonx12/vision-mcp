from __future__ import annotations

import pytest

from vision_client.image_session import ImageStore


B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="


def test_add_returns_short_id():
    store = ImageStore()
    sid = store.add(B64, mime="image/png")
    assert isinstance(sid, str)
    assert 0 < len(sid) <= 32


def test_get_round_trips():
    store = ImageStore()
    sid = store.add(B64, mime="image/jpeg")
    item = store.get(sid)
    assert item.image_base64 == B64
    assert item.mime == "image/jpeg"
    assert item.created_at > 0


def test_get_missing_raises():
    store = ImageStore()
    with pytest.raises(KeyError):
        store.get("nonexistent-sid")


def test_expired_entry_raises(monkeypatch):
    fake_now = [1000.0]
    monkeypatch.setattr(
        "vision_client.image_session.time.time", lambda: fake_now[0]
    )
    store = ImageStore(ttl_seconds=60)
    sid = store.add(B64)
    fake_now[0] = 1100.0
    with pytest.raises(KeyError):
        store.get(sid)


def test_evict_expired_returns_count(monkeypatch):
    fake_now = [1000.0]
    monkeypatch.setattr(
        "vision_client.image_session.time.time", lambda: fake_now[0]
    )
    store = ImageStore(ttl_seconds=60)
    store.add(B64)
    store.add(B64)
    fake_now[0] = 1100.0
    store.add(B64)
    assert store.evict_expired() == 2
    assert len(store) == 1


def test_len_reflects_active_entries():
    store = ImageStore()
    assert len(store) == 0
    store.add(B64)
    store.add(B64)
    assert len(store) == 2
