from __future__ import annotations

import secrets
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class StoredImage:
    image_base64: str
    mime: str
    created_at: float


class ImageStore:
    def __init__(self, ttl_seconds: int = 3600) -> None:
        self._ttl = ttl_seconds
        self._items: dict[str, StoredImage] = {}

    def add(self, image_base64: str, mime: str = "image/png") -> str:
        sid = secrets.token_urlsafe(8)
        self._items[sid] = StoredImage(
            image_base64=image_base64, mime=mime, created_at=time.time()
        )
        return sid

    def get(self, sid: str) -> StoredImage:
        item = self._items.get(sid)
        if item is None:
            raise KeyError(sid)
        if time.time() - item.created_at > self._ttl:
            del self._items[sid]
            raise KeyError(f"{sid} expired")
        return item

    def evict_expired(self) -> int:
        now = time.time()
        stale = [sid for sid, it in self._items.items() if now - it.created_at > self._ttl]
        for sid in stale:
            del self._items[sid]
        return len(stale)

    def __len__(self) -> int:
        return len(self._items)
