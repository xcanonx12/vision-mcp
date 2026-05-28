from __future__ import annotations

import base64
import json
from pathlib import Path

from vision_client.image_session import ImageStore
from vision_client.ui.rendering import (
    extract_image_id_from_output,
    image_id_to_temp_path,
)


PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="


def test_image_id_to_temp_path_round_trips_bytes():
    store = ImageStore()
    sid = store.add(PNG_B64, mime="image/png")
    path = image_id_to_temp_path(sid, store)
    p = Path(path)
    assert p.exists()
    assert p.suffix == ".png"
    assert p.read_bytes() == base64.b64decode(PNG_B64)


def test_image_id_to_temp_path_uses_jpg_extension_for_jpeg():
    store = ImageStore()
    sid = store.add(PNG_B64, mime="image/jpeg")
    path = image_id_to_temp_path(sid, store)
    assert path.endswith(".jpg")


def test_extract_image_id_from_dict_output():
    assert extract_image_id_from_output({"image_id": "abc"}) == "abc"


def test_extract_image_id_from_json_string():
    payload = json.dumps({"success": True, "image_id": "xyz"})
    assert extract_image_id_from_output(payload) == "xyz"


def test_extract_image_id_returns_none_when_absent():
    assert extract_image_id_from_output({"markdown": "x"}) is None
    assert extract_image_id_from_output("not json") is None
    assert extract_image_id_from_output(None) is None


# End-to-end inline rendering through the chat handler is covered in
# tests/client/test_ui_chat.py::test_image_tool_inline_render.
